"""Run directories, git provenance, and the append-only results ledger.

Spec section: §7 (``core/ledger.py``), §8.1 (every reported number traces to a committed
run directory carrying config, git SHA, seed and raw output), §8.7 (losing runs stay in
the ledger).

**Why there is no ``success`` argument anywhere in this module.**  §8.7 makes deleting a
losing run an audit failure, and §8.1 makes an unrecorded number unusable.  An API of the
form ``ledger.record(cfg, metrics, success=True)`` puts the decision *whether a run counts*
in the hands of the code that just watched it lose -- dropping an inconvenient run becomes
a one-line edit that no test can see.  So the row is written by :func:`open_run`'s
context-manager exit, unconditionally, and its ``status`` column is **derived** from
whether the ``with`` block raised.  A run that crashes, diverges, NaNs out or simply loses
travels the identical code path as a run that wins, and there is no argument a caller can
pass to suppress it.

**What the run directory is for.**  The ledger is the human-readable and greppable index;
the run directory is the source of truth.  Each directory holds ``config.json`` (round-trips
through :meth:`~mpinde.core.config.RunConfig.from_dict` to the same hash), ``meta.json``
(git provenance, timing, status) and ``metrics.json``.  :func:`read_ledger` parses the
index; the workshop paper's numbers come from the shard JSONs in ``results/arms/``
(``reproduce.sh``), not from the ledger.

**Every row says which stage it belongs to (§8.2).**  All three experiments append to the
same ``RESULTS_LEDGER.md``, which is what makes it *the* index -- but it also means a
reduced-epoch pilot row sits next to a graded result and looks exactly like one.  The
``stage`` column (:data:`LEDGER_STAGES`) is what tells them apart, and ``"unstaged"`` is its
default precisely so that a caller who never thought about it does not get to claim
``"final"`` by omission.

**The reported test set is claimed, not merely named** (§8.3).  :func:`claim_test_eval`
records, once per configuration and atomically, that a configuration has spent its single
evaluation on the reported ICs; :func:`mpinde.core.seeding.split_context` will not hand out
the test split without that receipt.  The claim lives beside this ledger, in
:data:`TEST_CLAIMS_ROOT`, because it is audit history rather than run output.  The
workshop paper's held-out ICs are the ``val`` split; ``test`` is reserved and unspent
(the preregistration record §6.3).

**Provenance caveat, stated once here so no reader is misled.**  ``git_dirty`` is reported
as *true* whenever the worktree is dirty **or** git could not be interrogated at all:
unknown provenance is not clean provenance.  A dirty tree means the recorded SHA does not
determine the code that produced the numbers, so the flag is the difference between a
traceable result and a plausible-looking one.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mpinde.core.config import RunConfig
from mpinde.core.protocols import MetricResult

__all__ = [
    "LEDGER_COLUMNS",
    "LEDGER_PATH",
    "LEDGER_STAGES",
    "PROJECT_ROOT",
    "RUNS_ROOT",
    "TEST_CLAIMS_ROOT",
    "GitProvenance",
    "Run",
    "TestSetReuseError",
    "claim_test_eval",
    "git_provenance",
    "open_run",
    "read_ledger",
    "run_dir_for",
]

# ledger.py -> core -> src/mpinde -> src -> the project root holding pyproject.toml and runs/.
# ``test_default_paths_point_at_the_project_root`` pins this against an off-by-one.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
RUNS_ROOT = PROJECT_ROOT / "runs"
LEDGER_PATH = PROJECT_ROOT / "RESULTS_LEDGER.md"
#: One file per configuration that has been evaluated on the reported test set (§8.3).
#: Beside the ledger rather than inside ``runs/`` because it is audit history, not output:
#: "which configurations have spent their one test evaluation" must survive a wiped runs
#: directory and must be reviewable in a diff.
TEST_CLAIMS_ROOT = PROJECT_ROOT / "test_claims"

# A hung `git` call must never hang a training run; 10 s is orders of magnitude above the
# real cost of `rev-parse` even on a cold filesystem cache.
_GIT_TIMEOUT_S = 10.0
# Cap on the recorded dirty-file list.  A dirty tree with thousands of entries says
# "dirty"; enumerating all of them would bloat every meta.json for no extra information.
_MAX_DIRTY_FILES = 200
# Truncation of a recorded exception message: enough to identify the failure in the ledger,
# short enough that one crashed run cannot dominate the file.
_MAX_ERROR_CHARS = 300

#: Which experiment stage a row belongs to (§8.2).  A closed vocabulary, because the whole
#: point is that a pilot row cannot be mistaken for a result: a free-form string lets
#: ``"pilot "``, ``"Pilot"`` and ``"exp2"`` all mean the same thing to a human and three
#: different things to ``read_ledger``.
#:
#: * ``pilot``    -- a reduced-epoch go/no-go run.  **Never a reported number** (§8.3: a pilot
#:   is tuning), and scored on validation ICs only.
#: * ``final``    -- a graded run of a pre-registered cell.
#: * ``gate``     -- a §2 correctness gate (OU exactness, sigma -> 0).
#: * ``smoke``    -- a pipeline check at token settings; not a result.  The extrapolation
#:   runner (scripts/run_extrapolation.py) also stamps this stage on the shipped
#:   results/extrap/ runs; their reported numbers live in results/arms/, not in the ledger.
#: * ``unstaged`` -- the default, and what every row written before this column existed
#:   carries.  It is *not* a synonym for ``final``: an unstaged row states that nobody said
#:   what it was, which is the honest reading of a row whose author did not pass ``stage``.
LEDGER_STAGES: tuple[str, ...] = ("pilot", "final", "gate", "smoke", "unstaged")

LEDGER_COLUMNS = (
    "started_utc",
    "run_dir",
    "method",
    "system",
    "seed",
    "git",
    "status",
    "stage",
    "metrics",
)

#: Where :func:`read_ledger` back-fills ``"unstaged"`` into rows written before the column
#: existed.  Derived, so moving the column in ``LEDGER_COLUMNS`` moves the back-fill with it.
_STAGE_INDEX = LEDGER_COLUMNS.index("stage")

_LEDGER_PREAMBLE = (
    "# Results ledger\n"
    "\n"
    "Append-only (§8.7): every run that *starts* appears here, winning or losing, and\n"
    "deleting a row is an audit failure. Rows are written by\n"
    "`mpinde.core.ledger.open_run` on context-manager exit; `status` is derived from\n"
    "whether the run raised, never supplied by the caller.\n"
    "\n"
    "The run directory named in each row is the source of truth and carries\n"
    "`config.json`, `meta.json` and `metrics.json`. A `*` on the git column means the\n"
    "worktree was dirty (or unreadable), i.e. the SHA does not determine the code.\n"
    "\n"
    "`stage` says what the row is (§8.2): `pilot` rows are reduced-epoch go/no-go runs and\n"
    "are never reported numbers; `final` rows are graded, pre-registered cells; `unstaged`\n"
    "means the author did not say, which is not the same as `final`.\n"
    "\n"
)


def _md_cell(value: object) -> str:
    """Render one table cell: newlines flattened, ``|`` escaped so the row stays parseable."""
    return str(value).replace("\\", "\\\\").replace("|", r"\|").replace("\n", " ")


def _md_uncell(text: str) -> str:
    """Inverse of :func:`_md_cell` for the escapes that matter to :func:`read_ledger`."""
    return text.replace(r"\|", "|").replace("\\\\", "\\")


def _utc_now() -> str:
    """ISO-8601 UTC to the second.  Sortable, unambiguous, no locale."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# git provenance
# ---------------------------------------------------------------------------


def _git(*args: str) -> str | None:
    """Run ``git`` in the repository containing this module; ``None`` on any failure.

    The working directory is this module's directory rather than the process CWD, so the
    SHA recorded is the SHA of the *code that ran*, not of whatever repository the user
    happened to launch from.
    """
    try:
        # Fixed argv, no shell: nothing here is interpolated from user input.
        completed = subprocess.run(
            ["git", *args],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT_S,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout.strip()


@dataclass(frozen=True)
class GitProvenance:
    """State of the source repository at the moment a run started (§8.1).

    Attributes:
        sha: full commit hash, or ``"unavailable"`` when git could not be queried.
        dirty: worktree differs from ``sha`` **or** git was unreadable.  Pessimistic on
            purpose: a number whose provenance is unknown must not look reproducible.
        dirty_files: ``git status --porcelain`` entries, capped at ``_MAX_DIRTY_FILES``.
            Note an untracked *directory* collapses to a single ``?? dir/`` entry, so this
            list undercounts files by design (git's own behaviour, not ours).
        root: absolute path of the repository worktree, so a run recorded on one machine
            names the checkout it came from.
    """

    sha: str
    dirty: bool
    dirty_files: tuple[str, ...]
    root: str

    @property
    def short(self) -> str:
        """``<7-char sha>`` with a trailing ``*`` when dirty -- the ledger's git column."""
        return f"{self.sha[:7]}{'*' if self.dirty else ''}"


def git_provenance() -> GitProvenance:
    """Capture the current commit and worktree cleanliness of the outer repository."""
    sha = _git("rev-parse", "HEAD")
    if sha is None:
        # No git, no repository, or a broken install: record the ignorance rather than
        # silently claiming a clean tree at an unknown commit.
        return GitProvenance(sha="unavailable", dirty=True, dirty_files=(), root="")
    porcelain = _git("status", "--porcelain") or ""
    dirty_files = tuple(line for line in porcelain.splitlines() if line)[:_MAX_DIRTY_FILES]
    return GitProvenance(
        sha=sha,
        dirty=bool(dirty_files),
        dirty_files=dirty_files,
        root=_git("rev-parse", "--show-toplevel") or "",
    )


# ---------------------------------------------------------------------------
# Run directories
# ---------------------------------------------------------------------------


def run_dir_for(cfg: RunConfig, root: str | Path = RUNS_ROOT) -> Path:
    """``<root>/<name>-<hash12>-<seed>``.

    Built on :meth:`~mpinde.core.config.RunConfig.run_dir` so the hash-naming rule lives in
    exactly one place.  The seed is already inside the hash (it is a ``CoreConfig`` field);
    it is repeated in the directory name purely so a seed sweep is greppable by eye, which
    is the whole point of §8.4 reporting.
    """
    base = cfg.run_dir(root)
    return base.with_name(f"{base.name}-{cfg.core.seed}")


def _unique_dir(path: Path) -> Path:
    """First free name in ``path``, ``path-2``, ``path-3``, ...

    A repeat of an identical config (a rerun after a crash, or a genuine repetition) must
    not overwrite the earlier attempt -- §8.7 forbids losing a run, and an API whose only
    recovery is "delete the old directory" invites exactly that.  Identity still travels
    with the content: ``meta.json`` records ``config_hash``.
    """
    if not path.exists():
        return path
    for attempt in range(2, 1000):
        candidate = path.with_name(f"{path.name}-{attempt}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"more than 1000 run directories collide with {path}")


# ---------------------------------------------------------------------------
# A run
# ---------------------------------------------------------------------------


@dataclass
class Run:
    """Handle to one open run directory.  Created only by :func:`open_run`.

    Metrics accumulate in :attr:`metrics` and are flushed on context exit, so a run that
    dies mid-way still records everything it had measured up to that point.
    """

    cfg: RunConfig
    dir: Path
    ledger_path: Path
    git: GitProvenance
    started_utc: str
    stage: str = "unstaged"
    metrics: dict[str, float | int | str] = field(default_factory=dict)

    def log(self, **metrics: float | int | str) -> None:
        """Record scalar results.  Repeated keys overwrite; the file is written at exit."""
        self.metrics.update(metrics)

    def log_result(self, name: str, result: MetricResult) -> None:
        """Record a :class:`~mpinde.core.protocols.MetricResult` with its error bar.

        Expands to ``name``, ``name_stderr`` and ``name_n``.  §8.5 requires the Monte-Carlo
        error alongside every distributional number, so the point estimate is deliberately
        not loggable on its own through this path.
        """
        self.metrics[name] = result.value
        self.metrics[f"{name}_stderr"] = result.mc_stderr
        self.metrics[f"{name}_n"] = result.n_samples

    def path(self, name: str) -> Path:
        """Absolute path for an artefact inside the run directory (checkpoint, figure, ...)."""
        return self.dir / name

    def save_json(self, name: str, obj: Any) -> Path:
        """Write ``obj`` as pretty JSON into the run directory; returns the path."""
        target = self.path(name)
        target.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str), encoding="utf-8")
        return target


def _meta(run: Run, status: str, finished_utc: str | None) -> dict[str, Any]:
    return {
        "name": run.cfg.name,
        "method": run.cfg.method,
        "system": run.cfg.system,
        "seed": run.cfg.core.seed,
        "config_hash": run.cfg.config_hash(),
        "started_utc": run.started_utc,
        "finished_utc": finished_utc,
        "status": status,
        "stage": run.stage,
        "argv": sys.argv,
        "git": asdict(run.git),
    }


def _append_row(run: Run, status: str) -> None:
    """Append one ledger row, creating the file with its preamble if absent.

    A single small ``O_APPEND`` write is atomic on POSIX, so concurrent runs (a seed sweep
    in parallel) interleave rows without corrupting each other.  There
    is deliberately no read-modify-write anywhere in this module: nothing here can delete a
    row that another process just wrote.
    """
    run.ledger_path.parent.mkdir(parents=True, exist_ok=True)
    if not run.ledger_path.exists():
        header = "| " + " | ".join(LEDGER_COLUMNS) + " |\n"
        rule = "| " + " | ".join("---" for _ in LEDGER_COLUMNS) + " |\n"
        run.ledger_path.write_text(_LEDGER_PREAMBLE + header + rule, encoding="utf-8")

    cells = (
        run.started_utc,
        str(run.dir),
        run.cfg.method,
        run.cfg.system,
        run.cfg.core.seed,
        run.git.short,
        status,
        run.stage,
        json.dumps(run.metrics, sort_keys=True, separators=(",", ":"), default=str),
    )
    row = "| " + " | ".join(_md_cell(c) for c in cells) + " |\n"
    with run.ledger_path.open("a", encoding="utf-8") as handle:
        handle.write(row)


@contextmanager
def open_run(
    cfg: RunConfig,
    *,
    stage: str = "unstaged",
    root: str | Path = RUNS_ROOT,
    ledger: str | Path = LEDGER_PATH,
) -> Iterator[Run]:
    """Create a run directory, yield a :class:`Run`, and record it whatever happens.

    On entry: the directory is created, ``config.json`` and a provisional ``meta.json`` are
    written.  Those two files land *before* any training starts, so even a ``kill -9`` or a
    power loss leaves a directory that says which config was being run and at which commit.

    On exit: ``metrics.json`` and the final ``meta.json`` are written and one ledger row is
    appended.  ``status`` is ``"ok"`` if the block completed and ``"raised:<ExcType>"``
    otherwise; the exception is re-raised unchanged.  ``BaseException`` is caught (not just
    ``Exception``) so that a ``KeyboardInterrupt`` on a long run is still recorded -- an
    interrupted sweep is exactly the situation in which a run quietly disappears.

    Example::

        with open_run(cfg) as run:
            ...
            run.log(oos_mse=float(mse))

    Args:
        cfg: the run's configuration; its hash names the directory.
        stage: one of :data:`LEDGER_STAGES` -- what this row *is* (§8.2).  It defaults to
            ``"unstaged"`` rather than being required, so that adding the column cannot
            silently retag anything: a caller that has not been updated keeps saying "nobody
            declared what this was", which is true and is not ``"final"``.  Any experiment
            whose rows go into the shared ledger must pass it; a pilot that does not is
            indistinguishable from a result, which is the failure this column exists for.
        root: runs root; defaults to ``<project>/runs``.  Point at a tmp dir in tests.
        ledger: markdown ledger to append to; defaults to ``<project>/RESULTS_LEDGER.md``.

    Raises:
        ValueError: if ``stage`` is not in :data:`LEDGER_STAGES`.
    """
    if stage not in LEDGER_STAGES:
        raise ValueError(f"stage={stage!r} must be one of {LEDGER_STAGES}")
    run = Run(
        cfg=cfg,
        dir=_unique_dir(run_dir_for(cfg, root)),
        ledger_path=Path(ledger),
        git=git_provenance(),
        started_utc=_utc_now(),
        stage=stage,
    )
    run.dir.mkdir(parents=True)
    run.path("config.json").write_text(cfg.to_json(), encoding="utf-8")
    run.save_json("meta.json", _meta(run, status="running", finished_utc=None))

    status = "ok"
    try:
        yield run
    except BaseException as exc:
        status = f"raised:{type(exc).__name__}"
        run.metrics.setdefault("error", str(exc)[:_MAX_ERROR_CHARS] or type(exc).__name__)
        raise
    finally:
        run.save_json("metrics.json", run.metrics)
        run.save_json("meta.json", _meta(run, status=status, finished_utc=_utc_now()))
        _append_row(run, status)


# ---------------------------------------------------------------------------
# The reported test set (§8.3)
# ---------------------------------------------------------------------------


class TestSetReuseError(RuntimeError):
    """Raised when a configuration tries to spend its test evaluation twice (§8.3)."""


def claim_test_eval(
    cfg: RunConfig,
    *,
    run_dir: str | Path | None = None,
    note: str = "",
    registry: str | Path = TEST_CLAIMS_ROOT,
) -> Path:
    """Claim this configuration's **one** evaluation on the reported test set (§8.3).

    §8.3 allows all tuning on the validation split and one final evaluation per configuration
    on the reported set.  The second half is a fact about the project's history, not about a
    seed, so it cannot live in :mod:`mpinde.core.seeding`: this function records the claim and
    :func:`mpinde.core.seeding.split_context` refuses ``split="test"`` without the receipt it
    returns.

    Atomic by construction: the claim is an ``O_EXCL`` file create keyed on
    ``cfg.config_hash()``, so two processes racing on the same configuration cannot both win
    -- one gets the file, the other gets :class:`TestSetReuseError`.  There is deliberately no
    ``force`` argument, for the same reason there is no ``success`` argument on
    :func:`open_run` (module docstring): an override is a one-line edit away from turning
    "evaluate until it looks good" into a legal operation.  Releasing a claim means deleting
    the file by hand, which is visible in a diff and has to be justified in
    the preregistration record.

    What "a configuration" means here is exactly ``cfg.config_hash()``: seed included, since
    each seed replicate is its own run and gets its own single test evaluation.  Two configs
    differing only in ``notes`` are two claims -- the hash is the identity everywhere else in
    this module, and making this one place cleverer would put the two out of step.

    Args:
        cfg: the configuration about to be evaluated on the reported set.
        run_dir: the run directory whose model is being evaluated, recorded in the claim so
            the number traces back to the checkpoint that produced it (§8.1).
        note: free text stored with the claim (which table this feeds, say).
        registry: directory of claims; defaults to :data:`TEST_CLAIMS_ROOT`.  Point at a tmp
            dir in tests.

    Returns:
        Path of the claim file.  Pass it to
        ``mpinde.core.seeding.split_context("test", claim=...)``.

    Raises:
        TestSetReuseError: if this configuration has already been evaluated on the test set.
    """
    directory = Path(registry)
    directory.mkdir(parents=True, exist_ok=True)
    claim = directory / f"{cfg.config_hash()}.json"
    payload = json.dumps(
        {
            "config_hash": cfg.config_hash(),
            "name": cfg.name,
            "method": cfg.method,
            "system": cfg.system,
            "seed": cfg.core.seed,
            "claimed_utc": _utc_now(),
            "run_dir": None if run_dir is None else str(run_dir),
            "git": asdict(git_provenance()),
            "argv": sys.argv,
            "note": note,
        },
        indent=2,
        sort_keys=True,
    )
    try:
        with claim.open("x", encoding="utf-8") as handle:
            handle.write(payload)
    except FileExistsError:
        raise TestSetReuseError(
            f"{cfg.name} ({cfg.config_hash()[:12]}, seed {cfg.core.seed}) has already been "
            f"evaluated on the reported test set; the claim is {claim}. §8.3 allows one "
            "final evaluation per configuration -- a second one is tuning on the test set "
            "whatever it is called. Evaluate on the validation split "
            "(`split_context(\"val\")`), or change the configuration, which changes the hash "
            "and is therefore a different configuration."
        ) from None
    return claim


# ---------------------------------------------------------------------------
# Reading back
# ---------------------------------------------------------------------------

# Split on unescaped pipes only, so a metric string containing "|" survives the round trip.
_CELL_SPLIT = re.compile(r"(?<!\\)\|")


def read_ledger(ledger: str | Path = LEDGER_PATH) -> list[dict[str, Any]]:
    """Parse the ledger back into records; ``metrics`` comes back as a dict.

    This is the only supported way for paper tables to consume the ledger (§7: tables are
    generated, never hand-typed).  Malformed rows are skipped rather than raising, because
    the ledger is append-only and hand-annotatable prose: a human note between tables must
    not break every downstream table build.
    """
    path = Path(ledger)
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        cells = [_md_uncell(c.strip()) for c in _CELL_SPLIT.split(stripped)[1:-1]]
        if len(cells) == len(LEDGER_COLUMNS) - 1:
            # Written before the ``stage`` column existed.  §8.7 forbids losing a row, so an
            # older row is read rather than skipped -- and is read as "nobody said what this
            # was", never as ``"final"``.
            cells.insert(_STAGE_INDEX, "unstaged")
        if len(cells) != len(LEDGER_COLUMNS) or tuple(cells) == LEDGER_COLUMNS:
            continue  # header row, or a table with a different shape
        if all(set(c) <= {"-", ":"} for c in cells):
            continue  # markdown alignment rule
        record: dict[str, Any] = dict(zip(LEDGER_COLUMNS, cells, strict=True))
        try:
            record["metrics"] = json.loads(record["metrics"])
            record["seed"] = int(record["seed"])
        except (json.JSONDecodeError, ValueError):
            continue
        records.append(record)
    return records
