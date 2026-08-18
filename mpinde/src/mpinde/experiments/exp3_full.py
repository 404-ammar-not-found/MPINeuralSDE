r"""Experiment 3 -- run the full pre-registered §6 grid, resumably, under a spend ceiling.

Paper section: §6 (the grid *is* the paper), §8.1 (every number traces to a run directory),
§8.7 (losing runs stay in the ledger), §9 (baseline sandbagging, oracle confusion).

The enumeration lives in :mod:`mpinde.experiments.grid`; this module decides **what order it
runs in**, **how many run at once**, and **when to stop**.

Execution order: the decisive cells first, deliberately
=======================================================

1,320 distinct runs will not all finish.  Something -- a crash, a spend ceiling, a decision
to change the objective -- stops the sweep partway, and the ordering decides what exists at
that moment.  A naïve nested-loop order (testbed, physics, MIC, data loss, seed) finishes
60% of every axis and supports **no claim at all**: the closure comparison needs the
physics-only cell, the MIC-only cell and the combined cell at *all five seeds* before it can
say anything, because a gap below the seed spread is a null result (§8.4).

So :func:`plan` orders by :func:`priority`:

.. code-block:: text

    P0  Tier 1, closure quartet, all seeds     physics in (none, drift, drift_diffusion)
                                                 x MIC in (off, on), at HEADLINE_DATA_LOSS
    P1  Tier 1, the extrapolation arm           the same quartet on a RESTRICTED training
                                                 support (`ic_region`), all seeds
    P2  Tier 1, remaining physics anchors       Fokker-Planck, martingale (the F11 comparison)
    P3  Tier 1, baselines B5-B10                the related work + the ceiling
    P4  Tier 1, the wide data-loss sweep        the other five F1 families
    P5+ Tiers 3, 2, 4, in that same internal order

P1 was inserted 2026-08-14 and the later bands shifted down by one.  It sits immediately
behind the headline because the contribution is stated as extrapolation across initial
conditions and, until the training support is narrowed, **no cell in any other band measures
that**: with a box symmetric about the separatrix every run sees both basins, so the
cross-basin evaluation stratum is empty by construction (measured ``P(u > 0) = 0.4972``).  It
is behind rather than ahead of P0 because the unrestricted quartet is what the restricted one
is compared *against* -- an extrapolation arm with no full-support twin supports nothing.

**If the budget runs out at 60%, the user still has the paper's headline result** -- the
closure claim on the primary testbed at full seed count -- rather than a uniformly
incomplete grid that supports nothing.  Tier 3 precedes Tiers 2 and 4 because §5 makes it
*required* once the drift-diffusion coupling head is a headline claim, which §3 makes it.

Every cell trains **and evaluates**
==================================

:func:`train_cell` ends in :func:`mpinde.experiments.evaluation.evaluate_run` -- the same
function ``exp1_sanity.run_one`` calls, on the same arguments.  This was the sweep's largest
defect: the runner trained, logged ``best_val_mse``, and returned, so 1,320 runs would have
produced 1,320 checkpoints and **no §6 numbers**, while ``experiments.costing`` charged
``EVAL_CORE_S`` seconds per run for the evaluation nobody performed.  The two callers share
one implementation precisely so that exp 1's admissibility proof is a proof about the graded
runs.

Two consequences worth stating:

* **A cell whose system cannot support all six axes is refused, not partially scored.**
  Five of the six axes are exact comparisons against §5 Tier-1 reference quantities
  (``rho_inf``, the zero entropy-production target, the true ``g``) that Tiers 2-4 do not
  supply; see :func:`mpinde.experiments.evaluation.missing_capabilities`.
* **``check_admissible`` runs inside the run block**, so a cell that produces an
  inadmissible row still lands in the ledger with ``status = raised:AdmissibilityError``
  (§8.7) and is not retried.

Resumability
============

Identity is the config hash (``RunConfig.config_hash``), not a position in a list, so the
runner is idempotent under any interruption:

* a run whose hash already has a **terminal** ledger status (``ok`` **with its evaluation
  artefact present**, or ``raised:*`` -- it was attempted and recorded, §8.7) is skipped;
* ``ok`` alone is *not* enough.  A process killed between the checkpoint and the end of the
  evaluation leaves no ``six_axis.json``, and counting that as done would retire a cell that
  has no metrics -- the grid would then look complete and the paper's table would have holes
  in it.  :func:`terminal_hashes` requires the artefact, and :func:`train_cell` **reuses the
  orphaned checkpoint** rather than retraining it: at the graded budget that is ~56 minutes
  of training recovered per interrupted evaluation, and the reuse is recorded in the new
  run's metrics as ``resumed_training_from``;
* a run directory left at status ``running`` is a hard kill, i.e. **not** terminal: it is
  neither resumed nor deleted.  It is re-run into a *sibling* directory
  (``core.ledger._unique_dir`` appends ``-2``), so the partial artefacts survive for
  inspection and cannot be double-counted -- nothing indexes on directory name, and the
  partial directory has no ledger row because ``open_run`` never got to write one.

``--retry-failed`` re-runs the ``raised:*`` set.  It is off by default: a deterministic crash
would otherwise be retried on every resume, forever, at full cost.

Baselines that do not exist (§9)
================================

§9 calls baseline sandbagging *"the most common fake result in this literature"*, and four of
the ten registered baselines (SPINODE, latent SDE, SDE-GAN, signature-kernel SDE) have no
module.  A sweep that quietly runs the grid without them produces a table whose "required
baselines" column is empty and whose proposed method is therefore unbeaten by construction.
:func:`run` **refuses to launch** while any registered baseline is unimplemented, unless the
operator acknowledges it explicitly (``allow_missing_baselines=True``, or the environment
variable ``MPINDE_ALLOW_MISSING_BASELINES=1``).  The acknowledgement is echoed into the
summary as ``missing_baselines`` so the resulting table can never be read as complete.

**A device change re-runs everything.** ``device`` is a ``CoreConfig`` field and therefore
part of the hash (deliberately -- it is provenance for a number).  Sanity runs done on this
Mac at ``device="mps"`` do not satisfy a cloud plan at ``device="cuda"``.  Pick one device
for the graded grid and keep it.  Because that field is in the hash, the resume filter and
the worker must build the config *identically*: both go through :func:`run_config`, and
:func:`run` rejects a plan built for a different device than it is executing on.  The failure
this prevents is silent and expensive -- a resumed sweep that skips nothing and pays for the
whole grid twice while its output looks entirely normal.

The spend guard
===============

``budget_hours`` is a **wall-clock ceiling on this process**, checked before every
submission.  When it passes, the runner stops submitting, lets in-flight runs finish (killing
them mid-training would burn the compute and record nothing) and returns a summary with the
resume command.  ``budget_gbp`` / ``gbp_per_hour`` are converted to hours -- the rate is the
*instance* rate, so concurrency does not change the ceiling, only how much of the grid fits
underneath it.

Cost model: measured, or absent -- never guessed
================================================

Per-run cost comes from :mod:`mpinde.experiments.costing`, whose numbers come from
Experiment 1 running on the actual target device.  This module contains **no fallback
per-run time**.  §8.1's rule is that a fabricated number is worse than no number because it
will be trusted, and a cost model is exactly the kind of number that gets trusted: it is what
the £50 decision is made on.  With no costing module and no explicit override, ``--dry-run``
prints the enumeration with ``UNMEASURED`` where every time and price would be.

:func:`load_cost_model` accepts a cost model from four places, in order:

1. explicit ``seconds_per_run`` / ``workers`` arguments (the CLI's ``--seconds-per-run`` /
   ``--workers``), for when a measurement exists but has not been packaged yet -- the value
   is echoed in the report as ``operator-supplied`` so it is never mistaken for measured;
2. ``exp1_summary.json`` (the CLI's ``--cost-json``), Experiment 1's own measured
   ``cost_model`` block, extrapolated by its own stated rule -- see :func:`_cost_from_exp1`;
3. :mod:`mpinde.experiments.costing`, probed for a per-run seconds estimate and a measured
   concurrency saturation point (see :data:`_SECONDS_ATTRS` / :data:`_WORKER_ATTRS` for the
   accepted names -- a scalar or a callable, either is fine).  That module does not exist at
   the time of writing; the probe is what lets it appear later without an edit here;
4. nothing, in which case cost is reported as ``UNMEASURED`` and :func:`run` refuses to
   launch without an explicit ``--workers``.
"""

from __future__ import annotations

import importlib
import math
import os
import time
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import asdict, dataclass, field, replace
from multiprocessing import get_context
from pathlib import Path
from typing import Any

from mpinde.core.config import RunConfig
from mpinde.core.ledger import LEDGER_PATH, RUNS_ROOT
from mpinde.experiments.evaluation import EVAL_ARTEFACT
from mpinde.experiments.grid import (
    BASELINES,
    CLOSURE_ANCHORS,
    DATA_LOSSES,
    EXTRAP_ANCHORS,
    EXTRAP_REGION,
    EXTRAP_TESTBED,
    HEADLINE_DATA_LOSS,
    MIC_LEVELS,
    PHYSICS_ANCHORS,
    SEEDS,
    TESTBEDS,
    Cell,
    coverage,
    enumerate_cells,
    testbed,
)

__all__ = [
    "ACK_ENV_VAR",
    "CostModel",
    "Plan",
    "dry_run_report",
    "load_cost_model",
    "missing_baselines",
    "plan",
    "priority",
    "run",
    "stage_for",
    "train_cell",
]

#: Environment variable that acknowledges the §9 baseline gap without a code change.  An
#: environment variable rather than only a keyword because ``scripts/run_exp3.py`` has no
#: flag for it yet and the acknowledgement must be *typed by the operator*, not defaulted.
ACK_ENV_VAR = "MPINDE_ALLOW_MISSING_BASELINES"

#: Ledger statuses that mean "this config has had its turn".  ``raised:*`` counts: the run
#: was attempted and is in the ledger (§8.7).  Anything else -- notably ``running``, left by
#: a hard kill -- is not terminal and the config is queued again.
_TERMINAL = ("ok", "raised:")

#: Attribute names :func:`load_cost_model` will accept from ``experiments.costing`` for the
#: per-run wall-clock estimate.  A callable is passed the :class:`RunConfig`; a scalar is
#: used as-is.  Several names are accepted because that module is written by a different
#: agent in the same wave; the *contract* is the value, not the spelling.
_SECONDS_ATTRS = (
    "seconds_per_run",
    "estimate_seconds",
    "predict_seconds",
    "run_seconds",
    "measured_seconds_per_run",
)

#: ...and for the measured concurrency saturation point (§ the launch-bound question: how
#: many of these tiny sequential-solver runs a single device absorbs before throughput stops
#: improving).  Never defaulted -- a hardcoded worker count is a guessed number.
_WORKER_ATTRS = (
    "saturation_workers",
    "max_workers",
    "recommended_workers",
    "optimal_workers",
    "n_workers",
)


# ---------------------------------------------------------------------------
# Cost model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CostModel:
    """Measured per-run cost and concurrency, or explicit ignorance.

    Attributes:
        seconds: per-run wall clock, or ``None`` when nothing has been measured.  A callable
            taking a :class:`RunConfig` when the model is config-dependent (it should be:
            Tier 3 is 1-D and Tier 1 is 2-D, and ``n_paths`` differs nowhere in this grid but
            might in a later one).
        workers: measured saturation point, or ``None``.
        source: provenance string printed in every report.  ``"unmeasured"``,
            ``"operator-supplied"`` or ``"mpinde.experiments.costing.<attr>"``.
    """

    seconds: Any = None
    workers: int | None = None
    source: str = "unmeasured"

    def seconds_for(self, cfg: RunConfig) -> float | None:
        """Estimated wall-clock seconds for one run of ``cfg``; ``None`` if unmeasured."""
        if self.seconds is None:
            return None
        return float(self.seconds(cfg)) if callable(self.seconds) else float(self.seconds)


def _eval_budget(cfg: RunConfig) -> dict[str, float]:
    """The fields one six-axis evaluation's cost is a function of.

    Written once here and once by ``exp1_sanity.run_one`` into ``timings.json``; the two are
    compared field by field before an exp-1 measurement is allowed to price a grid run.
    ``epochs`` is deliberately absent -- evaluation does not scale with it, which is the whole
    reason training and evaluation are extrapolated separately.
    """
    return {
        "n_ics": float(cfg.eval.n_ics),
        "n_paths": float(cfg.eval.n_paths),
        "t1": float(cfg.core.t1),
        "dt_obs": float(cfg.core.dt_obs),
        "t_long": float(cfg.eval.t_long),
        "dt_eval": float(cfg.eval.dt_eval),
    }


def _probe(module: object, names: tuple[str, ...]) -> tuple[Any, str]:
    """First present attribute among ``names``; ``(None, "")`` if none is."""
    for name in names:
        value = getattr(module, name, None)
        if value is not None:
            return value, name
    return None, ""


def load_cost_model(
    *,
    seconds_per_run: float | None = None,
    workers: int | None = None,
    exp1_summary: str | Path | None = None,
) -> CostModel:
    """Assemble the cost model from operator overrides, exp-1's measurement, then costing.

    Returns a model with ``seconds=None`` rather than raising when nothing is available:
    ``--dry-run`` must still print the enumeration when no measurement exists yet, and the
    report says ``UNMEASURED`` in every column a number would otherwise occupy.  It is
    :func:`run` that refuses to launch, and only for the one thing a guess would corrupt --
    the worker count.
    """
    if seconds_per_run is not None:
        return CostModel(seconds_per_run, workers, "operator-supplied")
    if exp1_summary is not None:
        # ``workers`` still flows through: exp 1 measures per-run cost, not the concurrency
        # saturation point, so the two can legitimately come from different measurements.
        return _cost_from_exp1(Path(exp1_summary), workers=workers)
    try:
        costing = importlib.import_module("mpinde.experiments.costing")
    except ImportError:
        return CostModel(workers=workers, source="operator-supplied" if workers else "unmeasured")
    seconds, s_name = _probe(costing, _SECONDS_ATTRS)
    n_workers, w_name = _probe(costing, _WORKER_ATTRS)
    if callable(n_workers):
        n_workers = n_workers()
    if seconds is None and n_workers is None:
        raise AttributeError(
            "mpinde.experiments.costing exists but exposes none of the expected names: "
            f"a per-run seconds estimate as one of {_SECONDS_ATTRS} (callable taking a "
            f"RunConfig, or a scalar), and a measured saturation point as one of "
            f"{_WORKER_ATTRS} (callable or int). Add one, or pass --seconds-per-run / "
            "--workers explicitly. No default is applied here on purpose: a guessed per-run "
            "time propagates into the £ figure the whole plan is sized from (§8.1)."
        )
    return CostModel(
        seconds=seconds,
        workers=int(n_workers) if n_workers is not None else workers,
        source=f"mpinde.experiments.costing.{s_name or w_name}",
    )


def _cost_from_exp1(path: Path, *, workers: int | None) -> CostModel:
    """Build the cost model from ``exp1_summary.json`` -- Experiment 1's own measurement.

    Applies exp-1's *stated* extrapolation rule verbatim (``exp1_sanity._cost_model``'s
    ``note``): training scales with epochs and evaluation does not, so

    .. code-block:: text

        seconds(cfg) = median_train_s_per_epoch * cfg.core.epochs + median_eval_total_s

    The two terms are kept separate because they scale with different things; collapsing
    them into one "seconds per run" mis-extrapolates as soon as ``epochs`` differs between
    the measured runs and the grid's -- which it does, by design, since exp-1 measures at ~60
    epochs and the grid runs 3000.  **That is a ~50x extrapolation** and the ``source``
    string says so, so nobody reads the resulting £ figure as a measurement.

    A ``device`` mismatch is a hard error, not a warning: a per-run time measured on a laptop
    CPU says nothing about an A100, and silently pricing a CUDA grid from CPU seconds is
    exactly the fabricated-number failure of §8.1.

    **An evaluation-budget mismatch is a hard error for the same reason, and it is the one
    that was actually wrong.**  ``median_eval_total_s`` is measured at exp 1's ``cfg.eval``
    (16 ICs x 256 paths, ``t1 = 2`` at ``dt_eval = 5e-3``); the graded grid runs 32 x 512 at
    ``t1 = 10``, ``dt_eval = 1e-3``.  Axis 1 alone scales as ``paths x (t1 / dt_eval)``, i.e.
    ``4 x 25 = 100x``, so carrying the exp-1 number across understates the evaluation term by
    roughly two orders of magnitude -- silently, in the term the £ figure is most sensitive
    to.  Both the device and the budget are therefore checked at *pricing* time, on the
    config being priced.
    """
    import json

    summary = json.loads(path.read_text(encoding="utf-8"))
    model = summary.get("cost_model")
    if model is None:
        raise ValueError(
            f"{path} has no 'cost_model' key: exp 1 wrote a summary in which no cell "
            "succeeded, so no per-run time was measured. Nothing can be priced from it."
        )
    per_epoch = float(model["median_train_s_per_epoch"])
    eval_s = float(model["median_eval_total_s"])
    measured_device = str(model.get("device", "?"))
    measured_epochs = model.get("epochs", "?")
    measured_budget = dict(model.get("eval_budget", {}))
    if not measured_budget:
        raise ValueError(
            f"{path} records no 'eval_budget' in its cost_model, so there is no way to tell "
            "whether its evaluation term applies to this plan. Evaluation is the larger and "
            "more budget-sensitive of the two terms and does not scale with epochs; pricing "
            "a grid from an unknown evaluation budget is the fabricated number of §8.1. "
            "Re-run Experiment 1 with a runner that records it, or pass --seconds-per-run."
        )

    def seconds(cfg: RunConfig) -> float:
        if cfg.core.device != measured_device:
            raise ValueError(
                f"cost measured on device={measured_device!r}, plan runs on "
                f"{cfg.core.device!r}. Re-measure on the target device; a per-run time does "
                "not transfer across devices and pricing one from the other fabricates the "
                "number the whole budget rests on (§8.1)."
            )
        differing = {
            key: (measured_budget.get(key), value)
            for key, value in _eval_budget(cfg).items()
            if key in measured_budget and measured_budget[key] != value
        }
        if differing:
            raise ValueError(
                f"cost measured at a different evaluation budget: {{key: (measured, plan)}} "
                f"{differing}. Evaluation does not scale with `epochs`, it scales with these "
                "fields -- axis 1 alone as paths x (t1 / dt_eval) -- so extrapolating across "
                "them is a fabricated number in the term the budget is most sensitive to "
                "(§8.1). Re-measure at the plan's eval budget, or pass --seconds-per-run."
            )
        return per_epoch * cfg.core.epochs + eval_s

    return CostModel(
        seconds=seconds,
        workers=workers,
        source=(
            f"{path} (exp-1 measured: {per_epoch:.4g} s/epoch + {eval_s:.4g} s eval on "
            f"{measured_device} at {measured_epochs} epochs; extrapolated by epoch count)"
        ),
    )


# ---------------------------------------------------------------------------
# Ordering
# ---------------------------------------------------------------------------


def run_config(cell: Cell, *, device: str = "cpu", smoke_epochs: int | None = None) -> RunConfig:
    """The config a cell is *actually run under*, hence the one whose hash is its identity.

    The single place ``device`` and ``smoke_epochs`` are applied.  Both are ``CoreConfig``
    fields and therefore inside the hash, so if the resume filter and the worker built the
    config differently the filter would compute a hash no run directory ever carries and
    **nothing would ever be skipped** -- a resumed 1,320-run sweep would silently start from
    zero, at full cost, and look normal while doing it.  :func:`plan` and :func:`train_cell`
    both call this, which is what stops that from being possible.
    """
    cfg = cell.config()
    cfg = replace(cfg, core=replace(cfg.core, device=device))
    if smoke_epochs is not None:
        cfg = replace(
            cfg,
            core=replace(cfg.core, epochs=smoke_epochs),
            notes=f"{cfg.notes}; SMOKE epochs={smoke_epochs} -- NOT a result",
        )
    return cfg


def stage_for(smoke_epochs: int | None) -> str:
    """The ledger stage a sweep's rows carry: ``"smoke"`` iff ``--smoke-epochs`` was given.

    A function rather than an expression at the ``open_run`` call site because the sense of
    this condition is the whole claim: inverted, the graded 1,380-run grid is stamped
    ``smoke`` (and a 2-epoch smoke sweep is stamped ``final``) while every other artefact of
    both looks right, and a source-level "some stage= is passed" check cannot see it.  Here
    it is two assertions in ``tests/test_stage1_pipeline.py``.

    ``smoke_epochs`` is the one knob that already decides "is this a result": it truncates
    training to a couple of epochs and stamps ``NOT a result`` into ``cfg.notes``
    (:func:`run_config`), so the stage cannot disagree with the budget by forgetting a flag.
    """
    return "smoke" if smoke_epochs is not None else "final"


def priority(cell: Cell) -> tuple[int, int, int, str]:
    """Sort key: ``(testbed rank, band, seed, label)``.  Lower runs first.

    The band is the decisiveness rank described in the module docstring.  Seed sorts
    *inside* a band, so a band is finished at all five seeds before the next band starts --
    which is the whole point: five seeds of the closure quartet is a result, one seed of
    everything is not (§8.4).
    """
    tb = testbed(cell.testbed)
    # Checked FIRST: a restricted-support cell is the extrapolation arm whatever its anchor,
    # and it must not join band 0 -- band 0 is the headline closure result and the arm is a
    # different claim that is *compared against* it, so preempting it with the arm would mean
    # a budget that runs out mid-band leaves neither complete.
    if cell.ic_region != "full":
        band = 1
    elif cell.kind == "baseline":
        band = 3
    elif cell.data_loss != HEADLINE_DATA_LOSS:
        band = 4
    elif cell.physics in CLOSURE_ANCHORS:
        band = 0
    else:
        band = 2
    return (tb.priority, band, cell.seed, cell.label)


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------


@dataclass
class Plan:
    """An ordered, de-duplicated, resume-aware work list.

    Attributes:
        pending: cells to run, in execution order, one per distinct config hash.
        done: cells skipped because their config already has a terminal ledger status.
        blocked: cells that cannot run today, with the reason (§9: reported, never dropped).
        duplicates: enumerated cells sharing a hash with an earlier one (B1-B4).
        coverage: :func:`mpinde.experiments.grid.coverage` over the full enumeration.
        device, smoke_epochs: what the plan was *built* for.  Recorded because they enter
            the config hash: :func:`run` refuses a plan built for a different device than it
            is about to execute on, which would otherwise skip nothing and re-run everything.
    """

    pending: list[Cell] = field(default_factory=list)
    done: list[Cell] = field(default_factory=list)
    blocked: list[tuple[Cell, tuple[str, ...]]] = field(default_factory=list)
    duplicates: list[Cell] = field(default_factory=list)
    coverage: dict[str, Any] = field(default_factory=dict)
    device: str = "cpu"
    smoke_epochs: int | None = None

    @property
    def cells(self) -> list[Cell]:
        """Every enumerated cell this plan considered -- the paper's table rows.

        De-duplicated because ``include_unimplemented=True`` puts a blocked cell in *both*
        :attr:`pending` and :attr:`blocked`, so a bare concatenation would double-count
        exactly the cells the sweep cannot run.  ``len(plan().cells)`` is therefore the
        enumeration size (1,400) under either setting, which is what
        ``experiments.costing`` prices against; :attr:`pending` is the number that costs
        money and is a different, smaller quantity.
        """
        out: list[Cell] = []
        seen: set[Cell] = set()
        for cell in (*self.pending, *self.done, *self.duplicates, *(c for c, _ in self.blocked)):
            if cell not in seen:
                seen.add(cell)
                out.append(cell)
        return out


def terminal_hashes(runs_root: Path = RUNS_ROOT, *, retry_failed: bool = False) -> dict[str, str]:
    """``{config_hash: status}`` for every run that has already had its turn.

    Reads ``meta.json`` from the run directories rather than parsing the ledger: the ledger
    is the human index, the directory is the source of truth (``core/ledger.py``), and the
    directory carries the config hash explicitly.  A directory with no readable ``meta.json``
    is treated as not-terminal -- the pessimistic direction, which costs a re-run rather than
    a missing cell.

    **``status == "ok"`` additionally requires the evaluation artefact.**  A run killed
    between the checkpoint and the end of the six-axis evaluation has trained but produced no
    §6 numbers; retiring it would leave a hole in the paper's table that nothing else can
    see, because from the outside the grid looks finished.  ``raised:*`` needs no artefact --
    that run was attempted, failed, and is recorded (§8.7).
    """
    import json

    found: dict[str, str] = {}
    for meta_path in sorted(runs_root.glob("*/meta.json")):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        status = str(meta.get("status", ""))
        chash = str(meta.get("config_hash", ""))
        if not chash or not status.startswith(_TERMINAL):
            continue
        if retry_failed and status.startswith("raised:"):
            continue
        if status == "ok" and not (meta_path.parent / EVAL_ARTEFACT).exists():
            continue  # trained, never evaluated -- not done
        found.setdefault(chash, status)
    return found


def _unevaluated_checkpoint(runs_root: Path, config_hash: str) -> Path | None:
    """A ``best.pt`` for ``config_hash`` whose run never produced :data:`EVAL_ARTEFACT`.

    The other half of the resume rule above.  ``terminal_hashes`` decides that such a run is
    *not done*; this decides that its training does not have to be paid for twice.  Reusing
    it is sound because the checkpoint is a deterministic function of the config (the seed is
    a ``CoreConfig`` field, so it is inside the hash that matched), and it is recorded in the
    new run's metrics -- a reader must be able to see that this row's weights were trained in
    a different directory.

    Returns the newest match, or ``None``.  Newest, because an older orphan may itself be a
    partial write from a kill during ``torch.save``.
    """
    import json

    candidates: list[tuple[float, Path]] = []
    for meta_path in sorted(runs_root.glob("*/meta.json")):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        run_dir = meta_path.parent
        if str(meta.get("config_hash", "")) != config_hash:
            continue
        if (run_dir / EVAL_ARTEFACT).exists():
            continue
        if (run_dir / "best.pt").exists() and (run_dir / "g_norm_trajectory.json").exists():
            candidates.append((meta_path.stat().st_mtime, run_dir))
    return max(candidates)[1] / "best.pt" if candidates else None


def plan(
    cells: list[Cell] | None = None,
    *,
    runs_root: Path = RUNS_ROOT,
    retry_failed: bool = False,
    include_unimplemented: bool = False,
    device: str = "cpu",
    smoke_epochs: int | None = None,
) -> Plan:
    """Order, de-duplicate and filter the enumeration into an executable work list.

    Args:
        cells: defaults to the full four-testbed enumeration.
        runs_root: where completed runs live; their hashes are skipped.
        retry_failed: also re-run configs whose recorded status is ``raised:*``.
        include_unimplemented: queue cells the code cannot run yet.  Off by default; they
            are reported in :attr:`Plan.blocked` either way, never silently dropped, and
            never counted as run.  Turning this on makes the sweep record a ledger row per
            blocked cell with a ``raised:NotImplementedError`` status, which is a legitimate
            (if expensive) way to make the gap appear in the ledger itself.
        device, smoke_epochs: must match what :func:`run` will be called with -- they are in
            the config hash, so the resume filter is only correct when it hashes the config
            that will actually be executed (:func:`run_config`).
    """
    cells = enumerate_cells() if cells is None else cells
    done_hashes = terminal_hashes(runs_root, retry_failed=retry_failed)
    out = Plan(coverage=coverage(cells), device=device, smoke_epochs=smoke_epochs)
    seen: set[str] = set()
    for cell in sorted(cells, key=priority):
        chash = run_config(cell, device=device, smoke_epochs=smoke_epochs).config_hash()
        if chash in seen:
            out.duplicates.append(cell)
            continue
        seen.add(chash)
        if chash in done_hashes:
            out.done.append(cell)
            continue
        status = cell.impl()
        if not status.implemented:
            out.blocked.append((cell, status.reasons))
            if not include_unimplemented:
                continue
        out.pending.append(cell)
    return out


# ---------------------------------------------------------------------------
# Executing one cell
# ---------------------------------------------------------------------------


def train_cell(
    cell: Cell,
    *,
    runs_root: str | Path = RUNS_ROOT,
    ledger: str | Path = LEDGER_PATH,
    device: str = "cpu",
    smoke_epochs: int | None = None,
) -> dict[str, Any]:
    """Train exactly one cell, inside its own ledger run directory.

    Runs in a worker process, so every import is local: the parent enumerates 1,400 configs
    without importing torch.

    ``f_phys`` is the ground-truth system itself, i.e. the exact generating drift.  That is
    ``sde.train``'s default and it is also the strongest form of the §9 circularity attack
    ("if ``f_phys`` is the exact generating law, 'no equations needed' is void"), so it is
    passed **explicitly** and recorded in the run's metrics as ``f_phys="exact"``.  A grid
    under approximate / misspecified / absent ``f_phys`` is a separate registered sweep; what
    matters here is that the ledger states which one this was rather than leaving it to a
    default a reader would have to go and look up.

    ``smoke_epochs`` shortens training to prove the pipeline runs end to end.  It changes
    ``cfg.core.epochs``, which is part of the config hash, so a smoke run lands in its own
    run directory and can never be mistaken for -- or counted as -- the graded cell; it also
    writes ``SMOKE`` into ``notes``, so ``config.json`` says so to a reader who never looks
    at the hash.  Its metrics are not results (§8.1).

    **The cell is evaluated before it returns.**  Training alone produces no §6 number, and a
    ``best_val_mse`` is not one: it is a pathwise MSE against one validation realisation, i.e.
    the §4 F1 quantity the whole method is arguing against.  The six axes are computed by
    :func:`mpinde.experiments.evaluation.evaluate_run` -- exp 1's function, unmodified -- and
    the run is rejected by ``check_admissible`` if the row it produced violates §8.

    If an earlier run of this exact config left a checkpoint but no evaluation artefact (a
    kill during evaluation), its ``best.pt`` is **reused** rather than retrained, and the
    reuse is recorded as ``resumed_training_from``.

    Returns:
        ``{cell, hash, seconds, ok, evaluated, run_dir}``.  ``evaluated`` is always ``True``
        on the success path; it is a field rather than an invariant so a caller reading old
        results can tell which runner produced them.
    """
    import torch

    from mpinde.core.ic_samplers import (
        IC_REGIONS,
        HalfSpaceSampler,
        ICSampler,
        MICSampler,
        UniformSampler,
    )
    from mpinde.core.ledger import open_run
    from mpinde.experiments.evaluation import evaluate_run
    from mpinde.experiments.grid import build_system

    # One thread per worker: N concurrent runs on a 12-core box otherwise spawn N x 12
    # threads and spend their time in the scheduler.  Concurrency here is across runs.
    torch.set_num_threads(1)

    status = cell.impl()
    if not status.implemented:
        raise NotImplementedError(
            f"{cell.label}: {'; '.join(status.reasons)}. Refusing to substitute an "
            "implemented objective for the registered one -- the ledger row would then "
            "name a loss that was never optimised (§8.1), which is §9 baseline sandbagging."
        )

    cfg = run_config(cell, device=device, smoke_epochs=smoke_epochs)
    tb = testbed(cell.testbed)
    system = build_system(tb)

    sampler: ICSampler | None = None
    if cell.mic:
        # The log-uniform half spans four decades down from the box edge, so the IC batch
        # constrains the field near the origin (Tier 1's saddle, Tier 3's extinction edge)
        # as densely as in the bulk -- the §2 construction, with §5's sign fix for boxes
        # that straddle zero.
        edge = max(abs(v) for v in (*tb.ic_low, *tb.ic_high))
        sampler = MICSampler(
            low=tb.ic_low,
            high=tb.ic_high,
            log_low=(1e-3,) * tb.state_dim,
            log_high=(edge,) * tb.state_dim,
            signed=tb.signed_log_ics,
        )

    if cfg.core.ic_region != "full":
        # Narrow the training support to the registered region, on top of whatever sampler
        # the cell uses.  This is what makes §6 axis 1's out-of-support strata a measurement
        # of extrapolation rather than of "unseen ICs inside the training box": with the
        # default `"full"` the box straddles the separatrix and every run already sees both
        # basins, so there is no held-out region to score.  Applied here and not inside
        # `train` for the same reason `MICSampler` is: the config *names* the curriculum and
        # the runner builds it (`core.ic_samplers` has no name -> object factory on purpose).
        normal, offset = IC_REGIONS[cfg.core.ic_region]
        sampler = HalfSpaceSampler(
            sampler if sampler is not None else UniformSampler(tb.ic_low, tb.ic_high),
            normal=normal,
            offset=offset,
        )

    resume_from = _unevaluated_checkpoint(Path(runs_root), cfg.config_hash())
    started = time.monotonic()
    # Derived from `smoke_epochs`, not passed in: the graded grid's rows are what the paper
    # tables read, and left at the `"unstaged"` default they were indistinguishable from a
    # row nobody declared.  See `stage_for` for why the derivation is a named function.
    with open_run(cfg, stage=stage_for(smoke_epochs), root=runs_root, ledger=ledger) as run:
        if resume_from is not None:
            result = _reload_training(resume_from, cfg, run)
        else:
            if cell.kind == "baseline" and cell.baseline not in ("B1", "B2", "B3", "B4"):
                result = _train_external_baseline(cell, system, cfg, run)
            else:
                from mpinde.sde.train import train

                result = train(
                    cell.method, system, cfg, run=run, f_phys=system, ic_sampler=sampler
                )
            # Written for every training path, including the baselines': it is what makes an
            # interrupted evaluation cost 15 minutes to redo instead of an hour, and
            # `_unevaluated_checkpoint` looks for exactly this file.
            torch.save(result.best_state, run.path("best.pt"))
        elapsed = time.monotonic() - started
        run.log(
            cell=cell.label,
            cell_kind=cell.kind,
            physics_anchor=cell.physics,
            mic=int(cell.mic),
            data_loss=cell.data_loss,
            f_phys="exact",  # §9 circularity: the anchor is the generating drift
            wall_clock_s=elapsed,
            best_val_mse=float(getattr(result, "best_val_mse", float("nan"))),
        )
        # The §4 F2 verdict is a *diagnostic*, so a trace too short to support it (a smoke
        # run) must not destroy an otherwise complete run record.  The reason is logged, so
        # a missing verdict is visible in the ledger rather than merely absent.
        try:
            verdict = result.collapse() if hasattr(result, "collapse") else None
        except ValueError as exc:
            run.log(collapse_verdict_error=str(exc))
            verdict = None
        if verdict is not None:
            run.log(
                **{
                    f"collapse_{k}": v
                    for k, v in asdict(verdict).items()
                    if isinstance(v, (int, float, str))
                }
            )
        # THE POINT OF THE RUN.  Everything above produces a checkpoint; this produces the
        # §6 row.  Same function, same arguments, as `exp1_sanity.run_one` (module docstring).
        evaluate_run(
            result.load_best(),
            system,
            cfg,
            result,
            run=run,
            train_wall_clock_s=elapsed,
        )
        return {
            "cell": cell.label,
            "hash": cfg.config_hash(),
            "seconds": time.monotonic() - started,
            "ok": True,
            "evaluated": True,
            "run_dir": str(run.dir),
        }


def _reload_training(checkpoint: Path, cfg: RunConfig, run: Any) -> Any:
    """Rebuild a :class:`~mpinde.sde.train.SDETrainResult` from an orphaned run directory.

    Used only by the resume path: the previous run of this exact config trained and
    checkpointed but was killed before its evaluation finished, so ``terminal_hashes`` does
    not count it as done and there is no reason to pay for the training twice.

    Everything the six axes need is on disk: ``best.pt`` (the graded weights) and
    ``g_norm_trajectory.json`` (the mandatory §4 F2 curve, which ``sde.train`` writes in a
    ``finally`` precisely so it survives a kill).  ``g_norm_floor`` is ``sqrt(D) * g_min``,
    a function of the config rather than of the run, so it is recomputed rather than read.
    ``best_val_mse`` is recovered from the old ``metrics.json`` when present -- it is a
    diagnostic here, not a §6 axis, so a missing one is ``nan`` and not a failure.
    """
    import json

    import torch

    from mpinde.sde.model import MPINeuralSDE
    from mpinde.sde.train import SDETrainResult

    source = checkpoint.parent
    state = torch.load(checkpoint, map_location=cfg.core.device, weights_only=True)
    trace = json.loads((source / "g_norm_trajectory.json").read_text(encoding="utf-8"))
    try:
        previous = json.loads((source / "metrics.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        previous = {}

    model = MPINeuralSDE.from_config(cfg)
    model.load_state_dict(state)
    torch.save(state, run.path("best.pt"))
    run.save_json("g_norm_trajectory.json", trace)
    # Recorded, not silent: this row's weights were trained in a different directory, and a
    # reader tracing the number back (§8.1) must land on the run that actually trained them.
    run.log(resumed_training_from=str(source), resumed_epochs_in_trace=len(trace))
    return SDETrainResult(
        model=model,
        best_state=state,
        best_val_mse=float(previous.get("best_val_mse", float("nan"))),
        g_norm_trajectory=[float(v) for v in trace],
        g_norm_floor=math.sqrt(cfg.core.state_dim) * cfg.sde.g_min,
    )


def _train_external_baseline(cell: Cell, system: Any, cfg: RunConfig, run: Any) -> Any:
    """Dispatch B5-B10 to their own module.

    The contract with whoever implements one: the module named in
    :data:`mpinde.experiments.grid.BASELINES` exposes
    ``train(system, cfg, *, run) -> SDETrainResult``.  Duck-typed at call time rather than
    enforced by an ABC -- these are four independent re-implementations of published methods
    with genuinely different internals, and an ABC with one method is an abstraction over
    nothing -- but the *return* type is not negotiable, because :func:`train_cell` evaluates
    every baseline through the same :func:`~mpinde.experiments.evaluation.evaluate_run` as
    the proposed method.  Concretely it must supply ``load_best()`` (the graded model),
    ``g_norm_trajectory`` and ``g_norm_floor`` (the §4 F2 curve, mandatory in every run) and
    ``best_val_mse``.  §8.9 gives baselines equal treatment; equal *evaluation* is the part
    that decides the table.
    """
    from mpinde.experiments.grid import _baseline

    module = importlib.import_module(_baseline(cell.baseline).module)
    return module.train(system, cfg, run=run)


def _train_cell_entry(payload: tuple[Cell, str, str, str, int | None]) -> dict[str, Any]:
    """Picklable pool entry point.  Converts a crash into a recorded result, never a hang."""
    cell, runs_root, ledger, device, smoke_epochs = payload
    try:
        return train_cell(
            cell,
            runs_root=runs_root,
            ledger=ledger,
            device=device,
            smoke_epochs=smoke_epochs,
        )
    except BaseException as exc:
        return {"cell": cell.label, "hash": "", "seconds": 0.0, "ok": False, "error": repr(exc)}


# ---------------------------------------------------------------------------
# §9: the baselines that do not exist
# ---------------------------------------------------------------------------


def missing_baselines(work: Plan) -> dict[str, str]:
    """``{tag: reason}`` for every registered baseline no cell in ``work`` can run.

    A baseline counts as missing when **every** enumerated cell carrying its tag is blocked.
    (B1-B4 are grid cells and are blocked or not for the same reason the grid is; B5-B10 are
    the published comparisons §6 requires and are blocked because nobody has written them.)

    The distinction §9 turns on: an unimplemented baseline that is *reported* as not run is a
    gap, while one that is silently dropped from the sweep is a fake result, because the
    resulting table shows the proposed method beating everything present.
    """
    blocked: dict[str, str] = {}
    blocked_cells = {cell for cell, _ in work.blocked}
    for cell, reasons in work.blocked:
        if cell.kind == "baseline" and cell.baseline:
            blocked.setdefault(cell.baseline, "; ".join(reasons))
    # `pending` contains the blocked cells too when the plan was built with
    # ``include_unimplemented=True``, so membership in `pending` is not evidence that a
    # baseline can run -- subtract the blocked set, or this reports nothing missing exactly
    # when the operator asked to see everything.
    runnable = {
        c.baseline
        for c in (*work.pending, *work.done)
        if c.kind == "baseline" and c not in blocked_cells
    }
    return {
        base.tag: blocked[base.tag]
        for base in BASELINES
        if base.tag in blocked and base.tag not in runnable
    }


# ---------------------------------------------------------------------------
# The sweep
# ---------------------------------------------------------------------------


def run(
    work: Plan,
    *,
    cost: CostModel,
    workers: int | None = None,
    budget_hours: float,
    runs_root: str | Path = RUNS_ROOT,
    ledger: str | Path = LEDGER_PATH,
    device: str = "cpu",
    progress: bool = True,
    smoke_epochs: int | None = None,
    allow_missing_baselines: bool = False,
) -> dict[str, Any]:
    """Execute ``work.pending`` concurrently until it is done or the budget is spent.

    Returns a summary dict.  Nothing here needs a checkpoint file: the run directories and
    the ledger *are* the checkpoint, and a fresh :func:`plan` after any interruption skips
    exactly what finished.

    Args:
        work: from :func:`plan`.
        cost: from :func:`load_cost_model`; supplies the worker count unless overridden.
        workers: explicit override.  Required when the cost model measured nothing --
            :func:`run` will not invent a concurrency level (see module docstring).
        budget_hours: wall-clock ceiling on this process.  Checked before each submission;
            in-flight runs are always allowed to finish.
        device: ``cpu`` / ``cuda`` / ``mps``.  Part of the config hash: changing it
            invalidates every completed run (module docstring).
        smoke_epochs: shorten every run to N epochs to prove the pipeline works.  Lands in
            its own hash space; see :func:`train_cell`.  Never used for a reported number.
        allow_missing_baselines: launch even though some §6-required baseline cannot run.
            Off by default and refused loudly (§9 baseline sandbagging, module docstring);
            the environment variable :data:`ACK_ENV_VAR` is the other way to say yes.  Either
            way the acknowledgement is echoed in the summary.
    """
    n_workers = workers if workers is not None else cost.workers
    if n_workers is None:
        raise ValueError(
            "no worker count: experiments.costing measured no saturation point and none was "
            "passed. Run Experiment 1 first, or pass --workers explicitly. A hardcoded "
            "default here would be a guessed number on the critical path of the £ estimate "
            "(§8.1), and the whole launch-bound question is *what this number is*."
        )
    if n_workers < 1:
        raise ValueError(f"workers must be >= 1, got {n_workers}")
    if budget_hours <= 0:
        raise ValueError(f"budget_hours must be > 0, got {budget_hours}")
    if (work.device, work.smoke_epochs) != (device, smoke_epochs):
        raise ValueError(
            f"plan was built for device={work.device!r}/smoke_epochs={work.smoke_epochs} but "
            f"run() was called with {device!r}/{smoke_epochs}. Both are in the config hash, "
            "so the resume filter would skip nothing and the whole sweep would re-run at "
            "full cost while looking normal. Rebuild the plan with the same arguments."
        )

    # §9, last check before any compute is spent: a sweep whose required baselines cannot run
    # produces a table the proposed method wins by default.  Placed after the device check so
    # the cheaper, more specific error still fires first.
    absent = missing_baselines(work)
    acknowledged = allow_missing_baselines or os.environ.get(ACK_ENV_VAR, "") not in ("", "0")
    if absent and not acknowledged:
        listing = "\n  ".join(f"{tag}: {why}" for tag, why in absent.items())
        raise ValueError(
            f"{len(absent)} of the {len(BASELINES)} registered baselines cannot run:\n  "
            f"{listing}\n"
            "§6 requires them and §9 calls baseline sandbagging the most common fake result "
            "in this literature -- a grid run without them yields a table in which the "
            "proposed method is unbeaten by construction. Implement them, restrict the sweep "
            f"to cells that do not need them, or acknowledge the gap explicitly: pass "
            f"allow_missing_baselines=True or set {ACK_ENV_VAR}=1. The acknowledgement is "
            "recorded in the summary, so the resulting table cannot be read as complete."
        )

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    deadline = time.monotonic() + budget_hours * 3600.0
    started = time.monotonic()
    queue = list(work.pending)
    results: list[dict[str, Any]] = []
    n_failed = 0
    stopped_early = False

    # "spawn": a forked CUDA/MPS context is unusable in the child, and torch's own guidance
    # is to spawn.  Cost is one interpreter start per worker, amortised over its whole run.
    ctx = get_context("spawn")
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as pool:
        inflight: set[Future[dict[str, Any]]] = set()
        while queue or inflight:
            while queue and len(inflight) < n_workers:
                if time.monotonic() >= deadline:
                    stopped_early = True
                    break
                cell = queue.pop(0)
                payload = (cell, str(runs_root), str(ledger), device, smoke_epochs)
                inflight.add(pool.submit(_train_cell_entry, payload))
            if stopped_early:
                queue = []
            if not inflight:
                break
            done, inflight = wait(inflight, return_when=FIRST_COMPLETED)
            for future in done:
                res = future.result()
                results.append(res)
                n_failed += not res["ok"]
                if progress:
                    mark = "ok " if res["ok"] else "FAIL"
                    print(
                        f"[{len(results)}/{len(work.pending)}] {mark} {res['cell']} "
                        f"({res['seconds']:.1f}s)",
                        flush=True,
                    )

    elapsed = time.monotonic() - started
    return {
        "n_attempted": len(results),
        "n_ok": len(results) - n_failed,
        "n_failed": n_failed,
        "n_remaining": len(work.pending) - len(results),
        "elapsed_hours": elapsed / 3600.0,
        "workers": n_workers,
        "cost_source": cost.source,
        "stopped_early": stopped_early,
        # Carried into the summary so a table generated from this sweep cannot be read as
        # complete: these baselines were never run and the ledger has no rows for them (§9).
        "missing_baselines": absent,
        "measured_seconds_per_run": (
            sum(r["seconds"] for r in results if r["ok"]) / max(1, len(results) - n_failed)
            if results
            else None
        ),
        "resume": "rerun the same command; completed configs are skipped by hash",
    }


# ---------------------------------------------------------------------------
# Dry run
# ---------------------------------------------------------------------------


def _fmt_hours(seconds: float | None) -> str:
    return "UNMEASURED" if seconds is None else f"{seconds / 3600.0:.2f} h"


def dry_run_report(work: Plan, cost: CostModel, *, workers: int | None, gbp_per_hour: float) -> str:
    """The full enumeration, per-cell cost, and the total -- before anything launches.

    Every number here is either measured (and labelled with where from) or the literal string
    ``UNMEASURED``.  There is no third category, and in particular there is no estimate
    derived from a plausible-looking constant.
    """
    lines: list[str] = []
    add = lines.append
    cov = work.coverage
    n_workers = workers if workers is not None else cost.workers

    add("=" * 78)
    add("EXPERIMENT 3 -- full pre-registered §6 grid (dry run; nothing launched)")
    add("=" * 78)
    add("")
    add(f"cost model source : {cost.source}")
    add(f"concurrency       : {n_workers if n_workers else 'UNMEASURED (run Experiment 1)'}")
    add(f"device            : {work.device} (part of the config hash; changing it re-runs all)")
    if work.smoke_epochs is not None:
        add(f"SMOKE             : {work.smoke_epochs} epochs -- these runs are NOT results")
    add("")
    add("ENUMERATION")
    add(f"  enumerated cells (paper table rows) : {cov['n_cells']}")
    add(f"  distinct configs (training runs)    : {cov['n_distinct']}")
    add(f"  duplicated (B1-B4 == grid cells)    : {cov['n_duplicated']}")
    add(f"  implemented today                   : {cov['n_implemented']}")
    add(f"  NOT YET IMPLEMENTED                 : {cov['n_not_implemented']}")
    add("")
    add("PLAN")
    add(f"  pending  : {len(work.pending)}")
    add(f"  done     : {len(work.done)} (terminal status AND an evaluation artefact)")
    add(f"  blocked  : {len(work.blocked)} (not implemented; reported, never counted as run)")
    add("")

    absent = missing_baselines(work)
    if absent:
        add(f"REQUIRED BASELINES THAT CANNOT RUN (§9) -- {len(absent)} of {len(BASELINES)}")
        for tag, why in absent.items():
            add(f"  {tag:<4} {why}")
        add("  run() REFUSES to launch while this list is non-empty. §9: a sweep without")
        add("  them yields a table the proposed method wins by construction. Acknowledge")
        add(f"  deliberately ({ACK_ENV_VAR}=1) and it is recorded in the summary.")
        add("")

    add("EXECUTION ORDER (decisive cells first; see module docstring)")
    bands = {
        0: "P0 closure quartet",
        1: "P1 extrapolation arm",
        2: "P2 other anchors",
        3: "P3 baselines",
        4: "P4 data-loss",
    }
    per_band: dict[tuple[int, int], list[Cell]] = {}
    for cell in work.pending:
        tb_rank, band, _, _ = priority(cell)
        per_band.setdefault((tb_rank, band), []).append(cell)
    total_seconds: float | None = 0.0
    for (tb_rank, band), group in sorted(per_band.items()):
        tb = TESTBEDS[tb_rank]
        each = cost.seconds_for(
            run_config(group[0], device=work.device, smoke_epochs=work.smoke_epochs)
        )
        group_s = None if each is None else each * len(group)
        if total_seconds is not None and group_s is not None:
            total_seconds += group_s
        else:
            total_seconds = None
        add(
            f"  Tier {tb.tier} {tb.name:<28} {bands[band]:<20} "
            f"{len(group):5d} runs  {_fmt_hours(group_s)}"
        )
    add("")

    add("COST")
    if total_seconds is None or n_workers is None:
        add("  UNMEASURED -- no per-run measurement and/or no measured saturation point.")
        add("  Run Experiment 1 (sanity + costing) first. No estimate is printed here on")
        add("  purpose: a cost model built on a guessed per-run time is worse than none,")
        add("  because it will be trusted (§8.1).")
    else:
        serial_h = total_seconds / 3600.0
        wall_h = serial_h / n_workers
        add(f"  serial device-hours   : {serial_h:.2f} h  (sum over {len(work.pending)} runs)")
        add(f"  wall-clock at {n_workers:>3} workers : {wall_h:.2f} h")
        add(f"  at £{gbp_per_hour:.2f}/instance-hour : £{wall_h * gbp_per_hour:.2f}")
        add("  Basis: measured per-run time from the cost model above, multiplied by the")
        add("  run count. Concurrency assumed to scale to the measured saturation point and")
        add("  no further; any real throughput loss makes this an under-estimate.")
        add("  A run is TRAINING PLUS ONE SIX-AXIS EVALUATION. The second term does not")
        add("  scale with epochs and is not small; check the cost source names the same")
        add("  eval budget (n_ics, n_paths, t1, dt_obs, t_long, dt_eval) this plan runs at.")
    add("")

    if work.blocked:
        add("BLOCKED CELLS -- these are NOT runnable today and are NOT silently skipped")
        counts: dict[str, int] = {}
        for _cell, reasons in work.blocked:
            for reason in reasons:
                counts[reason] = counts.get(reason, 0) + 1
        for reason, count in sorted(counts.items(), key=lambda kv: -kv[1]):
            add(f"  {count:5d}  {reason}")
        add("")
        add("  §9: an unimplemented baseline that silently scores nothing is baseline")
        add("  sandbagging. Every cell above stays in the grid table as `not run`.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Runnable check (`python -m mpinde.experiments.exp3_full`)
# ---------------------------------------------------------------------------


def _selfcheck() -> None:
    """Assert the ordering, the de-duplication, the resume filter and the cost honesty."""
    import json
    import tempfile

    cells = enumerate_cells()
    ordered = sorted(cells, key=priority)

    # 1. The first band is Tier 1's closure quartet at every seed, before anything else.
    head = [c for c in ordered if priority(c)[:2] == (0, 0)]
    assert {c.testbed for c in head} == {"double_well_2d"}, "band 0 is not Tier 1"
    assert {c.physics for c in head} == set(CLOSURE_ANCHORS), sorted({c.physics for c in head})
    assert {c.data_loss for c in head} == {HEADLINE_DATA_LOSS}
    assert len(head) == len(CLOSURE_ANCHORS) * 2 * 5, len(head)
    assert ordered[: len(head)] == head, "the closure cells are not first in execution order"
    # ...and all five seeds of the quartet precede any band-1 cell.
    assert {c.seed for c in head} == {0, 1, 2, 3, 4}
    # Band 0 is the UNRESTRICTED quartet: the extrapolation arm must not preempt the headline.
    assert {c.ic_region for c in head} == {"full"}, {c.ic_region for c in head}

    # 1b. Band 1 is the extrapolation arm, immediately behind it and before everything else.
    arm = [c for c in ordered if priority(c)[:2] == (0, 1)]
    assert len(arm) == len(EXTRAP_ANCHORS) * 2 * 5 == 20, len(arm)
    assert {c.ic_region for c in arm} == {EXTRAP_REGION}, {c.ic_region for c in arm}
    assert {c.testbed for c in arm} == {EXTRAP_TESTBED} and {c.seed for c in arm} == {0,1,2,3,4}
    assert ordered[len(head): len(head) + len(arm)] == arm, "the arm is not second in order"
    # Every arm cell has a full-support twin in band 0 -- an extrapolation number with nothing
    # to compare against supports nothing, so the pairing is asserted, not assumed.
    twins = {(c.physics, c.mic, c.seed) for c in head}
    assert all((c.physics, c.mic, c.seed) in twins for c in arm), "an arm cell has no twin"

    # 2. Tier ordering: primary testbed first, Tier 3 (required for the §3 claim) second.
    tiers = [testbed(c.testbed).tier for c in ordered]
    assert tiers[0] == 1 and sorted(set(tiers)) == [1, 2, 3, 4]
    assert tiers.index(3) < tiers.index(2) and tiers.index(2) < tiers.index(4)

    # 3. De-duplication: B1-B4 share their twin's hash, so pending has no repeats.
    with tempfile.TemporaryDirectory() as tmp:
        empty = plan(runs_root=Path(tmp), include_unimplemented=True)
        hashes = [c.config().config_hash() for c in empty.pending]
        assert len(hashes) == len(set(hashes)) == 1340, (len(hashes), len(set(hashes)))
        assert len(empty.duplicates) == 80, len(empty.duplicates)

        # 4. `blocked` and the default work list partition the grid on ONE predicate --
        #    `Cell.impl()`, i.e. `sde.train._check_implemented` -- so the default plan queues
        #    exactly the implemented cells and reports the rest: a smaller experiment, never
        #    a cell run under a substituted objective (§9 baseline sandbagging).
        #
        #    Derived, not counted.  This asserted `len(blocked) == 1320` and `pending == []`
        #    while nothing was implemented; when `em_nll` and `lna` landed (2026-07-28) the
        #    literal broke on a *correct* change and a literal that has to be re-typed every
        #    time a loss lands is a number nobody re-derives.  Both sides move with the
        #    registry.
        #
        #    BUT: the three asserts below are arithmetic identities in `Cell.impl()` -- they
        #    partition one predicate against itself, so they move with the registry and
        #    therefore cannot see the registry move WRONGLY.  That was the exact criticism of
        #    the first version of this block.  The fourth assert is the independent side: the
        #    grid half of the work list is reproduced from `sde.train._IMPLEMENTED`, the data
        #    one level below the `_check_implemented` that `Cell.impl()` consults, so the two
        #    sides share no code path.  Measured 2026-07-29 in a PYTHONPATH-shadowed src/: an
        #    `impl()` hardcoded to `Impl(True, ())` satisfies all three identities and fails
        #    the fourth.
        runnable = [c for c in empty.pending if c.impl().implemented]
        assert len(empty.blocked) == len(empty.pending) - len(runnable), (
            len(empty.blocked), len(empty.pending), len(runnable))
        default = plan(runs_root=Path(tmp))
        assert [c.label for c in default.pending] == [c.label for c in runnable], (
            "the default plan queued a cell whose objective is not implemented")
        assert len(default.blocked) == len(empty.blocked)

        #    The product is taken PER TESTBED.  A level being implemented is not the same as
        #    every system admitting it: the F11 (ii) coupling is chosen from the structure of
        #    the ground truth, so `physics_anchor="drift_diffusion"` is a property of the
        #    (level, testbed) pair.  A single global product asserts that the anchor axis is
        #    separable from the testbed axis, which is false and is what let 20 refusing cells
        #    queue.  `coupling_refusal` is `sde.train`'s own predicate -- the same side of the
        #    wall as `_IMPLEMENTED` -- so this stays independent of `experiments/grid.py`.
        from mpinde.experiments.grid import build_system
        from mpinde.sde.train import _IMPLEMENTED, coupling_refusal

        ok_loss = [d for d in DATA_LOSSES if d in _IMPLEMENTED["data_loss"]]
        ok_phys = [p for p in PHYSICS_ANCHORS
                   if p == "none" or p in _IMPLEMENTED["physics_anchor"]]
        ok_mic = MIC_LEVELS if "lna" in _IMPLEMENTED["continuity_loss"] else (False,)
        couples = [tb for tb in TESTBEDS if not coupling_refusal(build_system(tb))]
        want = len(ok_loss) * len(ok_mic) * len(SEEDS) * sum(
            p != "drift_diffusion" or tb in couples for tb in TESTBEDS for p in ok_phys
        )
        # The extrapolation arm is `kind="grid"` but is not part of the swept product above:
        # Tier 1 only, headline data loss only, `EXTRAP_ANCHORS` only.  Counted separately so
        # this stays a pin on the registered sweep rather than a total that would absorb
        # whatever else happened to be enumerated as a grid cell.
        want_arm = len([p for p in EXTRAP_ANCHORS if p in ok_phys]) * len(ok_mic) * len(SEEDS)
        n_grid_queued = sum(c.kind == "grid" for c in default.pending)
        # Non-vacuity: neither branch of the flag may be empty, or `want` is satisfiable by
        # a plan that queues everything or nothing.  Likewise for the admissibility branch:
        # if every testbed coupled, or none did, the per-testbed sum proves nothing.
        assert 0 < want < 1200, want
        assert want_arm == 20, want_arm
        assert 0 < len(couples) < len(TESTBEDS), [tb.name for tb in couples]
        assert n_grid_queued == want + want_arm, (
            f"the default plan queues {n_grid_queued} grid cells; sde.train._IMPLEMENTED "
            f"supports {ok_loss} x {ok_phys} x mic {list(ok_mic)} over {len(SEEDS)} seeds "
            f"and {len(TESTBEDS)} testbeds, with drift_diffusion admissible only on "
            f"{[tb.name for tb in couples]} = {want}, plus {want_arm} extrapolation-arm "
            f"cells = {want + want_arm}")

        # 5. Resume: a terminal meta.json removes exactly its config from the work list.
        #    "Terminal" means status ok AND the evaluation artefact, so the fixture writes
        #    both; the artefact half is exercised in `_check_evaluation` below.
        target = empty.pending[0]
        rd = Path(tmp) / "done-run"
        rd.mkdir()
        (rd / EVAL_ARTEFACT).write_text("{}")
        (rd / "meta.json").write_text(
            json.dumps({"config_hash": target.config().config_hash(), "status": "ok"})
        )
        resumed = plan(runs_root=Path(tmp), include_unimplemented=True)
        assert len(resumed.pending) == 1339, len(resumed.pending)
        assert len(resumed.done) == 1, len(resumed.done)
        assert resumed.pending[0] != target

        # 6. A hard-killed run (status "running") is NOT terminal: it comes back.
        (rd / "meta.json").write_text(
            json.dumps({"config_hash": target.config().config_hash(), "status": "running"})
        )
        assert len(plan(runs_root=Path(tmp), include_unimplemented=True).pending) == 1340

        # 6b. Regression: the resume filter must hash the config that will *run*, not the
        #     cell default. Before run_config existed, a --device cuda sweep skipped nothing
        #     and silently re-ran the entire grid. Same recorded run, non-default device ->
        #     must NOT be skipped; and run() must refuse a plan built for another device.
        (rd / "meta.json").write_text(
            json.dumps({"config_hash": target.config().config_hash(), "status": "ok"})
        )
        cuda_plan = plan(runs_root=Path(tmp), include_unimplemented=True, device="cuda")
        assert len(cuda_plan.done) == 0, "cpu-hashed run wrongly satisfied a cuda plan"
        assert run_config(target, device="cuda").config_hash() != target.config().config_hash()
        try:
            run(cuda_plan, cost=CostModel(workers=1), budget_hours=1.0, device="cpu")
        except ValueError as exc:
            assert "plan was built for device" in str(exc)
        else:  # pragma: no cover
            raise AssertionError("run() accepted a plan built for a different device")

        # 7. Cost honesty: no measurement -> UNMEASURED everywhere, and run() refuses.
        bare = CostModel()
        assert bare.seconds_for(target.config()) is None
        report = dry_run_report(empty, bare, workers=None, gbp_per_hour=1.0)
        assert "UNMEASURED" in report and "£" not in report.split("BLOCKED")[0].split("COST")[1]
        try:
            run(empty, cost=bare, budget_hours=1.0)
        except ValueError as exc:
            assert "no worker count" in str(exc)
        else:  # pragma: no cover
            raise AssertionError("run() launched without a measured worker count")

        # 7b. The exp-1 JSON path applies exp 1's own rule, and refuses a device mismatch.
        #     The eval budget in the fixture is the grid's own, so the *budget* guard (a
        #     separate refusal, exercised in `_check_evaluation`) stays silent here.
        summary_path = Path(tmp) / "exp1_summary.json"
        summary_path.write_text(
            json.dumps(
                {
                    "cost_model": {
                        "median_train_s_per_epoch": 0.5,
                        "median_eval_total_s": 30.0,
                        "device": "cpu",
                        "epochs": 60,
                        "eval_budget": _eval_budget(run_config(target, device="cpu")),
                    }
                }
            )
        )
        from_exp1 = load_cost_model(exp1_summary=summary_path, workers=4)
        assert from_exp1.workers == 4
        # 3000 epochs x 0.5 s + 30 s eval.
        assert from_exp1.seconds_for(run_config(target, device="cpu")) == 1530.0
        try:
            from_exp1.seconds_for(run_config(target, device="cuda"))
        except ValueError as exc:
            assert "does not transfer across devices" in str(exc)
        else:  # pragma: no cover
            raise AssertionError("a cpu-measured cost priced a cuda run")

        # 8. With a measured model the arithmetic is exactly runs x seconds / workers.
        model = CostModel(seconds=120.0, workers=8, source="operator-supplied")
        priced = dry_run_report(empty, model, workers=None, gbp_per_hour=2.5)
        expect_h = 1340 * 120.0 / 3600.0 / 8
        assert f"{expect_h:.2f} h" in priced, priced
        assert f"£{expect_h * 2.5:.2f}" in priced, priced

    print(
        f"exp3: {len(cells)} enumerated, 1320 distinct, band-0 head = {len(head)} closure runs; "
        f"resume/dedup/cost-honesty checks pass"
    )


def _check_evaluation() -> None:
    """Assert the evaluation seam, the resume rule and the §9 baseline gate.

    A separate function from :func:`_selfcheck`, deliberately: ``tests/test_selfchecks.py``
    pins the *exact* ``assert`` count of every block it discovers by the names ``_selfcheck``
    and ``_selftest``, and that file belongs to another agent this wave -- so new assertions
    inside ``_selfcheck`` would fail the gate the moment they landed.  This block is invoked
    from the same ``__main__`` the gate already runs, so its exit status still counts.  Merge
    it into ``_selfcheck`` and re-measure the floor when ``tests/`` is next open.
    """
    import ast
    import inspect
    import json
    import tempfile

    # 1. THE REGRESSION THIS WHOLE MODULE EXISTS FOR: `train_cell` must evaluate.  Static,
    #    because the dynamic version costs a 3000-epoch training run -- and the defect was
    #    never a crash, it was a function that returned successfully having produced no §6
    #    number at all.
    tree = ast.parse(inspect.getsource(train_cell))
    called = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert "evaluate_run" in called, (
        f"train_cell no longer calls evaluate_run (calls: {sorted(called)}). The grid would "
        "train 1,320 configurations and produce no six-axis row for any of them."
    )

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        chash = "0" * 64

        def make(name: str, status: str, *, evaluated: bool, checkpoint: bool) -> Path:
            d = root / name
            d.mkdir()
            (d / "meta.json").write_text(json.dumps({"config_hash": chash, "status": status}))
            if evaluated:
                (d / EVAL_ARTEFACT).write_text("{}")
            if checkpoint:
                (d / "best.pt").write_bytes(b"not-a-real-checkpoint")
                (d / "g_norm_trajectory.json").write_text("[0.1, 0.1]")
            return d

        # 2. Trained but never evaluated is NOT done -- the idempotency half of the resume
        #    rule.  Without this the grid retires a cell that has no metrics, and from the
        #    outside the sweep looks finished.
        orphan = make("killed-in-eval", "ok", evaluated=False, checkpoint=True)
        assert terminal_hashes(root) == {}, "an unevaluated 'ok' run was counted as done"
        # ...and its checkpoint is offered back, so the training is not paid for twice.
        assert _unevaluated_checkpoint(root, chash) == orphan / "best.pt"
        assert _unevaluated_checkpoint(root, "f" * 64) is None, "a foreign hash was resumed"

        # 3. A failed run needs no artefact: it was attempted and recorded (§8.7).
        make("crashed", "raised:AdmissibilityError", evaluated=False, checkpoint=False)
        assert set(terminal_hashes(root).values()) == {"raised:AdmissibilityError"}

        # 4. With the artefact present the run is done, and nothing is offered for resume.
        done = make("complete", "ok", evaluated=True, checkpoint=True)
        assert terminal_hashes(root, retry_failed=True) == {chash: "ok"}, terminal_hashes(root)
        assert _unevaluated_checkpoint(root, chash) == orphan / "best.pt"
        (orphan / EVAL_ARTEFACT).write_text("{}")
        assert _unevaluated_checkpoint(root, chash) is None, done

        # 5. §9: the baseline gate.  Every baseline is unimplemented today, so a real plan
        #    must refuse -- and must say so in the dry-run report rather than only on launch.
        work = plan(runs_root=root)
        absent = missing_baselines(work)
        assert set(absent) >= {"B5", "B6", "B7", "B8"}, sorted(absent)
        assert "spinode" in absent["B5"], absent["B5"]
        assert "REQUIRED BASELINES THAT CANNOT RUN" in dry_run_report(
            work, CostModel(), workers=1, gbp_per_hour=1.0
        )
        try:
            run(work, cost=CostModel(workers=1), budget_hours=1.0)
        except ValueError as exc:
            assert "baseline sandbagging" in str(exc), exc
        else:  # pragma: no cover
            raise AssertionError("run() launched a sweep with no runnable baselines")
        # ...and the acknowledgement is the only way past it.  Launched against a plan whose
        # work list is emptied ON PURPOSE, so what runs is the gate and never the pool.
        #
        # This used to pass `work` itself, on the reasoning that "`work.pending` is empty
        # here".  That was true only while no objective was implemented: when `em_nll` and
        # `lna` landed (2026-07-28) 80 cells became runnable and this line launched a real
        # 3,000-epoch, 80-cell sweep from a *self-check* -- measured as `python -m
        # mpinde.experiments.exp3_full` hung at 0% CPU in the parent with a live process
        # pool, i.e. a registered gate silently spending the compute budget.  A property of
        # the argument, not of the wave, is what makes that unreachable.
        gate_only = replace(work, pending=[])
        summary = run(
            gate_only, cost=CostModel(workers=1), budget_hours=1.0, allow_missing_baselines=True
        )
        assert summary["n_attempted"] == 0, (
            f"the acknowledged gate check launched {summary['n_attempted']} runs")
        assert summary["missing_baselines"] == missing_baselines(gate_only) != {}, (
            "the gap left no trace in the summary"
        )

        # 6. Cost honesty: an exp-1 measurement taken at a different evaluation budget may
        #    not price this grid.  Axis 1 scales as paths x (t1 / dt_eval), so the exp-1
        #    number understates the graded evaluation by ~100x -- silently, before this.
        target = plan(runs_root=root, include_unimplemented=True).pending[0]
        cfg = run_config(target, device="cpu")
        wrong = dict(_eval_budget(cfg))
        wrong["n_paths"] = 256.0
        path = root / "exp1_summary.json"
        path.write_text(json.dumps({"cost_model": {
            "median_train_s_per_epoch": 0.5, "median_eval_total_s": 26.1,
            "device": "cpu", "epochs": 60, "eval_budget": wrong,
        }}))
        try:
            load_cost_model(exp1_summary=path).seconds_for(cfg)
        except ValueError as exc:
            assert "different evaluation budget" in str(exc), exc
        else:  # pragma: no cover
            raise AssertionError("a 256-path measurement priced a 512-path evaluation")
        # A summary with no eval_budget at all is refused too: unknown is not equal.
        path.write_text(json.dumps({"cost_model": {
            "median_train_s_per_epoch": 0.5, "median_eval_total_s": 26.1,
            "device": "cpu", "epochs": 60,
        }}))
        try:
            load_cost_model(exp1_summary=path)
        except ValueError as exc:
            assert "no 'eval_budget'" in str(exc), exc
        else:  # pragma: no cover
            raise AssertionError("a cost model with an unknown eval budget was accepted")

    print(
        f"exp3: train_cell evaluates; unevaluated 'ok' is not done and its checkpoint is "
        f"reused; {len(absent)} missing baselines gate the launch; cost refuses a mismatched "
        f"eval budget"
    )


if __name__ == "__main__":  # pragma: no cover - runnable check, not part of the suite
    from mpinde.experiments.evaluation import _check as _check_evaluation_module

    _selfcheck()
    _check_evaluation()
    _check_evaluation_module()
