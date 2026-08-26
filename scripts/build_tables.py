#!/usr/bin/env python3
"""Generate `RESULTS_LEDGER.md` Tables 1-3 from the machine-written ledger (§7).

    python scripts/build_tables.py                          # all rows, to stdout
    python scripts/build_tables.py --stage final            # only graded rows
    python scripts/build_tables.py --ledger /tmp/L.md -o /tmp/tables.md

§7 says tables are **generated, never hand-typed**, and nothing generated them: the only
writer in the codebase is ``mpinde.core.ledger._append_row``, whose 9-column schema is a
different shape from Tables 1-3, so every run landed in Table 5 and Tables 1-3 read
``*(no rows)*`` no matter how many runs had been done.  This is the projection.

WHAT IS A SOURCE OF TRUTH HERE, AND WHAT IS DERIVED
===================================================
The ledger row supplies only ``run_dir`` and ``status``.  Everything else is read out of the
run directory named by that row -- ``config.json``, ``meta.json``, ``metrics.json``,
``six_axis.json``, ``timings.json`` -- so a column can never disagree with the artefacts the
run actually wrote.  A field no artefact carries is printed as ``[NOT RECORDED]``; it is
never filled in from a default, because a default is a claim about a run that nobody made.

Three columns are *derived*, and each derivation is from the same constant the trainer reads:

* ``physics`` / ``mic`` come from ``sde.train._USE_PHYS`` / ``_USE_MIC``, which is what
  ``train`` itself branches on -- **not** from ``cfg.core.mic``, which is a second copy that
  ``exp2_pilot._assert_matches_grid`` exists to catch drifting.
* ``outcome`` is the §4 F2 collapse flag and the axis-2 divergence count, both recorded by
  ``check_admissible``'s own inputs.  A run that raised gets its ledger ``status`` verbatim,
  which is deliberately *not* one of Table 1's registered outcome words: an unmapped failure
  should look unmapped rather than be rounded to ``diverged``.

TABLE 3 AND WHAT IT REFUSES TO DECIDE
=====================================
Table 3 aggregates over seeds, so its key is the configuration *without* the seed: the
``config_hash`` column is a fresh SHA-256 over ``config.json`` with ``core.seed`` removed
(the per-run hash includes the seed, so no two seeds of one cell would ever group).

``verdict`` is emitted as a refusal, in both branches, and this is a limitation rather than
an oversight:

* ``n_seeds < 5`` -- §8.4 makes every comparison null and ``exp1_sanity.main`` already says
  so in its summary; this repeats it per row.
* ``n_seeds >= 5`` -- a verdict needs two things nobody has registered: which comparator a
  row is scored against (``null_vs``) and which direction is better for each metric.  Neither
  is derivable from the artefacts -- ``coverage_50`` wants 0.5, ``mfpt_rel_err`` wants 0, and
  guessing per metric is exactly the fabrication §8.1 forbids.  ``mpinde.experiments.power``
  has the machinery (``paired_gap``, ``GapStat.wins`` / ``.loses``) and needs only that
  registration to be wired in here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

from mpinde.core.ledger import LEDGER_PATH, PROJECT_ROOT, read_ledger
from mpinde.experiments.evaluation import CLOSED_FORM_METRICS

# The trainer's own flags, imported rather than re-listed: a second copy of "which methods
# use physics" is a second place for the table to disagree with what was optimised.
from mpinde.sde.train import _USE_MIC, _USE_PHYS, METHODS

#: Printed for any field no artefact carries.  Never a default value (§8.1).
MISSING = "[NOT RECORDED]"

#: §8.4's minimum seeds for a reportable aggregate.
MIN_SEEDS = 5

TABLE1_COLUMNS = (
    "run_id", "config_hash", "git_sha", "seed", "method", "system", "sigma", "physics",
    "mic", "data_loss", "continuity", "dt", "dt_obs", "solver", "sde_type", "crn", "split",
    "wall_clock_s", "device", "budget", "outcome", "notes",
)
TABLE2_COLUMNS = (
    "run_id", "axis", "metric", "value", "mc_stderr", "n_samples", "closed_form", "n_paths",
    "n_ics", "t_eval", "dt_eval", "eval_solver", "notes",
)
TABLE3_COLUMNS = (
    "config_hash", "method", "system", "physics", "mic", "data_loss", "axis", "metric",
    "n_seeds", "seed_list", "mean", "ci95_lo", "ci95_hi", "mc_stderr_pooled", "null_vs",
    "verdict",
)

#: Horizon each axis is evaluated over, keyed to the ensemble ``six_axis_report`` actually
#: reads.  Four axes score the ``eval.t_long`` rollout: axis 2 (the invariant measure), axis
#: 3a (the first-passage ensemble), and axes 3b and 5, which both probe the model on
#: ``stationary = long_paths[keep:]`` -- the burnt-in tail of that same long rollout, not the
#: training window.  Axes 1, 4 and 6 read the ``core.t1`` ensemble (axis 4 scores axis 1's
#: members, axis 6 counts axis 1's function evaluations).
#:
#: Axis 5 said ``t1`` until 2026-07-28: ``g_err`` and ``fdt_residual`` are computed from
#: ``stationary``, the burnt-in tail of the ``t_long`` rollout, and were reported against the
#: training window.  The size of the misreport is ``t_long / t1``, which is **not one
#: number** -- measured 2026-07-29, it is **10.0** on the Stage-1 smoke config
#: (``t1 = 2.0``, ``t_long = 20.0``) and **3.0** on the graded Experiment-3 config
#: (``t1 = 10.0``, ``t_long = 30.0``, from ``exp3_full.run_config(enumerate_cells()[0])``).
#: The "10x on the graded budget" that stood here was the smoke ratio wearing the graded
#: label.  The pin in
#: ``tests/test_stage1_pipeline.py`` therefore *derives* this map from the source of
#: ``six_axis_report`` rather than restating it, because a literal copy of a constant only
#: detects change and cannot detect that the constant was wrong on arrival.
_T_EVAL_OF_AXIS = {"1": "t1", "2": "t_long", "3a": "t_long", "3b": "t_long",
                   "4": "t1", "5": "t_long", "6": "t1"}


# ---------------------------------------------------------------------------
# Reading a run directory
# ---------------------------------------------------------------------------


def _json(path: Path) -> dict[str, Any]:
    """Parse a run artefact; ``{}`` if it is absent or unreadable.

    Missing artefacts are normal and must not abort a table build: §8.7 keeps losing runs,
    and a run killed before evaluation has a ``config.json`` and no ``six_axis.json``.
    """
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def load_run(run_dir: str | Path) -> dict[str, Any]:
    """Every artefact of one run, keyed by filename stem.  Absent files come back as ``{}``."""
    d = Path(run_dir)
    return {stem: _json(d / f"{stem}.json")
            for stem in ("config", "meta", "metrics", "six_axis", "timings")}


def config_hash_without_seed(config: dict[str, Any]) -> str:
    """SHA-256 of the config with every seed field dropped -- Table 3's grouping key.

    ``RunConfig.config_hash`` includes the seed by design (two seeds are two runs), so it
    cannot key an aggregate *over* seeds.  Same canonical form as ``Config.config_hash``:
    sorted keys, no whitespace.

    **``eval.seeds`` is stripped as well as ``core.seed``, and both are load-bearing.**
    Dropping only ``core.seed`` was not enough: ``scripts/run_extrapolation.py`` sets
    ``eval=replace(EvalConfig(), ..., seeds=(seed,))``, so the evaluation seed tuple varies
    per run exactly as ``core.seed`` does.  Measured on the 20-run ``runs/conv3000`` grid,
    the five seeds of every cell produced **five distinct grouping keys instead of one**,
    which is the failure mode this function exists to prevent: an aggregate over seeds would
    have reported five groups of n=1 rather than one group of n=5, and §8.4's ">= 5 seeds"
    bar reads the group size.
    """
    stripped = {k: dict(v) if isinstance(v, dict) else v for k, v in config.items()}
    if isinstance(stripped.get("core"), dict):
        stripped["core"].pop("seed", None)
    if isinstance(stripped.get("eval"), dict):
        stripped["eval"].pop("seeds", None)
    payload = json.dumps(stripped, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def run_id(record: dict[str, Any]) -> str:
    """Table 1's ``run_id``: the run directory relative to the project root.

    **Not the bare directory name.** ``runs/exp1-sanity-NeuralSDE-91566f6f49bd-0`` and
    ``runs/exp1-integration/exp1-sanity-NeuralSDE-91566f6f49bd-0`` are different runs with
    identical basenames (the config hash names the cell, and a scratch root re-runs the same
    cell), so a basename is not a key: keyed on it, the supersession pass below silently
    dropped every survivor.  A path relative to the project root is unique and is still the
    "directory name under ``runs/``" Table 1 asks for.
    """
    path = Path(record["run_dir"])
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)  # a scratch root outside the repo, e.g. a tmp_path in a test


def _outcome(status: str, metrics: dict[str, Any], *, superseded: bool = False) -> str:
    """Table 1's ``outcome`` word, or the raw ledger status when the run raised.

    An unmapped failure keeps its ``raised:<ExcType>``: it is visibly not one of the
    registered words, which is the honest report.  Mapping it onto ``diverged`` would be a
    claim about why it failed.
    """
    if status != "ok":
        return "killed" if status == "raised:KeyboardInterrupt" else status
    if superseded:
        return "superseded"
    if metrics.get("f2_collapsed"):
        return "collapsed"
    if metrics.get("axis2_diverged"):
        return "diverged"
    return "completed"


def _wall_clock_s(artefacts: dict[str, Any]) -> Any:
    """Train + evaluate seconds.  ``[NOT RECORDED]`` unless both halves were measured."""
    timings = artefacts["timings"].get("timings_s", {})
    train_s = timings.get("train_s", artefacts["metrics"].get("train_s"))
    eval_s = timings.get("eval_total_s", artefacts["metrics"].get("eval_total_s"))
    if train_s is None or eval_s is None:
        return MISSING
    return round(float(train_s) + float(eval_s), 3)


# ---------------------------------------------------------------------------
# The three projections
# ---------------------------------------------------------------------------


def superseded_run_ids(pairs: list[tuple[dict[str, Any], dict[str, Any]]]) -> set[str]:
    """Run ids of successful runs that a *later* successful run of the same cell replaced.

    Re-running one ``(configuration, seed)`` is normal -- ``ledger.run_dir_for`` suffixes
    ``-2`` rather than overwriting -- but a repeat is not a second seed.  Counted as one,
    ``runs/`` as it stands reports ``n_seeds = 6, seed_list = 0,0,0,1,1,1`` for a two-seed
    experiment, which manufactures a §8.4-compliant aggregate out of six runs of two seeds.
    So the earlier ones are marked with Table 1's registered ``superseded`` outcome (they are
    still listed -- §8.7 deletes nothing) and Table 3 aggregates the survivors.

    "Later" is ledger order, which is append order, which is start order.
    """
    latest: dict[tuple[str, Any], str] = {}
    superseded: set[str] = set()
    for record, artefacts in pairs:
        if record["status"] != "ok":
            continue  # a run that raised replaces nothing
        key = (config_hash_without_seed(artefacts["config"]), record["seed"])
        rid = run_id(record)
        if key in latest:
            superseded.add(latest[key])
        latest[key] = rid
    return superseded


def table1_row(
    record: dict[str, Any], artefacts: dict[str, Any], *, superseded: bool = False
) -> dict[str, Any]:
    """One Table-1 row: the run registry entry for one ledger record."""
    cfg = artefacts["config"]
    core, sde = cfg.get("core", {}), cfg.get("sde", {})
    metrics, git = artefacts["metrics"], artefacts["meta"].get("git", {})
    method = record["method"]

    if method in _USE_PHYS:
        physics = sde.get("physics_anchor", MISSING)
    elif method in METHODS:
        physics = "none"
    else:
        # A baseline trains under its own objective; this config's anchor says nothing
        # about it, and printing it would misattribute one method's setting to another.
        physics = "n/a (external baseline)"

    sha = git.get("sha")
    notes = "; ".join(
        part for part in (
            f"stage={record['stage']}",
            cfg.get("notes", ""),
            f"dirty tree: {', '.join(git.get('dirty_files', ())) or 'reason unrecorded'}"
            if git.get("dirty") else "",
            str(metrics.get("error", "")),
        ) if part
    )
    sigma = metrics.get("system_sigma")
    return {
        "run_id": run_id(record),
        "config_hash": artefacts["meta"].get("config_hash", MISSING),
        "git_sha": MISSING if not sha else f"{sha}{'-dirty' if git.get('dirty') else ''}",
        "seed": core.get("seed", record["seed"]),
        "method": method,
        "system": record["system"],
        "sigma": MISSING if sigma is None else sigma,
        "physics": physics,
        "mic": "on" if method in _USE_MIC else "off",
        "data_loss": sde.get("data_loss", MISSING),
        "continuity": sde.get("continuity_loss", MISSING) if method in _USE_MIC else "n/a",
        "dt": core.get("dt", MISSING),
        "dt_obs": core.get("dt_obs", MISSING),
        "solver": sde.get("solver", MISSING),
        "sde_type": sde.get("sde_type", MISSING),
        "crn": metrics.get("crn", "yes" if sde.get("crn") else MISSING),
        "split": metrics.get("split", MISSING),
        "wall_clock_s": _wall_clock_s(artefacts),
        "device": core.get("device", MISSING),
        "budget": metrics.get("budget", MISSING),
        "outcome": _outcome(record["status"], metrics, superseded=superseded),
        "notes": notes or "",
    }


def table2_rows(record: dict[str, Any], artefacts: dict[str, Any]) -> list[dict[str, Any]]:
    """One Table-2 row per §6 metric of one run, from ``six_axis.json``."""
    ev = artefacts["config"].get("eval", {})
    core = artefacts["config"].get("core", {})
    rid = run_id(record)
    rows = []
    for name, res in sorted(artefacts["six_axis"].get("results", {}).items()):
        axis = str(res.get("axis", MISSING))
        horizon = _T_EVAL_OF_AXIS.get(axis)
        rows.append({
            "run_id": rid,
            "axis": axis,
            "metric": name,
            "value": res.get("value", MISSING),
            "mc_stderr": res.get("mc_stderr", MISSING),
            "n_samples": res.get("n_samples", MISSING),
            "closed_form": "yes" if name in CLOSED_FORM_METRICS else "no",
            "n_paths": ev.get("n_paths", MISSING),
            "n_ics": ev.get("n_ics", MISSING),
            "t_eval": (core if horizon == "t1" else ev).get(horizon, MISSING),
            "dt_eval": ev.get("dt_eval", MISSING),
            "eval_solver": ev.get("solver", MISSING),
            "notes": "incomplete evaluation" if artefacts["six_axis"].get("incomplete") else "",
        })
    return rows


def _bootstrap_ci95(values: list[float], *, n_bootstrap: int, seed: int) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean over seeds (§8.4).

    Its own ``random.Random``, seeded from the caller, so a table rebuilt from unchanged
    inputs is byte-identical -- a table that moves when nothing moved is unauditable.
    """
    import random

    rng = random.Random(seed)
    n = len(values)
    means = sorted(
        statistics.fmean(rng.choices(values, k=n)) for _ in range(n_bootstrap)
    )
    lo = means[max(0, math.floor(0.025 * n_bootstrap) - 1)]
    hi = means[min(n_bootstrap - 1, math.ceil(0.975 * n_bootstrap) - 1)]
    return lo, hi


def table3_rows(
    pairs: list[tuple[dict[str, Any], dict[str, Any]]],
    *,
    n_bootstrap: int = 1000,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Aggregate Tables 1-2 over seeds: one row per (configuration, metric).

    A group of one seed is dropped -- a single value has no spread and a CI over it would be
    a point pretending to be an interval.  Everything else is emitted with ``n_seeds`` and
    the exact ``seed_list``, so §9 can recompute the distribution and see nothing was
    dropped.  See the module docstring for why ``verdict`` is a refusal.
    """
    stale = superseded_run_ids(pairs)
    groups: dict[tuple[str, str], dict[str, Any]] = {}
    for record, artefacts in pairs:
        if record["status"] != "ok":
            continue  # a raised run has no metric to aggregate; it stays in Tables 1 and 5
        if run_id(record) in stale:
            continue  # a repeat of a (config, seed) already counted -- not a second seed
        chash = config_hash_without_seed(artefacts["config"])
        row1 = table1_row(record, artefacts)
        for row2 in table2_rows(record, artefacts):
            if not isinstance(row2["value"], (int, float)):
                continue
            g = groups.setdefault((chash, row2["metric"]), {"row1": row1, "row2": row2,
                                                            "seeds": [], "values": [],
                                                            "mc": []})
            g["seeds"].append(row1["seed"])
            g["values"].append(float(row2["value"]))
            g["mc"].append(float(row2["mc_stderr"]) if
                           isinstance(row2["mc_stderr"], (int, float)) else 0.0)

    out = []
    for (chash, metric), g in sorted(groups.items()):
        if len(g["values"]) < 2:
            continue
        order = sorted(range(len(g["seeds"])), key=lambda i: g["seeds"][i])
        values = [g["values"][i] for i in order]
        lo, hi = _bootstrap_ci95(values, n_bootstrap=n_bootstrap, seed=seed)
        n_seeds = len(values)
        out.append({
            "config_hash": chash[:12],
            "method": g["row1"]["method"],
            "system": g["row1"]["system"],
            "physics": g["row1"]["physics"],
            "mic": g["row1"]["mic"],
            "data_loss": g["row1"]["data_loss"],
            "axis": g["row2"]["axis"],
            "metric": metric,
            "n_seeds": n_seeds,
            "seed_list": ",".join(str(g["seeds"][i]) for i in order),
            "mean": statistics.fmean(values),
            "ci95_lo": lo,
            "ci95_hi": hi,
            # RMS, matching `power.cell_stats`: per-run MC errors combine as variances when
            # the cell mean is formed.  Kept separate from the seed CI (§8.5).
            "mc_stderr_pooled": math.sqrt(statistics.fmean([m * m for m in g["mc"]])),
            "null_vs": "[NOT REGISTERED]",
            "verdict": (
                f"null (n_seeds = {n_seeds} < {MIN_SEEDS}, §8.4)" if n_seeds < MIN_SEEDS
                else "null (comparator and metric direction not registered)"
            ),
        })
    return out


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def render(columns: tuple[str, ...], rows: list[dict[str, Any]]) -> str:
    """A markdown table.  ``|`` is escaped so a cell cannot forge a column boundary."""
    def cell(v: Any) -> str:
        return str(v).replace("|", r"\|").replace("\n", " ")

    body = [f"| {' | '.join(cell(r[c]) for c in columns)} |" for r in rows] or [
        f"| *(no rows)* |{' |' * (len(columns) - 1)}"
    ]
    return "\n".join([f"| {' | '.join(columns)} |",
                      "|" + "---|" * len(columns), *body])


def build(
    ledger: str | Path = LEDGER_PATH,
    *,
    stages: tuple[str, ...] | None = None,
    n_bootstrap: int = 1000,
) -> str:
    """Render Tables 1-3 for every ledger row (optionally filtered to ``stages``)."""
    records = [r for r in read_ledger(ledger) if stages is None or r["stage"] in stages]
    pairs = [(r, load_run(r["run_dir"])) for r in records]

    stale = superseded_run_ids(pairs)
    t1 = [table1_row(r, a, superseded=run_id(r) in stale) for r, a in pairs]
    t2 = [row for r, a in pairs for row in table2_rows(r, a)]
    t3 = table3_rows(pairs, n_bootstrap=n_bootstrap)
    return "\n\n".join([
        f"<!-- generated by scripts/build_tables.py from {ledger}; do not hand-edit (§7) -->",
        f"## Table 1 — run registry ({len(t1)} rows)", render(TABLE1_COLUMNS, t1),
        f"## Table 2 — per-run metric results ({len(t2)} rows)", render(TABLE2_COLUMNS, t2),
        f"## Table 3 — reported aggregates ({len(t3)} rows)", render(TABLE3_COLUMNS, t3),
    ]) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ledger", default=str(LEDGER_PATH), help="ledger to project")
    p.add_argument("--stage", nargs="+", default=None,
                   help="keep only these ledger stages, e.g. --stage final")
    p.add_argument("-o", "--out", default=None, help="write here instead of stdout")
    args = p.parse_args(argv)

    text = build(args.ledger, stages=None if args.stage is None else tuple(args.stage))
    if args.out is None:
        sys.stdout.write(text)
    else:
        Path(args.out).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
