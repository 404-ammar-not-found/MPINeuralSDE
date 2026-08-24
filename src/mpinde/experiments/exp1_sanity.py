r"""Experiment 1 -- end-to-end sanity run, and the cost measurement everything else is sized from.

Paper section: §5 Tier 1 (2D coupled double well), §6 (the six evaluation axes), §8.1 (every
number traces to a committed run directory), §8.4 (>= 5 seeds), §8.5 (Monte-Carlo error is a
real error bar), §8.7 (losing runs stay in the ledger).

Configuration lives in ``configs/exp1_sanity.py`` and **nothing is hardcoded here**.

WHERE THE EVALUATION LIVES
==========================
The six-axis §6 evaluation used to live *in this file*, which made it reachable from exp 1
and from nowhere else -- the Experiment 3 grid trained 1,320 configurations and evaluated
none of them.  It now lives in :mod:`mpinde.experiments.evaluation` and **both** experiments
enter through :func:`~mpinde.experiments.evaluation.evaluate_run`, so exp 1's proof that the
pipeline emits an admissible row is a proof about the code the graded runs use.  The names
re-exported below (``six_axis_report``, ``check_admissible``, ``SixAxisReport``,
``AdmissibilityError``, ``W2_MAX_SAMPLES``, ``CLOSED_FORM_METRICS``) are that module's; they
are kept importable from here because exp 1's documentation and self-check refer to them.

TWO JOBS
========
**A. Prove the pipeline produces an admissible row.**  One pass of config -> seeding -> IC
sampling -> SDE training under the composite loss -> checkpoint -> the six-axis §6
evaluation -> ``MetricResult``s with Monte-Carlo error -> a committed run directory -> a
``RESULTS_LEDGER.md`` row.  :func:`check_admissible` then re-reads what was produced and
**raises** if any §8 requirement is unmet -- no git SHA, a missing ``mc_stderr``, a missing
``g_norm_trajectory``, a non-finite metric.  Exp 1 exists to find those now rather than after
the cloud budget is spent, so the failure is loud and the run is still recorded: the check
runs *inside* the ``open_run`` block, so ``metrics.json`` is flushed and the ledger row is
appended with ``status = raised:AdmissibilityError`` before the exception propagates (§8.7).

**B. Emit the numbers experiments 2 and 3 are sized from.**  Every run writes
``timings.json`` into its run directory: wall clock and epochs/second for training,
**per-axis** evaluation cost measured separately from training cost, peak resident memory,
device, parameter count and function evaluations.  Nothing is copied by hand between
experiments -- ``experiments/costing.py`` reads these files.

WHY THE PER-AXIS SPLIT IS NOT DECORATION
========================================
Two axes have a cost that does not scale like training does, and a cost model built on
"training time x number of runs" would be wrong by a large factor:

* **axis 3a (rare events)** needs trajectories long enough to contain barrier crossings.  Its
  rollout is ``t_long / t1`` times longer than a training rollout -- a factor 10 at the
  exp-1 settings -- and it cannot be shortened without censoring every first passage.
* **axis 1 / axis 2 (W2)** is the exact optimal-transport distance, whose solver is
  superquadratic in the sample count and is then bootstrapped ``n_bootstrap`` times.
  Measured on this machine (2-D Gaussians, ``n_bootstrap = 100``): 0.37 s at ``n = 256``,
  1.64 s at ``n = 512``, 7.10 s at ``n = 1024``.  That is a factor **19 for a factor 4** in
  ``n``, so an evaluation ensemble sized for axis 2's density estimate makes W2 the dominant
  cost of the whole experiment.  :data:`W2_MAX_SAMPLES` caps it and the cap is reported.

WHAT EXP 1 MAY NOT BE USED FOR
==============================
``configs.exp1_sanity.SEEDS`` has two entries.  §8.4 requires >= 5 and calls a gap below the
seed spread a null result, so :func:`main` computes the per-method spread, labels every
comparison ``null (n_seeds < 5)``, and writes that verdict into the summary rather than
ranking the methods.  Exp 1 exercises the comparison machinery; it does not produce a
comparison.

CONVENTIONS -- CRN AND ITO
==========================
Stated once, in :mod:`mpinde.experiments.evaluation`, because they are properties of the
evaluation and not of this experiment: which axis is pathwise and what shared its Brownian
path (§9 CRN leakage), and the one place a state-dependent ``g_phi`` is approximated by a
constant ``D`` for the Lebowitz--Spohn entropy-production estimator.  Duplicating them here
is how the prose would come to describe a different evaluation from the one that runs.
"""

from __future__ import annotations

import json
import platform
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import torch

from mpinde.core.config import RunConfig
from mpinde.core.ledger import Run, open_run
from mpinde.core.protocols import MetricResult
from mpinde.experiments.evaluation import (
    AXIS1_CHUNK_PATHS,
    CLOSED_FORM_METRICS,
    N_BOOTSTRAP_MC,
    N_LONG_PATHS,
    W2_MAX_SAMPLES,
    AdmissibilityError,
    SixAxisReport,
    _finite_paths,
    _stratified_ics,
    _stratum_bounds,
    _support_box,
    _uniform_ics,
    check_admissible,
    evaluate_run,
    peak_memory_bytes,
    six_axis_report,
    timed,
)
from mpinde.sde.model import MPINeuralSDE
from mpinde.sde.train import SDETrainResult, train
from mpinde.systems.sde.double_well_2d import DoubleWell2D

__all__ = [
    "CLOSED_FORM_METRICS",
    "W2_MAX_SAMPLES",
    "AdmissibilityError",
    "SixAxisReport",
    "check_admissible",
    "main",
    "run_one",
    "six_axis_report",
]

# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------


def run_one(cfg: RunConfig, *, root: str | Path = "runs",
            ledger: str | Path | None = None) -> dict[str, Any]:
    """Train, checkpoint, evaluate, verify, and record one ``(method, seed)`` cell.

    Everything happens inside ``open_run``, so a run that raises anywhere -- including in
    :func:`check_admissible` -- still leaves ``config.json``, ``meta.json``, ``metrics.json``
    and a ledger row behind (§8.7).

    Args:
        cfg: from ``configs/exp1_sanity.py``.
        root: runs root.
        ledger: markdown ledger; ``None`` uses ``mpinde.core.ledger.LEDGER_PATH``.

    Returns:
        A flat record of the run: run directory, status, timings and every metric.  Also
        written to ``<run_dir>/timings.json`` and ``<run_dir>/six_axis.json``.
    """
    from mpinde.core.ledger import LEDGER_PATH

    device = torch.device(cfg.core.device)
    system = DoubleWell2D(sigma=_SIGMA_OF[cfg.system], circulation=0.0)
    timings: dict[str, float] = {}

    # `stage="smoke"`, not the `"unstaged"` default: exp 1 is a wiring and cost probe at 2
    # seeds (§8.4 needs 5), so its rows are a pipeline check and never a result. Left
    # unstaged they were indistinguishable from a row whose author simply never declared
    # what it was, which is the exact failure the column exists to prevent.
    with open_run(
        cfg, stage="smoke", root=root, ledger=LEDGER_PATH if ledger is None else ledger
    ) as run:
        run.log(split="val", crn="yes", budget=f"{cfg.core.epochs} epochs, no tuning")
        with timed(timings, "train_s", device):
            result = train(cfg.method, system, cfg, run=run)
        torch.save(result.best_state, run.path("best.pt"))
        # Logged before evaluation, not after: `evaluate_run` ends in `check_admissible`,
        # which raises on a violation, and `timings.json` below is then never reached.
        # `open_run` flushes `run.metrics` unconditionally (§8.7), so putting the training
        # cost there keeps Job B's measurement even for a run that fails admissibility.
        run.log(train_s=timings["train_s"], train_s_per_epoch=timings["train_s"] / cfg.core.epochs)

        model = MPINeuralSDE.from_config(cfg)
        model.load_state_dict(result.best_state)
        # The shared §6 evaluation: logs every MetricResult, writes `six_axis.json` and
        # `noise_provenance.json`, and runs `check_admissible` last.  Experiment 3 calls the
        # same function on the same arguments, which is what stops the two diverging.
        report = evaluate_run(model, system, cfg, result, run=run,
                              train_wall_clock_s=timings["train_s"])
        run.log(best_val_mse=result.best_val_mse,
                n_nonfinite_skipped=result.n_nonfinite_skipped)

        timings.update(report.timings)
        timings["epochs_per_s"] = cfg.core.epochs / timings["train_s"]
        timings["train_s_per_epoch"] = timings["train_s"] / cfg.core.epochs
        cost = {
            "run_dir": str(run.dir),
            "config_hash": cfg.config_hash(),
            "method": cfg.method,
            "seed": cfg.core.seed,
            "device": cfg.core.device,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "epochs": cfg.core.epochs,
            "n_params": int(report.results["n_params"].value),
            "nfe_axis1_drift": int(report.results["nfe"].value),
            "timings_s": timings,
            # Every knob the *evaluation* cost depends on, so `exp3_full._cost_from_exp1`
            # can refuse to price a grid run whose budget differs from the measured one --
            # axis 1 alone scales as (paths) x (t1 / dt_eval), a factor 100 between exp 1
            # and the graded grid.
            "eval_budget": {
                "n_ics": cfg.eval.n_ics, "n_paths": cfg.eval.n_paths,
                "t1": cfg.core.t1, "dt_obs": cfg.core.dt_obs,
                "t_long": cfg.eval.t_long, "dt_eval": cfg.eval.dt_eval,
                "n_long_paths": N_LONG_PATHS, "w2_max_samples": W2_MAX_SAMPLES,
                "n_bootstrap_mc": N_BOOTSTRAP_MC, "axis1_chunk_paths": AXIS1_CHUNK_PATHS,
            },
            "memory": peak_memory_bytes(device),
        }
        run.save_json("timings.json", cost)
        run.save_json("g_norm_trajectory.json", result.g_norm_trajectory)

        return {"run_dir": str(run.dir), "status": "ok", "cost": cost,
                "metrics": {k: v.as_dict() for k, v in report.results.items()},
                "scalars": report.scalars}


#: System parameters keyed by ``RunConfig.system``.  One entry today; a dict rather than a
#: bare constant so adding Tier 2-4 is a data change, not a code change.
_SIGMA_OF: dict[str, float] = {"double_well_2d": 0.5}


# ---------------------------------------------------------------------------
# The experiment
# ---------------------------------------------------------------------------


def main(
    build: Callable[..., RunConfig],
    methods: tuple[str, ...],
    seeds: tuple[int, ...],
    *,
    device: str = "cpu",
    epochs: int = 60,
    root: str | Path = "runs",
    ledger: str | Path | None = None,
    out: str | Path | None = None,
) -> dict[str, Any]:
    """Run the ``methods x seeds`` grid and write the exp-1 summary.

    A cell that raises is **recorded and stepped over**, not aborted on: §8.7 keeps losing
    runs, and one method failing must not cost the measurements of the other three.  The
    exception text lands in the summary and, via ``open_run``, in the ledger row.

    Args:
        build: the config factory, i.e. ``configs.exp1_sanity.build``.  Injected rather than
            imported so ``src/`` never depends on ``configs/``.
        methods: methods to run.
        seeds: seeds to run.  **Fewer than 5 makes every comparison null (§8.4)** and this
            function says so in the summary rather than ranking anything.
        device / epochs: forwarded to ``build``.
        root: runs root.
        ledger: markdown ledger; ``None`` uses the repo default.
        out: where to write the summary; ``None`` writes ``<root>/exp1_summary-<device>.json``.

    Returns:
        The summary dict, also written to the path named by ``out``.
    """
    rows: list[dict[str, Any]] = []
    for method in methods:
        for seed in seeds:
            cfg = build(method, seed, device=device, epochs=epochs)
            try:
                rows.append({"method": method, "seed": seed,
                             **run_one(cfg, root=root, ledger=ledger)})
            except Exception as exc:
                rows.append({"method": method, "seed": seed, "status": "failed",
                             "error": f"{type(exc).__name__}: {exc}"})

    ok = [r for r in rows if r["status"] == "ok"]
    summary: dict[str, Any] = {
        "n_cells": len(rows),
        "n_ok": len(ok),
        "n_seeds": len(seeds),
        "seeds": list(seeds),
        "device": device,
        "epochs": epochs,
        # §8.4.  Stated as data, so a downstream table generator cannot miss it.
        "seed_count_meets_prereg_minimum": len(seeds) >= 5,
        "verdict": (
            "null (n_seeds < 5): exp 1 exercises the comparison machinery and reports no "
            "comparison. §8.4 makes a gap below the seed spread a null result and 2 seeds "
            "cannot resolve a spread."
            if len(seeds) < 5 else "n_seeds >= 5: aggregate with the Table-3 generator"
        ),
        "rows": rows,
    }
    if ok:
        summary["cost_model"] = _cost_model(ok)
    # Device-scoped by default.  A one-cell device probe (`--device mps`) writing to the same
    # filename as the full grid overwrote the grid's cost model on the first attempt at this,
    # and the loss is silent: `timings.json` survives per run, so nothing errors and the
    # aggregate is simply gone.  Naming it after the device is cheaper than remembering.
    target = Path(out) if out is not None else Path(root) / f"exp1_summary-{device}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(summary, indent=2, sort_keys=True, default=str),
                      encoding="utf-8")
    summary["summary_path"] = str(target)
    return summary


def _selfcheck() -> None:
    """Assert :func:`check_admissible` actually rejects each §8 violation.  <0.1 s, no training.

    Run with ``python -c "from mpinde.experiments.exp1_sanity import _selfcheck; _selfcheck()"``.

    This is the one piece of exp-1 logic whose *failure mode is silence*: a gate that never
    fires is indistinguishable from a pipeline that never violates anything, and the whole
    point of exp 1 is to find the violations before the cloud budget is spent.  So each of
    the five checks is exercised against a report that violates exactly it, and against one
    that violates nothing.

    The rejections are spelled as plain ``assert`` statements over a boolean helper rather
    than as a helper that raises: ``tests/test_selfchecks.py`` counts ``assert`` nodes by AST
    walk as its non-vacuity floor, and a block whose checks live inside a helper's ``raise``
    reports a count of 1 no matter how much it verifies -- which is indistinguishable, to
    that floor, from a self-check that was gutted.
    """
    from dataclasses import replace as _replace
    from types import SimpleNamespace

    from mpinde.core.config import CoreConfig, RunConfig
    from mpinde.core.ic_samplers import IC_REGIONS
    from mpinde.core.ledger import GitProvenance

    cfg = RunConfig(core=_replace(CoreConfig(), epochs=3))
    good_git = GitProvenance(sha="0" * 40, dirty=False, dirty_files=(), root="")
    train_ok = SimpleNamespace(g_norm_trajectory=[0.3, 0.3, 0.3])

    def report(**over: Any) -> SixAxisReport:
        rep = SixAxisReport()
        for axis in ("1", "2", "3a", "3b", "4", "5", "6"):
            rep.add(axis, f"m{axis}", MetricResult(1.0, 0.1, 8))
        rep.add("6", "n_params", MetricResult(38148.0, 0.0, 1))  # closed form: 0.0 is legal
        for name, res in over.items():
            rep.results[name] = res
        return rep

    def rejects(run: Any, rep: SixAxisReport, tr: Any, fragment: str) -> bool:
        """``True`` iff ``check_admissible`` raised *and* named ``fragment`` as the reason.

        Both halves matter: a check that raises for the wrong reason would pass a bare
        "did it raise" test while leaving the violation it was written for undetected.

        Duck-typed stand-ins: ``check_admissible`` reads only ``run.git.sha`` and
        ``tr.g_norm_trajectory``, and building a real :class:`~mpinde.core.ledger.Run` would
        need a run directory -- i.e. the self-check would need the pipeline it guards.
        """
        try:
            check_admissible(cast(Run, run), rep, cast(SDETrainResult, tr), cfg)
        except AdmissibilityError as exc:
            return fragment in str(exc)
        return False

    def accepts(run: Any, rep: SixAxisReport, tr: Any) -> bool:
        """``True`` iff ``check_admissible`` passed the run."""
        try:
            check_admissible(cast(Run, run), rep, cast(SDETrainResult, tr), cfg)
        except AdmissibilityError:
            return False
        return True

    ok_run = SimpleNamespace(git=good_git)
    short = SixAxisReport()
    for axis in ("1", "2", "3a", "3b", "4"):  # axes 5 and 6 missing
        short.add(axis, f"m{axis}", MetricResult(1.0, 0.1, 8))

    assert accepts(ok_run, report(), train_ok), "a clean run was rejected"
    assert rejects(SimpleNamespace(git=_replace(good_git, sha="")), report(), train_ok,
                   "no git SHA"), "§8.1: an empty git SHA was accepted"
    assert rejects(SimpleNamespace(git=_replace(good_git, sha="unavailable")), report(),
                   train_ok, "no git SHA"), "§8.1: git.sha='unavailable' was accepted"
    assert rejects(ok_run, report(m1=MetricResult(1.0, 0.0, 8)), train_ok,
                   "not declared closed-form"), "§8.5: a zero mc_stderr was accepted"
    assert rejects(ok_run, report(m2=MetricResult(float("nan"), 0.1, 8)), train_ok,
                   "non-finite value"), "a NaN metric value was accepted"
    assert rejects(ok_run, report(m2=MetricResult(1.0, float("inf"), 8)), train_ok,
                   "non-finite mc_stderr"), "an infinite mc_stderr was accepted"
    assert rejects(ok_run, report(), SimpleNamespace(g_norm_trajectory=[0.3, 0.3]),
                   "exactly one per"), "§4 F2: a short g_norm_trajectory was accepted"
    assert rejects(ok_run, report(), SimpleNamespace(g_norm_trajectory=[]),
                   "mandatory in every run"), "§4 F2: a missing g_norm_trajectory was accepted"
    assert rejects(ok_run, short, train_ok, "['5', '6']"), "§6: two missing axes were accepted"

    # §8.3: the evaluation ICs are ONE set, shared by every method and every seed.  Until
    # 2026-08-14 `six_axis_report` drew them from `cfg.core.seed`, so each seed replicate was
    # scored on a different set -- which is not a held-out set in the registered sense, and
    # which silently de-paired the closure comparison (`experiments.power` is a paired
    # analysis and part of its "paired" difference was between-IC-set noise).  Asserted here
    # rather than in the evaluation module because this is the block that proves the pipeline
    # emits an admissible row, and a per-seed evaluation set makes the row inadmissible.
    import torch as _torch

    from mpinde.core.seeding import split_context, split_stream

    _dev, _dt = _torch.device("cpu"), _torch.float32
    _stream = split_stream("val", "held_out_ics")
    _ics = [
        _uniform_ics(_replace(cfg, core=_replace(cfg.core, seed=s)), 16,
                     generator=split_context("val").fork(_stream), device=_dev, dtype=_dt)
        for s in (0, 1, 4)
    ]
    assert all(_torch.equal(_ics[0], other) for other in _ics[1:]), (
        "§8.3: the evaluation ICs moved with cfg.core.seed, so the seed replicates of one "
        "cell were scored on different inputs"
    )
    # Non-vacuity: the assertion above must not be passing because the draw is degenerate.
    assert _ics[0].shape == (16, cfg.core.state_dim) and _ics[0].std() > 0.0, _ics[0]
    # ...and the val split must genuinely be a different stream from the train one, or
    # "held out" is a comment rather than a property.
    assert split_context("val").seed != cfg.core.seed, "the val split collides with the run seed"

    # §6 axis 1 stratification (2026-08-14).  The claim this project makes is extrapolation
    # across initial conditions; before today every axis-1 number was computed on ICs drawn
    # from the SAME box the training sampler uses, which grades generalisation inside the
    # support.  These assertions pin the three things that make the distinction real.
    _grid_cfg = _replace(cfg, system="double_well_2d")
    _bands = _stratum_bounds(_grid_cfg)
    _centre, _half = _support_box(_grid_cfg)
    _ics_s, _labels = _stratified_ics(
        _grid_cfg, 32, generator=split_context("val").fork(_stream), device=_dev, dtype=_dt
    )
    # (a) every IC lands in the band it is labelled with -- otherwise "exterior" is a name,
    #     not a region, and the extrapolation column would grade the wrong points.
    _radius = ((_ics_s.double() - _centre) / _half).abs().amax(dim=-1)
    for _name, _lo, _hi in _bands:
        _sel = [i for i, s in enumerate(_labels) if s == _name]
        assert _sel, f"stratum {_name} is empty; a stratum present in the bands must be drawn"
        _r = _radius[_sel]
        assert bool(((_r > _lo - 1e-9) & (_r <= _hi + 1e-9)).all()), (_name, _lo, _hi, _r)
    # (b) the exterior stratum exists and reaches genuinely outside the training support --
    #     non-vacuity: with `EXTRAP_ABS_MAX` empty this whole feature degrades to "unseen ICs
    #     inside the box", which is the state being fixed.
    assert "exterior" in {b[0] for b in _bands}, _bands
    assert float(_radius.max()) > 1.0, "no evaluation IC lies outside the training support"
    # (c) the cross-basin stratum exists IFF training was restricted, and is the exact
    #     complement of the training region.  Under the registered `ic_region="full"` it must
    #     be ABSENT, not empty: the box is symmetric about the separatrix, so "a basin no
    #     training IC came from" names a region that does not exist and reporting an empty
    #     column would dress that vacuity up as a measurement.  Measured on the real
    #     samplers: P(u > 0) = 0.4972 unrestricted, 1.0000 restricted.
    assert "cross_basin" not in _labels, "cross_basin is vacuous at ic_region='full'"
    _restricted = _replace(_grid_cfg, core=_replace(_grid_cfg.core, ic_region="upper_basin"))
    _ics_r, _labels_r = _stratified_ics(
        _restricted, 32, generator=split_context("val").fork(_stream), device=_dev, dtype=_dt
    )
    assert "cross_basin" in _labels_r, _labels_r
    _normal, _offset = IC_REGIONS["upper_basin"]
    _u = (_ics_r.double() * torch.tensor(_normal, dtype=torch.float64)).sum(-1)
    _cross = [i for i, s in enumerate(_labels_r) if s == "cross_basin"]
    _inside = [i for i, s in enumerate(_labels_r) if s in ("interior", "boundary")]
    assert bool((_u[_cross] <= _offset).all()), "cross_basin leaked into the training region"
    assert bool((_u[_inside] > _offset).all()), "in-support strata left the training region"
    # ...and a restricted run must not collide with its unrestricted twin in the ledger.
    assert _restricted.config_hash() != _grid_cfg.config_hash()
    # (d) censoring keeps the row alive: one diverged path must cost one path, not six axes.
    _p, _t = torch.zeros(4, 3, 2), torch.zeros(4, 3, 2)
    _p[1, 0, 0] = float("inf")
    _kept_p, _kept_t, _dropped = _finite_paths(_p, _t)
    assert _kept_p.shape[1] == 2 and abs(_dropped - 1 / 3) < 1e-9, (_kept_p.shape, _dropped)
    assert bool(torch.isfinite(_kept_p).all()), _kept_p

    print("OK -- check_admissible rejects all 8 injected §8 violations and accepts the clean run")


def _cost_model(ok: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-run cost, measured -- the input experiments 2 and 3 are sized from (Job B).

    Reports the **median** over cells, not the mean: with a handful of runs on a laptop one
    scheduling hiccup moves a mean and does not move a median.  ``train`` and ``eval`` are
    kept separate at every level because they scale with different things -- training with
    epochs, evaluation with the Monte-Carlo budget and ``t_long`` -- so a single
    "seconds per run" would mis-extrapolate whichever one a later experiment changes.
    """
    def med(values: list[float]) -> float:
        s = sorted(values)
        n = len(s)
        return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])

    times = [r["cost"]["timings_s"] for r in ok]
    axes = [k for k in times[0] if k.startswith("axis")]
    train_s = med([t["train_s"] for t in times])
    eval_s = med([t["eval_total_s"] for t in times])
    return {
        "n_runs_measured": len(ok),
        "median_train_s": train_s,
        "median_eval_total_s": eval_s,
        "median_total_s": train_s + eval_s,
        "eval_fraction_of_run": eval_s / (train_s + eval_s),
        "median_train_s_per_epoch": med([t["train_s_per_epoch"] for t in times]),
        "median_axis_s": {a: med([t[a] for t in times]) for a in sorted(axes)},
        "epochs": ok[0]["cost"]["epochs"],
        "device": ok[0]["cost"]["device"],
        "eval_budget": ok[0]["cost"]["eval_budget"],
        "note": (
            "Training scales with epochs; evaluation does not. Extrapolate them separately: "
            "a run at E epochs costs median_train_s_per_epoch * E + median_eval_total_s at "
            "this eval_budget. Changing n_paths, n_ics, t_long or w2_max_samples changes the "
            "second term and nothing in the first."
        ),
    }
