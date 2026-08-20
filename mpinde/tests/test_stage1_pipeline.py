"""Tests for the Stage-1 / Stage-2 launch path: run staging, table generation, CLI defaults.

Paper section: §7 (tables are generated, never hand-typed), §8.1 (provenance), §8.2 (what a
row *is*), §8.4 (>= 5 seeds before anything is reportable).

Every test here exists because an audit found a defect that the suite did not see, and each
names the defect it was written against.  All of them are cheap: nothing trains.

WHAT THESE GUARD, AND THE BUG EACH ONE TARGETS
==============================================
1. ``stage=`` was never passed by ``exp1_sanity`` or ``exp3_full``, so every row they wrote
   said ``unstaged`` -- "nobody declared what this was" -- including the graded 1,380-run
   grid, which is exactly the case the column was added to distinguish.  The default makes
   the omission invisible, so the assertion is on the *written row*, not on the call.
2. Nothing projected the ledger into Tables 1-3.  They read ``*(no rows)*`` regardless of
   how many runs existed, and §7 says the tables are generated.
3. ``scripts/run_exp2.py``'s ``--mic-batch`` default was 32 while the Experiment-3 grid uses
   64, so the bare ``python scripts/run_exp2.py`` its own docstring advertises died on
   ``exp2_pilot``'s grid-lock guard.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "scripts"))

import build_tables  # noqa: E402  (scripts/ is not a package; see run_exp1.py's docstring)
import sweep_report  # noqa: E402  (same reason)

from mpinde.core.config import CoreConfig, RunConfig  # noqa: E402
from mpinde.core.ledger import open_run, read_ledger  # noqa: E402

# ---------------------------------------------------------------------------
# 1. Every experiment declares what its rows are (§8.2)
# ---------------------------------------------------------------------------


def _stage_of_experiment(module_name: str, function: str) -> str:
    """The ``stage=`` an experiment's ``open_run`` call site passes, read from the source.

    A source read and not a run: reaching ``exp3_full``'s call site means training a graded
    cell, and the assertion is about one keyword.  Anchored on ``open_run(`` so it breaks if
    the call moves, rather than grepping for the word ``stage`` anywhere in the file.
    """
    import ast
    import importlib
    import inspect

    src = inspect.getsource(getattr(importlib.import_module(module_name), function))
    tree = ast.parse(src.lstrip() if src.startswith(" ") else src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "open_run":
            for kw in node.keywords:
                if kw.arg == "stage":
                    return ast.unparse(kw.value)
    return "<not passed>"


@pytest.mark.parametrize(
    ("module_name", "function", "expected"),
    [("mpinde.experiments.exp1_sanity", "run_one", "'smoke'"),
     ("mpinde.experiments.exp3_full", "train_cell", "stage_for(smoke_epochs)")],
)
def test_every_experiment_declares_its_ledger_stage(
    module_name: str, function: str, expected: str
) -> None:
    """No experiment may fall through to ``open_run``'s ``"unstaged"`` default.

    ``unstaged`` means "nobody said what this row was", which for the graded grid is
    indistinguishable from an undeclared row -- the failure the column exists to prevent.
    ``exp2_pilot`` already declared its stage; these two did not.

    Asserted on *which* expression is passed, not merely that some ``stage=`` is.  Measured
    2026-07-28: with only the "some keyword" check, editing ``exp1_sanity``'s ``"smoke"`` to
    ``"final"`` -- stamping a 2-seed wiring probe as a graded result, §8.4 -- left this file
    at 12 passed.  ``exp3_full`` passes a *derivation*, whose two branches are pinned by
    :func:`test_exp3_stage_follows_the_smoke_budget` below; a literal there would be the
    real bug (one of the two sweeps mislabelled).
    """
    passed = _stage_of_experiment(module_name, function)
    assert passed != "<not passed>", (
        f"{module_name}.{function} calls open_run without stage=, so its rows say "
        "'unstaged'. See mpinde.core.ledger.LEDGER_STAGES."
    )
    assert passed == expected, (
        f"{module_name}.{function} passes stage={passed}, expected {expected}"
    )


def test_exp3_stage_follows_the_smoke_budget() -> None:
    """Both branches of the grid's stage derivation, which no source read can check.

    THE BUG THIS TARGETS: with the sense of the condition inverted, the graded 1,380-run
    grid is stamped ``smoke`` and a 2-epoch smoke sweep is stamped ``final`` -- the ledger's
    only "is this a result" column, wrong on both sweeps, with every other artefact of both
    looking right.  Measured 2026-07-28: inverting it left this file at 12 passed.
    """
    from mpinde.experiments.exp3_full import stage_for

    assert stage_for(None) == "final", "the graded grid must not be stamped smoke"
    assert stage_for(2) == "smoke", "a --smoke-epochs sweep must not be stamped final"
    # Both words must be ones `read_ledger` and `build_tables --stage` recognise.
    from mpinde.core.ledger import LEDGER_STAGES

    assert {stage_for(None), stage_for(2)} <= set(LEDGER_STAGES)


@pytest.mark.parametrize(("smoke_epochs", "expected"), [(2, "smoke"), (None, "final")])
def test_the_grid_stamps_the_stage_its_own_budget_implies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, smoke_epochs: int | None, expected: str
) -> None:
    """The stage that reaches the LEDGER ROW, for both budgets ``run_exp3.py`` can launch.

    THE HOLE THIS CLOSES, measured 2026-07-29 in a PYTHONPATH-shadowed copy of src/.  The
    two tests above pin ``stage_for`` as a pure function and pin its call site by comparing
    the argument's *source text* to ``"stage_for(smoke_epochs)"``.  Neither reads a value.
    Inserting one line into ``train_cell`` -- ``smoke_epochs = None``, AFTER
    ``cfg = run_config(..., smoke_epochs=smoke_epochs)``, so the run still trains the smoke
    budget and lands in the smoke config's own directory -- leaves the call site's text
    byte-identical, leaves ``stage_for`` untouched, and stamps every ``--smoke-epochs``
    sweep ``final``.  It left the whole 392-test suite green.

    So this drives ``train_cell`` itself and asserts on the row ``read_ledger`` returns.
    Nothing trains: ``sde.train.train`` and ``evaluation.evaluate_run`` are replaced, which
    is legitimate here because the subject is one column of the ledger, not the model.  The
    second arm (``None`` -> ``final``) is what stops the fix being "hardcode ``smoke``".
    """
    import types

    import torch

    from mpinde.experiments.exp3_full import train_cell
    from mpinde.experiments.grid import enumerate_cells

    result = types.SimpleNamespace(
        best_state={"w": torch.zeros(1)},
        best_val_mse=0.5,
        load_best=lambda: None,
    )
    monkeypatch.setattr("mpinde.sde.train.train", lambda *a, **k: result)
    monkeypatch.setattr("mpinde.experiments.evaluation.evaluate_run", lambda *a, **k: None)

    cell = next(c for c in enumerate_cells() if c.impl().implemented)
    ledger = tmp_path / "L.md"
    train_cell(cell, runs_root=tmp_path / "runs", ledger=ledger, smoke_epochs=smoke_epochs)

    rows = read_ledger(ledger)
    assert len(rows) == 1, rows
    assert rows[0]["stage"] == expected, (
        f"train_cell(smoke_epochs={smoke_epochs!r}) wrote stage={rows[0]['stage']!r} into the "
        f"ledger, expected {expected!r} -- the column that says whether the row is a result"
    )


def test_the_written_ledger_row_carries_the_stage(tmp_path: Path) -> None:
    """The stage reaches the *row*, not just the call -- and ``unstaged`` is still the default.

    Non-vacuity in the second arm: without it this passes under an ``open_run`` that ignores
    ``stage`` entirely and hardcodes ``"smoke"`` into every row.
    """
    ledger = tmp_path / "L.md"
    for stage, expected in (("smoke", "smoke"), (None, "unstaged")):
        cfg = RunConfig(name=f"stage-probe-{expected}", method="NeuralSDE",
                        system="double_well_2d")
        kwargs: dict[str, Any] = {} if stage is None else {"stage": stage}
        with open_run(cfg, root=tmp_path / "runs", ledger=ledger, **kwargs) as run:
            run.log(probe=1.0)
    rows = read_ledger(ledger)
    assert [r["stage"] for r in rows] == ["smoke", "unstaged"]


def _capable(**over: Any) -> Any:
    """A stand-in system carrying every :data:`REQUIRED_CAPABILITIES` attribute.

    Passes ``missing_capabilities`` (which is a ``hasattr`` check) so ``evaluate_run`` gets
    past the gate and reaches the ``system_sigma`` record.  It then dies in
    ``six_axis_report`` on the ``None`` config, which is after the line under test and is
    what keeps this test free of any rollout.
    """
    from types import SimpleNamespace

    from mpinde.experiments.evaluation import REQUIRED_CAPABILITIES

    return SimpleNamespace(**{**dict.fromkeys(REQUIRED_CAPABILITIES, 0.0), **over})


def _logging_run() -> tuple[Any, dict[str, Any]]:
    """A fake ``Run`` whose ``log`` records into the returned dict."""
    from types import SimpleNamespace

    logged: dict[str, Any] = {}
    return SimpleNamespace(log=lambda **kw: logged.update(kw)), logged


@pytest.mark.parametrize(
    ("sigma", "expected"),
    [(0.5, 0.5),                                    # a plain float
     ("tensor0d", 0.5),                             # a 0-d buffer, the DoubleWell2D case
     ("matrix", "NO_SCALAR_SIGMA")],                # a (2, 2) factor, the OU case
)
def test_evaluate_run_records_the_systems_noise_amplitude(sigma: Any, expected: Any) -> None:
    """Table 1's ``sigma`` column has a source, and it is never a number nobody measured.

    THE BUG: the true noise amplitude lives on the system class and reached no artefact --
    not ``config.json``, not ``metrics.json`` -- so a Table-1 row could only leave the column
    blank or have the table generator guess.  Recorded in ``evaluate_run`` because that is
    the one function both Experiment 1 and the Experiment 3 grid evaluate through.

    THE BUG THE MATRIX CASE TARGETS: the first fix read ``float(system.sigma)``.  That is a
    scalar assumption, and ``OrnsteinUhlenbeck.sigma`` is a ``(D, M)`` buffer -- the Gate-1
    testbed -- so the call raised ``ValueError: only one element tensors can be converted to
    Python scalars`` from inside the one seam both experiments evaluate through.
    """
    import torch

    from mpinde.experiments.evaluation import NO_SCALAR_SIGMA, evaluate_run

    # Pinned here, not just used: with the sentinel edited to 0.0 the column reads as
    # "measured, and the noise was off", which is precisely the claim it exists to refuse.
    assert isinstance(NO_SCALAR_SIGMA, str), (
        f"NO_SCALAR_SIGMA = {NO_SCALAR_SIGMA!r} is a number; Table 1's sigma column would "
        "then report a value for a system that has none"
    )
    value = {"tensor0d": torch.tensor(0.5), "matrix": 0.3 * torch.eye(2)}.get(sigma, sigma)
    want = NO_SCALAR_SIGMA if expected == "NO_SCALAR_SIGMA" else expected

    run, logged = _logging_run()
    # Dies inside `six_axis_report` on the None config -- after the record under test.
    with pytest.raises(AttributeError):
        evaluate_run(None, _capable(sigma=value), None, None,  # type: ignore[arg-type]
                     run=run, train_wall_clock_s=0.0)
    assert logged["system_sigma"] == want


@pytest.mark.parametrize("kind", ["ou_matrix_sigma", "lorenz_name_collision", "no_sigma"])
def test_a_system_that_cannot_be_graded_is_refused_by_name_and_records_no_sigma(
    kind: str,
) -> None:
    """The capability refusal comes first, and an ungraded run quotes no amplitude.

    TWO BUGS, both measured 2026-07-28 on the working tree:

    1. ``OrnsteinUhlenbeck`` reached ``ValueError: only one element tensors can be converted
       to Python scalars`` instead of the ``AdmissibilityError`` naming the six capabilities
       it lacks.  OU is the Gate-1 testbed and that named refusal is the entire point of the
       guard; the cause was ordering -- the sigma record was placed ahead of it.
    2. ``Lorenz63`` recorded ``system_sigma = 10.0``, which is the **Prandtl number**, a
       drift parameter (``systems/ode/lorenz63.py`` warns about this exact collision in its
       own docstring).  It reached ``metrics.json``, the ledger row and Table 1's ``sigma``
       column, labelled "true noise amplitude".  A system that cannot be graded now records
       no amplitude at all, which Table 1 prints as ``[NOT RECORDED]``.
    """
    from types import SimpleNamespace

    from mpinde.experiments.evaluation import (
        AdmissibilityError,
        evaluate_run,
        missing_capabilities,
    )
    from mpinde.systems.ode.lorenz63 import Lorenz63
    from mpinde.systems.sde.ou import OrnsteinUhlenbeck

    system = {
        # Hurwitz drift (a stationary law exists) with a (2, 2) diffusion factor.
        "ou_matrix_sigma": lambda: OrnsteinUhlenbeck([[-1.0, 0.0], [0.0, -1.0]],
                                                     [[0.3, 0.0], [0.0, 0.3]]),
        "lorenz_name_collision": Lorenz63,
        "no_sigma": SimpleNamespace,
    }[kind]()

    run, logged = _logging_run()
    with pytest.raises(AdmissibilityError) as excinfo:
        evaluate_run(None, system, None, None, run=run,  # type: ignore[arg-type]
                     train_wall_clock_s=0.0)
    # The refusal must name *every* capability that is missing -- that diagnostic is why it
    # is an AdmissibilityError and not whatever the next line happens to raise.  Derived
    # from `missing_capabilities` rather than from a literal, so a system that grows a
    # capability moves both sides together.
    lacking = missing_capabilities(system)
    assert lacking, f"{type(system).__name__} is fully capable; it cannot test the refusal"
    assert all(item in str(excinfo.value) for item in lacking), str(excinfo.value)
    assert "system_sigma" not in logged, (
        f"an ungraded {type(system).__name__} recorded system_sigma = "
        f"{logged.get('system_sigma')!r} into Table 1's noise-amplitude column"
    )


# ---------------------------------------------------------------------------
# 2. Tables 1-3 are generated (§7)
# ---------------------------------------------------------------------------


def _fake_run(root: Path, *, dirname: str, seed: int, metric: float) -> dict[str, Any]:
    """A run directory with the five artefacts ``build_tables`` reads.  Trains nothing.

    ``dirname`` names the directory only; the config is identical across calls at one seed,
    so two calls are two runs of the *same cell* -- which is the case Table 3 must collapse.
    """
    d = root / f"{dirname}-{seed}"
    d.mkdir(parents=True)
    config = {
        "name": "probe", "method": "MPINeuralSDE", "system": "double_well_2d", "notes": "probe",
        "core": {"seed": seed, "t1": 2.0, "dt": 0.02, "dt_obs": 0.1, "device": "cpu",
                 "mic": True},
        "sde": {"data_loss": "pathwise_mse", "continuity_loss": "pointwise",
                "physics_anchor": "drift", "solver": "euler", "sde_type": "ito", "crn": True},
        "eval": {"n_paths": 256, "n_ics": 16, "t_long": 20.0, "dt_eval": 0.005,
                 "solver": "euler"},
    }
    (d / "config.json").write_text(json.dumps(config))
    (d / "meta.json").write_text(json.dumps(
        {"config_hash": "deadbeef" * 8, "git": {"sha": "b" * 40, "dirty": False,
                                                "dirty_files": []}}))
    (d / "metrics.json").write_text(json.dumps(
        {"split": "val", "crn": "yes", "budget": "60 epochs", "system_sigma": 0.5,
         "f2_collapsed": 0, "axis2_diverged": 0}))
    # Four metrics, deliberately spanning BOTH horizons.  Until 2026-07-29 this fixture
    # carried only `oos_mse` (axis 1) and `n_params` (axis 6) -- both `t1` -- so no assertion
    # in this suite had ever observed a rendered `t_long` cell, and `t_eval` could be
    # flattened to `core.t1` on every axis with the whole file still green (measured; see
    # `test_build_tables_projects_a_run_into_all_three_tables`).  `kl_rho_inf` and `g_err`
    # are the real axis-2 and axis-5 metric names emitted by `evaluation.six_axis_report`.
    (d / "six_axis.json").write_text(json.dumps(
        {"results": {"oos_mse": {"axis": "1", "value": metric, "mc_stderr": 0.01,
                                 "n_samples": 4096},
                     "kl_rho_inf": {"axis": "2", "value": 0.05, "mc_stderr": 0.002,
                                    "n_samples": 4096},
                     "g_err": {"axis": "5", "value": 0.11, "mc_stderr": 0.003,
                               "n_samples": 4096},
                     "n_params": {"axis": "6", "value": 38148.0, "mc_stderr": 0.0,
                                  "n_samples": 1}}}))
    (d / "timings.json").write_text(json.dumps({"timings_s": {"train_s": 10.0,
                                                              "eval_total_s": 5.0}}))
    return {"dir": d, "config": config}


def _ledger_with(tmp_path: Path, runs: list[Path], seeds: list[int]) -> Path:
    ledger = tmp_path / "L.md"
    header = "| " + " | ".join(
        ("started_utc", "run_dir", "method", "system", "seed", "git", "status", "stage",
         "metrics")) + " |\n|" + "---|" * 9 + "\n"
    rows = "".join(
        f"| 2026-07-28T00:00:0{i}Z | {d} | MPINeuralSDE | double_well_2d | {s} | bbbbbbb | "
        "ok | final | {} |\n"
        for i, (d, s) in enumerate(zip(runs, seeds, strict=True))
    )
    ledger.write_text(header + rows)
    return ledger


def test_build_tables_projects_a_run_into_all_three_tables(tmp_path: Path) -> None:
    """Every Table-1 and Table-2 column is populated from the run's own artefacts.

    The bug: the only ledger writer emits a 9-column Table-5 row, so Tables 1-3 stayed at
    ``*(no rows)*`` however many runs existed and §7's "generated, never hand-typed" was
    false by construction.
    """
    runs = [_fake_run(tmp_path / "runs", dirname="probe", seed=s, metric=0.1 + 0.01 * s)["dir"]
            for s in (0, 1)]
    text = build_tables.build(_ledger_with(tmp_path, runs, [0, 1]))

    assert "Table 1 — run registry (2 rows)" in text
    # Four metrics x one cell: oos_mse, kl_rho_inf, g_err, n_params, each aggregated over
    # the two seeds.
    assert "Table 3 — reported aggregates (4 rows)" in text

    pairs = [(r, build_tables.load_run(r["run_dir"]))
             for r in read_ledger(_ledger_with(tmp_path, runs, [0, 1]))]
    row1 = build_tables.table1_row(*pairs[0])
    # Non-vacuity: a projection that filled every cell with MISSING would satisfy a mere
    # "the column exists" check, and MISSING is what an absent artefact legitimately gives.
    assert build_tables.MISSING not in row1.values(), row1
    assert (row1["sigma"], row1["physics"], row1["mic"], row1["split"], row1["outcome"]) == (
        0.5, "drift", "on", "val", "completed")
    assert row1["git_sha"] == "b" * 40  # clean tree -> no `-dirty` suffix
    assert row1["wall_clock_s"] == 15.0  # train_s + eval_total_s, not one of them

    rows2 = build_tables.table2_rows(*pairs[0])
    by_metric = {r["metric"]: r for r in rows2}
    assert by_metric["n_params"]["closed_form"] == "yes"  # mc_stderr = 0 is legitimate here
    assert by_metric["oos_mse"]["closed_form"] == "no"
    # THE RENDERED CELL, on both horizons.  `_T_EVAL_OF_AXIS` is a lookup whose *only*
    # consumer is `table2_rows`, and until 2026-07-29 the pin below (map == map) was the only
    # thing that read it while this fixture emitted axis 1 and axis 6 only -- both `t1`.
    # Measured that day in a PYTHONPATH-shadowed copy of src/ + scripts/: replacing the
    # render with `"t_eval": core.get("t1", MISSING)` -- every axis flattened to the training
    # window, the map itself untouched -- left the full 392-test suite GREEN.  So the map is
    # pinned to its source (below) AND to what it renders (here).
    #
    # The two horizons are the fixture's own config: `core.t1 = 2.0`, `eval.t_long = 20.0`,
    # ratio 10.0. Those are the Stage-1 smoke numbers; the graded Experiment-3 config is
    # `core.t1 = 10.0`, `eval.t_long = 30.0`, ratio 3.0 (measured 2026-07-29 from
    # `exp3_full.run_config(enumerate_cells()[0])`). Both ratios are stated because neither
    # is "the" ratio -- a single figure here was wrong for one of the two configs.
    assert by_metric["oos_mse"]["t_eval"] == 2.0  # axis 1 -> core.t1
    assert by_metric["n_params"]["t_eval"] == 2.0  # axis 6 -> core.t1
    assert by_metric["kl_rho_inf"]["t_eval"] == 20.0  # axis 2 -> eval.t_long
    assert by_metric["g_err"]["t_eval"] == 20.0  # axis 5 -> eval.t_long, the 2026-07-28 fix
    # Non-vacuity of the pair above: the two horizons must actually differ in the fixture,
    # or "renders t1" and "renders t_long" are the same assertion twice.
    assert pairs[0][1]["config"]["core"]["t1"] != pairs[0][1]["config"]["eval"]["t_long"]
    # Pinned whole, not one entry: with only axis 2 checked, flattening 3a and 3b to `t1`
    # left this green while both were reported at a tenth of the horizon they were run over.
    assert _horizon_of_axis_from_source() == build_tables._T_EVAL_OF_AXIS


def _horizon_of_axis_from_source() -> dict[str, str]:
    """Which horizon each §6 axis is scored over, read out of ``six_axis_report`` itself.

    WHY THIS IS NOT A SECOND COPY OF THE CONSTANT.  The previous pin was a literal transcript
    of ``_T_EVAL_OF_AXIS``, so it could only detect *change* -- it could not detect that the
    map was wrong on arrival, and it was: axis 5 said ``t1`` while ``g_err`` and
    ``fdt_residual`` are computed on ``stationary = long_paths[keep:]``, the burnt-in tail of
    the ``t_long`` rollout.  Table 2 reported both at the training window against the horizon
    they were measured over -- the same defect already found and fixed on axes 3a and 3b,
    surviving one axis further along.

    HOW BIG THE MISREPORT IS, derived per config rather than quoted as one figure (both
    measured 2026-07-29; a single number here was wrong for one of the two, and "15x" /
    "a thirtieth" are not even mutually consistent -- they imply ``t_long`` = 30 and 60):

    ==================================  =======  ==========  =====================
    config                              core.t1  eval.t_long ``t_long / t1``
    ==================================  =======  ==========  =====================
    Stage-1 smoke (``configs/exp1_sanity.py``, and this file's fixture)
                                           2.0        20.0  **10.0**
    graded Experiment 3 (``exp3_full.run_config(enumerate_cells()[0])``)
                                          10.0        30.0  **3.0**
    ==================================  =======  ==========  =====================

    The derivation: ``six_axis_report`` marks each axis with a ``# -- axis <n>:`` comment, and
    exactly three names in it bind the long rollout -- ``ts_long`` (its time grid),
    ``long_paths`` (the rollout) and ``stationary`` (its burnt-in tail).  An axis block
    mentioning any of them is scored over ``eval.t_long``; one that does not is scored over
    the ``core.t1`` ensemble.  So moving axis 5 back onto ``pred`` would move this map with
    it, and re-flattening the map without moving the code fails here.

    NOTE: a source scan, not a data-flow analysis -- an axis that merely *names* one of
    the three in prose would be misread.  The upgrade path if that ever bites is for
    ``six_axis_report`` to return the horizon alongside each metric, which removes the map.
    """
    import inspect
    import re

    from mpinde.experiments import evaluation

    src = inspect.getsource(evaluation.six_axis_report)
    marks = list(re.finditer(r"^\s*# -- axis (\S+):", src, re.M))
    assert len(marks) == len(evaluation.AXES), (
        f"found {len(marks)} axis markers for {len(evaluation.AXES)} axes; the derivation "
        "below reads those markers and cannot see an axis that has none"
    )
    long_rollout = ("ts_long", "long_paths", "stationary")
    ends = [m.start() for m in marks[1:]] + [len(src)]
    derived = {
        m.group(1): ("t_long" if any(n in src[m.end():end] for n in long_rollout) else "t1")
        for m, end in zip(marks, ends, strict=True)
    }
    # Non-vacuity: a scan that matched everything (or nothing) would agree with a constant
    # map just as happily.
    assert set(derived) == set(evaluation.AXES), derived
    assert set(derived.values()) == {"t1", "t_long"}, derived
    return derived


def test_table1_sigma_is_read_from_the_run_not_assumed(tmp_path: Path) -> None:
    """Table 1's ``sigma`` cell is whatever ``metrics.json`` recorded, or ``[NOT RECORDED]``.

    THE BUG: with every fixture in this file using the same 0.5, replacing the lookup with
    ``sigma = 0.5`` left the suite at 12 passed -- Table 1's "true noise amplitude of the
    data-generating system" could be a hardcoded constant.  The values below are deliberately
    not 0.5, and the third case pins that an absent record stays absent rather than acquiring
    a default (§8.1).
    """
    from mpinde.experiments.evaluation import NO_SCALAR_SIGMA

    record = {"run_dir": str(tmp_path / "r"), "method": "MPINeuralSDE",
              "system": "double_well_2d", "seed": 0, "status": "ok", "stage": "final"}
    empty = build_tables.load_run(tmp_path / "absent")  # every artefact -> {}
    for recorded, expected in ((0.37, 0.37), (NO_SCALAR_SIGMA, NO_SCALAR_SIGMA),
                               (None, build_tables.MISSING)):
        metrics = {} if recorded is None else {"system_sigma": recorded}
        row = build_tables.table1_row(record, {**empty, "metrics": metrics})
        assert row["sigma"] == expected


def test_table1_mic_and_continuity_follow_the_trainers_own_method_table(tmp_path: Path) -> None:
    """``mic`` is derived from ``sde.train._USE_MIC``, and the derivation has two branches.

    THE BUG: hardcoding ``"on"`` left the suite at 12 passed, because every fixture here uses
    an MIC method.  The module docstring calls this derivation load-bearing -- it is what
    stops the table describing a run by ``cfg.core.mic`` rather than by what ``train``
    actually branched on -- so both branches are pinned, keyed on the trainer's own table and
    not on a list of method names copied into this file.
    """
    off = [m for m in build_tables.METHODS if m not in build_tables._USE_MIC]
    on = [m for m in build_tables.METHODS if m in build_tables._USE_MIC]
    assert off and on, f"_USE_MIC = {build_tables._USE_MIC} against METHODS = " \
                       f"{build_tables.METHODS}: one branch is unreachable"

    empty = build_tables.load_run(tmp_path / "absent")
    artefacts = {**empty, "config": {"sde": {"continuity_loss": "pointwise"}}}

    def row(method: str) -> dict[str, Any]:
        record = {"run_dir": str(tmp_path / "r"), "method": method,
                  "system": "double_well_2d", "seed": 0, "status": "ok", "stage": "final"}
        return build_tables.table1_row(record, artefacts)

    assert row(off[0])["mic"] == "off", f"{off[0]} does not use MIC but Table 1 says it does"
    assert row(on[0])["mic"] == "on", f"{on[0]} uses MIC but Table 1 says it does not"
    # The same flag gates the continuity column: a non-MIC run has no continuity loss to
    # report, and printing this config's would name a term that was never in the objective.
    assert row(off[0])["continuity"] == "n/a"
    assert row(on[0])["continuity"] == "pointwise"


def test_table3_counts_distinct_seeds_and_supersedes_repeat_runs(tmp_path: Path) -> None:
    """A re-run of one ``(configuration, seed)`` is not a second seed.

    THE BUG THIS WAS WRITTEN AGAINST, measured on the real ledger before the fix:
    ``n_seeds = 6, seed_list = 0,0,0,1,1,1`` for a two-seed experiment, because ``runs/``
    holds three runs of each cell.  §8.4 requires >= 5 *seeds*; counting repeats gets there
    with two, which manufactures a reportable aggregate out of nothing.

    The earlier runs are still listed in Table 1 (§8.7 deletes nothing) -- with Table 1's
    registered ``superseded`` outcome, which is the assertion below.
    """
    root = tmp_path / "runs"
    first = [_fake_run(root, dirname="probe", seed=s, metric=0.10 + s)["dir"] for s in (0, 1)]
    repeat = [_fake_run(root, dirname="probe-repeat", seed=s, metric=0.20 + s)["dir"]
              for s in (0, 1)]
    # `probe-repeat` differs only in the run directory name, which is not in the config, so
    # both runs of a seed hash to the same cell -- the real `-2` case.
    ledger = _ledger_with(tmp_path, first + repeat, [0, 1, 0, 1])

    pairs = [(r, build_tables.load_run(r["run_dir"])) for r in read_ledger(ledger)]
    t3 = build_tables.table3_rows(pairs, n_bootstrap=64)
    oos = [r for r in t3 if r["metric"] == "oos_mse"]
    assert len(oos) == 1, t3
    assert oos[0]["n_seeds"] == 2
    assert oos[0]["seed_list"] == "0,1"
    # The survivors are the *later* runs, so the mean is theirs, not the first pair's.
    assert oos[0]["mean"] == pytest.approx(0.70)  # (0.20 + 1.20) / 2, not (0.10 + 1.10) / 2

    outcomes = [build_tables.table1_row(
        r, a, superseded=build_tables.run_id(r) in build_tables.superseded_run_ids(pairs)
    )["outcome"] for r, a in pairs]
    assert outcomes == ["superseded", "superseded", "completed", "completed"]


def test_table3_refuses_a_verdict_below_the_registered_seed_minimum(tmp_path: Path) -> None:
    """§8.4: fewer than 5 seeds is a null result, and the row must say so, not go blank."""
    runs = [_fake_run(tmp_path / "runs", dirname="probe", seed=s, metric=0.1 * s)["dir"]
            for s in (0, 1)]
    pairs = [(r, build_tables.load_run(r["run_dir"]))
             for r in read_ledger(_ledger_with(tmp_path, runs, [0, 1]))]
    row = build_tables.table3_rows(pairs, n_bootstrap=64)[0]
    assert row["verdict"] == f"null (n_seeds = 2 < {build_tables.MIN_SEEDS}, §8.4)"
    assert row["ci95_lo"] <= row["mean"] <= row["ci95_hi"]


def test_config_hash_without_seed_ignores_only_the_seed() -> None:
    """Table 3's grouping key: same cell + different seed collides, anything else does not.

    Both halves matter.  Without the first, two seeds never group and Table 3 is always
    empty; without the second, ``config_hash_without_seed`` could return a constant and
    every cell in the grid would aggregate into one row.
    """
    base = {"core": {"seed": 0, "dt": 0.02}, "eval": {"seeds": [0], "n_ics": 32},
            "method": "MPINeuralSDE"}
    other_seed = {"core": {"seed": 7, "dt": 0.02}, "eval": {"seeds": [0], "n_ics": 32},
                  "method": "MPINeuralSDE"}
    other_dt = {"core": {"seed": 0, "dt": 0.01}, "eval": {"seeds": [0], "n_ics": 32},
                "method": "MPINeuralSDE"}
    other_method = {"core": {"seed": 0, "dt": 0.02}, "eval": {"seeds": [0], "n_ics": 32},
                    "method": "NeuralSDE"}
    # THE BUG, found on the 20-run `runs/conv3000` grid: `run_extrapolation.build_cfg` sets
    # `eval=replace(EvalConfig(), ..., seeds=(seed,))`, so the evaluation seed tuple varies
    # per run exactly as `core.seed` does. Stripping only `core.seed` left five distinct
    # grouping keys per cell instead of one -- Table 3 would have shown five groups of n=1,
    # and §8.4's ">= 5 seeds" bar reads the group size. This case was absent from the
    # fixtures below, which had no `eval` key at all, which is why it survived.
    other_eval_seed = {"core": {"seed": 7, "dt": 0.02}, "eval": {"seeds": [7], "n_ics": 32},
                       "method": "MPINeuralSDE"}
    # ...but a genuine evaluation change must still split the group.
    other_n_ics = {"core": {"seed": 0, "dt": 0.02}, "eval": {"seeds": [0], "n_ics": 64},
                   "method": "MPINeuralSDE"}

    h = build_tables.config_hash_without_seed
    assert h(base) == h(other_seed)
    assert h(base) == h(other_eval_seed)
    assert h(base) != h(other_dt)
    assert h(base) != h(other_method)
    assert h(base) != h(other_n_ics)
    # The input must not be mutated: `build` hashes the same config dict it then renders.
    assert base["core"]["seed"] == 0
    assert base["eval"]["seeds"] == [0]


def test_sweep_reuse_never_fills_a_lambda_dependent_cell() -> None:
    """`--reuse` may fill only the cells whose config is lambda-independent.

    THE BUG, and it was a regression: reuse was first restricted to
    ``{NeuralSDE, NeuralSDE+MIC}`` but keyed on the CELL, which broke the seed raise (a cell
    split across two directories saw "present" and got no fill).  Re-keying on
    ``(cell, seed)`` fixed that and dropped the cell restriction, which silently imported the
    donor arm's PHYSICS cells into a partial arm.  With only ``+phys`` s0-s1 on disk for
    lambda=0.1, reuse from the lambda=1.0 directory rendered a full n=5 row whose
    MPINeuralSDE column was byte-identical to lambda=1.0 and whose ``+phys`` column averaged
    two different lambdas.  Both keys are needed; either alone is wrong.

    Invisible once an arm completes, because own rows win -- so it corrupts precisely the
    tables built while a sweep is still in flight, and nothing raises.

    NON-VACUITY: the donor below carries all four cells, and the assertion checks that the
    two lambda-dependent ones did NOT arrive while the two lambda-independent ones did.
    """
    donor = [{"cell": c, "seed": s} for c in sweep_report.ORDER for s in range(3)]
    partial = [{"cell": "NeuralSDE+phys", "seed": 0}]

    have = {(r["cell"], r["seed"]) for r in partial}
    filled = partial + [r for r in donor
                        if r["cell"] in sweep_report.REUSABLE_CELLS
                        and (r["cell"], r["seed"]) not in have]
    got = {c: sorted(r["seed"] for r in filled if r["cell"] == c) for c in sweep_report.ORDER}

    # The lambda-independent cells are filled from the donor ...
    assert got["NeuralSDE"] == [0, 1, 2]
    assert got["NeuralSDE+MIC"] == [0, 1, 2]
    # ... and the lambda-dependent ones keep ONLY what the arm itself ran.
    assert got["MPINeuralSDE"] == [], "lambda-dependent cell was filled from another lambda"
    assert got["NeuralSDE+phys"] == [0], "physics cell absorbed donor rows at a different lambda"
    # And the seed-raise case the (cell, seed) key exists for: a cell present with only the
    # high seeds must still receive the donor's low seeds.
    split = [{"cell": "NeuralSDE", "seed": s} for s in (3, 4)]
    have2 = {(r["cell"], r["seed"]) for r in split}
    filled2 = split + [r for r in donor
                       if r["cell"] in sweep_report.REUSABLE_CELLS
                       and (r["cell"], r["seed"]) not in have2]
    assert sorted(r["seed"] for r in filled2 if r["cell"] == "NeuralSDE") == [0, 1, 2, 3, 4]


def test_run_id_distinguishes_runs_with_the_same_directory_name(tmp_path: Path) -> None:
    """``run_id`` is a path, not a basename.

    THE BUG: ``runs/<cell>`` and ``runs/exp1-integration/<cell>`` share a basename -- the
    config hash names the cell, so a scratch root re-running it collides.  Keyed on the
    basename, the supersession pass marked every run stale and Table 3 came out empty.
    """
    a = {"run_dir": str(tmp_path / "runs" / "cell-abc-0")}
    b = {"run_dir": str(tmp_path / "runs" / "scratch" / "cell-abc-0")}
    assert build_tables.run_id(a) != build_tables.run_id(b)


# ---------------------------------------------------------------------------
# 3. The Stage-2 launch CLI reproduces the registered grid
# ---------------------------------------------------------------------------


def test_run_exp2_default_mic_batch_matches_the_grid() -> None:
    """``python scripts/run_exp2.py`` with no flags must not trip the grid-lock guard.

    THE BUG: the flag's default was a hardcoded 32 against the grid's 64, so the bare
    invocation the script's own docstring advertises died in ``exp2_pilot._GRID_LOCKED``
    with ``{'mic_batch': (32, 64)}``.  Asserted against ``CoreConfig`` rather than against
    the literal 64, so raising the grid's batch cannot silently re-open the gap.
    """
    # The real CLI, in a subprocess: --dry-run builds the PilotSpec (which is where the
    # guard fires) and prints a cost projection without training anything. Calling a
    # parse_args helper would test a function; this tests the invocation.
    proc = subprocess.run(
        [sys.executable, str(_ROOT / "scripts" / "run_exp2.py"),
         "--dry-run", "--seconds-per-epoch", "0.01"],
        capture_output=True, text=True, cwd=_ROOT, timeout=300, check=False,
    )
    assert proc.returncode == 0, proc.stderr

    # Non-vacuity: the guard the default has to satisfy is real and is still armed, and it
    # is armed on this exact flag.
    from mpinde.experiments.exp2_pilot import PilotSpec

    with pytest.raises(ValueError, match="mic_batch"):
        PilotSpec(mic_batch=CoreConfig().mic_batch + 1)
    proc_bad = subprocess.run(
        [sys.executable, str(_ROOT / "scripts" / "run_exp2.py"), "--dry-run",
         "--seconds-per-epoch", "0.01", "--mic-batch", str(CoreConfig().mic_batch + 1)],
        capture_output=True, text=True, cwd=_ROOT, timeout=300, check=False,
    )
    assert proc_bad.returncode != 0 and "mic_batch" in proc_bad.stderr


def test_run_exp1_defaults_reproduce_the_preregistered_grid() -> None:
    """The Stage-1 grid is what ``configs/exp1_sanity.py`` registers, with no flags."""
    import run_exp1
    from configs.exp1_sanity import METHODS_EXP1, SEEDS

    args = run_exp1.parse_args([])
    assert tuple(args.methods) == METHODS_EXP1
    assert tuple(args.seeds) == SEEDS


def test_build_tables_cli_runs_on_the_real_ledger(tmp_path: Path) -> None:
    """End to end through ``__main__``, on the committed ledger.  ~1 s, trains nothing.

    An import-time or argparse error here is the difference between a table and a
    traceback at the moment the tables are wanted.
    """
    out = tmp_path / "tables.md"
    proc = subprocess.run(
        [sys.executable, str(_ROOT / "scripts" / "build_tables.py"), "-o", str(out)],
        capture_output=True, text=True, cwd=_ROOT, timeout=300, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    text = out.read_text(encoding="utf-8")
    for header in ("Table 1 — run registry", "Table 2 — per-run metric results",
                   "Table 3 — reported aggregates"):
        assert header in text
