#!/usr/bin/env python
r"""approach route A2 go/no-go -- does the ozaki data loss recover sigma in a TRAINED run?

    python scripts/legacy/run_a2_decision.py --smoke          # ~2 min wiring check, 2 seeds
    python scripts/legacy/run_a2_decision.py                  # the decision run (Delta = 0.1)
    python scripts/legacy/run_a2_decision.py --epochs 150     # a cheaper budget probe
    python scripts/legacy/run_a2_decision.py --root /tmp/a2   # elsewhere
    python scripts/legacy/run_a2_decision.py --dt-obs 0.25    # one off-registered Delta
    python scripts/legacy/run_a2_decision.py --sweep          # the G11 Delta ladder, both arms

Configuration is ``configs/legacy/a2_decision.py`` and **nothing that changes what is measured is
settable from the command line** -- the arms, the method, the continuity level and the
system are module constants there, exactly as in ``run_exp1.py``.  The flags here move only
the budget, the device and where the output lands.

THE QUESTION
============
Route A2 (``sde.data_loss = "ozaki"``, ``LocalLinearizationNLL``) beat route A1
(``"em_nll"``, ``EulerMaruyamaNLL``) on recovered diffusion scale **with the drift held at
truth**: at ``Delta = 0.1``, A1 = 0.718 (-28%), A2 = 1.120 (+12%), target 1.0.  Nobody has
measured whether that survives when the drift is learned.  This script measures exactly
that and nothing else.  There is **no six-axis evaluation** -- it was measured at ~1137 s
per run, which is an order of magnitude more than the training it would be evaluating.

THE ESTIMATOR
=============
Tier-1 truth is ``g == sigma * I``, ``sigma = 0.5``, ``D = 2``, and the head is diagonal, so

    sigma_hat = E||g_phi||_F / sqrt(D)

``E||g_phi||_F`` is :attr:`~mpinde.sde.train.SDETrainResult.g_norm_trajectory`, which
:func:`~mpinde.sde.train.train` logs every epoch anyway (§4 F2), so the measurement is free.
The registered point estimate is the **mean of the last 10% of that trajectory** (the
plateau), not the single final value: the curve carries epoch-to-epoch jitter of the same
order as the effect under test.  ``g_norm_final`` is printed beside it as a cross-check.

:func:`_selftest` verifies the ``/ sqrt(D)`` normalisation **empirically** -- against the true
system's own ``diffusion`` and against a diffusion head with its baseline installed -- before
any training runs.  It is not assumed from the docstrings.

===============================================================================
THE DECISION RULE.  PRE-REGISTERED HERE, BEFORE ANY NUMBER EXISTS (§8.2).
===============================================================================

Per arm ``a`` and seed ``s``: ``sigma_hat(a, s)``, and the relative error
``e(a, s) = |sigma_hat(a, s) / sigma - 1|``.  Per arm: ``med(a) = median_s sigma_hat``,
``spread(a) = max_s sigma_hat - min_s sigma_hat``.  Three tests:

**(A) majority** -- ``e(A2, s) < e(A1, s)`` on a strict majority of seeds.
**(B) separation** -- ``|med(A2) - med(A1)| > max(spread(A1), spread(A2))``.  §8.4's rule:
    a gap smaller than the within-arm seed spread is a null result, not a win.
**(C) ordering** -- ``med(A2) > med(A1)``, i.e. the drift-held-at-truth *direction*
    reproduces (A1 under-estimates sigma, A2 sits above it).

Verdicts:

``DISQUALIFIED``
    Any seed of either arm has ``CollapseVerdict.collapsed`` (§4 F2).  A collapsed ``g_phi``
    makes its own sigma number meaningless, and the arm is out regardless of that number.

``GO``      (A) and (B) and (C).
``INCONCLUSIVE``   (B) and (C) but not (A).
``NO-GO``   anything else.

**Why INCONCLUSIVE is a verdict and not a fudge.**  Both arms are forced to run
``continuity_loss="lna_boundary"`` (A2 refuses ``"lna"``; known issue G20), and ``sde/train.py``
records that ``"lna_boundary"`` *inflates* ``g_phi`` by +201%/+218% at ``mic_num_segments=4``.
That inflation is identical in both arms, so it cancels from (C) -- an ordering -- but not
from (A), which is an absolute distance to 1.0.  If the inflation pushes both arms far above
the truth, the arm that *under*-estimated before inflation wins (A) for a reason that has
nothing to do with its data term.  (B)+(C) without (A) is that state, and it is reported as
what it is rather than as a NO-GO for A2 or a GO for A1.

**What kills A2.**  NO-GO, and specifically: A2 is not closer on a majority of seeds *and*
``med(A2)`` is not separated above ``med(A1)``.  That is the result which says the +12%/-28%
drift-held advantage is an artefact of holding the drift, i.e. that A2 buys nothing in the
only regime the paper trains in.  A2 also dies on DISQUALIFIED.

**What this verdict does not cover.**  ``method = "MPINeuralSDE"`` carries
``physics_anchor="drift"`` with ``f_phys`` defaulting to the *true* drift, so the drift here
is learned under an oracle residual (§9).  A GO is a GO for the anchored cell; the free-drift
control is ``METHOD = "NeuralSDE+MIC"`` in ``configs/legacy/a2_decision.py``.

===============================================================================
``--sweep``: THE G11 RANGE QUESTION.  OVER WHICH ``Delta`` DOES A2 ACTUALLY WIN?
===============================================================================
The decision above is a single point, ``Delta = 0.1``, chosen because it is where A2 won
with the drift held at truth.  ``--sweep`` runs the whole legal ladder
``Delta in (0.05, 0.1, 0.125, 0.25, 0.5)`` x both arms x the seeds, and prints one table.
The drift-held measurement said A2 wins at 0.1 and *loses* at 0.2 by 2.7-3.8x; the sweep
locates that crossover in a trained run.

``Delta = 0.2`` is **not** on the ladder.  ``CoreConfig.n_obs = round((t1-t0)/dt_obs) + 1``
and MIC needs ``(n_obs - 1) % mic_num_segments == 0``; at ``t1 = 2.0``, ``K = 4`` that
excludes 0.2 (10 intervals).  Neither ``t1`` nor ``K`` is moved to admit it, because that
would confound the horizon or the segmentation with ``Delta``.  0.2 is bracketed by the
0.125 and 0.25 rungs instead.

**Two confounds the table prints rather than removes** (both detailed in
``configs/legacy/a2_decision.py``):

``n = Delta / sub_dt`` -- A2's sub-step is wired to ``core.dt = 0.02`` in ``sde/train.py``,
    and ``core.dt`` is an Euler-Maruyama stability constraint for this cubic drift, so it is
    not raised to keep ``n`` fixed.  ``n`` therefore rises up the ladder (3, 5, 7, 13, 25)
    and A2's residual ``O(1/n)`` truncation is **worst at the fine end** -- the opposite
    direction to A1's ``O(Delta)`` bias.  This is the shipped estimator and what a run of
    this repository would actually get; the column exists so no row is read as a statement
    about ``Delta`` alone.

``n_transitions = (n_obs - 1) * mic_batch`` -- 2560, 1280, 1024, 512, 256 up the ladder at
    fixed ``mic_batch = 64``.  ``sigma_hat`` gets noisier as ``Delta`` grows.  ``mic_batch``
    is **not** rescaled to compensate (that would move a second axis); the seed spread
    column carries it, and the per-rung verdict refuses to call a gap smaller than the
    spread a win.

Output goes to its **own** run root and its **own** ledger.  ``RESULTS_LEDGER.md`` is the
repo-global authority for §8.1 rows and a 3-seed go/no-go probe does not belong in it;
``open_run`` would append there by default, so the ledger path is passed explicitly and the
default is a file inside ``--root``.  Exit status is 1 if any cell failed.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT))

import torch  # noqa: E402
from configs.legacy.a2_decision import (  # noqa: E402
    ARMS,
    DT_OBS,
    DT_OBS_LADDER,
    EPOCHS,
    METHOD,
    SEEDS,
    SYSTEM_CIRCULATION,
    SYSTEM_SIGMA,
    build,
)

from mpinde.core.config import CoreConfig  # noqa: E402
from mpinde.core.ledger import open_run  # noqa: E402
from mpinde.core.nets import DiagonalDiffusion  # noqa: E402
from mpinde.sde.losses.continuity import lna_moments  # noqa: E402
from mpinde.sde.train import train  # noqa: E402
from mpinde.systems.sde.double_well_2d import DoubleWell2D  # noqa: E402

#: Fraction of the trajectory averaged for the plateau estimate; >= this many epochs.
_PLATEAU_FRAC = 0.10
_PLATEAU_MIN = 5


def _selftest() -> None:
    """Verify ``sigma_hat = E||g_phi||_F / sqrt(D)`` empirically.  Cheap; runs every time.

    Two independent checks of the same normalisation, because the whole experiment is a
    comparison of two numbers computed through it:

    1. the **true** system's ``diffusion`` (``sigma * I``, returned as the ``(B, D)``
       diagonal) has Frobenius norm ``sigma * sqrt(D)`` under the exact reduction
       :meth:`~mpinde.core.nets.DiffusionHead.magnitude` uses;
    2. a :class:`~mpinde.core.nets.DiagonalDiffusion` head with ``set_baseline_(sigma)``
       reports ``magnitude == sigma * sqrt(D)`` -- i.e. the model side of the identity, the
       ``g_min + softplus(.)`` parameterisation included.

    Plus, for ``--sweep``: that the ``n_substeps`` column :func:`_grid` prints is the step
    count :func:`~mpinde.sde.losses.continuity.lna_moments` *actually takes* at every rung of
    the ladder.  Under ``f(z) = z`` the propagated mean is ``z0 (1 + span/n)^n``, which is a
    strictly increasing function of ``n``, so matching it pins ``n`` exactly -- a reported
    ``n`` that were merely ``Delta/dt`` rounded the other way would fail here.  Building each
    rung also re-checks the MIC-legality of the ladder itself.
    """
    d, sigma = 2, SYSTEM_SIGMA
    z = torch.randn(64, d) * 0.4
    t = torch.zeros(())

    g_true = DoubleWell2D(sigma=sigma, circulation=SYSTEM_CIRCULATION).diffusion(t, z)
    norm_true = float(g_true.flatten(start_dim=1).norm(dim=-1).mean())
    assert abs(norm_true / math.sqrt(d) - sigma) < 1e-6, norm_true

    head = DiagonalDiffusion(d, hidden=8, layers=2)
    head.set_baseline_(sigma)
    with torch.no_grad():
        norm_head = float(head.magnitude(z).mean())
    assert abs(norm_head / math.sqrt(d) - sigma) < 1e-4, norm_head

    one = torch.ones(1, 1, dtype=torch.float64)
    for delta in DT_OBS_LADDER:
        core = build(ARMS[0], 0, dt_obs=delta).core
        n = _grid(core)["n_substeps"]
        mean, _ = lna_moments(lambda _t, y: y, lambda _t, y: torch.ones_like(y), one,
                              span=delta, dt=core.dt)
        assert abs(float(mean) - (1.0 + delta / n) ** n) < 1e-12, (delta, n, float(mean))


def _grid(core: CoreConfig) -> dict[str, int]:
    """The three ``Delta``-dependent grid quantities a rung has to be read against.

    ``n_substeps`` duplicates one line of
    :func:`~mpinde.sde.losses.continuity.lna_moments` (``n = max(1, ceil(span/dt))``) rather
    than importing it: it is reported *per config*, before any loss object exists, and the
    A1 arm never constructs one at all.  It is pinned against the real thing in
    :func:`_selftest`.
    """
    return {
        "n_obs": core.n_obs,
        "n_transitions": (core.n_obs - 1) * core.mic_batch,
        "n_substeps": max(1, math.ceil(core.dt_obs / core.dt - 1e-12)),
    }


def _plateau(traj: list[float]) -> float:
    """Mean of the last ``max(10%, 5)`` entries -- the registered point estimate."""
    k = max(_PLATEAU_MIN, round(_PLATEAU_FRAC * len(traj)))
    return statistics.fmean(traj[-min(k, len(traj)) :])


def run_one(data_loss: str, seed: int, *, device: str, epochs: int,
            root: str | Path, ledger: str | Path, method: str = METHOD,
            dt_obs: float = DT_OBS) -> dict[str, Any]:
    """Train one ``(arm, seed, Delta)`` cell and return its sigma estimate and its cost.

    No evaluation of any kind: :func:`~mpinde.sde.train.train` already writes
    ``g_norm_trajectory.json`` and the F2 scalars, and that is the entire measurement.

    ``ledger`` is required, with no default, precisely so this function cannot fall back to
    ``RESULTS_LEDGER.md``.

    ``dt_obs`` defaults to the registered :data:`~configs.legacy.a2_decision.DT_OBS`, so the
    single-Delta decision run is byte-identical to what it was before the sweep existed.
    The returned row carries the three grid quantities a reader needs to discount a rung:
    ``n_obs``, ``n_transitions`` and ``n_substeps`` (see the module docstring).
    """
    cfg = build(data_loss, seed, device=device, epochs=epochs, method=method, dt_obs=dt_obs)
    system = DoubleWell2D(sigma=SYSTEM_SIGMA, circulation=SYSTEM_CIRCULATION)
    dim = system.state_dim

    with open_run(cfg, stage="pilot", root=root, ledger=ledger) as run:
        run.log(split="val", crn="yes", budget=f"{epochs} epochs, no tuning",
                true_sigma=SYSTEM_SIGMA)
        t0 = time.perf_counter()
        result = train(cfg.method, system, cfg, run=run)
        wall = time.perf_counter() - t0

        verdict = result.collapse()
        sigma_hat = _plateau(result.g_norm_trajectory) / math.sqrt(dim)
        # `g_norm_final` is logged by `train` from the *final* net; the plateau estimate is
        # the registered one.  Both are recorded so a reader can see they agree.
        sigma_final = float(run.metrics["g_norm_final"]) / math.sqrt(dim)
        run.log(sigma_hat=sigma_hat, sigma_hat_final=sigma_final,
                sigma_rel_err=abs(sigma_hat / SYSTEM_SIGMA - 1.0),
                train_s=wall, train_s_per_epoch=wall / epochs)

        return {
            "arm": data_loss, "seed": seed, "status": "ok", "run_dir": str(run.dir),
            "dt_obs": dt_obs, **_grid(cfg.core),
            "sigma_hat": sigma_hat, "sigma_hat_final": sigma_final,
            "rel_err": abs(sigma_hat / SYSTEM_SIGMA - 1.0),
            "collapsed": bool(verdict.collapsed),
            "tail_over_floor": verdict.tail_over_floor,
            "half_lives": verdict.half_lives,
            "best_val_mse": result.best_val_mse,
            "n_nonfinite_skipped": result.n_nonfinite_skipped,
            "train_s": wall, "s_per_epoch": wall / epochs,
        }


def decide(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Apply the pre-registered rule in the module docstring to the finished cells.

    Reads only ``arm``, ``seed``, ``sigma_hat`` and ``collapsed``.  Kept separate from
    :func:`run_one` so the rule can be exercised on synthetic rows without training.
    """
    ok = [r for r in rows if r["status"] == "ok"]
    per = {a: {r["seed"]: r for r in ok if r["arm"] == a} for a in ARMS}
    a1, a2 = ARMS
    out: dict[str, Any] = {"rule": "see run_a2_decision.__doc__", "true_sigma": SYSTEM_SIGMA}

    if any(r["collapsed"] for r in ok):
        out["verdict"] = "DISQUALIFIED"
        out["why"] = ("g_phi collapsed (§4 F2) in: "
                      + ", ".join(f"{r['arm']}/seed{r['seed']}" for r in ok if r["collapsed"]))
        return out
    shared = sorted(set(per[a1]) & set(per[a2]))
    if not shared or any(len(per[a]) < 2 for a in ARMS):
        out["verdict"] = "NO-GO"
        out["why"] = f"insufficient completed cells: {[(a, sorted(per[a])) for a in ARMS]}"
        return out

    hats = {a: [per[a][s]["sigma_hat"] for s in shared] for a in ARMS}
    med = {a: statistics.median(hats[a]) for a in ARMS}
    spread = {a: max(hats[a]) - min(hats[a]) for a in ARMS}
    wins = sum(per[a2][s]["rel_err"] < per[a1][s]["rel_err"] for s in shared)

    test_a = wins * 2 > len(shared)
    test_b = abs(med[a2] - med[a1]) > max(spread.values())
    test_c = med[a2] > med[a1]
    if test_a and test_b and test_c:
        verdict, why = "GO", (
            "A2 closer on a majority of seeds, medians separated, ordering reproduced"
        )
    elif test_b and test_c:
        verdict, why = "INCONCLUSIVE", (
            "ordering reproduced and medians separated, but A2 is not closer to the truth on "
            "a majority of seeds -- the shared lna_boundary inflation dominates the absolute "
            "error, so (A) is not a statement about the data term"
        )
    else:
        verdict, why = "NO-GO", (
            f"majority={test_a} separation={test_b} ordering={test_c}: the drift-held A2 "
            "advantage does not reproduce once the drift is learned"
        )
    out.update(verdict=verdict, why=why, n_seeds=len(shared),
               median={a: med[a] for a in ARMS}, spread={a: spread[a] for a in ARMS},
               a2_wins=wins, test_majority=test_a, test_separation=test_b, test_ordering=test_c)
    return out


def sweep_report(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Print the G11 ladder table and return it as json.  ``rows`` are :func:`run_one` rows.

    One block per ``Delta``: the grid quantities that rung has to be read against
    (``n_obs``, ``n_transitions``, ``n = Delta/sub_dt``), then each arm's median
    ``sigma_hat``, its **signed** relative error and the across-seed spread, then a verdict
    line.  The verdict is deliberately weaker than :func:`decide`: it states which arm's
    median is closer to the truth and whether the between-arm gap clears the larger
    within-arm spread, and nothing more.  A gap inside the spread is reported as ``~tied``,
    because ``n_transitions`` falls 10x across the ladder and the coarse rungs are noisy by
    construction (module docstring).
    """
    a1, a2 = ARMS
    print(f"\n  {'Delta':>6} {'n_obs':>5} {'n_tr':>6} {'n':>3}  {'arm':<7}"
          f"{'median':>9}{'rel':>9}{'spread':>9}{'s/epoch':>9}")
    out: dict[str, Any] = {}
    for delta in sorted({r["dt_obs"] for r in rows}):
        at = [r for r in rows if r["dt_obs"] == delta and r["status"] == "ok"]
        if not at:
            print(f"  {delta:>6.3f}  -- all cells failed --")
            out[str(delta)] = {"verdict": "FAILED"}
            continue
        grid = {k: at[0][k] for k in ("n_obs", "n_transitions", "n_substeps")}
        stats: dict[str, dict[str, float]] = {}
        for i, arm in enumerate(ARMS):
            hats = [r["sigma_hat"] for r in at if r["arm"] == arm]
            if not hats:
                continue
            stats[arm] = {
                "median": statistics.median(hats),
                "spread": max(hats) - min(hats),
                "s_per_epoch": statistics.fmean(
                    [r["s_per_epoch"] for r in at if r["arm"] == arm]),
                "n_seeds": len(hats),
            }
            head = (f"  {delta:>6.3f} {grid['n_obs']:>5} {grid['n_transitions']:>6} "
                    f"{grid['n_substeps']:>3}  " if i == 0 else " " * 27)
            print(f"{head}{arm:<7}{stats[arm]['median']:>9.4f}"
                  f"{stats[arm]['median'] / SYSTEM_SIGMA - 1:>+9.1%}"
                  f"{stats[arm]['spread']:>9.4f}{stats[arm]['s_per_epoch']:>9.2f}")

        rung: dict[str, Any] = {**grid, "arms": stats}
        if len(stats) == len(ARMS):
            err = {a: abs(stats[a]["median"] / SYSTEM_SIGMA - 1.0) for a in ARMS}
            gap = abs(stats[a2]["median"] - stats[a1]["median"])
            worst_spread = max(stats[a]["spread"] for a in ARMS)
            closer = a2 if err[a2] < err[a1] else a1
            separated = gap > worst_spread
            rung.update(closer=closer, separated=separated, gap=gap,
                        max_spread=worst_spread, rel_err={a: err[a] for a in ARMS},
                        a2_wins=bool(closer == a2 and separated))
            verdict = (f"{closer} closer" if separated else "~tied")
            print(f"         -> {verdict}: |rel| A1={err[a1]:.1%} A2={err[a2]:.1%}, "
                  f"gap={gap:.4f} {'>' if separated else '<='} max spread={worst_spread:.4f}"
                  f"{'' if separated else ' -- inside the seed spread, not a win'}")
        else:
            rung["closer"] = None
            print("         -> incomplete: one arm has no finished cell at this Delta")
        out[str(delta)] = rung

    rungs = sorted(out, key=float)  # keys are stringified floats: sort numerically, not lex
    wins = [d for d in rungs if out[d].get("a2_wins")]
    ties = [d for d in rungs if out[d].get("closer") and not out[d].get("a2_wins")]
    if wins:
        line = (f"A2 beats A1 on sigma recovery over Delta in [{wins[0]}, {wins[-1]}] "
                f"(separated rungs: {', '.join(wins)}); not at: {', '.join(ties) or 'none'}")
    else:
        line = ("A2 never separates above A1 anywhere on the ladder "
                f"{tuple(rungs)} -- no Delta range where route A2 wins")
    print(f"\n  SWEEP: {line}")
    out["_summary"] = line
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """CLI.  Defaults reproduce the pre-registered decision run exactly."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS),
                   help="seeds; 3 is a go/no-go probe, §8.4 wants >= 5 for a result")
    p.add_argument("--device", default="cpu", help="cpu | mps | cuda")
    p.add_argument("--epochs", type=int, default=EPOCHS,
                   help="training budget; picked from the E||g_phi|| plateau, see the config")
    p.add_argument("--smoke", action="store_true",
                   help="2 seeds x 8 epochs (the collapse-verdict minimum is 6): wiring only")
    p.add_argument("--root", default=str(_REPO_ROOT / "runs" / "a2_decision"),
                   help="runs root; NOT the shared runs/ tree")
    p.add_argument("--ledger", default=None,
                   help="markdown ledger; default <root>/LEDGER_a2_decision.md. Never "
                        "RESULTS_LEDGER.md -- this is a pilot, not a §8.1 row")
    p.add_argument("--out", default=None, help="where to write a2_decision.json")
    # The anchored cell defaults f_phys to the TRUE drift, which is close to the
    # drift-held-at-truth condition A2 was already measured under -- so the free-drift
    # control is the more demanding test, and it must be a flag rather than a source edit
    # (an edited constant is how two cells end up sharing one config hash, SS8.1).
    p.add_argument("--method", default=METHOD, choices=("MPINeuralSDE", "NeuralSDE+MIC"),
                   help="MPINeuralSDE = oracle drift anchor (registered default); "
                        "NeuralSDE+MIC = free-drift control, the harder test")
    # dt_obs is a *measured* axis, not a knob: off-ladder values are refused by build()
    # because MIC would not segment. The choices list is the ladder for that reason.
    p.add_argument("--dt-obs", type=float, default=DT_OBS, choices=DT_OBS_LADDER,
                   help=f"observation interval Delta; legal ladder {DT_OBS_LADDER} "
                        "(0.2 is not divisible into 4 MIC segments at t1=2)")
    p.add_argument("--sweep", action="store_true",
                   help=f"run the whole G11 ladder {DT_OBS_LADDER} x both arms x seeds and "
                        "print the range over which A2 wins; ignores --dt-obs")
    args = p.parse_args(argv)
    if args.smoke:
        args.seeds, args.epochs = args.seeds[:2], min(args.epochs, 8)
        args.root = str(Path(args.root) / "smoke")
    if args.ledger is None:
        args.ledger = str(Path(args.root) / "LEDGER_a2_decision.md")
    return args


def cli(argv: list[str] | None = None) -> int:
    """Entry point.  Returns the process exit status."""
    args = parse_args(argv)
    _selftest()
    Path(args.root).mkdir(parents=True, exist_ok=True)

    ladder = list(DT_OBS_LADDER) if args.sweep else [args.dt_obs]
    rows: list[dict[str, Any]] = []
    for dt_obs in ladder:
        for arm in ARMS:
            for seed in args.seeds:
                try:
                    row = run_one(arm, seed, device=args.device, epochs=args.epochs,
                                  root=args.root, ledger=args.ledger, method=args.method,
                                  dt_obs=dt_obs)
                except Exception as exc:  # recorded in the ledger by open_run; not fatal
                    row = {"arm": arm, "seed": seed, "dt_obs": dt_obs, "status": "fail",
                           "error": repr(exc)}
                rows.append(row)
                mark = "ok  " if row["status"] == "ok" else "FAIL"
                # signed, not row["rel_err"]: the decision uses |.|, but a reader needs the
                # direction -- over- vs under-estimating sigma is the whole A1/A2 story.
                tail = (f"sigma_hat={row['sigma_hat']:.4f}  "
                        f"rel={row['sigma_hat'] / SYSTEM_SIGMA - 1:+.1%}  "
                        f"collapsed={row['collapsed']}  {row['s_per_epoch']:.2f} s/epoch"
                        if row["status"] == "ok" else row["error"])
                print(f"  [{mark}] D={dt_obs:<5} {arm:<8} seed={seed}  {tail}", flush=True)

    summary = {"epochs": args.epochs, "seeds": args.seeds, "device": args.device,
               "method": args.method, "dt_obs": ladder,
               "root": args.root, "ledger": args.ledger, "rows": rows,
               "cost": {a: {"s_per_epoch": statistics.fmean(
                   [r["s_per_epoch"] for r in rows if r["arm"] == a and r["status"] == "ok"]
               )} for a in ARMS if any(r["arm"] == a and r["status"] == "ok" for r in rows)}}
    # The pre-registered rule is a statement about ONE Delta, so it is applied per rung and
    # never across the ladder: pooling seeds from different observation grids would make
    # "spread" a mixture of seed noise and Delta, which is the axis under test.
    per_delta = {d: decide([r for r in rows if r["dt_obs"] == d]) for d in ladder}
    summary["decision"] = per_delta if args.sweep else per_delta[args.dt_obs]
    out = Path(args.out) if args.out else Path(args.root) / (
        "a2_dt_obs_sweep.json" if args.sweep else "a2_decision.json")
    out.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    print(f"\n  wrote {out}")
    if args.sweep:
        summary["sweep"] = sweep_report(rows)
        out.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
        print("  per-Delta pre-registered verdicts: "
              + ", ".join(f"{d}={per_delta[d]['verdict']}" for d in ladder))
    else:
        for arm in ARMS:
            got = [r for r in rows if r["arm"] == arm and r["status"] == "ok"]
            if got:
                hats = [r["sigma_hat"] for r in got]
                print(f"  {arm:<8} sigma_hat median={statistics.median(hats):.4f}  "
                      f"spread={max(hats) - min(hats):.4f}  "
                      f"rel_err={statistics.median(hats) / SYSTEM_SIGMA - 1:+.1%}  "
                      f"{statistics.fmean([r['s_per_epoch'] for r in got]):.2f} s/epoch")
        print(f"\n  VERDICT: {summary['decision']['verdict']}"
              f"\n    {summary['decision']['why']}")
    return 0 if all(r["status"] == "ok" for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(cli())
