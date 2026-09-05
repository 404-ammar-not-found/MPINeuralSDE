#!/usr/bin/env python
r"""Does MPINeuralSDE extrapolate better?  Axis 1, resolved by distance from training support.

Spec section: §6 axis 1, §8.1 (every number traces to a committed run directory), §8.7.

    python scripts/run_extrapolation.py --epochs 1000 --seeds 0 1 2
    python scripts/run_extrapolation.py --ic-region upper_basin     # the cross-basin arm

WHY A SEPARATE RUNNER AND NOT ``six_axis_report``
=================================================
The six-axis report answers six questions and costs ~56 min per cell at pilot settings,
almost all of it in axis 2's and axis 3a's ``t_long`` rollouts (512 paths x 4,000 steps).
**The extrapolation question lives entirely in axis 1**, whose ICs are already stratified by
distance from the training support (``evaluation.EXTRAP_STRATA``).  This runner evaluates
exactly that stratification, on the same rollout and through the same helpers
(:func:`~mpinde.experiments.evaluation._stratified_ics`, ``_finite_paths``, ``_relative_mse``),
so a number here is the same number the graded pipeline would report -- it is a *subset* of
the six axes, never a substitute, and it is labelled as such in the artefact.

WHAT IS COMPARED, AND ON WHICH NUMBER
=====================================
Four cells: ``NeuralSDE`` / ``+phys`` / ``+MIC`` / ``MPINeuralSDE``, matched seeds (CRN).

* **Cross-cell, at a fixed stratum** -- the raw ``oos_mse``.  The ground truth is identical
  across cells there, so the state scale divides out of the difference.  This is the
  comparison the headline claim rests on.
* **Cross-stratum, within one cell** -- ``rel_mse = MSE / E||z_true||^2`` and nothing else.
  Exterior ICs sit at several times the radius of interior ones, so their trajectories have a
  larger second moment *before any model error*: on the first stratified run the raw
  interior->exterior degradation was 15x and the scale-free one 3.5x.

Non-finite paths are censored per stratum and the rate is reported, never allowed to delete
the row (``evaluation._finite_paths``): a model that diverges outside its training support is
the interesting case, and losing it to a ``nan`` would be survivorship bias in the ledger.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

from mpinde.core.config import RunConfig
from mpinde.core.ic_samplers import IC_REGIONS, HalfSpaceSampler, MICSampler, UniformSampler
from mpinde.core.ledger import LEDGER_PATH, RUNS_ROOT, open_run
from mpinde.core.seeding import SeedContext, split_context, split_stream
from mpinde.experiments.evaluation import (
    EXTRAP_CEILING_DT,
    _finite_paths,
    _relative_mse,
    _stratified_ics,
    _stratum_bounds,
)
from mpinde.metrics import deterministic
from mpinde.sde.brownian import BrownianSpec
from mpinde.sde.model import MPINeuralSDE
from mpinde.sde.solvers import SDESolver
from mpinde.sde.train import train
from mpinde.systems.sde.double_well_2d import DoubleWell2D

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))  # configs/ is a plain directory, not a package

from configs.extrapolation import CELLS, build_cfg  # noqa: E402


def sampler_for(cfg: RunConfig) -> Any:
    """The training IC curriculum this cell runs under -- the runner builds it, as elsewhere."""
    lo, hi = cfg.core.ic_low, cfg.core.ic_high
    base: Any = None
    if cfg.core.fixed_data:
        return UniformSampler(lo, hi)  # the same fixed dataset for every cell
    if cfg.core.ic_sampler == "mic":
        edge = max(abs(v) for v in (*lo, *hi))
        base = MICSampler(low=lo, high=hi, log_low=(1e-3,) * cfg.core.state_dim,
                          log_high=(edge,) * cfg.core.state_dim, signed=True)
    if cfg.core.ic_region != "full":
        normal, offset = IC_REGIONS[cfg.core.ic_region]
        base = HalfSpaceSampler(base or UniformSampler(lo, hi), normal=normal, offset=offset)
    return base


def evaluate_strata(model: MPINeuralSDE, system: DoubleWell2D, cfg: RunConfig) -> dict[str, Any]:
    """Axis 1 per stratum, on ONE rollout, under common random numbers.

    CRN: a single ``BrownianInterval`` drives the model and the ground truth, so the
    difference is a strong error rather than two independent samples -- the same declaration
    ``six_axis_report`` makes, and the reason a pathwise metric is admissible at all (§9).
    """
    device, dtype = torch.device(cfg.core.device), getattr(torch, cfg.core.dtype)
    model = model.to(device=device, dtype=dtype).eval()
    system = system.to(device=device, dtype=dtype)
    ev = cfg.eval
    ics, labels = _stratified_ics(
        cfg, ev.n_ics, split_context("val").fork(split_stream("val", "held_out_ics")),
        device, dtype,
    )
    z0 = ics.repeat_interleave(ev.n_paths, dim=0)
    path_strata = [s for s in labels for _ in range(ev.n_paths)]
    ts = torch.linspace(cfg.core.t0, cfg.core.t1, cfg.core.n_obs, device=device, dtype=dtype)
    spec = BrownianSpec(size=(int(z0.shape[0]), system.noise_dim), t0=cfg.core.t0,
                        t1=cfg.core.t1, stream="eval:extrap", dt=ev.dt_eval)
    # The ICs are a fixed held-out set (above, from the `val` split); the **Brownian is not**.
    # `split_context("val")` is seeded from SPLIT_SEEDS and refuses a run_seed, so building the
    # noise from it would give every seed of every cell one frozen realisation -- the three
    # "seeds" would be three models scored on a single noise draw, and the seed spread would
    # omit the Monte-Carlo component entirely, biasing §8.4's null-result bar downward. This
    # is the convention `six_axis_report` states in as many words: streams are Monte-Carlo
    # replicates and SHOULD differ by seed; only the ICs are shared.
    bm = spec.build(SeedContext(cfg.core.seed),
                    device=device, dtype=dtype)
    solver = SDESolver(method=ev.solver, dt=ev.dt_eval)
    with torch.no_grad():
        pred = solver.integrate(model, z0, ts, bm=bm)
        true = solver.integrate(system, z0, ts, bm=bm)

    bands = {n: [lo, hi] for n, lo, hi in _stratum_bounds(cfg)}
    out: dict[str, Any] = {"strata": {}, "bands": bands}
    for name in dict.fromkeys(labels):
        sel = torch.tensor([s == name for s in path_strata], device=pred.device)
        p, t, drop = _finite_paths(pred[:, sel], true[:, sel])
        row: dict[str, Any] = {"n_paths": int(sel.sum()), "nonfinite_frac": drop}
        if p.shape[1]:
            # Both error bars are recorded, not just the values. Under the CRN here (one
            # Brownian path and one IC set shared by every cell and seed) most of the
            # Monte-Carlo error is common-mode and cancels in a cross-cell difference -- but
            # "it cancels" is a claim a reader should be able to check, and they cannot check
            # a number that was never written down.
            o = deterministic.oos_mse(p, t, comparison="crn")
            row["oos_mse"], row["oos_mse_mc"] = o.value, o.mc_stderr
            row["n_samples"] = o.n_samples
            r = _relative_mse(p, t)
            row["rel_mse"], row["rel_mse_mc"] = r.value, r.mc_stderr
        out["strata"][name] = row
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=1000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--ic-region", default="full", choices=("full", "upper_basin"))
    ap.add_argument("--n-ics", type=int, default=32)
    ap.add_argument("--n-paths", type=int, default=64)
    ap.add_argument("--dt-eval", type=float, default=1e-3,
                    help="MUST be <= the dt the extrapolation ceiling was "
                         "measured at, or the exterior stratum is dropped")
    ap.add_argument("--weighting", default="gradnorm",
                    choices=("gradnorm", "fixed", "ntk", "uncertainty", "pinned_phys"),
                    help="`fixed` is the control: under `gradnorm` the physics residual "
                         "shrinks as it is satisfied, so its lambda is amplified (measured "
                         "247-295 on MPINeuralSDE against a data term of order 1) and the "
                         "term dominates the objective. Any physics-vs-no-physics comparison "
                         "run adaptively measures the weighting, not the inductive bias. "
                         "The paper's arms use pinned_phys (gradnorm on cont, phys and reg "
                         "fixed).")
    ap.add_argument("--cells", nargs="+", default=None,
                    choices=[c[0] for c in CELLS],
                    help="subset of the 2x2 to run. Exists so one (cell, seed) can be a "
                         "process: the cells cost very different wall-clock (measured "
                         "1.1 / 4.8 / 3.8 / 7.4 s per epoch), so running them serially "
                         "inside one process leaves cores idle. Shard, then merge the "
                         "per-shard artefacts -- every row carries its own cell and seed.")
    ap.add_argument("--device", default="cpu",
                    help="cpu|cuda. The Brownian entropy is device-independent but the "
                         "torch RNG backend is not, so a cuda run is a DIFFERENT noise "
                         "realisation than a cpu run at the same seed -- a fresh "
                         "Monte-Carlo replicate, never a reproduction of one.")
    ap.add_argument("--lambda-phys", type=float, default=None,
                    help="override SDEConfig.lambda_phys on the physics cells; the paper "
                         "sweeps 0.01 / 0.1 / 1 (default) / 10, see configs/extrapolation.py")
    ap.add_argument("--fixed-data", action="store_true",
                    help="data-limited regime: a fixed dataset of --n-traj trajectories drawn "
                         "once (ICs uniform over the box for every cell) instead of fresh "
                         "trajectories every epoch")
    ap.add_argument("--n-traj", type=int, default=None,
                    help="size of the fixed dataset (requires --fixed-data)")
    ap.add_argument("--physics-norm", default="none", choices=["none", "floored"],
                    help="residual v2: weight each collocation state by 1/(|f_phys|+3)^2")
    ap.add_argument("--physics-mask", type=float, default=0.0,
                    help="residual v2: drop collocation states with |f_phys| > mask * L")
    ap.add_argument("--ic-half-width", type=float, default=1.0,
                    help="extrapolation arm: training ICs in [-h, h]^2 (default 1.0, the "
                         "paper's box)")
    ap.add_argument("--wrapper-limit", type=float, default=20.0,
                    help="extrapolation arm: drift soft-clamp L (default 20); raise it so "
                         "the out-of-support drift is representable")
    ap.add_argument("--physics-colloc-box", type=float, default=0.0,
                    help="extrapolation arm: also evaluate the drift residual on collocation "
                         "states uniform in [-h, h]^2 (0 = off, the published residual)")
    ap.add_argument("--data-loss", default="em_nll", choices=["em_nll", "ozaki"],
                    help="transition likelihood for L_data: Euler-Maruyama (published) or the "
                         "Ozaki local-linearisation density (consistent drift and diffusion)")
    ap.add_argument("--continuity-loss", default="lna",
                    choices=["lna", "lna_boundary", "pointwise"],
                    help="MIC continuity term: interval-wise LNA (published), segment-boundary "
                         "LNA (the K-dependent multiple-shooting form) or pointwise")
    ap.add_argument("--physics-anchor", default="drift", choices=["drift", "drift_diffusion"],
                    help="physics cells: drift residual only (published) or drift residual plus "
                         "the fluctuation-dissipation coupling on the diffusion")
    ap.add_argument("--physics-support-bw", type=float, default=0.0,
                    help="support-aware residual: weight collocation states by the inverse "
                         "kernel density of the data at this bandwidth (0 = off)")
    ap.add_argument("--mic-segments", type=int, default=4,
                    help="K shooting segments for the MIC cells (default 4; only the "
                         "segment-boundary LNA level depends on it)")
    ap.add_argument("--ic-sampler", default=None, choices=["mic", "uniform"],
                    help="override the training-IC sampler (default: MIC sampler for the MIC "
                         "cells, "
                         "uniform otherwise); 'NeuralSDE --ic-sampler mic' = curriculum without "
                         "continuity, 'NeuralSDE+MIC --ic-sampler uniform' = continuity without "
                         "curriculum")
    ap.add_argument("--dt-obs", type=float, default=None,
                    help="observation interval override (default CoreConfig.dt_obs = 0.1); the "
                         "run-dir name gains a .dtobs<value> tag")
    ap.add_argument("--t1", type=float, default=None,
                    help="training horizon override (smoke test only; the paper uses the "
                         "CoreConfig default)")
    ap.add_argument("--out", default="runs/extrapolation.json")
    ap.add_argument("--runs-root", default=str(RUNS_ROOT))
    ap.add_argument("--ledger", default=str(LEDGER_PATH))
    args = ap.parse_args(argv)

    system = DoubleWell2D(sigma=0.5)

    # Refuse rather than silently grade generalisation. When `dt_eval` is coarser than the
    # ceiling's measured step, `_stratum_bounds` drops the exterior band and STRATUM_SHARES
    # renormalises over the in-support strata -- the run then measures exactly the thing the
    # strata exist to distinguish itself from, with no warning in the artefact.
    probe = build_cfg(*CELLS[0], args.seeds[0], epochs=1, ic_region=args.ic_region,
                      n_ics=args.n_ics, n_paths=args.n_paths, dt_eval=args.dt_eval,
                      weighting=args.weighting, device=args.device,
                      lambda_phys=args.lambda_phys, t1=args.t1, dt_obs=args.dt_obs,
                      ic_sampler=args.ic_sampler,
                      fixed_data=args.fixed_data, n_traj=args.n_traj,
                      physics_norm=args.physics_norm, physics_mask=args.physics_mask,
                      ic_half_width=args.ic_half_width, wrapper_limit=args.wrapper_limit,
                      physics_colloc=args.physics_colloc_box, data_loss=args.data_loss,
                      continuity_loss=args.continuity_loss,
                      physics_anchor=args.physics_anchor,
                      physics_support=args.physics_support_bw,
                      mic_segments=args.mic_segments)
    if "exterior" not in {name for name, _, _ in _stratum_bounds(probe)}:
        raise SystemExit(
            f"--dt-eval {args.dt_eval} leaves no exterior stratum for system "
            f"{probe.system!r}: the extrapolation ceiling is only certified at "
            f"dt <= {EXTRAP_CEILING_DT.get(probe.system)}, and past it the TRUE system stops "
            "integrating, so every exterior path would be censored as non-finite and the run "
            "would grade in-support generalisation while being labelled extrapolation."
        )

    cells = CELLS if args.cells is None else tuple(c for c in CELLS if c[0] in args.cells)
    rows: list[dict[str, Any]] = []
    for seed in args.seeds:
        for label, phys, mic in cells:
            cfg = build_cfg(label, phys, mic, seed, epochs=args.epochs,
                            ic_region=args.ic_region, n_ics=args.n_ics,
                            n_paths=args.n_paths, dt_eval=args.dt_eval,
                            weighting=args.weighting, device=args.device,
                            lambda_phys=args.lambda_phys, t1=args.t1, dt_obs=args.dt_obs,
                            ic_sampler=args.ic_sampler,
                            fixed_data=args.fixed_data, n_traj=args.n_traj,
                            physics_norm=args.physics_norm, physics_mask=args.physics_mask,
                            ic_half_width=args.ic_half_width, wrapper_limit=args.wrapper_limit,
                            physics_colloc=args.physics_colloc_box, data_loss=args.data_loss,
                            continuity_loss=args.continuity_loss,
                            physics_anchor=args.physics_anchor,
                            physics_support=args.physics_support_bw,
                            mic_segments=args.mic_segments)
            t0 = time.perf_counter()
            with open_run(cfg, stage="smoke", root=args.runs_root, ledger=args.ledger) as run:
                res = train(cfg.method, system, cfg, run=run, f_phys=system,
                            ic_sampler=sampler_for(cfg))
                # Checkpointed before evaluating, for the same reason `exp3_full` does it:
                # without it a re-evaluation -- a finer dt, an added stratum, a metric that
                # turns out to be wrong -- costs the whole training again. The evaluation is
                # minutes; the training is not.
                torch.save(res.best_state, run.path("best.pt"))
                model = MPINeuralSDE.from_config(cfg)
                model.load_state_dict(res.best_state)
                strata = evaluate_strata(model, system, cfg)
                row = {"cell": label, "seed": seed, "ic_region": args.ic_region,
                       "epochs": args.epochs, "best_val_mse": res.best_val_mse,
                       "seconds": time.perf_counter() - t0, **strata}
                run.log(**{f"extrap_{k}": v for k, v in strata["strata"].items()})
            rows.append(row)
            s = strata["strata"]
            print(f"  seed {seed} {label:16s} val {res.best_val_mse:.5f} | " +
                  " ".join(f"{n}={s[n].get('oos_mse', float('nan')):.4g}"
                           f"({s[n]['nonfinite_frac']:.0%}nf)" for n in s) +
                  f" | {row['seconds']:.0f}s", flush=True)
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"\nwrote {args.out}  ({len(rows)} rows)")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
