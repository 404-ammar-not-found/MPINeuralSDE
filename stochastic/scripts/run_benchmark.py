#!/usr/bin/env python3
"""Train the neural SDE methods on Lotka–Volterra and write sde_metrics.json.

The stochastic counterpart of ``scripts/run_deterministic_benchmark.py``. It uses the
pure-torch Neural-SDE pipeline in ``mpinode_sde`` and runs on cpu/cuda/mps
via ``--device``.

By default it learns from a genuine stochastic process
(``--noise multiplicative``, the positivity-safe choice for a population model
over the full t_train=30 horizon) with a known diffusion, so the reported
``sigma_rel`` measures how well each method recovers the true noise level in
addition to the dynamics. Use ``--noise additive`` for the clean constant-sigma
identifiability regime (recommended only for short horizons; see
docs/sde_stochastic_math.md).
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from mpinode_core import Config, resolve_device  # noqa: E402
from mpinode_sde import (  # noqa: E402
    METHODS_SDE,
    LotkaVolterraJax,
    evaluate_sde,
    train_sde,
)


_KEYS = ("in_mse", "oos_mse", "long_mse", "ham_drift",
         "sigma_rel", "sigma_mae", "path_std")


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--logs-dir", type=str, default="runs/sde_v1",
                   help="root directory for per-method checkpoints and logs")
    p.add_argument("--methods", type=str, nargs="+", default=list(METHODS_SDE),
                   choices=tuple(METHODS_SDE),
                   help="subset of SDE methods (default: all four)")
    p.add_argument("--noise", type=str, default="multiplicative",
                   choices=["none", "additive", "multiplicative"],
                   help="true data-generating noise (default: multiplicative)")
    p.add_argument("--sigma", type=float, default=None,
                   help="true diffusion magnitude (default: cfg.sde_true_sigma)")
    p.add_argument("--loss", type=str, default=None, choices=["em_nll", "mse"],
                   help="data loss (default: cfg.sde_loss)")
    p.add_argument("--n-paths", type=int, default=None,
                   help="Monte-Carlo paths for evaluation (default: cfg)")
    p.add_argument("--dt", type=float, default=None,
                   help="observation grid step (default: cfg.dt=0.1). The EM "
                        "pseudo-NLL sigma bias is a dt artefact "
                        "(+250/+52/+8/+1 %% at 0.2/0.1/0.05/0.025), so use "
                        "--dt 0.025 when sigma recovery must be accurate. "
                        "sde_dt follows as min(cfg.sde_dt, dt/5).")
    p.add_argument("--device", type=str, default="auto",
                   choices=["auto", "cpu", "cuda", "mps"],
                   help="torch device for the SDE pipeline (default: auto)")
    p.add_argument("--quiet", action="store_true",
                   help="suppress per-decile progress output")
    return p


def main() -> None:
    args = _build_parser().parse_args()
    root = Path(args.logs_dir)
    root.mkdir(parents=True, exist_ok=True)

    cfg = Config()
    overrides: dict = {"sde_true_noise": args.noise}
    if args.sigma is not None:
        overrides["sde_true_sigma"] = args.sigma
    if args.loss is not None:
        overrides["sde_loss"] = args.loss
    if args.n_paths is not None:
        overrides["sde_n_paths"] = args.n_paths
    if args.dt is not None:
        # integrate_sde requires the obs grid to be a whole multiple of sde_dt;
        # the suite's contract keeps the solver step at <= obs_dt / 5.
        overrides["dt"] = args.dt
        overrides["sde_dt"] = min(cfg.sde_dt, args.dt / 5.0)
    cfg = replace(cfg, **overrides)
    device = resolve_device(args.device)

    print(f"[sde-benchmark] noise={cfg.sde_true_noise} "
          f"sigma={cfg.sde_true_sigma} loss={cfg.sde_loss} "
          f"solver={cfg.sde_solver} obs_dt={cfg.dt} sde_dt={cfg.sde_dt} "
          f"n_paths={cfg.sde_n_paths} device={device}")

    system = LotkaVolterraJax(cfg.alpha, cfg.beta, cfg.gamma, cfg.delta)
    metrics: dict = {}

    for method in args.methods:
        log_dir = root / method
        log_dir.mkdir(parents=True, exist_ok=True)
        print("\n" + "=" * 60)
        print(f"  SDE-{method}")
        print("=" * 60)
        field, _ = train_sde(method, system, cfg, log_dir=str(log_dir),
                             verbose=not args.quiet, device=device)
        scalars = evaluate_sde(field, system, cfg, device=device)
        metrics[method] = {k: scalars[k] for k in _KEYS}
        print(f"  oos_mse={scalars['oos_mse']:.4e}  "
              f"long_mse={scalars['long_mse']:.4e}  "
              f"ham_drift={scalars['ham_drift']:.4e}  "
              f"sigma_rel={scalars['sigma_rel']:.4e}")

    out = root / "sde_metrics.json"
    with open(out, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n[sde-benchmark] metrics → {out}")

    print("\nHeadline table (mean-path metrics; sigma_rel = noise recovery):")
    print(f"  {'method':<12}  {'oos':>10}  {'long':>10}  "
          f"{'H_drift':>10}  {'sigma_rel':>10}")
    print("-" * 62)
    for m in args.methods:
        s = metrics[m]
        print(f"  {m:<12}  {s['oos_mse']:>10.3e}  {s['long_mse']:>10.3e}  "
              f"{s['ham_drift']:>10.3e}  {s['sigma_rel']:>10.3e}")


if __name__ == "__main__":
    main()
