#!/usr/bin/env python3
"""Train the neural SDE methods on Lotka–Volterra and write sde_metrics.json.

The stochastic counterpart of ``scripts/run_benchmark.py``. It uses the
JAX/diffrax pipeline in ``mpineuralode.sde`` and is kept a *separate* script so
the base torch benchmark never imports jax (see CLAUDE.md — the sde extra is
optional). Requires ``pip install -e ".[sde]"``.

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

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from mpineuralode import Config  # noqa: E402

try:
    from mpineuralode.sde import (  # noqa: E402
        METHODS_SDE,
        LotkaVolterraJax,
        evaluate_sde,
        train_sde,
    )
except ImportError as exc:  # pragma: no cover - dependency guard
    raise SystemExit(
        "the SDE pipeline needs the 'sde' extra: pip install -e \".[sde]\"\n"
        f"(import failed: {exc})")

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
    cfg = replace(cfg, **overrides)

    print(f"[sde-benchmark] noise={cfg.sde_true_noise} "
          f"sigma={cfg.sde_true_sigma} loss={cfg.sde_loss} "
          f"solver={cfg.sde_solver} n_paths={cfg.sde_n_paths}")

    system = LotkaVolterraJax(cfg.alpha, cfg.beta, cfg.gamma, cfg.delta)
    metrics: dict = {}

    for method in args.methods:
        log_dir = root / method
        log_dir.mkdir(parents=True, exist_ok=True)
        print("\n" + "=" * 60)
        print(f"  SDE-{method}")
        print("=" * 60)
        field, _ = train_sde(method, system, cfg,
                             log_dir=str(log_dir), verbose=not args.quiet)
        scalars = evaluate_sde(field, system, cfg)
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
