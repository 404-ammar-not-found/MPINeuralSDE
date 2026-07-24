#!/usr/bin/env python3
"""Compare MPINODE-SDE against external stochastic baselines on MPINODE's turf.

Answers the research question in ``stochastic/RESEARCH_DIRECTION.md``: does the
stochastic MPINODE beat *other* stochastic methods on the axes MPINODE excels at
— out-of-sample ICs (oos_mse), long horizons (long_mse), conserved quantities
(ham_drift) — while recovering the noise (sigma_rel)?

MPINODE-SDE is scored by ``evaluate_sde``; each baseline is scored by the shared
``score_predictor`` seam, so the numbers are directly comparable. A per-axis
winner is printed (lower is better on every axis).

    python stochastic/scripts/run_baseline_comparison.py --epochs 400 --members 5
    python stochastic/scripts/run_baseline_comparison.py --baselines DeepEnsemble --device cuda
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

from mpinode_core import Config, LotkaVolterra  # noqa: E402
from mpinode_sde import evaluate_sde, train_sde  # noqa: E402
from mpinode_sde.baselines import BASELINES, score_predictor  # noqa: E402

_AXES = ("oos_mse", "long_mse", "ham_drift", "sigma_rel", "path_std")


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--epochs", type=int, default=400,
                   help="training epochs per method/member (default 400)")
    p.add_argument("--members", type=int, default=5,
                   help="deep-ensemble members (default 5)")
    p.add_argument("--baselines", nargs="+", default=["DeepEnsemble"],
                   choices=list(BASELINES), help="which baselines to run")
    p.add_argument("--noise", default="multiplicative",
                   choices=["none", "additive", "multiplicative"])
    p.add_argument("--sigma", type=float, default=0.05)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    p.add_argument("--logs-dir", default="runs/sde_baseline_cmp")
    return p


def _resolve_device(choice: str) -> str:
    if choice != "auto":
        return choice
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> None:
    args = _build_parser().parse_args()
    device = _resolve_device(args.device)
    system = LotkaVolterra()

    cfg = replace(Config(), sde_true_noise=args.noise, sde_true_sigma=args.sigma)
    cfg.n_epochs = {m: args.epochs
                    for m in ("NN", "PINN", "MIC", "MPINODE", "Structured")}

    rows: dict[str, dict] = {}

    print(f"[device={device}] training MPINODE-SDE ({args.epochs} ep)...")
    field, _ = train_sde("MPINODE", system, cfg, verbose=False, device=device)
    rows["MPINODE-SDE"] = evaluate_sde(field, system, cfg, device=device)

    for name in args.baselines:
        print(f"training baseline {name}...")
        obj = BASELINES[name](args.members) if name == "DeepEnsemble" else BASELINES[name]()
        obj.fit(system, cfg, device=device, verbose=False)
        rows[name] = score_predictor(obj.predict, system, cfg, device=device)

    # --- table + per-axis winner (lower is better; NaN never wins) ---
    print("\n" + "method".ljust(16) + "".join(a.rjust(12) for a in _AXES))
    for name, m in rows.items():
        print(name.ljust(16) + "".join(f"{m[a]:12.4f}" for a in _AXES))

    print("\nper-axis winner (lower better):")
    for a in _AXES:
        finite = {n: m[a] for n, m in rows.items() if m[a] == m[a]}  # drop NaN
        if finite:
            best = min(finite, key=finite.get)
            print(f"  {a:10s} -> {best}  ({finite[best]:.4f})")
        else:
            print(f"  {a:10s} -> n/a (all NaN)")

    ours = rows["MPINODE-SDE"]
    wins = [a for a in ("oos_mse", "long_mse", "ham_drift")
            if all(ours[a] <= m[a] for n, m in rows.items()
                   if n != "MPINODE-SDE" and m[a] == m[a])]
    print(f"\nverdict: MPINODE-SDE wins {len(wins)}/3 home-turf axes: {wins or 'none'}")

    out = Path(args.logs_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "baseline_comparison.json").write_text(json.dumps(rows, indent=2))
    print(f"wrote {out / 'baseline_comparison.json'}")


if __name__ == "__main__":
    main()
