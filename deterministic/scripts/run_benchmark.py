#!/usr/bin/env python3
"""Train selected methods on Lotka–Volterra and write metrics.json."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import torch

from mpinode_core import Config, LotkaVolterra, NeuralODEField
from mpinode import (
    METHODS,
    StructuredField,
    three_axis_report,
    train,
)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--logs-dir", type=str, default="runs/v1",
                   help="root directory for per-method checkpoints and logs")
    p.add_argument("--device", type=str, default="auto",
                   choices=["auto", "cpu", "cuda", "mps"],
                   help="auto-detect or force a device")
    p.add_argument("--methods", type=str, nargs="+", default=list(METHODS),
                   choices=tuple(METHODS),
                   help="subset of methods to train (default: all five)")
    p.add_argument("--replot-only", action="store_true",
                   help="skip training; load cached best.pth from each "
                        "method's log dir and only recompute metrics.json")
    p.add_argument("--quiet", action="store_true",
                   help="suppress per-decile progress output")
    return p


def _pick_device(arg: str) -> torch.device:
    if arg != "auto":
        return torch.device(arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _load_checkpoint(method: str, log_dir: Path, cfg: Config,
                     system: LotkaVolterra, device: torch.device):
    ckpt = log_dir / "best.pth"
    if not ckpt.is_file():
        raise FileNotFoundError(f"no checkpoint at {ckpt}")
    if method == "Structured":
        model = StructuredField()
    else:
        model = NeuralODEField(state_dim=system.state_dim,
                               hidden=cfg.hidden, layers=cfg.layers,
                               neg_mode=cfg.neg_handling)
    model.load_state_dict(torch.load(ckpt, map_location=device,
                                     weights_only=True))
    return model.to(device).eval()


def main() -> None:
    args = _build_parser().parse_args()
    root = Path(args.logs_dir)
    root.mkdir(parents=True, exist_ok=True)
    device = _pick_device(args.device)
    print(f"[benchmark] device = {device}")

    cfg = Config()
    system = LotkaVolterra(cfg.alpha, cfg.beta, cfg.gamma, cfg.delta).to(device)

    metrics: dict = {}

    for method in args.methods:
        log_dir = root / method
        log_dir.mkdir(parents=True, exist_ok=True)

        print("\n" + "=" * 60)
        print(f"  {method}")
        print("=" * 60)
        if args.replot_only:
            model = _load_checkpoint(method, log_dir, cfg, system, device)
        else:
            print(f"\n=== training {method} ===")
            model, _ = train(method, system, cfg,
                             log_dir=str(log_dir), device=device,
                             verbose=not args.quiet)

        report = three_axis_report(model, system, cfg, device=device)
        scalars = {k: report[k]
                   for k in ("in_mse", "oos_mse", "long_mse", "ham_drift")}
        if method == "Structured" and hasattr(model, "params_dict"):
            scalars["params"] = model.params_dict()

        metrics[method] = scalars
        print(f"  in_mse={scalars['in_mse']:.4e}  "
              f"oos_mse={scalars['oos_mse']:.4e}  "
              f"long_mse={scalars['long_mse']:.4e}  "
              f"ham_drift={scalars['ham_drift']:.4e}")

    out = root / "metrics.json"
    with open(out, "w") as f:
        json.dump(metrics, f, indent=2,
                  default=lambda o: float(o) if isinstance(o, np.floating)
                  else o)
    print(f"\n[benchmark] metrics → {out}")

    print("\nHeadline table:")
    print(f"  {'method':<14}  {'in':>10}  {'oos':>10}  "
          f"{'long':>10}  {'H_drift':>10}")
    print("-" * 62)
    for m in args.methods:
        s = metrics[m]
        hd = s["ham_drift"]
        hd_s = f"{hd:.3e}" if isinstance(hd, float) and np.isfinite(hd) else str(hd)
        print(f"  {m:<14}  {s['in_mse']:>10.3e}  {s['oos_mse']:>10.3e}  "
              f"{s['long_mse']:>10.3e}  {hd_s:>10}")


if __name__ == "__main__":
    main()
