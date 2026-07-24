#!/usr/bin/env python3
"""Faithful stochastic mirror of ``scripts/run_deterministic_benchmark.py``.

This is the "literally just deterministic -> stochastic" experiment: the *same*
Lotka-Volterra benchmark table as the original deterministic study (methods x
{in_mse, oos_mse, long_mse, ham_drift}), except every neural method is now a
Neural SDE (drift + diffusion) trained against a *true* stochastic process, and
every trajectory metric is computed on the Monte-Carlo **mean path** of the
learned SDE. It answers one question and reports a verdict on it automatically:

    Does the deterministic MPINODE advantage (the physics residual + MIC
    multiple-shooting winning the OOS / long-horizon / conservation tradeoff)
    survive the transition to a stochastic model?

Two run modes, identical machinery, differing only in budget and framing:

  --mode positive   Library-default epochs (3000) x 3 seeds. The compute-heavy
                    run whose purpose is to *reproduce the ordering* under noise.
                    If MPINODE still leads with separation beyond seed spread,
                    the headline is "the deterministic advantage survives
                    stochasticity" -- the most faithful possible extension.

  --mode reframed   A fixed *reachable* budget (default 400 epochs) x 3 seeds.
                    Reports whatever ordering actually emerges, with error bars,
                    and states plainly whether the advantage is separated at that
                    budget. An honest "does it survive at budget X?" result with
                    the same experimental skeleton -- exactly the question a
                    deterministic->stochastic change is supposed to ask.

The 4 neural methods (NN/PINN/MIC/MPINODE) are evaluated identically via
``evaluate_sde`` against the true-SDE MC mean. ``Structured`` is torch-only and
deterministic; it is included as the known-form *oracle reference* row
(evaluated deterministically, sigma_rel = NaN) exactly as in the original table.

Requires both stacks: ``pip install -e ".[sde]"``.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from mpinode_core import Config, LotkaVolterra  # noqa: E402
from mpinode import three_axis_report, train  # noqa: E402

try:
    from mpinode_sde import (  # noqa: E402
        METHODS_SDE,
        LotkaVolterraJax,
        evaluate_sde,
        train_sde,
    )
except ImportError as exc:  # pragma: no cover - dependency guard
    raise SystemExit(
        "the SDE pipeline needs the 'sde' extra: pip install -e \".[sde]\"\n"
        f"(import failed: {exc})")

# The four original-benchmark axes, plus the diffusion-recovery diagnostic
# (secondary here -- it is the headline of run_full_experiment_grid.py, not of the mirror).
_AXES = ("in_mse", "oos_mse", "long_mse", "ham_drift")
_DIAG = ("sigma_rel",)
_KEYS = _AXES + _DIAG

# The neural methods that genuinely transition deterministic -> stochastic;
# these are the rows the ordering verdict ranks.  Structured is an oracle.
_NEURAL = tuple(METHODS_SDE)                     # NN, PINN, MIC, MPINODE

_MODE_DEFAULTS = {
    # mode      -> (epochs override or None = library default, seeds)
    "positive": (None, (42, 43, 44)),
    "reframed": (400, (42, 43, 44)),
}


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--mode", choices=list(_MODE_DEFAULTS), default="reframed",
                   help="positive (library epochs, reproduce ordering) or "
                        "reframed (reachable budget, report what survives)")
    p.add_argument("--epochs", type=int, default=None,
                   help="override epochs for every method (default: mode's)")
    p.add_argument("--seeds", type=int, nargs="+", default=None,
                   help="override the mode's seed list")
    p.add_argument("--noise", type=str, default="multiplicative",
                   choices=["none", "additive", "multiplicative"],
                   help="true data-generating noise (default: multiplicative)")
    p.add_argument("--sigma", type=float, default=None,
                   help="true diffusion magnitude (default: cfg.sde_true_sigma)")
    p.add_argument("--n-paths", type=int, default=None,
                   help="Monte-Carlo paths for evaluation (default: cfg)")
    p.add_argument("--methods", type=str, nargs="+", default=None,
                   choices=list(_NEURAL) + ["Structured"],
                   help="subset of methods to run (default: all neural + "
                        "Structured)")
    p.add_argument("--no-structured", action="store_true",
                   help="drop the deterministic Structured oracle reference row")
    p.add_argument("--device", type=str, default="auto",
                   choices=["auto", "cpu", "cuda", "mps"],
                   help="torch device for the Structured baseline (jax keeps "
                        "its own backend)")
    p.add_argument("--logs-dir", type=str, default=None,
                   help="root dir (default: runs/mirror_<mode>)")
    p.add_argument("--quiet", action="store_true",
                   help="suppress per-decile trainer progress output")
    return p


def _pick_device(arg: str) -> torch.device:
    if arg != "auto":
        return torch.device(arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _base_cfg(args, seed: int, epochs: int | None) -> Config:
    """Config for one seed: benchmark noise + optional uniform epoch budget."""
    ov: dict = {"seed": seed, "sde_true_noise": args.noise}
    if args.sigma is not None:
        ov["sde_true_sigma"] = args.sigma
    if args.n_paths is not None:
        ov["sde_n_paths"] = args.n_paths
    if epochs is not None:
        # one budget for every method so the comparison is fair (the reframed
        # mirror's whole point is "at a fixed reachable budget")
        ov["n_epochs"] = {m: epochs for m in
                          ("NN", "PINN", "MIC", "MPINODE", "Structured")}
    return replace(Config(), **ov)


def _train_eval_sde(method: str, cfg: Config, log_dir: Path,
                    verbose: bool, device: torch.device) -> dict:
    system = LotkaVolterraJax(cfg.alpha, cfg.beta, cfg.gamma, cfg.delta)
    field, _ = train_sde(method, system, cfg, log_dir=str(log_dir),
                         verbose=verbose, device=device)
    s = evaluate_sde(field, system, cfg, device=device)
    return {k: float(s[k]) for k in _KEYS}


def _train_eval_structured(cfg: Config, log_dir: Path, device: torch.device,
                           verbose: bool) -> dict:
    """Deterministic oracle reference: torch UDE with known LV form. No
    diffusion head, so sigma_rel is undefined (NaN) -- reported as a reference
    row, evaluated deterministically exactly as in run_deterministic_benchmark.py."""
    system = LotkaVolterra(cfg.alpha, cfg.beta, cfg.gamma, cfg.delta).to(device)
    model, _ = train("Structured", system, cfg, log_dir=str(log_dir),
                     device=device, verbose=verbose)
    r = three_axis_report(model, system, cfg, device=device)
    out = {k: float(r[k]) for k in _AXES}
    out["sigma_rel"] = float("nan")
    return out


def _agg(per_seed: list[dict]) -> dict:
    """mean / std / n over seeds, per metric, NaN-aware."""
    out: dict = {}
    for k in _KEYS:
        vals = [d[k] for d in per_seed
                if isinstance(d.get(k), float) and math.isfinite(d[k])]
        if vals:
            out[k] = {"mean": float(np.mean(vals)),
                      "std": float(np.std(vals, ddof=1)) if len(vals) > 1
                      else 0.0,
                      "n": len(vals)}
        else:
            out[k] = {"mean": float("nan"), "std": float("nan"), "n": 0}
    return out


def _fmt_pm(cell: dict) -> str:
    m, s = cell["mean"], cell["std"]
    if not math.isfinite(m):
        return f"{'nan':>18}"
    return f"{m:>9.3e}+-{s:<7.1e}"


def _print_table(agg: dict, methods: list[str]) -> None:
    print("\nFaithful stochastic benchmark (MC mean-path metrics; "
          "mean +- std over seeds):")
    head = f"  {'method':<12}"
    for k in _KEYS:
        head += f"  {k:>18}"
    print(head)
    print("-" * len(head))
    for m in methods:
        row = f"  {m:<12}"
        for k in _KEYS:
            row += f"  {_fmt_pm(agg[m][k])}"
        print(row)


def _ordering_verdict(agg: dict, neural: list[str]) -> str:
    """Rank the neural methods by OOS-MSE and state whether MPINODE's position
    is separated beyond seed spread -- the scientific payload of the mirror."""
    ranked = sorted(
        (m for m in neural
         if m in agg and math.isfinite(agg[m]["oos_mse"]["mean"])),
        key=lambda m: agg[m]["oos_mse"]["mean"])
    if not ranked:
        return "no finite OOS-MSE available -- cannot rank."

    order = "  >  ".join(
        f"{m}({agg[m]['oos_mse']['mean']:.3e})" for m in ranked)
    lines = [f"Ranking by OOS-MSE (best first):  {order}"]

    if "MPINODE" not in ranked:
        lines.append("MPINODE has no finite OOS-MSE -- advantage undetermined.")
        return "\n".join(lines)

    rank = ranked.index("MPINODE")
    mp = agg["MPINODE"]["oos_mse"]
    if rank == 0:
        # compare against the runner-up: is the lead beyond combined 1-sigma?
        runner = ranked[1] if len(ranked) > 1 else None
        if runner is None:
            lines.append("MPINODE is the only ranked method.")
        else:
            ru = agg[runner]["oos_mse"]
            gap = ru["mean"] - mp["mean"]
            spread = mp["std"] + ru["std"]
            if gap > spread:
                lines.append(
                    f"VERDICT: MPINODE leads {runner} by {gap:.3e} > combined "
                    f"seed spread {spread:.3e} -> the deterministic advantage "
                    f"SURVIVES stochasticity at this budget.")
            else:
                lines.append(
                    f"VERDICT: MPINODE leads {runner} by {gap:.3e} but within "
                    f"combined seed spread {spread:.3e} -> lead NOT separated "
                    f"at this budget (need more epochs/seeds to claim it).")
    else:
        best = ranked[0]
        lines.append(
            f"VERDICT: MPINODE ranks {rank + 1}/{len(ranked)} (behind {best}) "
            f"-> the deterministic advantage does NOT survive at this budget; "
            f"the ordering is budget-limited noise.")
    return "\n".join(lines)


def main() -> None:
    args = _build_parser().parse_args()
    epochs_default, seeds_default = _MODE_DEFAULTS[args.mode]
    epochs = args.epochs if args.epochs is not None else epochs_default
    seeds = tuple(args.seeds) if args.seeds is not None else seeds_default
    device = _pick_device(args.device)

    methods = list(_NEURAL) + ([] if args.no_structured else ["Structured"])
    if args.methods is not None:
        methods = [m for m in methods if m in args.methods]
    root = Path(args.logs_dir or f"runs/mirror_{args.mode}")
    root.mkdir(parents=True, exist_ok=True)

    print(f"[mirror] mode={args.mode}  epochs={epochs or 'library-default'}  "
          f"seeds={list(seeds)}  noise={args.noise}  "
          f"methods={methods}  torch-device={device}")

    # per_seed[method] = list of metric dicts, one per seed
    per_seed: dict[str, list[dict]] = {m: [] for m in methods}
    raw: dict = {}
    for seed in seeds:
        cfg = _base_cfg(args, seed, epochs)
        print("\n" + "#" * 60 + f"\n  seed {seed}\n" + "#" * 60)
        for m in methods:
            log_dir = root / f"seed{seed}" / m
            log_dir.mkdir(parents=True, exist_ok=True)
            print(f"\n=== [{args.mode}] seed {seed}  {m} ===")
            if m == "Structured":
                res = _train_eval_structured(cfg, log_dir, device,
                                             not args.quiet)
            else:
                res = _train_eval_sde(m, cfg, log_dir, not args.quiet, device)
            per_seed[m].append(res)
            raw[f"{m}/seed{seed}"] = res
            print(f"  in={res['in_mse']:.3e}  oos={res['oos_mse']:.3e}  "
                  f"long={res['long_mse']:.3e}  H={res['ham_drift']:.3e}  "
                  f"sigma_rel={res['sigma_rel']:.3e}")

    agg = {m: _agg(per_seed[m]) for m in methods}
    verdict = _ordering_verdict(agg, list(_NEURAL))

    out = {"mode": args.mode, "epochs": epochs, "seeds": list(seeds),
           "noise": args.noise, "methods": methods,
           "aggregate": agg, "per_seed": raw, "verdict": verdict}
    mpath = root / "mirror_metrics.json"
    with open(mpath, "w") as f:
        json.dump(out, f, indent=2)

    _print_table(agg, methods)
    print("\n" + "=" * 60)
    print(verdict)
    print("=" * 60)
    print(f"\n[mirror] metrics -> {mpath}")


if __name__ == "__main__":
    main()
