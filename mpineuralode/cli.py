from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import torch

from .config import METHODS, Config
from .evaluate import evaluate_model, replot_results_from_logs
from .plot import apply_style, plot_all
from .plot.composites import (
    plot_ablation_summary,
    plot_arch_heatmap,
    plot_hyperparam_sensitivity,
    plot_neg_handling_summary,
    plot_time_splitting_summary,
)
from .plot.runner import run_from_logs
from .plot.style import WIDE_FIG_RC
from .train import (
    best_arch_from_search,
    expand_ablation_names,
    run_ablation_training,
    train_method,
)


def main():
    apply_style()

    ap = argparse.ArgumentParser(description="MPINeuralODE: train, evaluate, and plot")
    ap.add_argument(
        "--methods",
        nargs="+",
        default=list(METHODS),
        choices=list(METHODS),
    )
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--logs-dir", default="./logs")
    ap.add_argument("--plots-dir", default="./plots")
    ap.add_argument(
        "--replot-only",
        action="store_true",
        help="Skip training: reload checkpoints, re-evaluate, then write plots.",
    )
    ap.add_argument(
        "--ablations",
        nargs="+",
        default=None,
        choices=["arch", "time", "neg", "all"],
        metavar="NAME",
    )
    ap.add_argument("--only-ablations", action="store_true")
    args = ap.parse_args()

    if args.replot_only and args.ablations:
        raise SystemExit("Cannot combine --replot-only with --ablations.")

    cfg = Config()
    device = torch.device("cpu")
    print(f"Device: {device}\n")

    if args.ablations and not args.replot_only:
        print(f"Mode: --ablations {' '.join(args.ablations)}\n")
        run_ablation_training(
            list(args.ablations),
            cfg,
            args.logs_dir,
            args.plots_dir,
            device,
            args.only_ablations,
        )
        if args.only_ablations:
            return

        expanded = expand_ablation_names(list(args.ablations))
        if "arch" in expanded:
            picked = best_arch_from_search(args.logs_dir)
            if picked is not None:
                h, nl = picked
                cfg = replace(cfg, hidden=h, layers=nl)
                print(
                    f"[five main methods] Best arch from search → hidden={h}, layers={nl}\n"
                )

    if args.replot_only:
        print("Mode: --replot-only (no training)\n")
        results = replot_results_from_logs(tuple(args.methods), args.logs_dir, cfg, device)
    else:
        results = {}
        for method in args.methods:
            log_dir = os.path.join(args.logs_dir, method)
            print(f"{'=' * 60}\n  {method}\n{'=' * 60}")
            out = train_method(method, cfg, log_dir, device)
            ev = evaluate_model(out["model"], out["lv"], cfg, device)
            results[method] = dict(model=out["model"], history=out["history"], eval=ev)

    print(f"\n{'=' * 80}")
    print(f"{'Method':<14} {'in_mse':>10} {'oos_mse':>10} {'long_mse':>12} {'H drift':>10}")
    print(f"{'-' * 80}")
    for m in args.methods:
        if m not in results:
            continue
        e = results[m]["eval"]
        print(
            f"{m:<14} {e['in_mse']:>10.3e} {e['oos_mse']:>10.3e} "
            f"{e['long_mse']:>12.3e} {e['ham_drift']:>10.3e}"
        )
    print(f"{'=' * 80}")

    metrics = {
        m: {k: results[m]["eval"][k] for k in ["in_mse", "oos_mse", "long_mse", "ham_drift"]}
        for m in args.methods
        if m in results
    }
    Path(args.logs_dir).mkdir(parents=True, exist_ok=True)
    with open(os.path.join(args.logs_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    plot_all(results, args.plots_dir, cfg, logs_root=args.logs_dir, device=device)


def main_plot():
    """Standalone plot CLI (equivalent to old `python plot.py`)."""
    import matplotlib as mpl

    apply_style()

    ap = argparse.ArgumentParser(description="MPINeuralODE plotting")
    ap.add_argument("--logs-dir", default="./logs")
    ap.add_argument("--plots-dir", default="./plots")

    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--composites-only", action="store_true")
    mode.add_argument("--from-logs", nargs=2, metavar=("LOGS", "PLOTS"))

    ap.add_argument("--logs-ori", default=None)
    ap.add_argument("--methods", nargs="+", default=None)
    ap.add_argument("--write-metrics", action="store_true")

    args = ap.parse_args()

    if args.from_logs:
        run_from_logs(
            logs=args.from_logs[0],
            plots=args.from_logs[1],
            logs_ori=args.logs_ori,
            methods=tuple(args.methods) if args.methods else None,
            write_metrics=args.write_metrics,
        )
    else:
        os.makedirs(args.plots_dir, exist_ok=True)
        print("Generating composite manuscript figures …\n")
        with mpl.rc_context(WIDE_FIG_RC):
            plot_hyperparam_sensitivity(args.plots_dir, logs_dir=args.logs_dir)
        plot_ablation_summary(args.logs_dir, args.plots_dir)
        plot_arch_heatmap(args.logs_dir, args.plots_dir)
        plot_time_splitting_summary(args.logs_dir, args.plots_dir)
        plot_neg_handling_summary(args.logs_dir, args.plots_dir)
        print("\nDone. PNG figures written at savefig.dpi=300.")
