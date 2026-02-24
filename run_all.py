"""
Main experiment runner.

Objectives:
  1. Compare 5 methods: NN, Structured, MIC+NN, PINN+NN, MIC+PINN+NN
  2. Compare 3 negative-value handling methods for MIC+PINN+NN
  3. Compare 3 time-splitting strategies for MIC+PINN+NN
  4. Architecture search (layers x width) for overparameterization analysis

Best neg-handling + time-splitting from (2)+(3) are used consistently for all 5 methods in (1).
"""

import os
import json
from pathlib import Path

import torch
import torch.nn.functional as F
import numpy as np

from config import Config, get_device
from models import make_model, count_params
from train import train, train_full
from evaluate import evaluate, compute_metrics
from plotting import (
    plot_training, plot_time_series, plot_phase, plot_param_convergence,
    plot_comparison, plot_arch_comparison,
)

INF_METRICS = dict(in_mse=float('inf'), in_mae=float('inf'),
                   oos_mse=float('inf'), oos_mae=float('inf'),
                   final_val_mse=float('inf'), final_loss=float('inf'))


def run_experiment(name, cfg, exp_cfg, result_dir):
    device = get_device()
    out_dir = Path(result_dir) / name
    os.makedirs(out_dir, exist_ok=True)

    print(f"\n{'='*60}\n  {name}\n{'='*60}")

    model, lv_true, times, history = train(cfg, str(out_dir), **exp_cfg)

    plot_training(history, str(out_dir / "training.png"))
    if exp_cfg.get("use_structured") and "params" in history:
        true_p = dict(alpha=cfg.alpha, beta=cfg.beta, gamma=cfg.gamma, delta=cfg.delta)
        plot_param_convergence(history, str(out_dir / "param_convergence.png"), true_p)

    test_ic = torch.tensor(cfg.test_ic, dtype=torch.float32, device=device)
    test_oos = torch.tensor(cfg.test_ic_oos, dtype=torch.float32, device=device)

    try:
        res_in = evaluate(model, lv_true, test_ic, times, cfg)
        plot_time_series(res_in["pred"], res_in["true"], res_in["times"],
                         str(out_dir / "timeseries_in.png"), test_ic)
        plot_phase(res_in["pred"].numpy(), res_in["true"].numpy(),
                   str(out_dir / "phase_in.png"), f"{name} in-sample")
        m_in = compute_metrics(res_in)
    except Exception as e:
        print(f"  [warn] in-sample eval failed: {e}")
        m_in = dict(mse=float('inf'), mae=float('inf'), relative_error=float('inf'))

    try:
        res_oos = evaluate(model, lv_true, test_oos, times, cfg)
        plot_time_series(res_oos["pred"], res_oos["true"], res_oos["times"],
                         str(out_dir / "timeseries_oos.png"), test_oos, n=4)
        plot_phase(res_oos["pred"].numpy(), res_oos["true"].numpy(),
                   str(out_dir / "phase_oos.png"), f"{name} OOS")
        m_oos = compute_metrics(res_oos)
    except Exception as e:
        print(f"  [warn] OOS eval failed: {e}")
        m_oos = dict(mse=float('inf'), mae=float('inf'), relative_error=float('inf'))

    val_mses = [v for v in history["val_mse"] if v != float('inf') and not (isinstance(v, float) and v != v)]
    final_val = val_mses[-1] if val_mses else float('inf')

    metrics = dict(
        in_mse=m_in["mse"], in_mae=m_in["mae"],
        oos_mse=m_oos["mse"], oos_mae=m_oos["mae"],
        final_val_mse=final_val,
        final_loss=history["total_loss"][-1],
    )
    if exp_cfg.get("use_structured") and "params" in history:
        metrics["final_params"] = history["params"][-1]

    torch.save(model.state_dict(), str(out_dir / "final_model.pth"))
    print(f"  in_mse={m_in['mse']:.4e}  oos_mse={m_oos['mse']:.4e}  val_mse={final_val:.4e}")
    return metrics, history


# --------------------------------------------------------------------------
# Objective 2: Negative value handling comparison
# --------------------------------------------------------------------------
def run_neg_comparison(cfg, result_dir="./logs/neg_comparison"):
    print("\n" + "="*70)
    print("  OBJECTIVE 2: Negative Value Handling Comparison")
    print("="*70)

    experiments = {
        "neg_clamp":   dict(use_pinn=True, use_mic=True, model_type="neg_clamp",   time_strategy="full"),
        "neg_squared": dict(use_pinn=True, use_mic=True, model_type="neg_squared",  time_strategy="full"),
        "neg_sigmoid": dict(use_pinn=True, use_mic=True, model_type="neg_sigmoid",  time_strategy="full"),
    }

    all_metrics, all_hist = {}, {}
    for name, ecfg in experiments.items():
        m, h = run_experiment(name, cfg, ecfg, result_dir)
        all_metrics[name] = m
        all_hist[name] = h

    plot_comparison(all_hist, "val_mse", os.path.join(result_dir, "neg_val_mse_comparison.png"),
                    "Neg Handling: Val MSE", "Val MSE")

    best = min(all_metrics, key=lambda k: all_metrics[k]["oos_mse"])
    print(f"\n  Best neg handling: {best} (OOS MSE={all_metrics[best]['oos_mse']:.4e})")
    return best, all_metrics


# --------------------------------------------------------------------------
# Objective 3: Time splitting comparison
# --------------------------------------------------------------------------
def run_time_comparison(cfg, best_neg, result_dir="./logs/time_comparison"):
    print("\n" + "="*70)
    print("  OBJECTIVE 3: Time Splitting Comparison")
    print("="*70)

    experiments = {
        "time_full":      dict(use_pinn=True, use_mic=True, model_type=best_neg, time_strategy="full"),
        "time_sliding":   dict(use_pinn=True, use_mic=True, model_type=best_neg, time_strategy="sliding"),
        "time_expanding": dict(use_pinn=True, use_mic=True, model_type=best_neg, time_strategy="expanding"),
    }

    all_metrics, all_hist = {}, {}
    for name, ecfg in experiments.items():
        m, h = run_experiment(name, cfg, ecfg, result_dir)
        all_metrics[name] = m
        all_hist[name] = h

    plot_comparison(all_hist, "val_mse", os.path.join(result_dir, "time_val_mse_comparison.png"),
                    "Time Strategy: Val MSE", "Val MSE")

    best = min(all_metrics, key=lambda k: all_metrics[k]["oos_mse"])
    strategy_map = {"time_full": "full", "time_sliding": "sliding", "time_expanding": "expanding"}
    best_strategy = strategy_map[best]
    print(f"\n  Best time strategy: {best_strategy} (OOS MSE={all_metrics[best]['oos_mse']:.4e})")
    return best_strategy, all_metrics


# --------------------------------------------------------------------------
# Objective 1: Five-method comparison (using best neg + time from 2+3)
# --------------------------------------------------------------------------
def run_method_comparison(cfg, best_neg, best_time, result_dir="./logs/method_comparison"):
    print("\n" + "="*70)
    print("  OBJECTIVE 1: Five-Method Comparison")
    print(f"  Using: neg={best_neg}, time={best_time}")
    print("="*70)

    experiments = {
        "NN":          dict(use_pinn=False, use_mic=False, model_type="mlp",      time_strategy=best_time),
        "Structured":  dict(use_structured=True, use_pinn=False, use_mic=False,   model_type="structured", time_strategy=best_time),
        "MIC_NN":      dict(use_pinn=False, use_mic=True,  model_type=best_neg,   time_strategy=best_time),
        "PINN_NN":     dict(use_pinn=True,  use_mic=False, model_type=best_neg,   time_strategy=best_time),
        "MIC_PINN_NN": dict(use_pinn=True,  use_mic=True,  model_type=best_neg,   time_strategy=best_time),
    }

    all_metrics, all_hist = {}, {}
    for name, ecfg in experiments.items():
        m, h = run_experiment(name, cfg, ecfg, result_dir)
        all_metrics[name] = m
        all_hist[name] = h

    plot_comparison(all_hist, "val_mse", os.path.join(result_dir, "method_val_mse_comparison.png"),
                    "Method Comparison: Val MSE", "Val MSE")
    return all_metrics


# --------------------------------------------------------------------------
# Objective 4: Architecture search
# --------------------------------------------------------------------------
def run_arch_search(cfg, best_neg, best_time, result_dir="./logs/arch_search"):
    print("\n" + "="*70)
    print("  OBJECTIVE 4: Architecture Search")
    print("="*70)
    os.makedirs(result_dir, exist_ok=True)
    device = get_device()

    results = []
    for hidden, layers in cfg.arch_configs:
        label = f"h{hidden}_l{layers}"
        print(f"\n--- {label} ---")
        cfg_copy = Config()
        cfg_copy.hidden_dim = hidden
        cfg_copy.num_layers = layers

        out_dir = os.path.join(result_dir, label)
        model, lv_true, times, history = train(
            cfg_copy, out_dir,
            use_pinn=True, use_mic=True,
            model_type=best_neg, time_strategy=best_time,
        )
        plot_training(history, os.path.join(out_dir, "training.png"))

        n_p = count_params(model)
        val_mses = [v for v in history["val_mse"] if v != float('inf') and not (isinstance(v, float) and v != v)]
        final_val = val_mses[-1] if val_mses else float('inf')

        try:
            test_ic = torch.tensor(cfg.test_ic, dtype=torch.float32, device=device)
            res = evaluate(model, lv_true, test_ic, times, cfg_copy)
            m = compute_metrics(res)
            in_mse = m["mse"]
        except Exception:
            in_mse = float('inf')

        results.append(dict(
            label=label, hidden=hidden, layers=layers,
            n_params=n_p, val_mse=final_val, in_mse=in_mse,
        ))
        print(f"  params={n_p}  val_mse={final_val:.4e}  in_mse={in_mse:.4e}")

    plot_arch_comparison(results, os.path.join(result_dir, "arch_comparison.png"))

    import csv
    csv_path = os.path.join(result_dir, "arch_results.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=results[0].keys())
        w.writeheader()
        w.writerows(results)

    valid = [r for r in results if r["val_mse"] != float('inf')]
    if valid:
        best = min(valid, key=lambda r: r["val_mse"])
        print(f"\n  Best arch: {best['label']} (val_mse={best['val_mse']:.4e}, params={best['n_params']})")
    return results


# --------------------------------------------------------------------------
# Full pipeline
# --------------------------------------------------------------------------
def run_all(result_dir="./logs"):
    os.makedirs(result_dir, exist_ok=True)
    torch.manual_seed(0)
    np.random.seed(0)

    cfg = Config()

    best_neg, neg_metrics = run_neg_comparison(cfg, os.path.join(result_dir, "neg_comparison"))
    best_time, time_metrics = run_time_comparison(cfg, best_neg, os.path.join(result_dir, "time_comparison"))
    method_metrics = run_method_comparison(cfg, best_neg, best_time, os.path.join(result_dir, "method_comparison"))
    arch_results = run_arch_search(cfg, best_neg, best_time, os.path.join(result_dir, "arch_search"))

    summary = dict(
        best_neg_handling=best_neg,
        best_time_strategy=best_time,
        neg_metrics={k: {kk: float(vv) if isinstance(vv, float) else vv for kk, vv in v.items()}
                     for k, v in neg_metrics.items()},
        time_metrics={k: {kk: float(vv) if isinstance(vv, float) else vv for kk, vv in v.items()}
                      for k, v in time_metrics.items()},
        method_metrics={k: {kk: float(vv) if isinstance(vv, float) else vv for kk, vv in v.items()}
                        for k, v in method_metrics.items()},
        arch_results=arch_results,
    )

    summary_path = os.path.join(result_dir, "full_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print(f"\n{'='*70}")
    print(f"  DONE. Best: neg={best_neg}, time={best_time}")
    print(f"  Summary: {summary_path}")
    print(f"{'='*70}")

    print(f"\n{'Method':<20} {'In MSE':<14} {'OOS MSE':<14} {'Val MSE':<14}")
    print("-" * 62)
    for name, m in method_metrics.items():
        print(f"{name:<20} {m['in_mse']:<14.4e} {m['oos_mse']:<14.4e} {m['final_val_mse']:<14.4e}")

    return summary


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dir", default="./logs")
    parser.add_argument("--best-neg", default=None, help="Skip neg comparison, use this winner")
    parser.add_argument("--best-time", default=None, help="Skip time comparison, use this winner")
    args = parser.parse_args()

    os.makedirs(args.result_dir, exist_ok=True)
    torch.manual_seed(0)
    np.random.seed(0)
    cfg = Config()

    if args.best_neg and args.best_time:
        print(f"Skipping objectives 2+3, using: neg={args.best_neg}, time={args.best_time}")
        method_metrics = run_method_comparison(
            cfg, args.best_neg, args.best_time,
            os.path.join(args.result_dir, "method_comparison"))
        arch_results = run_arch_search(
            cfg, args.best_neg, args.best_time,
            os.path.join(args.result_dir, "arch_search"))

        print(f"\n{'Method':<20} {'In MSE':<14} {'OOS MSE':<14} {'Val MSE':<14}")
        print("-" * 62)
        for name, m in method_metrics.items():
            print(f"{name:<20} {m['in_mse']:<14.4e} {m['oos_mse']:<14.4e} {m['final_val_mse']:<14.4e}")
    else:
        run_all(args.result_dir)
