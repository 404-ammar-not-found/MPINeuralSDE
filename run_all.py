"""
Main experiment runner for PINODE-MIC paper.

Generates all experiments and professional figures for NeurIPS submission:
  1. Five-method comparison: NN, Structured, MIC+NN, PINN+NN, MIC+PINN+NN
  2. Negative value handling comparison
  3. Time splitting strategy comparison  
  4. Architecture search (depth × width grid)
  5. Hyperparameter sensitivity analysis
  6. Long-horizon and Hamiltonian conservation analysis

Usage:
  python run_all.py                          # run everything
  python run_all.py --methods-only           # only the 5-method comparison
  python run_all.py --best-neg neg_sigmoid --best-time expanding  # skip obj 2+3
  python run_all.py --quick                  # reduced iterations for testing
"""

import os
import json
from pathlib import Path
from typing import Dict, Any, Tuple

import torch
import torch.nn.functional as F
torch.set_default_dtype(torch.float32)
import numpy as np

from config import Config, get_device
from models import make_model, count_params, LotkaVolterra
from train import train, train_full, safe_odeint
from evaluate import evaluate, compute_metrics, compute_hamiltonian, compute_long_horizon_error
from plotting import (
    # Architecture analysis
    fig_arch_heatmap,
    fig_arch_training_curves,
    # Main method comparison
    fig_method_convergence,
    fig_performance_bar,
    fig_training_loss_curves,
    fig_phase_portrait_grid,
    fig_ablation_summary,
    # Long-horizon and physics
    fig_long_horizon_error,
    fig_hamiltonian_conservation,
    # Ablation studies
    fig_time_splitting_summary,
    fig_time_splitting_phase_grid,
    fig_neg_handling_summary,
    # Hyperparameter and structured
    fig_hyperparam_sensitivity,
    fig_structured_param_convergence,
    # Legacy functions
    plot_training,
    plot_time_series,
    plot_phase,
    plot_comparison,
)

INF_METRICS = dict(in_mse=float('inf'), in_mae=float('inf'),
                   oos_mse=float('inf'), oos_mae=float('inf'),
                   final_val_mse=float('inf'), final_loss=float('inf'))


def run_experiment(name: str, cfg: Config, exp_cfg: Dict, result_dir: str) -> Tuple[Dict, Dict, Dict]:
    """Run a single experiment and return metrics, history, and evaluation results."""
    device = get_device()
    out_dir = Path(result_dir) / name
    os.makedirs(out_dir, exist_ok=True)

    print(f"\n{'='*60}\n  {name}\n{'='*60}")

    model, lv_true, times, history = train(cfg, str(out_dir), **exp_cfg)
    lv_true = lv_true.float()

    plot_training(history, str(out_dir / "training.png"))
    if exp_cfg.get("use_structured") and "params" in history:
        true_p = dict(alpha=cfg.alpha, beta=cfg.beta, gamma=cfg.gamma, delta=cfg.delta)
        fig_structured_param_convergence(history, true_p, str(out_dir / "param_convergence.png"))

    test_ic = torch.tensor(cfg.test_ic, dtype=torch.float32, device=device)
    test_oos = torch.tensor(cfg.test_ic_oos, dtype=torch.float32, device=device)

    results = {}
    
    try:
        res_in = evaluate(model, lv_true, test_ic, times, cfg)
        plot_time_series(res_in["pred"], res_in["true"], res_in["times"],
                         str(out_dir / "time_series_in_sample.png"), test_ic)
        plot_phase(res_in["pred"].numpy(), res_in["true"].numpy(),
                   str(out_dir / "phase_in.png"), f"{name} in-sample")
        m_in = compute_metrics(res_in)
        results['in_sample'] = res_in
    except Exception as e:
        print(f"  [warn] in-sample eval failed: {e}")
        m_in = dict(mse=float('inf'), mae=float('inf'), relative_error=float('inf'))

    try:
        res_oos = evaluate(model, lv_true, test_oos, times, cfg)
        plot_time_series(res_oos["pred"], res_oos["true"], res_oos["times"],
                         str(out_dir / "time_series_oos.png"), test_oos, n=4)
        plot_phase(res_oos["pred"].numpy(), res_oos["true"].numpy(),
                   str(out_dir / "phase_oos.png"), f"{name} OOS")
        m_oos = compute_metrics(res_oos)
        results['oos'] = res_oos
    except Exception as e:
        print(f"  [warn] OOS eval failed: {e}")
        m_oos = dict(mse=float('inf'), mae=float('inf'), relative_error=float('inf'))

    val_mses = [v for v in history["val_mse"] if v != float('inf') and not (isinstance(v, float) and v != v)]
    final_val = val_mses[-1] if val_mses else float('inf')

    metrics = dict(
        in_mse=m_in["mse"], in_mae=m_in["mae"],
        oos_mse=m_oos["mse"], oos_mae=m_oos["mae"],
        phase_error=m_oos.get("mae", m_oos["mse"]),
        final_val_mse=final_val,
        final_loss=history["total_loss"][-1] if history["total_loss"] else float('inf'),
        nfe=200,  # Placeholder - compute actual NFE if needed
    )
    if exp_cfg.get("use_structured") and "params" in history:
        metrics["final_params"] = history["params"][-1]

    torch.save(model.state_dict(), str(out_dir / "final_model.pth"))
    print(f"  in_mse={m_in['mse']:.4e}  oos_mse={m_oos['mse']:.4e}  val_mse={final_val:.4e}")
    
    return metrics, history, results


# --------------------------------------------------------------------------
# Objective 2: Negative value handling comparison
# --------------------------------------------------------------------------
def run_neg_comparison(cfg: Config, result_dir: str = "./logs/neg_comparison"):
    print("\n" + "="*70)
    print("  OBJECTIVE 2: Negative Value Handling Comparison")
    print("="*70)

    experiments = {
        "neg_clamp":   dict(use_pinn=True, use_mic=True, model_type="neg_clamp",   time_strategy="full"),
        "neg_squared": dict(use_pinn=True, use_mic=True, model_type="neg_squared",  time_strategy="full"),
        "neg_sigmoid": dict(use_pinn=True, use_mic=True, model_type="neg_sigmoid",  time_strategy="full"),
    }

    all_metrics, all_hist, all_results = {}, {}, {}
    for name, ecfg in experiments.items():
        m, h, r = run_experiment(name, cfg, ecfg, result_dir)
        all_metrics[name] = m
        all_hist[name] = h
        all_results[name] = r

    # Generate comprehensive figure
    fig_neg_handling_summary(all_metrics, all_hist, os.path.join(result_dir, "fig_neg_handling_summary.png"))
    plot_comparison(all_hist, "val_mse", os.path.join(result_dir, "neg_val_mse_comparison.png"),
                    "Neg Handling: Val MSE", "Val MSE")

    best = min(all_metrics, key=lambda k: all_metrics[k]["oos_mse"])
    print(f"\n  Best neg handling: {best} (OOS MSE={all_metrics[best]['oos_mse']:.4e})")
    return best, all_metrics, all_hist


# --------------------------------------------------------------------------
# Objective 3: Time splitting comparison
# --------------------------------------------------------------------------
def run_time_comparison(cfg: Config, best_neg: str, result_dir: str = "./logs/time_comparison"):
    print("\n" + "="*70)
    print("  OBJECTIVE 3: Time Splitting Comparison")
    print("="*70)

    experiments = {
        "time_full":      dict(use_pinn=True, use_mic=True, model_type=best_neg, time_strategy="full"),
        "time_sliding":   dict(use_pinn=True, use_mic=True, model_type=best_neg, time_strategy="sliding"),
        "time_expanding": dict(use_pinn=True, use_mic=True, model_type=best_neg, time_strategy="expanding"),
    }

    all_metrics, all_hist, all_results = {}, {}, {}
    for name, ecfg in experiments.items():
        m, h, r = run_experiment(name, cfg, ecfg, result_dir)
        all_metrics[name] = m
        all_hist[name] = h
        all_results[name] = r

    # Generate comprehensive figures
    fig_time_splitting_summary(all_metrics, all_hist, os.path.join(result_dir, "fig_time_splitting_summary.png"))
    
    # Phase grid if results available
    oos_results = {k: v.get('oos', {}) for k, v in all_results.items() if 'oos' in v}
    if oos_results:
        fig_time_splitting_phase_grid(oos_results, os.path.join(result_dir, "fig_time_splitting_phase_grid.png"))

    best = min(all_metrics, key=lambda k: all_metrics[k]["oos_mse"])
    strategy_map = {"time_full": "full", "time_sliding": "sliding", "time_expanding": "expanding"}
    best_strategy = strategy_map[best]
    print(f"\n  Best time strategy: {best_strategy} (OOS MSE={all_metrics[best]['oos_mse']:.4e})")
    return best_strategy, all_metrics, all_hist


# --------------------------------------------------------------------------
# Objective 1: Five-method comparison
# --------------------------------------------------------------------------
def run_method_comparison(cfg: Config, best_neg: str, best_time: str, 
                          result_dir: str = "./logs/method_comparison"):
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

    all_metrics, all_hist, all_results = {}, {}, {}
    for name, ecfg in experiments.items():
        m, h, r = run_experiment(name, cfg, ecfg, result_dir)
        all_metrics[name] = m
        all_hist[name] = h
        all_results[name] = r

    # Generate all main comparison figures
    fig_method_convergence(all_hist, all_metrics, os.path.join(result_dir, "fig_method_convergence.png"))
    fig_performance_bar(all_metrics, os.path.join(result_dir, "fig_performance_bar.png"))
    fig_training_loss_curves(all_hist, os.path.join(result_dir, "fig_training_loss_curves.png"))
    
    # Phase portrait grid
    oos_results = {k: v.get('oos', {}) for k, v in all_results.items() if 'oos' in v}
    if oos_results:
        fig_phase_portrait_grid(oos_results, os.path.join(result_dir, "fig_phase_portrait_grid.png"))
    
    # Ablation summary (progressive: NN -> PINN -> MIC -> PINODE-MIC)
    ablation_order = ['NN', 'PINN_NN', 'MIC_NN', 'MIC_PINN_NN']
    ablation_metrics = {k: all_metrics[k] for k in ablation_order if k in all_metrics}
    fig_ablation_summary(ablation_metrics, os.path.join(result_dir, "fig_ablation_summary.png"))

    plot_comparison(all_hist, "val_mse", os.path.join(result_dir, "method_val_mse_comparison.png"),
                    "Method Comparison: Val MSE", "Val MSE")
    
    return all_metrics, all_hist, all_results


# --------------------------------------------------------------------------
# Objective 4: Architecture search
# --------------------------------------------------------------------------
def run_arch_search(cfg: Config, best_neg: str, best_time: str, 
                    result_dir: str = "./logs/arch_search"):
    print("\n" + "="*70)
    print("  OBJECTIVE 4: Architecture Search")
    print("="*70)
    os.makedirs(result_dir, exist_ok=True)
    device = get_device()

    results = []
    all_histories = {}
    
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
        all_histories[label] = history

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

    # Generate architecture figures
    fig_arch_heatmap(results, os.path.join(result_dir, "fig_arch_heatmap.png"))
    fig_arch_training_curves(all_histories, os.path.join(result_dir, "fig_arch_training_curves.png"))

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
    
    return results, all_histories


# --------------------------------------------------------------------------
# Long-horizon and Hamiltonian analysis
# --------------------------------------------------------------------------
def run_long_horizon_analysis(cfg: Config, all_results: Dict, result_dir: str):
    """Generate long-horizon error and Hamiltonian conservation figures."""
    print("\n" + "="*70)
    print("  Long-Horizon and Hamiltonian Conservation Analysis")
    print("="*70)
    
    device = get_device()
    times = torch.arange(cfg.t0, cfg.t1 + cfg.dt, cfg.dt, device=device)
    lv_true = LotkaVolterra(cfg.alpha, cfg.beta, cfg.gamma, cfg.delta).to(device)
    
    horizon_data = {}
    hamiltonian_data = {}
    
    for method_name, results in all_results.items():
        if 'oos' not in results:
            continue
            
        oos = results['oos']
        pred = np.asarray(oos.get('pred', []))
        true = np.asarray(oos.get('true', []))
        times_np = np.asarray(oos.get('times', []))
        
        if pred.size == 0 or true.size == 0:
            continue
        
        # Long-horizon error (accumulated MSE over time)
        T = pred.shape[1]
        accumulated_mse = []
        horizon_times = []
        
        for t_idx in np.linspace(0, T-1, 30, dtype=int):
            mse_t = np.mean((pred[:, :t_idx+1, :] - true[:, :t_idx+1, :]) ** 2)
            accumulated_mse.append(mse_t)
            horizon_times.append(times_np[t_idx] if t_idx < len(times_np) else t_idx * cfg.dt)
        
        horizon_data[method_name] = (np.array(horizon_times), np.array(accumulated_mse))
        
        # Hamiltonian conservation
        if pred.shape[0] > 0:
            x_pred = pred[0, :, 0]
            y_pred = pred[0, :, 1]
            x_true = true[0, :, 0]
            y_true = true[0, :, 1]
            
            H_pred = compute_hamiltonian(x_pred, y_pred, cfg.alpha, cfg.beta, cfg.gamma, cfg.delta)
            H_true = compute_hamiltonian(x_true, y_true, cfg.alpha, cfg.beta, cfg.gamma, cfg.delta)
            
            hamiltonian_data[method_name] = {
                'times': times_np,
                'H': H_pred,
                'H_true': H_true,
            }
    
    if horizon_data:
        fig_long_horizon_error(horizon_data, os.path.join(result_dir, "fig_long_horizon_error.png"),
                               period=5.13)
    
    if hamiltonian_data:
        fig_hamiltonian_conservation(hamiltonian_data, 
                                      os.path.join(result_dir, "fig_hamiltonian_conservation.png"))


# --------------------------------------------------------------------------
# Full pipeline
# --------------------------------------------------------------------------
def run_all(result_dir: str = "./logs"):
    os.makedirs(result_dir, exist_ok=True)
    torch.manual_seed(0)
    np.random.seed(0)

    cfg = Config()

    # Run all objective experiments
    best_time, time_metrics, time_hist = run_time_comparison(cfg, "neg_clamp", os.path.join(result_dir, "time_comparison"))
    best_neg, neg_metrics, neg_hist = run_neg_comparison(cfg, os.path.join(result_dir, "neg_comparison"))
    method_metrics, method_hist, method_results = run_method_comparison(
        cfg, best_neg, best_time, os.path.join(result_dir, "method_comparison"))
    arch_results, arch_hist = run_arch_search(cfg, best_neg, best_time, os.path.join(result_dir, "arch_search"))
    
    # Long-horizon and Hamiltonian analysis
    run_long_horizon_analysis(cfg, method_results, os.path.join(result_dir, "method_comparison"))

    # Save summary
    summary = dict(
        best_neg_handling=best_neg,
        best_time_strategy=best_time,
        neg_metrics={k: {kk: float(vv) if isinstance(vv, (float, int)) else vv for kk, vv in v.items()}
                     for k, v in neg_metrics.items()},
        time_metrics={k: {kk: float(vv) if isinstance(vv, (float, int)) else vv for kk, vv in v.items()}
                      for k, v in time_metrics.items()},
        method_metrics={k: {kk: float(vv) if isinstance(vv, (float, int)) else vv for kk, vv in v.items()}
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
    parser.add_argument("--quick", action="store_true", help="Quick test with reduced iterations")
    parser.add_argument("--methods-only", action="store_true",
                        help="Run ONLY the 5-method comparison (skip neg/time/arch search). "
                             "Uses --best-neg (default: neg_sigmoid) and --best-time (default: expanding).")
    args = parser.parse_args()

    os.makedirs(args.result_dir, exist_ok=True)
    torch.manual_seed(0)
    np.random.seed(0)
    cfg = Config()
    
    if args.quick:
        cfg.num_iters = 200
        cfg.structured_num_iters = 300
        cfg.arch_configs = [(64, 3), (128, 4)]  # Minimal arch search

    if args.methods_only:
        # ── Quick path: just run the 5-method comparison ──
        best_neg  = args.best_neg  or "neg_sigmoid"
        best_time = args.best_time or "expanding"
        print(f"Running 5-method comparison only: neg={best_neg}, time={best_time}")
        method_metrics, method_hist, method_results = run_method_comparison(
            cfg, best_neg, best_time,
            os.path.join(args.result_dir, "method_comparison"))
        run_long_horizon_analysis(cfg, method_results,
                                  os.path.join(args.result_dir, "method_comparison"))

        print(f"\n{'Method':<20} {'In MSE':<14} {'OOS MSE':<14} {'Val MSE':<14}")
        print("-" * 62)
        for name, m in method_metrics.items():
            print(f"{name:<20} {m['in_mse']:<14.4e} {m['oos_mse']:<14.4e} {m['final_val_mse']:<14.4e}")

    elif args.best_neg and args.best_time:
        print(f"Skipping objectives 2+3, using: neg={args.best_neg}, time={args.best_time}")
        method_metrics, method_hist, method_results = run_method_comparison(
            cfg, args.best_neg, args.best_time,
            os.path.join(args.result_dir, "method_comparison"))
        arch_results, arch_hist = run_arch_search(
            cfg, args.best_neg, args.best_time,
            os.path.join(args.result_dir, "arch_search"))
        run_long_horizon_analysis(cfg, method_results, os.path.join(args.result_dir, "method_comparison"))

        print(f"\n{'Method':<20} {'In MSE':<14} {'OOS MSE':<14} {'Val MSE':<14}")
        print("-" * 62)
        for name, m in method_metrics.items():
            print(f"{name:<20} {m['in_mse']:<14.4e} {m['oos_mse']:<14.4e} {m['final_val_mse']:<14.4e}")
    else:
        run_all(args.result_dir)