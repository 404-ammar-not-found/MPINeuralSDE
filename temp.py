"""
Run remaining experiments (Objectives 1 + 4) with pre-selected winners:
  - Negative handling: neg_sigmoid
  - Time strategy: expanding
"""
import os
import torch
import numpy as np

from config import Config
from run_all import run_method_comparison, run_arch_search

if __name__ == "__main__":
    result_dir = "./logs"
    os.makedirs(result_dir, exist_ok=True)
    torch.manual_seed(0)
    np.random.seed(0)

    cfg = Config()
    best_neg = "neg_sigmoid"
    best_time = "expanding"

    print(f"Using: neg={best_neg}, time={best_time}\n")

    # Objective 1: Five-method comparison
    method_metrics = run_method_comparison(
        cfg, best_neg, best_time,
        os.path.join(result_dir, "method_comparison"),
    )

    # Print summary
    print(f"\n{'='*70}")
    print(f"{'Method':<20} {'In MSE':<14} {'OOS MSE':<14} {'Val MSE':<14}")
    print("-" * 62)
    for name, m in method_metrics.items():
        print(f"{name:<20} {m['in_mse']:<14.4e} {m['oos_mse']:<14.4e} {m['final_val_mse']:<14.4e}")
    print("=" * 70)