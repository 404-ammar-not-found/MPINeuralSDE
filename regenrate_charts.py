import json
import numpy as np
from pathlib import Path
import torch
from torchdiffeq import odeint

# ----------------------------------------------------------------------
# Utility: extract metrics
# ----------------------------------------------------------------------
def extract_metrics(log_dir):
    """Extract final metrics from training history"""
    hist_file = Path(log_dir) / "training_history.json"
    with open(hist_file) as f:
        hist = json.load(f)
    
    return {
        "total_loss": hist["total_loss"][-1],
        "data_loss": hist["data_loss"][-1],
        "physics_loss": hist["physics_loss"][-1],
        "val_mse": hist["val_mse"][-1],
    }


# ----------------------------------------------------------------------
# Evaluate out-of-sample ICs
# ----------------------------------------------------------------------
def evaluate_oos(model, lv_true, test_ic_oos, times, device):
    """Evaluate on out-of-sample initial conditions"""
    model.eval()
    with torch.no_grad():
        pred = odeint(
            model, test_ic_oos.to(device), times.to(device),
            rtol=1e-8, atol=1e-8, method="dopri5"
        )
        true = odeint(
            lv_true, test_ic_oos.to(device), times.to(device),
            rtol=1e-8, atol=1e-8, method="dopri5"
        )

    mse = ((pred - true) ** 2).mean().item()
    mae = torch.abs(pred - true).mean().item()

    return {
        "oos_mse": mse,
        "oos_mae": mae,
        "pred": pred.cpu().numpy(),
        "true": true.cpu().numpy(),
    }


# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
methods = ["LV_NN", "LV_PINN", "LV_MIC", "LV_PINN_MIC", "LV_Structured"]
results = {}

# Placeholder for missing objects — replace with your implementations
def load_model(path): raise NotImplementedError
lv_true = None
times = None
device = torch.device("cpu")

# ----------------------------------------------------------------------
# Extract training metrics
# ----------------------------------------------------------------------
for method in methods:
    results[method] = extract_metrics(f"./logs/{method}")
    print(f"{method}: {results[method]}")


# ----------------------------------------------------------------------
# OOS evaluation
# ----------------------------------------------------------------------
test_ic_oos = torch.tensor([
    [12.0, 12.0],
    [15.0, 15.0],
    [50.4, 8.7],
    [23.7, 47.8],
], dtype=torch.float32)

for method in methods:
    model = load_model(f"./logs/{method}/best_model.pth")
    metrics = evaluate_oos(model, lv_true, test_ic_oos, times, device)
    print(f"{method} OOS MSE: {metrics['oos_mse']:.6e}")
