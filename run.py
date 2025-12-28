"""
Lotka-Volterra Neural ODE
- Flags: use_structured, use_pinn, use_mic (wire these into training behavior)
- Proper function signatures and consistent returns
- Plots: rolling-window loss, raw loss traces (data/physics/total), val MSE, LR, phase portraits (in-sample + OOS)
"""

import os
import math
import json
from pathlib import Path
from typing import Tuple

import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torchdiffeq import odeint

####################
## Helper / Config ##
####################
def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def ensure_clean_dir(path: Path):
    if path.exists():
        i = 1
        while (path.parent / f"{path.name}_run{i}").exists():
            i += 1
        new_path = path.parent / f"{path.name}_run{i}"
        path.rename(new_path)
        print(f"[info] Existing {path} renamed to {new_path}")
    path.mkdir(parents=True, exist_ok=True)

def smooth_curve(arr, window=15):
    arr = np.asarray(arr, dtype=float)
    if arr.size < window or window <= 1:
        return arr
    kernel = np.ones(window) / window
    return np.convolve(arr, kernel, mode='valid')

class LotkaVolterraArgs:
    # parameters
    alpha = 1.5
    beta  = 1.0
    gamma = 3.0
    delta = 1.0

    # time parameters
    t0 = 0.0
    # t1 = 10.0
    t1 = 30.0
    dt = 0.1

    # training
    num_iters = 3000
    batch_size = 64
    sampled_times = 20
    lr = 5e-3
    weight_decay = 1e-4
    physics_weight = 10.0
    l1_reg = 1e-5

    # model
    input_output_dim = 2
    hidden_dim = 128
    num_layers = 4
    use_cubic = False

    # solver options
    train_rtol = 1e-5
    train_atol = 1e-6
    eval_rtol = 1e-8
    eval_atol = 1e-8
    method = "dopri5"

args = LotkaVolterraArgs()

###########
## Models ##
###########
class LotkaVolterra(nn.Module): # Ground Truth vector field
    def __init__(self, alpha, beta, gamma, delta):
        super().__init__()
        self.alpha = alpha
        self.beta  = beta
        self.gamma = gamma
        self.delta = delta

    def forward(self, t, z):
        x, y = z[..., 0], z[..., 1]
        dxdt = self.alpha * x - self.beta * x * y
        dydt = self.delta * x * y - self.gamma * y
        return torch.stack([dxdt, dydt], dim=-1)

class ODEFuncMLP(nn.Module):
    def __init__(self, hidden_dim, num_layers, input_output_dim, use_cubic=False):
        super().__init__()
        self.use_cubic = use_cubic
        layers = [nn.Linear(input_output_dim, hidden_dim), nn.Tanh()]
        for _ in range(max(0, num_layers - 2)):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.Tanh()]
        layers += [nn.Linear(hidden_dim, input_output_dim)]
        self.net = nn.Sequential(*layers)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
            nn.init.constant_(m.bias, 0.0)

    # keep t first arg to match torchdiffeq calling convention (t, y)
    def forward(self, t, y):
        out = self.net(y)
        return out ** 3 if self.use_cubic else out

class StructuredLV(nn.Module):
    """
    Structured parameterization close to classical LV:
      dx/dt = a * x - b * x * y
      dy/dt = d * x * y - c * y
    where the parameters (a,b,c,d) are learned.
    """
    def __init__(self):
        super().__init__()
        # initialize near true values scaled-down; learning will adapt
        self.coeff = nn.Parameter(torch.tensor([1.0, 1.0, 3.0, 1.0]) * 0.1)

    def forward(self, t, z):
        x, y = z[..., 0], z[..., 1]
        a, b, c, d = self.coeff  # mapping a,b,c,d
        dxdt = a * x - b * x * y
        dydt = d * x * y - c * y
        return torch.stack([dxdt, dydt], dim=-1)

def make_odefunc(use_structured: bool):
    return StructuredLV() if use_structured else ODEFuncMLP(args.hidden_dim, args.num_layers, args.input_output_dim, args.use_cubic)

####################
## Sampling utils ##
####################
def default_sample_ic(batch_size, device, low=0.1, high=10.0):
    # simple uniform ICs in [low, high]
    return torch.empty(batch_size, 2, device=device).uniform_(low, high)

def mic_sample_ic(batch_size, device, low=1e-3, high=10.0):
    """
    MIC-style mixed ICs: half uniform(0.1, high), half log-uniform(low, high)
    """
    normal_half = batch_size // 2
    edge_half = batch_size - normal_half
    normal_ic = torch.empty(normal_half, 2, device=device).uniform_(0.1, high)
    edge_ic_log = torch.empty(edge_half, 2, device=device).uniform_(math.log(low), math.log(high))
    edge_ic = torch.exp(edge_ic_log)
    return torch.cat([normal_ic, edge_ic], dim=0)

###################
## Loss functions ##
###################
def compute_physics_loss_at_states(model, t_flat, y_flat, lv_true):
    """
    Compute MSE between model's instantaneous derivative and true LV derivative at given states.
    - model: neural vectorfield (t,y) -> dy/dt
    - t_flat: (N,) tensor of times
    - y_flat: (N, 2)
    - lv_true: ground truth LotkaVolterra callable
    """
    pred_dot = model(t_flat, y_flat)
    true_dot = lv_true(t_flat, y_flat)
    return nn.MSELoss()(pred_dot, true_dot)

#############
## Training ##
#############
def train(use_structured: bool = False,
          use_pinn: bool = False,
          use_mic: bool = False,
          log_dir: str = "./logs/train_default") -> Tuple[nn.Module, nn.Module, torch.Tensor, dict, str]:
    """
    train(...) -> (model, lv_true, times, history, log_dir)
    - use_structured: if True, use StructuredLV; else MLP
    - use_pinn: if True, include physics_loss weighted by args.physics_weight; else physics weight = 0
    - use_mic: if True, use mic_sample_ic for ICs (mixed IC sampling)
    - log_dir: directory to save best model and history
    """
    device = get_device()
    dtype = torch.float32
    os.makedirs(log_dir, exist_ok=True)

    # times grid
    times = torch.arange(args.t0, args.t1 + args.dt, args.dt, dtype=dtype, device=device)
    T = times.shape[0]

    # ground truth
    lv_true = LotkaVolterra(args.alpha, args.beta, args.gamma, args.delta).to(device, dtype)

    model = make_odefunc(use_structured).to(device, dtype)

    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=150, min_lr=1e-6)

    loss_fn = nn.MSELoss()
    best_loss = float('inf')

    # validation set (fixed)
    val_size = min(64, max(16, args.batch_size))
    torch.manual_seed(1234)
    val_ic_sampler = mic_sample_ic if use_mic else default_sample_ic
    val_z0 = val_ic_sampler(val_size, device)

    # history
    history = {
        "epochs": [],
        "total_loss": [],
        "data_loss": [],
        "physics_loss": [],
        "val_mse": [],
        "lr": []
    }

    # helpers
    sample_ic = mic_sample_ic if use_mic else default_sample_ic
    physics_weight = args.physics_weight if use_pinn else 0.0

    for epoch in range(1, args.num_iters + 1):
        model.train()
        z0_batch = sample_ic(args.batch_size, device)

        # ground truth trajectories
        with torch.no_grad():
            gt_full = odeint(lv_true, z0_batch, times, rtol=args.eval_rtol, atol=args.eval_atol, method=args.method)

        # predicted trajectories
        pred_full = odeint(model, z0_batch, times, rtol=args.train_rtol, atol=args.train_atol, method=args.method)

        B = args.batch_size
        S = min(args.sampled_times, T)
        idx = torch.randperm(T, device=device)[:S]
        gt_samples = gt_full[idx].permute(1,0,2).reshape(B*S, 2)
        pred_samples = pred_full[idx].permute(1,0,2).reshape(B*S, 2)
        times_sampled = times[idx]                       # (S,)
        times_rep = times_sampled.repeat(B)              # (B*S,)

        data_loss = loss_fn(pred_samples, gt_samples)
        phys_pred = compute_physics_loss_at_states(model, times_rep, pred_samples, lv_true)
        phys_gt   = compute_physics_loss_at_states(model, times_rep, gt_samples, lv_true)
        physics_loss = 0.5 * (phys_pred + phys_gt)

        total_loss = data_loss + physics_weight * physics_loss
        # L1 regularization (small)
        total_loss = total_loss + args.l1_reg * sum(p.abs().sum() for p in model.parameters())

        # TODO: physics loss below zero penalty
        # trial 1: when x/y <0 => more weights for physics loss (alpha + 1) * x when x < 0
        # trial 2: x**2 & y**2
        

        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

        # scheduler expects scalar value
        scheduler.step(total_loss.item())

        # save best
        if total_loss.item() < best_loss:
            best_loss = total_loss.item()
            try:
                torch.save(model.state_dict(), os.path.join(log_dir, "best_model.pth"))
            except Exception as e:
                print("[warn] saving best model failed:", e)

        # validation compute
        model.eval()
        with torch.no_grad():
            val_pred_full = odeint(model, val_z0, times, rtol=args.eval_rtol, atol=args.eval_atol, method=args.method)
            val_true_full = odeint(lv_true, val_z0, times, rtol=args.eval_rtol, atol=args.eval_atol, method=args.method)
            val_mse = ((val_pred_full - val_true_full) ** 2).mean().item()

        current_lr = optimizer.param_groups[0]["lr"]

        if epoch % 50 == 0 or epoch == 1:
            print(f"[Epoch {epoch:04d}] Total: {total_loss.item():.6e} | Data: {data_loss.item():.6e} | Phys: {physics_loss.item():.6e} | Val MSE: {val_mse:.6e} | LR: {current_lr:.2e}")

        history["epochs"].append(epoch)
        history["total_loss"].append(total_loss.item())
        history["data_loss"].append(data_loss.item())
        history["physics_loss"].append(physics_loss.item())
        history["val_mse"].append(val_mse)
        history["lr"].append(current_lr)

    # save history
    try:
        with open(os.path.join(log_dir, "training_history.json"), "w") as f:
            json.dump(history, f, indent=2)
        print(f"[info] Saved history to {os.path.join(log_dir, 'training_history.json')}")
    except Exception as e:
        print("[warn] saving history failed:", e)

    return model, lv_true, times, history

def load_model(log_dir, device=None):
    """
    Load a trained model from a log directory.
    Auto-detects StructuredLV vs ODEFuncMLP.
    """
    if device is None:
        device = get_device()

    # Identify which model to load based on directory name
    name = str(log_dir).lower()

    if "structured" in name:
        model = StructuredLV().to(device)
    else:
        model = ODEFuncMLP(
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            input_output_dim=args.input_output_dim,
            use_cubic=args.use_cubic
        ).to(device)

    state_path = Path(log_dir) / "best_model.pth"
    if not state_path.exists():
        raise FileNotFoundError(f"Could not find model weights at: {state_path}")

    model.load_state_dict(torch.load(state_path, map_location=device))
    model.eval()
    return model

#############
## Evaluation ##
#############
def evaluate(model, lv_true, test_ic, times):
    device = next(model.parameters()).device if any(p.requires_grad for p in model.parameters()) else get_device()
    dtype = torch.float32
    test_ic = test_ic.to(device=device, dtype=dtype)
    with torch.no_grad():
        pred = odeint(model, test_ic, times, rtol=args.eval_rtol, atol=args.eval_atol, method=args.method)
        true = odeint(lv_true, test_ic, times, rtol=args.eval_rtol, atol=args.eval_atol, method=args.method)
    return {
        "pred": pred.permute(1,0,2).cpu(),   # (B, T, 2)
        "true": true.permute(1,0,2).cpu(),
        "times": times.cpu()
    }

#############
## Plotting ##
#############
def plot_training_summary(history: dict, out_path: str, rolling_window: int = 15):
    """
    Plots:
     - total/data/physics loss series
     - validation MSE
     - learning rate on twin axis
     - rolling-smoothed total loss (overlay)
    """
    epochs = np.array(history["epochs"])
    total = np.array(history["total_loss"])
    data = np.array(history["data_loss"])
    phys = np.array(history["physics_loss"])
    val = np.array(history["val_mse"])
    lrs = np.array(history["lr"])

    fig, ax_loss = plt.subplots(figsize=(10,6))
    ax_loss.plot(epochs, total, label="Total loss", alpha=0.6)
    ax_loss.plot(epochs, data, label="Data loss", linestyle="--", alpha=0.6)
    ax_loss.plot(epochs, phys, label="Physics loss", linestyle=":", alpha=0.6)
    ax_loss.plot(epochs, val, label="Val MSE", linestyle="-.", alpha=0.8)

    # rolling-smoothed total (if enough points)
    if len(total) >= 3 and rolling_window > 1:
        total_smooth = smooth_curve(total, window=rolling_window)
        es = epochs[:len(total_smooth)]
        ax_loss.plot(es, total_smooth, label=f"Total (rolling w={rolling_window})", linewidth=2)

    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss / MSE")
    ax_loss.set_yscale("log")
    ax_loss.legend(loc="upper left")

    ax_lr = ax_loss.twinx()
    ax_lr.plot(epochs, lrs, label="LR", linestyle='-', linewidth=1)
    ax_lr.set_ylabel("Learning rate")
    # separate legend for LR
    lines, labels = ax_loss.get_legend_handles_labels()
    lines2, labels2 = ax_lr.get_legend_handles_labels()
    ax_loss.legend(lines + lines2, labels + labels2, loc="upper left")

    plt.title("Training summary")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"[info] Saved training summary to {out_path}")

def plot_phase_portrait(pred, true, out_path: str, title: str = "Phase Portrait"):
    """
    pred/true: numpy arrays shape (B, T, 2) or torch tensors
    plots multiple ICs trajectories overlayed
    """
    pred = np.asarray(pred)
    true = np.asarray(true)
    plt.figure(figsize=(6,6))
    for i in range(min(pred.shape[0], true.shape[0])):
        plt.plot(true[i,:,0], true[i,:,1], color='k', alpha=0.5, linewidth=1)
        plt.plot(pred[i,:,0], pred[i,:,1], linestyle='--', alpha=0.8, linewidth=1)
    plt.xlabel("Prey (x)")
    plt.ylabel("Predator (y)")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"[info] Saved phase portrait to {out_path}")

def plot_time_series(pred, true, times, out_path: str, test_ic=None, n_examples=6):
    pred = np.asarray(pred)
    true = np.asarray(true)
    times = np.asarray(times)
    B = min(pred.shape[0], n_examples)
    ncols = 2
    nrows = (B + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 4*nrows))
    axes = axes.flatten()
    for i in range(B):
        ax = axes[i]
        ax.plot(times, true[i,:,0], label="True x" if i==0 else None)
        ax.plot(times, true[i,:,1], label="True y" if i==0 else None)
        ax.plot(times, pred[i,:,0], '--', label="Pred x" if i==0 else None)
        ax.plot(times, pred[i,:,1], '--', label="Pred y" if i==0 else None)
        title_ic = test_ic[i].cpu().numpy() if (test_ic is not None) else ""
        ax.set_title(f"IC {i}: {title_ic}")
    # drop extra axes
    for j in range(B, len(axes)):
        fig.delaxes(axes[j])
    if B > 0:
        axes[0].legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"[info] Saved time series to {out_path}")

#############
## Runner ##
#############
def run_all_experiments(result_dir: str = "./logs", rolling_window: int = 10):
    os.makedirs(result_dir, exist_ok=True)
    device = get_device()
    torch.manual_seed(0)
    np.random.seed(0)

    # Test ICs (in-sample) and out-of-sample ICs
    test_ic = torch.tensor([
       [0.1, 0.0],
       [0.0, 0.1],
       [1.0, 0.1],
       [0.0, 1.0],
       [0.1, 0.1],
       [1.0, 1.0],
       ], dtype=torch.float32, device=device)

    test_ic_oos = torch.tensor([
       [12.0, 12.0],
       [15.0, 15.0],
       [50.4, 8.7],
       [23.7, 47.8],
       ], dtype=torch.float32, device=device)

    experiments = {
        "LV_NN": {"use_structured": False, "use_pinn": False, "use_mic": False},
        "LV_PINN": {"use_structured": False, "use_pinn": True,  "use_mic": False},
        "LV_MIC": {"use_structured": False, "use_pinn": False, "use_mic": True},
        "LV_PINN_MIC": {"use_structured": False, "use_pinn": True,  "use_mic": True},
        "LV_Structured": {"use_structured": True, "use_pinn": False, "use_mic": False},
    }

    for name, cfg in experiments.items():
        print(f"\n=== Experiment: {name} ===")
        out_dir = Path(result_dir) / name
        ensure_clean_dir(out_dir)

        model, lv_true, times, history = train(
            use_structured = cfg["use_structured"],
            use_pinn = cfg["use_pinn"],
            use_mic = cfg["use_mic"],
            log_dir = str(out_dir)
        )

        # plot training summary
        plot_training_summary(history, str(out_dir / "training_summary.png"), rolling_window=rolling_window)

        # rolling window loss alone
        losses = np.array(history['total_loss'])
        if losses.size >= 1:
            rw = max(1, rolling_window)
            rolling_losses = np.convolve(losses, np.ones(rw)/rw, mode='valid')
            plt.figure(figsize=(10,4))
            plt.plot(np.arange(len(rolling_losses)), rolling_losses, label=f"Rolling avg (w={rw})")
            plt.xlabel("Epoch")
            plt.ylabel("Loss")
            plt.title(f"{name} rolling loss")
            plt.legend()
            plt.grid(True)
            plt.savefig(str(out_dir / "rolling_loss.png"), dpi=200)
            plt.close()
            print(f"[info] Saved rolling loss to {out_dir / 'rolling_loss.png'}")

        # validation MSE plot
        plt.figure(figsize=(8,4))
        plt.plot(history["val_mse"], label="Val MSE")
        plt.yscale("log")
        plt.xlabel("Epoch")
        plt.ylabel("MSE")
        plt.title(f"{name} Validation MSE")
        plt.grid(True)
        plt.legend()
        plt.savefig(str(out_dir / "val_mse.png"), dpi=200)
        plt.close()

        # Evaluate on in-sample test ICs
        results = evaluate(model, lv_true, test_ic, times)
        plot_time_series(results["pred"], results["true"], results["times"], str(out_dir / "time_series_in_sample.png"), test_ic, n_examples=6)
        plot_phase_portrait(np.array(results["pred"]), np.array(results["true"]), str(out_dir / "phase_in_sample.png"), title=f"{name} - In-sample phase")

        # Evaluate on OOS ICs
        results_oos = evaluate(model, lv_true, test_ic_oos, times)
        plot_time_series(results_oos["pred"], results_oos["true"], results_oos["times"], str(out_dir / "time_series_oos.png"), test_ic_oos, n_examples=6)
        plot_phase_portrait(np.array(results_oos["pred"]), np.array(results_oos["true"]), str(out_dir / "phase_oos.png"), title=f"{name} - OOS phase")

        # Save final model snapshot
        try:
            torch.save(model.state_dict(), str(out_dir / "final_model_state.pth"))
        except Exception as e:
            print("[warn] Saving final model failed:", e)

    print("\nAll experiments finished. Check logs/ for outputs.")

if __name__ == "__main__":
    run_all_experiments(result_dir="./logs", rolling_window=10)

