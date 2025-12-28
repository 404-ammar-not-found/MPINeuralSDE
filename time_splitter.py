"""
Time Stepping Strategies Comparison
====================================
This script implements three different time stepping strategies for training
Neural ODEs. Results are saved for analysis and inclusion in the appendix.

Strategies:
1. Non-Overlapping Windows (PRIMARY) - Random selection of time points from full trajectories
2. Sliding Windows - Overlapping segments of fixed length  
3. Expanding Windows - Progressive increase of prediction horizon (curriculum learning)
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

# ==================== CONFIGURATION ====================

class TimeSteppingArgs:
    # parameters
    alpha = 1.5
    beta  = 1.0
    gamma = 3.0
    delta = 1.0

    t0 = 0.0
    t1 = 30.0
    dt = 0.1

    # training
    num_iters = 3000
    batch_size = 64
    sampled_times = 20
    lr = 5e-3
    weight_decay = 1e-4
    physics_weight = 0.0  # No physics for this comparison
    l1_reg = 1e-5

    # model
    input_output_dim = 2
    hidden_dim = 128
    num_layers = 4

    # solver options
    train_rtol = 1e-5
    train_atol = 1e-6
    eval_rtol = 1e-8
    eval_atol = 1e-8
    method = "dopri5"

args = TimeSteppingArgs()

# ==================== MODELS ====================

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

class LotkaVolterra(nn.Module):
    def __init__(self, alpha, beta, gamma, delta):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.delta = delta

    def forward(self, t, z):
        x, y = z[..., 0], z[..., 1]
        dxdt = self.alpha * x - self.beta * x * y
        dydt = self.delta * x * y - self.gamma * y
        return torch.stack([dxdt, dydt], dim=-1)

class ODEFuncMLP(nn.Module):
    def __init__(self, hidden_dim, num_layers, input_output_dim):
        super().__init__()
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

    def forward(self, t, y):
        return self.net(y)

# ==================== SAMPLING ====================

def default_sample_ic(batch_size, device, low=0.1, high=10.0):
    return torch.empty(batch_size, 2, device=device).uniform_(low, high)

def mic_sample_ic(batch_size, device, low=1e-3, high=10.0):
    normal_half = batch_size // 2
    edge_half = batch_size - normal_half
    normal_ic = torch.empty(normal_half, 2, device=device).uniform_(0.1, high)
    edge_ic_log = torch.empty(edge_half, 2, device=device).uniform_(math.log(low), math.log(high))
    edge_ic = torch.exp(edge_ic_log)
    return torch.cat([normal_ic, edge_ic], dim=0)

# ==================== TIME STEPPING STRATEGIES ====================

def train_nonoverlapping(model, lv_true, times, device, log_dir: str = "./logs/timestep_nonoverlapping"):
    """
    Non-Overlapping Windows (PRIMARY):
    For each epoch, sample new ICs, integrate full trajectories, 
    randomly select S time points from T total time steps.
    """
    os.makedirs(log_dir, exist_ok=True)
    
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=150, min_lr=1e-6)
    loss_fn = nn.MSELoss()
    
    T = times.shape[0]
    history = {"epochs": [], "loss": [], "val_mse": []}
    best_loss = float('inf')
    
    # Validation set
    torch.manual_seed(1234)
    val_ic = mic_sample_ic(64, device)
    
    for epoch in range(1, args.num_iters + 1):
        model.train()
        z0_batch = mic_sample_ic(args.batch_size, device)
        
        with torch.no_grad():
            gt_full = odeint(lv_true, z0_batch, times, rtol=args.eval_rtol, atol=args.eval_atol, method=args.method)
        
        pred_full = odeint(model, z0_batch, times, rtol=args.train_rtol, atol=args.train_atol, method=args.method)
        
        # Random selection of time points
        idx = torch.randperm(T, device=device)[:args.sampled_times]
        gt_samples = gt_full[idx].permute(1, 0, 2).reshape(args.batch_size * args.sampled_times, 2)
        pred_samples = pred_full[idx].permute(1, 0, 2).reshape(args.batch_size * args.sampled_times, 2)
        
        loss = loss_fn(pred_samples, gt_samples)
        optimizer.zero_grad()
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        scheduler.step(loss.item())
        
        if loss.item() < best_loss:
            best_loss = loss.item()
            torch.save(model.state_dict(), os.path.join(log_dir, "best_model.pth"))
        
        # Validation
        model.eval()
        with torch.no_grad():
            val_pred = odeint(model, val_ic, times, rtol=args.eval_rtol, atol=args.eval_atol, method=args.method)
            val_true = odeint(lv_true, val_ic, times, rtol=args.eval_rtol, atol=args.eval_atol, method=args.method)
            val_mse = ((val_pred - val_true) ** 2).mean().item()
        
        if epoch % 100 == 0 or epoch == 1:
            print(f"[Non-Overlapping Epoch {epoch:04d}] Loss: {loss.item():.6e} | Val MSE: {val_mse:.6e}")
        
        history["epochs"].append(epoch)
        history["loss"].append(loss.item())
        history["val_mse"].append(val_mse)
    
    with open(os.path.join(log_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)
    
    return model, history

def train_sliding_windows(model, lv_true, times, device, log_dir: str = "./logs/timestep_sliding",
                         window_size: int = 50, overlap: int = 25):
    """
    Sliding Windows:
    Segment long trajectories into overlapping windows.
    Each window becomes a separate training example.
    """
    os.makedirs(log_dir, exist_ok=True)
    
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=150, min_lr=1e-6)
    loss_fn = nn.MSELoss()
    
    history = {"epochs": [], "loss": [], "val_mse": []}
    best_loss = float('inf')
    
    torch.manual_seed(1234)
    val_ic = mic_sample_ic(64, device)
    val_pred_full = odeint(model, val_ic, times, rtol=args.eval_rtol, atol=args.eval_atol, method=args.method)
    val_true_full = odeint(lv_true, val_ic, times, rtol=args.eval_rtol, atol=args.eval_atol, method=args.method)
    
    stride = window_size - overlap
    
    for epoch in range(1, args.num_iters + 1):
        model.train()
        z0_batch = mic_sample_ic(args.batch_size, device)
        
        with torch.no_grad():
            gt_full = odeint(lv_true, z0_batch, times, rtol=args.eval_rtol, atol=args.eval_atol, method=args.method)
        
        pred_full = odeint(model, z0_batch, times, rtol=args.train_rtol, atol=args.train_atol, method=args.method)
        
        # Extract sliding windows
        optimizer.zero_grad()

        total_loss = 0.0
        num_windows = 0
        T = times.shape[0]
        total_window_loss = 0.0

        for start in range(0, T - window_size + 1, stride):
            end = start + window_size
            gt_window = gt_full[start:end]
            pred_window = pred_full[start:end]

            loss = loss_fn(pred_window, gt_window)
            total_window_loss += loss
            total_loss += loss.item()
            num_windows += 1

        avg_loss_tensor = total_window_loss / max(1, num_windows)
        avg_loss_tensor.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        
        avg_loss = total_loss / max(1, num_windows)
        scheduler.step(avg_loss)
        
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), os.path.join(log_dir, "best_model.pth"))
        
        # Validation
        model.eval()
        with torch.no_grad():
            val_pred = odeint(model, val_ic, times, rtol=args.eval_rtol, atol=args.eval_atol, method=args.method)
            val_true = odeint(lv_true, val_ic, times, rtol=args.eval_rtol, atol=args.eval_atol, method=args.method)
            val_mse = ((val_pred - val_true) ** 2).mean().item()
        
        if epoch % 100 == 0 or epoch == 1:
            print(f"[Sliding Windows Epoch {epoch:04d}] Avg Loss: {avg_loss:.6e} | Val MSE: {val_mse:.6e}")
        
        history["epochs"].append(epoch)
        history["loss"].append(avg_loss)
        history["val_mse"].append(val_mse)
    
    with open(os.path.join(log_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)
    
    return model, history

def train_expanding_windows(model, lv_true, times, device, log_dir: str = "./logs/timestep_expanding"):
    """
    Expanding Windows (Curriculum Learning):
    Start with short prediction horizons, gradually increase to full trajectory.
    """
    os.makedirs(log_dir, exist_ok=True)
    
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=150, min_lr=1e-6)
    loss_fn = nn.MSELoss()
    
    history = {"epochs": [], "loss": [], "val_mse": [], "horizon": []}
    best_loss = float('inf')
    
    torch.manual_seed(1234)
    val_ic = mic_sample_ic(64, device)
    
    T = times.shape[0]
    # Curriculum: expand horizon progressively
    horizons = []
    h_start = 5
    for epoch in range(args.num_iters):
        # Linear expansion from h_start to T
        h = min(int(h_start + (T - h_start) * epoch / args.num_iters), T)
        horizons.append(h)
    
    for epoch in range(1, args.num_iters + 1):
        model.train()
        z0_batch = mic_sample_ic(args.batch_size, device)
        
        horizon = horizons[epoch - 1]
        times_truncated = times[:horizon]
        
        with torch.no_grad():
            gt_full = odeint(lv_true, z0_batch, times_truncated, rtol=args.eval_rtol, atol=args.eval_atol, method=args.method)
        
        pred_full = odeint(model, z0_batch, times_truncated, rtol=args.train_rtol, atol=args.train_atol, method=args.method)
        
        loss = loss_fn(pred_full, gt_full)
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        scheduler.step(loss.item())
        
        if loss.item() < best_loss:
            best_loss = loss.item()
            torch.save(model.state_dict(), os.path.join(log_dir, "best_model.pth"))
        
        # Validation on full horizon
        model.eval()
        with torch.no_grad():
            val_pred = odeint(model, val_ic, times, rtol=args.eval_rtol, atol=args.eval_atol, method=args.method)
            val_true = odeint(lv_true, val_ic, times, rtol=args.eval_rtol, atol=args.eval_atol, method=args.method)
            val_mse = ((val_pred - val_true) ** 2).mean().item()
        
        if epoch % 100 == 0 or epoch == 1:
            print(f"[Expanding Windows Epoch {epoch:04d}] Loss: {loss.item():.6e} | Horizon: {horizon} | Val MSE: {val_mse:.6e}")
        
        history["epochs"].append(epoch)
        history["loss"].append(loss.item())
        history["val_mse"].append(val_mse)
        history["horizon"].append(horizon)
    
    with open(os.path.join(log_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)
    
    return model, history

# ==================== MAIN ====================

def run_timestep_comparison(result_dir: str = "./logs/timestep_comparison"):
    os.makedirs(result_dir, exist_ok=True)
    device = get_device()
    torch.manual_seed(0)
    np.random.seed(0)
    
    times = torch.arange(args.t0, args.t1 + args.dt, args.dt, dtype=torch.float32, device=device)
    lv_true = LotkaVolterra(args.alpha, args.beta, args.gamma, args.delta).to(device, torch.float32)
    
    strategies = {
        # "non_overlapping": train_nonoverlapping,
        "sliding_windows": train_sliding_windows,
        "expanding_windows": train_expanding_windows,
    }
    
    for name, train_fn in strategies.items():
        print(f"\n=== {name.upper()} ===")
        model = ODEFuncMLP(args.hidden_dim, args.num_layers, args.input_output_dim).to(device, torch.float32)
        log_dir = Path(result_dir) / name
        
        if name == "sliding_windows":
            _, history = train_fn(model, lv_true, times, device, str(log_dir), window_size=50, overlap=25)
        elif name == "expanding_windows":
            _, history = train_fn(model, lv_true, times, device, str(log_dir))
        else:
            _, history = train_fn(model, lv_true, times, device, str(log_dir))
        
        # Plot comparison
        plt.figure(figsize=(10, 6))
        plt.plot(history["epochs"], history["val_mse"], linewidth=2, label=name)
        plt.yscale("log")
        plt.xlabel("Epoch")
        plt.ylabel("Validation MSE")
        plt.title(f"{name} - Validation Performance")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(str(log_dir / "val_mse.png"), dpi=200)
        plt.close()
        print(f"Saved validation plot to {log_dir / 'val_mse.png'}")
    
    print("\nTime stepping comparison complete!")

if __name__ == "__main__":
    run_timestep_comparison()