import torch
import torch.nn.functional as F
import numpy as np
from torchdiffeq import odeint

from config import Config, get_device


def safe_odeint(model, y0, times, cfg: Config):
    """Safe ODE integration with fallback.

    MPS (Apple Silicon) does not support float64.  Adaptive solvers such as
    dopri5 internally promote tensors to float64 regardless of input dtype,
    crashing on MPS.  We therefore force rk4 (which never needs float64) on
    MPS — identical to the strategy used in train.py.
    """
    # Ensure inputs are float32 in all cases; MPS only supports float32.
    y0    = y0.float()
    times = times.float()

    on_mps = y0.device.type == "mps"
    if on_mps:
        return odeint(model, y0, times, method='rk4',
                      options={'step_size': cfg.fixed_step_size})
    try:
        return odeint(model, y0, times, method=cfg.method,
                      rtol=cfg.eval_rtol, atol=cfg.eval_atol)
    except (AssertionError, RuntimeError):
        return odeint(model, y0, times, method='rk4',
                      options={'step_size': cfg.fixed_step_size})


def evaluate(model, lv_true, test_ics, times, cfg: Config):
    """Evaluate model on test initial conditions.
    
    Returns dict with predictions, ground truth, times, and per-trajectory metrics.
    """
    device = get_device()
    model.eval()
    
    with torch.no_grad():
        pred = safe_odeint(model, test_ics, times, cfg)
        true = safe_odeint(lv_true, test_ics, times, cfg)
    
    # Shape: (T, B, 2) -> (B, T, 2)
    pred = pred.permute(1, 0, 2).cpu()
    true = true.permute(1, 0, 2).cpu()
    times_np = times.cpu()
    
    return {
        "pred": pred,
        "true": true,
        "times": times_np.numpy(),
        "test_ics": test_ics.cpu(),
    }


def compute_metrics(result: dict) -> dict:
    """Compute evaluation metrics from result dict."""
    pred = result["pred"]
    true = result["true"]
    
    mse = F.mse_loss(pred, true).item()
    mae = F.l1_loss(pred, true).item()
    
    # Relative error
    denom = true.abs().mean().item()
    relative_error = mse / (denom ** 2 + 1e-8)
    
    return {
        "mse": mse,
        "mae": mae,
        "relative_error": relative_error,
    }


def compute_phase_error(pred, true):
    """Compute phase portrait error as mean L2 distance in phase space."""
    pred = torch.as_tensor(pred)
    true = torch.as_tensor(true)
    return torch.sqrt(((pred - true) ** 2).sum(dim=-1)).mean().item()


def compute_hamiltonian(x, y, alpha=1.5, beta=1.0, gamma=3.0, delta=1.0):
    """Compute conserved Hamiltonian H(x,y) for Lotka-Volterra system.
    
    H(x,y) = delta*x - gamma*ln(x) + beta*y - alpha*ln(y)
    """
    x = np.asarray(x)
    y = np.asarray(y)
    # Avoid log(0)
    x = np.clip(x, 1e-10, None)
    y = np.clip(y, 1e-10, None)
    return delta * x - gamma * np.log(x) + beta * y - alpha * np.log(y)


def compute_nfe(model, test_ics, times, cfg: Config):
    """Estimate number of function evaluations during integration.
    
    This is a proxy measure - actual NFE depends on adaptive step control.
    We run integration and count forward passes (approximate).
    """
    device = get_device()
    
    # Wrap model to count calls
    call_count = [0]
    original_forward = model.forward
    
    def counting_forward(*args, **kwargs):
        call_count[0] += 1
        return original_forward(*args, **kwargs)
    
    model.forward = counting_forward
    
    try:
        with torch.no_grad():
            _ = safe_odeint(model, test_ics, times, cfg)
        nfe = call_count[0]
    finally:
        model.forward = original_forward
    
    return nfe


def compute_long_horizon_error(model, lv_true, test_ics, times, cfg: Config,
                                num_checkpoints: int = 30):
    """Compute accumulated MSE at multiple time horizons."""
    device = get_device()
    model.eval()
    
    T = len(times)
    checkpoints = np.linspace(0, T - 1, num_checkpoints, dtype=int)
    
    with torch.no_grad():
        pred = safe_odeint(model, test_ics, times, cfg)
        true = safe_odeint(lv_true, test_ics, times, cfg)
    
    errors = []
    horizon_times = []
    
    for idx in checkpoints:
        pred_sub = pred[:idx + 1]
        true_sub = true[:idx + 1]
        mse = F.mse_loss(pred_sub, true_sub).item()
        errors.append(mse)
        horizon_times.append(times[idx].item())
    
    return np.array(horizon_times), np.array(errors)