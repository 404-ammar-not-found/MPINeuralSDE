import torch
import torch.nn.functional as F
from torchdiffeq import odeint

from config import Config


def _safe_odeint(model, y0, times, cfg: Config):
    try:
        return odeint(model, y0, times, rtol=cfg.eval_rtol, atol=cfg.eval_atol, method=cfg.method)
    except (AssertionError, RuntimeError):
        print("[warn] Adaptive solver failed, falling back to fixed-step RK4")
        return odeint(model, y0, times, method='rk4',
                      options={'step_size': cfg.fixed_step_size})


def evaluate(model, lv_true, test_ic, times, cfg: Config):
    device = next(model.parameters()).device
    test_ic = test_ic.to(device)
    model.eval()
    with torch.no_grad():
        pred = _safe_odeint(model, test_ic, times, cfg)
        true = _safe_odeint(lv_true, test_ic, times, cfg)
    return dict(
        pred=pred.permute(1, 0, 2).cpu(),
        true=true.permute(1, 0, 2).cpu(),
        times=times.cpu(),
    )


def compute_metrics(res):
    pred, true = res["pred"], res["true"]
    mse = F.mse_loss(pred, true).item()
    mae = (pred - true).abs().mean().item()
    rel_err = ((pred - true).pow(2).sum(-1) / true.pow(2).sum(-1).clamp(min=1e-8)).mean().item()
    return dict(mse=mse, mae=mae, relative_error=rel_err)
