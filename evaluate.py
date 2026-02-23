import torch
import torch.nn.functional as F
from torchdiffeq import odeint
import numpy as np

from config import Config


def evaluate(model, lv_true, test_ic, times, cfg: Config):
    device = next(model.parameters()).device
    test_ic = test_ic.to(device)
    model.eval()
    with torch.no_grad():
        pred = odeint(model, test_ic, times, rtol=cfg.eval_rtol, atol=cfg.eval_atol, method=cfg.method)
        true = odeint(lv_true, test_ic, times, rtol=cfg.eval_rtol, atol=cfg.eval_atol, method=cfg.method)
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
