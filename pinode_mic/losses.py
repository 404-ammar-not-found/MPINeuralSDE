from __future__ import annotations

import torch
import torch.nn.functional as F

from .config import Config


def data_loss(pred, true):
    return F.mse_loss(pred, true)


def physics_loss(model, lv_true, cfg: Config, device):
    """||f_θ(z) - f_true(z)||² on log-uniform phase-space samples."""
    log_pts = torch.empty(cfg.n_phys_pts, 2, device=device).uniform_(-2.0, 1.8)
    pts = torch.exp(log_pts)
    t0 = torch.zeros((), device=device)
    pred_rhs = model(t0, pts)
    with torch.no_grad():
        true_rhs = lv_true(t0, pts)
    return F.mse_loss(pred_rhs, true_rhs)
