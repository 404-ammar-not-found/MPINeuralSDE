"""Trajectory MSE, physics residual, MIC continuity."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def data_loss(pred: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(pred, true)


def physics_residual_loss(
    model: nn.Module,
    f_phys: nn.Module,
    *,
    pred_states: torch.Tensor | None = None,
    true_states: torch.Tensor | None = None,
    n_sample: int = 64,
    fallback_box_log: tuple[float, float] = (-2.0, 1.8),
    fallback_n: int = 256,
) -> torch.Tensor:
    if pred_states is not None:
        device = pred_states.device
    elif true_states is not None:
        device = true_states.device
    else:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            try:
                device = next(model.buffers()).device
            except StopIteration:
                device = torch.device("cpu")
    t0 = torch.zeros((), device=device)

    if pred_states is not None and true_states is not None:
        loss = torch.zeros((), device=device)
        for states in (pred_states, true_states):
            flat = states.reshape(-1, states.shape[-1])
            if flat.shape[0] == 0:
                continue
            n = min(n_sample, flat.shape[0])
            idx = torch.randperm(flat.shape[0], device=device)[:n]
            pts = flat[idx]
            with torch.no_grad():
                true_rhs = f_phys(t0, pts)
            pred_rhs = model(t0, pts)
            loss = loss + F.mse_loss(pred_rhs, true_rhs)
        return loss * 0.5

    lo, hi = fallback_box_log
    log_pts = torch.empty(fallback_n, 2, device=device).uniform_(lo, hi)
    pts = torch.exp(log_pts)
    pred_rhs = model(t0, pts)
    with torch.no_grad():
        true_rhs = f_phys(t0, pts)
    return F.mse_loss(pred_rhs, true_rhs)


def mic_continuity_loss(
    seg_preds: list[torch.Tensor | None],
    seg_true_starts: list[torch.Tensor | None] | None = None,
) -> torch.Tensor:
    ref = next((p for p in seg_preds if p is not None), None)
    if ref is None:
        return torch.zeros(())
    device, dtype = ref.device, ref.dtype

    loss = torch.zeros((), device=device, dtype=dtype)
    n_pairs = 0
    for k in range(1, len(seg_preds)):
        prev = seg_preds[k - 1]
        if prev is None:
            continue
        if seg_true_starts is not None and k < len(seg_true_starts):
            target = seg_true_starts[k]
            if target is None:
                continue
        else:
            curr = seg_preds[k]
            if curr is None:
                continue
            target = curr[0]
        loss = loss + F.mse_loss(prev[-1], target)
        n_pairs += 1
    if n_pairs == 0:
        return loss
    return loss / n_pairs
