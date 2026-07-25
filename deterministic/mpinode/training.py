"""Training loops for NN, PINN, MIC, MPINODE, Structured."""
from __future__ import annotations

import json
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchdiffeq import odeint

from mpinode.losses import (
    data_loss,
    mic_continuity_loss,
    physics_residual_loss,
)
from mpinode.models import StructuredField
from mpinode_core.config import Config
from mpinode_core.device import enable_tf32, resolve_device
from mpinode_core.fields import NeuralODEField
from mpinode_core.systems import DynamicalSystem

METHODS = ("NN", "PINN", "MIC", "MPINODE", "Structured")


def _integrate(model: nn.Module, z0: torch.Tensor, times: torch.Tensor,
               cfg: Config, *, train: bool = False) -> torch.Tensor:
    rtol = cfg.rtol if train else cfg.rtol_eval
    atol = cfg.atol if train else cfg.atol_eval
    if z0.device.type == "mps":
        return odeint(model, z0, times, method="rk4",
                      options={"step_size": cfg.rk4_step})
    try:
        return odeint(model, z0, times, method="dopri5", rtol=rtol, atol=atol)
    except (AssertionError, RuntimeError):
        return odeint(model, z0, times, method="rk4",
                      options={"step_size": cfg.rk4_step})


def _make_times(cfg: Config, t_end: float, device) -> torch.Tensor:
    return torch.arange(0, t_end + cfg.dt, cfg.dt, dtype=torch.float32,
                        device=device)


def _sample_ics(n: int, cfg: Config, device, *, mixed: bool,
                state_dim: int = 2) -> torch.Tensor:
    if not mixed:
        return torch.empty(n, state_dim, device=device).uniform_(cfg.ic_lo, cfg.ic_hi)
    half = n // 2
    normal_part = torch.empty(half, state_dim, device=device).uniform_(
        cfg.ic_normal_lo, cfg.ic_normal_hi)
    log_lo, log_hi = math.log(cfg.ic_log_lo), math.log(cfg.ic_log_hi)
    edge_part = torch.exp(
        torch.empty(n - half, state_dim, device=device).uniform_(log_lo, log_hi))
    return torch.cat([normal_part, edge_part], dim=0)


def _fixed_val_ics(cfg: Config, device, *, state_dim: int = 2) -> torch.Tensor:
    g = torch.Generator(device=device).manual_seed(cfg.seed)
    return cfg.ic_lo + (cfg.ic_hi - cfg.ic_lo) * torch.rand(
        cfg.n_val, state_dim, generator=g, device=device)


def _mic_forward(model, system, z0, gt_full, times, T, cfg, device, pw,
                 *, apply_l1: bool = True):
    K = max(1, cfg.mic_num_segments)
    seg_len = max(1, T // K)
    data_acc = torch.zeros((), device=device)
    phys_acc = torch.zeros((), device=device)

    seg_preds: list = []
    seg_true_starts: list = []
    next_ic = z0
    n_segs_used = 0

    for k in range(K):
        t_s = k * seg_len
        t_e = min((k + 1) * seg_len + 1, T)
        seg_times = times[t_s:t_e]
        if seg_times.shape[0] < 2:
            seg_preds.append(None)
            seg_true_starts.append(None)
            continue

        seg_gt = gt_full[t_s:t_e]
        seg_ic = next_ic if k == 0 else next_ic.detach()
        seg_pred = _integrate(model, seg_ic, seg_times, cfg, train=True)
        seg_preds.append(seg_pred)
        seg_true_starts.append(gt_full[t_s])
        n_segs_used += 1

        data_acc = data_acc + F.mse_loss(seg_pred, seg_gt)
        if pw > 0:
            phys_acc = phys_acc + physics_residual_loss(
                model, system,
                pred_states=seg_pred[1:], true_states=seg_gt[1:],
                n_sample=cfg.n_phys_sample,
            )
        next_ic = seg_pred[-1]

    if n_segs_used > 0:
        data_acc = data_acc / n_segs_used
        phys_acc = phys_acc / n_segs_used

    cont_acc = mic_continuity_loss(seg_preds, seg_true_starts)
    total = data_acc + pw * phys_acc + cfg.mic_continuity_weight * cont_acc
    if apply_l1 and cfg.l1_reg > 0:
        l1 = sum(p.abs().sum() for p in model.parameters())
        total = total + cfg.l1_reg * l1
    return total, data_acc, phys_acc, cont_acc


def _structured_forward(model, system, gt, cfg, device):
    t0 = torch.zeros((), device=device)
    with torch.no_grad():
        flat = gt.reshape(-1, gt.shape[-1])
        n_samp = min(4 * cfg.n_phys_sample, flat.shape[0])
        idx = torch.randperm(flat.shape[0], device=device)[:n_samp]
        z_samples = flat[idx]
        dz_true = system(t0, z_samples)
    dz_pred = model(t0, z_samples)
    return F.mse_loss(dz_pred, dz_true)


@torch.no_grad()
def _validate(model, system, val_z0, times, cfg) -> float:
    model.eval()
    try:
        pred = _integrate(model, val_z0, times, cfg)
        true = _integrate(system, val_z0, times, cfg)
        return F.mse_loss(pred, true).item()
    except Exception:
        return float("inf")


def _make_model(method: str, system: DynamicalSystem, cfg: Config) -> nn.Module:
    if method == "Structured":
        return StructuredField()
    return NeuralODEField(
        state_dim=system.state_dim,
        hidden=cfg.hidden, layers=cfg.layers,
        neg_mode=cfg.neg_handling,
    )


def train(
    method: str,
    system: DynamicalSystem,
    cfg: Config | None = None,
    *,
    log_dir: str | None = None,
    device: torch.device | str = "auto",
    verbose: bool = True,
    ckpt_every: int = 0,
    log_param_stats: bool = False,
) -> tuple[nn.Module, dict]:
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
    if cfg is None:
        cfg = Config()
    device = resolve_device(device)   # "auto" -> cuda | mps | cpu

    return train_method(method, system, cfg, log_dir, device, verbose,
                        ckpt_every=ckpt_every, log_param_stats=log_param_stats)


def train_method(
    method: str,
    system: DynamicalSystem,
    cfg: Config,
    log_dir: str | None,
    device: torch.device,
    verbose: bool = True,
    *,
    ckpt_every: int = 0,
    log_param_stats: bool = False,
) -> tuple[nn.Module, dict]:
    """Train one torch method.

    ``ckpt_every`` (>0) saves a CPU copy of ``model.state_dict()`` to
    ``<log_dir>/checkpoints/epoch_NNNNN.pth`` every ``ckpt_every`` accepted
    epochs (plus the last), giving the full parameter-space trajectory.
    ``log_param_stats`` records per-epoch global and per-parameter gradient and
    weight statistics into the history dict. Both are device-agnostic (tensors
    are moved to CPU before saving or reduction)."""
    use_pinn = method in ("PINN", "MPINODE")
    use_mic  = method in ("MIC", "MPINODE")
    is_struct = method == "Structured"
    n_ep = cfg.n_epochs[method]

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    model = _make_model(method, system, cfg).to(device)
    system = system.to(device)
    # H100 fast path: TF32 matmuls (no-op off CUDA -> cpu/mps stay bit-identical).
    enable_tf32(device, cfg.tf32)

    if log_dir is not None:
        os.makedirs(log_dir, exist_ok=True)
        ws_path = os.path.join(log_dir, "best.pth")
        if cfg.warm_start and os.path.isfile(ws_path):
            model.load_state_dict(
                torch.load(ws_path, map_location=device, weights_only=True))
            if verbose:
                print(f"[{method}] warm-start from {ws_path}")

    lr = cfg.lr_structured if is_struct else cfg.lr_neural
    # fused Adam is a CUDA throughput win; a plain kernel-per-op step off CUDA.
    opt = torch.optim.Adam(model.parameters(), lr=lr,
                           fused=(device.type == "cuda"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=n_ep, eta_min=lr * 0.1)

    full_times = _make_times(cfg, cfg.t_train, device)
    val_z0 = _fixed_val_ics(cfg, device, state_dim=system.state_dim)
    pw = cfg.physics_weight if use_pinn else 0.0
    n_ic = cfg.batch_size_mic if use_mic else cfg.batch_size
    mixed = use_mic and cfg.mic_mixed_dist

    warm_ep = max(1, int(0.75 * n_ep))
    t_min_exp, window_slide = 2.0, 6.0
    eff_split = "full" if is_struct else cfg.time_split

    hist = dict(ep=[], total=[], data=[], phys=[], cont=[], val_mse=[], lr=[])
    if is_struct:
        hist["params"] = []
    if log_param_stats:
        for _k in ("grad_norm", "weight_norm", "grad_leaf_norms",
                   "weight_leaf_norms", "weight_leaf_mean", "weight_leaf_std",
                   "weight_leaf_min", "weight_leaf_max"):
            hist[_k] = []
    ckpt_dir = None
    if ckpt_every and log_dir is not None:
        ckpt_dir = os.path.join(log_dir, "checkpoints")
        os.makedirs(ckpt_dir, exist_ok=True)

    best_val = float("inf")

    if verbose:
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        loss_tag = "collocation" if is_struct else "trajectory-MSE"
        print(f"[{method}] {n_params} params, {n_ep} epochs, lr={lr}, "
              f"n_ic={n_ic}, time_split={eff_split}, "
              f"neg_handling={cfg.neg_handling}, loss={loss_tag}")

    for ep in range(1, n_ep + 1):
        model.train()
        z0 = _sample_ics(n_ic, cfg, device, mixed=mixed,
                         state_dim=system.state_dim)

        if eff_split == "full":
            times = full_times
            with torch.no_grad():
                gt = _integrate(system, z0, times, cfg)
            ic_for_pred = z0
        elif eff_split == "expanding":
            frac = min(1.0, ep / warm_ep)
            t_end = t_min_exp + frac * (cfg.t_train - t_min_exp)
            times = _make_times(cfg, t_end, device)
            with torch.no_grad():
                gt = _integrate(system, z0, times, cfg)
            ic_for_pred = z0
        else:
            with torch.no_grad():
                gt_full = _integrate(system, z0, full_times, cfg)
            T_full = full_times.shape[0]
            seg_pts = max(2, int(window_slide / cfg.dt) + 1)
            max_start = max(0, T_full - seg_pts)
            idx = int(torch.randint(0, max_start + 1, (1,), device=device).item())
            times = full_times[idx: idx + seg_pts]
            gt = gt_full[idx: idx + seg_pts]
            ic_for_pred = gt_full[idx].detach()

        T_loc = times.shape[0]

        if is_struct:
            d_loss = _structured_forward(model, system, gt, cfg, device)
            p_loss = torch.zeros((), device=device)
            c_loss = torch.zeros((), device=device)
            total = d_loss
        elif use_mic:
            total, d_loss, p_loss, c_loss = _mic_forward(
                model, system, ic_for_pred, gt, times, T_loc, cfg, device,
                pw, apply_l1=True)
        else:
            pred = _integrate(model, ic_for_pred, times, cfg, train=True)
            d_loss = data_loss(pred, gt)
            if use_pinn:
                p_loss = physics_residual_loss(
                    model, system,
                    pred_states=pred, true_states=gt,
                    n_sample=cfg.n_phys_sample)
            else:
                p_loss = torch.zeros((), device=device)
            c_loss = torch.zeros((), device=device)
            total = d_loss + pw * p_loss
            if cfg.l1_reg > 0:
                l1 = sum(p.abs().sum() for p in model.parameters())
                total = total + cfg.l1_reg * l1

        if not torch.isfinite(total):
            continue

        opt.zero_grad()
        total.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        sched.step()

        vmse = _validate(model, system, val_z0, full_times, cfg)
        if vmse < best_val and log_dir is not None:
            best_val = vmse
            torch.save(model.state_dict(), os.path.join(log_dir, "best.pth"))
        elif vmse < best_val:
            best_val = vmse

        hist["ep"].append(ep)
        hist["total"].append(total.item())
        hist["data"].append(d_loss.item())
        hist["phys"].append(p_loss.item())
        hist["cont"].append(c_loss.item())
        hist["val_mse"].append(vmse)
        hist["lr"].append(opt.param_groups[0]["lr"])
        if is_struct:
            hist["params"].append(model.params_dict())

        if log_param_stats:
            # grads still populated (zeroed only at the next iteration); move to
            # CPU before reduction so this is identical on cpu/cuda/mps.
            gln, wln, wmean, wstd, wmin, wmax, names = [], [], [], [], [], [], []
            wnorm_sq = 0.0
            for name, prm in model.named_parameters():
                w = prm.detach().cpu()
                wl = float(w.norm())
                wln.append(wl)
                wnorm_sq += wl * wl
                wmean.append(float(w.mean()))
                wstd.append(float(w.std()) if w.numel() > 1 else 0.0)
                wmin.append(float(w.min()))
                wmax.append(float(w.max()))
                gln.append(float(prm.grad.detach().cpu().norm())
                           if prm.grad is not None else 0.0)
                names.append(name)
            hist["grad_norm"].append(float(gnorm))
            hist["weight_norm"].append(wnorm_sq ** 0.5)
            hist["grad_leaf_norms"].append(gln)
            hist["weight_leaf_norms"].append(wln)
            hist["weight_leaf_mean"].append(wmean)
            hist["weight_leaf_std"].append(wstd)
            hist["weight_leaf_min"].append(wmin)
            hist["weight_leaf_max"].append(wmax)
            if "param_names" not in hist:
                hist["param_names"] = names

        if ckpt_dir is not None and (ep % ckpt_every == 0 or ep == n_ep):
            cpu_state = {k: v.detach().cpu()
                         for k, v in model.state_dict().items()}
            torch.save(cpu_state,
                       os.path.join(ckpt_dir, f"epoch_{ep:05d}.pth"))

        if verbose and (ep == 1 or ep % max(1, n_ep // 10) == 0 or ep == n_ep):
            msg = (f"  ep {ep:5d}  tot={total.item():.3e}  "
                   f"data={d_loss.item():.3e}  phys={p_loss.item():.3e}  "
                   f"val={vmse:.3e}")
            if is_struct:
                p = model.params_dict()
                msg += (f"  a={p['alpha']:.4f} b={p['beta']:.4f} "
                        f"g={p['gamma']:.4f} d={p['delta']:.4f}")
            print(msg)

    if log_dir is not None:
        ckpt = os.path.join(log_dir, "best.pth")
        if os.path.isfile(ckpt):
            model.load_state_dict(
                torch.load(ckpt, map_location=device, weights_only=True))
        with open(os.path.join(log_dir, "history.json"), "w") as f:
            json.dump(hist, f)

    model.eval()
    if verbose:
        print(f"[{method}] done - best val_mse = {best_val:.3e}")
    return model, hist
