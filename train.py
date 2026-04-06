import os
import json
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchdiffeq import odeint
import numpy as np

from config import Config, get_device, get_validation_ics, sample_ic, mic_sample_ic
from models import LotkaVolterra, StructuredLV, make_model


def safe_odeint(model, y0, times, cfg: Config, *, fixed=False, train=False):
    rtol = cfg.train_rtol if train else cfg.eval_rtol
    atol = cfg.train_atol if train else cfg.eval_atol

    on_mps = y0.device.type == "mps"
    if fixed or on_mps:
        return odeint(model, y0, times, method='rk4',
                      options={'step_size': cfg.fixed_step_size})
    try:
        return odeint(model, y0, times, method=cfg.method, rtol=rtol, atol=atol)
    except (AssertionError, RuntimeError):
        return odeint(model, y0, times, method='rk4',
                      options={'step_size': cfg.fixed_step_size})


def compute_physics_loss(model, t_flat, y_flat, lv_true):
    return F.mse_loss(model(t_flat, y_flat), lv_true(t_flat, y_flat))


def _sample_ic(batch_size, device, cfg, use_mic):
    if use_mic:
        return mic_sample_ic(batch_size, device, cfg)
    return sample_ic(batch_size, device, cfg)


def _save(history, log_dir):
    with open(os.path.join(log_dir, "training_history.json"), "w") as f:
        json.dump(history, f, indent=2)


def _load_best(model, log_dir, device):
    path = os.path.join(log_dir, "best_model.pth")
    if os.path.exists(path):
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model


# ──────────────────────────────────────────────────────────────────
# FIX 5: Physics loss on BOTH predicted and true states (paper Eq 5)
# ──────────────────────────────────────────────────────────────────
def _physics_loss_both(model, lv_true, pred_states, true_states, device,
                       n_sample=64):
    """L_phys = 0.5 * [ E_{z~Pred}||r||^2 + E_{z~True}||r||^2 ]"""
    loss = torch.tensor(0.0, device=device)
    for states in (pred_states, true_states):
        flat = states.reshape(-1, 2)
        if flat.shape[0] == 0:
            continue
        n = min(n_sample, flat.shape[0])
        idx = torch.randperm(flat.shape[0], device=device)[:n]
        pts = flat[idx]
        t_pts = torch.zeros(n, device=device)
        loss = loss + compute_physics_loss(model, t_pts, pts, lv_true)
    return loss * 0.5


# ──────────────────────────────────────────────────────────────────
# Single-shooting epoch (unchanged API, but uses _physics_loss_both)
# ──────────────────────────────────────────────────────────────────
def _train_epoch_single_shoot(model, lv_true, z0_batch, times, T, cfg,
                               use_pinn, pw, apply_regularisation=True):
    device = z0_batch.device
    S = min(cfg.sampled_times, T)

    with torch.no_grad():
        gt_full = safe_odeint(lv_true, z0_batch, times, cfg)
    pred_full = safe_odeint(model, z0_batch, times, cfg, train=True)

    idx = torch.randperm(T, device=device)[:S]
    B = z0_batch.shape[0]
    gt_samples   = gt_full[idx].permute(1, 0, 2).reshape(B * S, 2)
    pred_samples = pred_full[idx].permute(1, 0, 2).reshape(B * S, 2)

    data_loss = F.mse_loss(pred_samples, gt_samples)

    if pw > 0:
        physics_loss = _physics_loss_both(
            model, lv_true,
            pred_full[idx].permute(1, 0, 2).reshape(-1, 2),
            gt_full[idx].permute(1, 0, 2).reshape(-1, 2),
            device, n_sample=64)
    else:
        physics_loss = torch.tensor(0.0, device=device)

    total = data_loss + pw * physics_loss
    if apply_regularisation:
        total = total + cfg.l1_reg * sum(p.abs().sum() for p in model.parameters())

    return total, data_loss, physics_loss


# ──────────────────────────────────────────────────────────────────
# FIX 4: MIC forward — multiple-shooting with predicted ICs
# ──────────────────────────────────────────────────────────────────
def _mic_forward(model, lv_true, z0, gt_full, times, T, cfg, device, pw):
    """MIC forward with proper multiple-shooting.

    Segment k>0 starts from the model's predicted endpoint of segment k-1
    (detached to avoid backprop through the entire chain but the model still
    learns to produce consistent handoffs via the continuity loss).
    """
    K = cfg.mic_num_segments
    seg_len = T // K
    data_loss    = torch.tensor(0.0, device=device)
    cont_loss    = torch.tensor(0.0, device=device)
    physics_loss = torch.tensor(0.0, device=device)

    seg_preds = []
    next_ic = z0                       # first segment always uses sampled IC

    for k in range(K):
        t_s = k * seg_len
        t_e = min((k + 1) * seg_len + 1, T)
        seg_times = times[t_s:t_e]
        if seg_times.shape[0] < 2:
            seg_preds.append(None)
            continue

        seg_gt = gt_full[t_s:t_e]

        # FIX 4 — use model-predicted IC, detached, for segments k>0
        seg_ic = next_ic if k == 0 else next_ic.detach()
        seg_pred = safe_odeint(model, seg_ic, seg_times, cfg, train=True)
        seg_preds.append(seg_pred)

        data_loss = data_loss + F.mse_loss(seg_pred, seg_gt)

        # FIX 5 — physics on both predicted and true states
        if pw > 0:
            physics_loss = physics_loss + _physics_loss_both(
                model, lv_true,
                seg_pred[1:], seg_gt[1:],
                device, n_sample=64)

        # Prepare IC for next segment
        next_ic = seg_pred[-1]

    # Continuity loss
    n_cont = 0
    for k in range(1, K):
        prev_pred = seg_preds[k - 1]
        curr_pred = seg_preds[k]
        if prev_pred is None or curr_pred is None:
            continue
        cont_loss = cont_loss + F.mse_loss(prev_pred[-1], curr_pred[0])
        n_cont += 1

    data_loss    = data_loss    / K
    physics_loss = physics_loss / K
    if n_cont > 0:
        cont_loss = cont_loss / n_cont

    total = (data_loss
             + pw * physics_loss
             + cfg.mic_continuity_weight * cont_loss
             + cfg.l1_reg * sum(p.abs().sum() for p in model.parameters()))
    return total, data_loss, physics_loss


# ──────────────────────────────────────────────────────────────────
# train_full  (FIX 2, 3, 6: fair val ICs, checkpoint on val, sched on val)
# ──────────────────────────────────────────────────────────────────
def train_full(cfg: Config, log_dir: str, *,
               use_pinn: bool = False, use_mic: bool = False,
               use_structured: bool = False, model_type: str = "mlp"):
    device = get_device()
    os.makedirs(log_dir, exist_ok=True)

    times = torch.arange(cfg.t0, cfg.t1 + cfg.dt, cfg.dt,
                         device=device, dtype=torch.float32)
    T       = times.shape[0]
    lv_true = LotkaVolterra(cfg.alpha, cfg.beta, cfg.gamma, cfg.delta).to(device)

    if use_structured:
        model = StructuredLV().to(device)
    else:
        model = make_model(model_type, cfg.hidden_dim, cfg.num_layers, cfg.input_dim).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[{log_dir}] model_type={'structured' if use_structured else model_type} params={n_params}")

    if use_structured:
        optimizer = optim.Adam(model.parameters(), lr=cfg.structured_lr, weight_decay=0.0)
    else:
        optimizer = optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    # FIX 6: scheduler on validation MSE
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=150, min_lr=1e-6)

    # FIX 2: always use the SAME validation ICs (use_mic=False)
    val_z0 = get_validation_ics(device, cfg, use_mic=False)
    pw = cfg.physics_weight if use_pinn else 0.0

    history = dict(epochs=[], total_loss=[], data_loss=[], physics_loss=[],
                   val_mse=[], lr=[])
    if use_structured:
        history["params"] = []

    # FIX 3: checkpoint on validation MSE, not total loss
    best_val = float('inf')

    num_iters = cfg.structured_num_iters if use_structured else cfg.num_iters

    for ep in range(1, num_iters + 1):
        model.train()
        z0 = _sample_ic(cfg.batch_size, device, cfg, use_mic)

        if use_mic and not use_structured:
            with torch.no_grad():
                gt_full = safe_odeint(lv_true, z0, times, cfg)
            total, data_loss, physics_loss = _mic_forward(
                model, lv_true, z0, gt_full, times, T, cfg, device, pw)
        else:
            total, data_loss, physics_loss = _train_epoch_single_shoot(
                model, lv_true, z0, times, T, cfg, use_pinn, pw,
                apply_regularisation=not use_structured)

        optimizer.zero_grad()
        total.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

        model.eval()
        with torch.no_grad():
            try:
                vp = safe_odeint(model, val_z0, times, cfg)
                vt = safe_odeint(lv_true, val_z0, times, cfg)
                vmse = F.mse_loss(vp, vt).item()
            except Exception:
                vmse = float('inf')

        # FIX 6: scheduler on val MSE
        scheduler.step(vmse)

        # FIX 3: checkpoint on val MSE
        if vmse < best_val:
            best_val = vmse
            torch.save(model.state_dict(), os.path.join(log_dir, "best_model.pth"))

        lr_now = optimizer.param_groups[0]["lr"]
        history["epochs"].append(ep)
        history["total_loss"].append(total.item())
        history["data_loss"].append(data_loss.item())
        history["physics_loss"].append(physics_loss.item())
        history["val_mse"].append(vmse)
        history["lr"].append(lr_now)
        if use_structured:
            history["params"].append(model.get_params_dict())

        if ep % 50 == 0 or ep == 1:
            msg = (f"[{ep:04d}] total={total.item():.4e} data={data_loss.item():.4e} "
                   f"phys={physics_loss.item():.4e} val={vmse:.4e} lr={lr_now:.2e}")
            if use_structured:
                p = model.get_params_dict()
                msg += (f" a={p['alpha']:.3f} b={p['beta']:.3f} "
                        f"g={p['gamma']:.3f} d={p['delta']:.3f}")
            print(msg)

    model = _load_best(model, log_dir, device)
    _save(history, log_dir)
    return model, lv_true, times, history


# ──────────────────────────────────────────────────────────────────
# FIX 1: MIC-aware sliding-window training
# ──────────────────────────────────────────────────────────────────
def train_sliding(cfg: Config, log_dir: str, *,
                  use_pinn: bool = True, use_mic: bool = True,
                  model_type: str = "mlp",
                  window_size: float = 5.0, stride: float = 2.5,
                  epochs_per_window: int = 500):
    device = get_device()
    os.makedirs(log_dir, exist_ok=True)

    times_full = torch.arange(cfg.t0, cfg.t1 + cfg.dt, cfg.dt,
                              device=device, dtype=torch.float32)
    lv_true = LotkaVolterra(cfg.alpha, cfg.beta, cfg.gamma, cfg.delta).to(device)
    model   = make_model(model_type, cfg.hidden_dim, cfg.num_layers, cfg.input_dim).to(device)

    optimizer = optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    val_z0    = get_validation_ics(device, cfg, use_mic=False)       # FIX 2
    pw        = cfg.physics_weight if use_pinn else 0.0
    loss_fn   = nn.MSELoss()

    history = dict(epochs=[], total_loss=[], data_loss=[], physics_loss=[],
                   val_mse=[], lr=[])
    best_val   = float('inf')
    global_ep  = 0

    window_starts = np.arange(cfg.t0, cfg.t1 - window_size + stride, stride)

    for wi, t_s in enumerate(window_starts):
        t_e  = min(t_s + window_size, cfg.t1)
        mask = (times_full >= t_s) & (times_full <= t_e)
        tw   = times_full[mask]
        if tw.shape[0] < 5:
            continue

        for ep in range(1, epochs_per_window + 1):
            global_ep += 1
            model.train()
            z0 = _sample_ic(cfg.batch_size, device, cfg, use_mic)

            if t_s > cfg.t0:
                with torch.no_grad():
                    ts2s = torch.arange(cfg.t0, t_s + cfg.dt, cfg.dt, device=device)
                    z0_w = safe_odeint(lv_true, z0, ts2s, cfg)[-1]
            else:
                z0_w = z0

            # FIX 1: use MIC segmentation inside sliding windows
            if use_mic:
                with torch.no_grad():
                    gt_w = safe_odeint(lv_true, z0_w, tw, cfg)
                Tw = tw.shape[0]
                total, data_loss, ploss = _mic_forward(
                    model, lv_true, z0_w, gt_w, tw, Tw, cfg, device, pw)
            else:
                with torch.no_grad():
                    gt_w = safe_odeint(lv_true, z0_w, tw, cfg)
                pred_w = safe_odeint(model, z0_w, tw, cfg, train=True)
                data_loss = loss_fn(pred_w, gt_w)
                ploss = torch.tensor(0.0, device=device)
                if pw > 0:
                    ploss = _physics_loss_both(
                        model, lv_true, pred_w[1:], gt_w[1:],
                        device, n_sample=128)
                total = data_loss + pw * ploss

            optimizer.zero_grad()
            total.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            vmse = float('nan')
            if ep % 100 == 0 or ep == epochs_per_window:
                model.eval()
                with torch.no_grad():
                    try:
                        vp   = safe_odeint(model, val_z0, times_full, cfg)
                        vt   = safe_odeint(lv_true, val_z0, times_full, cfg)
                        vmse = F.mse_loss(vp, vt).item()
                    except Exception:
                        vmse = float('inf')

                if vmse < best_val:                                   # FIX 3
                    best_val = vmse
                    torch.save(model.state_dict(),
                               os.path.join(log_dir, "best_model.pth"))

            history["epochs"].append(global_ep)
            history["total_loss"].append(total.item())
            history["data_loss"].append(data_loss.item())
            history["physics_loss"].append(ploss.item())
            history["val_mse"].append(vmse)
            history["lr"].append(optimizer.param_groups[0]["lr"])

    model = _load_best(model, log_dir, device)
    _save(history, log_dir)
    return model, lv_true, times_full, history


# ──────────────────────────────────────────────────────────────────
# FIX 1: MIC-aware expanding-window training
# ──────────────────────────────────────────────────────────────────
def train_expanding(cfg: Config, log_dir: str, *,
                    use_pinn: bool = True, use_mic: bool = True,
                    model_type: str = "mlp",
                    initial_window: float = 5.0, expansion_step: float = 5.0,
                    epochs_per_stage: int = 600):
    device = get_device()
    os.makedirs(log_dir, exist_ok=True)

    times_full = torch.arange(cfg.t0, cfg.t1 + cfg.dt, cfg.dt,
                              device=device, dtype=torch.float32)
    lv_true    = LotkaVolterra(cfg.alpha, cfg.beta, cfg.gamma, cfg.delta).to(device)
    model      = make_model(model_type, cfg.hidden_dim, cfg.num_layers, cfg.input_dim).to(device)

    total_stages = int((cfg.t1 - initial_window) / expansion_step) + 1
    optimizer = optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs_per_stage * total_stages, eta_min=1e-6)

    val_z0  = get_validation_ics(device, cfg, use_mic=False)         # FIX 2
    pw      = cfg.physics_weight if use_pinn else 0.0
    loss_fn = nn.MSELoss()

    history = dict(epochs=[], total_loss=[], data_loss=[], physics_loss=[],
                   val_mse=[], lr=[])
    best_val  = float('inf')
    global_ep = 0

    t_ends = np.unique(np.minimum(
        np.arange(initial_window, cfg.t1 + expansion_step, expansion_step), cfg.t1))

    for si, te in enumerate(t_ends):
        ts = torch.arange(cfg.t0, te + cfg.dt, cfg.dt, device=device)

        for ep in range(1, epochs_per_stage + 1):
            global_ep += 1
            model.train()
            z0 = _sample_ic(cfg.batch_size, device, cfg, use_mic)

            # FIX 1: use MIC segmentation inside expanding windows
            if use_mic:
                with torch.no_grad():
                    gt = safe_odeint(lv_true, z0, ts, cfg)
                Ts = ts.shape[0]
                total, data_loss, ploss = _mic_forward(
                    model, lv_true, z0, gt, ts, Ts, cfg, device, pw)
            else:
                with torch.no_grad():
                    gt = safe_odeint(lv_true, z0, ts, cfg)
                pred = safe_odeint(model, z0, ts, cfg, train=True)
                data_loss = loss_fn(pred, gt)
                ploss = torch.tensor(0.0, device=device)
                if pw > 0:
                    ploss = _physics_loss_both(
                        model, lv_true, pred[1:], gt[1:],
                        device, n_sample=128)
                total = data_loss + pw * ploss

            optimizer.zero_grad()
            total.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            scheduler.step()

            vmse = float('nan')
            if ep % 100 == 0 or ep == epochs_per_stage:
                model.eval()
                with torch.no_grad():
                    try:
                        vp   = safe_odeint(model, val_z0, times_full, cfg)
                        vt   = safe_odeint(lv_true, val_z0, times_full, cfg)
                        vmse = F.mse_loss(vp, vt).item()
                    except Exception:
                        vmse = float('inf')

                if vmse < best_val:                                   # FIX 3
                    best_val = vmse
                    torch.save(model.state_dict(),
                               os.path.join(log_dir, "best_model.pth"))

            history["epochs"].append(global_ep)
            history["total_loss"].append(total.item())
            history["data_loss"].append(data_loss.item())
            history["physics_loss"].append(ploss.item())
            history["val_mse"].append(vmse)
            history["lr"].append(optimizer.param_groups[0]["lr"])

    model = _load_best(model, log_dir, device)
    _save(history, log_dir)
    return model, lv_true, times_full, history


def train(cfg: Config, log_dir: str, *,
          use_structured: bool = False, use_pinn: bool = False,
          use_mic: bool = False, model_type: str = "mlp",
          time_strategy: str = "full"):
    if use_structured:
        return train_full(cfg, log_dir, use_pinn=use_pinn, use_mic=use_mic,
                          use_structured=True, model_type="structured")
    if time_strategy == "sliding":
        return train_sliding(cfg, log_dir, use_pinn=use_pinn, use_mic=use_mic,
                             model_type=model_type)
    if time_strategy == "expanding":
        return train_expanding(cfg, log_dir, use_pinn=use_pinn, use_mic=use_mic,
                               model_type=model_type)
    return train_full(cfg, log_dir, use_pinn=use_pinn, use_mic=use_mic,
                      model_type=model_type)