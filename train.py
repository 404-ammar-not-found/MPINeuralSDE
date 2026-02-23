import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchdiffeq import odeint
import numpy as np

from config import Config, get_device, get_validation_ics
from models import LotkaVolterra, StructuredLV, make_model


def sample_ic(batch_size, device, low=0.5, high=8.0):
    return torch.empty(batch_size, 2, device=device).uniform_(low, high)


def relative_mse(pred, true):
    scale = true.detach().pow(2).mean(dim=-1, keepdim=True).clamp(min=1.0)
    return ((pred - true).pow(2) / scale).mean()


def physics_loss(model, t, y, lv_true):
    return F.mse_loss(model(t, y), lv_true(t, y))


def safe_odeint(model, y0, times, cfg: Config, *, fixed=False, train=False):
    rtol = cfg.train_rtol if train else cfg.eval_rtol
    atol = cfg.train_atol if train else cfg.eval_atol
    if fixed:
        return odeint(model, y0, times, method='rk4',
                      options={'step_size': cfg.fixed_step_size})
    return odeint(model, y0, times, method=cfg.method, rtol=rtol, atol=atol)


def _sample_physics_states(gt, device, n_pts=256):
    flat = gt[1:].reshape(-1, 2)
    n = min(n_pts, flat.shape[0])
    idx = torch.randperm(flat.shape[0], device=device)[:n]
    return flat[idx], torch.zeros(n, device=device)


def _log_epoch(history, ep, total, data, phys, vmse, lr):
    history["epochs"].append(ep)
    history["total_loss"].append(total)
    history["data_loss"].append(data)
    history["physics_loss"].append(phys)
    history["val_mse"].append(vmse)
    history["lr"].append(lr)


def _save_history(history, log_dir):
    with open(os.path.join(log_dir, "training_history.json"), "w") as f:
        json.dump(history, f, indent=2)


# --------------------------------------------------------------------------
# Training: Structured (Adam -> LBFGS)
# --------------------------------------------------------------------------
def train_structured(cfg: Config, log_dir: str):
    device = get_device()
    os.makedirs(log_dir, exist_ok=True)

    times = torch.arange(cfg.t0, cfg.t1 + cfg.dt, cfg.dt, device=device)
    lv_true = LotkaVolterra(cfg.alpha, cfg.beta, cfg.gamma, cfg.delta).to(device)
    model = StructuredLV().to(device)
    val_z0 = get_validation_ics(device, cfg)

    with torch.no_grad():
        val_true = safe_odeint(lv_true, val_z0, times, cfg)

    history = dict(epochs=[], total_loss=[], data_loss=[], physics_loss=[],
                   val_mse=[], lr=[], params=[])
    best_loss = float('inf')

    # Phase 1: Adam
    optimizer = optim.Adam(model.parameters(), lr=cfg.structured_lr_adam,
                           weight_decay=cfg.structured_weight_decay)
    n_adam = cfg.structured_adam_iters

    for ep in range(1, n_adam + 1):
        model.train()
        z0 = sample_ic(cfg.batch_size, device, 1.0, 6.0)
        with torch.no_grad():
            gt = safe_odeint(lv_true, z0, times, cfg)
        use_fixed = ep < n_adam // 2
        try:
            pred = safe_odeint(model, z0, times, cfg, fixed=use_fixed, train=True)
        except Exception:
            pred = safe_odeint(model, z0, times, cfg, fixed=True, train=True)

        loss = relative_mse(pred, gt)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        with torch.no_grad():
            vp = safe_odeint(model, val_z0, times, cfg)
            vmse = F.mse_loss(vp, val_true).item()
        if loss.item() < best_loss:
            best_loss = loss.item()
            torch.save(model.state_dict(), os.path.join(log_dir, "best_model.pth"))

        _log_epoch(history, ep, loss.item(), loss.item(), 0.0, vmse,
                   optimizer.param_groups[0]["lr"])
        history["params"].append(model.get_params_dict())

        if ep % 100 == 0 or ep == 1:
            p = model.get_params_dict()
            print(f"[Adam {ep:04d}] loss={loss.item():.4e} val={vmse:.4e} "
                  f"a={p['alpha']:.3f} b={p['beta']:.3f} g={p['gamma']:.3f} d={p['delta']:.3f}")

    # Phase 2: LBFGS
    torch.manual_seed(42)
    lbfgs_z0 = sample_ic(128, device, 1.0, 6.0)
    with torch.no_grad():
        lbfgs_gt = safe_odeint(lv_true, lbfgs_z0, times, cfg)
    optimizer = optim.LBFGS(model.parameters(), lr=cfg.structured_lr_lbfgs,
                            max_iter=20, line_search_fn='strong_wolfe')

    for ep in range(n_adam + 1, cfg.structured_num_iters + 1):
        model.train()
        def closure():
            optimizer.zero_grad()
            p = safe_odeint(model, lbfgs_z0, times, cfg, train=True)
            l = relative_mse(p, lbfgs_gt)
            l.backward()
            return l
        try:
            optimizer.step(closure)
        except Exception:
            break

        with torch.no_grad():
            lp = safe_odeint(model, lbfgs_z0, times, cfg)
            dl = F.mse_loss(lp, lbfgs_gt).item()
            vp = safe_odeint(model, val_z0, times, cfg)
            vmse = F.mse_loss(vp, val_true).item()
        if dl < best_loss:
            best_loss = dl
            torch.save(model.state_dict(), os.path.join(log_dir, "best_model.pth"))

        _log_epoch(history, ep, dl, dl, 0.0, vmse, cfg.structured_lr_lbfgs)
        history["params"].append(model.get_params_dict())

        if ep % 100 == 0:
            p = model.get_params_dict()
            print(f"[LBFGS {ep:04d}] loss={dl:.4e} val={vmse:.4e} "
                  f"a={p['alpha']:.3f} b={p['beta']:.3f} g={p['gamma']:.3f} d={p['delta']:.3f}")

    _save_history(history, log_dir)
    return model, lv_true, times, history


# --------------------------------------------------------------------------
# Training: MLP-based (single-shooting or MIC)
# --------------------------------------------------------------------------
def train_full(cfg: Config, log_dir: str, *,
               use_pinn: bool = False, use_mic: bool = False,
               model_type: str = "mlp"):
    device = get_device()
    os.makedirs(log_dir, exist_ok=True)

    times = torch.arange(cfg.t0, cfg.t1 + cfg.dt, cfg.dt, device=device)
    T = times.shape[0]
    lv_true = LotkaVolterra(cfg.alpha, cfg.beta, cfg.gamma, cfg.delta).to(device)
    model = make_model(model_type, cfg.hidden_dim, cfg.num_layers, cfg.input_dim).to(device)

    print(f"[{log_dir}] params: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")

    optimizer = optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.num_iters, eta_min=1e-6)

    val_z0 = get_validation_ics(device, cfg)
    pw = cfg.physics_weight if use_pinn else 0.0

    history = dict(epochs=[], total_loss=[], data_loss=[], physics_loss=[], val_mse=[], lr=[])
    best_loss = float('inf')

    for ep in range(1, cfg.num_iters + 1):
        model.train()
        z0 = sample_ic(cfg.batch_size, device)

        with torch.no_grad():
            gt_full = safe_odeint(lv_true, z0, times, cfg)

        if use_mic:
            data_loss, cont_loss = _mic_forward(model, lv_true, z0, gt_full, times, T, cfg, device)
        else:
            pred_full = safe_odeint(model, z0, times, cfg, train=True)
            data_loss = relative_mse(pred_full, gt_full)
            cont_loss = torch.tensor(0.0, device=device)

        if pw > 0:
            states, t_pts = _sample_physics_states(gt_full, device)
            ploss = physics_loss(model, t_pts, states, lv_true)
        else:
            ploss = torch.tensor(0.0, device=device)

        total = data_loss + pw * ploss + cfg.mic_continuity_weight * cont_loss
        optimizer.zero_grad()
        total.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        scheduler.step()

        if total.item() < best_loss:
            best_loss = total.item()
            torch.save(model.state_dict(), os.path.join(log_dir, "best_model.pth"))

        model.eval()
        with torch.no_grad():
            vp = safe_odeint(model, val_z0, times, cfg)
            vt = safe_odeint(lv_true, val_z0, times, cfg)
            vmse = F.mse_loss(vp, vt).item()

        _log_epoch(history, ep, total.item(), data_loss.item(), ploss.item(), vmse,
                   optimizer.param_groups[0]["lr"])

        if ep % 100 == 0 or ep == 1:
            print(f"[{ep:04d}] total={total.item():.4e} data={data_loss.item():.4e} "
                  f"phys={ploss.item():.4e} val={vmse:.4e}")

    _save_history(history, log_dir)
    return model, lv_true, times, history


def _mic_forward(model, lv_true, z0, gt_full, times, T, cfg, device):
    K = cfg.mic_num_segments
    seg_len = T // K
    data_loss = torch.tensor(0.0, device=device)
    cont_loss = torch.tensor(0.0, device=device)

    for k in range(K):
        t_s = k * seg_len
        t_e = min((k + 1) * seg_len + 1, T)
        seg_times = times[t_s:t_e]
        if seg_times.shape[0] < 2:
            continue
        seg_ic = gt_full[t_s].detach()
        seg_gt = gt_full[t_s:t_e]
        seg_pred = safe_odeint(model, seg_ic, seg_times, cfg, train=True)
        data_loss = data_loss + relative_mse(seg_pred, seg_gt)

        if k > 0:
            prev_s = max(0, (k - 1) * seg_len)
            prev_times = times[prev_s:t_s + 1]
            if prev_times.shape[0] >= 2:
                prev_ic = gt_full[prev_s].detach()
                prev_pred = safe_odeint(model, prev_ic, prev_times, cfg, train=True)
                cont_loss = cont_loss + F.mse_loss(prev_pred[-1], seg_ic)

    return data_loss / K, cont_loss / max(K - 1, 1)


# --------------------------------------------------------------------------
# Training: Sliding window
# --------------------------------------------------------------------------
def train_sliding(cfg: Config, log_dir: str, *,
                  use_pinn: bool = True, use_mic: bool = True,
                  model_type: str = "mlp",
                  window_size: float = 5.0, stride: float = 2.5,
                  epochs_per_window: int = 500):
    device = get_device()
    os.makedirs(log_dir, exist_ok=True)

    times_full = torch.arange(cfg.t0, cfg.t1 + cfg.dt, cfg.dt, device=device)
    lv_true = LotkaVolterra(cfg.alpha, cfg.beta, cfg.gamma, cfg.delta).to(device)
    model = make_model(model_type, cfg.hidden_dim, cfg.num_layers, cfg.input_dim).to(device)

    optimizer = optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    val_z0 = get_validation_ics(device, cfg)
    pw = cfg.physics_weight if use_pinn else 0.0

    history = dict(epochs=[], total_loss=[], data_loss=[], physics_loss=[], val_mse=[], lr=[])
    best_loss = float('inf')
    global_ep = 0

    window_starts = np.arange(cfg.t0, cfg.t1 - window_size + stride, stride)

    for wi, t_s in enumerate(window_starts):
        t_e = min(t_s + window_size, cfg.t1)
        mask = (times_full >= t_s) & (times_full <= t_e)
        tw = times_full[mask]
        if tw.shape[0] < 5:
            continue

        for ep in range(1, epochs_per_window + 1):
            global_ep += 1
            model.train()
            z0 = sample_ic(cfg.batch_size, device)

            if t_s > cfg.t0:
                with torch.no_grad():
                    ts2s = torch.arange(cfg.t0, t_s + cfg.dt, cfg.dt, device=device)
                    z0_w = safe_odeint(lv_true, z0, ts2s, cfg)[-1]
            else:
                z0_w = z0

            with torch.no_grad():
                gt_w = safe_odeint(lv_true, z0_w, tw, cfg)
            pred_w = safe_odeint(model, z0_w, tw, cfg, train=True)

            data_loss = relative_mse(pred_w, gt_w)
            ploss = torch.tensor(0.0, device=device)
            if pw > 0:
                states, t_pts = _sample_physics_states(gt_w, device, 128)
                ploss = physics_loss(model, t_pts, states, lv_true)

            total = data_loss + pw * ploss
            optimizer.zero_grad()
            total.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            if total.item() < best_loss:
                best_loss = total.item()
                torch.save(model.state_dict(), os.path.join(log_dir, "best_model.pth"))

            vmse = float('nan')
            if ep % 100 == 0 or ep == epochs_per_window:
                model.eval()
                with torch.no_grad():
                    vp = safe_odeint(model, val_z0, times_full, cfg)
                    vt = safe_odeint(lv_true, val_z0, times_full, cfg)
                    vmse = F.mse_loss(vp, vt).item()

            _log_epoch(history, global_ep, total.item(), data_loss.item(), ploss.item(),
                       vmse, optimizer.param_groups[0]["lr"])

    _save_history(history, log_dir)
    return model, lv_true, times_full, history


# --------------------------------------------------------------------------
# Training: Expanding window (curriculum)
# --------------------------------------------------------------------------
def train_expanding(cfg: Config, log_dir: str, *,
                    use_pinn: bool = True, use_mic: bool = True,
                    model_type: str = "mlp",
                    initial_window: float = 5.0, expansion_step: float = 5.0,
                    epochs_per_stage: int = 600):
    device = get_device()
    os.makedirs(log_dir, exist_ok=True)

    times_full = torch.arange(cfg.t0, cfg.t1 + cfg.dt, cfg.dt, device=device)
    lv_true = LotkaVolterra(cfg.alpha, cfg.beta, cfg.gamma, cfg.delta).to(device)
    model = make_model(model_type, cfg.hidden_dim, cfg.num_layers, cfg.input_dim).to(device)

    total_stages = int((cfg.t1 - initial_window) / expansion_step) + 1
    optimizer = optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs_per_stage * total_stages, eta_min=1e-6)

    val_z0 = get_validation_ics(device, cfg)
    pw = cfg.physics_weight if use_pinn else 0.0

    history = dict(epochs=[], total_loss=[], data_loss=[], physics_loss=[], val_mse=[], lr=[])
    best_loss = float('inf')
    global_ep = 0

    t_ends = np.unique(np.minimum(
        np.arange(initial_window, cfg.t1 + expansion_step, expansion_step), cfg.t1))

    for si, te in enumerate(t_ends):
        ts = torch.arange(cfg.t0, te + cfg.dt, cfg.dt, device=device)

        for ep in range(1, epochs_per_stage + 1):
            global_ep += 1
            model.train()
            z0 = sample_ic(cfg.batch_size, device)

            with torch.no_grad():
                gt = safe_odeint(lv_true, z0, ts, cfg)
            pred = safe_odeint(model, z0, ts, cfg, train=True)

            data_loss = relative_mse(pred, gt)
            ploss = torch.tensor(0.0, device=device)
            if pw > 0:
                states, t_pts = _sample_physics_states(gt, device, 128)
                ploss = physics_loss(model, t_pts, states, lv_true)

            total = data_loss + pw * ploss
            optimizer.zero_grad()
            total.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            scheduler.step()

            if total.item() < best_loss:
                best_loss = total.item()
                torch.save(model.state_dict(), os.path.join(log_dir, "best_model.pth"))

            vmse = float('nan')
            if ep % 100 == 0 or ep == epochs_per_stage:
                model.eval()
                with torch.no_grad():
                    vp = safe_odeint(model, val_z0, times_full, cfg)
                    vt = safe_odeint(lv_true, val_z0, times_full, cfg)
                    vmse = F.mse_loss(vp, vt).item()

            _log_epoch(history, global_ep, total.item(), data_loss.item(), ploss.item(),
                       vmse, optimizer.param_groups[0]["lr"])

    _save_history(history, log_dir)
    return model, lv_true, times_full, history


# --------------------------------------------------------------------------
# Dispatcher
# --------------------------------------------------------------------------
def train(cfg: Config, log_dir: str, *,
          use_structured: bool = False, use_pinn: bool = False,
          use_mic: bool = False, model_type: str = "mlp",
          time_strategy: str = "full"):
    if use_structured:
        return train_structured(cfg, log_dir)
    if time_strategy == "sliding":
        return train_sliding(cfg, log_dir, use_pinn=use_pinn, use_mic=use_mic,
                             model_type=model_type)
    if time_strategy == "expanding":
        return train_expanding(cfg, log_dir, use_pinn=use_pinn, use_mic=use_mic,
                               model_type=model_type)
    return train_full(cfg, log_dir, use_pinn=use_pinn, use_mic=use_mic,
                      model_type=model_type)
