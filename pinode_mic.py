"""
PINODE-MIC on Lotka-Volterra — clean single-file implementation.

Five methods compared:
  NN         — plain neural ODE
  PINN       — + physics residual loss
  MIC        — + multiple initial condition curriculum
  MPINODE    — physics + MIC (proposed method)
  Structured — parametric LV with 4 learnable coefficients (UDE baseline)

Usage:
    python pinode_mic.py                    # train five main methods only (default arch in Config)
    python pinode_mic.py --ablations arch time neg
                            # 1) arch grid + time + neg ablations, 2) pick best (h,l) from arch_search,
                            # 3) train NN PINN MIC MPINODE Structured with that (h,l)
    python pinode_mic.py --ablations all    # same as: arch time neg
    python pinode_mic.py --methods MPINODE Structured
    python pinode_mic.py --replot-only      # reload logs/*/best.pth + history.json → plots (no train)

Also writes legacy ablation figures from logs/ when present:
  logs/time_comparison/*/   → plots/time_comparison/*/  (OOS grid: timeseries_oos.png)
  logs/arch_search/*/       → plots/arch_search/*/        (OOS grid: time_series_oos.png)
  logs/neg_comparison/*/    → plots/neg_comparison/*/   (OOS grid: timeseries_oos.png)
Each subdir uses training_history.json + best_model.pth (PINN-style MLP; extra keys ignored).

    python pinode_mic.py --ablations arch          # arch grid, then train five main methods
    python pinode_mic.py --ablations all --quick    # same as all (3000 ep per job)
    python pinode_mic.py --ablations arch --only-ablations   # only arch_search/ training + plots
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchdiffeq import odeint

from plot import apply_style, plot_all, plot_legacy_ablation_categories

apply_style()

METHODS = ("NN", "PINN", "MIC", "MPINODE", "Structured")

# `plots/method_comparison/<subdir>/` names (match manuscript \\includegraphics paths)
METHOD_COMPARISON_SUBDIR = {
    "NN": "NN",
    "PINN": "PINN_NN",
    "MIC": "MIC_NN",
    "MPINODE": "MIC_PINN_NN",
    "Structured": "Structured",
}

# Interior equilibrium (γ/δ, α/β) for default Lotka–Volterra parameters
def _lv_equilibrium_point(cfg: Config) -> tuple[float, float]:
    return cfg.gamma / cfg.delta, cfg.alpha / cfg.beta


# ════════════════════════════════════════════════════════════════════════
# CONFIG
# ════════════════════════════════════════════════════════════════════════


@dataclass
class Config:
    # True LV params
    alpha: float = 1.5
    beta: float = 1.0
    gamma: float = 3.0
    delta: float = 1.0

    # Time (train & val rollout on [0, t_train]; long-horizon eval uses t_eval)
    t_train: float = 30.0
    t_eval: float = 30.0
    dt: float = 0.1

    # Architecture (shared by all neural methods)
    hidden: int = 64
    layers: int = 3  # total linear layers (2 hidden + output)

    # Training budget
    n_epochs: dict = field(
        default_factory=lambda: dict(
            NN=3000,
            PINN=3000,
            MIC=3000,
            MPINODE=3000,
            Structured=3000,
        )
    )
    batch_size: int = 32
    lr_neural: float = 3e-3
    lr_structured: float = 5e-2  # 4 params → can afford aggressive lr
    grad_clip: float = 10.0

    # Loss
    physics_weight: float = 1.0
    continuity_weight: float = 1.0
    n_phys_pts: int = 256

    # MIC (multiple-shooting segments over [0, t_train])
    mic_segments: int = 3

    # IC sampling range
    ic_lo: float = 0.5
    ic_hi: float = 3.0

    # Solver
    rtol: float = 1e-5
    atol: float = 1e-7
    rtol_eval: float = 1e-8
    atol_eval: float = 1e-8
    rk4_step: float = 0.05

    # Eval ICs (paper-style benchmarks; in-sample ⊂ [0.1,3]^2, OOS stresses extrapolation)
    test_ic_in: list = field(
        default_factory=lambda: [
            [1.0, 1.0],
            [0.5, 2.0],
            [2.0, 0.5],
            [1.5, 0.1],
            [2.5, 2.2],  # in-box stand-in for illustrative [4,3] in manuscript grid
            [2.0, 1.0],
        ]
    )
    test_ic_oos: list = field(
        default_factory=lambda: [
            [0.1, 0.1],
            [0.5, 8.0],
            [3.0, 0.5],
            [10.0, 10.0],
            [6.7, 8.2],
            [15.0, 20.0],
        ]
    )
    n_val: int = 32
    seed: int = 42


# ════════════════════════════════════════════════════════════════════════
# MODELS
# ════════════════════════════════════════════════════════════════════════


class LotkaVolterra(nn.Module):
    """Ground-truth LV:  dx = αx - βxy,  dy = δxy - γy."""

    def __init__(self, a, b, g, d):
        super().__init__()
        for n, v in [("a", a), ("b", b), ("g", g), ("d", d)]:
            self.register_buffer(n, torch.tensor(v, dtype=torch.float32))

    def forward(self, t, z):
        x, y = z[..., 0], z[..., 1]
        return torch.stack(
            [self.a * x - self.b * x * y, self.d * x * y - self.g * y], dim=-1
        )


class ODEFuncMLP(nn.Module):
    """f_θ(z) — autonomous neural ODE right-hand side."""

    def __init__(self, hidden=64, layers=3):
        super().__init__()
        mods = [nn.Linear(2, hidden), nn.Tanh()]
        for _ in range(layers - 2):
            mods += [nn.Linear(hidden, hidden), nn.Tanh()]
        mods.append(nn.Linear(hidden, 2))
        self.net = nn.Sequential(*mods)
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, t, z):
        return self.net(z)


class ODEFuncMLPNegClamp(ODEFuncMLP):
    """Hard clamp on RHS (same state_dict keys as ODEFuncMLP)."""

    def forward(self, t, z):
        return torch.clamp(super().forward(t, z), -20.0, 20.0)


class ODEFuncMLPNegSoftplusSigmoid(ODEFuncMLP):
    """Bounded smooth RHS: tanh squashing (legacy folder name: neg_sigmoid)."""

    def forward(self, t, z):
        r = super().forward(t, z)
        return 18.0 * torch.tanh(r / 18.0)


class ODEFuncMLPNegSquared(ODEFuncMLP):
    """Squared-magnitude RHS with sign: r * |r| (same parameterisation as plain MLP)."""

    def forward(self, t, z):
        r = super().forward(t, z)
        return r * torch.abs(r)


_SP1 = math.log(math.exp(1.0) - 1.0)  # softplus⁻¹(1.0) ≈ 0.5413


class StructuredLV(nn.Module):
    """Parametric LV with 4 learnable coefficients via softplus (positive by construction).
    Initialized at (1,1,1,1); true values are (1.5, 1.0, 3.0, 1.0)."""

    def __init__(self):
        super().__init__()
        self.raw = nn.Parameter(torch.full((4,), _SP1))

    @property
    def coeffs(self):
        return F.softplus(self.raw)

    def params_dict(self):
        c = self.coeffs.detach()
        return dict(
            alpha=c[0].item(),
            beta=c[1].item(),
            gamma=c[2].item(),
            delta=c[3].item(),
        )

    def forward(self, t, z):
        x, y = z[..., 0], z[..., 1]
        a, b, g, d = self.coeffs
        return torch.stack([a * x - b * x * y, d * x * y - g * y], dim=-1)


# ════════════════════════════════════════════════════════════════════════
# ODE INTEGRATION HELPERS
# ════════════════════════════════════════════════════════════════════════


def integrate(model, z0, times, cfg, train=False):
    """Integrate model; dopri5 with RK4 fallback."""
    rtol = cfg.rtol if train else cfg.rtol_eval
    atol = cfg.atol if train else cfg.atol_eval
    try:
        return odeint(model, z0, times, method="dopri5", rtol=rtol, atol=atol)
    except (AssertionError, RuntimeError):
        return odeint(
            model, z0, times, method="rk4", options={"step_size": cfg.rk4_step}
        )


def make_times(cfg, t_end, device):
    return torch.arange(0, t_end + cfg.dt, cfg.dt, dtype=torch.float32, device=device)


def sample_ics(n, cfg, device):
    return torch.empty(n, 2, device=device).uniform_(cfg.ic_lo, cfg.ic_hi)


def fixed_val_ics(cfg, device):
    g = torch.Generator(device=device).manual_seed(cfg.seed)
    return cfg.ic_lo + (cfg.ic_hi - cfg.ic_lo) * torch.rand(
        cfg.n_val, 2, generator=g, device=device
    )


def hamiltonian(x, y, cfg):
    """Conserved quantity: H = δx - γ ln x + βy - α ln y."""
    x, y = np.clip(x, 1e-10, None), np.clip(y, 1e-10, None)
    return cfg.delta * x - cfg.gamma * np.log(x) + cfg.beta * y - cfg.alpha * np.log(
        y
    )


# ════════════════════════════════════════════════════════════════════════
# LOSSES
# ════════════════════════════════════════════════════════════════════════


def data_loss(pred, true):
    """Plain MSE on trajectories."""
    return F.mse_loss(pred, true)


def physics_loss(model, lv_true, cfg, device):
    """||f_θ(z) - f_true(z)||² on log-uniform phase-space samples."""
    log_pts = torch.empty(cfg.n_phys_pts, 2, device=device).uniform_(-2.0, 1.8)
    pts = torch.exp(log_pts)
    t0 = torch.zeros((), device=device)
    pred_rhs = model(t0, pts)
    with torch.no_grad():
        true_rhs = lv_true(t0, pts)
    return F.mse_loss(pred_rhs, true_rhs)


# ════════════════════════════════════════════════════════════════════════
# TRAINING
# ════════════════════════════════════════════════════════════════════════


def make_model(method, cfg):
    if method == "Structured":
        return StructuredLV()
    return ODEFuncMLP(cfg.hidden, cfg.layers)


@torch.no_grad()
def validate(model, lv_true, val_z0, times, cfg):
    model.eval()
    try:
        pred = integrate(model, val_z0, times, cfg)
        true = integrate(lv_true, val_z0, times, cfg)
        return F.mse_loss(pred, true).item()
    except Exception:
        return float("inf")


def train_method(method: str, cfg: Config, log_dir: str, device) -> dict:
    """Train one method. Returns dict with model, history, best_val."""
    assert method in METHODS
    os.makedirs(log_dir, exist_ok=True)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    use_pinn = method in ("PINN", "MPINODE")
    use_mic = method in ("MIC", "MPINODE")
    is_struct = method == "Structured"
    n_ep = cfg.n_epochs[method]

    model = make_model(method, cfg).to(device)
    lv = LotkaVolterra(cfg.alpha, cfg.beta, cfg.gamma, cfg.delta).to(device)

    lr = cfg.lr_structured if is_struct else cfg.lr_neural
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_ep, eta_min=lr * 0.1)

    times = make_times(cfg, cfg.t_train, device)
    val_z0 = fixed_val_ics(cfg, device)
    T = times.shape[0]

    pw = cfg.physics_weight if use_pinn else 0.0
    cw = cfg.continuity_weight if use_mic else 0.0

    hist = dict(ep=[], total=[], data=[], phys=[], cont=[], val_mse=[], lr=[])
    if is_struct:
        hist["params"] = []

    best_val = float("inf")
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[{method}] {n_params} params, {n_ep} epochs, lr={lr}")

    for ep in range(1, n_ep + 1):
        model.train()
        z0 = sample_ics(cfg.batch_size, cfg, device)

        # ── Forward ──────────────────────────────────────────────────
        with torch.no_grad():
            gt = integrate(lv, z0, times, cfg)  # [T, B, 2]

        if use_mic:
            # Multiple-shooting: split into K segments
            K = cfg.mic_segments
            seg_len = T // K
            d_terms, c_terms = [], []
            prev_end = None

            for k in range(K):
                ts, te = k * seg_len, min((k + 1) * seg_len + 1, T)
                seg_t = times[ts:te]
                if seg_t.shape[0] < 2:
                    continue
                seg_gt = gt[ts:te]
                seg_ic = z0 if k == 0 else prev_end.detach()
                seg_pred = integrate(model, seg_ic, seg_t, cfg, train=True)
                d_terms.append(data_loss(seg_pred, seg_gt))

                if k > 0 and prev_end is not None:
                    # Push previous segment's endpoint toward ground-truth boundary
                    c_terms.append(F.mse_loss(prev_end, seg_gt[0]))
                prev_end = seg_pred[-1]

            d_loss = torch.stack(d_terms).mean()
            c_loss = (
                torch.stack(c_terms).mean()
                if c_terms
                else torch.tensor(0.0, device=device)
            )
        else:
            # Single-shooting
            pred = integrate(model, z0, times, cfg, train=True)
            d_loss = data_loss(pred, gt)
            c_loss = torch.tensor(0.0, device=device)

        p_loss = (
            physics_loss(model, lv, cfg, device)
            if use_pinn
            else torch.tensor(0.0, device=device)
        )
        total = d_loss + pw * p_loss + cw * c_loss

        if not torch.isfinite(total):
            continue

        opt.zero_grad()
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        sched.step()

        # ── Validate ─────────────────────────────────────────────────
        vmse = validate(model, lv, val_z0, times, cfg)
        if vmse < best_val:
            best_val = vmse
            torch.save(model.state_dict(), os.path.join(log_dir, "best.pth"))

        hist["ep"].append(ep)
        hist["total"].append(total.item())
        hist["data"].append(d_loss.item())
        hist["phys"].append(p_loss.item())
        hist["cont"].append(c_loss.item())
        hist["val_mse"].append(vmse)
        hist["lr"].append(opt.param_groups[0]["lr"])
        if is_struct:
            hist["params"].append(model.params_dict())

        if ep == 1 or ep % max(1, n_ep // 10) == 0 or ep == n_ep:
            msg = (
                f"  ep {ep:5d}  tot={total.item():.3e}  data={d_loss.item():.3e}"
                f"  phys={p_loss.item():.3e}  val={vmse:.3e}"
            )
            if is_struct:
                p = model.params_dict()
                msg += (
                    f"  α={p['alpha']:.4f} β={p['beta']:.4f} "
                    f"γ={p['gamma']:.4f} δ={p['delta']:.4f}"
                )
            print(msg)

    # Restore best
    ckpt = os.path.join(log_dir, "best.pth")
    if os.path.isfile(ckpt):
        model.load_state_dict(
            torch.load(ckpt, map_location=device, weights_only=True)
        )
    model.eval()

    with open(os.path.join(log_dir, "history.json"), "w") as f:
        json.dump(hist, f)

    print(f"[{method}] done — best val_mse={best_val:.3e}\n")
    return dict(model=model, lv=lv, history=hist, best_val=best_val)


def _train_pinn_ablation(
    model: nn.Module,
    cfg: Config,
    log_dir: str,
    device,
    *,
    label: str,
    batch_loss_fn,
) -> None:
    """PINN trainer with a custom per-epoch batch loss (for time / neg ablations)."""
    os.makedirs(log_dir, exist_ok=True)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    model = model.to(device)
    lv = LotkaVolterra(cfg.alpha, cfg.beta, cfg.gamma, cfg.delta).to(device)
    n_ep = cfg.n_epochs["PINN"]
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr_neural)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=n_ep, eta_min=cfg.lr_neural * 0.1
    )
    val_times = make_times(cfg, cfg.t_train, device)
    val_z0 = fixed_val_ics(cfg, device)
    pw = cfg.physics_weight

    hist = dict(ep=[], total=[], data=[], phys=[], cont=[], val_mse=[], lr=[])
    best_val = float("inf")
    print(f"[{label}] {n_ep} epochs, lr={cfg.lr_neural}")

    for ep in range(1, n_ep + 1):
        model.train()
        total, d_loss, p_loss = batch_loss_fn(model, lv, cfg, device, ep, n_ep, pw)
        c_loss = torch.tensor(0.0, device=device)
        if not torch.isfinite(total):
            continue
        opt.zero_grad()
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        sched.step()

        vmse = validate(model, lv, val_z0, val_times, cfg)
        if vmse < best_val:
            best_val = vmse
            torch.save(model.state_dict(), os.path.join(log_dir, "best.pth"))

        hist["ep"].append(ep)
        hist["total"].append(total.item())
        hist["data"].append(d_loss.item())
        hist["phys"].append(p_loss.item())
        hist["cont"].append(c_loss.item())
        hist["val_mse"].append(vmse)
        hist["lr"].append(opt.param_groups[0]["lr"])

        if ep == 1 or ep % max(1, n_ep // 10) == 0 or ep == n_ep:
            print(
                f"  ep {ep:5d}  tot={total.item():.3e}  data={d_loss.item():.3e}  "
                f"phys={p_loss.item():.3e}  val={vmse:.3e}"
            )

    ckpt = os.path.join(log_dir, "best.pth")
    if os.path.isfile(ckpt):
        model.load_state_dict(
            torch.load(ckpt, map_location=device, weights_only=True)
        )
    model.eval()
    with open(os.path.join(log_dir, "history.json"), "w") as f:
        json.dump(hist, f)
    print(f"[{label}] done — best val_mse={best_val:.3e}\n")


def run_time_comparison_training(cfg: Config, logs_root: str, device) -> None:
    """PINN with three temporal sampling strategies → logs/time_comparison/*."""
    # Non-overlapping / full horizon [0, t_train]
    d_full = os.path.join(logs_root, "time_comparison", "time_full")
    print(f"{'=' * 60}\n  time_comparison / time_full\n{'=' * 60}")
    train_method("PINN", cfg, d_full, device)
    _save_legacy_log_bundle(d_full, device)

    # Expanding horizon curriculum
    d_exp = os.path.join(logs_root, "time_comparison", "time_expanding")
    warm = max(1, int(0.75 * cfg.n_epochs["PINN"]))
    t_min = 2.0

    def loss_expanding(model, lv, cfg, device, ep, n_ep, pw):
        frac = min(1.0, ep / warm)
        t_end = t_min + frac * (cfg.t_train - t_min)
        times = make_times(cfg, t_end, device)
        z0 = sample_ics(cfg.batch_size, cfg, device)
        with torch.no_grad():
            gt = integrate(lv, z0, times, cfg)
        pred = integrate(model, z0, times, cfg, train=True)
        d_loss = data_loss(pred, gt)
        p_loss = physics_loss(model, lv, cfg, device)
        return d_loss + pw * p_loss, d_loss, p_loss

    print(f"{'=' * 60}\n  time_comparison / time_expanding\n{'=' * 60}")
    _train_pinn_ablation(
        ODEFuncMLP(cfg.hidden, cfg.layers),
        cfg,
        d_exp,
        device,
        label="time_expanding",
        batch_loss_fn=loss_expanding,
    )
    _save_legacy_log_bundle(d_exp, device)

    # Sliding window along [0, t_train]
    window = 6.0

    def loss_sliding(model, lv, cfg, device, ep, n_ep, pw):
        full_t = make_times(cfg, cfg.t_train, device)
        t = full_t.shape[0]
        seg_pts = max(2, int(window / cfg.dt) + 1)
        max_start = max(0, t - seg_pts)
        idx = int(torch.randint(0, max_start + 1, (1,), device=device).item())
        seg_t = full_t[idx : idx + seg_pts]
        z0 = sample_ics(cfg.batch_size, cfg, device)
        with torch.no_grad():
            gt_full = integrate(lv, z0, full_t, cfg)
        seg_gt = gt_full[idx : idx + seg_pts]
        seg_ic = gt_full[idx].detach()
        pred = integrate(model, seg_ic, seg_t, cfg, train=True)
        d_loss = data_loss(pred, seg_gt)
        p_loss = physics_loss(model, lv, cfg, device)
        return d_loss + pw * p_loss, d_loss, p_loss

    d_slide = os.path.join(logs_root, "time_comparison", "time_sliding")
    print(f"{'=' * 60}\n  time_comparison / time_sliding\n{'=' * 60}")
    _train_pinn_ablation(
        ODEFuncMLP(cfg.hidden, cfg.layers),
        cfg,
        d_slide,
        device,
        label="time_sliding",
        batch_loss_fn=loss_sliding,
    )
    _save_legacy_log_bundle(d_slide, device)
    print("[time_comparison] done — time_full, time_expanding, time_sliding\n")


def run_neg_comparison_training(cfg: Config, logs_root: str, device) -> None:
    """PINN with three RHS bounding / reparam styles → logs/neg_comparison/*."""

    def make_loss():
        def batch_loss(model, lv, cfg, device, ep, n_ep, pw):
            times = make_times(cfg, cfg.t_train, device)
            z0 = sample_ics(cfg.batch_size, cfg, device)
            with torch.no_grad():
                gt = integrate(lv, z0, times, cfg)
            pred = integrate(model, z0, times, cfg, train=True)
            d_loss = data_loss(pred, gt)
            p_loss = physics_loss(model, lv, cfg, device)
            return d_loss + pw * p_loss, d_loss, p_loss

        return batch_loss

    variants = [
        ("neg_sigmoid", ODEFuncMLPNegSoftplusSigmoid(cfg.hidden, cfg.layers)),
        ("neg_squared", ODEFuncMLPNegSquared(cfg.hidden, cfg.layers)),
        ("neg_clamp", ODEFuncMLPNegClamp(cfg.hidden, cfg.layers)),
    ]
    for name, m in variants:
        log_dir = os.path.join(logs_root, "neg_comparison", name)
        print(f"{'=' * 60}\n  neg_comparison / {name}\n{'=' * 60}")
        _train_pinn_ablation(
            m, cfg, log_dir, device, label=name, batch_loss_fn=make_loss()
        )
        _save_legacy_log_bundle(log_dir, device)
    print("[neg_comparison] done — neg_sigmoid, neg_squared, neg_clamp\n")


# ════════════════════════════════════════════════════════════════════════
# EVALUATION
# ════════════════════════════════════════════════════════════════════════


@torch.no_grad()
def evaluate_model(model, lv, cfg, device) -> dict:
    """Compute headline metrics: in/OOS MSE, long-horizon MSE, Hamiltonian drift."""
    model.eval()
    t_train = make_times(cfg, cfg.t_train, device)
    t_long = make_times(cfg, cfg.t_eval, device)

    ics_in = torch.tensor(cfg.test_ic_in, dtype=torch.float32, device=device)
    ics_oos = torch.tensor(cfg.test_ic_oos, dtype=torch.float32, device=device)

    def mse(ics, times):
        p = integrate(model, ics, times, cfg)
        t = integrate(lv, ics, times, cfg)
        return F.mse_loss(p, t).item(), p.cpu(), t.cpu()

    in_mse, in_pred, in_true = mse(ics_in, t_train)
    oos_mse, oos_pred, oos_true = mse(ics_oos, t_train)
    long_mse, long_pred, long_true = mse(ics_oos, t_long)

    # Hamiltonian drift on first OOS IC
    p = integrate(model, ics_oos[:1], t_long, cfg)[:, 0].cpu().numpy()
    t = integrate(lv, ics_oos[:1], t_long, cfg)[:, 0].cpu().numpy()
    H_pred = hamiltonian(p[:, 0], p[:, 1], cfg)
    H_true = hamiltonian(t[:, 0], t[:, 1], cfg)
    H0 = H_true[0]
    rel_drift = np.abs(H_pred - H0) / (abs(H0) + 1e-12)
    mean_drift = float(rel_drift[-len(rel_drift) // 3 :].mean())

    # Long-horizon error curve (accumulated MSE at probe points)
    T = long_pred.shape[0]
    probe_idx = np.linspace(0, T - 1, 30, dtype=int)
    cum_mse = [
        F.mse_loss(long_pred[: i + 1], long_true[: i + 1]).item() for i in probe_idx
    ]
    probe_t = [t_long[i].item() for i in probe_idx]

    return dict(
        in_mse=in_mse,
        oos_mse=oos_mse,
        long_mse=long_mse,
        ham_drift=mean_drift,
        in_pred=in_pred.numpy(),
        in_true=in_true.numpy(),
        oos_pred=oos_pred.numpy(),
        oos_true=oos_true.numpy(),
        times_train=t_train.cpu().numpy(),
        times_long=t_long.cpu().numpy(),
        long_err_t=np.array(probe_t),
        long_err_mse=np.array(cum_mse),
        H_pred=H_pred,
        H_true=H_true,
        H_times=t_long.cpu().numpy(),
    )


# ════════════════════════════════════════════════════════════════════════
# RELOAD FROM CHECKPOINTS (no training)
# ════════════════════════════════════════════════════════════════════════


def _save_legacy_log_bundle(log_dir: str, device) -> None:
    """Duplicate pinode_mic checkpoints as older `best_model.pth` + `training_history.json`."""
    bp = os.path.join(log_dir, "best.pth")
    if os.path.isfile(bp):
        sd = torch.load(bp, map_location=device, weights_only=True)
        torch.save(sd, os.path.join(log_dir, "best_model.pth"))
    hp = os.path.join(log_dir, "history.json")
    if not os.path.isfile(hp):
        return
    with open(hp, encoding="utf-8") as f:
        hist = json.load(f)
    legacy = {
        "epochs": hist["ep"],
        "total_loss": hist["total"],
        "data_loss": hist["data"],
        "physics_loss": hist["phys"],
        "val_mse": hist["val_mse"],
        "lr": hist["lr"],
    }
    with open(os.path.join(log_dir, "training_history.json"), "w", encoding="utf-8") as f:
        json.dump(legacy, f, indent=2)


# Default architecture grid: (hidden, total linear layers) — matches common `h*_l*` folder names
ARCH_SEARCH_GRID = (
    (16, 2),
    (32, 2),
    (64, 2),
    (128, 2),
    (256, 2),
    (32, 3),
    (64, 3),
    (128, 3),
    (256, 3),
)


def write_arch_results_csv(logs_root: str) -> None:
    """Write logs/arch_search/arch_results.csv (hidden, layers, best val_mse per grid point)."""
    arch_root = os.path.join(logs_root, "arch_search")
    if not os.path.isdir(arch_root):
        return
    rows: list[tuple[int, int, float]] = []
    for name in sorted(os.listdir(arch_root)):
        m = re.match(r"^h(\d+)_l(\d+)$", name)
        if not m:
            continue
        hp = os.path.join(arch_root, name, "history.json")
        if not os.path.isfile(hp):
            continue
        with open(hp, encoding="utf-8") as f:
            hist = json.load(f)
        vs = [
            float(x)
            for x in hist.get("val_mse", [])
            if isinstance(x, (int, float)) and math.isfinite(x) and x > 0
        ]
        if not vs:
            continue
        rows.append((int(m.group(1)), int(m.group(2)), min(vs)))
    if not rows:
        return
    csv_path = os.path.join(arch_root, "arch_results.csv")
    lines = ["hidden,layers,val_mse\n"] + [f"{h},{nl},{vm:.6e}\n" for h, nl, vm in rows]
    with open(csv_path, "w", encoding="utf-8") as f:
        f.writelines(lines)


def best_arch_from_search(logs_root: str) -> tuple[int, int] | None:
    """Return (hidden, layers) with lowest min(val_mse) across logs/arch_search/h*_l*/."""
    arch_root = os.path.join(logs_root, "arch_search")
    if not os.path.isdir(arch_root):
        return None
    best_vm = float("inf")
    best: tuple[int, int] | None = None
    for name in os.listdir(arch_root):
        m = re.match(r"^h(\d+)_l(\d+)$", name)
        if not m:
            continue
        hp = os.path.join(arch_root, name, "history.json")
        if not os.path.isfile(hp):
            continue
        with open(hp, encoding="utf-8") as f:
            hist = json.load(f)
        vs = [
            float(x)
            for x in hist.get("val_mse", [])
            if isinstance(x, (int, float)) and math.isfinite(x) and x > 0
        ]
        if not vs:
            continue
        vm = min(vs)
        if vm < best_vm:
            best_vm = vm
            best = (int(m.group(1)), int(m.group(2)))
    return best


def run_arch_search_training(cfg: Config, logs_root: str, device) -> None:
    """Train PINN (physics-regularised MLP) for each (hidden, layers) under logs/arch_search/."""
    for h, nl in ARCH_SEARCH_GRID:
        tag = f"h{h}_l{nl}"
        log_dir = os.path.join(logs_root, "arch_search", tag)
        print(f"{'=' * 60}\n  arch_search / {tag}  (PINN, hidden={h}, layers={nl})\n{'=' * 60}")
        cfg_h = replace(cfg, hidden=h, layers=nl)
        train_method("PINN", cfg_h, log_dir, device)
        _save_legacy_log_bundle(log_dir, device)
    write_arch_results_csv(logs_root)
    print("[arch_search] done — wrote best.pth, history.json, best_model.pth, training_history.json\n")


def expand_ablation_names(names: list[str]) -> list[str]:
    """`all` → arch, time, neg in that order; preserves first-seen order otherwise."""
    expanded: list[str] = []
    for x in names:
        if x == "all":
            for y in ("arch", "time", "neg"):
                if y not in expanded:
                    expanded.append(y)
        elif x not in expanded:
            expanded.append(x)
    return expanded


def run_ablation_training(
    names: list[str],
    cfg: Config,
    logs_root: str,
    plots_dir: str,
    device,
    only_ablations: bool,
) -> None:
    """Run arch / time / neg ablation trainers."""
    expanded = expand_ablation_names(names)
    if "arch" in expanded:
        run_arch_search_training(cfg, logs_root, device)
    if "time" in expanded:
        run_time_comparison_training(cfg, logs_root, device)
    if "neg" in expanded:
        run_neg_comparison_training(cfg, logs_root, device)
    if only_ablations:
        plot_legacy_ablation_categories(plots_dir, logs_root, cfg, device)
        print(f"Plots refreshed under {plots_dir}/ (ablation categories only).\n")


def replot_results_from_logs(
    methods: tuple[str, ...], logs_dir: str, cfg: Config, device
) -> dict:
    """Load best.pth + history.json per method, run evaluate_model, return results for plot_all."""
    results: dict = {}
    lv = LotkaVolterra(cfg.alpha, cfg.beta, cfg.gamma, cfg.delta).to(device)
    for method in methods:
        log_dir = os.path.join(logs_dir, method)
        ckpt = os.path.join(log_dir, "best.pth")
        hist_path = os.path.join(log_dir, "history.json")
        if not os.path.isfile(ckpt):
            raise FileNotFoundError(
                f"Missing {ckpt} — train first or pick --logs-dir with checkpoints."
            )
        if not os.path.isfile(hist_path):
            raise FileNotFoundError(
                f"Missing {hist_path} — train first or pick --logs-dir with histories."
            )
        model = make_model(method, cfg).to(device)
        model.load_state_dict(
            torch.load(ckpt, map_location=device, weights_only=True)
        )
        model.eval()
        with open(hist_path, encoding="utf-8") as f:
            hist = json.load(f)
        print(f"[{method}] loaded best.pth + history.json → re-evaluating…")
        ev = evaluate_model(model, lv, cfg, device)
        results[method] = dict(model=model, history=hist, eval=ev)
    return results


# ════════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════════


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--methods",
        nargs="+",
        default=list(METHODS),
        choices=list(METHODS),
    )
    ap.add_argument(
        "--quick",
        action="store_true",
        help="reserved; all methods use 3000 epochs like the default config",
    )
    ap.add_argument("--logs-dir", default="./logs")
    ap.add_argument("--plots-dir", default="./plots")
    ap.add_argument(
        "--replot-only",
        action="store_true",
        help=(
            "Skip training: for each --methods entry load logs/<Method>/best.pth "
            "and history.json, re-run evaluation, then write plots/ and metrics.json."
        ),
    )
    ap.add_argument(
        "--ablations",
        nargs="+",
        default=None,
        choices=["arch", "time", "neg", "all"],
        metavar="NAME",
        help=(
            "Before the five main methods: extra training. `arch` — PINN grid under "
            "logs/arch_search/h*_l*/ (writes arch_results.csv). If `arch` is included, "
            "the five main neural methods then use the grid point with lowest min(val_mse). "
            "`time` / `neg` — PINN-only comparisons under logs/time_comparison and "
            "logs/neg_comparison. `all` = arch + time + neg."
        ),
    )
    ap.add_argument(
        "--only-ablations",
        action="store_true",
        help="With --ablations: run those jobs, refresh ablation plots, then exit.",
    )
    args = ap.parse_args()

    if args.replot_only and args.ablations:
        raise SystemExit("Cannot combine --replot-only with --ablations.")

    cfg = Config()
    # All training budgets stay at 3000 epochs (--quick does not shorten).

    # Force CPU for this toy problem — avoids MPS/dopri5 issues on Mac
    device = torch.device("cpu")
    print(f"Device: {device}\n")

    if args.ablations and not args.replot_only:
        print(f"Mode: --ablations {' '.join(args.ablations)}\n")
        run_ablation_training(
            list(args.ablations),
            cfg,
            args.logs_dir,
            args.plots_dir,
            device,
            args.only_ablations,
        )
        if args.only_ablations:
            return

        expanded = expand_ablation_names(list(args.ablations))
        if "arch" in expanded:
            picked = best_arch_from_search(args.logs_dir)
            if picked is not None:
                h, nl = picked
                cfg = replace(cfg, hidden=h, layers=nl)
                print(
                    f"[five main methods] Best arch from search → hidden={h}, layers={nl}\n"
                )

    if args.replot_only:
        print("Mode: --replot-only (no training)\n")
        results = replot_results_from_logs(tuple(args.methods), args.logs_dir, cfg, device)
    else:
        results = {}
        for method in args.methods:
            log_dir = os.path.join(args.logs_dir, method)
            print(f"{'=' * 60}\n  {method}\n{'=' * 60}")
            out = train_method(method, cfg, log_dir, device)
            ev = evaluate_model(out["model"], out["lv"], cfg, device)
            results[method] = dict(model=out["model"], history=out["history"], eval=ev)

    # Summary table
    print(f"\n{'=' * 80}")
    print(f"{'Method':<14} {'in_mse':>10} {'oos_mse':>10} {'long_mse':>12} {'H drift':>10}")
    print(f"{'-' * 80}")
    for m in args.methods:
        if m not in results:
            continue
        e = results[m]["eval"]
        print(
            f"{m:<14} {e['in_mse']:>10.3e} {e['oos_mse']:>10.3e} "
            f"{e['long_mse']:>12.3e} {e['ham_drift']:>10.3e}"
        )
    print(f"{'=' * 80}")

    # Dump metrics JSON
    metrics = {
        m: {k: results[m]["eval"][k] for k in ["in_mse", "oos_mse", "long_mse", "ham_drift"]}
        for m in args.methods
        if m in results
    }
    Path(args.logs_dir).mkdir(parents=True, exist_ok=True)
    with open(os.path.join(args.logs_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    plot_all(results, args.plots_dir, cfg, logs_root=args.logs_dir, device=device)


if __name__ == "__main__":
    main()