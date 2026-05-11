from __future__ import annotations

import json
import math
import os
import re
from dataclasses import replace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ARCH_SEARCH_GRID, METHODS, Config
from .data import fixed_val_ics, integrate, make_times, sample_ics
from .losses import data_loss, physics_loss
from .models import (
    LotkaVolterra,
    ODEFuncMLP,
    ODEFuncMLPNegClamp,
    ODEFuncMLPNegSoftplus,
    ODEFuncMLPNegSquared,
    StructuredLV,
)


def make_model(method: str, cfg: Config) -> nn.Module:
    if method == "Structured":
        return StructuredLV()
    return ODEFuncMLP(cfg.hidden, cfg.layers)


@torch.no_grad()
def validate(model, lv_true, val_z0, times, cfg: Config):
    model.eval()
    try:
        pred = integrate(model, val_z0, times, cfg)
        true = integrate(lv_true, val_z0, times, cfg)
        return F.mse_loss(pred, true).item()
    except Exception:
        return float("inf")


def train_method(method: str, cfg: Config, log_dir: str, device) -> dict:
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

        with torch.no_grad():
            gt = integrate(lv, z0, times, cfg)

        if use_mic:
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
                    c_terms.append(F.mse_loss(prev_end, seg_gt[0]))
                prev_end = seg_pred[-1]

            d_loss = torch.stack(d_terms).mean()
            c_loss = (
                torch.stack(c_terms).mean()
                if c_terms
                else torch.tensor(0.0, device=device)
            )
        else:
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


def _save_legacy_log_bundle(log_dir: str, device) -> None:
    """Duplicate checkpoints as older best_model.pth + training_history.json."""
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


def run_time_comparison_training(cfg: Config, logs_root: str, device) -> None:
    d_full = os.path.join(logs_root, "time_comparison", "time_full")
    print(f"{'=' * 60}\n  time_comparison / time_full\n{'=' * 60}")
    train_method("PINN", cfg, d_full, device)
    _save_legacy_log_bundle(d_full, device)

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
        ("neg_sigmoid", ODEFuncMLPNegSoftplus(cfg.hidden, cfg.layers)),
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


def write_arch_results_csv(logs_root: str) -> None:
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
    for h, nl in ARCH_SEARCH_GRID:
        tag = f"h{h}_l{nl}"
        log_dir = os.path.join(logs_root, "arch_search", tag)
        print(f"{'=' * 60}\n  arch_search / {tag}  (PINN, hidden={h}, layers={nl})\n{'=' * 60}")
        cfg_h = replace(cfg, hidden=h, layers=nl)
        train_method("PINN", cfg_h, log_dir, device)
        _save_legacy_log_bundle(log_dir, device)
    write_arch_results_csv(logs_root)
    print("[arch_search] done\n")


def expand_ablation_names(names: list[str]) -> list[str]:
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
    from .plot.legacy import plot_legacy_ablation_categories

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
