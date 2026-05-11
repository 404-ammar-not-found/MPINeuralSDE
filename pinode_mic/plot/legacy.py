from __future__ import annotations

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import torch

from ..config import Config
from ..models import LotkaVolterra, ODEFuncMLP
from ..evaluate import evaluate_model
from .style import FIGSIZE, PT_LEGEND, PT_TICK, savefig_tight, pretty_tag
from .rollout import plot_rollout_figures_from_eval


def infer_odemlp_arch(state_dict):
    ws = sorted(
        [k for k in state_dict if k.startswith("net.") and k.endswith("weight")],
        key=lambda k: int(k.split(".")[1]),
    )
    if not ws:
        raise ValueError("no net.*.weight keys in state_dict")
    return int(state_dict[ws[0]].shape[0]), len(ws)


def load_legacy_nn_ode(ckpt_path, device):
    try:
        sd = torch.load(ckpt_path, map_location=device, weights_only=True)
        h, nl = infer_odemlp_arch(sd)
        m = ODEFuncMLP(h, nl).to(device)
        m.load_state_dict(sd, strict=False)
        m.eval()
        return m
    except Exception as e:
        print(f"  [warn] could not load {ckpt_path}: {e}")
        return None


def plot_training_from_logs_json(hist_path, out_png, title):
    with open(hist_path, encoding="utf-8") as f:
        h = json.load(f)
    ep_key = "epochs" if "epochs" in h else "ep"
    if ep_key not in h:
        return
    ep = np.asarray(h[ep_key], dtype=float)
    fig, ax = plt.subplots(figsize=FIGSIZE["col"])
    series = [
        (["total_loss", "total"], "Total", "-"),
        (["data_loss", "data"], "Data", "--"),
        (["physics_loss", "phys"], "Physics", ":"),
        (["val_mse"], "Val MSE", "-."),
    ]
    for keys, label, sty in series:
        vals = next((np.asarray(h[k], dtype=float) for k in keys if k in h), None)
        if vals is None or vals.size == 0:
            continue
        n = min(len(ep), len(vals))
        ok = np.isfinite(vals[:n]) & (vals[:n] > 0)
        if ok.any():
            ax.semilogy(ep[:n][ok], vals[:n][ok], sty, label=label, lw=1.0)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss / MSE"); ax.set_title(title)
    ax.legend(ncol=2, loc="upper right", fontsize=PT_LEGEND - 1)
    savefig_tight(fig, out_png, pad_inches=0.1)
    plt.close(fig)


def _legacy_ablation_subdirs(logs_root, category):
    root = os.path.join(logs_root, category)
    if not os.path.isdir(root):
        return []
    out = []
    for name in sorted(os.listdir(root)):
        if name.startswith("."):
            continue
        p = os.path.join(root, name)
        if not os.path.isdir(p):
            continue
        if (os.path.isfile(os.path.join(p, "training_history.json"))
                or os.path.isfile(os.path.join(p, "best_model.pth"))):
            out.append(name)
    return out


def plot_legacy_ablation_categories(plots_dir, logs_root, cfg: Config, device):
    lv = LotkaVolterra(cfg.alpha, cfg.beta, cfg.gamma, cfg.delta).to(device)
    for category in ("time_comparison", "neg_comparison", "arch_search"):
        for sub in _legacy_ablation_subdirs(logs_root, category):
            log_base = os.path.join(logs_root, category, sub)
            plot_base = os.path.join(plots_dir, category, sub)
            os.makedirs(plot_base, exist_ok=True)

            hist_path = os.path.join(log_base, "training_history.json")
            if os.path.isfile(hist_path):
                plot_training_from_logs_json(
                    hist_path,
                    os.path.join(plot_base, "training.png"),
                    pretty_tag(category, sub, "training"),
                )

            ckpt_path = os.path.join(log_base, "best_model.pth")
            if not os.path.isfile(ckpt_path):
                print(f"  [ablation] {category}/{sub}: training curve only")
                continue
            model = load_legacy_nn_ode(ckpt_path, device)
            if model is None:
                continue
            try:
                ev = evaluate_model(model, lv, cfg, device)
            except Exception as e:
                print(f"  [warn] {category}/{sub}: evaluate_model failed: {e}")
                continue
            plot_rollout_figures_from_eval(
                ev, plot_base, cfg,
                title_prefix=pretty_tag(category, sub),
            )
            print(f"  [ablation] {category}/{sub} → {plot_base}")
