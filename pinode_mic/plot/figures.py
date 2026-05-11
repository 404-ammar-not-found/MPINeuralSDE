from __future__ import annotations

import os
import shutil
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch

from ..config import METHODS, METHOD_COMPARISON_SUBDIR, Config
from .composites import (
    plot_arch_heatmap,
    plot_hyperparam_sensitivity,
    plot_neg_handling_summary,
    plot_time_splitting_summary,
)
from .legacy import plot_legacy_ablation_categories
from .rollout import plot_phase_portrait_ax, plot_rollout_figures_from_eval
from .style import (
    COLORS,
    FIGSIZE,
    LABELS,
    PHASE_PORTRAIT_GRID_TITLES,
    PT_LEGEND,
    PT_PHASE_GRID_TITLE,
    PT_TITLE,
    PT_W_ANNOT,
    PT_W_LEGEND,
    PT_W_TICK,
    PT_W_TITLE,
    WIDE_FIG_RC,
    pretty_tag,
    savefig_tight,
)


def plot_method_comparison_subdirs(results, plots_dir, cfg: Config):
    methods = [m for m in METHODS if m in results]
    for m in methods:
        sub = METHOD_COMPARISON_SUBDIR.get(m, m)
        base = os.path.join(plots_dir, "method_comparison", sub)
        os.makedirs(base, exist_ok=True)
        plot_rollout_figures_from_eval(
            results[m]["eval"], base, cfg,
            pretty_tag("method_comparison", sub),
        )


def plot_all(
    results: dict,
    plots_dir: str,
    cfg: Config,
    logs_root: str = "./logs",
    device=None,
):
    if device is None:
        device = torch.device("cpu")
    os.makedirs(plots_dir, exist_ok=True)
    methods = [m for m in METHODS if m in results]

    # Training curves (EMA-smoothed validation MSE)
    fig, ax = plt.subplots(figsize=FIGSIZE["col"])
    _EMA_SPAN = 60
    _EMA_ALPHA = 2.0 / (_EMA_SPAN + 1.0)
    for m in methods:
        h = results[m]["history"]
        ep, val = np.array(h["ep"]), np.array(h["val_mse"])
        ok = np.isfinite(val) & (val > 0)
        if not ok.any():
            continue
        ep_ok = ep[ok]
        val_ok = val[ok]
        ema = np.empty_like(val_ok)
        ema[0] = val_ok[0]
        for k in range(1, len(val_ok)):
            ema[k] = _EMA_ALPHA * val_ok[k] + (1 - _EMA_ALPHA) * ema[k - 1]
        ax.semilogy(ep_ok, ema, color=COLORS[m], label=LABELS[m], lw=1.4)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Validation MSE (EMA)")
    ax.set_title(f"Training convergence (EMA, span ${_EMA_SPAN}$ epochs)")
    ax.legend(loc="upper right", fontsize=PT_LEGEND - 1, ncol=2)
    savefig_tight(fig, os.path.join(plots_dir, "fig_training_curves.png"), pad_inches=0.1)
    plt.close(fig)

    # Performance bar chart (3-panel: OOS / long-horizon / Hamiltonian drift)
    with mpl.rc_context(WIDE_FIG_RC):
        fig, axes = plt.subplots(1, 3, figsize=FIGSIZE["text"], sharey=False)
        x = np.arange(len(methods))
        bar_colors = [COLORS[m] for m in methods]
        bar_labels = [LABELS[m] for m in methods]
        panels = [
            ("oos_mse", "Out-of-sample MSE"),
            ("long_mse", r"Long-horizon MSE ($t=30$)"),
            ("ham_drift", "Hamiltonian drift"),
        ]
        baseline_vals = {k: results["NN"]["eval"].get(k, np.nan)
                         if "NN" in results else np.nan
                         for k, _ in panels}
        for ax, (key, ttl) in zip(axes, panels):
            vals = np.array([results[m]["eval"].get(key, np.nan) for m in methods])
            bars = ax.bar(x, vals, color=bar_colors, edgecolor="white",
                          lw=0.5, width=0.72)
            finite = np.where(np.isfinite(vals) & (vals > 0), vals, np.inf)
            if np.isfinite(finite).any():
                best_i = int(np.argmin(finite))
                bars[best_i].set_edgecolor("black")
                bars[best_i].set_linewidth(1.4)
            ax.set_xticks(x)
            ax.set_xticklabels(bar_labels, rotation=22, ha="right",
                               fontsize=PT_W_TICK - 1)
            ax.set_title(ttl, fontsize=PT_W_TITLE)
            pos = vals[np.isfinite(vals) & (vals > 0)]
            if pos.size:
                ax.set_ylim(bottom=0.0, top=float(pos.max()) * 1.25)
            base = baseline_vals.get(key, np.nan)
            for i, v in enumerate(vals):
                if not (np.isfinite(v) and v > 0):
                    continue
                if np.isfinite(base) and base > 0 and methods[i] != "NN":
                    rel = (base - v) / base * 100.0
                    annot = f"{v:.2g}\n({rel:+.0f}%)"
                else:
                    annot = f"{v:.2g}"
                ax.annotate(
                    annot, (i, v),
                    textcoords="offset points", xytext=(0, 4),
                    ha="center", fontsize=PT_W_ANNOT,
                    bbox=dict(boxstyle="round,pad=0.12", fc="white",
                              ec="none", alpha=0.85),
                )
        axes[0].set_ylabel("MSE / drift (linear)")
        savefig_tight(fig, os.path.join(plots_dir, "fig_performance_bar.png"), pad_inches=0.1)
        plt.close(fig)

    # Phase portraits (5 panels in a row)
    n = len(methods)
    with mpl.rc_context({"figure.constrained_layout.use": False}):
        fig, axes = plt.subplots(
            1, n, figsize=FIGSIZE["text_phase_row"], sharey=True, sharex=True,
        )
        if n == 1:
            axes = [axes]
        _phase_grid_lim = (-5.0, 30.0, -5.0, 30.0)
        for j, (ax, m) in enumerate(zip(axes, methods)):
            ev = results[m]["eval"]
            ttl = PHASE_PORTRAIT_GRID_TITLES.get(m, LABELS.get(m, m))
            plot_phase_portrait_ax(
                ax, ev["oos_pred"], ev["oos_true"], cfg,
                title=ttl,
                with_ylabel=(j == 0),
                phase_lim=_phase_grid_lim,
                title_fontweight=("bold" if m == "MPINODE" else None),
                title_fontsize=PT_PHASE_GRID_TITLE,
                title_pad=0.6,
            )
        fig.suptitle(
            "Phase portraits: out-of-sample initial conditions",
            y=1.0,
            fontsize=PT_TITLE,
            va="top",
        )
        fig.subplots_adjust(top=0.992, bottom=0.13, wspace=0.14)
        savefig_tight(fig, os.path.join(plots_dir, "fig_phase_portraits.png"), pad_inches=0.06)
        plt.close(fig)

    # Dynamics fidelity (1x3: long-horizon + Hamiltonian + conservation drift)
    fig, axes = plt.subplots(1, 3, figsize=FIGSIZE["text"])

    ax = axes[0]
    for m in methods:
        ev = results[m]["eval"]
        ax.semilogy(
            ev["long_err_t"], np.clip(ev["long_err_mse"], 1e-12, None),
            color=COLORS[m], label=LABELS[m], lw=1.2,
        )
    T_osc = 2 * np.pi / np.sqrt(cfg.alpha * cfg.gamma)
    for k in range(1, int(cfg.t_eval / T_osc) + 1):
        ax.axvline(k * T_osc, color="0.6", ls=":", lw=0.4, alpha=0.5)
    ax.set_xlabel(r"Prediction horizon $t$"); ax.set_ylabel("Accumulated MSE")
    ax.set_title("(a) Long-horizon forecast error", fontsize=PT_TITLE)
    ax.legend(loc="lower right", fontsize=PT_LEGEND - 1)

    ax = axes[1]
    for m in methods:
        ev = results[m]["eval"]
        ax.plot(ev["H_times"], ev["H_pred"], color=COLORS[m],
                label=LABELS[m], lw=1.1)
    ev0 = next(iter(results.values()))["eval"]
    ax.plot(ev0["H_times"], ev0["H_true"], "k--", lw=0.8,
            label="True (conserved)")
    ax.set(xlabel=r"Time $t$", ylabel=r"$H(x,y)$")
    ax.set_title("(b) Hamiltonian evolution", fontsize=PT_TITLE)
    ax.legend(fontsize=PT_LEGEND - 1, loc="best")

    ax = axes[2]
    for m in methods:
        ev = results[m]["eval"]
        rel = np.abs(ev["H_pred"] - ev["H_true"][0]) / (abs(ev["H_true"][0]) + 1e-12)
        ax.semilogy(
            ev["H_times"], np.clip(rel, 1e-14, None),
            color=COLORS[m], label=LABELS[m], lw=1.1,
        )
    ax.set(xlabel=r"Time $t$",
           ylabel=r"Relative drift $|H - H_0| / |H_0|$")
    ax.set_title("(c) Conservation drift", fontsize=PT_TITLE)
    ax.legend(fontsize=PT_LEGEND - 1, loc="best")

    savefig_tight(fig, os.path.join(plots_dir, "fig_dynamics_fidelity.png"),
                  pad_inches=0.1)
    plt.close(fig)

    for legacy in ("fig_long_horizon.png", "fig_hamiltonian.png"):
        dest = os.path.join(plots_dir, legacy)
        src = os.path.join(plots_dir, "fig_dynamics_fidelity.png")
        try:
            if os.path.lexists(dest):
                os.remove(dest)
            os.symlink(os.path.basename(src), dest)
        except OSError:
            shutil.copy2(src, dest)

    # Structured parameter convergence
    if "Structured" in results and results["Structured"]["history"].get("params"):
        h = results["Structured"]["history"]
        ep = np.array(h["ep"])
        true_p = dict(alpha=cfg.alpha, beta=cfg.beta, gamma=cfg.gamma, delta=cfg.delta)
        with mpl.rc_context(WIDE_FIG_RC):
            fig, axes = plt.subplots(1, 2, figsize=FIGSIZE["text"])
            for name, col in [("alpha", "#1f77b4"), ("beta", "#ff7f0e"),
                              ("gamma", "#2ca02c"), ("delta", "#d62728")]:
                vals = np.array([p[name] for p in h["params"]])
                axes[0].plot(ep, vals, color=col, label=fr"$\{name}$", lw=1.1)
                axes[0].axhline(true_p[name], color=col, ls="--", lw=0.5, alpha=0.55)
                rel = np.abs(vals - true_p[name]) / true_p[name]
                axes[1].semilogy(ep, np.clip(rel, 1e-12, None),
                                 color=col, label=fr"$\{name}$", lw=1.1)
            axes[0].set(xlabel="Epoch", ylabel="Value", title="Parameter convergence")
            axes[0].legend(ncol=4, fontsize=PT_W_LEGEND - 1, loc="best")
            axes[1].set(xlabel="Epoch", ylabel="Relative error", title="Recovery error")
            axes[1].legend(ncol=4, fontsize=PT_W_LEGEND - 1, loc="best")
            savefig_tight(fig, os.path.join(plots_dir, "fig_structured_params.png"), pad_inches=0.1)
            plt.close(fig)

    plot_method_comparison_subdirs(results, plots_dir, cfg)
    plot_legacy_ablation_categories(plots_dir, logs_root, cfg, device)

    with mpl.rc_context(WIDE_FIG_RC):
        plot_hyperparam_sensitivity(plots_dir, logs_dir=logs_root)
    plot_arch_heatmap(logs_root, plots_dir)
    plot_time_splitting_summary(logs_root, plots_dir)
    plot_neg_handling_summary(logs_root, plots_dir)

    print(
        f"Figures saved to {plots_dir}/ "
        f"(method_comparison/*/ + time_comparison + arch_search + neg_comparison)"
    )
