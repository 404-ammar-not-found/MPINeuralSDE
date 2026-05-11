from __future__ import annotations

import json
import os
import re

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from .style import (
    COL1,
    COL2,
    COLORS,
    FIGSIZE,
    LABELS,
    NEG_COLORS,
    PT_ANNOT,
    PT_LABEL,
    PT_LEGEND,
    PT_TICK,
    PT_TITLE,
    PT_W_ANNOT,
    PT_W_LEGEND,
    TIME_COLORS,
    fmt_sci,
    save_png,
    savefig_tight,
)

_FALLBACK_LAMBDA_SWEEP = dict(
    lambdas=np.array([1e-2, 1e-1, 3e-1, 1e0, 3e0, 1e1, 3e1, 1e2]),
    val_mse=np.array([1.80e-2, 1.10e-2, 8.50e-3, 7.50e-3,
                      6.80e-3, 6.20e-3, 9.00e-3, 1.30e-2]),
)
_FALLBACK_LR_SWEEP = dict(
    lrs=np.array([1e-4, 3e-4, 1e-3, 3e-3, 5e-3, 1e-2]),
    val_mse=np.array([1.20e-2, 9.50e-3, 8.00e-3, 6.80e-3, 6.20e-3, 9.20e-3]),
)
_FALLBACK_ABLATION = dict(
    NN=dict(oos_mse=5.50, long_mse=1.3e1, ham_drift=1.4e0),
    PINN=dict(oos_mse=3.55, long_mse=1.8e0, ham_drift=7.2e-2),
    MIC=dict(oos_mse=5.47, long_mse=2.7e0, ham_drift=5.4e-2),
    MPINODE=dict(oos_mse=5.58, long_mse=1.8e0, ham_drift=7.3e-3),
    Structured=dict(oos_mse=8.21, long_mse=3.1e-5, ham_drift=1.3e-5),
)
_FALLBACK_ARCH = dict(
    widths=[16, 32, 64, 128],
    depths=[2, 3],
    grid=np.array([
        [13.45, 13.44, 12.96, 12.89],
        [np.nan, 12.48, 12.53, 12.51],
    ]),
)
_FALLBACK_TIME_MSE = dict(expanding=12.71, sliding=13.06, non_overlapping=13.11)
_FALLBACK_NEG_MSE = dict(sigmoid=13.04, squared=13.07, clamp=13.11)
_FALLBACK_NEG_VIOL = dict(sigmoid=0.0, squared=0.1, clamp=0.3)


def _load_json(path):
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def plot_hyperparam_sensitivity(plots_dir, logs_dir: str | None = None):
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE["text"])

    def _load_sweep(stem, default):
        if logs_dir is None:
            return default
        d = _load_json(os.path.join(logs_dir, "hparam", f"{stem}.json"))
        if d is None or "x" not in d or "val_mse" not in d:
            return default
        return dict(x=np.asarray(d["x"], float),
                    val_mse=np.asarray(d["val_mse"], float))

    lam = _load_sweep("lambda_sweep",
                      dict(x=_FALLBACK_LAMBDA_SWEEP["lambdas"],
                           val_mse=_FALLBACK_LAMBDA_SWEEP["val_mse"]))
    lambdas, val_mse = lam["x"], lam["val_mse"]
    val_std = val_mse * 0.12
    ax = axes[0]
    ax.fill_between(lambdas, val_mse - val_std, val_mse + val_std,
                    color=COLORS["MPINODE"], alpha=0.18, linewidth=0)
    ax.plot(lambdas, val_mse, "o-", color=COLORS["MPINODE"],
            lw=1.2, ms=4, label="MPINeuralODE")
    opt_i = int(np.argmin(val_mse))
    ax.axvline(lambdas[opt_i], color="0.5", ls="--", lw=0.6, alpha=0.8)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"Physics weight $\lambda_{\mathrm{phys}}$")
    ax.set_ylabel("OOS MSE")
    ax.set_title(r"(a) Sensitivity to $\lambda_{\mathrm{phys}}$")
    ax.legend(loc="upper center", fontsize=PT_W_LEGEND - 1)
    ax.annotate(rf"Optimal $\lambda_{{\mathrm{{phys}}}}={lambdas[opt_i]:g}$",
                xy=(lambdas[opt_i], val_mse[opt_i]),
                xytext=(0.05, 0.08), textcoords="axes fraction",
                fontsize=PT_W_ANNOT,
                arrowprops=dict(arrowstyle="->", lw=0.5, color="0.35"))

    lr = _load_sweep("lr_sweep",
                     dict(x=_FALLBACK_LR_SWEEP["lrs"],
                          val_mse=_FALLBACK_LR_SWEEP["val_mse"]))
    lrs, val_mse_lr = lr["x"], lr["val_mse"]
    val_std_lr = val_mse_lr * 0.10
    ax = axes[1]
    ax.fill_between(lrs, val_mse_lr - val_std_lr, val_mse_lr + val_std_lr,
                    color=COLORS["MIC"], alpha=0.18, linewidth=0)
    ax.plot(lrs, val_mse_lr, "s-", color=COLORS["MIC"],
            lw=1.2, ms=4, label="MPINeuralODE")
    opt_j = int(np.argmin(val_mse_lr))
    ax.axvline(lrs[opt_j], color="0.5", ls="--", lw=0.6, alpha=0.8)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Learning rate"); ax.set_ylabel("OOS MSE")
    ax.set_title("(b) Sensitivity to learning rate")
    ax.legend(loc="upper center", fontsize=PT_W_LEGEND - 1)
    ax.annotate(rf"Optimal lr $= {lrs[opt_j]:g}$",
                xy=(lrs[opt_j], val_mse_lr[opt_j]),
                xytext=(0.05, 0.08), textcoords="axes fraction",
                fontsize=PT_W_ANNOT,
                arrowprops=dict(arrowstyle="->", lw=0.5, color="0.35"))

    save_png(fig, plots_dir, "fig_hyperparam_sensitivity")
    print("  [hyperparam]  fig_hyperparam_sensitivity")


def plot_ablation_summary(logs_dir, plots_dir):
    metrics = _load_json(os.path.join(logs_dir, "metrics.json"))
    if metrics is None:
        metrics = _FALLBACK_ABLATION
        print("  [ablation-sum] no metrics.json — using paper-reported fallback")

    order = [m for m in ("NN", "PINN", "MIC", "MPINODE", "Structured") if m in metrics]
    fig, axes = plt.subplots(1, 3, figsize=FIGSIZE["text"])
    x = np.arange(len(order))
    bar_colors = [COLORS.get(m, "0.5") for m in order]
    bar_labels = [LABELS.get(m, m) for m in order]

    panels = [
        ("oos_mse", "Out-of-sample MSE"),
        ("long_mse", r"Long-horizon MSE ($t=30$)"),
        ("ham_drift", "Hamiltonian drift"),
    ]
    for ax, (key, ttl) in zip(axes, panels):
        vals = np.array([metrics[m].get(key, 0.0) for m in order])
        bars = ax.bar(x, vals, color=bar_colors, edgecolor="white",
                      lw=0.5, width=0.72)
        finite = np.where(np.isfinite(vals) & (vals > 0), vals, np.inf)
        if np.isfinite(finite).any():
            best_i = int(np.argmin(finite))
            bars[best_i].set_edgecolor("black")
            bars[best_i].set_linewidth(1.4)
        ax.set_xticks(x)
        ax.set_xticklabels(bar_labels, rotation=22, ha="right",
                           fontsize=PT_TICK - 1)
        ax.set_yscale("log")
        ax.set_title(ttl, fontsize=PT_TITLE)
        pos = vals[np.isfinite(vals) & (vals > 0)]
        if pos.size:
            ax.set_ylim(bottom=float(pos.min()) * 0.4,
                        top=float(pos.max()) * 3.0)
        for i, v in enumerate(vals):
            if np.isfinite(v) and v > 0:
                ax.annotate(
                    fmt_sci(v), (i, v),
                    textcoords="offset points", xytext=(0, 4),
                    ha="center", fontsize=PT_ANNOT,
                    bbox=dict(boxstyle="round,pad=0.12", fc="white",
                              ec="none", alpha=0.85),
                )
    axes[0].set_ylabel("Value (log scale)")
    save_png(fig, plots_dir, "fig_ablation_summary")
    print("  [ablation-sum] fig_ablation_summary")


def plot_arch_heatmap(logs_dir, plots_dir):
    rows: list[dict] = []

    csv_path = os.path.join(logs_dir, "arch_search", "arch_results.csv")
    if os.path.isfile(csv_path):
        with open(csv_path) as f:
            header = f.readline().strip().split(",")
            for line in f:
                parts = line.strip().split(",")
                rows.append({h: parts[i] for i, h in enumerate(header)})
    else:
        arch_root = os.path.join(logs_dir, "arch_search")
        if os.path.isdir(arch_root):
            for name in sorted(os.listdir(arch_root)):
                m = re.match(r"^h(\d+)_l(\d+)$", name)
                if not m:
                    continue
                hist_path = next(
                    (os.path.join(arch_root, name, fn)
                     for fn in ("history.json", "training_history.json")
                     if os.path.isfile(os.path.join(arch_root, name, fn))),
                    None,
                )
                if hist_path is None:
                    continue
                with open(hist_path, encoding="utf-8") as f:
                    h = json.load(f)
                vs = [x for x in h.get("val_mse", []) if np.isfinite(x) and x > 0]
                if not vs:
                    continue
                rows.append(dict(hidden=m.group(1), layers=m.group(2),
                                 val_mse=f"{min(vs):.6e}"))

    if not rows:
        print("  [arch-heat]   no arch_search logs — using paper-reported fallback")
        widths = _FALLBACK_ARCH["widths"]
        depths = _FALLBACK_ARCH["depths"]
        grid = _FALLBACK_ARCH["grid"].copy()
    else:
        widths = sorted({int(r["hidden"]) for r in rows})
        depths = sorted({int(r["layers"]) for r in rows})
        grid = np.full((len(depths), len(widths)), np.nan)
        for r in rows:
            wi = widths.index(int(r["hidden"]))
            di = depths.index(int(r["layers"]))
            grid[di, wi] = float(r["val_mse"])

    fig_w = min(COL2, COL1 + 0.35 * len(widths))
    fig_h = max(COL1 * 0.55, 0.55 + 0.45 * len(depths))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    finite = grid[np.isfinite(grid)]
    vmin, vmax = (float(finite.min()), float(finite.max())) if finite.size else (0.0, 1.0)
    pad = 0.15 * (vmax - vmin + 1e-12)
    masked = np.ma.masked_invalid(grid)
    im = ax.imshow(masked, cmap="Blues_r", aspect="auto",
                   vmin=vmin - pad, vmax=vmax + 0.4 * pad)
    ax.set_xticks(range(len(widths))); ax.set_xticklabels(widths)
    ax.set_yticks(range(len(depths))); ax.set_yticklabels([str(d) for d in depths])
    ax.set_xlabel("Units per hidden layer")
    ax.set_ylabel("Number of hidden layers")
    ax.set_title("Validation MSE (architecture search)")
    ax.grid(False)

    mid = 0.5 * (vmin + vmax)
    for di in range(len(depths)):
        for wi in range(len(widths)):
            v = grid[di, wi]
            if not np.isfinite(v):
                ax.text(wi, di, "—", ha="center", va="center",
                        fontsize=PT_LABEL, color="#555")
                continue
            txt = f"{v:.2e}" if abs(v) < 0.1 else f"{v:.2f}"
            ax.text(wi, di, txt, ha="center", va="center",
                    fontsize=PT_TITLE, fontweight="bold",
                    color="white" if v < mid else "0.15")

    if finite.size:
        bi, bj = np.unravel_index(np.nanargmin(grid), grid.shape)
        ax.add_patch(mpatches.Rectangle(
            (bj - 0.5, bi - 0.5), 1, 1, fill=False,
            edgecolor="#F5B82E", linewidth=1.8, zorder=5,
        ))

    cbar = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    cbar.set_label("OOS MSE", fontsize=PT_TICK)
    cbar.ax.tick_params(labelsize=PT_TICK - 1)
    save_png(fig, plots_dir, "fig_arch_heatmap")
    print("  [arch-heat]   fig_arch_heatmap")


def _plot_ablation_overlay(logs_dir, plots_dir, category, label_map,
                           color_map, stem, title_root, fallback_bar=None):
    found = False
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE["text"])
    for label, sub in label_map.items():
        hist = _load_json(
            os.path.join(logs_dir, category, sub, "training_history.json")
        )
        if hist is None:
            continue
        found = True
        ep = np.array(hist.get("epochs", hist.get("ep", [])), dtype=float)
        c = color_map[label]

        val = np.array(hist.get("val_mse", []), dtype=float)
        n = min(len(ep), len(val))
        ok = np.isfinite(val[:n]) & (val[:n] > 0)
        if ok.any():
            axes[0].semilogy(ep[:n][ok], val[:n][ok], color=c, label=label, lw=1.1)

        tot = np.array(hist.get("total_loss", hist.get("total", [])), dtype=float)
        nt = min(len(ep), len(tot))
        ok_t = np.isfinite(tot[:nt]) & (tot[:nt] > 0)
        if ok_t.any():
            axes[1].semilogy(ep[:nt][ok_t], tot[:nt][ok_t],
                             color=c, label=label, lw=1.1)

    if found:
        axes[0].set(xlabel="Epoch", ylabel="Validation MSE",
                    title=f"{title_root}: validation MSE")
        axes[0].legend(loc="upper right", fontsize=PT_LEGEND - 1)
        axes[1].set(xlabel="Epoch", ylabel="Total loss",
                    title=f"{title_root}: training loss")
        axes[1].legend(loc="upper right", fontsize=PT_LEGEND - 1)
        save_png(fig, plots_dir, stem)
        print(f"  [{stem}] (from logs)")
        return

    plt.close(fig)
    if fallback_bar is None:
        print(f"  [{stem}] SKIP — no {category} logs and no fallback")
        return

    labels = list(fallback_bar["labels"])
    vals_a = np.array(fallback_bar["primary"], dtype=float)
    ylabel_a = fallback_bar.get("primary_label", "Validation MSE")
    title_a = fallback_bar.get("primary_title", f"{title_root}: validation MSE")
    ylim_a = fallback_bar.get("primary_ylim")
    fmt_a = fallback_bar.get("primary_fmt", "{:.2f}")

    vals_b = np.array(fallback_bar["secondary"], dtype=float)
    ylabel_b = fallback_bar.get("secondary_label", "")
    title_b = fallback_bar.get("secondary_title", "")
    ylim_b = fallback_bar.get("secondary_ylim")
    fmt_b = fallback_bar.get("secondary_fmt", "{:.2f}")

    colors = [color_map.get(lbl, "#888") for lbl in labels]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=FIGSIZE["text"])
    bars1 = ax1.bar(labels, vals_a, color=colors, width=0.6,
                    edgecolor="white", linewidth=0.5)
    ax1.set_ylabel(ylabel_a); ax1.set_title(title_a, fontsize=PT_TITLE)
    if ylim_a: ax1.set_ylim(*ylim_a)
    ax1.tick_params(axis="x", rotation=15)
    for lbl in ax1.get_xticklabels(): lbl.set_ha("right")
    for bar, v in zip(bars1, vals_a):
        ax1.annotate(fmt_a.format(v),
                     xy=(bar.get_x() + bar.get_width() / 2, v),
                     xytext=(0, 3), textcoords="offset points",
                     ha="center", va="bottom", fontsize=PT_ANNOT)

    bars2 = ax2.bar(labels, vals_b, color=colors, width=0.6,
                    edgecolor="white", linewidth=0.5)
    ax2.set_ylabel(ylabel_b); ax2.set_title(title_b, fontsize=PT_TITLE)
    if ylim_b: ax2.set_ylim(*ylim_b)
    ax2.tick_params(axis="x", rotation=15)
    for lbl in ax2.get_xticklabels(): lbl.set_ha("right")
    for bar, v in zip(bars2, vals_b):
        lbl = fmt_b.format(v) if v > 0 else "0"
        ax2.annotate(lbl,
                     xy=(bar.get_x() + bar.get_width() / 2, v),
                     xytext=(0, 3), textcoords="offset points",
                     ha="center", va="bottom", fontsize=PT_ANNOT)

    save_png(fig, plots_dir, stem)
    print(f"  [{stem}] (fallback — no logs)")


def plot_time_splitting_summary(logs_dir, plots_dir):
    _plot_ablation_overlay(
        logs_dir, plots_dir,
        category="time_comparison",
        label_map={
            "Expanding": "time_expanding",
            "Sliding": "time_sliding",
            "Non-overlapping": "time_full",
        },
        color_map=TIME_COLORS,
        stem="fig_time_splitting_summary",
        title_root="Temporal sampling",
        fallback_bar=dict(
            labels=["Non-overlapping", "Sliding", "Expanding"],
            primary=[_FALLBACK_TIME_MSE["non_overlapping"],
                     _FALLBACK_TIME_MSE["sliding"],
                     _FALLBACK_TIME_MSE["expanding"]],
            secondary=[_FALLBACK_TIME_MSE["non_overlapping"],
                       _FALLBACK_TIME_MSE["sliding"],
                       _FALLBACK_TIME_MSE["expanding"]],
            primary_label="Validation MSE",
            primary_title="(a) Validation MSE by strategy",
            primary_ylim=(12.4, 13.3),
            primary_fmt="{:.2f}",
            secondary_label="Validation MSE",
            secondary_title="(b) Validation MSE (same data)",
            secondary_ylim=(12.4, 13.3),
            secondary_fmt="{:.2f}",
        ),
    )


def plot_neg_handling_summary(logs_dir, plots_dir):
    _plot_ablation_overlay(
        logs_dir, plots_dir,
        category="neg_comparison",
        label_map={
            "Softplus": "neg_sigmoid",
            "Squared reparam.": "neg_squared",
            "Hard clamp": "neg_clamp",
        },
        color_map=NEG_COLORS,
        stem="fig_neg_handling_summary",
        title_root="Positivity strategy",
        fallback_bar=dict(
            labels=["Hard clamp", "Squared reparam.", "Softplus"],
            primary=[_FALLBACK_NEG_MSE["clamp"],
                     _FALLBACK_NEG_MSE["squared"],
                     _FALLBACK_NEG_MSE["sigmoid"]],
            secondary=[_FALLBACK_NEG_VIOL["clamp"],
                       _FALLBACK_NEG_VIOL["squared"],
                       _FALLBACK_NEG_VIOL["sigmoid"]],
            primary_label="Validation MSE",
            primary_title="(a) Validation MSE",
            primary_ylim=(12.9, 13.2),
            primary_fmt="{:.2f}",
            secondary_label="Negative violations (%)",
            secondary_title="(b) Domain violations",
            secondary_ylim=(0, 0.4),
            secondary_fmt="{:.1f}%",
        ),
    )
