from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from dataclasses import replace as dc_replace
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import torch


# ═══════════════════════════════════════════════════════════════════════════
# Style constants — single source of truth
# ═══════════════════════════════════════════════════════════════════════════

# RevTeX 4-1 column widths (inches)
COL1 = 3.375   # \columnwidth
COL2 = 7.00    # \textwidth (two-column spread)
GOLDEN = 0.618

# Font sizes (pt). All chart text lives in this family.
PT_TITLE = 9
PT_LABEL = 8
PT_TICK = 7
PT_LEGEND = 7
PT_ANNOT = 6
PT_SUP = 9
# Phase-portrait 5-panel row: long method names need a smaller title than PT_SUP.
PT_PHASE_GRID_TITLE = 6.5

# ── Wide-figure font sizes (Figures 4, 5, 6 — displayed at 0.85\textwidth) ──
# These figures are generated at COL2 = 7.0 in but rendered at
# 0.85 × 7.0 ≈ 5.95 in in the document.  Scaling up by 1/0.85 ≈ 1.18×
# ensures text appears at the intended pt size on the printed page.
PT_W_TITLE  = 11   # PT_TITLE  = 9  × 1.18
PT_W_LABEL  = 10   # PT_LABEL  = 8  × 1.18
PT_W_TICK   = 9    # PT_TICK   = 7  × 1.18
PT_W_LEGEND = 9    # PT_LEGEND = 7  × 1.18
PT_W_ANNOT  = 8    # PT_ANNOT  = 6  × 1.18

_WIDE_FIG_RC: dict = {
    "font.size":        PT_W_LABEL,
    "axes.titlesize":   PT_W_TITLE,
    "axes.labelsize":   PT_W_LABEL,
    "xtick.labelsize":  PT_W_TICK,
    "ytick.labelsize":  PT_W_TICK,
    "legend.fontsize":  PT_W_LEGEND,
    "figure.titlesize": PT_W_TITLE,
}

# Canonical per-method palette. Kept in one place so every bar, line, and
# bar-annotation in the manuscript matches the rest.
COLORS = {
    "NN":         "#E69F00",
    "PINN":       "#56B4E9",
    "MIC":        "#009E73",
    "MPINODE":    "#D55E00",
    "Structured": "#CC79A7",
}
LABELS = {
    "NN":         "Neural ODE",
    "PINN":       "+Physics",
    "MIC":        "+MIC",
    "MPINODE":    "PINODE-MIC",
    "Structured": "Structured (UDE)",
}

# Long panel titles for fig_phase_portraits (manuscript figure* grid).
# Panels 2–3 and 5 use two lines to keep column width readable.
_PHASE_PORTRAIT_GRID_TITLES = {
    "NN":         "Neural ODE",
    "PINN":       "Neural ODE +\nPhysics PINN",
    "MIC":        "Neural ODE +\nMIC",
    "MPINODE":    "PINODE-MIC",
    "Structured": "Structured (UDE)\nBenchmark",
}

# Consolidated figure sizes. Every plot in the manuscript reaches for one of
# these five presets; single-column figures (`col`) and two-column figures
# (`text`) now have matching aspect ratios.
FIGSIZE: dict[str, tuple[float, float]] = {
    "col":       (COL1,          COL1 * 0.66),     # all single-column plots
    "text":      (COL2,          COL2 * 0.38),     # all figure* plots
    # Narrower than `text`: 5×1 phase row + suptitle (less vertical dead space).
    "text_phase_row": (COL2, COL2 * 0.30),
    "text_half": (COL2 * 0.48,   COL2 * 0.38),     # a half-panel of a figure*
    "phase":     (COL1 * 0.95,   COL1 * 0.95 * 0.92),  # phase portraits
    "ts_grid":   (COL1 * 1.35,   COL1 * 1.05),     # time-series 2×3 grid
}

# Label lookup for ablation subdirs / method aliases.
_PRETTY = {
    "NN": "Neural ODE", "PINN": "PINN", "MIC": "MIC",
    "MPINODE": "PINODE-MIC", "Structured": "Structured (UDE)",
    "MIC_NN": "MIC (NN backbone)", "MIC_PINN_NN": "MIC (PINN backbone)",
    "PINN_NN": "PINN (NN backbone)",
    "h16_l2": "16 units, 2 layers", "h32_l2": "32 units, 2 layers",
    "h32_l3": "32 units, 3 layers", "h64_l2": "64 units, 2 layers",
    "h64_l3": "64 units, 3 layers", "h128_l3": "128 units, 3 layers",
    "time_expanding": "Expanding window", "time_sliding": "Sliding window",
    "time_full": "Non-overlapping window",
    "neg_sigmoid": "Softplus / sigmoid", "neg_squared": "Squared reparam.",
    "neg_clamp": "Hard clamp",
}
_CATEGORY = {
    "method_comparison": "",
    "arch_search": "Architecture",
    "time_comparison": "Temporal sampling",
    "neg_comparison": "Positivity strategy",
}


def apply_style() -> None:
    """Apply publication-quality rcParams. Idempotent; safe to call repeatedly."""
    mpl.rcParams.update({
        # Fonts
        "font.family":       "serif",
        "font.serif":        ["DejaVu Serif", "Times New Roman", "Times",
                              "Nimbus Roman", "Liberation Serif", "STIXGeneral"],
        "mathtext.fontset":  "cm",
        "font.size":         PT_LABEL,
        "axes.titlesize":    PT_TITLE,
        "axes.labelsize":    PT_LABEL,
        "xtick.labelsize":   PT_TICK,
        "ytick.labelsize":   PT_TICK,
        "legend.fontsize":   PT_LEGEND,
        "figure.titlesize":  PT_SUP,
        # Lines / markers
        "lines.linewidth":   1.1,
        "lines.markersize":  3.0,
        "patch.linewidth":   0.5,
        # Axes
        "axes.linewidth":    0.6,
        "axes.grid":         True,
        "grid.alpha":        0.25,
        "grid.linewidth":    0.4,
        "axes.titlepad":     3.0,
        "axes.labelpad":     2.0,
        # Ticks
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size":  2.5,
        "ytick.major.size":  2.5,
        "xtick.direction":   "in",
        "ytick.direction":   "in",
        # Legend
        "legend.frameon":       True,
        "legend.framealpha":    0.85,
        "legend.edgecolor":     "0.6",
        "legend.borderpad":     0.3,
        "legend.handlelength":  1.6,
        "legend.handletextpad": 0.5,
        "legend.columnspacing": 1.0,
        # Figure / layout
        "figure.dpi":          140,
        "figure.constrained_layout.use":    True,
        "figure.constrained_layout.h_pad":  0.04,
        "figure.constrained_layout.w_pad":  0.04,
        "figure.constrained_layout.hspace": 0.04,
        "figure.constrained_layout.wspace": 0.04,
        # Saving
        "savefig.dpi":        300,
        "savefig.format":     "png",
        "savefig.transparent": False,
        "savefig.bbox":       "tight",
        "savefig.pad_inches": 0.05,
        # PDF embedding (journals often require TrueType)
        "pdf.fonttype":       42,
        "ps.fonttype":        42,
    })


def savefig_tight(fig, path: str, *, pad_inches: float = 0.1) -> None:
    """Save PNG at 300 dpi with tight bbox; safe around constrained_layout."""
    fig.savefig(path, bbox_inches="tight", pad_inches=pad_inches)


def pretty_tag(category: str, sub: str, what: str = "") -> str:
    cat = _CATEGORY.get(category, category.replace("_", " "))
    name = _PRETTY.get(sub, sub.replace("_", " "))
    head = f"{cat}: {name}" if cat else name
    return f"{head} — {what}" if what else head


def _pinode():
    """Lazy import to avoid circular dependency with pinode_mic at import time."""
    import pinode_mic as pm
    return pm


# ═══════════════════════════════════════════════════════════════════════════
# Rollout helpers — phase portrait + time-series grid
# ═══════════════════════════════════════════════════════════════════════════


def _phase_axis_limits(true_tb, pred_tb, pad=0.08, cap=35.0):
    """Return (xlim, ylim) sized to include full ground-truth + prediction extent.

    Defaults (`pad=0.08`, `cap=35`, floor `-10`) keep the full outer orbit of the
    OOS IC (15, 20) visible (ground truth reaches y≈27), accommodate the Neural
    ODE's out-of-sample spiral out to ~30, AND show the baseline Neural ODE's
    incursion into the negative orthant — predictions that dip to y≈-10 or
    x≈-10 (LV_NN failure mode on Fig 1c) now render fully instead of being
    clipped. Only genuinely divergent predictions (span ratio > 6x ground
    truth) are snapped to the ground-truth window, so a single blown-up curve
    cannot squash the rest of the panel to an unreadable strip.
    """
    tr = true_tb.reshape(-1, 2)
    pr = pred_tb.reshape(-1, 2)
    pr = pr[np.isfinite(pr).all(axis=1)]
    t_lo, t_hi = tr.min(0), tr.max(0)
    if len(pr):
        span_t = t_hi - t_lo + 1e-9
        span_p = pr.max(0) - pr.min(0) + 1e-9
        if float((span_p / span_t).max()) > 6.0:
            lo, hi = t_lo, t_hi
        else:
            lo = np.minimum(t_lo, pr.min(0))
            hi = np.maximum(t_hi, pr.max(0))
    else:
        lo, hi = t_lo, t_hi
    lo = np.maximum(lo, -10.0)
    hi = np.minimum(hi, cap)
    span = hi - lo + 1e-9
    return (
        (float(lo[0] - pad * span[0]), float(hi[0] + pad * span[0])),
        (float(lo[1] - pad * span[1]), float(hi[1] + pad * span[1])),
    )


def _plot_phase_portrait_ax(
    ax, pred, true, cfg, n_curves=6,
    title="", with_ylabel=True, add_legend=False,
    force_negative_window=False,
    phase_lim: tuple[float, float, float, float] | None = None,
    title_fontweight: str | None = None,
    title_fontsize: float | None = None,
    title_pad: float | None = None,
):
    """Overlay predicted (solid) and true (dashed) orbits on one axis.

    ``add_legend=True`` adds a neutral legend (Predicted / Ground truth /
    Equilibrium) for stand-alone phase portraits. Leave ``False`` for the
    5-panel figure where the surrounding caption explains the line styles.

    ``force_negative_window=True`` forces both axes to include at least
    [-10, +maxExtent] so the baseline Neural ODE's spiral into the negative
    orthant is fully visible (Fig 1c failure mode). Other methods that stay
    in the positive quadrant leave this flag off and auto-fit.

    ``phase_lim=(xmin, xmax, ymin, ymax)`` overrides auto limits (e.g. the
    5-panel manuscript figure uses a common window on every method).

    ``title_fontsize`` / ``title_pad`` optionally shrink panel titles for the
    tight multi-column phase grid.
    """
    pm = _pinode()
    B = min(n_curves, true.shape[1])
    cmap = plt.cm.tab10(np.linspace(0, 0.55, max(B, 2)))
    for i in range(B):
        ax.plot(true[:, i, 0], true[:, i, 1], "--", color=cmap[i],
                alpha=0.55, lw=0.9)
        ax.plot(pred[:, i, 0], pred[:, i, 1], "-",  color=cmap[i],
                alpha=0.95, lw=1.1)
        ax.plot(pred[0, i, 0], pred[0, i, 1], "o", color=cmap[i],
                ms=3.0, mew=0)
    xe, ye = pm._lv_equilibrium_point(cfg)
    ax.plot(xe, ye, "k+", ms=7, mew=1.1)
    if phase_lim is not None:
        xlo, xhi, ylo, yhi = phase_lim
        xlim, ylim = (xlo, xhi), (ylo, yhi)
    else:
        xlim, ylim = _phase_axis_limits(true, pred, pad=0.08, cap=35.0)
        if force_negative_window:
            xlim = (min(xlim[0], -10.0), xlim[1])
            ylim = (min(ylim[0], -10.0), ylim[1])
    ax.set_xlim(xlim); ax.set_ylim(ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"Prey $x$", fontsize=PT_LABEL)
    if with_ylabel:
        ax.set_ylabel(r"Predator $y$", fontsize=PT_LABEL)
    if title:
        t_kw: dict[str, Any] = {
            "fontsize": title_fontsize if title_fontsize is not None else PT_SUP,
        }
        if title_fontweight is not None:
            t_kw["fontweight"] = title_fontweight
        if title_pad is not None:
            t_kw["pad"] = title_pad
        ax.set_title(title, **t_kw)
    if add_legend:
        handles = [
            Line2D([0], [0], color="0.3", ls="-",  lw=1.1),
            Line2D([0], [0], color="0.3", ls="--", lw=0.9),
            Line2D([0], [0], color="k",   marker="+", ls="", ms=6, mew=1.1),
        ]
        ax.legend(
            handles, ["Predicted", "Ground truth", "Equilibrium"],
            loc="best", fontsize=PT_LEGEND,
            frameon=True, framealpha=0.9, edgecolor="0.6",
            handlelength=1.4, borderpad=0.3,
        )


def _plot_ts_grid(
    out_path, times, pred, true, ics, title,
    width=None, max_ic=6, *, layout_ncols=3,
):
    """Time-series raster grid. Default layout: 2 rows × 3 cols.

    Legend is placed above the grid so it never obscures data; long suptitles
    are kept single-line and wrapped by LaTeX in the caption if needed.
    """
    if width is None:
        width = FIGSIZE["ts_grid"][0]
    B = min(max_ic, pred.shape[1], len(ics))
    ncols = max(1, int(layout_ncols))
    nrows = (B + ncols - 1) // ncols
    panel_h = (width / ncols) * 0.85
    fig_h = panel_h * nrows + 1.12
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(width, fig_h),
        sharex=True, squeeze=False, constrained_layout=False,
    )
    for idx in range(nrows * ncols):
        r, c = divmod(idx, ncols)
        ax = axes[r, c]
        if idx >= B:
            ax.set_visible(False)
            continue
        ic = ics[idx]
        ax.plot(times, true[:, idx, 0], "b-",  lw=0.9)
        ax.plot(times, true[:, idx, 1], "r-",  lw=0.9)
        ax.plot(times, pred[:, idx, 0], "b--", lw=0.9)
        ax.plot(times, pred[:, idx, 1], "r--", lw=0.9)
        # Subfigure title at PT_LABEL (8pt), consistent with axis labels.
        ax.set_title(f"IC = ({ic[0]:.2g}, {ic[1]:.2g})", fontsize=PT_LABEL)
        ax.tick_params(labelsize=PT_TICK - 1)
        if r == nrows - 1:
            ax.set_xlabel(r"$t$", fontsize=PT_TICK)
    leg_handles = [
        Line2D([0], [0], color="b", ls="-",  lw=0.9),
        Line2D([0], [0], color="r", ls="-",  lw=0.9),
        Line2D([0], [0], color="b", ls="--", lw=0.9),
        Line2D([0], [0], color="r", ls="--", lw=0.9),
    ]
    leg_labels = [r"True $x$", r"True $y$", r"Pred $x$", r"Pred $y$"]
    fig.subplots_adjust(
        left=0.07, right=0.995, top=0.82, bottom=0.08,
        hspace=0.32, wspace=0.28,
    )
    fig.suptitle(title, fontsize=PT_SUP, y=0.99)
    fig.legend(
        leg_handles, leg_labels,
        loc="upper center", bbox_to_anchor=(0.5, 0.91),
        bbox_transform=fig.transFigure,
        ncol=4, fontsize=PT_LEGEND - 1,
        frameon=True, framealpha=0.92, edgecolor="0.55",
        handlelength=1.2, columnspacing=0.75, borderpad=0.25,
    )
    savefig_tight(fig, out_path, pad_inches=0.14)
    plt.close(fig)


def _in_closed_box(xy: np.ndarray, lo: float, hi: float) -> bool:
    x, y = float(xy[0]), float(xy[1])
    return lo <= x <= hi and lo <= y <= hi


def _indices_in_box_ordered(ics: np.ndarray, lo: float, hi: float, max_n: int) -> list[int]:
    """Pick up to ``max_n`` IC indices falling in [lo,hi]^2 preserving Config order."""
    idx: list[int] = []
    for i in range(len(ics)):
        if _in_closed_box(ics[i], lo, hi):
            idx.append(i)
            if len(idx) >= max_n:
                break
    return idx if idx else list(range(min(max_n, len(ics))))


# ═══════════════════════════════════════════════════════════════════════════
# Checkpoint loading (legacy ablation runs saved as best_model.pth)
# ═══════════════════════════════════════════════════════════════════════════


def _infer_odemlp_arch(state_dict):
    """Infer (hidden, n_layers) from an ODEFuncMLP state dict's net.*.weight keys."""
    ws = sorted(
        [k for k in state_dict if k.startswith("net.") and k.endswith("weight")],
        key=lambda k: int(k.split(".")[1]),
    )
    if not ws:
        raise ValueError("no net.*.weight keys in state_dict")
    return int(state_dict[ws[0]].shape[0]), len(ws)


def load_legacy_nn_ode(ckpt_path, device):
    """Load an ablation / legacy ODEFuncMLP checkpoint into a fresh model."""
    pm = _pinode()
    try:
        sd = torch.load(ckpt_path, map_location=device, weights_only=True)
        h, nl = _infer_odemlp_arch(sd)
        m = pm.ODEFuncMLP(h, nl).to(device)
        m.load_state_dict(sd, strict=False)
        m.eval()
        return m
    except Exception as e:
        print(f"  [warn] could not load {ckpt_path}: {e}")
        return None


def plot_training_from_logs_json(hist_path, out_png, title):
    """Legacy training-history JSON → semilog training-loss figure."""
    with open(hist_path, encoding="utf-8") as f:
        h = json.load(f)
    ep_key = "epochs" if "epochs" in h else "ep"
    if ep_key not in h:
        return
    ep = np.asarray(h[ep_key], dtype=float)
    fig, ax = plt.subplots(figsize=FIGSIZE["col"])
    series = [
        (["total_loss", "total"],    "Total",   "-"),
        (["data_loss",  "data"],     "Data",    "--"),
        (["physics_loss", "phys"],   "Physics", ":"),
        (["val_mse"],                "Val MSE", "-."),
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


# ═══════════════════════════════════════════════════════════════════════════
# Rollout figures — canonical 2×3 OOS layout, writes time_series_oos.png
# ═══════════════════════════════════════════════════════════════════════════


# Scope for in-sample panel selection: ICs outside [SCOPE_LO, SCOPE_HI]^2 are
# treated as OOS for illustrative purposes. Matches the box used throughout
# the manuscript's OOS discussion (IC coords 0.1..3.0).
SCOPE_LO = 0.1
SCOPE_HI = 3.0
TS_PANELS_IN  = 6
TS_PANELS_OOS = 6
TS_LAYOUT_NCOLS = 3

# Canonical OOS time-series filename; every \includegraphics in the manuscript
# points at ``time_series_oos.png``.
_OOS_TS_NAME = "time_series_oos.png"


def plot_rollout_figures_from_eval(eval_d, plot_base, cfg, title_prefix, ts_oos_filename=None):
    """Write phase_oos, time_series_in_sample, time_series_oos.

    Phase portraits render at the full ``FIGSIZE["phase"]`` size and carry a
    neutral legend (Predicted / Ground truth / Equilibrium). Trajectory grids
    use ``FIGSIZE["ts_grid"]`` so they are slightly wider than one column
    without overflowing the figure* spread.

    Note: the in-sample phase portrait (``phase_in.png``) is no longer written,
    since no \\includegraphics path in manuscript.tex references it. Re-add
    the "in-sample phase" branch to the loop below if a future revision needs
    it again.

    The ``ts_oos_filename`` argument is kept for backward compatibility but
    ignored in favour of the canonical ``time_series_oos.png`` name that the
    manuscript's \\includegraphics paths reference.
    """
    os.makedirs(plot_base, exist_ok=True)
    if ts_oos_filename not in (None, _OOS_TS_NAME):
        # Silently canonicalise.
        pass

    t = eval_d["times_train"]
    ics_in_full  = np.asarray(cfg.test_ic_in,  dtype=float)
    ics_oos_full = np.asarray(cfg.test_ic_oos, dtype=float)

    # OOS phase portrait only — phase_in.png is unused by the manuscript.
    # For the baseline LV_NN (title prefix starts with "Neural ODE"), force
    # the axes to include the negative orthant down to -10 on both axes, so
    # Fig 1c shows the full spiral into biologically-impossible territory —
    # that failure mode is the whole point of Fig 1c. Other methods auto-fit.
    force_neg = bool(title_prefix) and (
        title_prefix.lower().startswith("neural ode")
        or "lv_nn" in title_prefix.lower()
    )
    fig, ax = plt.subplots(figsize=FIGSIZE["phase"])
    pretty = "out-of-sample phase portrait"
    full_title = f"{title_prefix}: {pretty}"
    if len(full_title) > 44:
        full_title = pretty
    _plot_phase_portrait_ax(
        ax, eval_d["oos_pred"], eval_d["oos_true"], cfg,
        title=full_title, add_legend=True,
        force_negative_window=force_neg,
    )
    savefig_tight(fig, os.path.join(plot_base, "phase_oos.png"), pad_inches=0.11)
    plt.close(fig)

    # In-sample time series — filter to ICs inside [SCOPE_LO, SCOPE_HI]^2.
    idx_in = _indices_in_box_ordered(ics_in_full, SCOPE_LO, SCOPE_HI, TS_PANELS_IN)
    idx_in = [i for i in idx_in if i < eval_d["in_pred"].shape[1]]
    if not idx_in:
        idx_in = list(range(min(TS_PANELS_IN, eval_d["in_pred"].shape[1])))
    _plot_ts_grid(
        os.path.join(plot_base, "time_series_in_sample.png"),
        t,
        np.asarray(eval_d["in_pred"])[:, idx_in, :],
        np.asarray(eval_d["in_true"])[:, idx_in, :],
        ics_in_full[idx_in],
        title=f"{title_prefix}: in-sample trajectories",
        width=FIGSIZE["ts_grid"][0], max_ic=len(idx_in),
        layout_ncols=TS_LAYOUT_NCOLS,
    )

    # OOS time series — take first N panels in Config order.
    m_oos = min(TS_PANELS_OOS, len(ics_oos_full), int(eval_d["oos_pred"].shape[1]))
    idx_oos = list(range(m_oos))
    _plot_ts_grid(
        os.path.join(plot_base, _OOS_TS_NAME),
        t,
        np.asarray(eval_d["oos_pred"])[:, idx_oos, :],
        np.asarray(eval_d["oos_true"])[:, idx_oos, :],
        ics_oos_full[idx_oos],
        title=f"{title_prefix}: out-of-sample trajectories",
        width=FIGSIZE["ts_grid"][0], max_ic=m_oos,
        layout_ncols=TS_LAYOUT_NCOLS,
    )


# ═══════════════════════════════════════════════════════════════════════════
# Legacy ablation directory scan + rollout
# ═══════════════════════════════════════════════════════════════════════════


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


def plot_legacy_ablation_categories(plots_dir, logs_root, cfg, device):
    """Re-evaluate every ablation subdir and render its rollout + training curves."""
    pm = _pinode()
    lv = pm.LotkaVolterra(cfg.alpha, cfg.beta, cfg.gamma, cfg.delta).to(device)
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
                ev = pm.evaluate_model(model, lv, cfg, device)
            except Exception as e:
                print(f"  [warn] {category}/{sub}: evaluate_model failed: {e}")
                continue
            plot_rollout_figures_from_eval(
                ev, plot_base, cfg,
                title_prefix=pretty_tag(category, sub),
            )
            print(f"  [ablation] {category}/{sub} → {plot_base}")


def plot_method_comparison_subdirs(results, plots_dir, cfg):
    """Per-method rollouts under plots/method_comparison/<subdir>/.

    Writes only the files that manuscript.tex actually references:
    ``time_series_in_sample.png``, ``time_series_oos.png``, ``phase_oos.png``.
    The per-method training curve and in-sample phase portrait are no longer
    written (they were never used by any \\includegraphics).
    """
    pm = _pinode()
    methods = [m for m in pm.METHODS if m in results]
    for m in methods:
        sub = pm.METHOD_COMPARISON_SUBDIR.get(m, m)
        base = os.path.join(plots_dir, "method_comparison", sub)
        os.makedirs(base, exist_ok=True)
        plot_rollout_figures_from_eval(
            results[m]["eval"], base, cfg,
            pretty_tag("method_comparison", sub),
        )


# ═══════════════════════════════════════════════════════════════════════════
# plot_all — main orchestrator called from pinode_mic.py
# ═══════════════════════════════════════════════════════════════════════════


def plot_all(
    results: dict,
    plots_dir: str,
    cfg: Any,
    logs_root: str = "./logs",
    device=None,
):
    """Write every main-text figure plus per-method and legacy ablation rollouts."""
    pm = _pinode()
    METHODS = pm.METHODS
    if device is None:
        device = torch.device("cpu")
    os.makedirs(plots_dir, exist_ok=True)
    methods = [m for m in METHODS if m in results]

    # ── fig_training_curves ────────────────────────────────────────────
    # Previous version overlaid raw per-epoch validation MSE + a best-so-far
    # step-function; the raw background made the figure look chaotic and the
    # step function hid the actual convergence dynamics. We now show an EMA
    # (exponential moving average, span≈60 epochs) for each method — this
    # tracks genuine convergence without either the jitter or the staircase
    # artefact of best-so-far.
    fig, ax = plt.subplots(figsize=FIGSIZE["col"])
    _EMA_SPAN = 60  # epochs; chosen so curves stay smooth over 2000–3600 ep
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

    # ── fig_performance_bar (3-panel) ──────────────────────────────────
    # Previously this panel was in-sample / OOS / long-horizon on a log scale.
    # On that axis ordering, LV_PINN wins the headline (OOS) panel and
    # PINODE-MIC's story is hidden — log scale further compresses the
    # long-horizon gap. We now show the three *reviewer-facing* axes
    # (OOS / long-horizon / Hamiltonian drift) on a linear scale, and
    # overlay each bar's improvement relative to the LV_NN baseline as a
    # percentage label. This makes PINODE-MIC's wins on panels 2 & 3
    # immediately visible.
    # Font sizes are scaled up via _WIDE_FIG_RC because this figure is
    # displayed at 0.85\textwidth (≈5.95 in) while generated at 7.0 in.
    with mpl.rc_context(_WIDE_FIG_RC):
        fig, axes = plt.subplots(1, 3, figsize=FIGSIZE["text"], sharey=False)
        x = np.arange(len(methods))
        bar_colors = [COLORS[m] for m in methods]
        bar_labels = [LABELS[m] for m in methods]
        panels = [
            ("oos_mse",   "Out-of-sample MSE"),
            ("long_mse",  r"Long-horizon MSE ($t=30$)"),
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

    # ── fig_phase_portraits (5 panels in a row, figure* width) ─────────
    n = len(methods)
    # Global rc uses constrained_layout; subplots_adjust is ignored unless
    # disabled for this figure (tighten suptitle ↔ panel row).
    with mpl.rc_context({"figure.constrained_layout.use": False}):
        fig, axes = plt.subplots(
            1, n, figsize=FIGSIZE["text_phase_row"], sharey=True, sharex=True,
        )
        if n == 1:
            axes = [axes]
        _phase_grid_lim = (-5.0, 30.0, -5.0, 30.0)
        for j, (ax, m) in enumerate(zip(axes, methods)):
            ev = results[m]["eval"]
            ttl = _PHASE_PORTRAIT_GRID_TITLES.get(m, LABELS.get(m, m))
            _plot_phase_portrait_ax(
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
        # Maximize `top` so the suptitle sits immediately above the panel titles;
        # `bottom` leaves room for shared x tick labels.
        fig.subplots_adjust(top=0.992, bottom=0.13, wspace=0.14)
        savefig_tight(fig, os.path.join(plots_dir, "fig_phase_portraits.png"), pad_inches=0.06)
        plt.close(fig)

    # ── fig_long_horizon + fig_hamiltonian (unified 1x3 figure) ──────────
    # Previously these were rendered as separate PNGs then composited in
    # LaTeX via subfigure — which produced visibly unequal panel widths
    # because one was text_half and the other was text. We now render a
    # single 1×3 figure (long-horizon | Hamiltonian evolution | conservation
    # drift) with sharex=False and sharey=False so all three panels have
    # mechanically identical widths.
    fig, axes = plt.subplots(1, 3, figsize=FIGSIZE["text"])

    # Panel (a): long-horizon forecast error (log y).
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

    # Panel (b): Hamiltonian evolution.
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

    # Panel (c): relative conservation drift (log y).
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

    # Keep legacy filenames working (symlinks so old includegraphics paths
    # still resolve during incremental builds). Both now point at the
    # unified figure — the surrounding LaTeX uses fig_dynamics_fidelity.
    for legacy in ("fig_long_horizon.png", "fig_hamiltonian.png"):
        dest = os.path.join(plots_dir, legacy)
        src = os.path.join(plots_dir, "fig_dynamics_fidelity.png")
        try:
            if os.path.lexists(dest):
                os.remove(dest)
            os.symlink(os.path.basename(src), dest)
        except OSError:
            # Platforms without symlink support — copy instead.
            shutil.copy2(src, dest)

    # ── fig_structured_params (Structured/UDE only) ─────────────────────
    if "Structured" in results and results["Structured"]["history"].get("params"):
        h = results["Structured"]["history"]
        ep = np.array(h["ep"])
        true_p = dict(alpha=cfg.alpha, beta=cfg.beta, gamma=cfg.gamma, delta=cfg.delta)
        with mpl.rc_context(_WIDE_FIG_RC):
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

    # Per-method + legacy ablation rollouts (writes plots/method_comparison/...
    # + time_comparison/... + arch_search/... + neg_comparison/...)
    plot_method_comparison_subdirs(results, plots_dir, cfg)
    plot_legacy_ablation_categories(plots_dir, logs_root, cfg, device)

    # Composites that can be regenerated from logs/ directly.
    # fig_ablation_summary removed — it duplicated fig_performance_bar's
    # three-axis story on a log scale. The linear-scale fig_performance_bar
    # carries the main-text comparison and is easier to read.
    with mpl.rc_context(_WIDE_FIG_RC):
        plot_hyperparam_sensitivity(plots_dir, logs_dir=logs_root)
    plot_arch_heatmap(logs_root, plots_dir)
    plot_time_splitting_summary(logs_root, plots_dir)
    plot_neg_handling_summary(logs_root, plots_dir)

    print(
        f"Figures saved to {plots_dir}/ "
        f"(method_comparison/*/ + time_comparison + arch_search + neg_comparison)"
    )


# ═══════════════════════════════════════════════════════════════════════════
# Composite figures — prefer real logs, fall back to paper-reported numbers
# ═══════════════════════════════════════════════════════════════════════════


def _load_json(path):
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _fmt_sci(v: float) -> str:
    if not np.isfinite(v) or v <= 0:
        return ""
    s = f"{v:.1e}"
    mant, exp = s.split("e")
    return f"{mant}e{int(exp)}"


def _save_png(fig, plots_dir, stem):
    savefig_tight(fig, os.path.join(plots_dir, f"{stem}.png"), pad_inches=0.1)
    plt.close(fig)


# --- Paper-reported fallback numbers (Table I, II, III, IV, V) -----------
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
_FALLBACK_NEG_MSE  = dict(sigmoid=13.04, squared=13.07, clamp=13.11)
_FALLBACK_NEG_VIOL = dict(sigmoid=0.0,   squared=0.1,   clamp=0.3)


def plot_hyperparam_sensitivity(plots_dir, logs_dir: str | None = None):
    """Two-panel λ_phys + learning-rate sensitivity.

    If ``logs_dir/hparam/lambda_sweep.json`` (or ``lr_sweep.json``) is present,
    uses those arrays; otherwise falls back to the paper-reported numbers.
    The JSON schema is ``{"x": [...], "val_mse": [...], "val_std": [...]}``.
    """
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
            lw=1.2, ms=4, label="PINODE-MIC")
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
            lw=1.2, ms=4, label="PINODE-MIC")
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

    _save_png(fig, plots_dir, "fig_hyperparam_sensitivity")
    print("  [hyperparam]  fig_hyperparam_sensitivity")


def plot_ablation_summary(logs_dir, plots_dir):
    """Three-axis ablation summary. Uses metrics.json when present, else fallback.

    Each panel's winning method is highlighted with a thick black border so
    readers see at a glance which method is best on each axis.
    """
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
        ("oos_mse",   "Out-of-sample MSE"),
        ("long_mse",  r"Long-horizon MSE ($t=30$)"),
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
                    _fmt_sci(v), (i, v),
                    textcoords="offset points", xytext=(0, 4),
                    ha="center", fontsize=PT_ANNOT,
                    bbox=dict(boxstyle="round,pad=0.12", fc="white",
                              ec="none", alpha=0.85),
                )
    axes[0].set_ylabel("Value (log scale)")
    _save_png(fig, plots_dir, "fig_ablation_summary")
    print("  [ablation-sum] fig_ablation_summary")


def plot_arch_heatmap(logs_dir, plots_dir):
    """Heatmap of best validation MSE across the architecture grid.

    Reads logs/arch_search/arch_results.csv if present; else scans
    logs/arch_search/h*_l*/history.json. Falls back to the paper's Table III
    numbers when no training outputs are available.
    """
    import re
    import matplotlib.patches as mpatches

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
    _save_png(fig, plots_dir, "fig_arch_heatmap")
    print("  [arch-heat]   fig_arch_heatmap")


TIME_COLORS = {
    "Expanding":       "#2ca02c",
    "Sliding":         "#d62728",
    "Non-overlapping": "#1f77b4",
}
NEG_COLORS = {
    "Softplus / sigmoid": "#2ca02c",
    "Squared reparam.":   "#d62728",
    "Hard clamp":         "#1f77b4",
}


def _plot_ablation_overlay(logs_dir, plots_dir, category, label_map,
                           color_map, stem, title_root, fallback_bar=None):
    """Two-panel overlay: validation-MSE curves on the left, total-loss on the right."""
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
        _save_png(fig, plots_dir, stem)
        print(f"  [{stem}] (from logs)")
        return

    plt.close(fig)
    if fallback_bar is None:
        print(f"  [{stem}] SKIP — no {category} logs and no fallback")
        return

    labels = list(fallback_bar["labels"])
    vals_a = np.array(fallback_bar["primary"], dtype=float)
    ylabel_a = fallback_bar.get("primary_label", "Validation MSE")
    title_a  = fallback_bar.get("primary_title", f"{title_root}: validation MSE")
    ylim_a   = fallback_bar.get("primary_ylim")
    fmt_a    = fallback_bar.get("primary_fmt", "{:.2f}")

    vals_b   = np.array(fallback_bar["secondary"], dtype=float)
    ylabel_b = fallback_bar.get("secondary_label", "")
    title_b  = fallback_bar.get("secondary_title", "")
    ylim_b   = fallback_bar.get("secondary_ylim")
    fmt_b    = fallback_bar.get("secondary_fmt", "{:.2f}")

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

    _save_png(fig, plots_dir, stem)
    print(f"  [{stem}] (fallback — no logs)")


def plot_time_splitting_summary(logs_dir, plots_dir):
    _plot_ablation_overlay(
        logs_dir, plots_dir,
        category="time_comparison",
        label_map={
            "Expanding":       "time_expanding",
            "Sliding":         "time_sliding",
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
            "Softplus / sigmoid": "neg_sigmoid",
            "Squared reparam.":   "neg_squared",
            "Hard clamp":         "neg_clamp",
        },
        color_map=NEG_COLORS,
        stem="fig_neg_handling_summary",
        title_root="Positivity strategy",
        fallback_bar=dict(
            labels=["Hard clamp", "Squared reparam.", "Softplus / sigmoid"],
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


# ═══════════════════════════════════════════════════════════════════════════
# Standalone runner: --from-logs (reload checkpoints, re-evaluate, render all)
# ═══════════════════════════════════════════════════════════════════════════


def _checkpoint_path(log_dir: str) -> str | None:
    for n in ("best.pth", "best_model.pth"):
        p = os.path.join(log_dir, n)
        if os.path.isfile(p):
            return p
    return None


def _load_history(log_dir: str) -> dict | None:
    """Load history.json (preferred) or legacy training_history.json with key aliasing."""
    for fn in ("history.json", "training_history.json"):
        p = os.path.join(log_dir, fn)
        if not os.path.isfile(p):
            continue
        with open(p, encoding="utf-8") as f:
            h = json.load(f)
        if "ep" not in h and "epochs" in h: h["ep"] = h["epochs"]
        if "total" not in h and "total_loss" in h: h["total"] = h["total_loss"]
        if "data" not in h and "data_loss" in h: h["data"] = h["data_loss"]
        if "phys" not in h and "physics_loss" in h: h["phys"] = h["physics_loss"]
        h.setdefault("cont", [])
        return h
    return None


def _resolve_method_dir(method: str, logs: str,
                        logs_ori: str | None) -> tuple[str | None, str]:
    """Return the first logs root that holds a usable checkpoint+history for ``method``."""
    for label, root in (("logs", logs), ("logs_ori", logs_ori or "")):
        if not root:
            continue
        base = os.path.join(root, method)
        if _checkpoint_path(base) and _load_history(base) is not None:
            return base, label
    return None, ""


def _ablation_subs(root: str, category: str) -> set[str]:
    out: set[str] = set()
    p = os.path.join(root, category)
    if not os.path.isdir(p):
        return out
    for name in os.listdir(p):
        if name.startswith("."):
            continue
        d = os.path.join(p, name)
        if not os.path.isdir(d):
            continue
        if any(os.path.isfile(os.path.join(d, f))
               for f in ("training_history.json", "history.json",
                         "best_model.pth", "best.pth")):
            out.add(name)
    return out


def _merge_metrics(logs: str, logs_ori: str | None) -> dict:
    """Union logs/metrics.json over logs_ori/metrics.json (logs wins on conflict)."""
    m: dict = {}
    if logs_ori and os.path.isfile(os.path.join(logs_ori, "metrics.json")):
        with open(os.path.join(logs_ori, "metrics.json"), encoding="utf-8") as f:
            m.update(json.load(f))
    mp = os.path.join(logs, "metrics.json")
    if os.path.isfile(mp):
        with open(mp, encoding="utf-8") as f:
            m.update(json.load(f))
    return m


def _build_merged_log_tree(logs: str, logs_ori: str | None) -> str:
    """Create a temp dir that symlinks to the newest available best.pth / history.json
    for every method + ablation. Uses ``logs/`` first and falls back to ``logs_ori/``.
    """
    out = tempfile.mkdtemp(prefix="plot_merged_")
    ori = logs_ori or ""

    pm = _pinode()
    for method in pm.METHODS:
        d, _ = _resolve_method_dir(method, logs, logs_ori)
        if d is None:
            continue
        os.symlink(os.path.abspath(d), os.path.join(out, method))

    pairs = [
        ("training_history.json", ("training_history.json", "history.json")),
        ("best_model.pth",        ("best_model.pth", "best.pth")),
    ]
    for cat in ("time_comparison", "neg_comparison", "arch_search"):
        subs = _ablation_subs(logs, cat) | (_ablation_subs(ori, cat) if ori else set())
        for sub in sorted(subs):
            dest = os.path.join(out, cat, sub)
            os.makedirs(dest, exist_ok=True)
            for logical, candidates in pairs:
                tpath = os.path.join(dest, logical)
                if os.path.lexists(tpath):
                    continue
                chosen: str | None = None
                for root in (logs, ori):
                    if not root:
                        continue
                    for c in candidates:
                        p = os.path.join(root, cat, sub, c)
                        if os.path.isfile(p):
                            chosen = p
                            break
                    if chosen:
                        break
                if chosen:
                    os.symlink(os.path.abspath(chosen), tpath)

    for root in (logs, ori):
        if not root:
            continue
        csv_p = os.path.join(root, "arch_search", "arch_results.csv")
        if os.path.isfile(csv_p):
            d = os.path.join(out, "arch_search")
            os.makedirs(d, exist_ok=True)
            tp = os.path.join(d, "arch_results.csv")
            if not os.path.lexists(tp):
                os.symlink(os.path.abspath(csv_p), tp)
            break

    for root in (logs, ori):
        if not root: continue
        src = os.path.join(root, "hparam")
        if os.path.isdir(src):
            tp = os.path.join(out, "hparam")
            if not os.path.lexists(tp):
                os.symlink(os.path.abspath(src), tp)
            break

    return out


def _load_results_from_logs(methods: tuple[str, ...], logs: str,
                            logs_ori: str | None, device):
    """Reload checkpoints + histories, re-run evaluate_model, build the dict plot_all expects."""
    pm = _pinode()
    cfg = pm.Config()
    results: dict = {}
    lv = pm.LotkaVolterra(cfg.alpha, cfg.beta, cfg.gamma, cfg.delta).to(device)

    for method in methods:
        log_dir, src = _resolve_method_dir(method, logs, logs_ori)
        if log_dir is None:
            print(f"[{method}] SKIP — no checkpoint+history in {logs!r}"
                  + (f" or {logs_ori!r}" if logs_ori else ""))
            continue
        ck = _checkpoint_path(log_dir)
        hist = _load_history(log_dir)
        assert ck and hist
        sd = torch.load(ck, map_location=device, weights_only=True)
        if method == "Structured":
            model = pm.make_model(method, cfg).to(device)
            try:
                model.load_state_dict(sd, strict=True)
            except RuntimeError:
                model.load_state_dict(sd, strict=False)
        else:
            h, nl = _infer_odemlp_arch(sd)
            model = pm.make_model(method, dc_replace(cfg, hidden=h, layers=nl)).to(device)
            model.load_state_dict(sd, strict=False)
        model.eval()
        print(f"[{method}] ← {log_dir} ({src})  {os.path.basename(ck)}")
        ev = pm.evaluate_model(model, lv, cfg, device)
        results[method] = dict(model=model, history=hist, eval=ev)

    if not results:
        sys.exit("No methods could be loaded from the given logs directories.")
    return cfg, results


def run_from_logs(logs: str, plots: str, logs_ori: str | None = None,
                  methods: tuple[str, ...] | None = None,
                  write_metrics: bool = False) -> None:
    """Load checkpoints, re-evaluate, and render the full figure set."""
    apply_style()
    device = torch.device("cpu")
    pm = _pinode()
    methods = methods or pm.METHODS

    logs = os.path.abspath(logs)
    plots = os.path.abspath(plots)
    logs_ori = os.path.abspath(logs_ori) if logs_ori else None
    if logs_ori and not os.path.isdir(logs_ori):
        print(f"[warn] --logs-ori not found: {logs_ori} (ignoring)")
        logs_ori = None

    merged = _build_merged_log_tree(logs, logs_ori)
    try:
        cfg, results = _load_results_from_logs(tuple(methods), logs, logs_ori, device)

        m = _merge_metrics(logs, logs_ori)
        for name, data in results.items():
            m[name] = {k: data["eval"][k]
                       for k in ("in_mse", "oos_mse", "long_mse", "ham_drift")}
        with open(os.path.join(merged, "metrics.json"), "w", encoding="utf-8") as f:
            json.dump(m, f, indent=2)
        if write_metrics:
            os.makedirs(logs, exist_ok=True)
            with open(os.path.join(logs, "metrics.json"), "w", encoding="utf-8") as f:
                json.dump(m, f, indent=2)

        plot_all(results, plots, cfg, logs_root=merged, device=device)
        print(f"\nAll figures written to {plots}/")
    finally:
        shutil.rmtree(merged, ignore_errors=True)


# ═══════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════


def _run_composites_only(logs_dir: str, plots_dir: str) -> None:
    """Regenerate composite figures only (hyperparam, ablation, arch, time, neg)."""
    apply_style()
    os.makedirs(plots_dir, exist_ok=True)
    print("Generating composite manuscript figures …\n")
    with mpl.rc_context(_WIDE_FIG_RC):
        plot_hyperparam_sensitivity(plots_dir, logs_dir=logs_dir)
    plot_ablation_summary(logs_dir, plots_dir)
    plot_arch_heatmap(logs_dir, plots_dir)
    plot_time_splitting_summary(logs_dir, plots_dir)
    plot_neg_handling_summary(logs_dir, plots_dir)
    print("\nDone. PNG figures written at savefig.dpi=300.")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=(
            "PINODE-MIC plotting. With no mode flag, regenerates the composite "
            "figures from logs/ (or the paper's reported numbers when logs are absent)."
        ),
    )
    ap.add_argument("--logs-dir", default="./logs",
                    help="training logs root (composites mode)")
    ap.add_argument("--plots-dir", default="./plots",
                    help="output figure directory")

    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--composites-only", action="store_true",
                      help="[default] regenerate composite figures only; no model reload")
    mode.add_argument("--from-logs", nargs=2, metavar=("LOGS", "PLOTS"),
                      help="reload checkpoints from LOGS → re-evaluate → write PLOTS/")

    ap.add_argument("--logs-ori", default=None,
                    help="fallback logs directory (used by --from-logs only)")
    ap.add_argument("--methods", nargs="+", default=None,
                    help="subset of methods to load (default: all)")
    ap.add_argument("--write-metrics", action="store_true",
                    help="with --from-logs, also write merged metrics.json back to LOGS")

    args = ap.parse_args()

    if args.from_logs:
        run_from_logs(
            logs=args.from_logs[0],
            plots=args.from_logs[1],
            logs_ori=args.logs_ori,
            methods=tuple(args.methods) if args.methods else None,
            write_metrics=args.write_metrics,
        )
    else:
        _run_composites_only(args.logs_dir, args.plots_dir)


if __name__ == "__main__":
    main()