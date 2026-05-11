from __future__ import annotations

import os
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from ..config import Config, lv_equilibrium_point
from .style import (
    FIGSIZE,
    OOS_TS_NAME,
    PT_LABEL,
    PT_LEGEND,
    PT_SUP,
    PT_TICK,
    SCOPE_HI,
    SCOPE_LO,
    TS_LAYOUT_NCOLS,
    TS_PANELS_IN,
    TS_PANELS_OOS,
    savefig_tight,
)


def _phase_axis_limits(true_tb, pred_tb, pad=0.08, cap=35.0):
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


def plot_phase_portrait_ax(
    ax, pred, true, cfg: Config, n_curves=6,
    title="", with_ylabel=True, add_legend=False,
    force_negative_window=False,
    phase_lim: tuple[float, float, float, float] | None = None,
    title_fontweight: str | None = None,
    title_fontsize: float | None = None,
    title_pad: float | None = None,
):
    B = min(n_curves, true.shape[1])
    cmap = plt.cm.tab10(np.linspace(0, 0.55, max(B, 2)))
    for i in range(B):
        ax.plot(true[:, i, 0], true[:, i, 1], "--", color=cmap[i],
                alpha=0.55, lw=0.9)
        ax.plot(pred[:, i, 0], pred[:, i, 1], "-", color=cmap[i],
                alpha=0.95, lw=1.1)
        ax.plot(pred[0, i, 0], pred[0, i, 1], "o", color=cmap[i],
                ms=3.0, mew=0)
    xe, ye = lv_equilibrium_point(cfg)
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
            Line2D([0], [0], color="0.3", ls="-", lw=1.1),
            Line2D([0], [0], color="0.3", ls="--", lw=0.9),
            Line2D([0], [0], color="k", marker="+", ls="", ms=6, mew=1.1),
        ]
        ax.legend(
            handles, ["Predicted", "Ground truth", "Equilibrium"],
            loc="best", fontsize=PT_LEGEND,
            frameon=True, framealpha=0.9, edgecolor="0.6",
            handlelength=1.4, borderpad=0.3,
        )


def plot_ts_grid(
    out_path, times, pred, true, ics, title,
    width=None, max_ic=6, *, layout_ncols=3,
):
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
        ax.plot(times, true[:, idx, 0], "b-", lw=0.9)
        ax.plot(times, true[:, idx, 1], "r-", lw=0.9)
        ax.plot(times, pred[:, idx, 0], "b--", lw=0.9)
        ax.plot(times, pred[:, idx, 1], "r--", lw=0.9)
        ax.set_title(f"IC = ({ic[0]:.2g}, {ic[1]:.2g})", fontsize=PT_LABEL)
        ax.tick_params(labelsize=PT_TICK - 1)
        if r == nrows - 1:
            ax.set_xlabel(r"$t$", fontsize=PT_TICK)
    leg_handles = [
        Line2D([0], [0], color="b", ls="-", lw=0.9),
        Line2D([0], [0], color="r", ls="-", lw=0.9),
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
    idx: list[int] = []
    for i in range(len(ics)):
        if _in_closed_box(ics[i], lo, hi):
            idx.append(i)
            if len(idx) >= max_n:
                break
    return idx if idx else list(range(min(max_n, len(ics))))


def plot_rollout_figures_from_eval(eval_d, plot_base, cfg: Config, title_prefix, ts_oos_filename=None):
    os.makedirs(plot_base, exist_ok=True)

    t = eval_d["times_train"]
    ics_in_full = np.asarray(cfg.test_ic_in, dtype=float)
    ics_oos_full = np.asarray(cfg.test_ic_oos, dtype=float)

    force_neg = bool(title_prefix) and (
        title_prefix.lower().startswith("neural ode")
        or "lv_nn" in title_prefix.lower()
    )
    fig, ax = plt.subplots(figsize=FIGSIZE["phase"])
    pretty = "out-of-sample phase portrait"
    full_title = f"{title_prefix}: {pretty}"
    if len(full_title) > 44:
        full_title = pretty
    plot_phase_portrait_ax(
        ax, eval_d["oos_pred"], eval_d["oos_true"], cfg,
        title=full_title, add_legend=True,
        force_negative_window=force_neg,
    )
    savefig_tight(fig, os.path.join(plot_base, "phase_oos.png"), pad_inches=0.11)
    plt.close(fig)

    idx_in = _indices_in_box_ordered(ics_in_full, SCOPE_LO, SCOPE_HI, TS_PANELS_IN)
    idx_in = [i for i in idx_in if i < eval_d["in_pred"].shape[1]]
    if not idx_in:
        idx_in = list(range(min(TS_PANELS_IN, eval_d["in_pred"].shape[1])))
    plot_ts_grid(
        os.path.join(plot_base, "time_series_in_sample.png"),
        t,
        np.asarray(eval_d["in_pred"])[:, idx_in, :],
        np.asarray(eval_d["in_true"])[:, idx_in, :],
        ics_in_full[idx_in],
        title=f"{title_prefix}: in-sample trajectories",
        width=FIGSIZE["ts_grid"][0], max_ic=len(idx_in),
        layout_ncols=TS_LAYOUT_NCOLS,
    )

    m_oos = min(TS_PANELS_OOS, len(ics_oos_full), int(eval_d["oos_pred"].shape[1]))
    idx_oos = list(range(m_oos))
    plot_ts_grid(
        os.path.join(plot_base, OOS_TS_NAME),
        t,
        np.asarray(eval_d["oos_pred"])[:, idx_oos, :],
        np.asarray(eval_d["oos_true"])[:, idx_oos, :],
        ics_oos_full[idx_oos],
        title=f"{title_prefix}: out-of-sample trajectories",
        width=FIGSIZE["ts_grid"][0], max_ic=m_oos,
        layout_ncols=TS_LAYOUT_NCOLS,
    )
