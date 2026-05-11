from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

COL1 = 3.375
COL2 = 7.00
GOLDEN = 0.618

PT_TITLE = 9
PT_LABEL = 8
PT_TICK = 7
PT_LEGEND = 7
PT_ANNOT = 6
PT_SUP = 9
PT_PHASE_GRID_TITLE = 6.5

PT_W_TITLE = 11
PT_W_LABEL = 10
PT_W_TICK = 9
PT_W_LEGEND = 9
PT_W_ANNOT = 8

WIDE_FIG_RC: dict = {
    "font.size": PT_W_LABEL,
    "axes.titlesize": PT_W_TITLE,
    "axes.labelsize": PT_W_LABEL,
    "xtick.labelsize": PT_W_TICK,
    "ytick.labelsize": PT_W_TICK,
    "legend.fontsize": PT_W_LEGEND,
    "figure.titlesize": PT_W_TITLE,
}

COLORS = {
    "NN": "#E69F00",
    "PINN": "#56B4E9",
    "MIC": "#009E73",
    "MPINODE": "#D55E00",
    "Structured": "#CC79A7",
}
LABELS = {
    "NN": "Neural ODE",
    "PINN": "+Physics",
    "MIC": "+MIC",
    "MPINODE": "MPINeuralODE",
    "Structured": "Structured (UDE)",
}

PHASE_PORTRAIT_GRID_TITLES = {
    "NN": "Neural ODE",
    "PINN": "Neural ODE +\nPhysics PINN",
    "MIC": "Neural ODE +\nMIC",
    "MPINODE": "MPINeuralODE",
    "Structured": "Structured (UDE)\nBenchmark",
}

FIGSIZE: dict[str, tuple[float, float]] = {
    "col": (COL1, COL1 * 0.66),
    "text": (COL2, COL2 * 0.38),
    "text_phase_row": (COL2, COL2 * 0.30),
    "text_half": (COL2 * 0.48, COL2 * 0.38),
    "phase": (COL1 * 0.95, COL1 * 0.95 * 0.92),
    "ts_grid": (COL1 * 1.35, COL1 * 1.05),
}

PRETTY = {
    "NN": "Neural ODE", "PINN": "PINN", "MIC": "MIC",
    "MPINODE": "MPINeuralODE", "Structured": "Structured (UDE)",
    "MIC_NN": "MIC (NN backbone)", "MIC_PINN_NN": "MIC (PINN backbone)",
    "PINN_NN": "PINN (NN backbone)",
    "h16_l2": "16 units, 2 layers", "h32_l2": "32 units, 2 layers",
    "h32_l3": "32 units, 3 layers", "h64_l2": "64 units, 2 layers",
    "h64_l3": "64 units, 3 layers", "h128_l3": "128 units, 3 layers",
    "time_expanding": "Expanding window", "time_sliding": "Sliding window",
    "time_full": "Non-overlapping window",
    "neg_sigmoid": "Softplus", "neg_squared": "Squared reparam.",
    "neg_clamp": "Hard clamp",
}
CATEGORY = {
    "method_comparison": "",
    "arch_search": "Architecture",
    "time_comparison": "Temporal sampling",
    "neg_comparison": "Positivity strategy",
}

TIME_COLORS = {
    "Expanding": "#2ca02c",
    "Sliding": "#d62728",
    "Non-overlapping": "#1f77b4",
}
NEG_COLORS = {
    "Softplus": "#2ca02c",
    "Squared reparam.": "#d62728",
    "Hard clamp": "#1f77b4",
}

SCOPE_LO = 0.1
SCOPE_HI = 3.0
TS_PANELS_IN = 6
TS_PANELS_OOS = 6
TS_LAYOUT_NCOLS = 3
OOS_TS_NAME = "time_series_oos.png"


def apply_style() -> None:
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Times",
                        "Nimbus Roman", "Liberation Serif", "STIXGeneral"],
        "mathtext.fontset": "cm",
        "font.size": PT_LABEL,
        "axes.titlesize": PT_TITLE,
        "axes.labelsize": PT_LABEL,
        "xtick.labelsize": PT_TICK,
        "ytick.labelsize": PT_TICK,
        "legend.fontsize": PT_LEGEND,
        "figure.titlesize": PT_SUP,
        "lines.linewidth": 1.1,
        "lines.markersize": 3.0,
        "patch.linewidth": 0.5,
        "axes.linewidth": 0.6,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.4,
        "axes.titlepad": 3.0,
        "axes.labelpad": 2.0,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "legend.frameon": True,
        "legend.framealpha": 0.85,
        "legend.edgecolor": "0.6",
        "legend.borderpad": 0.3,
        "legend.handlelength": 1.6,
        "legend.handletextpad": 0.5,
        "legend.columnspacing": 1.0,
        "figure.dpi": 140,
        "figure.constrained_layout.use": True,
        "figure.constrained_layout.h_pad": 0.04,
        "figure.constrained_layout.w_pad": 0.04,
        "figure.constrained_layout.hspace": 0.04,
        "figure.constrained_layout.wspace": 0.04,
        "savefig.dpi": 300,
        "savefig.format": "png",
        "savefig.transparent": False,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def savefig_tight(fig, path: str, *, pad_inches: float = 0.1) -> None:
    fig.savefig(path, bbox_inches="tight", pad_inches=pad_inches)


def pretty_tag(category: str, sub: str, what: str = "") -> str:
    cat = CATEGORY.get(category, category.replace("_", " "))
    name = PRETTY.get(sub, sub.replace("_", " "))
    head = f"{cat}: {name}" if cat else name
    return f"{head} — {what}" if what else head


def fmt_sci(v: float) -> str:
    import numpy as np
    if not np.isfinite(v) or v <= 0:
        return ""
    s = f"{v:.1e}"
    mant, exp = s.split("e")
    return f"{mant}e{int(exp)}"


def save_png(fig, plots_dir, stem):
    import os
    savefig_tight(fig, os.path.join(plots_dir, f"{stem}.png"), pad_inches=0.1)
    plt.close(fig)
