"""Figure 2 of the workshop paper: held-out MSE per stratum across the lambda_phys sweep.

Reads the same shard artefacts as ``sweep_report.py`` (its ``load``/``series`` are
imported), draws one panel per stratum: the two lambda-independent cells as horizontal
reference lines with a +/- 1 SE band, the two physics-carrying cells as points vs lambda
with +/- 1 SE error bars.  An arm with fewer than 3 seeds for a cell is drawn as open
per-seed dots with NO band (the caption states why).  A registered-but-absent arm leaves
a visible gap on the x axis rather than being dropped silently.

Output: vector PDF at the true NeurIPS text-block width (5.5 in), serif, 8/9 pt.

Usage (from mpinde/):
    python scripts/fig_workshop_sweep.py \
        --arm 0.01=runs/lam0.01 --arm 0.1=runs/lam0.1 --arm 1.0=runs/conv3000 \
        --arm 10=runs/lam10 --reuse runs/conv3000 \
        --out paper/figures/fig_sweep.pdf
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("sweep_report", _HERE / "sweep_report.py")
assert _spec is not None and _spec.loader is not None
sweep_report = importlib.util.module_from_spec(_spec)
sys.modules["sweep_report"] = sweep_report
_spec.loader.exec_module(sweep_report)

STRATA = ("interior", "boundary", "exterior")
D = sweep_report.DISPLAY  # storage key -> paper spelling
# Okabe-Ito, fixed method order, validated CVD-safe (dataviz six checks, light surface).
STYLE = {
    "NeuralSDE":      {"color": "#0072B2", "marker": "o", "ls": ":",  "label": D["NeuralSDE"]},
    "NeuralSDE+phys": {"color": "#E69F00", "marker": "s", "ls": "--", "label": D["NeuralSDE+phys"]},
    "NeuralSDE+MIC":  {"color": "#009E73", "marker": "^", "ls": "-.", "label": D["NeuralSDE+MIC"]},
    "MPINeuralSDE":   {"color": "#D55E00", "marker": "D", "ls": "-",  "label": D["MPINeuralSDE"]},
}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", action="append", required=True, help="LABEL=DIR, repeatable")
    ap.add_argument("--reuse", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    reuse = sweep_report.load(args.reuse) if args.reuse else []
    arms: dict[float, list] = {}
    for spec in args.arm:
        label, _, path = spec.partition("=")
        p = Path(path)
        own = sweep_report.load(p) if p.exists() else []
        if not any(r["cell"] in ("NeuralSDE+phys", "MPINeuralSDE") for r in own):
            arms[float(label)] = []  # registered, absent: keep the x-slot visible
            continue
        have = {(r["cell"], r["seed"]) for r in own}
        arms[float(label)] = own + [
            r for r in reuse
            if r["cell"] in ("NeuralSDE", "NeuralSDE+MIC")
            and (r["cell"], r["seed"]) not in have
        ]

    lams = sorted(arms)
    # The lambda-independent cells come from any populated arm (identical runs everywhere).
    ref_rows = next((rows for lam in lams for rows in [arms[lam]] if rows), [])

    fig, axes = plt.subplots(1, 3, figsize=(5.5, 1.75), constrained_layout=True)
    for ax, st in zip(axes, STRATA, strict=True):
        # reference cells: horizontal line +/- 1 SE band across the full lambda range
        for cell in ("NeuralSDE", "NeuralSDE+MIC"):
            v, _ = sweep_report.series(ref_rows, cell, st)
            if v.size < 2:
                continue
            m, se = float(v.mean()), float(v.std(ddof=1) / np.sqrt(v.size))
            s = STYLE[cell]
            ax.axhline(m, color=s["color"], ls=s["ls"], lw=1.2, zorder=2)
            ax.axhspan(m - se, m + se, color=s["color"], alpha=0.12, lw=0, zorder=1)
        # physics cells: value vs lambda
        for cell in ("NeuralSDE+phys", "MPINeuralSDE"):
            s = STYLE[cell]
            xs, ms, ses = [], [], []
            for lam in lams:
                v, _ = sweep_report.series(arms[lam], cell, st)
                if v.size >= 3:
                    xs.append(lam)
                    ms.append(float(v.mean()))
                    ses.append(float(v.std(ddof=1) / np.sqrt(v.size)))
                elif v.size:  # 1-2 seeds: per-seed open dots, no band
                    ax.plot([lam] * v.size, v, s["marker"], mfc="none", mec=s["color"],
                            ms=3.5, mew=0.8, zorder=3)
            if xs:
                ax.errorbar(xs, ms, yerr=ses, color=s["color"], marker=s["marker"],
                            ls=s["ls"], lw=1.2, ms=3.5, capsize=2, elinewidth=0.8,
                            zorder=4)
        ax.set_xscale("log")
        ax.set_xticks(lams)
        ax.set_xticklabels([f"{la:g}" for la in lams])
        ax.set_xlabel(r"$\lambda_{\mathrm{phys}}$")
        ax.set_title(st, fontsize=9, pad=3)
        ax.tick_params(length=2.5)
    axes[0].set_ylabel("held-out MSE")

    handles = [
        plt.Line2D([], [], color=s["color"], marker=s["marker"], ls=s["ls"], lw=1.2,
                   ms=3.5, label=s["label"])
        for s in STYLE.values()
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.14),
               ncol=4, frameon=False, columnspacing=1.4, handlelength=2.2)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight",
                metadata={"CreationDate": None, "Creator": None, "Producer": None})
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
