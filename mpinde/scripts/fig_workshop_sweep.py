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
# Plain matplotlib defaults: the two lambda-dependent cells get a marker each, the two
# lambda-independent cells are dashed reference lines with a +/- 1 s.e. band.
MARKER = {"NeuralSDE+phys": "s", "MPINeuralSDE": "o"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", action="append", required=True, help="LABEL=DIR, repeatable")
    ap.add_argument("--reuse", type=Path, action="append", default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    reuse = [r for d in (args.reuse or []) for r in sweep_report.load(d)]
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

    fig, axes = plt.subplots(1, 3, figsize=(5.5, 1.95), sharex=True, layout="constrained")
    color = {cell: f"C{i}" for i, cell in enumerate(
        ("NeuralSDE", "NeuralSDE+phys", "NeuralSDE+MIC", "MPINeuralSDE"))}
    for ax, st in zip(axes, STRATA, strict=True):
        for cell in ("NeuralSDE", "NeuralSDE+MIC"):
            v, _ = sweep_report.series(ref_rows, cell, st)
            if v.size < 2:
                continue
            m, se = float(v.mean()), float(v.std(ddof=1) / np.sqrt(v.size))
            ax.axhline(m, color=color[cell], ls="--", label=D[cell])
            ax.axhspan(m - se, m + se, color=color[cell], alpha=0.15, lw=0)
        for cell in ("NeuralSDE+phys", "MPINeuralSDE"):
            xs, ms, ses = [], [], []
            for lam in lams:
                v, _ = sweep_report.series(arms[lam], cell, st)
                if v.size >= 3:
                    xs.append(lam)
                    ms.append(float(v.mean()))
                    ses.append(float(v.std(ddof=1) / np.sqrt(v.size)))
                elif v.size:  # 1-2 seeds: per-seed open markers, no band
                    ax.plot([lam] * v.size, v, MARKER[cell], mfc="none", color=color[cell])
            if xs:
                ax.errorbar(xs, ms, yerr=ses, color=color[cell], marker=MARKER[cell],
                            capsize=3, label=D[cell])
        ax.set_xscale("log")
        ax.set_xticks(lams)
        ax.set_xticklabels([f"{la:g}" for la in lams])
        ax.set_xlabel(r"$\lambda_{\mathrm{phys}}$")
        ax.set_title(st)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("held-out MSE")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight",
                metadata={"CreationDate": None, "Creator": None, "Producer": None})
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
