"""Figure 1 of the workshop paper: the testbed, the support strata, and one extrapolation.

Left: the Tier-1 double-well potential, the training-support box, and the evaluation
strata (sup-norm bands about the box centre, in box half-widths -- the same definition
``evaluation.EXTRAP_STRATA`` rules on).  Right: from a single out-of-support initial
condition, the true SDE ensemble against the mean paths of two trained checkpoints read
straight from run directories (config.json + best.pt), integrated at the evaluation step.

Output: vector PDF, 5.5 in wide, serif, 8/9 pt.

Usage (from mpinde/):
    python scripts/fig_workshop_setup.py \
        --mpinsde runs/extrap.MPINeuralSDE-4033bdca050c-0 \
        --baseline runs/extrap.NeuralSDE-4307d3bcd30c-0 \
        --out paper/figures/fig_setup.pdf
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from mpinde.core.config import RunConfig
from mpinde.sde.model import MPINeuralSDE
from mpinde.sde.solvers import SDESolver
from mpinde.systems.sde.double_well_2d import DoubleWell2D

COL = {"true": "#333333", "MPINSDE": "#D55E00", "NeuralSDE": "#0072B2"}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.linewidth": 0.6,
})


def load_model(run_dir: Path) -> tuple[MPINeuralSDE, RunConfig]:
    cfg = RunConfig.from_dict(json.loads((run_dir / "config.json").read_text()))
    model = MPINeuralSDE.from_config(cfg)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu"))
    model.eval()
    return model, cfg


def ensemble(system: torch.nn.Module, z0: torch.Tensor, ts: torch.Tensor,
             n_paths: int, seed: int, dt: float) -> torch.Tensor:
    solver = SDESolver(method="euler", dt=dt)
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        return solver.integrate(system, z0.repeat(n_paths, 1), ts, generator=gen)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mpinsde", type=Path, required=True)
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--ic", type=float, nargs=2, default=(1.8, 1.4),
                    help="out-of-support IC (sup-norm radius must lie in (1, 4])")
    ap.add_argument("--n-paths", type=int, default=32)
    ap.add_argument("--t1", type=float, default=10.0)
    ap.add_argument("--dt", type=float, default=1e-3, help="evaluation step (D26 ceiling)")
    ap.add_argument("--seed", type=int, default=0, help="Brownian seed for the figure")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    mpinsde, cfg = load_model(args.mpinsde)
    baseline, _ = load_model(args.baseline)
    true_sys = DoubleWell2D(sigma=0.5)

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(5.5, 2.05), constrained_layout=True,
        gridspec_kw={"width_ratios": [1.0, 1.25]})

    # ---- panel A: potential + support strata --------------------------------------
    lim = 2.05
    xs = np.linspace(-lim, lim, 401)
    gx, gy = np.meshgrid(xs, xs)
    pts = torch.stack([torch.tensor(gx.ravel()), torch.tensor(gy.ravel())], dim=-1).float()
    pot = true_sys.potential(pts).reshape(gx.shape).numpy()
    levels = np.geomspace(0.02, pot.max(), 12)
    ax_a.contour(gx, gy, pot, levels=levels, colors="#999999", linewidths=0.4, zorder=1)

    half = 1.0  # training box [-1, 1]^2: centre 0, half-width 1 (run config ic_low/high)
    for r, ls, _lab in ((0.5 * half, ":", None), (half, "-", "training support")):
        ax_a.add_patch(plt.Rectangle((-r, -r), 2 * r, 2 * r, fill=False, ls=ls, lw=1.0,
                                    edgecolor="#0072B2", zorder=3))
    # exterior band: from the box edge out to the plot limit (ceiling 4.0 half-widths)
    outer = plt.Rectangle((-lim, -lim), 2 * lim, 2 * lim, facecolor="#E69F00",
                          alpha=0.10, edgecolor="none", zorder=0)
    hole = plt.Rectangle((-half, -half), 2 * half, 2 * half, facecolor="white",
                         edgecolor="none", zorder=0.5)
    ax_a.add_patch(outer)
    ax_a.add_patch(hole)
    ax_a.contour(gx, gy, pot, levels=levels, colors="#999999", linewidths=0.4, zorder=1)

    wells = true_sys.wells.numpy()
    ax_a.plot(wells[:, 0], wells[:, 1], "*", color="#333333", ms=7, zorder=4)
    ax_a.plot(*args.ic, "X", color=COL["MPINSDE"], ms=6, zorder=5)
    ax_a.annotate("interior", (0, 0.04), ha="center", fontsize=7, color="#0072B2")
    ax_a.annotate("boundary", (0, 0.72), ha="center", fontsize=7, color="#0072B2")
    ax_a.annotate(r"exterior $\to$ 4.0", (0, 1.62), ha="center", fontsize=7,
                 color="#8a6100")
    ax_a.annotate(r"$z_0$", args.ic, textcoords="offset points", xytext=(5, -2),
                 fontsize=8, color=COL["MPINSDE"])
    ax_a.set_xlim(-lim, lim)
    ax_a.set_ylim(-lim, lim)
    ax_a.set_aspect("equal")
    ax_a.set_xlabel(r"$x_1$")
    ax_a.set_ylabel(r"$x_2$")

    # ---- panel B: ensembles from the exterior IC ----------------------------------
    z0 = torch.tensor(args.ic, dtype=torch.float32)
    ts = torch.linspace(0.0, args.t1, round(args.t1 / 0.02) + 1)
    paths_true = ensemble(true_sys, z0, ts, args.n_paths, args.seed, args.dt)
    mean_mpi = ensemble(mpinsde, z0, ts, args.n_paths, args.seed + 1, args.dt).mean(dim=1)
    mean_bas = ensemble(baseline, z0, ts, args.n_paths, args.seed + 2, args.dt).mean(dim=1)

    for k in range(paths_true.shape[1]):
        ax_b.plot(paths_true[:, k, 0], paths_true[:, k, 1], color="#bbbbbb", lw=0.3,
                 alpha=0.6, zorder=1)
    mean_true = paths_true.mean(dim=1)
    ax_b.plot(mean_true[:, 0], mean_true[:, 1], color=COL["true"], lw=1.4, ls="-",
             zorder=4, label="true (ensemble mean)")
    ax_b.plot(mean_bas[:, 0], mean_bas[:, 1], color=COL["NeuralSDE"], lw=1.2, ls=":",
             zorder=3, label="NeuralSDE")
    ax_b.plot(mean_mpi[:, 0], mean_mpi[:, 1], color=COL["MPINSDE"], lw=1.2, ls="-",
             zorder=5, label="MPINSDE")
    ax_b.plot(wells[:, 0], wells[:, 1], "*", color="#333333", ms=7, zorder=6)
    ax_b.plot(*args.ic, "X", color=COL["MPINSDE"], ms=6, zorder=6)
    ax_b.add_patch(plt.Rectangle((-1, -1), 2, 2, fill=False, ls="-", lw=0.8,
                                edgecolor="#0072B2", zorder=2))
    ax_b.set_xlabel(r"$x_1$")
    ax_b.set_ylabel(r"$x_2$")
    ax_b.legend(loc="upper left", frameon=False, handlelength=2.0,
               borderaxespad=0.2)
    ax_b.set_aspect("equal")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight",
                metadata={"CreationDate": None, "Creator": None, "Producer": None})
    # provenance beside the artefact (S8.1): which checkpoints drew panel B
    args.out.with_suffix(".json").write_text(json.dumps({
        "mpinsde": str(args.mpinsde), "baseline": str(args.baseline),
        "ic": list(args.ic), "n_paths": args.n_paths, "dt": args.dt,
        "seed": args.seed, "lambda_phys": cfg.sde.lambda_phys,
        "train_seed": cfg.core.seed, "epochs": cfg.core.epochs}, indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
