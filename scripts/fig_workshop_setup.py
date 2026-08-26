"""Figure 1 of the workshop paper: the testbed, the support strata, and one extrapolation.

Left: the Tier-1 double-well potential, the training-support box, and the evaluation
strata (sup-norm bands about the box centre, in box half-widths -- the same definition
``evaluation.EXTRAP_STRATA`` rules on).  Right: from a single out-of-support initial
condition, the true SDE ensemble against the mean paths of two trained checkpoints read
straight from run directories (config.json + best.pt), integrated at the evaluation step.

Output: vector PDF, 5.5 in wide, serif, 8/9 pt.

Usage:
    python scripts/fig_workshop_setup.py \
        --mpinsde results/extrap/extrap.MPINeuralSDE-4033bdca050c-0 \
        --baseline results/extrap/extrap.NeuralSDE-4307d3bcd30c-0 \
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
    ap.add_argument("--dt", type=float, default=1e-3,
                    help="evaluation step (the dt the extrapolation ceiling was measured at)")
    ap.add_argument("--seed", type=int, default=0, help="Brownian seed for the figure")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    mpinsde, cfg = load_model(args.mpinsde)
    baseline, _ = load_model(args.baseline)
    true_sys = DoubleWell2D(sigma=0.5)

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(5.5, 2.55), layout="constrained")

    # ---- panel A: potential + support strata --------------------------------------
    lim = 2.05
    xs = np.linspace(-lim, lim, 401)
    gx, gy = np.meshgrid(xs, xs)
    pts = torch.stack([torch.tensor(gx.ravel()), torch.tensor(gy.ravel())], dim=-1).float()
    pot = true_sys.potential(pts).reshape(gx.shape).numpy()
    levels = np.geomspace(0.02, pot.max(), 12)
    half = 1.0  # training box [-1, 1]^2: centre 0, half-width 1 (run config ic_low/high)
    # exterior band: from the box edge out to the plot limit (the ceiling is 4.0 half-widths)
    ax_a.add_patch(plt.Rectangle((-lim, -lim), 2 * lim, 2 * lim, color="C1", alpha=0.15,
                                 lw=0, label="exterior stratum"))
    ax_a.add_patch(plt.Rectangle((-half, -half), 2 * half, 2 * half, color="white", lw=0))
    ax_a.contour(gx, gy, pot, levels=levels, colors="0.6", linewidths=0.8)
    ax_a.add_patch(plt.Rectangle((-half, -half), 2 * half, 2 * half, fill=False, ls="-",
                                 color="C0", label="training box / boundary"))
    ax_a.add_patch(plt.Rectangle((-0.5 * half, -0.5 * half), half, half, fill=False, ls=":",
                                 color="C0", label="interior stratum"))
    wells = true_sys.wells.numpy()
    ax_a.plot(wells[:, 0], wells[:, 1], "k*", ms=9, label="wells")
    ax_a.plot(*args.ic, "X", color="C3", ms=8, label=r"$z_0$")
    ax_a.set_xlim(-lim, lim)
    ax_a.set_ylim(-lim, lim)
    ax_a.set_aspect("equal")
    ax_a.set_xlabel(r"$x_1$")
    ax_a.set_ylabel(r"$x_2$")
    ax_a.set_title("potential and support strata")

    # ---- panel B: true ensemble vs mean paths of two checkpoints ----------------------
    ts = torch.linspace(0.0, args.t1, round(args.t1 / 0.02) + 1)
    z0 = torch.tensor(args.ic, dtype=torch.float32).unsqueeze(0)
    paths_true = ensemble(true_sys, z0, ts, args.n_paths, args.seed, args.dt)
    mean_mpi = ensemble(mpinsde, z0, ts, args.n_paths, args.seed + 1, args.dt).mean(dim=1)
    mean_bas = ensemble(baseline, z0, ts, args.n_paths, args.seed + 2, args.dt).mean(dim=1)
    for k in range(args.n_paths):
        ax_b.plot(paths_true[:, k, 0], paths_true[:, k, 1], color="0.75", lw=0.5,
                  label="true paths" if k == 0 else None)
    mean_true = paths_true.mean(dim=1)
    ax_b.plot(mean_true[:, 0], mean_true[:, 1], color="C0", label="true mean")
    ax_b.plot(mean_bas[:, 0], mean_bas[:, 1], color="C1", label="NeuralSDE mean")
    ax_b.plot(mean_mpi[:, 0], mean_mpi[:, 1], color="C2", label="MPINSDE mean")
    ax_b.plot(wells[:, 0], wells[:, 1], "k*", ms=9, label="wells")
    ax_b.plot(*args.ic, "X", color="C3", ms=8, label=r"$z_0$")
    ax_b.add_patch(plt.Rectangle((-half, -half), 2 * half, 2 * half, fill=False, color="C0",
                                 label="training box / boundary"))
    ax_b.set_xlabel(r"$x_1$")
    ax_b.set_ylabel(r"$x_2$")
    ax_b.set_title("one exterior initial condition")
    ax_b.set_aspect("equal")
    # one figure legend below both panels; entries shared by the panels appear once
    handles, labels = [], []
    for ax in (ax_a, ax_b):
        for h, lab in zip(*ax.get_legend_handles_labels(), strict=True):
            if lab not in labels:
                handles.append(h)
                labels.append(lab)
    fig.legend(handles, labels, loc="outside lower center", ncol=3, fontsize="small")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight",
                metadata={"CreationDate": None, "Creator": None, "Producer": None})
    # provenance beside the artefact: which checkpoints drew panel B
    args.out.with_suffix(".json").write_text(json.dumps({
        "mpinsde": str(args.mpinsde), "baseline": str(args.baseline),
        "ic": list(args.ic), "n_paths": args.n_paths, "dt": args.dt,
        "seed": args.seed, "lambda_phys": cfg.sde.lambda_phys,
        "train_seed": cfg.core.seed, "epochs": cfg.core.epochs}, indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
