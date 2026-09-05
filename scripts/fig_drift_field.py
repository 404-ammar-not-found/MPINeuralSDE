"""Appendix figure: learned drift field per cell, on the double well.

The honest SDE analogue of a phase portrait. An overdamped gradient system is dissipative,
so trajectories relax to points and a trajectory plot barely separates the cells; what
separates them is the learned drift f_theta itself. Each panel streamplots f_theta over the
(x1, x2) plane, coloured by |f_theta|, with the true wells (stars) and saddle (x) marked and
the true separatrix x1+x2=0 dotted. The readable signal is whether the field has two basins
with a barrier at the saddle: the baseline and +phys under-curve it, +MIC and MPINSDE recover
it. Rightmost panel: the true field -grad V for reference.

Usage: the four seed-0 lambda=0.01 run dirs (see reproduce.sh).
"""
from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from mpinde.systems.sde.double_well_2d import DoubleWell2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shipped import load_checkpoint  # scripts/ is not a package

Drift = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def load(run_dir: Path) -> torch.nn.Module:
    return load_checkpoint(run_dir)[0]


def field(drift: Drift, xx: np.ndarray, yy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pts = torch.tensor(np.stack([xx.ravel(), yy.ravel()], -1), dtype=torch.float32)
    with torch.no_grad():
        f = drift(torch.zeros(()), pts).numpy()
    return f[:, 0].reshape(xx.shape), f[:, 1].reshape(xx.shape)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "phys", "mic", "mpinsde"):
        ap.add_argument("--" + k, type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lim", type=float, default=1.0, help="half-width of the plotted plane")
    ap.add_argument("--train-box", type=float, default=None,
                    help="draw the training-IC box [-b, b]^2 (extrapolation arm: 0.5)")
    a = ap.parse_args(argv)
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.titlesize": 9})
    true = DoubleWell2D()
    wells = np.array([[0.25, 0.25], [-0.25, -0.25]])
    lim = a.lim
    g = np.linspace(-lim, lim, 26)
    xx, yy = np.meshgrid(g, g)
    cells = [("NeuralSDE", load(a.base)), ("+phys", load(a.phys)),
             ("+MIC", load(a.mic)), ("$\\bf{MPINSDE}$", load(a.mpinsde)),
             ("true $-\\nabla V$", true)]
    # common colour scale from the true field magnitude
    u0, v0 = field(true, xx, yy)
    inbox = (np.abs(xx) <= 1.0) & (np.abs(yy) <= 1.0)
    vmax = float(np.hypot(u0, v0)[inbox].max())  # scale from |x|<=1: corners saturate
    fig, axes = plt.subplots(1, 5, figsize=(8.0, 1.85), sharex=True, sharey=True)
    for ax, (name, m) in zip(axes, cells, strict=True):
        u, w = field(m, xx, yy)
        mag = np.hypot(u, w)
        ax.streamplot(xx, yy, u, w, color=mag, cmap="viridis", density=0.7,
                      linewidth=0.6, arrowsize=0.6, norm=plt.Normalize(0, vmax))
        ax.plot(wells[:, 0], wells[:, 1], "k*", ms=7)
        ax.plot(0, 0, "kx", ms=5)
        ax.plot([-lim, lim], [lim, -lim], "k:", lw=0.6)  # separatrix x1+x2=0
        if a.train_box is not None:
            b = a.train_box
            ax.add_patch(plt.Rectangle((-b, -b), 2 * b, 2 * b, fill=False, color="w", lw=1.0))
            ax.add_patch(plt.Rectangle((-b, -b), 2 * b, 2 * b, fill=False, color="k",
                                       ls=(0, (2, 2)), lw=1.0))
        ax.set_title(name)
        ax.set_xlabel("$x_1$")
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
    axes[0].set_ylabel("$x_2$")
    fig.subplots_adjust(left=0.05, right=0.995, top=0.85, bottom=0.2, wspace=0.1)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, bbox_inches="tight",
                metadata={"CreationDate": None, "Creator": None, "Producer": None})
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
