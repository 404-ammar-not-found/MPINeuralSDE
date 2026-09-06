"""Figure 2 of the workshop paper: what extrapolates, shown.

Panel (a): from a ring of unvisited ICs at sup-norm radius 0.9, a cloud of true noisy
paths per IC and, over it, the mean of the same number of noisy paths of the true SDE,
the seed-0 baseline and MPINSDE, all driven by the same Brownian paths (common random
numbers): the curved descent MPINSDE follows and the baseline cuts, visible.  Panel (b): the strong
error over time from held-out ICs on the unvisited shell $(0.75,1]$ (same ICs and CRN
paths as the arm's evaluation), all four cells: the gap opens in the first observation
intervals, before the true paths reach the training box, and +MIC tracks MPINSDE
throughout (the gain is the MIC treatment's).

Usage:
    python scripts/fig_extrap_mech.py \
        --base results/extrap/extrap.NeuralSDE.box0.5.L200-96b944cd08ee-0 \
        --phys results/extrap/extrap.NeuralSDE+phys.box0.5.L200-0c041418b0ad-0 \
        --mic results/extrap/extrap.NeuralSDE+MIC.box0.5.L200-e6f5002b61aa-0 \
        --mpinsde results/extrap/extrap.MPINeuralSDE.box0.5.L200-5572e01183e7-0 \
        --out paper/figures/fig_extrap_mech.pdf
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from mpinde.core.seeding import SeedContext, split_context, split_stream
from mpinde.sde.brownian import BrownianSpec
from mpinde.sde.solvers import SDESolver
from mpinde.systems.sde.double_well_2d import DoubleWell2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shipped import load_checkpoint, shell_ics  # scripts/ is not a package

CELLS = ("base", "phys", "mic", "mpinsde")
LABEL = {"base": "NeuralSDE", "phys": "+phys", "mic": "+MIC", "mpinsde": "MPINSDE"}
COLOR = {"base": "C0", "phys": "C1", "mic": "C2", "mpinsde": "C3"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    for k in CELLS:
        ap.add_argument("--" + k, type=Path, required=True)
    ap.add_argument("--radius", type=float, default=0.9)
    ap.add_argument("--n-ring", type=int, default=8)
    ap.add_argument("--t-ring", type=float, default=0.5)
    ap.add_argument("--n-cloud", type=int, default=16)
    ap.add_argument("--t-err", type=float, default=3.0)
    ap.add_argument("--n-ics", type=int, default=16)
    ap.add_argument("--n-paths", type=int, default=32)
    ap.add_argument("--out", type=Path, required=True, help="panel (a): drift-only descent")
    ap.add_argument("--out-b", type=Path, default=None,
                    help="panel (b): error over time (default: <out stem>_b.pdf)")
    args = ap.parse_args(argv)
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.titlesize": 8.5})
    true_sys = DoubleWell2D(sigma=0.5)
    models = {}
    cfg = None
    for k in CELLS:
        models[k], cfg = load_checkpoint(getattr(args, k))
    h = float(cfg.core.ic_high[0])
    wells = true_sys.wells.numpy()

    out_b = args.out_b or args.out.with_name(args.out.stem + "_b" + args.out.suffix)
    fig_a, ax_a = plt.subplots(figsize=(2.3, 2.55), layout="constrained")
    fig_b, ax_b = plt.subplots(figsize=(4.0, 1.75), layout="constrained")

    # ---- (a) one noisy path per IC from a ring of unvisited ICs, common noise ------
    theta = torch.linspace(0, 2 * math.pi, args.n_ring + 1)[:-1] + math.pi / args.n_ring
    ring = torch.stack([torch.cos(theta), torch.sin(theta)], -1)
    ring = ring / ring.abs().amax(-1, keepdim=True) * args.radius
    dt = cfg.eval.dt_eval
    solver = SDESolver(method=cfg.eval.solver, dt=dt)
    ts_ring = torch.linspace(0.0, args.t_ring, round(args.t_ring / dt) + 1)
    z0_ring = ring.repeat_interleave(args.n_cloud, dim=0)
    bm_ring = BrownianSpec(size=(z0_ring.shape[0], 2), t0=0.0, t1=args.t_ring,
                           stream="eval:ring", dt=dt).build(SeedContext(0))
    with torch.no_grad():
        cloud = {k: solver.integrate(m, z0_ring, ts_ring, bm=bm_ring)
                 .reshape(len(ts_ring), args.n_ring, args.n_cloud, 2)
                 for k, m in (("true", true_sys), ("base", models["base"]),
                              ("mpinsde", models["mpinsde"]))}
    paths = {k: v.mean(2) for k, v in cloud.items()}            # CRN mean per IC
    for k in range(args.n_ring):
        for j in range(args.n_cloud):
            ax_a.plot(cloud["true"][:, k, j, 0], cloud["true"][:, k, j, 1], color="0.75",
                      lw=0.4, alpha=0.6, zorder=0,
                      label="true paths" if k == j == 0 else None)
    for k in range(args.n_ring):
        ax_a.plot(paths["true"][:, k, 0], paths["true"][:, k, 1], color="0.55", lw=1.6,
                  solid_capstyle="round", label="true mean" if k == 0 else None, zorder=1)
        ax_a.plot(paths["base"][:, k, 0], paths["base"][:, k, 1], color=COLOR["base"],
                  lw=1.0, label="NeuralSDE mean" if k == 0 else None, zorder=2)
        ax_a.plot(paths["mpinsde"][:, k, 0], paths["mpinsde"][:, k, 1],
                  color=COLOR["mpinsde"], lw=1.0, ls=(0, (3, 1.5)),
                  label="MPINSDE mean" if k == 0 else None, zorder=3)
    ax_a.plot(ring[:, 0], ring[:, 1], "o", ms=3, color="k", zorder=4,
              label="ICs, sup-radius 0.9")
    ax_a.add_patch(plt.Rectangle((-h, -h), 2 * h, 2 * h, fill=False, color="k",
                                 ls=(0, (2, 2)), lw=0.9, label="training box"))
    ax_a.plot(wells[:, 0], wells[:, 1], "k*", ms=8, zorder=4, label="wells")
    lim = 1.02
    ax_a.set_xlim(-lim, lim)
    ax_a.set_ylim(-lim, lim)
    ax_a.set_aspect("equal")
    ax_a.set_xticks([])
    ax_a.set_yticks([])

    # ---- (b) strong error over time from shell ICs, all four cells ----------------
    # exactly the arm's evaluation (eval_extrap_shells.py): full horizon, the same
    # `shell_ics` draws and the Brownian tree built 4th in the ctx stream (after the three
    # inner shells), so t=0.1 equals the eval's mse_step1.
    t1 = cfg.core.t1
    n_obs = round((t1 - cfg.core.t0) / cfg.core.dt_obs) + 1
    ts = torch.linspace(cfg.core.t0, t1, n_obs)
    entry = None
    keep = ts <= args.t_err + 1e-9
    for k in CELLS:
        m = models[k]
        gen = split_context("val").fork(split_stream("val", "shell_ics"))
        seed = json.loads((getattr(args, k) / "config.json").read_text())["core"]["seed"]
        ctx = SeedContext(seed)
        for lo, hi in ((0.0, 0.25), (0.25, 0.5), (0.5, 0.75)):
            prev = shell_ics(lo, hi, args.n_ics, gen)
            BrownianSpec(size=(prev.shape[0] * args.n_paths, 2), t0=cfg.core.t0, t1=t1,
                         stream="eval:shells", dt=cfg.eval.dt_eval).build(ctx)
        ics = shell_ics(0.75, 1.0, args.n_ics, gen)
        z0 = ics.repeat_interleave(args.n_paths, dim=0)
        bm = BrownianSpec(size=(z0.shape[0], 2), t0=cfg.core.t0, t1=t1,
                          stream="eval:shells", dt=cfg.eval.dt_eval).build(ctx)
        with torch.no_grad():
            pred = solver.integrate(m, z0, ts, bm=bm)
            true = solver.integrate(true_sys, z0, ts, bm=bm)
            sq = ((pred - true) ** 2).sum(-1).mean(-1)                  # (T,)
        ax_b.plot(ts[keep][1:], sq[keep][1:], color=COLOR[k], lw=1.2, label=LABEL[k])
        if entry is None:
            rad = true.abs().amax(-1)
            inside = (rad <= h).int().cummax(0).values.bool()
            first = (rad <= h).float().argmax(0)
            entry = float(ts[first[inside[-1]]].median())
            print(f"seed-0 {k} t=0.1 strong error: {float(sq[1]):.6f}")
    ax_b.axvline(entry, color="0.4", lw=0.7, ls=":")
    ax_b.set_yscale("log")
    ax_b.set_yticks([2e-3, 5e-3, 1e-2, 2e-2, 4e-2])
    ax_b.set_yticklabels([r"$2{\times}10^{-3}$", r"$5{\times}10^{-3}$", r"$10^{-2}$",
                          r"$2{\times}10^{-2}$", r"$4{\times}10^{-2}$"])
    ax_b.yaxis.set_minor_formatter(plt.NullFormatter())
    ax_b.set_xlim(float(ts[1]) * 0.5, args.t_err)
    ax_b.set_xlabel(r"rollout time $t$")
    ax_b.set_ylabel("strong error")
    ax_b.set_title("strong error over time, shell $(0.75,1]$")
    ax_b.legend(fontsize=6.5, loc="lower right", ncol=2, columnspacing=0.9)
    hnd, lab = ax_a.get_legend_handles_labels()
    fig_a.legend(hnd, lab, loc="outside lower center", ncol=2, fontsize=6.5,
                 columnspacing=0.9, handlelength=1.6)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"CreationDate": None, "Creator": None, "Producer": None}
    fig_a.savefig(args.out, bbox_inches="tight", metadata=meta)
    fig_b.savefig(out_b, bbox_inches="tight", metadata=meta)
    args.out.with_suffix(".json").write_text(json.dumps({
        **{k: str(getattr(args, k)) for k in CELLS},
        "radius": args.radius, "n_ring": args.n_ring, "t_ring": args.t_ring,
        "n_cloud": args.n_cloud,
        "t_err": args.t_err, "n_ics": args.n_ics, "n_paths": args.n_paths,
        "median_entry": entry}, indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
