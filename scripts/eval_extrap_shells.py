#!/usr/bin/env python
"""Extrapolation, measured where it can be measured: per-shell errors outside the training box.

    python scripts/eval_extrap_shells.py --runs-root results --filter box0.5 \
        --shells 0.25 0.5 0.75 1.0 1.5 --out results/derived/extrap_shells_box0.5.json
    python scripts/eval_extrap_shells.py --runs-root results --filter '' \
        --shells 0.5 1.0 1.25 1.5 2.0 --out results/derived/extrap_shells_box1.json     # shipped runs

For every 3000-epoch run directory (filtered by a name substring) and every sup-norm shell
``(r_lo, r_hi]`` about the origin (absolute units), from ``n_ics`` ICs uniform in radius on the
shell, ``n_paths`` CRN paths per IC over ``[0, t1]`` at ``dt_eval``:

* ``mse_oos``  -- strong MSE over only the (time, path) samples at which the TRUE state is
  outside the training box ``[-h, h]^2`` (the out-of-support samples; ``frac_oos`` is their
  share), and ``mse_full`` over all samples;
* ``mse_step1`` -- strong error after ONE observation interval (``dt_obs``) from the shell ICs,
  i.e. extrapolation before any recovery;
* ``train_occupancy`` (top level, per distinct training box) -- the share of (time x path)
  samples of TRUE trajectories from ICs uniform in the training box whose sup-radius exceeds
  each shell edge: which shells the training data can have visited at all;
* ``drift_err`` -- RMS-relative drift error ``sqrt(E|f_theta-f|^2/E|f|^2)`` on a grid of
  states on the shell, ``sigma_err`` -- mean |g_theta - sigma| / sigma there, and
  ``f_over_L`` -- the true drift's sup-norm on the shell over the clamp ``L``: the
  representability ratio (a cell cannot be blamed where this exceeds 1).

Non-finite paths are censored per shell and the rate reported.  Eval-only.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import torch

from mpinde.core.config import RunConfig
from mpinde.core.seeding import SeedContext, split_context, split_stream
from mpinde.sde.brownian import BrownianSpec
from mpinde.sde.model import MPINeuralSDE
from mpinde.sde.solvers import SDESolver
from mpinde.systems.sde.double_well_2d import DoubleWell2D


def shell_ics(lo: float, hi: float, n: int, gen: torch.Generator) -> torch.Tensor:
    u = torch.rand((n, 2), generator=gen, dtype=torch.float64) * 2.0 - 1.0
    u = u / u.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    r = lo + (hi - lo) * torch.rand((n, 1), generator=gen, dtype=torch.float64)
    return (u * r).float()


def shell_grid(lo: float, hi: float, n_ring: int = 360, n_r: int = 8) -> torch.Tensor:
    theta = torch.linspace(0, 2 * math.pi, n_ring + 1)[:-1]
    ring = torch.stack([torch.cos(theta), torch.sin(theta)], -1)
    ring = ring / ring.abs().amax(dim=-1, keepdim=True)
    rs = torch.linspace(lo, hi, n_r + 1)[1:]
    return torch.cat([ring * r for r in rs])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-root", type=Path, default=Path("results"))
    ap.add_argument("--filter", default="", help="only run dirs whose name contains this")
    ap.add_argument("--shells", type=float, nargs="+", required=True,
                    help="shell edges r_0 < r_1 < ... (absolute sup-norm); shells (r_i, r_{i+1}]")
    ap.add_argument("--n-ics", type=int, default=16)
    ap.add_argument("--n-paths", type=int, default=32)
    ap.add_argument("--t1", type=float, default=None, help="rollout horizon (default: run's)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    system = DoubleWell2D(sigma=0.5)
    edges = list(args.shells)
    if edges[0] > 0.0:
        edges = [0.0, *edges]
    rows = []
    occupancy: dict[str, dict[str, float]] = {}
    root = args.runs_root / "extrap" if (args.runs_root / "extrap").is_dir() else args.runs_root
    for d in sorted(root.glob("extrap.*")):
        if args.filter not in d.name or not (d / "best.pt").exists():
            continue
        meta = json.loads((d / "meta.json").read_text())
        cfg = RunConfig.from_dict(json.loads((d / "config.json").read_text()))
        if meta.get("status") != "ok" or cfg.core.epochs != 3000:
            continue
        model = MPINeuralSDE.from_config(cfg)
        model.load_state_dict(torch.load(d / "best.pt", map_location="cpu"))
        model.eval()
        h = float(cfg.core.ic_high[0])
        t1 = cfg.core.t1 if args.t1 is None else args.t1
        n_obs = round((t1 - cfg.core.t0) / cfg.core.dt_obs) + 1
        ts = torch.linspace(cfg.core.t0, t1, n_obs)
        solver = SDESolver(method=cfg.eval.solver, dt=cfg.eval.dt_eval)
        gen = split_context("val").fork(split_stream("val", "shell_ics"))
        ctx = SeedContext(cfg.core.seed, torch.Generator().manual_seed(cfg.core.seed))
        if f"{h:g}" not in occupancy:
            occ_gen = torch.Generator().manual_seed(1)
            z_tr = (torch.rand(2048, 2, generator=occ_gen) * 2.0 - 1.0) * h
            occ_bm = BrownianSpec(size=(2048, 2), t0=cfg.core.t0, t1=cfg.core.t1,
                                  stream="eval:train_occupancy", dt=cfg.core.dt).build(
                SeedContext(0, torch.Generator().manual_seed(0)))
            with torch.no_grad():
                tr = SDESolver(method="euler", dt=cfg.core.dt).integrate(
                    system, z_tr, torch.linspace(cfg.core.t0, cfg.core.t1, cfg.core.n_obs),
                    bm=occ_bm)
            rad = tr.abs().amax(-1)
            occupancy[f"{h:g}"] = {f"{e:g}": float((rad > e).float().mean()) for e in edges}
        row = {"cell": cfg.method, "seed": cfg.core.seed, "lambda_phys": cfg.sde.lambda_phys,
               "run_dir": d.name, "box_half_width": h, "L": cfg.core.wrapper_limit,
               "physics_norm": cfg.sde.physics_norm, "shells": {}}
        t0 = torch.zeros(())
        for lo, hi in itertools.pairwise(edges):
            ics = shell_ics(lo, hi, args.n_ics, gen)
            z0 = ics.repeat_interleave(args.n_paths, dim=0)
            bm = BrownianSpec(size=(z0.shape[0], 2), t0=cfg.core.t0, t1=t1,
                              stream="eval:shells", dt=cfg.eval.dt_eval).build(ctx)
            with torch.no_grad():
                pred = solver.integrate(model, z0, ts, bm=bm)
                true = solver.integrate(system, z0, ts, bm=bm)
                ok = torch.isfinite(pred).all(dim=(0, 2)) & torch.isfinite(true).all(dim=(0, 2))
                p, t = pred[:, ok], true[:, ok]
                sq = ((p - t) ** 2).sum(-1)                               # (T, B)
                oos = (t.abs().amax(dim=-1) > h)                          # true state outside
                grid = shell_grid(lo, hi)
                f_true = system.drift(t0, grid)
                f_model = model.drift(t0, grid)
                g_model = model.diffusion(t0, grid)
            out = {
                "n_paths": int(ok.sum()), "nonfinite_frac": 1.0 - float(ok.float().mean()),
                "frac_oos": float(oos.float().mean()),
                "mse_full": float(sq.mean()) if p.shape[1] else float("nan"),
                "mse_oos": float(sq[oos].mean()) if bool(oos.any()) else float("nan"),
                "mse_step1": float(sq[1].mean()) if p.shape[1] else float("nan"),
                "drift_err": float(torch.sqrt(((f_model - f_true) ** 2).sum(-1).mean()
                                              / (f_true ** 2).sum(-1).mean())),
                "sigma_err": float((g_model - float(system.sigma)).abs().mean()
                                   / float(system.sigma)),
                "f_over_L": float(f_true.abs().amax() / cfg.core.wrapper_limit),
            }
            row["shells"][f"({lo:g},{hi:g}]"] = out
        rows.append(row)
        print(d.name, {k: round(v["mse_oos"], 4) for k, v in row["shells"].items()}, flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"edges": edges, "n_ics": args.n_ics, "n_paths": args.n_paths,
                                    "train_occupancy": occupancy, "rows": rows}, indent=1))
    print(f"wrote {args.out} ({len(rows)} runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
