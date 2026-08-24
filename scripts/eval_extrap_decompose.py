#!/usr/bin/env python
"""What exactly extrapolates? Decompose the extrapolation arm's out-of-support gain.

    python scripts/eval_extrap_decompose.py --runs-root results --filter box0.5.L200 \
        --shells 0.25 0.5 0.75 1.0 1.5 --out results/derived/extrap_decompose_box0.5.json

Same run dirs, ICs, CRN paths and shells as ``eval_extrap_shells.py`` (identical seeding, so
``mse_oos`` here must reproduce that script's numbers -- the built-in validation), plus three
decompositions of each shell's out-of-support strong error, distinguishing three readings of
the gain:

* ``mse_ode_oos``   -- drift-only: model drift integrated as an ODE against the true drift
  ODE from the same ICs, error counted where the true ODE state is outside the box.  If the
  gap survives with the diffusion removed, the gain is in the drift, not the noise amplitude.
* ``mse_pre_entry`` / ``mse_post_entry`` -- the strong error's out-of-support samples split
  by whether the true path has already entered the training box once (sup-radius <= h).  If
  the gap lives pre-entry, it is genuine out-of-support behaviour, not recovery after
  re-entry.  ``frac_oos_pre`` is the pre-entry share of out-of-support samples,
  ``median_t_entry`` the median first-entry time.
* ``mse_mean_oos``  -- ensemble mean path against the true ensemble mean on out-of-support
  samples (of the true mean): the noise amplitude largely cancels in the mean, so a gap here
  is mean dynamics, not sigma.

Excludes ``.resid2`` and ``.colloc`` variants.  Eval-only; no training.
"""

from __future__ import annotations

import argparse
import itertools
import json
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


def ode_rollout(drift, z0: torch.Tensor, ts: torch.Tensor, dt: float) -> torch.Tensor:
    """Euler ODE rollout of `drift`, saved at ts (matches the SDE solver's grid logic)."""
    out = [z0]
    z = z0
    t = float(ts[0])
    zero = torch.zeros(())
    for t_next in ts[1:]:
        n_sub = max(1, round((float(t_next) - t) / dt))
        h_sub = (float(t_next) - t) / n_sub
        for _ in range(n_sub):
            z = z + drift(zero, z) * h_sub
        t = float(t_next)
        out.append(z)
    return torch.stack(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-root", type=Path, default=Path("results"))
    ap.add_argument("--filter", default="box0.5.L200")
    ap.add_argument("--shells", type=float, nargs="+", required=True)
    ap.add_argument("--n-ics", type=int, default=16)
    ap.add_argument("--n-paths", type=int, default=32)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    system = DoubleWell2D(sigma=0.5)
    edges = list(args.shells)
    if edges[0] > 0.0:
        edges = [0.0, *edges]
    rows = []
    root = args.runs_root / "extrap" if (args.runs_root / "extrap").is_dir() else args.runs_root
    for d in sorted(root.glob("extrap.*")):
        name = d.name
        if (args.filter not in name or ".resid2" in name or ".colloc" in name
                or not (d / "best.pt").exists()):
            continue
        meta = json.loads((d / "meta.json").read_text())
        cfg = RunConfig.from_dict(json.loads((d / "config.json").read_text()))
        if meta.get("status") != "ok" or cfg.core.epochs != 3000:
            continue
        model = MPINeuralSDE.from_config(cfg)
        model.load_state_dict(torch.load(d / "best.pt", map_location="cpu"))
        model.eval()
        h = float(cfg.core.ic_high[0])
        t1 = cfg.core.t1
        n_obs = round((t1 - cfg.core.t0) / cfg.core.dt_obs) + 1
        ts = torch.linspace(cfg.core.t0, t1, n_obs)
        solver = SDESolver(method=cfg.eval.solver, dt=cfg.eval.dt_eval)
        gen = split_context("val").fork(split_stream("val", "shell_ics"))
        ctx = SeedContext(cfg.core.seed, torch.Generator().manual_seed(cfg.core.seed))
        row = {"cell": cfg.method, "seed": cfg.core.seed, "lambda_phys": cfg.sde.lambda_phys,
               "run_dir": name, "box_half_width": h, "L": cfg.core.wrapper_limit,
               "shells": {}}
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
                rad = t.abs().amax(dim=-1)                                # (T, B)
                oos = rad > h
                # --- pre/post first box entry of the TRUE path -------------------------
                entered = (rad <= h).int().cummax(dim=0).values.bool()    # (T, B)
                pre, post = oos & ~entered, oos & entered
                inside_any = entered[-1]
                first_in = torch.where(
                    inside_any, (rad <= h).float().argmax(dim=0),
                    torch.full_like(entered[-1], -1, dtype=torch.long))
                t_entry = ts[first_in[inside_any]] if bool(inside_any.any()) else torch.tensor([])
                # --- drift-only ODE ----------------------------------------------------
                ode_pred = ode_rollout(model.drift, ics, ts, cfg.eval.dt_eval)
                ode_true = ode_rollout(system.drift, ics, ts, cfg.eval.dt_eval)
                ode_ok = (torch.isfinite(ode_pred).all(dim=(0, 2))
                          & torch.isfinite(ode_true).all(dim=(0, 2)))
                osq = ((ode_pred[:, ode_ok] - ode_true[:, ode_ok]) ** 2).sum(-1)
                o_oos = ode_true[:, ode_ok].abs().amax(dim=-1) > h
                # --- ensemble mean path ------------------------------------------------
                p_mean = pred.reshape(pred.shape[0], args.n_ics, args.n_paths, 2).nanmean(2)
                t_mean = true.reshape(true.shape[0], args.n_ics, args.n_paths, 2).nanmean(2)
                m_ok = (torch.isfinite(p_mean).all(dim=(0, 2))
                        & torch.isfinite(t_mean).all(dim=(0, 2)))
                msq = ((p_mean[:, m_ok] - t_mean[:, m_ok]) ** 2).sum(-1)
                m_oos = t_mean[:, m_ok].abs().amax(dim=-1) > h
            out = {
                "n_paths": int(ok.sum()), "frac_oos": float(oos.float().mean()),
                "mse_oos": float(sq[oos].mean()) if bool(oos.any()) else float("nan"),
                "mse_pre_entry": float(sq[pre].mean()) if bool(pre.any()) else float("nan"),
                "mse_post_entry": float(sq[post].mean()) if bool(post.any()) else float("nan"),
                "frac_oos_pre": float(pre.sum() / oos.sum()) if bool(oos.any()) else float("nan"),
                "frac_paths_entered": float(inside_any.float().mean()),
                "median_t_entry": float(t_entry.median()) if t_entry.numel() else float("nan"),
                "mse_ode_oos": float(osq[o_oos].mean()) if bool(o_oos.any()) else float("nan"),
                "mse_ode_full": float(osq.mean()),
                "mse_mean_oos": float(msq[m_oos].mean()) if bool(m_oos.any()) else float("nan"),
            }
            row["shells"][f"({lo:g},{hi:g}]"] = out
        rows.append(row)
        print(name, {k: (round(v["mse_oos"], 4), round(v["mse_ode_oos"], 4))
                     for k, v in row["shells"].items()}, flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"edges": edges, "n_ics": args.n_ics,
                                    "n_paths": args.n_paths, "rows": rows}, indent=1))
    print(f"wrote {args.out} ({len(rows)} runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
