#!/usr/bin/env python
"""Drift recovery, effective barrier and the EM-bias-by-region diagnostic, eval-only.

For every shipped checkpoint (``results/extrap/extrap.*``, 3000 epochs, status ok):

* drift error  ``E_z ||f_theta(z) - f(z)|| / ||f(z)||`` over (a) exact stationary samples,
  (b) a uniform grid on the training box, (c) a grid on the exterior band (sup-norm 1..2);
* the effective barrier of the LEARNED drift along the reaction coordinate x1 = x2 from the
  saddle (0,0) to the well (1/4,1/4): ``dV_eff = int f_theta . dr`` (true value 0.25), with
  the curvature of the effective potential at the well and the saddle, and the Kramers
  exponent ``2 dV_eff / sigma_hat^2`` against the true ``2 * 0.25 / 0.5^2 = 2``;
* the model's diffusion at the wells and at the origin (the EM-bias mechanism question).

And once, for the TRUE system (an objective property, not a model property): the implied
Euler--Maruyama diffusion estimate ``E[YY^T | x]/Delta`` at ``Delta = dt_obs`` with the
true drift, averaged over states drawn from (i) the uniform box sampler, (ii) the MIC
sampler (half uniform, half log-uniform near the origin), (iii) the stationary law -- i.e.
how biased the EM objective is where each curriculum puts its data.

    python scripts/eval_drift_recovery.py --runs-root results --out runs/drift_recovery.json
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable
from pathlib import Path

import torch

from mpinde.core.config import RunConfig
from mpinde.core.ic_samplers import MICSampler, UniformSampler
from mpinde.sde.model import MPINeuralSDE
from mpinde.sde.solvers import SDESolver
from mpinde.systems.sde.double_well_2d import DoubleWell2D

SIGMA = 0.5
TRUE_BARRIER = 0.25  # V(0,0) - V(1/4,1/4) for the paper's potential


def rel_drift_err(model: MPINeuralSDE, system: DoubleWell2D, z: torch.Tensor) -> float:
    t0 = torch.zeros(())
    with torch.no_grad():
        f_hat = model.drift(t0, z)
        f = system.drift(t0, z)
    # RMS-relative: sqrt(E||f_hat - f||^2 / E||f||^2); a pointwise ratio is undefined where
    # the true drift vanishes (the wells and the saddle lie inside every region used here).
    num = ((f_hat - f).norm(dim=-1) ** 2).mean().sqrt()
    return float(num / (f.norm(dim=-1) ** 2).mean().sqrt())


def effective_barrier(drift: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
                      n: int = 401) -> dict[str, float]:
    """Line integral of the drift along x1 = x2 from the saddle to the well, plus curvatures."""
    s = torch.linspace(0.0, 0.25, n)
    pts = torch.stack([s, s], dim=-1)
    with torch.no_grad():
        f = drift(torch.zeros(()), pts)
    # component along the unit path direction (1,1)/sqrt(2); ds along the path = sqrt(2) ds_coord
    f_par = (f[:, 0] + f[:, 1]) / math.sqrt(2.0)
    path = s * math.sqrt(2.0)
    dv = float(torch.trapz(f_par, path))            # V(saddle) - V(well) = int_saddle^well f . dr
    # second-order one-sided differences at the endpoints: the first-order default biases the
    # well curvature by h/2 * V''' (15.94 for an exact 16 at n=401)
    dfp = torch.gradient(f_par, spacing=(path,), edge_order=2)[0]  # d f_par / d path = -V_eff''
    return {"barrier": dv, "curv_saddle": float(-dfp[0]), "curv_well": float(-dfp[-1])}


def em_bias_by_region(system: DoubleWell2D, dt_obs: float, n_states: int, n_paths: int,
                      seed: int) -> dict[str, float]:
    gen = torch.Generator().manual_seed(seed)
    regions = {
        "uniform_box": UniformSampler((-1.0, -1.0), (1.0, 1.0)).sample(n_states, generator=gen),
        "mic_sampler": MICSampler(low=(-1.0, -1.0), high=(1.0, 1.0), log_low=(1e-3, 1e-3),
                                  log_high=(1.0, 1.0), signed=True).sample(n_states, generator=gen),
        "stationary": system.sample_stationary(n_states, generator=gen),
    }
    solver = SDESolver(method="euler", dt=1e-3)
    ts = torch.tensor([0.0, dt_obs])
    out = {}
    t0 = torch.zeros(())
    for name, x in regions.items():
        z0 = x.repeat_interleave(n_paths, dim=0)
        with torch.no_grad():
            g2 = torch.Generator().manual_seed(seed + 1)
            paths = solver.integrate(system, z0, ts, generator=g2)
            y = paths[-1] - z0 - system.drift(t0, z0) * dt_obs
        g_hat_sq = (y ** 2).mean(dim=0) / dt_obs           # per-component E[Y_i^2]/Delta
        out[name] = float((g_hat_sq.mean() / SIGMA**2).item())   # implied sigma_hat^2 / sigma^2
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-root", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=Path("runs/drift_recovery.json"))
    ap.add_argument("--n-stationary", type=int, default=4096)
    args = ap.parse_args(argv)
    torch.manual_seed(0)
    system = DoubleWell2D(sigma=SIGMA)
    gen = torch.Generator().manual_seed(0)
    z_stat = system.sample_stationary(args.n_stationary, generator=gen)
    g = torch.linspace(-1.0, 1.0, 41)
    gx, gy = torch.meshgrid(g, g, indexing="ij")
    z_box = torch.stack([gx.ravel(), gy.ravel()], dim=-1)
    ge = torch.linspace(-2.0, 2.0, 81)
    ex, ey = torch.meshgrid(ge, ge, indexing="ij")
    z_all = torch.stack([ex.ravel(), ey.ravel()], dim=-1)
    z_ext = z_all[z_all.abs().max(dim=-1).values > 1.0]
    truth = effective_barrier(system.drift)
    per_run = []
    root = args.runs_root / "extrap" if (args.runs_root / "extrap").is_dir() else args.runs_root
    for d in sorted(root.glob("extrap.*")):
        if not (d / "best.pt").exists():
            continue
        meta = json.loads((d / "meta.json").read_text())
        cfg = RunConfig.from_dict(json.loads((d / "config.json").read_text()))
        if meta.get("status") != "ok" or cfg.core.epochs != 3000:
            continue
        model = MPINeuralSDE.from_config(cfg)
        model.load_state_dict(torch.load(d / "best.pt", map_location="cpu"))
        model.eval()
        bar = effective_barrier(model.drift)
        with torch.no_grad():
            t0 = torch.zeros(())
            g_well = float(model.diffusion(t0, system.wells).mean())
            g_origin = float(model.diffusion(t0, torch.zeros(1, 2)).mean())
            g_stat = float(model.diffusion(t0, z_stat).mean())
        row = {
            "cell": cfg.method, "seed": cfg.core.seed, "lambda_phys": cfg.sde.lambda_phys,
            "run_dir": d.name,
            "drift_err_stationary": rel_drift_err(model, system, z_stat),
            "drift_err_box": rel_drift_err(model, system, z_box),
            "drift_err_exterior": rel_drift_err(model, system, z_ext),
            "barrier_eff": bar["barrier"], "curv_well": bar["curv_well"],
            "curv_saddle": bar["curv_saddle"],
            "g_well": g_well, "g_origin": g_origin, "g_stationary": g_stat,
            # Kramers exponent 2 dV / sigma^2 with the model's own sigma at the wells
            "kramers_exponent": 2.0 * bar["barrier"] / max(g_well, 1e-12) ** 2,
        }
        per_run.append(row)
        print(f"{row['cell']:16s} lam={row['lambda_phys']:<5} s{row['seed']:<2} "
              f"drift_err stat/box/ext {row['drift_err_stationary']:.3f}/"
              f"{row['drift_err_box']:.3f}/{row['drift_err_exterior']:.3f}  "
              f"barrier {bar['barrier']:.3f} "
              f"g_well {g_well:.3f} kramers {row['kramers_exponent']:.2f}", flush=True)
    out = {
        "true": {"barrier": truth["barrier"], "curv_well": truth["curv_well"],
                 "curv_saddle": truth["curv_saddle"], "sigma": SIGMA,
                 "kramers_exponent": 2.0 * TRUE_BARRIER / SIGMA**2},
        "em_bias_by_region_sigma2_ratio": em_bias_by_region(system, 0.1, 512, 256, seed=0),
        "per_run": per_run,
        "n_stationary": args.n_stationary,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print("true:", out["true"])
    print("EM implied sigma^2/sigma^2 by region:", out["em_bias_by_region_sigma2_ratio"])
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
