"""Measure what the exterior stratum actually exercises, on the TRUE system.

Two quantities, both needed by the workshop paper's reframing (2026-08-20):

1. **Out-of-support occupancy**: for evaluation ICs drawn exactly as the extrapolation
   runner draws its exterior stratum, the fraction of (time x path) samples of the TRUE
   rollout that lie outside the training box, and the median per-path count of
   out-of-support observation steps.  If this is small, the "exterior" score measures
   recovery from an out-of-support initial condition, not sustained extrapolation.

2. **Drift magnitude vs the representable ceiling**: the true drift's sup-norm on the
   sup-radius shells r = 1..4 against the drift wrapper's soft clamp bound.  Where the
   true drift exceeds what any cell can represent, cells fail identically and
   between-cell differences compress.

Writes ``runs/support_occupancy.json`` (a measured artefact, §8.1) which
``build_workshop_table.py`` reads into paper macros.

Usage (from mpinde/):
    python scripts/probe_support_occupancy.py \
        --config runs/extrap.MPINeuralSDE-4033bdca050c-0/config.json
"""

from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path

import numpy as np
import torch

from mpinde.core.config import RunConfig
from mpinde.core.seeding import SeedContext, split_context, split_stream
from mpinde.experiments.evaluation import _stratified_ics
from mpinde.sde.brownian import BrownianSpec
from mpinde.sde.solvers import SDESolver
from mpinde.systems.sde.double_well_2d import DoubleWell2D


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True,
                    help="config.json of a run whose evaluation draw is to be replicated")
    ap.add_argument("--out", type=Path, default=Path("runs/support_occupancy.json"))
    args = ap.parse_args(argv)

    cfg = RunConfig.from_dict(json.loads(args.config.read_text()))
    system = DoubleWell2D(sigma=0.5)
    device, dtype = torch.device("cpu"), torch.float32

    # The same stratified draw evaluate_strata makes: fixed val-split ICs, seed-dependent
    # Brownian.  Occupancy is a property of the TRUE law, so the model never enters.
    ics, labels = _stratified_ics(
        cfg, cfg.eval.n_ics, split_context("val").fork(split_stream("val", "held_out_ics")),
        device, dtype)
    keep = [i for i, s in enumerate(labels) if s == "exterior"]
    z0 = ics[keep].repeat_interleave(cfg.eval.n_paths, dim=0)
    ts = torch.linspace(cfg.core.t0, cfg.core.t1, cfg.core.n_obs, device=device, dtype=dtype)
    spec = BrownianSpec(size=(int(z0.shape[0]), system.noise_dim), t0=cfg.core.t0,
                        t1=cfg.core.t1, stream="eval:extrap", dt=cfg.eval.dt_eval)
    bm = spec.build(SeedContext(cfg.core.seed, torch.Generator().manual_seed(cfg.core.seed)),
                    device=device, dtype=dtype)
    with torch.no_grad():
        true = SDESolver(method=cfg.eval.solver, dt=cfg.eval.dt_eval).integrate(
            system, z0, ts, bm=bm)

    low = torch.tensor(cfg.core.ic_low, dtype=dtype)
    high = torch.tensor(cfg.core.ic_high, dtype=dtype)
    outside = ((true < low) | (true > high)).any(dim=-1)  # (T, B)
    frac_out = float(outside.float().mean())
    per_path_steps_out = outside.sum(dim=0).float()
    median_steps_out = float(per_path_steps_out.median())

    # Drift sup-norm on sup-radius shells vs the wrapper's ceiling.  The bound is the
    # wrapper's own: soft_clamp(x) = L tanh(x/L) + slope*x, so |out| <= L + slope*|x| once
    # |x| is large; evaluate the true drift on a dense shell sample instead of trusting a
    # closed form for its maximiser.
    shells = {}
    for r in (1.0, 2.0, 3.0, 4.0):
        theta = torch.linspace(0, 2 * float(np.pi), 720)
        ring = torch.stack([torch.cos(theta), torch.sin(theta)], dim=-1)
        # project onto the sup-norm shell of radius r, and include its corners exactly --
        # the cubic drift's sup-norm maximiser sits at a corner, which a finite angular
        # grid otherwise straddles
        ring = r * ring / ring.abs().amax(dim=-1, keepdim=True)
        corners = r * torch.tensor([[1, 1], [1, -1], [-1, 1], [-1, -1]], dtype=ring.dtype)
        ring = torch.cat([ring, corners])
        f = system.drift(torch.tensor(0.0), ring)
        shells[r] = float(f.abs().amax())

    payload = {
        "generated": datetime.datetime.now(tz=datetime.timezone.utc)
                     .strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config": str(args.config),
        "system": "double_well_2d", "sigma": 0.5,
        "n_exterior_ics": len(keep), "n_paths_per_ic": cfg.eval.n_paths,
        "n_obs": cfg.core.n_obs, "t1": cfg.core.t1, "dt_eval": cfg.eval.dt_eval,
        "box": [cfg.core.ic_low, cfg.core.ic_high],
        "frac_samples_out_of_support": frac_out,
        "median_obs_steps_out_per_path": median_steps_out,
        "true_drift_supnorm_on_shell": shells,
        "drift_wrapper": {"mode": cfg.core.out_wrapper, "limit": cfg.core.wrapper_limit,
                          "leak": cfg.core.softclamp_leak},
    }
    args.out.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
