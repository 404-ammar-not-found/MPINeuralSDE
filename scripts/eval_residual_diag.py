#!/usr/bin/env python
"""Diagnostic for the physics residual: where its loss and its gradient live.

For a trained checkpoint, simulate the true system's collocation states under (i) the uniform
IC sampler (baseline/+phys cells) and (ii) the MIC sampler (+MIC/MPINSDE cells), 64 ICs x 101
observation steps each, and bin those states by ||f_phys||: fraction of states, share of the
residual loss sum ||f_theta - f_phys||^2, mean clamp gradient factor sech^2(|h|/L) + leak of the
soft clamp at the pre-clamp drift magnitude, and the RMS-relative drift error per bin.  Also:
lambda-weighted loss-term shares at epoch 0 and the last epoch from history.json, and a
region-binned drift error (wells / saddle / rim) for every shipped checkpoint.

    python scripts/eval_residual_diag.py --runs-root results --out results/derived/diag_residual.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from mpinde.core.config import RunConfig
from mpinde.core.ic_samplers import MICSampler, UniformSampler
from mpinde.sde.model import MPINeuralSDE
from mpinde.sde.solvers import SDESolver
from mpinde.systems.sde.double_well_2d import DoubleWell2D

BINS = [0.0, 1.0, 3.0, 10.0, 30.0, 100.0, float("inf")]
BIN_NAMES = ["<1", "1-3", "3-10", "10-30", "30-100", ">100"]


def collocation_states(system: DoubleWell2D, sampler: object, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    z0 = sampler.sample(64, generator=gen)
    ts = torch.linspace(0.0, 10.0, 101)
    solver = SDESolver(method="euler", dt=1e-2)
    with torch.no_grad():
        paths = solver.integrate(system, z0, ts, generator=torch.Generator().manual_seed(seed + 7))
    return paths.reshape(-1, 2)


def preclamp(model: MPINeuralSDE, z: torch.Tensor) -> torch.Tensor:
    """Drift before the output wrapper (the MLP output r), found by walking the drift_net."""
    net = model.drift_net
    mods = [m for m in net.children() if type(m).__name__ != "OutputWrapper"]
    assert len(mods) == 1, [type(m).__name__ for m in net.children()]
    return mods[0](z)


def binned(model: MPINeuralSDE, system: DoubleWell2D, z: torch.Tensor) -> dict:
    t0 = torch.zeros(())
    with torch.no_grad():
        f = system.drift(t0, z)
        fh = model.drift(t0, z)
        r = preclamp(model, z)
    wrapper = model.drift_net.wrapper
    lim, leak = float(wrapper.limit), float(wrapper.leak)
    fmag = f.norm(dim=-1)
    res = ((fh - f) ** 2).sum(dim=-1)
    grad_factor = (1.0 / torch.cosh(r / lim) ** 2 + leak).mean(dim=-1)   # per state, mean over dims
    out = {}
    total = float(res.sum())
    for lo, hi, name in zip(BINS[:-1], BINS[1:], BIN_NAMES, strict=True):
        m = (fmag >= lo) & (fmag < hi)
        n = int(m.sum())
        out[name] = {
            "frac_states": n / len(z),
            "share_residual": float(res[m].sum()) / total if total > 0 else 0.0,
            "mean_clamp_grad": float(grad_factor[m].mean()) if n else float("nan"),
            "rms_rel_err": float(res[m].mean().sqrt() / (fmag[m] ** 2).mean().sqrt())
            if n else float("nan"),
        }
    return out


def _loss_terms(h: dict) -> dict:
    return {"data": h.get("data", 0.0),
            "lam_phys_x_phys": h.get("lambda_phys", 0.0) * h.get("phys", 0.0),
            "lam_cont_x_cont": h.get("lambda_cont", 0.0) * h.get("cont", 0.0)}


def region_errors(model: MPINeuralSDE, system: DoubleWell2D) -> dict:
    g = torch.linspace(-1.0, 1.0, 81)
    gx, gy = torch.meshgrid(g, g, indexing="ij")
    z = torch.stack([gx.ravel(), gy.ravel()], dim=-1)
    t0 = torch.zeros(())
    with torch.no_grad():
        f = system.drift(t0, z)
        fh = model.drift(t0, z)
    wells = system.wells
    d_well = torch.cdist(z, wells).min(dim=-1).values
    regions = {
        "wells_r0.15": d_well < 0.15,
        "saddle_r0.15": z.norm(dim=-1) < 0.15,
        "basin_f<3": f.norm(dim=-1) < 3.0,
        "rim_f>20": f.norm(dim=-1) > 20.0,
    }
    out = {}
    for name, m in regions.items():
        err = ((fh[m] - f[m]) ** 2).sum(dim=-1)
        # absolute RMS error (state units) and relative to the region's RMS drift
        out[name] = {"rms_abs": float(err.mean().sqrt()),
                     "rms_rel": float(err.mean().sqrt() / (f[m].norm(dim=-1) ** 2).mean().sqrt())
                     if float((f[m].norm(dim=-1) ** 2).mean()) > 0 else float("nan"),
                     "n": int(m.sum())}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-root", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=Path("results/derived/diag_residual.json"))
    args = ap.parse_args(argv)
    system = DoubleWell2D(sigma=0.5)
    samplers = {
        "uniform": UniformSampler((-1.0, -1.0), (1.0, 1.0)),
        "mic": MICSampler(low=(-1.0, -1.0), high=(1.0, 1.0), log_low=(1e-3, 1e-3),
                          log_high=(1.0, 1.0), signed=True),
    }
    states = {k: collocation_states(system, s, seed=0) for k, s in samplers.items()}
    # true-drift magnitude histogram of the collocation states (sampler property)
    t0 = torch.zeros(())
    hist = {}
    for k, z in states.items():
        fmag = system.drift(t0, z).norm(dim=-1)
        hist[k] = {name: float(((fmag >= lo) & (fmag < hi)).float().mean())
                   for lo, hi, name in zip(BINS[:-1], BINS[1:], BIN_NAMES, strict=True)}
        # contribution of the residual at the *true* drift scale: sum ||f||^2 share per bin
        tot = float((fmag ** 2).sum())
        hist[k + "_share_f2"] = {
            name: float((fmag[(fmag >= lo) & (fmag < hi)] ** 2).sum()) / tot
            for lo, hi, name in zip(BINS[:-1], BINS[1:], BIN_NAMES, strict=True)}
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
        hist_rows = json.loads((d / "history.json").read_text())
        h0, h1 = hist_rows[0], hist_rows[-1]
        row = {"cell": cfg.method, "seed": cfg.core.seed, "lambda_phys": cfg.sde.lambda_phys,
               "run_dir": d.name,
               "loss_epoch0": _loss_terms(h0), "loss_final": _loss_terms(h1),
               "binned": {k: binned(model, system, z) for k, z in states.items()},
               "regions": region_errors(model, system)}
        per_run.append(row)
    out = {"bins": BIN_NAMES, "state_hist": hist, "per_run": per_run}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    # ---- console summary
    print("Collocation-state fraction by |f_phys| bin (true trajectories):")
    for k in ("uniform", "mic"):
        print(f"  {k:8s} " + " ".join(f"{n}:{hist[k][n]:.3f}" for n in BIN_NAMES))
        print(f"  {k:8s} share of sum|f|^2: "
              + " ".join(f"{n}:{hist[k + '_share_f2'][n]:.3f}" for n in BIN_NAMES))

    def agg(cell: str, lam: float) -> list[dict]:
        return [r for r in per_run if r["cell"] == cell and abs(r["lambda_phys"] - lam) < 1e-12]

    cases = (("NeuralSDE+phys", 0.01), ("NeuralSDE+phys", 1.0), ("MPINeuralSDE", 0.01),
             ("MPINeuralSDE", 1.0), ("NeuralSDE", 0.0), ("NeuralSDE+MIC", 0.0))
    for cell, lam in cases:
        sel = agg(cell, lam)
        if not sel:
            continue
        samp = "uniform" if cell in ("NeuralSDE", "NeuralSDE+phys") else "mic"
        print(f"\n{cell} lam={lam} n={len(sel)} (collocation sampler: {samp})")
        print("  bin     share_res  clamp_grad  rms_rel")
        for n in BIN_NAMES:
            sr = np.mean([r["binned"][samp][n]["share_residual"] for r in sel])
            cg = np.nanmean([r["binned"][samp][n]["mean_clamp_grad"] for r in sel])
            re_ = np.nanmean([r["binned"][samp][n]["rms_rel_err"] for r in sel])
            print(f"  {n:7s} {sr:9.3f} {cg:11.3f} {re_:8.3f}")
        e0 = np.mean([r["loss_epoch0"]["lam_phys_x_phys"] for r in sel])
        e1 = np.mean([r["loss_final"]["lam_phys_x_phys"] for r in sel])
        d0 = np.mean([r["loss_epoch0"]["data"] for r in sel])
        d1 = np.mean([r["loss_final"]["data"] for r in sel])
        print(f"  lam*phys: epoch0 {e0:.3g} final {e1:.3g} | data: epoch0 {d0:.3g} final {d1:.3g}")
        for reg in ("wells_r0.15", "saddle_r0.15", "basin_f<3", "rim_f>20"):
            ra = np.mean([r["regions"][reg]["rms_abs"] for r in sel])
            rr = np.nanmean([r["regions"][reg]["rms_rel"] for r in sel])
            print(f"  region {reg:12s} rms_abs {ra:.3f} rms_rel {rr:.3f}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
