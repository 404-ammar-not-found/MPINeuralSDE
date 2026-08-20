#!/usr/bin/env python
r"""Measure how far outside its training box each §5 testbed can still be *evaluated*.

Paper section: §6 axis 1 (out-of-sample distribution), §8.1 (every number traces to a
committed artefact), §9 (discretisation artefact).

    python scripts/probe_extrapolation_ceiling.py                 # every registered testbed
    python scripts/probe_extrapolation_ceiling.py --testbed double_well_2d
    python scripts/probe_extrapolation_ceiling.py --out runs/ceiling.json

WHY THIS EXISTS
===============
The §6 evaluation draws its held-out ICs uniformly on ``cfg.core.ic_low/ic_high`` -- the
**same box the training sampler draws from** -- so every axis-1 number in the grid measures
generalisation to unseen ICs *inside* the training support, not extrapolation outside it.
:mod:`mpinde.experiments.evaluation` now stratifies the evaluation ICs by distance from that
support, and the outermost stratum needs a bound: past some radius the **ground truth itself**
stops integrating at ``EvalConfig.dt_eval``, and a metric computed there would describe the
solver rather than the model.

That bound is a measurement, and §8.1 forbids quoting a number that no committed artefact
produced.  This script is the artefact.  Nothing here trains, and nothing here touches a
model: it integrates the *reference* system only.

WHAT IS MEASURED, AND IN WHICH UNITS
====================================
For a ladder of radii ``r`` in **absolute state units** (sup-norm), ICs are drawn on the
shell ``max_i |z_i| = r`` and the true system is integrated over the **longest horizon the
evaluation uses** -- ``EvalConfig.t_long``, not ``t1``, because axis 2's rollout is the one
that would diverge first.  The reported ceiling is the largest ladder radius at which
**every** path stayed finite, across every replicate.

Absolute units, not box multiples, deliberately.  ``cfg.system == "double_well_2d"`` holds
for the graded grid (``ic_high = 1.0``, :mod:`mpinde.experiments.grid`) *and* for exp 1
(``ic_high = 0.6``, ``configs/exp1_sanity.py``) and for ``configs/legacy/a2_decision.py``.  A single
box-normalised constant would therefore name two different physical regions in two configs
that share a system name, and the one measured here would silently be applied to the other.
The consumer converts to a per-box radius at call time.

The ceiling is a property of ``(system, dt_eval, solver, t_long)`` and is reported with all
four, because it is not a property of the system alone: a coarser ``dt`` blows up sooner.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from pathlib import Path
from typing import Any

import torch

from mpinde.core.config import EvalConfig
from mpinde.core.ledger import git_provenance
from mpinde.core.seeding import seed_everything
from mpinde.experiments.grid import TESTBEDS, build_system, testbed
from mpinde.sde.solvers import SDESolver

#: Radii probed, in absolute state units (sup-norm).  Coarse on purpose: the consumer needs a
#: safe bound, not the exact blow-up radius, and every extra rung costs a full ``t_long``
#: rollout of ``N_PROBE_PATHS`` paths.  The ladder is fixed here rather than passed in so two
#: runs of this script are comparable without reading their arguments.
RADII: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0)

#: Paths per radius per replicate.  The failure being detected is a blow-up, which is not a
#: rare event once past the ceiling, so this does not need the evaluation's path count.
N_PROBE_PATHS = 64

#: Independent replicates per radius, each with its own Brownian realisation.  More than one
#: because "no path blew up" from a single noise draw is a weaker statement than it looks.
N_REPLICATES = 3

#: Seed for the probe's own randomness.  Not a `SPLIT_SEEDS` stream: this measures the
#: reference system's integrability, not any held-out set, and must not consume split entropy.
PROBE_SEED = 20_260_814


def _shell_ics(
    n: int, radius: float, dim: int, generator: torch.Generator, low: tuple[float, ...],
    high: tuple[float, ...],
) -> torch.Tensor:
    """``n`` ICs on the sup-norm shell of ``radius``, centred on the training box's centre.

    Centred on the box rather than on the origin because a testbed's box need not straddle
    zero: Tier 3's is ``[0.1, 4.0]^2``, where an origin-centred shell would put half its
    points at negative concentrations -- states the CLE does not have, so their blow-up would
    say nothing about the ceiling.

    "On the shell" means at least one component is at ``+/-radius`` and none exceeds it, which
    is what makes the ladder monotone: every rung is strictly further out than the last.
    """
    centre = torch.tensor([(lo + hi) / 2.0 for lo, hi in zip(low, high, strict=True)])
    # Uniform in the cube, then rescale each point so its sup-norm is exactly `radius`.
    u = torch.rand((n, dim), generator=generator) * 2.0 - 1.0
    sup = u.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    return centre + u / sup * radius


def probe_system(name: str, ev: EvalConfig, device: torch.device) -> dict[str, Any]:
    """Ladder one testbed.  Returns the artefact row, including every rung that failed."""
    tb = testbed(name)
    system = build_system(tb).to(device=device)
    solver = SDESolver(method=ev.solver, dt=ev.dt_eval)
    # `t_long`, not `t1`: axis 2 integrates the longest and would diverge first, so a ceiling
    # measured on the short horizon would not bound the horizon that actually runs.
    ts = torch.linspace(0.0, ev.t_long, 2, device=device)
    ctx = seed_everything(PROBE_SEED, device=str(device))

    rungs: list[dict[str, Any]] = []
    ceiling = math.nan
    for radius in RADII:
        finite = 0
        total = 0
        t0 = time.perf_counter()
        for rep in range(N_REPLICATES):
            gen = ctx.fork(f"ceiling:{name}:{radius}:{rep}")
            z0 = _shell_ics(
                N_PROBE_PATHS, radius, tb.state_dim, gen, tb.ic_low, tb.ic_high
            ).to(device=device)
            with torch.no_grad():
                paths = solver.integrate(system, z0, ts, generator=gen)
            ok = torch.isfinite(paths).all(dim=-1).all(dim=0)
            finite += int(ok.sum())
            total += int(ok.numel())
        frac = finite / total
        rungs.append({
            "radius_abs": radius,
            "finite_fraction": frac,
            "n_paths": total,
            "seconds": round(time.perf_counter() - t0, 3),
        })
        if frac == 1.0:
            ceiling = radius
        else:
            # Stop at the first failure: past it every larger radius is worse, and the
            # rollouts are the expensive part.  The failed rung is REPORTED, not dropped --
            # it is the evidence for where the ceiling is, and §8.7 keeps losing rows.
            break

    return {
        "system": name,
        "tier": tb.tier,
        "state_dim": tb.state_dim,
        "ic_low": list(tb.ic_low),
        "ic_high": list(tb.ic_high),
        "box_half_width": max(abs(v) for v in (*tb.ic_low, *tb.ic_high)),
        "ceiling_abs": ceiling,
        # The ceiling is a property of all four, not of the system alone.
        "solver": ev.solver,
        "dt_eval": ev.dt_eval,
        "t_long": ev.t_long,
        "rungs": rungs,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--testbed", default=None, help="one system name; default all")
    parser.add_argument("--out", default="runs/extrapolation_ceiling.json")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)

    ev = EvalConfig()
    device = torch.device(args.device)
    names = [args.testbed] if args.testbed else [tb.name for tb in TESTBEDS]

    rows = []
    for name in names:
        row = probe_system(name, ev, device)
        rows.append(row)
        print(
            f"{row['system']:<28} box +/-{row['box_half_width']:<5} "
            f"ceiling {row['ceiling_abs']} abs "
            f"({row['ceiling_abs'] / row['box_half_width']:.2f} box half-widths)"
            if math.isfinite(row["ceiling_abs"])
            else f"{row['system']:<28} NO ceiling: blew up at the first rung {RADII[0]}"
        )
        for rung in row["rungs"]:
            print(f"    r={rung['radius_abs']:<5} finite {rung['finite_fraction']:.3f} "
                  f"of {rung['n_paths']} in {rung['seconds']}s")

    git = git_provenance()
    artefact = {
        "what": "largest sup-norm radius (absolute state units) at which the TRUE system "
                "still integrates finitely over t_long at dt_eval",
        "git_sha": f"{git.sha}-dirty" if git.dirty else git.sha,
        "probe_seed": PROBE_SEED,
        "n_probe_paths": N_PROBE_PATHS,
        "n_replicates": N_REPLICATES,
        "radii_ladder": list(RADII),
        "systems": rows,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(artefact, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")
    return 0


def _selfcheck() -> None:
    """Shell geometry and the ladder's own invariants.  No integration, <0.1 s.

    Run with ``python -c "from probe_extrapolation_ceiling import _selfcheck; _selfcheck()"``
    from ``scripts/``.  The integration itself is not self-checked here -- it is the
    measurement this script exists to make, and asserting an expected ceiling would be
    reverse-engineering the answer from the observed value, which the Wave-0.5 constraints
    forbid.
    """
    gen = torch.Generator().manual_seed(0)
    low, high = (-1.0, -1.0), (1.0, 1.0)
    pts = _shell_ics(256, 2.5, 2, gen, low, high)
    # Every point is ON the shell: sup-norm exactly the radius, about the box centre (0,0).
    assert torch.allclose(pts.abs().amax(dim=-1), torch.full((256,), 2.5), atol=1e-5), pts
    # Non-vacuity: the shell is not a single point -- it must actually cover directions.
    assert pts.std() > 0.5, pts.std()
    # An off-centre box shifts the shell with it, or Tier 3 would be probed at states the
    # chemical Langevin equation does not have.
    off = _shell_ics(256, 1.0, 2, gen, (0.1, 0.1), (4.1, 4.1))
    assert torch.allclose((off - torch.tensor([2.1, 2.1])).abs().amax(dim=-1),
                          torch.ones(256), atol=1e-5), off
    # The ladder must be strictly increasing, or "stop at the first failure" is unsound.
    assert all(a < b for a, b in itertools.pairwise(RADII)), RADII
    print("OK -- probe_extrapolation_ceiling self-check passed")


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
