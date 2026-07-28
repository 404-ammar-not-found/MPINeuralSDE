#!/usr/bin/env python
r"""Measure what one MPINDE training run costs, and how many runs share one device.

Paper section: §8.1 (every number traces to a command), §6 (the grid this sizes).

WHY THIS EXISTS.  The §6 ablation grid is 5 physics anchors x 2 MIC x 6 data losses x 5
seeds = 300 runs, plus 9 baselines x 5 seeds = 45, on four testbeds -- **1,400 runs** as
``grid.enumerate_cells`` actually produces them, against a ~GBP 50 budget.  (The brief's
arithmetic gives 1,380; the runner's enumeration is what gets billed.)  Serial execution
decides feasibility only if a run occupies a device.  It does not: the model is 38,148
parameters on a 2-D state -- a 33,666-parameter drift plus a 4,482-parameter diffusion head
-- stepped **sequentially** by Euler-Maruyama for ``(t1 - t0) / dt`` steps.  Each step is a
handful of kernel launches on tensors of a few hundred floats, so the wall clock is set by
*launch count*, not by FLOPs -- the same signature that made A100 ~= H100 in the predecessor
repo.

A launch-bound workload has idle silicon during a single run, and the question this file
answers is how much of it can be reclaimed, by which mechanism, and up to what N.  Nothing
here is estimated: every mode times real work and prints the command that produced it.

**ONE CONFIGURATION IS TIMED, AND IT IS THE ONE ``exp3_full`` RUNS.**  Every mode that
calls `train` builds its config with :func:`grid_config`, which delegates to
``exp3_full.run_config`` on the highest-priority §6 cell.  An earlier version of this file
timed a hand-written config -- fixed loss weighting, no ``f_phys``, ``snr_every=0``,
``out_wrapper="clamp"``, uniform ICs -- whose marginal cost is **0.54 s/epoch** against the
real cell's **1.35 s/epoch**, a factor of 2.5 in the term that gets multiplied by 3000.  Most
of the gap is ``weighting="gradnorm"``, which backprops once per loss term instead of once.
A cost model is only about the grid if it timed the grid.

MODES::

    grid      one real `mpinde.sde.train.train` on the §6 cell, at three epoch counts.
              Least-squares slope = marginal per-epoch cost, intercept = fixed cost
              (interpreter + import + validation ground truth + QV init + the ~10 SNR
              diagnostics, whose count is fixed at any epoch budget).  Three points, not
              one, because the fixed part is most of a short run and a single `wall/epochs`
              divide charges all of it to the slope.
    procs     N independent OS processes of `grid`, at two epoch counts each: the same fit
              per N, so the concurrency figure is a slope ratio and not a ratio of totals
              contaminated by N interpreter startups.
    eval      one §6 evaluation rollout at `EvalConfig` defaults.  A FLOOR: rollout only,
              no metric computation (`n_bootstrap=1000`, W2) on top.
    pack      N configurations folded into the tensor batch of ONE process, two ways:
                shared - one model, batch N*B.  Not a legal packing (distinct configs need
                         distinct weights); measured as the unreachable lower bound.
                stacked- N distinct models via `baddbmm`, the legal packing.
              Both drive one `torchsde.sdeint`, so the sequential step count is paid once
              for all N configs instead of N times.
              **NOT REACHABLE BY THE RUNNER.**  `exp3_full.run` uses `ProcessPoolExecutor`
              and nothing in `src/` constructs a `StackedSDE`.  These rows measure a
              mechanism that would have to be built; they are evidence that the workload is
              launch-bound, not throughput anyone can spend.

CALIBRATION.  `pack` re-implements the epoch body (true rollout under no_grad, model
rollout with grad, backward, step, validation rollout) rather than calling `train`, because
`train` builds its own `MPINeuralSDE` and cannot be handed a stacked one.  A re-implemented
loop is only evidence about `train` if it costs the same, and it is **not**: it omits
gradnorm weighting, the physics anchor and the SNR diagnostic.  Read `pack` as a curve
shape (how cost scales with N), never as an absolute per-config cost.

Run::

    python scripts/probe_throughput.py --mode grid   --device cpu --epochs 20,40,80
    python scripts/probe_throughput.py --mode procs  --device cpu --n 1,12 --epochs 20,40
    python scripts/probe_throughput.py --mode eval   --device cpu
    python scripts/probe_throughput.py --mode pack   --device cpu --n 1,2,4,8,16,32
    python scripts/probe_throughput.py --mode all --out probe.json     # everything

MPS.  `torch.backends.mps` reports available, but `sde.train.train` **raises** on it at
``train.py:768`` -- ``torch.randperm(n, generator=g)`` with an MPS generator allocates on
the CPU and rejects the generator.  `--patch-mps` installs a two-line shim so the run can be
timed at all; it is a measurement aid, not a fix, and it prints that it was used.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import torch
from torch import Tensor, nn

# scripts/ is not on the path when run directly from a checkout without an editable install.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mpinde.core.config import EvalConfig, RunConfig
from mpinde.core.ledger import open_run
from mpinde.sde.solvers import SDESolver
from mpinde.sde.train import train
from mpinde.systems.sde.double_well_2d import DoubleWell2D

__all__ = [
    "GRID_SUBSTITUTIONS",
    "StackedSDE",
    "fit_cost",
    "grid_config",
    "measure_eval",
    "measure_grid",
    "measure_pack",
    "measure_procs",
]

# -- Tier-1 rig.  Everything about the run shape comes from `exp3_full`; only the noise -----
#    amplitude of the ground-truth system is set here, and only because `build_system` takes
#    it from the testbed table rather than from the config.
TRUE_SIGMA = 0.5
IC_LOW = (-0.6, -0.6)
IC_HIGH = (0.6, 0.6)
DEFAULT_EPOCH_BUDGET = 3000  # CoreConfig.epochs; stated separately from the measured cost

#: Objectives the §6 grid names that ``sde.train`` does **not** implement.  ``_IMPLEMENTED``
#: in ``sde/train.py`` is ``data_loss=("pathwise_mse",)``, ``continuity_loss=("pointwise",)``,
#: ``physics_anchor=("drift",)``; the grid's six data losses are all in ``_NOT_IMPLEMENTED``,
#: so **0 of the 1,400 enumerated cells can be trained today** and `train_cell` raises on
#: every one of them.  Substituting the implemented pair is the only way to time the run
#: shape at all, and it makes every number below a **LOWER BOUND**: ``sinkhorn``, ``mmd``,
#: ``sig_kernel`` and ``gan`` are all at least quadratic in the path batch that
#: ``pathwise_mse`` reduces in linear time, and ``elbo`` adds an encoder.
GRID_SUBSTITUTIONS: dict[str, Any] = {
    "data_loss": "pathwise_mse",
    "continuity_loss": "pointwise",
}


def grid_config(epochs: int, device: str = "cpu") -> RunConfig:
    """The §6 headline cell's config, at ``epochs``, with unimplemented objectives swapped.

    Delegates to ``exp3_full.run_config`` on ``min(enumerate_cells(), key=priority)`` -- the
    first cell the sweep would actually train -- so the timed run inherits every field that
    drives cost from the grid rather than from a copy that can drift out of date.  The
    fields that matter and that a hand-written config got wrong before:

    ==========================  ==================  ============================
    field                       §6 cell             cost consequence
    ==========================  ==================  ============================
    ``sde.weighting``           ``gradnorm``        one backward **per loss term**
    ``sde.physics_anchor``      ``drift`` + f_phys  extra field evaluations
    ``core.out_wrapper``        ``softclamp``       no free clamp fast path
    ``core.ic_sampler``         ``mic``             log-uniform half of the batch
    ``snr_every``               trainer default     ~10 SNR diagnostics per run
    ==========================  ==================  ============================

    Only :data:`GRID_SUBSTITUTIONS` is overridden, and the result carries that in ``notes``
    so a run directory produced by this probe can never be mistaken for a grid cell.
    """
    from mpinde.experiments.exp3_full import priority, run_config
    from mpinde.experiments.grid import enumerate_cells

    cell = min(enumerate_cells(), key=priority)
    cfg = run_config(cell, device=device, smoke_epochs=epochs)
    return replace(
        cfg,
        notes=f"{cfg.notes}; THROUGHPUT PROBE, {GRID_SUBSTITUTIONS} substituted -- NOT a result",
        sde=replace(cfg.sde, **GRID_SUBSTITUTIONS),
    )


def patch_mps() -> None:
    """Route ``torch.randperm``'s allocation to its generator's device.  Measurement aid.

    ``sde/train.py:768`` calls ``torch.randperm(n, generator=ctx.fork(...))`` with no
    ``device=``; under ``core.device="mps"`` the generator is an MPS generator and the
    allocation is a CPU one, which torch rejects outright.  Every MPS run of `train` dies
    there.  This shim exists so the device can be *timed*; the defect is reported, not
    fixed, because ``sde/train.py`` is owned elsewhere.
    """
    base = torch.randperm

    def routed(n: int, *a: Any, generator: Any = None, device: Any = None, **kw: Any) -> Tensor:
        if generator is not None and device is None and generator.device.type != "cpu":
            device = generator.device
        return base(n, *a, generator=generator, device=device, **kw)

    torch.randperm = routed  # type: ignore[assignment]


# ===========================================================================================
# 1.  Per-run cost: two epoch counts, one real `train`
# ===========================================================================================


def load_average() -> float:
    """1-minute load average.  Recorded with every timing: see :func:`_time_grid`."""
    import os

    return os.getloadavg()[0]


def _time_grid(n_ep: int, device: str) -> tuple[float, float, int]:
    """One real `train` on the §6 cell; returns ``(wall_s, cpu_s, n_params)``.

    Mirrors ``exp3_full.train_cell`` call for call -- ``f_phys=system`` (the exact
    generating drift, §9's circularity worst case), the MIC ``ic_sampler``, ``snr_every``
    left at the trainer default -- because a timing of a different call is a timing of a
    different price.

    **Both clocks, deliberately.**  This machine is shared, and wall clock under contention
    measures the neighbours as much as the workload.  ``cpu_s`` is ``time.process_time()``,
    this process's own user+system CPU seconds, which a busy neighbour inflates only through
    cache pressure.  **Core-seconds is also the right unit for costing**: what a rented
    machine sells is core-hours, and how many runs fit is
    ``cores x hours / core-seconds-per-run``.  Read ``cpu_s`` for the cost model and
    ``wall_s`` for what a user waits.
    """
    from mpinde.core.ic_samplers import MICSampler
    from mpinde.experiments.exp3_full import priority
    from mpinde.experiments.grid import build_system, enumerate_cells, testbed

    cell = min(enumerate_cells(), key=priority)
    cfg = grid_config(n_ep, device)
    tb = testbed(cell.testbed)
    system = build_system(tb)
    edge = max(abs(v) for v in (*tb.ic_low, *tb.ic_high))
    sampler = MICSampler(
        low=tb.ic_low,
        high=tb.ic_high,
        log_low=(1e-3,) * tb.state_dim,
        log_high=(edge,) * tb.state_dim,
        signed=tb.signed_log_ics,
    )
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        t0, c0 = time.perf_counter(), time.process_time()
        with open_run(cfg, root=root / "runs", ledger=root / "ledger.md") as run:
            res = train(cell.method, system, cfg, run=run, f_phys=system, ic_sampler=sampler)
        wall, cpu = time.perf_counter() - t0, time.process_time() - c0
    # A rejected epoch takes the rollback `continue`, which SKIPS the validation rollout: it
    # is a cheaper epoch than the one being costed, so any skip invalidates the slope.
    if res.n_nonfinite_skipped:
        raise RuntimeError(
            f"{res.n_nonfinite_skipped}/{n_ep} epochs were rejected as non-finite: the "
            "rollback branch skips the validation rollout, so this timing is of a cheaper "
            "epoch than the real one.  Lower `dt` or shrink the IC box."
        )
    return wall, cpu, sum(p.numel() for p in res.model.parameters())


def fit_cost(obs: dict[int, list[float]]) -> dict[str, float]:
    r"""Least-squares :math:`t(E) = \text{fixed} + E \cdot \text{per\_epoch}`, min-reduced.

    **Minimum over repeats, not mean or median.**  Contention is a strictly one-sided error
    -- a neighbouring process can only ever make a run slower, never faster -- so the sample
    minimum is the best available estimate of the uncontended cost, while the mean estimates
    "cost while sharing the machine with whatever happened to be running", which is not a
    transferable quantity.

    **At least three epoch counts.**  A two-point fit has zero residual by construction and
    therefore cannot report that it is wrong; ``max_resid_frac`` is the largest relative
    departure of an observed point from the line and is the only thing here that can falsify
    the linear model.  An earlier two-point version of this fit returned a *negative* fixed
    cost at every thread count -- i.e. a superlinear :math:`t(E)` silently absorbed into the
    slope -- and had no residual with which to say so.

    Returns ``per_epoch``, ``fixed``, ``max_resid_frac`` and ``spread_per_epoch`` (the
    contention band, ``(max-min)`` at the widest point divided by its epoch count).
    """
    if len(obs) < 3:
        raise ValueError(f"need >= 3 epoch counts to see a residual, got {sorted(obs)}")
    xs = sorted(obs)
    ys = [min(obs[x]) for x in xs]
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    per = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / sxx
    fixed = my - per * mx
    resid = max(abs(y - (fixed + per * x)) / y for x, y in zip(xs, ys, strict=True))
    spread = max((max(obs[x]) - min(obs[x])) / x for x in xs)
    return {
        "per_epoch": per,
        "fixed": fixed,
        "max_resid_frac": resid,
        "spread_per_epoch": spread,
    }


def measure_grid(
    device: str, epochs: tuple[int, ...] = (20, 40, 80), repeats: int = 2
) -> dict[str, Any]:
    """Time the §6 cell at three or more epoch counts; return the fitted cost line.

    ``epochs`` must all be **>= 20**.  ``sde.train`` sets ``snr_period = max(1, epochs//10)``,
    so the SNR diagnostic fires ~10 times at any budget over 10 and its cost is *fixed*; below
    ~20 the count varies point to point (8 at E=8, 12 at E=24) and pollutes the slope with a
    term that is neither fixed nor proportional.  Above 20 it lands cleanly in the intercept,
    which is where a 3000-epoch extrapolation needs it.

    A warm-up run at the lowest point is discarded: torch's first pass through these kernels
    pays lazy allocator and dispatch costs that later runs do not, and charging that to one
    point alone tilts the whole line.
    """
    if min(epochs) < 20:
        raise ValueError(f"epochs must all be >= 20 (SNR count is unstable below), got {epochs}")
    if len(set(epochs)) < 3:
        raise ValueError(f"need >= 3 distinct epoch counts, got {epochs}")
    _time_grid(min(epochs), device)  # warm-up, discarded

    wall_s: dict[int, list[float]] = {}
    cpu_s: dict[int, list[float]] = {}
    n_params = 0
    for n_ep in sorted(set(epochs)):
        wall_s[n_ep], cpu_s[n_ep] = [], []
        for _ in range(repeats):
            wall, cpu, n_params = _time_grid(n_ep, device)
            wall_s[n_ep].append(wall)
            cpu_s[n_ep].append(cpu)
            print(
                f"  grid E={n_ep:>4}  wall={wall:8.2f}s  cpu={cpu:8.2f}s  "
                f"load={load_average():.1f}",
                flush=True,
            )

    wall_fit, cpu_fit = fit_cost(wall_s), fit_cost(cpu_s)
    return {
        "device": device,
        "config_source": "exp3_full.run_config(min(enumerate_cells(), key=priority))",
        "substitutions": GRID_SUBSTITUTIONS,
        "is_lower_bound": True,
        "epochs_measured": sorted(set(epochs)),
        "repeats": repeats,
        "load_avg_1min": load_average(),
        "wall_s_samples": wall_s,
        "cpu_s_samples": cpu_s,
        "wall_fit": wall_fit,
        "cpu_fit": cpu_fit,
        "n_params": n_params,
        "solver_steps_per_rollout": round(10.0 / 0.01),
        "epoch_budget": DEFAULT_EPOCH_BUDGET,
        "projected_run_s": wall_fit["per_epoch"] * DEFAULT_EPOCH_BUDGET + wall_fit["fixed"],
        "projected_run_core_s": cpu_fit["per_epoch"] * DEFAULT_EPOCH_BUDGET + cpu_fit["fixed"],
        "torch_threads": torch.get_num_threads(),
    }


# ===========================================================================================
# 2a.  Process-level packing
# ===========================================================================================


def measure_procs(
    device: str, ns: tuple[int, ...], epochs: tuple[int, ...], threads: int, repeats: int = 1
) -> dict[str, Any]:
    """Launch N identical §6 children at once, at >= 3 epoch counts; fit the cost line per N.

    Each child is a whole interpreter, so its ~2 s of import is charged to the wall clock
    exactly as it would be in a real sweep -- a sweep really does pay that N times, and the
    fit puts it in ``fixed`` where a 3000-epoch extrapolation will not multiply it by 3000.
    An earlier version reported ``wall / n / epochs`` at a single 24-epoch point, which
    charged ~2 s of interpreter startup to the slope and so inflated a 3000-epoch run by
    ~+237 s (+11%): conservative, but attributed to the wrong term and therefore wrong at
    every other epoch count.

    ``threads`` is pinned identically at every N and should be **1**.  With torch's default
    8 intra-op threads a single process already oversubscribes 12 cores at N=2, so the curve
    would measure thread thrash rather than packing; 1 thread is in any case the measured
    optimum for this workload in both wall clock and core-seconds.

    ``efficiency`` is the honest concurrency number: throughput at N divided by ``N x``
    throughput at N=1, both taken from the fitted per-epoch slopes.  It is what
    ``runs / seconds`` must be divided by, and it is emphatically **not** N -- on a
    heterogeneous core count (8 performance + 4 efficiency here) it saturates well below 1.
    """
    here = Path(__file__).resolve()
    if len(set(epochs)) < 3:
        raise ValueError(f"need >= 3 distinct epoch counts to see a residual, got {epochs}")
    rows: list[dict[str, Any]] = []
    for n in ns:
        obs: dict[int, list[float]] = {}
        for n_ep in sorted(set(epochs)):
            cmd = [
                sys.executable,
                str(here),
                "--child-train",
                str(n_ep),
                "--device",
                device,
                "--threads",
                str(threads),
            ]
            obs[n_ep] = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                procs = [subprocess.Popen(cmd, stdout=subprocess.DEVNULL) for _ in range(n)]
                codes = [p.wait() for p in procs]
                wall = time.perf_counter() - t0
                if any(codes):
                    raise RuntimeError(f"N={n}: child exit codes {codes}")
                obs[n_ep].append(wall)
                print(
                    f"  procs N={n:>3} E={n_ep:>4}  wall={wall:8.2f}s  "
                    f"{1000 * wall / n / n_ep:7.0f}ms/epoch/config (incl fixed)  "
                    f"load={load_average():.1f}",
                    flush=True,
                )
        fit = fit_cost(obs)
        rows.append(
            {
                "n": n,
                "wall_samples": obs,
                # Aggregate throughput of the WHOLE unit, marginal in epochs: the seconds the
                # machine spends per config-epoch once fixed costs are excluded.
                "s_per_epoch_per_config": fit["per_epoch"] / n,
                "fixed_s_per_config": fit["fixed"] / n,
                "max_resid_frac": fit["max_resid_frac"],
                "spread_per_epoch": fit["spread_per_epoch"],
                "load_avg_1min": load_average(),
            }
        )
    base = rows[0]["s_per_epoch_per_config"]
    for r in rows:
        r["speedup_vs_serial"] = base / r["s_per_epoch_per_config"]
        r["efficiency"] = r["speedup_vs_serial"] / r["n"]
    return {
        "device": device,
        "epochs": sorted(set(epochs)),
        "threads": threads,
        "repeats": repeats,
        "rows": rows,
    }


# ===========================================================================================
# 2b.  Batch-level packing
# ===========================================================================================


class StackedSDE(nn.Module):
    r"""``N`` independent neural SDEs evaluated as one ``torchsde`` system.

    State is laid out ``(N*B, D)`` and viewed as ``(N, B, D)``, so every layer is one
    ``baddbmm`` over the model axis instead of ``N`` separate ``addmm`` calls.  The
    sequential Euler-Maruyama loop -- the launch-bound part -- is then walked **once** for
    all ``N`` configurations rather than ``N`` times.

    This is the legal packing: the ``N`` weight tensors are distinct and independently
    initialised, so ``N`` different configurations really are being trained, not one
    configuration on a wider batch.  ``noise_type="diagonal"`` and ``sde_type="ito"`` are the
    repo defaults (``core.protocols`` Convention 2) and match
    :class:`~mpinde.sde.model.MPINeuralSDE`'s defaults, which is what makes the timing
    comparable.

    Architecture mirrors :class:`~mpinde.core.nets.MLPField` + ``DiffusionHead("diagonal")``
    -- ``tanh``, Xavier-normal, zero bias, ``g = g_min + softplus(.)`` -- because a packing
    measurement is only about `train` if it is the same arithmetic per step.  It is a *cost*
    model, not a drop-in for the real model: no wrapper, no QV init, no checkpointing.
    """

    noise_type = "diagonal"
    sde_type = "ito"

    def __init__(
        self,
        n_models: int,
        state_dim: int = 2,
        hidden: int = 128,
        layers: int = 4,
        g_hidden: int = 64,
        g_layers: int = 3,
        g_min: float = 1e-3,
        generator: torch.Generator | None = None,
    ) -> None:
        super().__init__()
        self.n_models, self.state_dim, self.g_min = n_models, state_dim, g_min
        # Diagonal noise: one Brownian channel per state component (`SDESolver._build_bm`).
        self.noise_dim = state_dim
        self.f_w, self.f_b = self._stack(n_models, state_dim, hidden, layers, generator)
        self.g_w, self.g_b = self._stack(n_models, state_dim, g_hidden, g_layers, generator)

    @staticmethod
    def _stack(
        n: int, d: int, hidden: int, layers: int, gen: torch.Generator | None
    ) -> tuple[nn.ParameterList, nn.ParameterList]:
        dims = [d] + [hidden] * (layers - 1) + [d]
        ws, bs = nn.ParameterList(), nn.ParameterList()
        for i, o in itertools.pairwise(dims):
            # Xavier-normal on each slice independently: the models must not be copies.
            w = torch.empty(n, i, o)
            with torch.no_grad():
                w.normal_(0.0, math.sqrt(2.0 / (i + o)), generator=gen)
            ws.append(nn.Parameter(w))
            bs.append(nn.Parameter(torch.zeros(n, 1, o)))
        return ws, bs

    def _mlp(self, y: Tensor, ws: nn.ParameterList, bs: nn.ParameterList) -> Tensor:
        h = y.view(self.n_models, -1, self.state_dim)
        for k, (w, b) in enumerate(zip(ws, bs, strict=True)):
            h = torch.baddbmm(b, h, w)
            if k < len(ws) - 1:
                h = torch.tanh(h)
        return h

    def f(self, t: Tensor, y: Tensor) -> Tensor:
        """Drift ``f_theta``; ``t`` ignored (every §5 system is autonomous)."""
        return self._mlp(y, self.f_w, self.f_b).reshape(-1, self.state_dim)

    def g(self, t: Tensor, y: Tensor) -> Tensor:
        """Diagonal diffusion ``g_phi``, floored at ``g_min`` for uniform ellipticity."""
        raw = self._mlp(y, self.g_w, self.g_b).reshape(-1, self.state_dim)
        return self.g_min + nn.functional.softplus(raw)


def _epoch(
    net: nn.Module,
    system: DoubleWell2D,
    solver: SDESolver,
    opt: torch.optim.Optimizer,
    z0: Tensor,
    ts: Tensor,
    n_segments: int,
) -> None:
    """One epoch body, matching ``sde/train.py``: true rollout, MIC rollout, step, validate.

    Same call sequence and same solver-step count as :func:`mpinde.sde.train.train` --
    ground truth under ``no_grad``, ``n_segments`` shooting segments with grad, backward,
    optimiser step, then a validation rollout under ``no_grad``.  A fresh Brownian path per
    ``sdeint`` call rather than the shared ``BrownianInterval`` `train` uses: the interval
    is *cheaper* per query than resampling, so this loop is if anything pessimistic, and it
    is the model rollout being costed either way.
    """
    seg = (ts.numel() - 1) // n_segments
    with torch.no_grad():
        gt = solver.integrate(system, z0, ts)
    parts = [
        solver.integrate(
            cast(Any, net), z0 if k == 0 else gt[k * seg].detach(), ts[k * seg : (k + 1) * seg + 1]
        )
        for k in range(n_segments)
    ]
    pred = torch.cat([parts[0]] + [p[1:] for p in parts[1:]], dim=0)
    loss = torch.mean((pred - gt) ** 2)
    cont = torch.stack([parts[k][-1] for k in range(n_segments - 1)])
    true_starts = torch.stack([gt[(k + 1) * seg] for k in range(n_segments - 1)])
    loss = loss + torch.mean((cont - true_starts) ** 2)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(list(net.parameters()), 10.0)
    opt.step()
    with torch.no_grad():
        solver.integrate(cast(Any, net), z0, ts)


def measure_pack(
    device: str, ns: tuple[int, ...], epochs: int, mode: str, batch: int = 64
) -> dict[str, Any]:
    """Time ``epochs`` epochs with ``N`` configurations folded into the batch dimension.

    ``mode="stacked"`` gives each configuration its own weights (the legal packing);
    ``mode="shared"`` reuses one model on an ``N*batch`` batch, which is not a valid packing
    of distinct configurations and is measured only as the floor the stacked curve is read
    against.
    """
    dev = torch.device(device)
    sys_ = DoubleWell2D(TRUE_SIGMA).to(dev)
    solver = SDESolver(method="euler", dt=0.01)
    ts = torch.linspace(0.0, 10.0, 101, device=dev)
    rows: list[dict[str, Any]] = []
    for n in ns:
        gen = torch.Generator().manual_seed(0)
        net = StackedSDE(1 if mode == "shared" else n, generator=gen).to(dev)
        net.n_models = 1 if mode == "shared" else n
        g_ic = torch.Generator().manual_seed(1)
        z0 = (
            torch.rand(n * batch, 2, generator=g_ic) * (IC_HIGH[0] - IC_LOW[0]) + IC_LOW[0]
        ).to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        _epoch(net, sys_, solver, opt, z0, ts, 4)  # warm-up: lazy init, kernel compile
        t0 = time.perf_counter()
        for _ in range(epochs):
            _epoch(net, sys_, solver, opt, z0, ts, 4)
        if dev.type == "mps":
            torch.mps.synchronize()
        wall = time.perf_counter() - t0
        rows.append(
            {
                "n": n,
                "wall_s": wall,
                "s_per_epoch_total": wall / epochs,
                "s_per_epoch_per_config": wall / epochs / n,
                "n_params_total": sum(p.numel() for p in net.parameters()),
            }
        )
        print(
            f"  pack[{mode}] N={n:>3}  {wall / epochs:7.3f}s/epoch  "
            f"{1000 * wall / epochs / n:7.1f}ms/epoch/config",
            flush=True,
        )
    base = rows[0]["s_per_epoch_total"]
    for r in rows:
        r["speedup_vs_serial"] = base * r["n"] / r["s_per_epoch_total"]
    return {"device": device, "mode": mode, "epochs": epochs, "batch": batch, "rows": rows}


def measure_eval(device: str, scale: int = 64) -> dict[str, Any]:
    """Cost of ONE §6 evaluation rollout, which training cost alone silently omits.

    ``EvalConfig`` defaults are ``n_paths=512``, ``n_ics=32``, ``t_long=30``,
    ``dt_eval=1e-3``: **16,384 paths x 30,000 sequential steps**, against a training epoch's
    64 paths x 1,000 steps.  That is ~1,500 training epochs' worth of path-steps for a
    single evaluation, so a cost model built on ``epochs x s_per_epoch`` can understate a
    run by a large factor.  Every §6 configuration is evaluated at least once.

    Measured at ``paths / scale`` and multiplied back up.  The full rollout materialises
    ``30,001 x 16,384 x 2`` float32 = **3.9 GB** of trajectory in one tensor, which is a
    finding in itself and the reason this is not run at full width here; the extrapolation
    is linear in path count, which for a fixed step count is the flat part of the curve
    (confirmed by the ``pack`` sweep: CPU per-config cost is flat from N=8 upward).
    ``extrapolation_factor`` is returned so the assumption is visible next to the number.

    **THIS IS A FLOOR, IN THREE SEPARATE WAYS**, and ``is_lower_bound`` says so in the
    output rather than leaving it to a reader of this docstring:

    1. **Rollout only.**  No metric is computed on the trajectory.  ``EvalConfig.n_bootstrap``
       is 1,000 resamples for the seed-level CI and the distributional axis contains a
       Wasserstein-2 estimate, which is superlinear in the sample count; neither is in this
       number.  ``metrics/`` is owned by another agent and is the place to measure them.
    2. **One evaluation.**  A run needs at least one, and §9's "re-run at a finer step size
       and a different solver" discretisation check needs a second.
    3. **A drift-only stack, not ``MPINeuralSDE``.**  :class:`StackedSDE` has no output
       wrapper and no config-driven diffusion head, so it is the cheapest field of that shape.
    """
    ev = EvalConfig()
    dev = torch.device(device)
    n_paths = max(1, ev.n_paths * ev.n_ics // scale)
    n_steps = round(ev.t_long / ev.dt_eval)
    solver = SDESolver(method=ev.solver, dt=ev.dt_eval)
    net = StackedSDE(1, generator=torch.Generator().manual_seed(0)).to(dev)
    ts = torch.linspace(0.0, ev.t_long, n_steps + 1, device=dev)
    z0 = (torch.rand(n_paths, 2, generator=torch.Generator().manual_seed(1)) * 1.2 - 0.6).to(dev)
    t0, c0 = time.perf_counter(), time.process_time()
    with torch.no_grad():
        solver.integrate(cast(Any, net), z0, ts)
    if dev.type == "mps":
        torch.mps.synchronize()
    wall, cpu = time.perf_counter() - t0, time.process_time() - c0
    return {
        "device": device,
        "eval_paths_full": ev.n_paths * ev.n_ics,
        "eval_steps": n_steps,
        "measured_paths": n_paths,
        "extrapolation_factor": scale,
        "measured_wall_s": wall,
        "measured_cpu_s": cpu,
        "projected_full_wall_s": wall * scale,
        "projected_full_gb": 4 * 2 * (n_steps + 1) * ev.n_paths * ev.n_ics / 1e9,
        "is_lower_bound": True,
        "excludes": ["metric computation", f"n_bootstrap={ev.n_bootstrap}", "W2", "§9 re-eval"],
        "torch_threads": torch.get_num_threads(),
    }


def check_pack_is_deterministic(device: str = "cpu") -> dict[str, Any]:
    """Two things packing must not break, measured rather than asserted in prose.

    ``pack_vs_solo`` -- slice ``i`` of an ``N=2`` stack against the *same weights* carried
    by an ``N=1`` stack.  This is the claim "folding the config axis into the batch changes
    no config's numerics", and it is the one the scaling curve is worthless without.

    ``stack_vs_mlpfield`` -- the same weights again, against the repository's real
    :class:`~mpinde.core.nets.MLPField` (wrapper disabled, which at width 128 is the
    identity anyway).  ``baddbmm`` and ``addmm`` reduce in different orders, so float32
    reassociation of order 1e-7 is expected here and a larger gap is a wiring bug.  This is
    what makes the packed loop evidence about `train` rather than about itself.

    Deterministic parts only -- no Brownian path.  ``sdeint`` draws its noise from the
    global RNG per call, so comparing whole rollouts would report torchsde's sampling order,
    not the packing.

    **SCOPE OF THE BIT-IDENTITY CLAIM: one drift forward pass, N=2, under ``no_grad``.**
    It has never been checked for a diffusion evaluation, a backward pass, an optimiser step,
    or a whole run, and it says nothing about whether ``N`` stacked runs converge to what
    ``N`` separate runs would.  Anyone proposing to *use* packing to produce results -- as
    opposed to using these timings to argue the workload is launch-bound -- owes a run-level
    equivalence check first.
    """
    from mpinde.core.nets import MLPField

    dev = torch.device(device)
    gen = torch.Generator().manual_seed(0)
    pack = StackedSDE(2, generator=gen).to(dev)
    solo = StackedSDE(1).to(dev)
    with torch.no_grad():
        for a, b in zip(solo.f_w, pack.f_w, strict=True):
            a.copy_(b[1:2])
        for a, b in zip(solo.f_b, pack.f_b, strict=True):
            a.copy_(b[1:2])

    ref = MLPField(state_dim=2, hidden=128, layers=4, wrapper="none").to(dev)
    with torch.no_grad():
        linears = [m for m in ref.modules() if isinstance(m, nn.Linear)]
        for lin, w, b in zip(linears, pack.f_w, pack.f_b, strict=True):
            lin.weight.copy_(w[1].T)  # (in, out) stacked -> (out, in) nn.Linear
            lin.bias.copy_(b[1, 0])

    y = torch.randn(2 * 8, 2, generator=torch.Generator().manual_seed(3)).to(dev)
    t = torch.tensor(0.0, device=dev)
    with torch.no_grad():
        packed = pack.f(t, y).view(2, 8, 2)[1]
        alone = solo.f(t, y.view(2, 8, 2)[1])
        real = ref(t, y.view(2, 8, 2)[1])
    e_pack = float((packed - alone).abs().max())
    e_ref = float((packed - real).abs().max())
    return {
        "pack_vs_solo_max_abs": e_pack,
        "pack_vs_solo_bit_identical": e_pack == 0.0,
        "stack_vs_mlpfield_max_abs": e_ref,
        "dtype": "float32",
    }


# ===========================================================================================
# CLI
# ===========================================================================================


def _parse_ns(s: str) -> tuple[int, ...]:
    return tuple(int(x) for x in s.split(","))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", default="all", choices=("grid", "procs", "pack", "eval", "all"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--n", type=_parse_ns, default=(1, 2, 4, 8, 16, 32))
    p.add_argument(
        "--epochs",
        type=_parse_ns,
        default=(20, 40, 80),
        help="comma-separated epoch counts to fit over (grid, procs); >= 3 distinct, all >= 20",
    )
    p.add_argument("--repeats", type=int, default=2, help="timings per point; min-reduced")
    p.add_argument("--pack-epochs", type=int, default=5, help="epochs per pack row")
    p.add_argument("--threads", type=int, default=0, help="torch intra-op threads; 0 = leave")
    p.add_argument("--patch-mps", action="store_true", help="shim train.py's MPS randperm bug")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--quiet", action="store_true")
    p.add_argument(
        "--child-train",
        type=int,
        default=0,
        help="internal: train N epochs and exit; one unit of work for --mode procs",
    )
    args = p.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    if args.patch_mps:
        patch_mps()
        print("NOTE: torch.randperm shimmed for MPS (train.py:768 bug).", flush=True)

    if args.child_train:
        # One `procs` child: a fixed, known unit of real training and nothing else.
        _time_grid(args.child_train, args.device)
        return

    out: dict[str, Any] = {
        "torch": torch.__version__,
        "device": args.device,
        "threads": torch.get_num_threads(),
        "patched_mps": bool(args.patch_mps),
        "argv": sys.argv,
    }
    if args.mode in ("grid", "all"):
        out["grid"] = measure_grid(args.device, args.epochs, repeats=args.repeats)
        if not args.quiet:
            s, w = out["grid"], out["grid"]["wall_fit"]
            print(
                f"grid[{args.device}] {w['per_epoch']:.3f} s/epoch "
                f"(+/-{w['spread_per_epoch']:.3f} contention), fixed {w['fixed']:.1f}s, "
                f"max resid {100 * w['max_resid_frac']:.1f}% | "
                f"cpu {s['cpu_fit']['per_epoch']:.3f} core-s/epoch | "
                f"load {s['load_avg_1min']:.1f} -> "
                f"{s['projected_run_s'] / 60:.1f} min wall at {DEFAULT_EPOCH_BUDGET} epochs "
                f"(LOWER BOUND: {GRID_SUBSTITUTIONS} substituted)",
                flush=True,
            )
    if args.mode in ("procs", "all"):
        out["procs"] = measure_procs(
            args.device,
            args.n,
            args.epochs,
            args.threads or torch.get_num_threads(),
            repeats=max(1, args.repeats - 1),
        )
        for r in out["procs"]["rows"]:
            print(
                f"  procs N={r['n']:>3}  {1000 * r['s_per_epoch_per_config']:7.1f} "
                f"ms/epoch/config  speedup {r['speedup_vs_serial']:5.2f}x  "
                f"efficiency {100 * r['efficiency']:4.0f}%  "
                f"resid {100 * r['max_resid_frac']:.1f}%",
                flush=True,
            )
    if args.mode in ("eval", "all"):
        out["eval"] = measure_eval(args.device)
        e = out["eval"]
        print(
            f"eval[{args.device}] one §6 evaluation rollout: "
            f"{e['projected_full_wall_s']:.0f}s projected "
            f"({e['measured_wall_s']:.1f}s measured at 1/{e['extrapolation_factor']} paths), "
            f"{e['eval_paths_full']} paths x {e['eval_steps']} steps, "
            f"{e['projected_full_gb']:.1f} GB if materialised whole",
            flush=True,
        )
    if args.mode in ("pack", "all"):
        out["pack_determinism"] = check_pack_is_deterministic(args.device)
        out["pack_shared"] = measure_pack(args.device, args.n, args.pack_epochs, "shared")
        out["pack_stacked"] = measure_pack(args.device, args.n, args.pack_epochs, "stacked")
        out["pack_reachable_by_runner"] = False  # exp3_full.run uses ProcessPoolExecutor
    if args.out:
        args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"wrote {args.out}", flush=True)
    elif not args.quiet:
        print(json.dumps(out, indent=2))


def _selftest() -> None:  # pragma: no cover - runnable check, not part of the suite
    """Cheap end-to-end check of every mechanism this file measures with.

    Not a timing: the epoch counts are far too small for the numbers to mean anything.  It
    checks that :func:`fit_cost` separates fixed from per-epoch cost and can *see* a
    non-linear fit rather than absorbing it into the slope, that :func:`grid_config` really
    tracks the grid, that the stacked packing is arithmetically the same field as a solo
    model, that `_epoch` actually steps the parameters (a loop whose backward silently
    no-ops would produce a beautiful and meaningless scaling curve), and that
    `measure_pack` returns a monotone row per requested N.
    """
    # -- fit_cost: the guard against the two failure modes this file has actually had.
    exact = fit_cost({20: [140.0], 40: [240.0], 80: [440.0]})  # 40 + 5*E, exactly
    assert abs(exact["per_epoch"] - 5.0) < 1e-9 and abs(exact["fixed"] - 40.0) < 1e-9, exact
    assert exact["max_resid_frac"] < 1e-12, exact
    # A superlinear t(E) must show up as a residual, not vanish into the slope.  A two-point
    # fit reports zero residual by construction, which is how the negative-intercept bug in
    # the previous version survived: it had no way to say the line did not fit.
    curved = fit_cost({20: [400.0], 40: [1600.0], 80: [6400.0]})  # t = E^2
    assert curved["max_resid_frac"] > 0.1, curved
    assert curved["fixed"] < 0, curved  # ...and superlinearity is exactly what makes it negative
    for bad in ({20: [1.0]}, {20: [1.0], 40: [2.0]}):
        try:
            fit_cost(bad)
        except ValueError:
            continue
        raise AssertionError(f"fit_cost accepted {len(bad)} points")
    # Contention is one-sided, so the fit must use the minimum and ignore the slow sample.
    assert fit_cost({20: [140.0, 900.0], 40: [240.0], 80: [440.0]})["per_epoch"] == 5.0

    # -- grid_config must BE the grid's config, not a copy of it that can drift.
    from mpinde.experiments.exp3_full import priority, run_config
    from mpinde.experiments.grid import enumerate_cells

    cell = min(enumerate_cells(), key=priority)
    ref_cfg, probe_cfg = run_config(cell, smoke_epochs=64), grid_config(64)
    assert probe_cfg.core == ref_cfg.core, "grid_config drifted from exp3_full.run_config"
    differing = {
        f: (getattr(ref_cfg.sde, f), getattr(probe_cfg.sde, f))
        for f in GRID_SUBSTITUTIONS
        if getattr(ref_cfg.sde, f) != getattr(probe_cfg.sde, f)
    }
    # Every substitution must be a REAL one -- if the grid ever implements `em_nll`, this
    # assertion fires and the "lower bound" caveat can be dropped rather than left to rot.
    assert set(differing) == set(GRID_SUBSTITUTIONS), (differing, GRID_SUBSTITUTIONS)

    det = check_pack_is_deterministic("cpu")
    # Packing is the same kernel on a wider stack, so this one is exact, not merely close.
    assert det["pack_vs_solo_bit_identical"], det
    # vs the real MLPField: baddbmm and addmm reassociate.  1e-7 is float32, 1e-2 is a bug.
    assert det["stack_vs_mlpfield_max_abs"] < 1e-5, det

    dev = torch.device("cpu")
    net = StackedSDE(3, generator=torch.Generator().manual_seed(0)).to(dev)
    before = [p.detach().clone() for p in net.parameters()]
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    ts = torch.linspace(0.0, 1.0, 11, device=dev)
    z0 = torch.rand(3 * 4, 2) * 1.2 - 0.6
    _epoch(net, DoubleWell2D(TRUE_SIGMA), SDESolver(method="euler", dt=0.02), opt, z0, ts, 2)
    moved = [
        float((a - b.detach()).abs().max()) for a, b in zip(before, net.parameters(), strict=True)
    ]
    assert all(m > 0 for m in moved), f"_epoch did not update every parameter: {moved}"

    res = measure_pack("cpu", (1, 2), epochs=2, mode="stacked", batch=4)
    assert [r["n"] for r in res["rows"]] == [1, 2], res
    assert all(r["wall_s"] > 0 for r in res["rows"]), res
    # The whole premise, at toy size: two packed configs must cost less than two serial ones.
    assert res["rows"][1]["s_per_epoch_per_config"] < res["rows"][0]["s_per_epoch_total"], res

    print(
        f"probe_throughput selftest OK: fit_cost separates {exact['fixed']:.0f}s fixed from "
        f"{exact['per_epoch']:.0f}s/epoch and flags a curved fit at "
        f"{100 * curved['max_resid_frac']:.0f}% resid; grid_config tracks "
        f"{cell.testbed}/{cell.physics}/mic={cell.mic}; pack==solo bit-identical, vs MLPField "
        f"{det['stack_vs_mlpfield_max_abs']:.2e}, "
        f"N=2 per-config {1000 * res['rows'][1]['s_per_epoch_per_config']:.0f} ms vs "
        f"N=1 {1000 * res['rows'][0]['s_per_epoch_total']:.0f} ms, "
        f"median param move {statistics.median(moved):.2e}"
    )


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        _selftest()
    else:
        main()
