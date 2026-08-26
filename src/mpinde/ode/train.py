"""Training loop for the five ODE methods (§2) -- a baseline, not a research target.

Spec section: §2 (the published method and its five variants), §6 (required baselines),
§2 Gate 2 (the ``sigma -> 0`` reference).

**Do not tune this and do not try to reproduce the published table.**  §0 is explicit that
the deterministic results are settled work; this module exists so the ODE baseline and the
deterministic limit run through the *same* core as the SDE stack.

The five methods are two booleans plus one different model class::

    method       use_phys   use_mic   model
    NN             no         no      MPINeuralODE
    PINN           yes        no      MPINeuralODE
    MIC            no         yes     MPINeuralODE
    MPINODE        yes        yes     MPINeuralODE      <- the published proposal
    Structured     no         no      structured_oracle  <- ceiling, never a competitor

``Structured`` needs no branch in the loop: it is the same objective on a model whose
parameterisation is the true functional form with free scalars.  The published
implementation gave it a bespoke collocation loss; giving every method the identical
objective is both simpler and what §8.9 ("baselines get equal treatment") asks for.
The **one** deliberate departure is ``L_reg``: the oracle is exempt from the L1 penalty
(**D15**, formerly O9), because that term is a sparsity prior sized for a 33k-parameter
network and on four physical constants it is a shrink-to-zero bias that walks the §9
ceiling off the truth it starts at.  See the call site for the measured cost.

**Config note -- the learning rate.**  §2's published ODE setting is ``lr = 3e-3``.
``CoreConfig.lr`` defaults to ``1e-3`` because that field is shared with the SDE stack,
where §4 F7 says the ODE-tuned value does not transfer.  This loop uses ``cfg.core.lr``
verbatim and substitutes nothing: an ODE-baseline run should be launched from a config
built with ``dataclasses.replace(cfg.core, lr=3e-3, epochs=3000)``.  Silently overriding
a config field with a different number is exactly the untraceable-number failure §8.1
forbids.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

import torch
from torch import Tensor

from mpinde.core.config import RunConfig
from mpinde.core.ic_samplers import ICSampler, UniformSampler
from mpinde.core.protocols import BaseSystem, DynamicalSystem
from mpinde.core.seeding import seed_everything
from mpinde.ode.losses import (
    MPINeuralODELoss,
    continuity_residual,
    physics_residual,
    trajectory_mse,
)
from mpinde.ode.model import MPINeuralODE
from mpinde.ode.solvers import FIXED_STEP_METHODS, ODESolver
from mpinde.sde.losses import l1_penalty

__all__ = ["METHODS", "TrainResult", "train"]

#: The five §2 methods.  ``MPINODE`` is the published proposal (both ingredients on).
METHODS: tuple[str, ...] = ("NN", "PINN", "MIC", "MPINODE", "Structured")

_USE_PHYS = frozenset({"PINN", "MPINODE"})
_USE_MIC = frozenset({"MIC", "MPINODE"})


@dataclass
class TrainResult:
    """Everything a run directory needs; no file I/O happens here (``core.ledger`` owns that)."""

    model: BaseSystem
    best_state: dict[str, Tensor]
    best_val_mse: float
    history: list[dict[str, float]] = field(default_factory=list)
    n_nonfinite_skipped: int = 0

    def load_best(self) -> BaseSystem:
        """Restore the best-validation checkpoint into :attr:`model` and return it."""
        self.model.load_state_dict(self.best_state)
        return self.model


def _mic_rollout(
    model: BaseSystem,
    solver: ODESolver,
    z0: Tensor,
    ts: Tensor,
    gt: Tensor,
    n_segments: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Multiple-shooting rollout.  Returns ``(pred, seg_ends, true_starts)``.

    ``pred`` is reassembled to exactly ``(T, B, D)`` -- each segment contributes its
    interior points and segment 0 contributes its start -- so ``L_data`` is *literally the
    same expression* as in the single-shot branch and a MIC run is comparable to an ``NN``
    run point for point (§8.9).

    Segment ``k > 0`` starts from ``pred_{k-1}(t_k).detach()``.  The detach is the point of
    multiple shooting: it cuts the backward pass into ``K`` short windows, which is what
    stops the gradient through a long chaotic or stiff rollout from exploding.  The price
    is that nothing then ties the segments together -- which is the job of ``L_cont``.
    """
    seg_len = (ts.numel() - 1) // n_segments
    segments: list[Tensor] = []
    next_ic = z0
    for k in range(n_segments):
        lo = k * seg_len
        seg = solver.integrate(model, next_ic, ts[lo : lo + seg_len + 1])
        segments.append(seg)
        next_ic = seg[-1].detach()

    pred = torch.cat([segments[0]] + [s[1:] for s in segments[1:]], dim=0)
    # L_cont target: the TRUE state at the next interface, never `next_ic` -- the latter is
    # `seg[-1].detach()`, so mse(seg[-1], next_ic) is identically 0 with zero gradient and
    # the term vanishes silently.  See losses.continuity_residual.
    seg_ends = torch.stack([segments[k][-1] for k in range(n_segments - 1)])
    true_starts = torch.stack([gt[(k + 1) * seg_len] for k in range(n_segments - 1)])
    return pred, seg_ends, true_starts


def train(
    method: str,
    system: BaseSystem,
    cfg: RunConfig,
    *,
    f_phys: DynamicalSystem | None = None,
    ic_sampler: ICSampler | None = None,
    model: BaseSystem | None = None,
) -> TrainResult:
    """Train one of :data:`METHODS` on ``system``.

    Ground truth is integrated fresh every epoch under ``no_grad`` from newly sampled
    initial conditions -- there is no stored dataset.  This is the "MIC curriculum" of §2:
    the IC distribution, not a fixed training set, is what supplies state-space coverage.

    Args:
        method: one of :data:`METHODS`.
        system: the ground-truth system generating the targets.  Must be deterministic;
            a stochastic system is rejected by :class:`~mpinde.ode.solvers.ODESolver`.
        cfg: the frozen run config.  ``cfg.core`` supplies the architecture, time grid,
            optimiser and MIC settings; ``cfg.ode`` the solver and the loss weights;
            ``cfg.eval.n_ics`` the size of the validation IC set.
        f_phys: the physics prior used by ``L_phys``.  Defaults to ``system`` itself,
            i.e. the *exact* generating law -- convenient, and the strongest form of the
            §9 "circularity" attack ("if ``f_phys`` is the exact law, 'no equations
            needed' is void").  Pass an approximate or misspecified field for any run
            whose claim depends on the physics anchor doing real work.
        ic_sampler: a :class:`~mpinde.core.ic_samplers.ICSampler`.  Defaults to
            ``UniformSampler(cfg.core.ic_low, cfg.core.ic_high)`` when
            ``cfg.core.ic_sampler == "uniform"``; any other name must be supplied as an
            object, because ``core.ic_samplers`` exposes no name -> sampler factory.
            ``progress = epoch / epochs`` is passed on every draw, so an
            ``AnnealedSampler`` works here with no further wiring.
        model: required for ``"Structured"`` (build it with
            :func:`~mpinde.ode.model.structured_oracle`, which needs to know *which*
            scalars of the system are free); optional otherwise.

    Returns:
        :class:`TrainResult` with the trained model, the best-validation state dict, and
        the per-epoch history.  Nothing is written to disk.
    """
    if method not in METHODS:
        raise ValueError(f"method={method!r} must be one of {METHODS}")
    if cfg.core.lr_schedule != "cosine":
        raise ValueError(
            f"lr_schedule={cfg.core.lr_schedule!r}: §2 specifies cosine and nothing else "
            "is implemented for the ODE baseline"
        )
    if method == "Structured" and model is None:
        raise ValueError(
            "method='Structured' needs an explicit model: which scalars of the system are "
            "free is a property of the system, so build it with "
            "mpinde.ode.model.structured_oracle(system, [...]) and pass model=."
        )

    core, ode = cfg.core, cfg.ode
    use_phys = method in _USE_PHYS
    use_mic = method in _USE_MIC
    if use_mic and not core.n_segments_ok:
        raise ValueError(
            f"MIC needs (n_obs - 1) = {core.n_obs - 1} divisible by "
            f"mic_num_segments = {core.mic_num_segments}; see CoreConfig.n_segments_ok"
        )

    ctx = seed_everything(core.seed)
    device = torch.device(core.device)
    dtype = getattr(torch, core.dtype)

    system = system.to(device=device, dtype=dtype)
    phys = system if f_phys is None else f_phys
    net = MPINeuralODE.from_config(core) if model is None else model
    net = net.to(device=device, dtype=dtype)

    # ODEConfig names the method; the step lives in CoreConfig.dt, shared with the SDE
    # stack so a matched-dt Gate-2 comparison uses one number.  ODESolver rejects a
    # step_size on an adaptive method rather than ignoring it, so branch here.
    solver = ODESolver.from_config(
        ode, step_size=core.dt if ode.solver in FIXED_STEP_METHODS else None
    )
    objective = MPINeuralODELoss(ode.lambda_phys, ode.lambda_cont, ode.lambda_reg)
    opt = torch.optim.Adam(net.parameters(), lr=core.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=core.epochs)

    # linspace, not arange: arange accumulates floating-point drift and can silently
    # return n_obs +/- 1 points, which would then not divide into K segments.
    ts = torch.linspace(core.t0, core.t1, core.n_obs, device=device, dtype=dtype)

    if ic_sampler is None:
        if core.ic_sampler != "uniform":
            raise ValueError(
                f"ic_sampler={core.ic_sampler!r} cannot be resolved from its name: "
                "core.ic_samplers has no name -> sampler factory. Construct the sampler "
                "and pass ic_sampler=."
            )
        ic_sampler = UniformSampler(core.ic_low, core.ic_high)
    train_gen = ctx.fork("mic_ic")

    # Validation ICs come from their own forked stream, so they depend only on
    # (seed, "val_ic") and are identical across all five methods at a given seed -- model
    # selection must not be scored on a different set per method (§8.3).  Always uniform
    # on the config box regardless of the training sampler: the §4 F10 alternatives are a
    # training-coverage choice, and selecting checkpoints on the same distribution the
    # model was trained to cover would hide exactly the coverage failure they exist to fix.
    val_ic = UniformSampler(core.ic_low, core.ic_high).sample(
        cfg.eval.n_ics, generator=ctx.fork("val_ic")
    ).to(device=device, dtype=dtype)
    with torch.no_grad():
        val_gt = solver.integrate(system, val_ic, ts)

    result = TrainResult(
        model=net, best_state=copy.deepcopy(net.state_dict()), best_val_mse=math.inf
    )

    for epoch in range(core.epochs):
        # `progress` drives AnnealedSampler's broad -> invariant-measure schedule (§4 F10);
        # every other sampler ignores it.
        z0 = ic_sampler.sample(
            core.mic_batch, generator=train_gen, progress=epoch / core.epochs
        ).to(device=device, dtype=dtype)
        with torch.no_grad():
            gt = solver.integrate(system, z0, ts)

        if use_mic:
            pred, seg_ends, true_starts = _mic_rollout(
                net, solver, z0, ts, gt, core.mic_num_segments
            )
            cont = continuity_residual(seg_ends, true_starts)
        else:
            pred = solver.integrate(net, z0, ts)
            cont = None

        data = trajectory_mse(pred, gt)
        res = physics_residual(net.drift, phys.drift, pred, gt) if use_phys else None
        # L1 is OFF for the oracle (DECISIONS **D15**, formerly O9).  §2's `lambda_reg` is a
        # sparsity prior specified for the 33k-parameter network; the oracle's parameters are
        # four *physical constants*, on which the same term is a pure shrink-to-zero bias.
        # Measured before this exemption (FitzHugh-Nagumo, 40 epochs, seed 42): the oracle,
        # initialised at truth with `L_data == 0` and zero gradient, was walked off truth by
        # L1 alone -- `|a-truth| 0 -> 2.38e-3`, `|b-truth| 0 -> 1.22e-2`, `val_mse
        # 2.21e-9 -> 5.59e-8` (25x worse), so §9's "ceiling for reference" degraded with the
        # epoch budget.  Gated on `method` here, at the single site where a model's parameters
        # are handed to `l1_penalty`, so no caller can forget (or re-enable) it.
        reg = None if method == "Structured" else l1_penalty(net)
        total = objective(data, res, cont, reg)

        if not torch.isfinite(total):
            # Skip rather than abort: a single blown adaptive-solver step must not destroy
            # a 3000-epoch run, and stepping on a non-finite gradient would poison Adam's
            # moment estimates permanently.
            result.n_nonfinite_skipped += 1
            sched.step()
            continue

        opt.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), core.grad_clip)
        opt.step()
        sched.step()

        with torch.no_grad():
            val_mse = trajectory_mse(solver.integrate(net, val_ic, ts), val_gt).item()
        if val_mse < result.best_val_mse:
            result.best_val_mse = val_mse
            result.best_state = copy.deepcopy(net.state_dict())

        result.history.append(
            {
                "epoch": float(epoch),
                "total": total.item(),
                **{k: v.item() for k, v in objective.terms().items()},
                "val_mse": val_mse,
                "lr": float(sched.get_last_lr()[0]),
            }
        )

    return result
