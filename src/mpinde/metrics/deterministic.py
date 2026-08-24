"""Pathwise metrics: out-of-sample MSE, long-horizon MSE, Ito-corrected invariant drift.

Paper section: §6 axes 1-2 (pathwise accuracy over held-out ICs and over a long horizon)
and §4 F4 (the conservation axis must be *rebuilt*, not renamed).

===============================================================================
WARNING -- F4.  "LOWEST H DRIFT WINS" IS A BROKEN METRIC UNDER NOISE.
===============================================================================

The published ODE benchmark scored physical consistency as ``|H(z_t) - H(z_0)|``: for a
conservative ODE the truth is a flat line, so deviation from flat is model error.  **Under
noise this is no longer true and the metric inverts.**  By Ito's lemma,

    dH = ( grad H . f  +  1/2 tr(g g^T Hess H) ) dt  +  (grad H)^T g dW

so for any non-degenerate ``g`` the *ground truth itself* drifts:

    d E[H]/dt = E[ grad H . f ]  +  1/2 E[ tr(g g^T Hess H) ]   (the dW term is a
    martingale and drops out of the expectation).

A model with ``g_phi == 0`` produces a perfectly flat ``E[H(t)]`` and therefore *wins* a
"lowest drift" ranking while being exactly the F2 variance-collapse failure the whole
paper is about.  **The conservation axis, scored naively, rewards the degenerate model.**

This module therefore never compares against a flat line.  :func:`invariant_drift` takes a
mandatory ``target`` curve -- the Ito-corrected ``E[H(t)]`` of the *true* law -- and scores
the model by how far it departs from it in either direction.  Passing
``target = H(0) * ones_like(ts)`` reintroduces the bug; there is deliberately no default.

Worked case (§4, verified numerically -- see ``_selfcheck``): undamped pendulum
``H = p^2/2 - cos q`` with additive noise on the momentum only, ``dp = -sin q dt + s dW``.
Then ``grad H . f = p sin q - p sin q = 0``, ``Hess H = diag(cos q, 1)``,
``g g^T = diag(0, s^2)``, so ``tr(g g^T Hess H) = s^2`` exactly (state-independently) and

    E[H(t)] = H(0) + (1/2) s^2 t

-- a known straight line of known slope, not a flat one.

===============================================================================
F12.  A PATHWISE METRIC MUST DECLARE ITS PAIRING, LIKE THE PATHWISE LOSS DOES.
===============================================================================

Paper section, second: §4 F1 / §9 "CRN leakage".  :func:`trajectory_mse` takes a
**mandatory** ``comparison`` declaration and refuses to run without it, mirroring
``sde.losses.data_.PathwiseMSE``, which refuses to be constructed with ``crn=False``.  A
pathwise squared error is meaningless against an independent realisation of a stochastic
process, so both the loss and the metric make the caller say, in a greppable keyword, why
theirs is not that.  :func:`oos_mse` and :func:`long_horizon_mse` forward it, because both
reach the results table through the same arithmetic.

===============================================================================
MONTE-CARLO ERROR (§8.5) -- what each estimator here reports, and why.
===============================================================================

* :func:`trajectory_mse` -- **closed form**.  The independent replication unit is the
  *initial condition / path* (axis ``B``), never the time point: states along one
  trajectory are strongly autocorrelated and the ``D`` components of one state are
  correlated too.  Averaging squared error over ``T*B*D`` and dividing by ``sqrt(T*B*D)``
  would understate the standard error by roughly ``sqrt(T*D)`` -- at ``T = 301, D = 2``
  that is a factor of ~25, i.e. a fabricated error bar.  We therefore reduce each path to
  one number ``e_b`` and take the sample standard error of ``{e_b}``.
* :func:`invariant_drift` -- **bootstrap over paths**.  The statistic is a functional of
  the *ensemble mean* curve ``E[H(t)]``, not a mean of per-path statistics, so there is no
  simple closed form; the nonparametric bootstrap resamples paths and recomputes the whole
  curve.  See the docstring for the caveat when ``target`` is itself an MC estimate.

===============================================================================
CONVENTIONS
===============================================================================

Shapes are ``core.protocols`` Convention 1 throughout: paths are ``(T, B, D)``, time-first.
Systems are Ito (Convention 2); the ``1/2 tr(g g^T Hess H)`` correction below is the Ito
one and is *absent* in the Stratonovich convention, where the chain rule is the classical
one.  Feeding a Stratonovich system to :func:`ito_hamiltonian_rate` without first applying
the drift conversion of Convention 2 gives a wrong target.
"""

from __future__ import annotations

from typing import Literal, Protocol, get_args, runtime_checkable

import torch
from torch import Tensor

from mpinde.core.protocols import DynamicalSystem, HasHamiltonian, MetricResult

__all__ = [
    "ConservativeSystem",
    "PathwiseComparison",
    "hamiltonian_curve",
    "invariant_drift",
    "ito_hamiltonian_rate",
    "ito_invariant_target",
    "long_horizon_mse",
    "oos_mse",
    "trajectory_mse",
]

# Bootstrap resamples for :func:`invariant_drift`.  200 gives a standard error on the
# standard error of ~5% (1/sqrt(2*200)), which is enough to decide "is this gap above MC
# noise"; ``EvalConfig.n_bootstrap = 1000`` is the setting for a *reported* table and
# should be passed explicitly there.
_DEFAULT_N_BOOTSTRAP = 200

#: How the two ensembles handed to :func:`trajectory_mse` were paired.  **Mandatory**, no
#: default -- see the ADMISSIBILITY section of that function.  The loss-side counterpart is
#: ``sde.losses.data_.PathwiseMSE(crn=...)``, which *raises* on ``crn=False``; §9 disqualifies
#: a pathwise metric that does not carry the same declaration, so the metric side asks the
#: same question, only with more than two answers because a metric (unlike a training loss)
#: is also legitimately computed on Monte-Carlo mean paths and on the null floor.
PathwiseComparison = Literal["crn", "mean_paths", "deterministic", "null_floor"]


@runtime_checkable
class ConservativeSystem(DynamicalSystem, HasHamiltonian, Protocol):
    """A system that is integrable *and* carries a first integral ``H``.

    Nothing more than the intersection of the two contract protocols: the Ito correction
    needs ``drift`` / ``diffusion`` / ``noise_type`` from :class:`DynamicalSystem` and
    ``hamiltonian`` from :class:`HasHamiltonian`.
    """


# ---------------------------------------------------------------------------
# Axis 1 / 2: pathwise squared error
# ---------------------------------------------------------------------------


def _check_paths(pred: Tensor, target: Tensor) -> None:
    if pred.ndim != 3 or target.ndim != 3:
        raise ValueError(
            f"paths must be (T, B, D) [Convention 1]; got {tuple(pred.shape)} "
            f"and {tuple(target.shape)}"
        )
    if pred.shape != target.shape:
        raise ValueError(f"shape mismatch: {tuple(pred.shape)} vs {tuple(target.shape)}")
    if pred.shape[1] < 2:
        raise ValueError(
            "B >= 2 is required: with a single path there is no replication and no "
            "Monte-Carlo standard error, which §8.5 forbids reporting."
        )


def trajectory_mse(
    pred: Tensor,
    target: Tensor,
    *,
    comparison: PathwiseComparison,
    ts: Tensor | None = None,
    t_start: float | None = None,
) -> MetricResult:
    r"""Mean squared trajectory error with a per-path Monte-Carlo standard error.

    .. math::
        e_b = \frac{1}{|T'| D} \sum_{t \in T'} \sum_{d} (\hat z_{tbd} - z_{tbd})^2,
        \qquad
        \mathrm{MSE} = \frac1B \sum_b e_b,
        \qquad
        \mathrm{se} = \frac{\mathrm{sd}(\{e_b\})}{\sqrt B}.

    The estimator is a sample mean over the ``B`` independent paths, so its standard error
    is closed form (no bootstrap).  ``T'`` is the whole grid unless ``t_start`` is given.

    ADMISSIBILITY (§4 F1, §9 "CRN leakage") -- **``comparison`` is mandatory.**  Squared
    error against a *single* realisation of a stochastic process is not a meaningful loss or
    metric: the noise is irreducible and the comparison rewards a drift that absorbs it.
    ``sde.losses.data_.PathwiseMSE`` refuses to be constructed without ``crn=True`` for
    exactly this reason, and a metric that quietly accepted the same input while the loss
    refused it would be an asymmetry with no defence.  So this function refuses too: the
    caller must name which of these it is in, on the record and greppable.

    ``comparison="mean_paths"``
        ``pred`` and ``target`` are Monte-Carlo **mean paths** (average over paths at fixed
        IC).  Then ``B`` indexes ICs, the ICs are independent, and the standard error above
        is correct with the path-averaging error already folded in.  Note this is a claim
        about the *tensors*, which cannot be checked from here: a single sampled path and
        its mean have the same shape.
    ``comparison="crn"``
        Common random numbers -- model and reference were driven by the *same*
        ``BrownianInterval`` (``core.seeding.SeedContext.brownian``), so ``W -> z`` is
        deterministic and this is a legitimate strong-error criterion.  Passing ``"crn"``
        without actually sharing the path is the §9 "CRN leakage" attack and is not
        detectable here; see ``core.seeding`` for the ``halfway_tree`` hazard that makes a
        shared ``BrownianInterval`` silently stop being shared on a different time grid.
    ``comparison="deterministic"``
        No noise anywhere: an ODE model against an ODE reference, or a tensor against
        itself.  CRN is vacuous in the ``sigma -> 0`` limit, which is what makes the §2
        Gate-2 comparison meaningful.
    ``comparison="null_floor"``
        Two *independent* realisations of the same law.  This is the inadmissible
        comparison, permitted only because its expectation is sometimes known in closed
        form (for an OU pair it is ``2 tr Q(t) / D``), which makes it a reference floor and
        a check on the arithmetic.  **A number computed under this declaration is not a
        model score** and must never be reported as one; it is the level any reported gap
        has to beat.

    Args:
        pred: model states, ``(T, B, D)``.
        target: reference states, same shape.
        comparison: the mandatory admissibility declaration above.
        ts: time grid ``(T,)``; required only when ``t_start`` is given.
        t_start: keep only ``ts >= t_start`` (used by :func:`long_horizon_mse`).

    Returns:
        ``MetricResult`` with ``n_samples = B`` and a closed-form ``mc_stderr``.

    Raises:
        ValueError: on an unrecognised ``comparison`` -- including ``None`` and ``""``, so a
            caller cannot opt out by passing something falsy.
    """
    if comparison not in get_args(PathwiseComparison):
        raise ValueError(
            f"comparison={comparison!r} is not one of {get_args(PathwiseComparison)}. "
            "A pathwise squared error against a stochastic reference is inadmissible "
            "unless the pairing is declared (§4 F1, §9): use 'crn' for a shared "
            "BrownianInterval, 'mean_paths' for Monte-Carlo mean paths, 'deterministic' "
            "for a noise-free comparison, or a distributional metric "
            "(metrics.distributional / metrics.calibration) instead."
        )
    _check_paths(pred, target)
    if t_start is not None:
        if ts is None:
            raise ValueError("t_start requires ts")
        if ts.ndim != 1 or ts.shape[0] != pred.shape[0]:
            raise ValueError(f"ts must be (T,) with T={pred.shape[0]}; got {tuple(ts.shape)}")
        keep = ts >= t_start
        if not bool(keep.any()):
            raise ValueError(f"no time point satisfies ts >= {t_start}")
        pred, target = pred[keep], target[keep]

    # Reduce each path to one number *before* averaging: see the module docstring on why
    # T and D must not enter the sqrt of the standard error.
    per_path = (pred - target).pow(2).mean(dim=(0, 2))  # (B,)
    n = per_path.shape[0]
    return MetricResult(
        value=float(per_path.mean()),
        mc_stderr=float(per_path.std(unbiased=True) / (n**0.5)),
        n_samples=n,
    )


def oos_mse(pred: Tensor, target: Tensor, *, comparison: PathwiseComparison) -> MetricResult:
    """Out-of-sample trajectory MSE (§6 axis 1).

    Identical arithmetic to :func:`trajectory_mse`; the "out-of-sample" part is a property
    of the *data*, not of the computation.  ``pred``/``target`` must be generated from
    held-out initial conditions that were never used for training or for hyperparameter
    selection (§8.3), drawn from a fixed seeded stream so every method and every seed sees
    the same ICs (``SeedContext.fork("eval_ics")``).

    ``comparison`` is forwarded unchanged and is mandatory here for the same reason: this
    is one of the two reported metrics that delegate to :func:`trajectory_mse`, so an
    undeclared pathwise comparison would reach the results table through it.
    """
    return trajectory_mse(pred, target, comparison=comparison)


def long_horizon_mse(
    pred: Tensor,
    target: Tensor,
    ts: Tensor,
    *,
    t_start: float,
    comparison: PathwiseComparison,
) -> MetricResult:
    """Trajectory MSE restricted to ``t >= t_start`` (§6 axis 2, the ``t = 30`` column).

    Scored on the tail rather than the whole window because the interesting failure --
    drift error accumulating into a qualitatively wrong long-time behaviour -- is diluted
    by the well-fit early transient when the whole window is averaged.

    ``comparison`` is mandatory, as in :func:`trajectory_mse`.  It bites hardest here: over
    a long horizon two independent realisations of the same law decorrelate completely, so
    this metric saturates at the ``null_floor`` value and a pathwise comparison that is not
    CRN or mean-path is not just noisy, it is measuring nothing.
    """
    return trajectory_mse(pred, target, comparison=comparison, ts=ts, t_start=t_start)


# ---------------------------------------------------------------------------
# Axis: physical consistency via the Ito-corrected invariant (§4 F4)
# ---------------------------------------------------------------------------


def _as_noise_matrix(g: Tensor, noise_type: str, state_dim: int) -> Tensor:
    """Canonicalise a diffusion output to ``(B, D, M)`` (Convention 1)."""
    if noise_type == "diagonal":
        if g.ndim != 2 or g.shape[-1] != state_dim:
            raise ValueError(f"diagonal diffusion must be (B, {state_dim}); got {tuple(g.shape)}")
        return torch.diag_embed(g)
    if noise_type in ("scalar", "additive", "general"):
        if g.ndim != 3 or g.shape[1] != state_dim:
            raise ValueError(
                f"{noise_type} diffusion must be (B, {state_dim}, M); got {tuple(g.shape)}"
            )
        return g
    raise ValueError(f"unknown noise_type {noise_type!r}")


def hamiltonian_curve(system: ConservativeSystem, paths: Tensor) -> Tensor:
    """``H(z_t)`` along an ensemble.  ``(T, B, D) -> (T, B)``."""
    if paths.ndim != 3:
        raise ValueError(f"paths must be (T, B, D); got {tuple(paths.shape)}")
    return system.hamiltonian(paths)


def ito_hamiltonian_rate(
    system: ConservativeSystem, z: Tensor, t: float | Tensor = 0.0
) -> Tensor:
    r"""Instantaneous ``d E[H]/dt`` integrand at each state (Ito).

    .. math::
        \mathcal{L}H(z) \;=\; \nabla H(z)\cdot f(z)
                  \;+\; \tfrac12 \operatorname{tr}\!\big(g g^\top \nabla^2 H\big)(z)

    i.e. the generator applied to ``H``.  Its ensemble average *is* ``d E[H]/dt``, because
    the stochastic term ``(\nabla H)^\top g\, dW`` is a martingale increment with zero mean.

    The trace is evaluated as ``sum_m v_m^T (Hess H) v_m`` with ``v_m`` the ``m``-th column
    of ``g`` -- ``M`` Hessian-vector products via a second autograd pass, never an explicit
    ``D x D`` Hessian.  ``v_m`` is detached first: for multiplicative noise ``g`` depends on
    ``z``, and differentiating through it would add a spurious ``(\nabla H \cdot \partial_z
    g)`` term that is not part of Ito's lemma.

    Deterministic systems (``diffusion`` returning ``None``) give the classical
    ``\nabla H \cdot f``, which is ``0`` for a genuine first integral -- this is the
    ``sigma -> 0`` limit of the whole conservation axis (§2 Gate 2).

    Args:
        system: must expose ``hamiltonian``, ``drift`` and ``diffusion``.
        z: states ``(B, D)``.
        t: evaluation time (autonomous systems ignore it).

    Returns:
        ``(B,)``, detached.
    """
    if z.ndim != 2:
        raise ValueError(f"z must be (B, D); got {tuple(z.shape)}")
    t_tensor = torch.as_tensor(t, dtype=z.dtype, device=z.device)

    # Metrics are routinely called inside torch.no_grad(); the Ito correction is a
    # derivative of the *system*, not of the model parameters, so grad must be forced on.
    with torch.enable_grad():
        zg = z.detach().clone().requires_grad_(True)
        h = system.hamiltonian(zg)
        (grad_h,) = torch.autograd.grad(h.sum(), zg, create_graph=True)
        rate = (grad_h * system.drift(t_tensor, zg)).sum(-1)

        g = system.diffusion(t_tensor, zg)
        if g is not None:
            g_mat = _as_noise_matrix(g, system.noise_type, z.shape[-1]).detach()
            for m in range(g_mat.shape[-1]):
                v = g_mat[..., m]
                (hess_v,) = torch.autograd.grad((grad_h * v).sum(), zg, retain_graph=True)
                rate = rate + 0.5 * (hess_v * v).sum(-1)
    return rate.detach()


def ito_invariant_target(
    system: ConservativeSystem, true_paths: Tensor, ts: Tensor
) -> Tensor:
    r"""The correct target curve ``E[H(t)]`` under the **true** law (§4 F4).

    .. math::
        E[H(t)] \;=\; E[H(z_0)] \;+\; \int_0^t E\big[\mathcal{L}H(z_s)\big]\, ds

    with ``L H`` from :func:`ito_hamiltonian_rate`, evaluated by Monte Carlo over
    ``true_paths`` and integrated by the trapezoid rule on ``ts``.

    ``true_paths`` **must be trajectories of the ground-truth system**, not of the model:
    the expectation is under the true law, and building the target from the model's own
    ``g_phi`` would restore exactly the F4 degeneracy this metric exists to remove (a
    collapsed model would predict its own flat target and score zero).

    When the correction is state-independent -- additive noise, quadratic ``H``; the
    pendulum case ``tr(g g^T Hess H) = s^2`` -- prefer the closed form
    ``H(0) + 0.5 * s^2 * (ts - ts[0])``: it carries no Monte-Carlo error at all.
    """
    if true_paths.ndim != 3:
        raise ValueError(f"true_paths must be (T, B, D); got {tuple(true_paths.shape)}")
    if ts.ndim != 1 or ts.shape[0] != true_paths.shape[0]:
        raise ValueError(f"ts must be (T,) with T={true_paths.shape[0]}; got {tuple(ts.shape)}")

    rates = torch.stack(
        [ito_hamiltonian_rate(system, z, float(t)) for z, t in zip(true_paths, ts, strict=True)]
    )
    mean_rate = rates.mean(dim=1)  # (T,)
    integral = torch.cumulative_trapezoid(mean_rate, ts)  # (T-1,)
    h0 = system.hamiltonian(true_paths[0]).mean()
    return h0 + torch.cat([torch.zeros(1, dtype=integral.dtype, device=integral.device), integral])


def invariant_drift(
    paths: Tensor,
    system: ConservativeSystem,
    ts: Tensor,
    target: Tensor,
    *,
    n_bootstrap: int = _DEFAULT_N_BOOTSTRAP,
    generator: torch.Generator | None = None,
) -> MetricResult:
    r"""Departure of the model's ``E[H(t)]`` from the Ito-corrected target (§6 axis 3).

    .. math::
        \mathrm{drift} \;=\; \frac1T \sum_t
            \Big| \tfrac1B\sum_b H(z^{(b)}_t) \;-\; \mathrm{target}(t) \Big|

    in the units of ``H``.  Two-sided by construction: a model whose energy *fails to
    rise* (``g_phi -> 0``, F2 collapse) is penalised exactly as hard as one whose energy
    runs away.  Against the old flat-line convention the collapsed model scored ``0``.

    ``target`` has **no default**.  It is either the closed form for the system at hand
    (pendulum: ``H(0) + 0.5 s^2 t``) or :func:`ito_invariant_target` evaluated on
    ground-truth paths.  ``H(0) * ones_like(ts)`` is the F4 bug written out.

    MONTE-CARLO ERROR.  Nonparametric bootstrap over the ``B`` paths: the statistic is a
    functional of the ensemble-mean curve, so per-path variance does not aggregate in
    closed form.  ``mc_stderr`` is the standard deviation of the bootstrap replicates and
    covers the sampling error of ``paths`` **only**.  If ``target`` came from
    :func:`ito_invariant_target` on ``B'`` finite true paths it carries its own MC error;
    the two are independent, so add them in quadrature before quoting a gap.

    Args:
        paths: model ensemble ``(T, B, D)``.
        system: supplies ``H``; typically the ground-truth system, since ``H`` is a
            property of the *physics* being tested, not of the model.
        ts: ``(T,)``, for shape checking and to document the window scored.
        target: ``(T,)`` correct ``E[H(t)]``.
        n_bootstrap: resamples; ``>= 2``.
        generator: seeded ``torch.Generator`` for reproducible resampling.
    """
    if paths.ndim != 3:
        raise ValueError(f"paths must be (T, B, D); got {tuple(paths.shape)}")
    n_t, n_paths = paths.shape[0], paths.shape[1]
    if n_paths < 2:
        raise ValueError("B >= 2 is required to bootstrap a Monte-Carlo standard error")
    if ts.shape != (n_t,) or target.shape != (n_t,):
        raise ValueError(
            f"ts and target must both be ({n_t},); got {tuple(ts.shape)}, {tuple(target.shape)}"
        )
    if n_bootstrap < 2:
        raise ValueError(f"n_bootstrap must be >= 2, got {n_bootstrap}")

    h = hamiltonian_curve(system, paths)  # (T, B)
    value = (h.mean(dim=1) - target).abs().mean()

    idx = torch.randint(n_paths, (n_bootstrap, n_paths), generator=generator, device=h.device)
    # (n_bootstrap, T): mean H curve of each resampled ensemble.
    replicates = (h[:, idx].mean(dim=2).T - target).abs().mean(dim=1)
    return MetricResult(
        value=float(value),
        mc_stderr=float(replicates.std(unbiased=True)),
        n_samples=n_paths,
    )


# ---------------------------------------------------------------------------
# Self-check: the §4 F4 derivation, verified numerically (§8.8).
# ---------------------------------------------------------------------------


def _selfcheck() -> None:
    """Assert the Ito correction against Monte Carlo on the pendulum.  ~2 s on CPU.

    Run with ``python -m mpinde.metrics.deterministic``.  Uses a hand-rolled
    Euler-Maruyama integrator on purpose: this file must be checkable without depending on
    ``systems/`` or ``sde/solvers.py``, which other agents own.
    """
    from mpinde.core.protocols import BaseSystem

    sigma = 0.4  # large enough that 0.5*sigma^2*T dominates MC error at B = 4096

    class _Pendulum(BaseSystem):
        """dq = p dt,  dp = -sin q dt + sigma dW  (noise on the momentum only)."""

        noise_type = "diagonal"
        sigma: Tensor  # declared for mypy: register_buffer types as Tensor | Module

        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("sigma", torch.tensor(sigma))

        @property
        def state_dim(self) -> int:
            return 2

        def drift(self, t: Tensor, z: Tensor) -> Tensor:
            q, p = z[..., 0], z[..., 1]
            return torch.stack([p, -torch.sin(q)], dim=-1)

        def diffusion(self, t: Tensor, z: Tensor) -> Tensor:
            g = torch.zeros_like(z)
            g[..., 1] = self.sigma
            return g

        def hamiltonian(self, z: Tensor) -> Tensor:
            return 0.5 * z[..., 1] ** 2 - torch.cos(z[..., 0])

    torch.manual_seed(0)
    sys_ = _Pendulum()

    # (1) The analytic rate is exactly 0.5*sigma^2 everywhere, state-independently.
    z = torch.randn(512, 2) * 2.0
    rate = ito_hamiltonian_rate(sys_, z)
    assert torch.allclose(rate, torch.full_like(rate, 0.5 * sigma**2), atol=1e-5), rate

    # (2) Monte-Carlo: E[H(t)] must follow the straight line H(0) + 0.5*sigma^2*t.
    n_paths, dt, n_steps = 4096, 1e-3, 3000
    z = torch.zeros(n_paths, 2)
    z[:, 1] = 1.0  # H(0) = 0.5 - 1 = -0.5 for every path
    ts = torch.arange(n_steps + 1) * dt
    traj = [z]
    t0 = torch.zeros(())
    for _ in range(n_steps):
        dw = torch.randn(n_paths, 2) * dt**0.5
        z = z + sys_.drift(t0, z) * dt + sys_.diffusion(t0, z) * dw
        traj.append(z)
    paths = torch.stack(traj)
    exact = sys_.hamiltonian(paths[0]).mean() + 0.5 * sigma**2 * ts

    mc_target = ito_invariant_target(sys_, paths, ts)
    assert float((mc_target - exact).abs().max()) < 2e-3, float((mc_target - exact).abs().max())

    good = invariant_drift(paths, sys_, ts, exact, n_bootstrap=200)
    # A collapsed (g = 0) model is the F4 attack: score it against the same true target.
    flat = paths.clone()
    flat[:] = paths[0]
    collapsed = invariant_drift(flat, sys_, ts, exact, n_bootstrap=200)
    assert good.value < 5.0 * good.mc_stderr + 0.01, good
    assert collapsed.value > 20.0 * good.value, (good, collapsed)

    # The F4 inversion, made explicit: under the OLD flat-line target the ranking flips
    # and the collapsed model wins with a perfect score.  This assert is the whole reason
    # `target` has no default.
    flat_target = torch.full_like(ts, float(sys_.hamiltonian(paths[0]).mean()))
    old_good = invariant_drift(paths, sys_, ts, flat_target, n_bootstrap=200)
    old_collapsed = invariant_drift(flat, sys_, ts, flat_target, n_bootstrap=200)
    assert old_collapsed.value < old_good.value, (old_good, old_collapsed)

    # (3) MSE is exactly zero at truth and its stderr uses B, not T*B*D.
    a = torch.randn(50, 8, 2)
    assert trajectory_mse(a, a, comparison="deterministic").value == 0.0
    b = a + torch.randn_like(a)
    res = trajectory_mse(a, b, comparison="null_floor")
    per_path = (a - b).pow(2).mean(dim=(0, 2))
    assert abs(res.mc_stderr - float(per_path.std() / 8**0.5)) < 1e-9

    # (4) F12: the declaration is mandatory and cannot be opted out of with a falsy value.
    # Non-vacuity -- the *same* call succeeds once declared, so the raise is about the
    # declaration and not about the tensors.
    n_refused = 0
    for bad in (None, "", "yes", "CRN", 0):
        try:
            trajectory_mse(a, b, comparison=bad)  # type: ignore[arg-type]
        except ValueError:
            n_refused += 1
    assert n_refused == 5, n_refused
    for declared in ("crn", "mean_paths", "deterministic", "null_floor"):
        assert trajectory_mse(a, b, comparison=declared).value == res.value
    # ... and the two delegating metrics inherit it rather than routing around it.
    ts_short = torch.linspace(0.0, 1.0, 50)
    for fn in (
        lambda c: oos_mse(a, b, comparison=c),
        lambda c: long_horizon_mse(a, b, ts_short, t_start=0.5, comparison=c),
    ):
        try:
            fn(None)
        except ValueError:
            pass
        else:  # pragma: no cover - the assert below is the failure report
            raise AssertionError("a delegating metric accepted an undeclared comparison")
        assert fn("crn").value > 0.0

    print(f"pendulum analytic rate      = {float(rate.mean()):.8f}  (0.5*sigma^2 = {0.5*sigma**2})")
    print(f"MC target vs exact line     = {float((mc_target - exact).abs().max()):.3e} max abs")
    print(f"invariant_drift, true paths = {good.value:.5f} +/- {good.mc_stderr:.5f}")
    print(f"invariant_drift, g=0 model  = {collapsed.value:.5f} +/- {collapsed.mc_stderr:.5f}")
    print(f"F4 inversion (flat target)  : true={old_good.value:.5f}  g=0={old_collapsed.value:.5f}")
    print(f"F12 undeclared comparisons refused: {n_refused}/5")
    print("OK")


if __name__ == "__main__":
    _selfcheck()
