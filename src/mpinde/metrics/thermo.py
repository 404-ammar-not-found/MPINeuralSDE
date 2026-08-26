"""Thermodynamic consistency: entropy production, detailed balance, FDT (§6 axis 3b).

Spec section: §6 axis **3b** ("physical consistency -- time reversal"), supported by §3
(the fluctuation--dissipation channel of the two-headed physics anchor) and §9 ("metric
gaming": *no* training objective in this repository sees any number computed here, which is
the whole point of the axis).

Why this axis exists
--------------------
The Tier-1 double well (§5) is a **gradient system**, ``dz = -grad V dt + sigma dW``.  Its
stationary entropy production rate is therefore exactly ``0`` -- a free, exact target that no
data loss, no drift residual and no continuity term can be tuned against.  A learned drift
with a spurious solenoidal (non-gradient) component leaks probability current around closed
loops and produces measurable spurious entropy production while its trajectory MSE, its
marginals and even its invariant density can all look fine.  Switching on the controlled
divergence-free circulation of §5 turns the target into a *known non-zero* number, so the axis
becomes a two-point calibration curve rather than a single "is it zero" check.

===============================================================================
CONVENTION -- Ito, and what ``diffusion_matrix`` means
===============================================================================
Everything here is Ito (``core.protocols`` Convention 2) for the SDE

    dz = f(z) dt + g(z) dW_t ,      D := 1/2 g g^T   (the Fokker--Planck diffusion matrix)

and every function in this module takes ``D``, **not** ``g``.  The factor of one half is the
single most common sign-of-life error in this literature: the Fokker--Planck equation is
``d_t rho = -div(f rho) + sum_ij d_i d_j (D_ij rho)`` with ``D = 1/2 g g^T``, so passing
``g g^T`` instead of ``D`` scales every entropy production rate reported here by exactly 1/2.

``D`` is required **constant** (state-independent, i.e. additive noise).  For state-dependent
``D`` the current velocity acquires a ``-div D`` term and the path estimator acquires
convention-dependent correction terms whose form depends on Ito vs anti-Ito vs Stratonovich
discretisation of the noise itself; that is Tier-2/Tier-3 work and is deliberately not
guessed at here.  The functions raise nothing -- they simply document that a state-dependent
``D`` is out of scope, and callers must not pass a per-sample matrix (the shapes forbid it).

===============================================================================
The two estimator families (§9: one estimator that shares the model's own assumptions is
not a check, it is a mirror)
===============================================================================
Both estimate the same quantity, the stationary total entropy production rate in units of
``k_B`` per unit time,

    e_p = E_rho[ v^T D^-1 v ] ,       v(z) = f(z) - D grad log rho_inf(z)          (1)

(Seifert 2012, eq. 20; ``v`` is the current velocity ``J_ss / rho``), but they reach it from
opposite directions and fail in different places:

* :func:`entropy_production_score` -- **plug-in / Fokker--Planck family.**  Evaluates (1)
  directly from ``f``, ``D`` and the stationary score ``grad log rho_inf``.  Low variance, no
  discretisation bias.  Blind spot: it needs a stationary density.  Handing it a *model's own*
  assumed ``rho`` makes it circular -- it would then measure self-consistency, not physics.
  Admissible when ``rho_inf`` is exact (Tier 1) or estimated by an independent score model.

* :func:`entropy_production_path` -- **trajectory / time-reversal family.**  Estimates the
  Lebowitz--Spohn path-measure log-ratio, which needs *no* density at all:

      e_p = lim_{T->inf} (1/T) E[ int_0^T dz_t (Strat.) . D^-1 f(z_t) ]              (2)

  Blind spots: it is a stochastic integral, so its variance is set by ``E[f^T D^-1 f]`` --
  near equilibrium it is a small difference of large numbers -- and it carries an ``O(dt)``
  discretisation bias in the observation interval (§4 F3).

That (1) == (2) is not assumed, it is a derivation this module is tested against.  Proof:
write ``A = D^-1 f``; the Ito--Stratonovich conversion of (2) gives
``E[A^T f] + sum_ij D_ij d_j A_i = E[f^T D^-1 f] + E[div f]`` for constant ``D``.  For (1),
``E_rho[v^T grad log rho] = int J_ss^T grad log rho = -int log(rho) div J_ss = 0`` by
stationarity, so ``E[v^T D^-1 v] = E[v^T D^-1 f] = E[f^T D^-1 f] - E[f^T grad log rho]``, and
``int rho f^T grad log rho = int f^T grad rho = -int rho div f``.  Both equal
``E[f^T D^-1 f] + E[div f]``.  QED, and :func:`entropy_production_path` versus
:func:`entropy_production_score` on the same system is the numerical test of it.

References
----------
* Lebowitz & Spohn, *J. Stat. Phys.* **95**, 333 (1999) -- the path-measure entropy
  production functional; eq. (2) above.
* Seifert, *Rep. Prog. Phys.* **75**, 126001 (2012) -- stochastic thermodynamics review;
  eq. (1) above, and the ``k_B``-per-unit-time units used throughout this module.
* Gardiner, *Handbook of Stochastic Methods*, §5.3.5 / Risken, *The Fokker--Planck Equation*
  §6.4 -- potential conditions: detailed balance <=> ``D^-1 f`` is a gradient field.
* Frishman & Ronceray, *Phys. Rev. X* **10**, 021009 (2020) -- inferring entropy production
  from trajectories; the source of the mandatory midpoint (Stratonovich) discretisation and
  of the warning that the left-point rule does not converge to (2).
* Kubo, *Rep. Prog. Phys.* **29**, 255 (1966) -- fluctuation--dissipation theorem, the
  ``g g^T = 2 k_B T gamma^-1`` relation used by :func:`fdt_residual`.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Literal

import torch
from torch import Tensor

from mpinde.core.protocols import MetricResult

__all__ = [
    "DriftFn",
    "detailed_balance_residual",
    "effective_temperature",
    "entropy_production_path",
    "entropy_production_score",
    "fdt_residual",
]

#: An **autonomous** vector field ``z -> f(z)``, ``(B, D) -> (B, D)``.  Stationary entropy
#: production is only defined for autonomous dynamics, so the ``t`` argument of
#: ``BaseSystem.drift`` is bound by the caller (``lambda z: system.drift(t0, z)``) rather
#: than accepted and silently ignored here.
DriftFn = Callable[[Tensor], Tensor]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _mc(per_sample: Tensor) -> MetricResult:
    """Sample mean of independent draws with its standard error (§8.5).

    ``mc_stderr = s / sqrt(N)`` with ``s`` the unbiased sample standard deviation.  This is
    only the honest error bar if the entries of ``per_sample`` are **independent**; states
    taken from one trajectory at sub-correlation-time spacing are not, and would make the
    reported error arbitrarily optimistic.  Each caller documents what its samples are.
    """
    if per_sample.ndim != 1:
        raise ValueError(f"expected a 1-D vector of per-sample values, got {tuple(per_sample.shape)}")  # noqa: E501
    n = per_sample.numel()
    if n < 2:
        raise ValueError(f"need >= 2 samples for a Monte-Carlo standard error, got {n}")
    x = per_sample.detach().to(torch.float64)
    return MetricResult(
        value=float(x.mean()),
        mc_stderr=float(x.std(unbiased=True) / math.sqrt(n)),
        n_samples=n,
    )


def _as_matrix(value: Tensor | float, dim: int, ref: Tensor) -> Tensor:
    """Broadcast a scalar / diagonal / full specification to a ``(D, D)`` matrix on ``ref``.

    Accepts ``float`` or 0-d (isotropic ``c I``), ``(D,)`` (diagonal) and ``(D, D)`` (full).
    A ``(B, D, D)`` batch is rejected on purpose: state-dependent ``D`` is out of scope (see
    the module docstring), and silently averaging it would produce a plausible wrong number.
    """
    t = torch.as_tensor(value, dtype=ref.dtype, device=ref.device)
    if t.ndim == 0:
        return t * torch.eye(dim, dtype=ref.dtype, device=ref.device)
    if t.ndim == 1:
        if t.numel() != dim:
            raise ValueError(f"diagonal spec has {t.numel()} entries, state_dim is {dim}")
        return torch.diag(t)
    if t.ndim == 2:
        if t.shape != (dim, dim):
            raise ValueError(f"matrix spec has shape {tuple(t.shape)}, expected {(dim, dim)}")
        return t
    raise ValueError(
        f"expected a scalar, a (D,) diagonal or a (D, D) matrix, got shape {tuple(t.shape)}; "
        "a per-sample (B, D, D) diffusion is not supported (constant D only)"
    )


def _solve(mat: Tensor, rhs: Tensor) -> Tensor:
    """``mat^-1 @ rhs`` applied to the last axis of ``rhs`` ``(..., D)``.

    ``linalg.solve`` rather than an explicit inverse: for the near-degenerate ``D`` that a
    collapsing ``g_phi`` produces (§4 F2) the inverse loses accuracy long before the solve
    does, and the whole point of this metric is to stay meaningful in that regime.
    """
    return torch.linalg.solve(mat, rhs.unsqueeze(-1)).squeeze(-1)


def _batch_jacobian(fn: DriftFn, z: Tensor) -> Tensor:
    """``out[b, i, j] = d fn(z)_i / d z_j`` at ``z[b]``;  ``(B, D) -> (B, D, D)``.

    One backward pass per output component (``D`` passes, exact, no ``functorch``
    transformability requirement, so it works on any autograd-capable field including a
    solver-wrapped one).  This is only valid because a vector field is **pointwise in the
    batch**: ``fn(z)[b]`` depends on ``z[b]`` alone, so ``grad(sum_b f_i(z_b))`` collects the
    ``b``-th Jacobian row at ``z[b]`` with no cross terms.  Every system and every net in
    this repository satisfies that; a batch-coupled field (batch-norm, an attention field)
    would silently return row sums instead.
    """
    with torch.enable_grad():  # explicit: metrics are routinely called inside torch.no_grad()
        zg = z.detach().clone().requires_grad_(True)
        f = fn(zg)
        if f.shape != zg.shape:
            raise ValueError(f"drift returned {tuple(f.shape)} for input {tuple(zg.shape)}")
        dim = f.shape[-1]
        rows = [
            torch.autograd.grad(f[:, i].sum(), zg, retain_graph=i < dim - 1)[0]
            for i in range(dim)
        ]
    return torch.stack(rows, dim=1).detach()


# ---------------------------------------------------------------------------
# entropy production -- family 1: plug-in / Fokker--Planck
# ---------------------------------------------------------------------------


def entropy_production_score(
    drift: DriftFn,
    score: DriftFn,
    samples: Tensor,
    diffusion_matrix: Tensor | float,
) -> MetricResult:
    r"""Stationary entropy production rate from ``(f, D, grad log rho_inf)``.

    Implements, as a Monte-Carlo average over ``z_n ~ rho_inf``,

    .. math::
        e_p \;=\; \mathbb{E}_{\rho_\infty}\!\left[ v^\top D^{-1} v \right],
        \qquad v(z) \;=\; f(z) \;-\; D \,\nabla \log \rho_\infty(z),

    the current velocity form of Seifert (2012) eq. 20.  Units: ``k_B`` per unit time.
    ``e_p >= 0`` always, and ``e_p = 0`` **iff** the stationary probability current
    ``J = f rho - D grad rho`` vanishes identically, i.e. iff detailed balance holds.  For a
    gradient system ``f = -grad V`` with ``D = (sigma^2/2) I`` and
    ``rho_inf ∝ exp(-2V/sigma^2)`` the two terms of ``v`` cancel *identically* (not
    statistically), so the exact answer is ``0`` pointwise -- this metric's Tier-1 target.

    Args:
        drift: autonomous ``f``; ``(N, D) -> (N, D)``.  For a learned model pass the model
            drift; the metric is then measuring *its* entropy production, which is the point.
        score: ``grad log rho_inf``; ``(N, D) -> (N, D)``.  **Whose** stationary density this
            is decides what the number means: the *system's* exact score (Tier 1, available in
            closed form) measures how far the learned drift is from being reversible with
            respect to the true invariant measure -- the physically meaningful statement.
            Passing the model's own score measures self-consistency only (§9 circularity).
        samples: ``(N, D)`` draws from ``rho_inf``.  Must be independent for ``mc_stderr`` to
            be honest -- one snapshot per independent path, or exact i.i.d. draws where the
            density is known; consecutive states of a single trajectory are not.
        diffusion_matrix: constant ``D = 1/2 g g^T``; scalar, ``(D,)`` diagonal or ``(D, D)``.

    Returns:
        ``MetricResult`` with ``n_samples = N`` and ``mc_stderr`` the standard error of the
        sample mean.  No discretisation bias: nothing is integrated.
    """
    if samples.ndim != 2:
        raise ValueError(f"samples must be (N, D), got {tuple(samples.shape)}")
    dim = samples.shape[-1]
    d_mat = _as_matrix(diffusion_matrix, dim, samples)
    with torch.no_grad():
        z = samples.detach()
        v = drift(z) - score(z) @ d_mat.T  # D grad log rho, batched;  D is symmetric
        return _mc((v * _solve(d_mat, v)).sum(-1))


# ---------------------------------------------------------------------------
# entropy production -- family 2: trajectory / time reversal
# ---------------------------------------------------------------------------


def entropy_production_path(
    paths: Tensor,
    drift: DriftFn,
    dt: float,
    diffusion_matrix: Tensor | float,
    *,
    rule: Literal["midpoint", "left"] = "midpoint",
) -> MetricResult:
    r"""Stationary entropy production rate from trajectories alone -- no density required.

    Implements the Lebowitz--Spohn / Seifert steady-state medium entropy rate

    .. math::
        e_p \;=\; \lim_{T\to\infty} \frac{1}{T}\,
        \mathbb{E}\!\left[ \int_0^T \! dz_t \circ D^{-1} f(z_t) \right]
        \;\approx\; \frac{1}{(K-1)\,\Delta t} \sum_{k} (z_{k+1}-z_k)^\top D^{-1}
        f\!\left(\tfrac{z_k + z_{k+1}}{2}\right),

    one time-average per path, then averaged over paths.  Units: ``k_B`` per unit time.
    In the steady state the *system* entropy change ``log rho(z_0) - log rho(z_T)`` has zero
    mean, which is why the medium term alone gives the total rate and why no ``rho`` appears.

    **Convention note -- the midpoint rule is not optional.**  ``\circ`` is a *Stratonovich*
    integral.  The naive left-point (Ito) sum converges to ``E[f^T D^-1 f]``, missing the
    ``E[div f]`` term of the identity in the module docstring: on an equilibrium gradient
    system, where the true answer is ``0``, the left-point rule returns
    ``E[||grad V||^2] * 2/sigma^2 > 0`` -- a large, confident, entirely spurious entropy
    production.  ``rule="left"`` exists **only** so that error can be quantified and reported,
    never as a modelling choice.

    **Discretisation bias (§4 F3).**  Even with the midpoint rule the estimator is biased at
    ``O(\Delta t)`` in the *observation* interval, and the bias does not vanish by averaging
    over more paths.  Report a ``\Delta t`` refinement, not a single number: the honest test
    is that the estimate moves toward the target as ``\Delta t`` halves.

    **Variance.**  The martingale part of the integral contributes variance
    ``\approx 2 E[f^T D^-1 f] / T`` per path, *independently of how small ``e_p`` is*.  Near
    equilibrium this is a small difference of large numbers, so the near-zero case needs
    either many paths or long paths, and ``mc_stderr`` must always be read alongside the
    value.  This is the estimator's characteristic blind spot and the reason the module ships
    a second family.

    Args:
        paths: ``(T, B, D)`` observed states (Convention 1), already **stationary** -- burn-in
            must be discarded by the caller, or start from ``rho_inf``.  Not the solver grid:
            whatever spacing is passed is the spacing the ``O(dt)`` bias refers to.
        drift: autonomous ``f``; ``(N, D) -> (N, D)``.
        dt: spacing between consecutive entries of ``paths`` (``dt_obs``, not ``cfg.dt``).
        diffusion_matrix: constant ``D = 1/2 g g^T``; scalar, ``(D,)`` diagonal or ``(D, D)``.
        rule: ``"midpoint"`` (Stratonovich, correct) or ``"left"`` (Ito, wrong -- diagnostic).

    Returns:
        ``MetricResult`` with ``n_samples = B``: the independent units are the **paths**, not
        the ``B*(T-1)`` increments, because states within one path are strongly correlated and
        counting increments would understate the error by orders of magnitude.
    """
    if paths.ndim != 3:
        raise ValueError(f"paths must be (T, B, D) [Convention 1], got {tuple(paths.shape)}")
    n_t, _, dim = paths.shape
    if n_t < 2:
        raise ValueError(f"need >= 2 time points, got T={n_t}")
    if dt <= 0:
        raise ValueError(f"dt must be > 0, got {dt}")
    d_mat = _as_matrix(diffusion_matrix, dim, paths)
    with torch.no_grad():
        z = paths.detach()
        dz = z[1:] - z[:-1]
        z_eval = 0.5 * (z[1:] + z[:-1]) if rule == "midpoint" else z[:-1]
        f = drift(z_eval.reshape(-1, dim)).reshape(dz.shape)
        # sum over the time axis -> one entropy production rate per path
        per_path = (dz * _solve(d_mat, f)).sum(-1).sum(0) / ((n_t - 1) * dt)
        return _mc(per_path)


# ---------------------------------------------------------------------------
# detailed balance, density-free
# ---------------------------------------------------------------------------


def detailed_balance_residual(
    drift: DriftFn,
    samples: Tensor,
    diffusion_matrix: Tensor | float | None = None,
) -> MetricResult:
    r"""Density-free detailed-balance residual: antisymmetry of the Jacobian of ``D^-1 f``.

    For ``dz = f dt + g dW`` with **constant** ``D = 1/2 g g^T`` on a simply connected domain,
    the potential conditions (Gardiner §5.3.5, Risken §6.4) say

        detailed balance  <=>  ``A(z) := D^{-1} f(z)`` is a gradient field
                          <=>  ``\partial A`` is symmetric everywhere
                          <=>  ``\nabla \times A = 0``  (in 2-D, the single scalar curl).

    This metric reports the root-mean-square antisymmetry under the sampling measure,

    .. math::
        R_{\mathrm{db}} \;=\;
        \sqrt{\; \mathbb{E}\!\left[ \tfrac12 \left\| \partial A - (\partial A)^\top
        \right\|_F^2 \right] } ,

    which in 2-D is exactly ``rms(curl A)``.  **No density estimate is involved** -- that is
    the point: it is the one member of this module that cannot be corrupted by a bad
    ``rho_inf``, so it isolates "is the drift a gradient field" from "is the invariant measure
    right".  It is a *detector*, not a rate: units are ``1/time`` (or ``1/(length^2)`` when
    ``D^-1`` is applied), it does not equal the entropy production, and only its zero is
    absolute.  Comparisons across models are meaningful only at fixed system and fixed ``D``.

    Args:
        drift: autonomous ``f``; ``(N, D) -> (N, D)``.  Must be autograd-differentiable.
        samples: ``(N, D)`` points at which to test, independent for an honest ``mc_stderr``.
            Draw them from ``rho_inf`` (or the model's own occupation measure): a curl far out
            in the tail is thermodynamically irrelevant and would dominate an unweighted grid.
        diffusion_matrix: constant ``D = 1/2 g g^T``.  ``None`` (default) tests ``f`` itself,
            which is the correct condition whenever ``D`` is isotropic (``D = c I`` commutes
            out and only rescales the curl) and is what makes the number comparable in
            ``1/time`` units.  Pass ``D`` explicitly for anisotropic constant noise, where
            testing ``f`` alone is simply the wrong condition.

    Returns:
        ``MetricResult``; ``mc_stderr`` propagates the standard error of the *mean square*
        through the square root by the delta method, ``se(sqrt(m)) = se(m) / (2 sqrt(m))``.
        That approximation degrades exactly where it matters least and most: at a true zero
        the sample mean square is float-noise-limited (``~1e-14`` in float64) and both the
        value and its error bar are meaningless in absolute terms -- read them as "consistent
        with zero at the precision of the arithmetic", and treat any value that is not orders
        of magnitude above ``mc_stderr`` as a null result (§8.5).
    """
    if samples.ndim != 2:
        raise ValueError(f"samples must be (N, D), got {tuple(samples.shape)}")
    dim = samples.shape[-1]
    jac = _batch_jacobian(drift, samples)  # (N, D, D)
    if diffusion_matrix is not None:
        jac = torch.linalg.solve(_as_matrix(diffusion_matrix, dim, samples), jac)
    asym = jac - jac.transpose(-1, -2)
    per_sample = 0.5 * (asym**2).sum((-1, -2))  # = curl^2 in 2-D
    ms = _mc(per_sample)
    value = math.sqrt(max(ms.value, 0.0))
    stderr = ms.mc_stderr / (2.0 * value) if value > 0.0 else 0.0
    return MetricResult(value=value, mc_stderr=stderr, n_samples=ms.n_samples)


# ---------------------------------------------------------------------------
# fluctuation--dissipation / Einstein relation
# ---------------------------------------------------------------------------


def _covariance(g: Tensor) -> Tensor:
    """``g -> g g^T``;  accepts ``(B, D)`` diagonal factors or ``(B, D, M)`` general ones.

    Only ``g g^T`` is identifiable from data: ``g`` and ``g Q`` for orthogonal ``Q`` generate
    the same law (see ``core.nets.CholeskyDiffusion``).  Every function below therefore
    compares covariances and never factors entrywise -- an entrywise comparison of ``g`` would
    report a large error for a perfectly correct model.
    """
    if g.ndim == 2:
        return torch.diag_embed(g**2)
    if g.ndim == 3:
        return g @ g.transpose(-1, -2)
    raise ValueError(f"g must be (B, D) diagonal or (B, D, M), got {tuple(g.shape)}")


def fdt_residual(
    g: Tensor,
    *,
    gamma: Tensor | float,
    temperature: float,
    k_b: float = 1.0,
) -> MetricResult:
    r"""Relative violation of the Einstein / fluctuation--dissipation relation (§3, §6 axis 5).

    Overdamped Langevin at temperature ``T`` with friction ``gamma`` fixes the diffusion
    outright (Kubo 1966):

    .. math::
        g g^\top \;=\; 2 k_B T \gamma^{-1} \;=:\; M ,
        \qquad
        R_{\mathrm{fdt}} \;=\; \mathbb{E}_z\!\left[
        \frac{\| g_\phi(z) g_\phi(z)^\top - M \|_F}{\|M\|_F} \right].

    Dimensionless, ``0`` iff the learned diffusion satisfies FDT, ``1`` if it collapses to
    zero -- which pins the scale usefully: a variance-collapsed model (§4 F2) scores exactly
    ``1``, not "large".  This is the residual the drift-diffusion coupling anchor targets
    (registered programme): in an ODE the physics can only constrain the vector field,
    whereas here the *temperature alone* fixes the entire noise channel, a constraint with
    no deterministic analogue.

    Note this is a **per-state** check.  The FDT target is state-independent, so a
    state-dependent ``g_phi`` cannot satisfy it anywhere except by being constant; averaging
    the residual (rather than comparing averages) keeps that visible instead of letting
    positive and negative deviations cancel.

    Args:
        g: ``(B, D)`` diagonal factors or ``(B, D, M)`` general factors -- the raw output of a
            ``core.nets.DiffusionHead``, *not* a covariance.
        gamma: friction; scalar, ``(D,)`` diagonal or ``(D, D)``.  Must be invertible.
        temperature: ``T`` in the same units as ``k_b``.
        k_b: Boltzmann constant.  ``1.0`` by default because every testbed here is in reduced
            units; pass the physical value only if the data is in physical units.

    Returns:
        ``MetricResult`` over ``n_samples = B`` evaluation states; independent iff ``g`` was
        evaluated at independent states.
    """
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    cov = _covariance(g)
    target = 2.0 * k_b * temperature * torch.linalg.inv(_as_matrix(gamma, cov.shape[-1], cov))
    with torch.no_grad():
        num = torch.linalg.matrix_norm(cov.detach() - target)
        return _mc(num / torch.linalg.matrix_norm(target))


def effective_temperature(
    g: Tensor,
    *,
    gamma: Tensor | float,
    k_b: float = 1.0,
) -> MetricResult:
    r"""Temperature implied by a learned diffusion through FDT -- the interpretable companion.

    Least-squares scalar ``T`` in ``g g^\top \approx 2 k_B T \gamma^{-1}``, per state:

    .. math::
        \hat T(z) \;=\; \frac{\langle g_\phi g_\phi^\top,\, \gamma^{-1}\rangle_F}
                             {2 k_B \, \|\gamma^{-1}\|_F^2} .

    Exact when FDT holds.  Reported alongside :func:`fdt_residual` because a residual of
    ``0.4`` says only "wrong"; ``\hat T = 0.6 T`` says *how* -- and a systematically low
    ``\hat T`` with a *low* residual spread is the signature of a model that learned a
    self-consistent but colder world (§4 F2 partial variance collapse), which a relative
    residual alone cannot distinguish from unstructured error.

    Args:
        g: ``(B, D)`` or ``(B, D, M)`` diffusion factors (see :func:`fdt_residual`).
        gamma: friction; scalar, ``(D,)`` diagonal or ``(D, D)``.
        k_b: Boltzmann constant; ``1.0`` in reduced units.

    Returns:
        ``MetricResult`` carrying ``\hat T`` averaged over the ``B`` evaluation states.
    """
    cov = _covariance(g)
    inv_gamma = torch.linalg.inv(_as_matrix(gamma, cov.shape[-1], cov))
    with torch.no_grad():
        num = (cov.detach() * inv_gamma).sum((-1, -2))
        return _mc(num / (2.0 * k_b * (inv_gamma**2).sum()))
