r"""Multiple-shooting continuity terms: the naive port as a control, and the LNA repair.

Spec section: §4 F2 (variance collapse through the continuity penalty), §2 Gate 2,
approach family C routes C1 (:class:`LNAContinuity`) and C5 (:class:`PointwiseContinuity`,
registered a priori as the failure mode).

The remaining stochastic forms (distributional continuity via W2/MMD between segment-end
ensembles, diffusion-bridge / pinned formulations, seeded-CRN pathwise matching) are
registered but not implemented; these two are what they would be measured against.

===============================================================================
THE MECHANISM, IN ONE LINE.
===============================================================================

``PointwiseContinuity`` is a **proper** score for the mean and an **improper** one for the
covariance: ``E||zhat - y||^2 = ||dm||^2 + tr P + tr Cov(y)`` has ``d/d(tr P) = +1``
*uniformly*, at every ``P``, so the pressure toward ``g_phi -> g_min`` is constant and
independent of the noise level.  There is no ``P > 0`` at which that gradient vanishes.
That is §4 F2.

The LNA term is the Gaussian **log score**, which is strictly proper for both: its unique
minimiser is the true mean *and* the true covariance (``dE/dG = 1/2 (G^-1 - G^-1 S G^-1)``,
vanishing iff ``G = S``), and its minimum value is the differential entropy.  The asymmetry
that does the work is that ``tr(P^-1 S)`` is a barrier diverging like ``1/P`` while
``log det P`` rewards shrinkage only like ``log P``.  ``1/p`` beats ``log p``.

References for :class:`LNAContinuity`, read before it was written:
Zimmer & Sahle, *Deterministic inference for stochastic systems using multiple shooting and
a linear noise approximation for the transition probabilities*, IET Syst. Biol. (PMC8687418)
-- the method itself, validated against reversible-jump MCMC at ordinary-least-squares
multiple-shooting cost; Zimmer, *Experimental design ... interval-wise linear noise
approximation and state estimation*, PLOS One 11(8):e0159902; arXiv:1507.00975 (the
multiple-shooting local-linearisation variant).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping

import torch
import torch.nn.functional as F  # noqa: N812  (torch's own conventional alias)
from torch import Tensor

from mpinde.sde.losses.data_ import gaussian_nll, transition_covariance

__all__ = [
    "LNABoundaryContinuity",
    "LNAContinuity",
    "PointwiseContinuity",
    "lna_moments",
]


class PointwiseContinuity:
    """``L_cont = mean_k ||zhat_{k-1}(end) - z_true(t_k)||^2`` -- the published ODE term (§2).

    ==================================================================
    THIS CLASS IS THE §4 F2 FAILURE MODE IN CODE FORM.  Not a default.
    ==================================================================

    Deterministically this is exactly right: the segment end is a point, truth is a point,
    and penalising their distance stitches the shooting segments together.  Stochastically
    the segment end is a **distribution** -- ``zhat_{k-1}(end)`` given the segment's initial
    condition is spread with covariance ``~ int g g^T dt`` -- and the target ``z_true(t_k)``
    is one draw from (approximately) that distribution.  The expected penalty therefore
    decomposes into a mean-mismatch part *plus* the variance of the model's own segment end,

        E||zhat - z_true||^2 = ||E zhat - E z_true||^2 + tr Cov(zhat) + tr Cov(z_true),

    and only the last term is beyond the model's reach.  Minimising over ``phi`` drives
    ``tr Cov(zhat) -> 0``, i.e. ``g_phi -> 0``: a bias term with no noise level at which it
    is satisfied.  F2 flags this as the most likely single point of failure of the whole
    method, precisely because ``L_cont`` is the ingredient the method is named after.

    It is kept for two jobs, both of which need the *naive* version and not a fixed one:

    1. the ``sigma -> 0`` anchor (§2 Gate 2) -- at zero noise the segment end is a point
       again and this term must coincide with the ODE stack's, term for term;
    2. the negative control the distributional continuity terms are compared against.
       Reporting "our continuity term does not collapse ``g_phi``" is only a claim if the
       one that does collapse it was run under the same conditions.

    **Whenever this loss is active, ``MPINeuralSDE.g_phi_norm()`` must be logged per
    epoch** and checked against the collapse floor ``DiffusionHead.collapse_floor``
    (``sqrt(min(D, M)) * g_min``).

    Implementation note: the published ODE loss averages a per-interface ``mse_loss`` over
    the interfaces; with equal-shaped interfaces that is identical to one ``mse_loss`` over
    the stacked tensor, so this is the same number, computed once.

    Weighting: single-term loss, so ``__call__`` and :meth:`terms` agree; the composite
    objective applies ``lambda_cont`` from :class:`~mpinde.core.config.SDEConfig`.
    """

    name = "cont_pointwise"

    def __init__(self) -> None:
        self._last: Tensor | None = None

    def __call__(self, seg_end: Tensor, z_true: Tensor) -> Tensor:
        """Args.

        seg_end: ``(K-1, B, D)`` -- the predicted terminal state of each segment that has a
            successor, stacked over interfaces.
        z_true: ``(K-1, B, D)`` -- the **true** state at the corresponding interface time.
            Against truth, not against the next segment's detached initial condition: the
            published ODE definition (§2) is explicit about this, and the detached-IC
            variant supplies no gradient toward the data at all.

        Returns a 0-d tensor.
        """
        if seg_end.shape != z_true.shape:
            raise ValueError(
                f"shape mismatch: seg_end {tuple(seg_end.shape)} vs z_true {tuple(z_true.shape)}"
            )
        loss = F.mse_loss(seg_end, z_true)
        self._last = loss
        return loss

    def terms(self) -> Mapping[str, Tensor]:
        if self._last is None:
            raise RuntimeError("terms() called before __call__")
        return {"cont": self._last}


def _batch_jacobian(
    drift: Callable[[Tensor, Tensor], Tensor], t: Tensor, z: Tensor
) -> Tensor:
    """``df/dz`` at each row of ``z``; ``(B, D) -> (B, D, D)``, differentiable in the params.

    ``vmap(jacrev(.))`` rather than a loop: ``D`` backward passes for the whole batch, which
    is what makes the LNA's ``(D + 1)`` drift evaluations per step a constant factor and not
    a ``B``-fold one.
    """
    return torch.func.vmap(
        torch.func.jacrev(lambda row: drift(t, row.unsqueeze(0)).squeeze(0))
    )(z)


def lna_moments(
    drift: Callable[[Tensor, Tensor], Tensor],
    diffusion: Callable[[Tensor, Tensor], Tensor],
    z0: Tensor,
    span: float,
    dt: float,
) -> tuple[Tensor, Tensor]:
    r"""Linear-noise-approximation moments of ``z(t_k + span)`` started at ``z0``.

    Propagates the model's first two moments **deterministically** -- no Brownian increments
    are drawn, hence no gradient variance from this term at all (§4 F6):

    .. math::

        \dot m = f_\theta(t, m),\quad m(0) = z_0; \qquad
        \dot P = J P + P J^\top + G,\quad P(0) = 0,

    with ``J = df_theta/dz`` at ``m(t)`` and ``G = g_phi g_phi^T`` at ``m(t)``.

    ``P(0) = 0`` is the correct initial condition **because the shooting start is detached**
    (``sde/train.py::_mic_rollout`` starts each segment from ``gt[lo].detach()``): the
    interfaces are independent, so ``P`` must not be carried forward across them.  Carrying
    ``P_{k-1}`` in would make ``P`` grow monotonically along the trajectory and invent a
    variance the model never produced.

    Discretisation, fixed step ``h = span/n``: the **PSD-preserving** EKF prediction step

    .. math:: \Phi_n = I + J_n h,\qquad P_{n+1} = \Phi_n P_n \Phi_n^\top + G_n h,

    not the naive Euler ``P + (JP + PJ^T + G)h``.  Honest trade, measured on
    ``OU.reversible()`` (``lambda(sym A) = {-2.207, -0.793}``, naive stability bound
    ``h < 2/|lambda_max| = 0.906``): the naive form is ~1.7x more accurate at equal ``h``
    over a transient, and loses positive-definiteness above the bound -- ``lambda_min(P) =
    -39.0`` at ``h = 0.9``, after which ``torch.linalg.cholesky`` raises *mid-epoch*.  A
    **learned** ``J`` can cross that bound with no warning.  One extra ``D x D`` matmul buys
    an object that is unconditionally a covariance.  Both forms are ``O(h)``; the measured
    ladder is in the test module.

    **Exact for a linear drift AND a state-independent diffusion.**  ``Q(Delta) = P_inf -
    e^{A Delta} P_inf e^{A^T Delta}`` solves the same Lyapunov ODE, so on Tier-0 OU the LNA
    transition density *is* the exact transition density (measured: 0.0 ULP against
    ``OrnsteinUhlenbeck.transition_log_density``).  **Tier 0 therefore certifies the algebra
    and nothing about the approximation** -- only Tiers 1-3 test that.  A state-dependent
    ``g`` leaves a residual ``(Delta/4) G : grad^2 G`` even when the drift is linear; see
    :class:`~mpinde.sde.losses.data_.LocalLinearizationNLL`.

    **Approximations, stated so nobody over-trusts them.**  (i) ``m`` is the *macroscopic*
    path ``m' = f(m)``, which omits the ``O(sigma^2)`` correction ``1/2 tr(G grad^2 f)``, so
    ``m != E[z]`` for a nonlinear ``f`` -- measured 41 MC-sigma off at ``span = 0.1`` and 305
    at ``span = 2.5`` on §5 Tier 1.  A test asserting ``m_LNA == E[z]`` will pass on Tier 0
    and fail on every real system.  (ii) the segment-end law is taken Gaussian.  Both are
    benign at short ``span`` and badly wrong at the ``CoreConfig`` default -- see
    :class:`LNAContinuity`.

    Args:
        drift: ``f_theta``, ``(t, z) -> (B, D)``.  **The model's drift, never ``f_phys``**:
            taking ``J`` from the physics prior makes ``L_cont`` depend on the anchor, which
            is a §9 circularity leak and silently makes the ``B-0`` no-anchor ablation not an
            ablation.
        diffusion: ``g_phi``, ``(t, z) -> (B, D)`` or ``(B, D, M)``.
        z0: ``(..., D)`` segment starts.
        span: interval length ``L``.
        dt: fixed propagation step; ``n = ceil(span/dt)`` steps of ``h = span/n`` are taken,
            so the interval is always covered exactly.

    Returns:
        ``(m, P)`` with ``m`` shaped like ``z0`` and ``P`` ``(..., D, D)``.
    """
    if not span > 0.0:
        raise ValueError(f"span must be > 0, got {span}")
    if not dt > 0.0:
        raise ValueError(f"dt must be > 0, got {dt}")
    d = z0.shape[-1]
    flat = z0.reshape(-1, d)
    n_steps = max(1, math.ceil(span / dt - 1e-12))
    h = span / n_steps
    t0 = torch.zeros((), dtype=flat.dtype, device=flat.device)
    eye = torch.eye(d, dtype=flat.dtype, device=flat.device)

    m = flat
    p = flat.new_zeros(flat.shape[0], d, d)
    for _ in range(n_steps):
        jac = _batch_jacobian(drift, t0, m)
        cov_rate = transition_covariance(diffusion(t0, m), 1.0)
        phi = eye + jac * h
        p = phi @ p @ phi.transpose(-1, -2) + cov_rate * h
        m = m + drift(t0, m) * h
    return m.reshape(z0.shape), p.reshape(*z0.shape[:-1], d, d)


class LNAContinuity:
    r"""``L_cont = mean [-log N(y; m(t_{k+1}), P(t_{k+1}))]`` -- approach family C route C1.

    The established multiple-shooting-for-stochastic-systems (MSS) continuity term: propagate
    the model's first two moments over the interval with :func:`lna_moments` and score the
    observed next state under the resulting Gaussian.  Same Cholesky machinery, same
    per-transition reduction and the same weighting contract as
    :class:`~mpinde.sde.losses.data_.EulerMaruyamaNLL` -- they are one score with different
    ``(m, P)``, so a run mixing them is not silently re-weighting its own objective.

    ===========================================================================
    WHY THIS DOES NOT COLLAPSE ``g_phi`` -- and what it does instead.
    ===========================================================================

    See the module docstring for the mechanism.  Measured on 400,000 true segment ends from
    ``OU.reversible()`` at ``L = 0.5`` with a model ``g = s Sigma`` (so ``P(s) = s^2 P_1``
    exactly, the Lyapunov recursion being linear in ``G`` from ``P(0) = 0``):

    ====  ==========================  =========================
    ``s``  LNA ``E[-log N]``           pointwise ``E||.||^2``
    ====  ==========================  =========================
    0.05  392.664 +/- 0.632           0.136929 +/- 2.24e-4
    0.50  1.72820 +/- 6.3e-3          0.170836 +/- 2.80e-4
    0.90  0.141540 +/- 1.9e-3         0.247338 +/- 4.05e-4
    1.00  **0.117965 +/- 1.6e-3**     0.273379 +/- 4.47e-4
    1.10  0.135233 +/- 1.3e-3         0.302414 +/- 4.95e-4
    2.00  0.755128 +/- 4.0e-4         0.684661 +/- 1.12e-3
    ====  ==========================  =========================

    The LNA argmin is at ``s = 1`` and its value is the differential entropy of
    ``N(m*, P*)``, 0.119123 derived against 0.117965 +/- 0.00158 measured (z = -0.73).  The
    pointwise column is strictly increasing with derived slope ``2 s tr P* = 0.273425``: its
    argmin is the ``g_min`` floor.  **That contrast, on identical data, is the only thing
    that turns "our continuity term does not collapse ``g_phi``" from an assertion into a
    claim** -- which is why C5 stays in the grid.

    ===========================================================================
    THE HAZARD THE PILOT MUST NOT WALK INTO -- VALIDITY VS SEGMENT LENGTH.
    ===========================================================================

    The MSS literature applies the LNA on intervals **short compared with the observation
    horizon**.  ``CoreConfig`` has ``t0 = 0``, ``t1 = 10``, ``mic_num_segments = 4``, i.e. a
    segment length ``L = 2.5``, which violates that by a factor of ~25.  Measured LNA
    accuracy at that ``L`` (200,000 EM paths at ``h = 1e-3``, ``z0 = (0.6, 0.3)``), and the
    induced bias of the recovered diffusion scale ``s*`` (population argmin, closed form
    ``s*^2 = tr(P_LNA(1)^-1 S*)/D``):

    ============================  ======  ==========================  ==============
    system                        ``L``   ``||P_LNA - P_MC||/||P||``  ``s*`` bias
    ============================  ======  ==========================  ==============
    OU reversible (LNA exact)     any     0                           <= 0.14%
    DoubleWell2D (Tier 1)         0.10    0.0365                      **+3.87%**
    DoubleWell2D (Tier 1)         0.25    --                          +20.38%
    DoubleWell2D (Tier 1)         2.50    0.8686                      **+217.76%**
    DoubleWellMultiplicative      0.10    0.0502                      **+1.23%**
    DoubleWellMultiplicative      2.50    0.7989                      **+161.04%**
    ============================  ======  ==========================  ==============

    **Reading.**  At the config default the term does *not* collapse ``g_phi`` -- it
    **inflates** it threefold, because the LNA covariance under-predicts the true segment-end
    spread and ``g`` is the only knob that can close the gap.  The direction is the opposite
    of F2, which is the good news; reporting that ``sigma`` as noise recovery would not be.

    Two admissible fixes, and which one is wired up:

    1. **Shorten the segments.**  ``L <= 0.25`` holds the bias to <= +21%, ``L <= 0.1`` to
       <= +4%.  Constraint to record before a grid is built: ``CoreConfig.n_segments_ok``
       needs ``(n_obs - 1) % K == 0`` with ``n_obs - 1 = 100``, so the only legal choices are
       ``K in {50, 100}`` (``L = 0.2 / 0.1``).  **``K = 40`` is illegal** and fails the config
       check.
    2. **Interval-wise LNA -- what Zimmer & Sahle actually do.**  Re-anchor ``m`` and ``P`` at
       every *observation* and sum the log densities over the ``dt_obs`` intervals; the
       shooting boundary is then one more observation.  ``L = dt_obs = 0.1`` gives the +4% /
       +1% rows above with ``K`` unchanged.

    **This class implements both with one code path** -- the caller chooses by what it passes
    as ``z_obs``/``lag``.  ``continuity_loss="lna"`` selects (2), the literature's own design,
    and is this class used directly; ``continuity_loss="lna_boundary"`` selects the segment-
    boundary form and is :class:`LNABoundaryContinuity`, which is this class with the
    subsampling folded in.  Both are registered levels of family C, because they differ in
    something the grid varies: under (2) ``L_cont`` does **not** depend on
    ``mic_num_segments`` at all, so the MIC axis is inert under it, and under the boundary
    form it is live.  Fix (1) is available inside the boundary form as ``K in {50, 100}``,
    and ``K = 4`` is kept as the documented positive control for the failure mode.

    ===========================================================================
    TWO THINGS THIS TERM MUST NOT BE USED FOR.
    ===========================================================================

    * **Not in the Gate-2 ``sigma -> 0`` comparison.**  ``L_cont^LNA -> +inf`` as ``g -> 0``
      by construction -- that *is* the mechanism, so it cannot be engineered away (measured
      NLL 1.15 / -3.17 / 20.93 / 2887.3 at g-scale 1 / 0.1 / 0.01 / 1e-3).  Gate 2 keeps
      ``continuity_loss="pointwise"``, which is finite in the limit and coincides with the ODE
      stack's term.
    * **Not compared across ``g_min`` settings.**  The value is not comparable between them;
      pin ``g_min`` in any ledger row quoting it.

    ``lambda_cont = 1.0`` carries no information for this term: it is a nats-valued log
    density, unbounded above, frequently negative, and shifts by ``D log c`` under a state
    rescaling that multiplies ``L_phys`` by ``c^2`` (§4 F7 / X4).

    Args:
        dt: fixed propagation step for :func:`lna_moments`; ``CoreConfig.dt`` is the natural
            choice.  The moment propagation is ``O(dt)``.

    Cost: measured 3.10x the pointwise rollout (``MLPField(D=2, hidden=128, layers=4)``,
    ``B = 64``, 100 steps, forward + backward, float64) -- ``(D + 1)`` drift evaluations per
    step plus an ``O(D^3)`` Lyapunov update, so expect the ratio to grow about linearly in
    ``D``.  Against that, it draws no Brownian increments, so it contributes exactly zero
    gradient variance (§4 F6, family D route D8).
    """

    name = "cont_lna"

    def __init__(self, *, dt: float) -> None:
        if not dt > 0.0:
            raise ValueError(f"dt must be > 0, got {dt}")
        self.dt = float(dt)
        self._last: Tensor | None = None

    def __call__(
        self,
        drift: Callable[[Tensor, Tensor], Tensor],
        diffusion: Callable[[Tensor, Tensor], Tensor],
        z_obs: Tensor,
        lag: float,
    ) -> Tensor:
        """Args.

        drift: the learned ``f_theta``, ``(t, z) -> (B, D)``.  Not ``f_phys``; see
            :func:`lna_moments`.
        diffusion: the learned ``g_phi``, ``(t, z) -> (B, D)`` or ``(B, D, M)``.
        z_obs: ``(n+1, ..., D)`` **observed** states, equally spaced by ``lag``.  Every
            consecutive pair is one LNA transition, anchored at the observed left endpoint
            (which is what makes the term a *continuity* term: the anchor is truth, exactly
            as :class:`PointwiseContinuity`'s target is).  ``n = 1`` with ``lag`` the segment
            length is the boundary-scoring form; ``lag = dt_obs`` over a segment's own
            observation grid is the interval-wise form.
        lag: the spacing between consecutive entries of ``z_obs``.

        Returns a 0-d tensor: nats per transition.  Routinely **negative**.
        """
        if z_obs.ndim < 2 or z_obs.shape[0] < 2:
            raise ValueError(
                f"z_obs must be (n+1, ..., D) with n >= 1; got shape {tuple(z_obs.shape)}"
            )
        d = z_obs.shape[-1]
        starts = z_obs[:-1].reshape(-1, d)
        ends = z_obs[1:].reshape(-1, d)
        mean, cov = lna_moments(drift, diffusion, starts, span=lag, dt=self.dt)
        loss = gaussian_nll(ends - mean, cov).mean()
        self._last = loss
        return loss

    def terms(self) -> Mapping[str, Tensor]:
        if self._last is None:
            raise RuntimeError("terms() called before __call__")
        return {"cont": self._last}


class LNABoundaryContinuity(LNAContinuity):
    r"""LNA scored at the **shooting boundaries only** -- approach family C, second level.

    Same score as :class:`LNAContinuity`, different intervals: ``m`` and ``P`` are re-anchored
    at each *segment* start with ``P = 0`` and propagated over the whole segment length
    ``L = (t1 - t0) / K``, so exactly ``K`` log densities are averaged instead of ``n_obs - 1``.

    **Why it is a separate registered level rather than a tuning detail.**  Under the
    interval-wise form ``L_cont`` is a sum over the observation grid and does not read
    ``mic_num_segments`` at all -- the MIC axis of the §6 ablation grid is then **inert**
    inside the continuity term, and any MIC effect measured under it comes from whichever
    *other* terms consume the rollout.  Under this form segmentation is load-bearing: ``K``
    sets ``L``, ``L`` sets the LNA's validity, and the MIC axis is live.  Registering both is
    what lets the grid distinguish "MIC helps" from "MIC is not in the objective".

    ===========================================================================
    THE BIAS IS SET ENTIRELY BY ``L``, AND ``K`` SETS ``L``.  READ THE TABLE
    BEFORE READING A RECOVERED SIGMA OFF THIS TERM.
    ===========================================================================

    The LNA propagates the *macroscopic* mean ``m' = f(m)`` and a Lyapunov covariance; on a
    nonlinear system both under-predict the true segment-end spread, and ``g`` is the only
    knob that can close the gap.  So this term does not collapse ``g_phi`` -- it **inflates**
    it, by an amount that grows with ``L`` and by nothing else.

    Measured 2026-07-29 on §5 Tier 1 (``DoubleWell2D(sigma = 0.5)``, ``z0 = (0.6, 0.3)``),
    4,000 Euler-Maruyama reference paths at ``h = 0.002``, LNA step ``dt = 0.01``, float64.
    ``s*`` is the population argmin of the diffusion scale, closed form
    ``s*^2 = E[q]/D`` with ``q = (y - m)^T P_LNA(1)^-1 (y - m)``; ``+/-`` is one Monte-Carlo
    standard error of ``s*``.  ``K`` is the only legal segment count producing that ``L``
    under ``CoreConfig`` defaults (``t0 = 0``, ``t1 = 10``, ``dt_obs = 0.1``):

    =======  =========  ==================  ================
    ``K``    ``L``      ``s*``              bias in ``sigma``
    =======  =========  ==================  ================
    100      0.1        0.9903 +/- 0.0085   **-0.97%**
    50       0.2        1.0769 +/- 0.0116   **+7.69%**
    (24)     0.25       1.1448 +/- 0.0145   +14.48%   -- illegal K, shown for the trend
    (20)     0.5        1.5350 +/- 0.0267   +53.50%   -- illegal K, shown for the trend
    **4**    **2.5**    3.0107 +/- 0.0328   **+201.07%**
    =======  =========  ==================  ================

    The repository's independent measurement of the same quantity on a finer rig (200,000 EM
    paths at ``h = 1e-3``) reads +3.87% / +20.38% / +217.76% at ``L`` = 0.1 / 0.25 / 2.5 --
    same shape, same order, and the two rigs bracket each other.  Either way: **at the
    ``CoreConfig`` default ``K = 4`` this term recovers a sigma three times too large.**  That
    row is kept deliberately, as the positive control for the failure mode (§4 F2 has the sign
    the *other* way, so a run reporting inflation is reporting this, not F2).  On Tier 0's OU
    the LNA is exact at every ``L`` because the drift is linear, so **Tier 0 certifies the
    algebra and nothing about the approximation.**

    **Legal ``K`` is a short list, and this is a config constraint, not a preference.**
    ``CoreConfig.n_segments_ok`` requires ``(n_obs - 1) % K == 0``; at the defaults
    ``n_obs - 1 = 100``, so only ``K in {1, 2, 4, 5, 10, 20, 25, 50, 100}`` pass, of which the
    grid's registered corner is ``K = 4`` and the low-bias choices are ``K in {50, 100}``.
    ``K = 40`` is **illegal** and is rejected by the config check.  At ``K = 100`` the stride
    is 1 and this term is *identical* to :class:`LNAContinuity` -- which is the sanity anchor
    for the two levels, not a coincidence.

    Args:
        dt: fixed propagation step for :func:`lna_moments`, as :class:`LNAContinuity`.
        n_segments: ``K``.  ``__call__`` takes the **full** observation grid, exactly as
            :class:`LNAContinuity` does, and subsamples it here -- so the two levels are
            interchangeable at the call site and cannot be wired up with different coverage
            by accident.
    """

    name = "cont_lna_boundary"

    def __init__(self, *, dt: float, n_segments: int) -> None:
        super().__init__(dt=dt)
        if n_segments < 1:
            raise ValueError(f"n_segments must be >= 1, got {n_segments}")
        self.n_segments = int(n_segments)

    def __call__(
        self,
        drift: Callable[[Tensor, Tensor], Tensor],
        diffusion: Callable[[Tensor, Tensor], Tensor],
        z_obs: Tensor,
        lag: float,
    ) -> Tensor:
        """Args: as :class:`LNAContinuity`.  ``z_obs`` is the whole grid; ``lag`` its spacing.

        Returns a 0-d tensor: nats per **segment**, ``K`` of them.  Routinely negative.

        Raises:
            ValueError: if ``n_obs - 1`` is not divisible by ``n_segments`` -- the same
                condition ``CoreConfig.n_segments_ok`` states, re-checked here because this
                object can be built without a config and a non-integer stride would silently
                drop the last part of the trajectory.
        """
        if z_obs.ndim < 2 or z_obs.shape[0] < 2:
            raise ValueError(
                f"z_obs must be (n+1, ..., D) with n >= 1; got shape {tuple(z_obs.shape)}"
            )
        n_int = int(z_obs.shape[0]) - 1
        if n_int % self.n_segments:
            raise ValueError(
                f"(n_obs - 1) = {n_int} is not divisible by n_segments = {self.n_segments}: "
                "the shooting boundaries would not fall on observations. See "
                "CoreConfig.n_segments_ok."
            )
        stride = n_int // self.n_segments
        return super().__call__(drift, diffusion, z_obs[::stride], lag * stride)
