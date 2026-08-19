r"""The two Wave-1 objectives: ``data_loss="em_nll"`` and ``continuity_loss="lna"``.

Paper section: §4 F1 (pathwise MSE is inadmissible), §4 F2 (pointwise continuity collapses
``g_phi``), approach family A route A1 / family C route C1, §5 Tier 0 (the OU rig).

Rig, for everything below: **float64** (autouse fixture, as ``tests/test_gate1_ou.py``),
:class:`~mpinde.systems.sde.ou.OrnsteinUhlenbeck`, and **exact-transition sampling**
``z_{k+1} = mu + e^{A dt}(z_k - mu) + chol(Q(dt)) xi`` so the *simulator* contributes no
discretisation error and the only bias present is the one under test.  ``K_SIGMA = 4`` is
reused verbatim from ``tests/test_gate1_ou.py`` -- a Bonferroni constant fixed a priori, not
a new one invented here.

Every tolerance below is an ULP count, a computed Monte-Carlo standard error, or a bias term
derived in closed form.  None was obtained by running the test and picking a number.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pytest
import torch
from scipy.linalg import expm

from mpinde.core.nets import (
    CholeskyDiffusion,
    DiagonalDiffusion,
    MLPField,
    RectangularDiffusion,
)
from mpinde.sde.losses.continuity import LNAContinuity, PointwiseContinuity, lna_moments
from mpinde.sde.losses.data_ import EulerMaruyamaNLL, LocalLinearizationNLL, PathwiseMSE
from mpinde.systems.sde.double_well_2d import DoubleWell2D
from mpinde.systems.sde.ou import OrnsteinUhlenbeck

#: Bonferroni constant, identical to ``tests/test_gate1_ou.py::K_SIGMA``.  Not re-derived.
K_SIGMA = 4.0

#: float64 machine epsilon; every "exact identity" tolerance below is a multiple of it.
EPS = float(np.finfo(np.float64).eps)


@pytest.fixture(autouse=True)
def _float64() -> object:
    """Every closed form here is a float64 reference (``systems/sde/ou.py`` precision note)."""
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


# ---------------------------------------------------------------------------
# Minimal parameterised fields.  Constant/linear so that every target is closed form.
# ---------------------------------------------------------------------------


class _ConstDiffusion(torch.nn.Module):
    """``g(t, z) == G0`` for a fixed ``(D, M)`` factor, held as a single ``nn.Parameter``."""

    def __init__(self, g0: torch.Tensor) -> None:
        super().__init__()
        self.g = torch.nn.Parameter(g0.clone())

    def forward(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        del t
        return self.g.expand(z.shape[0], *self.g.shape)


class _ScaledDiffusion(torch.nn.Module):
    """``g(t, z) == s * Sigma`` with ``s`` the only parameter -- the T11/T13 one-knob rig."""

    def __init__(self, sigma: torch.Tensor, s: float = 1.0) -> None:
        super().__init__()
        self.register_buffer("sigma", sigma.clone())
        self.s = torch.nn.Parameter(torch.tensor(float(s)))

    def forward(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        del t
        return (self.s * self.sigma).expand(z.shape[0], *self.sigma.shape)


class _LinearDrift(torch.nn.Module):
    """``f(t, z) = A (z - mu)`` -- the OU drift, as a differentiable module."""

    def __init__(self, a: torch.Tensor, mu: torch.Tensor) -> None:
        super().__init__()
        self.a = torch.nn.Parameter(a.clone())
        self.register_buffer("mu", mu.clone())

    def forward(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        del t
        return (z - self.mu) @ self.a.transpose(0, 1)


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _ou_transitions(
    ou: OrnsteinUhlenbeck, dt: float, n: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """``n`` **exact** OU transitions, ``z_k`` drawn from the stationary law.

    Independent draws, so the residuals from the true conditional mean are iid ``N(0, Q)``
    exactly and ``Var(S_ij) = (S_ii S_jj + S_ij^2)/n`` is exact rather than asymptotic.
    """
    g = _gen(seed)
    d = ou.state_dim
    p_chol = torch.linalg.cholesky(ou.stationary_cov())
    q_chol = torch.linalg.cholesky(ou.transition_cov(dt))
    z0 = ou.mu + torch.randn(n, d, generator=g) @ p_chol.transpose(0, 1)
    z1 = ou.transition_mean(z0, dt) + torch.randn(n, d, generator=g) @ q_chol.transpose(0, 1)
    return z0, z1


def _direct_nll(resid: torch.Tensor, cov: torch.Tensor) -> torch.Tensor:
    """``1/2 [r^T C^-1 r + log det C + D log 2pi]`` via an explicit inverse and determinant.

    The reference path the Cholesky implementation is checked against (T1): a *different*
    sequence of floating-point operations computing the same quantity.
    """
    d = resid.shape[-1]
    inv = torch.linalg.inv(cov)
    quad = torch.einsum("...i,...ij,...j->...", resid, inv, resid)
    return 0.5 * (quad + torch.logdet(cov) + d * math.log(2.0 * math.pi))


# ---------------------------------------------------------------------------
# A. em_nll -- exact identities
# ---------------------------------------------------------------------------

#: Deliberately asymmetric and non-diagonal: ``g g^T != g^T g`` and both differ from
#: ``diag(g)^2``.  Every structural bug in the covariance assembly is visible on it.
_G_ASYM = torch.tensor([[0.7, 1.3], [0.0, 0.5]], dtype=torch.float64)


def test_em_nll_cholesky_form_equals_the_direct_quadratic_form() -> None:
    """T1.  ``|l_chol - l_direct| <= 32 eps |l|`` on 1000 random residuals.

    Derivation: SymPy S1, ``simplify(nll_direct - nll_chol) = 0``.  Tolerance: the two paths
    differ by a 2x2 triangular solve plus a logdet, ~10 flops of accumulated rounding; 32 ULP
    is 3x the worst case measured on the analogous identity in ``systems/sde/ou.py``.

    NON-VACUITY: an implementation using ``Sigma = g^T g`` passes this -- the two forms are
    internally consistent.  Paired with the structural assertion below.
    """
    dt = 0.05
    n = 1000
    z0 = torch.randn(n, 2, generator=_gen(11))
    z1 = z0 + torch.randn(n, 2, generator=_gen(12)) * 0.2
    traj = torch.stack([z0, z1])

    diff = _ConstDiffusion(_G_ASYM)
    drift = _LinearDrift(torch.zeros(2, 2), torch.zeros(2))
    loss = EulerMaruyamaNLL(dt=dt)
    got = loss(drift, diff, traj)

    resid = z1 - z0
    cov = (_G_ASYM @ _G_ASYM.transpose(0, 1)).expand(n, 2, 2) * dt
    want = _direct_nll(resid, cov).mean()
    assert abs(float(got.detach() - want)) <= 32 * EPS * abs(float(want))


def test_em_nll_covariance_is_g_g_transpose_and_not_the_other_order() -> None:
    """T2.  Structural: the transition covariance is ``g g^T dt``, entrywise.

    ``det(g^T g) == det(g g^T)`` identically, so no log-det test can see the transpose bug,
    and the value gap it produces is ~0.004 nats -- inside anything a value tolerance would
    admit.  This is the only assertion in the file that catches it, hence it asserts against
    *both* candidates: equal to one at 32 ULP, and separated from the other by far more than
    that.
    """
    dt = 0.05
    n = 500
    z0 = torch.randn(n, 2, generator=_gen(13))
    z1 = z0 + torch.randn(n, 2, generator=_gen(14)) * 0.2
    traj = torch.stack([z0, z1])
    got = EulerMaruyamaNLL(dt=dt)(
        _LinearDrift(torch.zeros(2, 2), torch.zeros(2)), _ConstDiffusion(_G_ASYM), traj
    )

    resid = z1 - z0
    right = _direct_nll(resid, (_G_ASYM @ _G_ASYM.T).expand(n, 2, 2) * dt).mean()
    wrong = _direct_nll(resid, (_G_ASYM.T @ _G_ASYM).expand(n, 2, 2) * dt).mean()

    assert abs(float(got.detach() - right)) <= 32 * EPS * abs(float(right))
    # The two candidates really are distinguishable on this g -- the test is not vacuous.
    assert abs(float(right - wrong)) > 1e-3


def test_em_nll_gradient_vanishes_at_the_empirical_optimum() -> None:
    """T3.  ``dL/dG == 0`` at ``G = S/dt`` with ``S = mean_k r_k r_k^T``, and ``L`` equals the
    Gaussian entropy ``1/2 (D + log det S + D log 2pi)``.

    Derivation: SymPy S2/S7, ``dE/dG = 1/2 (G^-1 - G^-1 S G^-1)``, zero iff ``G = S``.
    Tolerance ``32 eps / ||G||`` -- the gradient's own scale is ``1/G``.

    NON-VACUITY (both computed, not asserted from theory): an implementation missing the
    ``log det`` term has ``dL/dG = -1/2 G^-1 S G^-1``, and one dropping ``dt`` from ``Sigma``
    has ``dL/dG = 1/2 (dt - dt^2) S^-1``.  Neither is zero here.
    """
    dt = 0.05
    n = 5000
    ou = OrnsteinUhlenbeck.non_normal()
    z0, z1 = _ou_transitions(ou, dt, n, seed=21)
    traj = torch.stack([z0, z1])

    a_true = ou.a_drift.detach().clone()
    resid = z1 - z0 - ou.drift(torch.zeros(()), z0) * dt
    s_hat = (resid.unsqueeze(-1) @ resid.unsqueeze(-2)).mean(0)

    # G is parameterised through its own Cholesky-free factor: the loss only ever sees
    # g, so feed it a factor whose g g^T is exactly S/dt.
    factor = torch.linalg.cholesky(s_hat / dt)
    diff = _ConstDiffusion(factor)
    drift = _LinearDrift(a_true, ou.mu.detach().clone())
    val = EulerMaruyamaNLL(dt=dt)(drift, diff, traj)

    # Gradient w.r.t. G itself (not the factor): chain through cov = L L^T.
    cov = (diff.g @ diff.g.transpose(0, 1)).detach()
    (grad_factor,) = torch.autograd.grad(val, diff.g, retain_graph=True)
    # dL/dG = 1/2 L^-T (dL/dL) ... assert on the factor gradient directly: it vanishes iff
    # dL/dG does, because L is invertible here.
    assert float(grad_factor.norm()) <= 32 * EPS / float(cov.norm())

    d = 2
    want = 0.5 * (d + float(torch.logdet(s_hat)) + d * math.log(2.0 * math.pi))
    assert abs(float(val.detach()) - want) <= 32 * EPS * abs(want)


def test_em_nll_is_invariant_under_an_orthogonal_gauge_rotation() -> None:
    """T4.  ``l(g) == l(g Q)`` for orthogonal ``Q``: only ``g g^T`` is identifiable.

    Certifies the identifiability caveat family E routes E3/E4 states.  NON-VACUITY IS LIMITED, and
    stated: this passes for *any* function of ``g g^T``.  Its job is to make any downstream
    recovery metric that compares ``g`` entrywise fail review.
    """
    dt = 0.05
    n = 400
    z0 = torch.randn(n, 2, generator=_gen(15))
    traj = torch.stack([z0, z0 + torch.randn(n, 2, generator=_gen(16)) * 0.2])
    theta = 0.9
    q = torch.tensor(
        [[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]],
        dtype=torch.float64,
    )
    drift = _LinearDrift(torch.zeros(2, 2), torch.zeros(2))
    loss = EulerMaruyamaNLL(dt=dt)
    a = loss(drift, _ConstDiffusion(_G_ASYM), traj)
    b = loss(drift, _ConstDiffusion(_G_ASYM @ q), traj)
    assert abs(float(a.detach() - b.detach())) <= 32 * EPS * abs(float(a.detach()))


def test_em_nll_penalises_a_diagonal_head_by_exactly_minus_half_log_one_minus_rho2() -> None:
    """T8.  The general-``g`` form is REQUIRED: on the same residuals,

        ``min_diag L - min_full L = -1/2 log(1 - rho^2)`` ,
        ``rho^2 = S_12^2 / (S_11 S_22)`` ,

    exactly (SymPy S8), because the two minima are ``1/2 [D + log det diag(S) + D log 2pi]``
    and ``1/2 [D + log det S + D log 2pi]``.

    NON-VACUITY: a diagonal-only implementation of the loss returns the *same* number for
    both arms, so this difference would be exactly ``0`` -- and here ``rho^2`` is a
    substantial 0.155, so the gap is 0.084 nats, not a rounding artefact.
    """
    dt = 0.002
    n = 20000
    sigma = torch.tensor([[0.7, 0.3], [0.0, 0.5]], dtype=torch.float64)
    a_mat = torch.tensor([[-1.0, 0.5], [0.2, -2.0]], dtype=torch.float64)
    ou = OrnsteinUhlenbeck(a_mat, sigma)
    z0, z1 = _ou_transitions(ou, dt, n, seed=22)
    traj = torch.stack([z0, z1])
    drift = _LinearDrift(ou.a_drift.detach().clone(), ou.mu.detach().clone())

    resid = z1 - z0 - ou.drift(torch.zeros(()), z0) * dt
    s_hat = (resid.unsqueeze(-1) @ resid.unsqueeze(-2)).mean(0)
    rho2 = float(s_hat[0, 1] ** 2 / (s_hat[0, 0] * s_hat[1, 1]))

    loss = EulerMaruyamaNLL(dt=dt)
    full = loss(drift, _ConstDiffusion(torch.linalg.cholesky(s_hat / dt)), traj)
    diag = loss(
        drift,
        _ConstDiffusion(torch.diag(torch.sqrt(torch.diagonal(s_hat) / dt))),
        traj,
    )
    want = -0.5 * math.log1p(-rho2)
    assert rho2 > 0.1, rho2  # the arms are genuinely distinguishable on this Sigma
    # Tolerance is scaled by the OPERANDS, not by `want`. `diag - full` is a
    # catastrophic cancellation -- two losses of magnitude ~4.4 differing by ~0.089 --
    # so the rounding error the subtraction inherits is set by |full|, not by the
    # difference. Scaling by `abs(want)` made the bound 6.4e-16 while the error is
    # 1.5e-15 (~1.5 ulp of 4.4): the test passed on arm64 macOS and failed on x86-64
    # Linux purely on summation order over the n=20,000 batch. Still non-vacuous by a
    # factor of ~3e12: the bound below is 3.2e-14 against a signal of 0.089.
    scale = max(abs(float(full.detach())), abs(want))
    assert abs(float(diag.detach() - full.detach()) - want) <= 32 * EPS * scale


@pytest.mark.parametrize("dt", [0.2, 0.05])
def test_em_nll_optimal_diffusion_scale_is_the_discretised_target_and_is_biased_low(
    dt: float,
) -> None:
    """T5/T6.  The stationary point in the diffusion scale is at the **discretised** target,
    NOT at the true ``G``, and it is **below** it.

    With ``G(c) = c G_true`` the criterion has ``dL/dc = 1/2 (D/c - tr((G_true dt)^-1 S)/c^2)``
    -- checked here against autograd through the loss at ``c = 1`` -- so its zero is
    ``c* = tr((G_true dt)^-1 S)/D``.  With the drift **held at the true continuous-time
    field**, the residual is ``r = (e^{A dt} - I - A dt) z_0 + noise`` and therefore

        ``S/dt = Q(dt)/dt + dt M P M^T`` ,   ``M = A - (e^{A dt} - I)/dt`` ,   exactly.

    That is the target asserted.  ``c* < 1`` for a Hurwitz ``A``: scalar OU gives
    ``Ghat/G = (1 - e^{-2 a dt})/(2 a dt) = 1 - a dt + O(dt^2)``.

    Tolerance: ``4 sigma`` with ``se(c*)`` computed from the sample scatter of the
    per-transition quadratic form -- not assumed.

    NON-VACUITY, and the reason ``dt = 0.2`` is a parameter rather than a second copy: the
    *naive* target ``Q(dt)/dt``, which drops the ``dt M P M^T`` drift-mismatch term, is
    indistinguishable at ``dt = 0.05`` (z = -1.55) and **wrong by 56 sigma at dt = 0.2**.
    The test asserts the separation, so an implementation that reproduced the naive form --
    or a reviewer who wrote the naive target down -- fails here.  The assertion
    ``c* < 1 - 4 se`` is also the direct falsification of "the EM bias is +52%": on OU the
    sign is NEGATIVE.
    """
    n = 200_000
    ou = OrnsteinUhlenbeck.non_normal()
    z0, z1 = _ou_transitions(ou, dt, n, seed=23)
    traj = torch.stack([z0, z1])
    drift = _LinearDrift(ou.a_drift.detach().clone(), ou.mu.detach().clone())

    g_true = ou.sigma @ ou.sigma.transpose(0, 1)
    a_np = ou.a_drift.detach().numpy()
    m_mis = torch.as_tensor(a_np - (expm(a_np * dt) - np.eye(2)) / dt, dtype=torch.float64)
    s_over_dt = ou.transition_cov(dt) / dt + dt * (m_mis @ ou.stationary_cov() @ m_mis.T)
    c_derived = float(torch.linalg.solve(g_true, s_over_dt).diagonal().sum() / 2.0)
    c_naive = float(
        torch.linalg.solve(g_true, ou.transition_cov(dt) / dt).diagonal().sum() / 2.0
    )

    scale = torch.nn.Parameter(torch.tensor(1.0))

    class _Scaled(torch.nn.Module):
        def forward(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
            del t
            return (torch.sqrt(scale) * ou.sigma).expand(z.shape[0], 2, 2)

    val = EulerMaruyamaNLL(dt=dt)(drift, _Scaled(), traj)
    (dl_dc,) = torch.autograd.grad(val, scale)

    resid = z1 - z0 - ou.drift(torch.zeros(()), z0) * dt
    prec = torch.linalg.inv(g_true * dt)
    quad = torch.einsum("ni,ij,nj->n", resid, prec, resid)
    c_star = float(quad.mean()) / 2.0
    se = float(quad.std(unbiased=True)) / math.sqrt(n) / 2.0

    # the autograd gradient agrees with the analytic one at c = 1: the claim is routed
    # through the loss, not merely through the algebra beside it
    assert abs(float(dl_dc) - (1.0 - c_star)) <= 1e-9

    assert abs(c_star - c_derived) <= K_SIGMA * se, (c_star, c_derived, se)
    assert c_star < 1.0 - K_SIGMA * se, (c_star, se)
    if dt == 0.2:
        assert abs(c_star - c_naive) > K_SIGMA * se, (c_star, c_naive, se)


@pytest.mark.parametrize("head_cls", [DiagonalDiffusion, CholeskyDiffusion])
def test_em_nll_gradient_reaches_the_diffusion_parameters(head_cls: type) -> None:
    """T7.  ``||dL/d(diffusion params)|| > 0`` for the repo's own heads, **with no rollout in
    the graph at all** -- the property this route exists to have.

    The F1 contrast, on the same observed data: a pathwise squared error between two observed
    trajectories is not even connected to the diffusion head (``requires_grad`` is ``False``),
    so it can reach ``g_phi`` *only* through a stochastic rollout -- and the gradient it then
    delivers is the collapse pressure of §4 F2, which
    ``test_pointwise_continuity_pushes_the_diffusion_down_at_every_scale`` measures directly.
    ``em_nll`` identifies ``g_phi`` from the transition statistics themselves.

    Asserted on the *gradient*, not on a value: ``g.detach()`` inside ``Sigma`` leaves every
    value in this file bit-identical and sets this norm to zero.  Both heads are exercised
    because ``CholeskyDiffusion``'s off-diagonals reach the loss only through ``g g^T``.
    """
    dt = 0.05
    n = 2000
    ou = OrnsteinUhlenbeck.non_normal()
    z0, z1 = _ou_transitions(ou, dt, n, seed=24)
    traj = torch.stack([z0, z1])
    torch.manual_seed(0)
    head = head_cls(2, 32, 3, g_min=1e-3, g0=0.5)
    drift = MLPField(2, 16, 2)

    val = EulerMaruyamaNLL(dt=dt)(drift, head, traj)
    grads = torch.autograd.grad(val, list(head.parameters()), allow_unused=True)
    assert all(g is not None for g in grads)
    norm = math.sqrt(sum(float((g**2).sum()) for g in grads if g is not None))
    assert norm > 0.0, norm

    # The F1 contrast: the same observed data under a pathwise criterion carries no
    # diffusion gradient at all, because nothing in it is a function of g_phi.
    mse = PathwiseMSE(crn=True)(traj.clone(), traj)
    assert not mse.requires_grad


def test_em_nll_rejects_a_rank_deficient_rectangular_head() -> None:
    """A ``RectangularDiffusion`` with ``M < D`` makes ``g g^T`` singular by construction, so
    the transition density is undefined.  It must raise where it is used, not produce a NaN
    forty epochs into a run (``core/nets.py`` flags this; nothing enforced it).
    """
    torch.manual_seed(0)
    head = RectangularDiffusion(2, 8, 2, noise_dim=1, g_min=1e-3, g0=0.5)
    traj = torch.randn(2, 16, 2, generator=_gen(17))
    with pytest.raises(ValueError, match="rank"):
        EulerMaruyamaNLL(dt=0.05)(MLPField(2, 8, 2), head, traj)


# ---------------------------------------------------------------------------
# B. ozaki -- approach route A2, and the A1 bias it is built to remove
# ---------------------------------------------------------------------------


def test_ozaki_at_one_substep_is_exactly_the_euler_maruyama_loss() -> None:
    """A2 is a strict generalisation of A1: at ``sub_dt == dt`` the two are the same number.

    Derived, not fitted.  :func:`lna_moments` at ``n = 1`` step of ``h = span`` returns
    ``m = z_k + f(z_k) h`` and ``P = Phi 0 Phi^T + g(z_k)g(z_k)^T h = g g^T Delta`` -- which is
    :class:`EulerMaruyamaNLL`'s ``(mean, cov)`` verbatim.  Tolerance 32 ULP: the two paths
    differ only by the matmul against a zero ``P``.

    This is the *definition* of the claim "A2's residual bias is A1's divided by the number of
    sub-steps": the ladder starts at A1 exactly.

    NON-VACUITY, and it is doing two jobs.  The rig is ``T = 5``, ``B = 32`` with a
    **state-dependent** diffusion and a non-zero drift, so the agreement also pins A2's
    reduction over both axes and its left-endpoint anchoring of ``g``: replacing
    ``traj[:-1] / traj[1:]`` with ``traj[:1] / traj[1:2]``, or anchoring at ``z_{k+1}``, breaks
    it (both separations asserted below, and neither is a rounding difference).
    """
    dt, t_len, b = 0.05, 5, 32
    g = _gen(78)
    z = torch.zeros(t_len, b, 2)
    z[0] = torch.randn(b, 2, generator=g)
    for k in range(1, t_len):
        z[k] = z[k - 1] * 1.15 + 0.35 + torch.randn(b, 2, generator=g) * 0.25

    class _StateDependent(torch.nn.Module):
        def forward(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
            del t
            return 0.3 + 0.5 * z.abs()

    drift = _LinearDrift(torch.tensor([[-0.7, 0.2], [0.0, -0.4]]), torch.zeros(2))
    diff = _StateDependent()
    want = float(EulerMaruyamaNLL(dt=dt)(drift, diff, z).detach())
    got = float(LocalLinearizationNLL(dt=dt, sub_dt=dt)(drift, diff, z).detach())
    assert abs(got - want) <= 32 * EPS * abs(want), (got, want)

    # ... and the rig can see both mutations, so the identity above is pinning them.
    first_only = float(LocalLinearizationNLL(dt=dt, sub_dt=dt)(drift, diff, z[:2]).detach())
    assert abs(first_only - want) > 1e-2, (first_only, want)
    refined = float(LocalLinearizationNLL(dt=dt, sub_dt=dt / 8)(drift, diff, z).detach())
    assert abs(refined - want) > 1e-2, (refined, want)


def test_ozaki_converges_to_the_exact_ou_transition_density_at_order_one_in_the_substep() -> None:
    """The gate on the scheme itself: as ``sub_dt -> 0`` the A2 score **is** the exact OU
    transition NLL, and it gets there at order 1.

    For a linear drift the mean ODE integrates to ``mu + e^{A Delta}(z - mu)`` and the
    Lyapunov ODE to ``Q(Delta)``, so the reference is
    ``OrnsteinUhlenbeck.transition_log_density`` -- the repository's own independent closed
    form -- and the *only* error left is the fixed-step propagation, which
    :func:`lna_moments` documents as ``O(h)``.  Asserted on the fitted log-log slope, so no
    tolerance is chosen: the order is derived from the EKF prediction step, not from running
    this test.

    The ladder starts at ``h = Delta/16`` because it must sit in the asymptotic regime to
    measure an order at all: at ``h = Delta/4`` the successive-halving ratio is still 1.80
    rather than 2, i.e. the ``O(h^2)`` term is visibly live, and fitting through it reports a
    slope of 0.93 for a scheme that is first order.  The excluded rungs are not a tolerance
    being widened -- ``h = Delta`` **is** :class:`EulerMaruyamaNLL` exactly (previous test),
    and it is the *other* end of this same ladder.

    NON-VACUITY, computed: the ladder moves by more than an order of magnitude across itself,
    so the fitted slope is a measurement and not noise about a constant.

    **The A1 contrast is deliberately NOT made on this value**, and the reason is worth
    recording: the Gaussian log score is *stationary* at the true ``(m, P)``, so a relative
    moment error ``eps`` costs only ``O(eps^2)`` nats.  A1's value gap on this rig measures
    4.0e-3 nats -- small enough to look like agreement -- while the same scheme's recovered
    **diffusion** is wrong at first order.  That is why the gate below reads the optimum and
    not the loss value.
    """
    ou = OrnsteinUhlenbeck.reversible()
    dt, n = 0.1, 256
    z0, z1 = _ou_transitions(ou, dt, n, seed=61)
    traj = torch.stack([z0, z1])
    drift = _LinearDrift(ou.a_drift.detach().clone(), ou.mu.detach().clone())
    diff = _ConstDiffusion(ou.sigma.detach().clone())
    want = -float(ou.transition_log_density(z0, z1, dt).mean())

    steps = [dt / 16, dt / 32, dt / 64, dt / 128, dt / 256]
    errs = [
        abs(float(LocalLinearizationNLL(dt=dt, sub_dt=h)(drift, diff, traj).detach()) - want)
        for h in steps
    ]
    slope = float(np.polyfit(np.log(steps), np.log(errs), 1)[0])
    assert 0.95 <= slope <= 1.05, (slope, errs)

    assert errs[0] > 10.0 * errs[-1], errs


def test_ozaki_recovers_the_true_diffusion_scale_where_em_nll_is_biased_low() -> None:
    """**The gate this route exists to pass.**  Tier-0 OU, drift held at the true
    continuous-time field, ``Delta = 0.1`` -- this repository's ``dt_obs``, and the rung of
    A1's own ladder at which its recovered diffusion is 17% low in ``G``.

    Both sides are asserted on **one draw**, so the comparison is not two experiments:

    * A2's optimal isotropic diffusion scale ``c* = tr(P_LNA^-1 S)/D`` is at ``1.0`` to within
      the Monte-Carlo error bar plus its own -- separately computed and separately asserted --
      ``O(h)`` discretisation budget;
    * A1's is below ``1.0`` by more than ``4 sigma`` (the sign is negative on a stable linear
      system, per ``data_.py``'s derivation -- not the historical "+52%"), and its distance
      from ``1.0`` is more than an order of magnitude larger than A2's.

    ``P(c) = c P_1`` exactly (the Lyapunov recursion is linear in ``G`` from ``P(0) = 0``), so
    ``dL/dc = 1/2 (D/c - E[q]/c^2)`` and ``c* = E[q]/D`` with ``q = (z_1 - m)^T P_1^-1
    (z_1 - m)``; the standard error is the sample scatter of ``q``, which is what makes the
    tolerance a ``4 sigma`` statement rather than an eyeballed one.  The autograd check routes
    the claim **through the loss object** -- an ``lna_moments`` call beside the loss would
    prove nothing about what :class:`LocalLinearizationNLL` computes.

    NOT asserted, because it would be false: that A2's gradient is zero at ``(f_true,
    g_true)`` at finite ``h`` (it is zero at the LNA's own ``P``, which is the finite-``h``
    analogue of A1's finite-``Delta`` caveat), and that any of this survives a nonlinear
    drift -- on Tier 0 the LNA is exact by construction, so **this certifies the algebra and
    the removal of A1's ``Delta``-truncation, and nothing about the approximation.**
    """
    dt, sub, n = 0.1, 0.001, 20_000
    ou = OrnsteinUhlenbeck.non_normal()
    z0, z1 = _ou_transitions(ou, dt, n, seed=62)
    drift = _LinearDrift(ou.a_drift.detach().clone(), ou.mu.detach().clone())
    sigma = ou.sigma.detach().clone()
    g_true = sigma @ sigma.transpose(0, 1)

    # A2's own systematic budget, from the LNA's P against the exact Q(Delta).  Exact
    # algebra, no Monte Carlo; stated rather than folded into the tolerance below.  (P does
    # not depend on z0 here: the drift is linear and g is constant.)
    _, p1 = lna_moments(drift, _ScaledDiffusion(sigma, 1.0), z0[:1], span=dt, dt=sub)
    p1 = p1[0].detach()
    c_disc = float(torch.linalg.solve(p1, ou.transition_cov(dt)).diagonal().sum() / 2.0)
    assert abs(c_disc - 1.0) < 0.01, c_disc

    # A2, measured.
    m, p = lna_moments(drift, _ScaledDiffusion(sigma, 1.0), z0, span=dt, dt=sub)
    delta = (z1 - m).unsqueeze(-1)
    sol = torch.linalg.solve_triangular(torch.linalg.cholesky(p), delta, upper=False)
    q = (sol * sol).sum(dim=(-2, -1)).detach()
    c_star = float(q.mean()) / 2.0
    se = float(q.std(unbiased=True)) / math.sqrt(n) / 2.0

    # A1, measured on the very same transitions.
    resid = z1 - z0 - ou.drift(torch.zeros(()), z0) * dt
    quad_em = torch.einsum("ni,ij,nj->n", resid, torch.linalg.inv(g_true * dt), resid)
    c_em = float(quad_em.mean()) / 2.0
    se_em = float(quad_em.std(unbiased=True)) / math.sqrt(n) / 2.0

    assert abs(c_star - c_disc) <= K_SIGMA * se, (c_star, c_disc, se)
    assert abs(c_star - 1.0) <= K_SIGMA * se + 2.0 * abs(c_disc - 1.0), (c_star, se, c_disc)
    assert c_em < 1.0 - K_SIGMA * se_em, (c_em, se_em)
    assert abs(1.0 - c_em) > 10.0 * abs(1.0 - c_star), (c_em, c_star)

    # The claim, routed through the loss object: dL/dc = 1/2 (D/c - E[q]/c^2) is (1 - c*) at
    # c = 1.  Parameterise so that P(c) = c P_1 exactly, i.e. g = sqrt(c) Sigma.
    scale = torch.nn.Parameter(torch.tensor(1.0))

    class _Scaled(torch.nn.Module):
        def forward(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
            del t
            return (torch.sqrt(scale) * sigma).expand(z.shape[0], 2, 2)

    val = LocalLinearizationNLL(dt=dt, sub_dt=sub)(drift, _Scaled(), torch.stack([z0, z1]))
    (dl_dc,) = torch.autograd.grad(val, scale)
    assert abs(float(dl_dc) - (1.0 - c_star)) <= 1e-9, (float(dl_dc), c_star)


def test_ozaki_is_invariant_under_an_orthogonal_gauge_rotation() -> None:
    """``l(g) == l(g Q)`` for orthogonal ``Q``: A2 identifies ``g g^T`` and nothing more.

    Structural rather than incidental -- :func:`lna_moments` reaches the diffusion only
    through ``transition_covariance(g, 1.0)`` -- and asserted for the same reason the A1 twin
    is: to make any downstream recovery metric that compares ``g`` **entrywise** fail review
    (family E routes E3/E4).  NON-VACUITY IS LIMITED and stated: this passes for any function of
    ``g g^T``.
    """
    dt, n = 0.05, 200
    z0 = torch.randn(n, 2, generator=_gen(63))
    traj = torch.stack([z0, z0 + torch.randn(n, 2, generator=_gen(64)) * 0.2])
    theta = 0.9
    q = torch.tensor(
        [[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]],
        dtype=torch.float64,
    )
    drift = _LinearDrift(torch.tensor([[-0.7, 0.2], [0.0, -0.4]]), torch.zeros(2))
    loss = LocalLinearizationNLL(dt=dt, sub_dt=dt / 8)
    a = float(loss(drift, _ConstDiffusion(_G_ASYM), traj).detach())
    b = float(loss(drift, _ConstDiffusion(_G_ASYM @ q), traj).detach())
    assert abs(a - b) <= 32 * EPS * abs(a), (a, b)


def test_ozaki_rejects_the_arguments_that_would_silently_be_another_objective() -> None:
    """Error paths and the single-term contract.

    ``sub_dt > dt`` is the one that is not mere hygiene: :func:`lna_moments` would clamp it to
    a single step, and a single step **is** :class:`EulerMaruyamaNLL` (asserted above) -- i.e.
    an A2 config hash over an A1 objective, the §8.1 failure this repository has already
    shipped once.  It raises rather than clamping.
    """
    drift = _LinearDrift(torch.zeros(2, 2), torch.zeros(2))
    diff = _ConstDiffusion(_G_ASYM)
    traj = torch.randn(3, 16, 2, generator=_gen(65))

    with pytest.raises(ValueError, match="dt must be > 0"):
        LocalLinearizationNLL(dt=0.0)
    with pytest.raises(ValueError, match="sub_dt must be > 0"):
        LocalLinearizationNLL(dt=0.1, sub_dt=-0.01)
    with pytest.raises(ValueError, match="exceeds the observation interval"):
        LocalLinearizationNLL(dt=0.1, sub_dt=0.2)

    loss = LocalLinearizationNLL(dt=0.05)
    assert loss.name == "data_ozaki"
    assert loss.sub_dt == pytest.approx(0.05 / 8)  # the documented default, not the interval
    with pytest.raises(RuntimeError, match="terms"):
        loss.terms()
    with pytest.raises(ValueError, match=r"\(T, B, D\)"):
        loss(drift, diff, traj[0])
    with pytest.raises(ValueError, match=">= 2 time points"):
        loss(drift, diff, traj[:1])

    val = loss(drift, diff, traj)
    assert val.ndim == 0 and val.requires_grad
    assert loss.terms()["data"] is val  # unweighted, undetached, keyed "data"

    torch.manual_seed(0)
    head = RectangularDiffusion(2, 8, 2, noise_dim=1, g_min=1e-3, g0=0.5)
    with pytest.raises(ValueError, match="rank"):
        LocalLinearizationNLL(dt=0.05)(MLPField(2, 8, 2), head, traj)


# ---------------------------------------------------------------------------
# C. lna -- exact identities and the anti-collapse property
# ---------------------------------------------------------------------------


def test_lna_moments_converge_to_the_exact_ou_transition_law_at_order_one() -> None:
    """T10.  The stepwise LNA propagation is ``O(h)``, and the constant is measured.

    For a linear drift the Lyapunov ODE ``P' = A P + P A^T + G``, ``P(0) = 0`` is *exact*, so
    the reference is ``Q(L)`` in closed form and the only error is the fixed-step
    discretisation.  Asserted: the fitted log-log slope is 1 to within [0.95, 1.05] (the
    order of the EKF prediction step, derived, not fitted) and the error at the finest step
    is below the value the ladder extrapolates to.

    NON-VACUITY, computed: an implementation returning ``P = G L`` (the ``Phi P Phi^T`` terms
    dropped) gives ``tr P = 0.25`` against the exact ``tr Q(0.5) = 0.1367...``, an 83% error
    at *every* h; one returning ``P = 0`` makes the Cholesky raise.
    """
    ou = OrnsteinUhlenbeck.reversible()
    span = 0.5
    z0 = torch.tensor([[0.6, 0.3]], dtype=torch.float64)
    drift = _LinearDrift(ou.a_drift.detach().clone(), ou.mu.detach().clone())
    diff = _ConstDiffusion(ou.sigma.detach().clone())
    exact = ou.transition_cov(span)

    steps = [0.1, 0.05, 0.025, 0.0125, 0.00625]
    errs = []
    for h in steps:
        _, p = lna_moments(drift, diff, z0, span=span, dt=h)
        errs.append(float((p[0].detach() - exact).norm() / exact.norm()))

    slope = float(np.polyfit(np.log(steps), np.log(errs), 1)[0])
    assert 0.95 <= slope <= 1.05, (slope, errs)
    # the P=G*L mutation sits at 83% relative error, so the coarsest rung already excludes it
    assert errs[0] < 0.2, errs


def test_lna_mean_and_covariance_are_the_exact_ou_transition_moments() -> None:
    """T9.  At a fine step the LNA Gaussian **is** the OU transition law.

    Compared against ``OrnsteinUhlenbeck.transition_log_density``, the repo's own independent
    closed form.  Budget: the ``O(h)`` term measured above, evaluated at this ``h`` -- stated
    rather than absorbed into a tolerance.
    """
    ou = OrnsteinUhlenbeck.reversible()
    span, h = 0.5, 1e-3
    z0 = torch.tensor([[0.6, 0.3]], dtype=torch.float64)
    z1 = torch.tensor([[0.2, -0.1]], dtype=torch.float64)
    drift = _LinearDrift(ou.a_drift.detach().clone(), ou.mu.detach().clone())
    diff = _ConstDiffusion(ou.sigma.detach().clone())

    got = LNAContinuity(dt=h)(drift, diff, torch.stack([z0, z1]), lag=span)
    want = -float(ou.transition_log_density(z0, z1, span)[0])
    # relative error of P at h = 1e-3 extrapolates to 9.1e-4 from the ladder above; the NLL
    # is smooth in P, so a 1e-3 relative NLL budget is the same statement.
    assert abs(float(got.detach()) - want) <= 1e-3 * abs(want)


def test_lna_covariance_stays_positive_definite_above_the_naive_euler_stability_bound() -> None:
    """Warning 24.  The Lyapunov update is the PSD-preserving EKF prediction step
    ``P <- Phi P Phi^T + G h``, not the naive ``P + (JP + PJ^T + G) h``.

    The naive form loses positive-definiteness for ``h > 2/|lambda_max(J)|`` -- measured
    ``lambda_min(P) = -39`` at ``h = 0.9`` on this rig, whose bound is ``0.906`` -- and then
    ``torch.linalg.cholesky`` raises *mid-epoch*.  A learned ``J`` can cross that bound
    without warning, so the property is asserted, not assumed.
    """
    ou = OrnsteinUhlenbeck.reversible((2.0, 0.5, 1.0))
    drift = _LinearDrift(ou.a_drift.detach().clone(), ou.mu.detach().clone())
    diff = _ConstDiffusion(ou.sigma.detach().clone())
    z0 = torch.tensor([[0.6, 0.3]], dtype=torch.float64)
    for h in (1.2, 0.9, 0.5):
        _, p = lna_moments(drift, diff, z0, span=3.0, dt=h)
        assert float(torch.linalg.eigvalsh(p[0].detach()).min()) > 0.0, h


def _lna_scale_stats(
    drift: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    sigma: torch.Tensor,
    z0: torch.Tensor,
    ends: torch.Tensor,
    span: float,
    h: float,
) -> tuple[float, float, float]:
    """``(dL/ds at s=1, its standard error, s*)`` for the one-knob diffusion scale.

    ``P(s) = s^2 P_1`` **exactly** -- the Lyapunov recursion is linear in ``G`` from
    ``P(0) = 0`` -- so ``L(s) = 1/2 [q/s^2 + D log s^2 + log det P_1 + D log 2pi]`` with
    ``q = (y-m)^T P_1^-1 (y-m)``, giving ``dL/ds = D/s - E[q]/s^3`` and ``s*^2 = E[q]/D``.
    The standard error is the sample scatter of ``q``, which is what makes the assertions
    ``4 sigma`` statements rather than eyeballed ones.
    """
    diff = _ScaledDiffusion(sigma, 1.0)
    m, p = lna_moments(drift, diff, z0, span=span, dt=h)
    delta = (ends - m).unsqueeze(-1)
    sol = torch.linalg.solve_triangular(torch.linalg.cholesky(p), delta, upper=False)
    q = (sol * sol).sum(dim=(-2, -1)).detach()
    d = float(z0.shape[-1])
    mean_q, se_q = float(q.mean()), float(q.std(unbiased=True)) / math.sqrt(q.numel())
    return d - mean_q, se_q, math.sqrt(mean_q / d)


def test_lna_gradient_is_zero_at_the_true_diffusion_and_signed_away_from_it() -> None:
    """T11/T13.  The Gaussian log score is **strictly proper**: its unique stationary point
    in the diffusion scale is the truth, and the gradient is signed on both sides.

    Analytic ``dL/ds = D (s^2 - 1)/s^3`` at the true ``P``.  All three rows are asserted,
    which is what makes the test non-vacuous: if ``P`` were computed under ``no_grad`` -- the
    natural "it is only a covariance" instinct -- ``dL/ds`` would be ``0`` at *every* ``s``,
    passing the ``s = 1`` row alone.

    The LNA is exact for a linear drift, so on OU the only systematic error is the ``O(h)``
    discretisation, which is budgeted explicitly below rather than folded into the tolerance.
    """
    ou = OrnsteinUhlenbeck.reversible()
    span, h, n = 0.25, 0.0025, 60_000
    z0 = torch.tensor([[0.6, 0.3]], dtype=torch.float64)
    mean = ou.transition_mean(z0, span)
    chol = torch.linalg.cholesky(ou.transition_cov(span))
    ends = mean + torch.randn(n, 2, generator=_gen(31)) @ chol.transpose(0, 1)

    drift = _LinearDrift(ou.a_drift.detach().clone(), ou.mu.detach().clone())
    sigma = ou.sigma.detach().clone()
    z0_b = z0.expand(n, 2)

    # budget: the discretisation shift of s* implied by this h, computed from the LNA P
    # itself against the exact Q(span).  Stated, not hidden in a tolerance.
    _, p1 = lna_moments(drift, _ScaledDiffusion(sigma, 1.0), z0, span=span, dt=h)
    s_disc = math.sqrt(
        float(torch.linalg.solve(p1[0].detach(), ou.transition_cov(span)).diagonal().sum()) / 2
    )
    assert abs(s_disc - 1.0) < 0.01, s_disc

    grad1, se, s_star = _lna_scale_stats(drift, sigma, z0_b, ends, span, h)
    assert abs(grad1) <= K_SIGMA * se + 2.0 * abs(s_disc - 1.0), (grad1, se, s_disc)
    assert abs(s_star - s_disc) <= K_SIGMA * se / (2.0 * s_star), (s_star, s_disc, se)

    # the two signed rows, through the real loss object and autograd
    for s in (0.5, 1.5):
        diff = _ScaledDiffusion(sigma, s)
        val = LNAContinuity(dt=h)(
            drift, diff, torch.stack([z0_b, ends]), lag=span
        )
        (dl_ds,) = torch.autograd.grad(val, diff.s)
        want = 2.0 * (s * s - 1.0) / s**3
        assert float(dl_ds) * want > 0.0, (s, float(dl_ds), want)
        assert abs(float(dl_ds) - want) <= K_SIGMA * se / s**3 + 0.05 * abs(want)


def test_pointwise_continuity_pushes_the_diffusion_down_at_every_scale() -> None:
    """T14.  The registered C5 failure mode, shown to fail on the same rig and the same draw.

    ``E||zhat - y||^2 = ||dm||^2 + s^2 tr P_1 + tr Cov(y)``, so ``d/ds = 2 s tr P_1 > 0``
    for **every** ``s > 0``: no interior stationary point exists and the argmin is the
    ``g_min`` floor.  This is the positive control -- if a pointwise arm ever failed to push
    ``g_phi`` down, the harness would be broken, not the theory.
    """
    ou = OrnsteinUhlenbeck.reversible()
    span, h, n = 0.25, 0.0025, 20_000
    z0 = torch.tensor([[0.6, 0.3]], dtype=torch.float64)
    mean = ou.transition_mean(z0, span)
    chol_q = torch.linalg.cholesky(ou.transition_cov(span))
    ends = mean + torch.randn(n, 2, generator=_gen(32)) @ chol_q.transpose(0, 1)

    drift = _LinearDrift(ou.a_drift.detach().clone(), ou.mu.detach().clone())
    m, p1 = lna_moments(drift, _ScaledDiffusion(ou.sigma.detach().clone(), 1.0), z0, span, h)
    m, p1 = m.detach(), p1.detach()
    chol_p = torch.linalg.cholesky(p1[0])
    xi = torch.randn(n, 2, generator=_gen(33))

    loss = PointwiseContinuity()
    for s in (0.5, 1.0, 1.5, 2.0):
        scale = torch.nn.Parameter(torch.tensor(float(s)))
        seg_end = m + scale * (xi @ chol_p.transpose(0, 1))
        val = loss(seg_end.unsqueeze(0), ends.unsqueeze(0))
        (dl_ds,) = torch.autograd.grad(val, scale)
        want = 2.0 * s * float(torch.diagonal(p1[0].detach()).sum()) / 2.0
        assert float(dl_ds) > 0.0, (s, float(dl_ds))
        assert abs(float(dl_ds) - want) <= 0.2 * want, (s, float(dl_ds), want)


def test_lna_boundary_propagates_over_the_segment_length_and_not_the_observation_lag() -> None:
    r"""``L = K^{-1} (t1 - t0)`` is the whole content of the boundary level.

    ADDED AFTER A MUTATION SURVIVED.  Dropping the ``* stride`` from
    ``super().__call__(..., z_obs[::stride], lag * stride)`` -- i.e. subsampling the grid to the
    ``K`` shooting boundaries but propagating the LNA over one *observation* interval instead
    of over the segment -- passed all 148 tests of the relevant files.  The class's registered
    reason for existing is that ``K`` sets ``L`` and ``L`` sets the bias (+7.7% at ``L = 0.2``
    against +201% at ``L = 2.5``), so a version that never reads ``L`` is not a weaker version
    of this level, it is a different and wrong one -- and the class-vs-value test above cannot
    see it, because both variants score ``K`` densities and differ from the interval-wise arm.

    Two assertions.  (i) The boundary form **is** the interval-wise form on the subsampled grid
    at span ``lag * stride``, bit for bit -- it is literally that call, and pinning it there is
    what makes ``L`` visible.  (ii) The mutation's value is far away, so (i) is not a
    coincidence of this rig.  Plus the docstring's own sanity anchor: at ``K = n_obs - 1`` the
    stride is 1 and the two levels must coincide exactly.
    """
    from mpinde.sde.losses.continuity import LNABoundaryContinuity

    n_obs, lag, dt = 9, 0.1, 0.02
    z = torch.zeros(n_obs, 32, 2)
    z[0] = torch.randn(32, 2, generator=_gen(303))
    for k in range(1, n_obs):
        z[k] = z[k - 1] * 1.1 + 0.2 + torch.randn(32, 2, generator=_gen(303 + k)) * 0.15

    drift = _LinearDrift(torch.tensor([[-0.9, 0.3], [0.1, -0.5]]), torch.zeros(2))
    diff = _ConstDiffusion(_G_ASYM)

    for k_seg in (4, 8):
        stride = (n_obs - 1) // k_seg
        got = float(
            LNABoundaryContinuity(dt=dt, n_segments=k_seg)(drift, diff, z, lag).detach()
        )
        want = float(
            LNAContinuity(dt=dt)(drift, diff, z[::stride], lag * stride).detach()
        )
        assert abs(got - want) <= 32 * EPS * max(1.0, abs(want)), (k_seg, got, want)

        if stride > 1:  # (ii) the unscaled-lag variant is a different number entirely
            # measured at K = 4 (stride 2): 18.874944 against 28.697706, a gap of 9.822761
            wrong = float(LNAContinuity(dt=dt)(drift, diff, z[::stride], lag).detach())
            assert abs(got - wrong) > 1.0, (k_seg, got, wrong)

    # The docstring's sanity anchor: stride 1 makes the two levels the same object's output.
    full = float(LNAContinuity(dt=dt)(drift, diff, z, lag).detach())
    boundary_1 = float(
        LNABoundaryContinuity(dt=dt, n_segments=n_obs - 1)(drift, diff, z, lag).detach()
    )
    assert boundary_1 == full, (boundary_1, full)


def test_lna_at_the_config_default_segment_length_inflates_the_recovered_sigma() -> None:
    """T15.  THE PILOT GUARD, and it asserts a **failure**.

    ``CoreConfig`` has ``t0 = 0``, ``t1 = 10``, ``mic_num_segments = 4``, i.e. a segment
    length ``L = 2.5``.  On a nonlinear system the LNA covariance under-predicts the true
    segment-end spread at that ``L``, and the only knob available to close the gap is ``g``:
    the term does **not** collapse ``g_phi``, it *inflates* it, and would report a ``sigma``
    several times too large as noise recovery.

    Asserted here on §5 Tier 1 (``DoubleWell2D``): at ``L = 2.5`` the gradient at the true
    diffusion is significantly negative (the loss wants a larger ``sigma``) and ``s* > 2``;
    at ``L = 0.1`` -- one observation interval, the interval-wise formulation -- the same
    statistic is within a few percent of 1.  If a test ever claims "LNA recovers sigma on
    Tier 1 at K = 4", that test is wrong.
    """
    torch.manual_seed(0)
    sigma_true = 0.5
    system = DoubleWell2D(sigma_true).to(dtype=torch.float64)
    z0 = torch.tensor([[0.6, 0.3]], dtype=torch.float64)
    sigma = torch.eye(2, dtype=torch.float64) * sigma_true

    results = {}
    for span, h_mc, n in ((2.5, 0.002, 4000), (0.1, 0.002, 4000)):
        g = _gen(41)
        z = z0.expand(n, 2).clone()
        n_steps = round(span / h_mc)
        t0 = torch.zeros(())
        for _ in range(n_steps):
            dw = torch.randn(n, 2, generator=g) * math.sqrt(h_mc)
            z = z + system.drift(t0, z) * h_mc + sigma_true * dw
        grad1, se, s_star = _lna_scale_stats(
            system.drift, sigma, z0.expand(n, 2), z, span, 0.01
        )
        results[span] = (grad1, se, s_star)

    grad_long, se_long, s_long = results[2.5]
    assert grad_long < -K_SIGMA * se_long, results[2.5]
    assert s_long > 2.0, results[2.5]

    _grad_short, _se_short, s_short = results[0.1]
    assert abs(s_short - 1.0) < 0.10, results[0.1]


# ---------------------------------------------------------------------------
# D. Wiring: the objective assembly and the NotImplementedError machinery
# ---------------------------------------------------------------------------


def test_the_implemented_levels_are_exactly_those_train_can_build() -> None:
    """The ``_check_implemented`` map lists exactly the levels :func:`train` constructs.

    A missing level must still raise with its pointer -- a silently substituted objective
    would make the ledger row describe a run that never happened (§8.1).

    **And the tuple is not self-certifying.**  ``"drift_diffusion"`` and ``"lna_boundary"``
    both sat in ``_IMPLEMENTED`` while ``train`` built the ``"drift"`` / ``"lna"`` objective
    for them.  This test therefore asserts the *contents* of the tuple and
    ``tests/test_physics_anchors.py`` / :func:`test_lna_boundary_builds_the_boundary_term`
    assert what ``train`` does with each entry; neither is sufficient alone.
    """
    from mpinde.sde.train import _IMPLEMENTED, _NOT_IMPLEMENTED, _check_implemented

    assert set(_IMPLEMENTED["data_loss"]) == {"pathwise_mse", "em_nll", "ozaki"}
    assert set(_IMPLEMENTED["continuity_loss"]) == {"pointwise", "lna", "lna_boundary"}
    assert set(_IMPLEMENTED["physics_anchor"]) == {"drift", "drift_diffusion"}
    assert "em_nll" not in _NOT_IMPLEMENTED["data_loss"]
    assert "lna" not in _NOT_IMPLEMENTED["continuity_loss"]
    assert "drift_diffusion" not in _NOT_IMPLEMENTED["physics_anchor"]

    _check_implemented("data_loss", "em_nll")
    _check_implemented("data_loss", "ozaki")
    _check_implemented("continuity_loss", "lna")
    _check_implemented("continuity_loss", "lna_boundary")
    _check_implemented("physics_anchor", "drift_diffusion")
    for field, value in (
        ("data_loss", "sig_kernel"),
        ("data_loss", "mmd"),
        ("continuity_loss", "w2"),
        ("continuity_loss", "mmd"),
        ("physics_anchor", "fokker_planck"),
        ("physics_anchor", "martingale"),
    ):
        with pytest.raises(NotImplementedError, match="planned but not implemented"):
            _check_implemented(field, value)
    with pytest.raises(NotImplementedError, match="not a known"):
        _check_implemented("data_loss", "nonsense")


def _train_cfg(name: str, data_loss: str, cont_loss: str, *, epochs: int, lam: float):
    """The ``sde/train`` smoke config of ``tests/test_sde_train.py``, with the objective swapped.

    ``t1 = 0.8`` at ``dt_obs = 0.1`` gives ``n_obs = 9``, i.e. 8 intervals divisible by
    ``K = 4``; ``dt = 0.02`` and the ``[-0.6, 0.6]^2`` box are the double well's Euler-Maruyama
    stability constraints, not taste (§4 F12).
    """
    from dataclasses import replace

    from mpinde.core.config import CoreConfig, EvalConfig, RunConfig, SDEConfig

    return RunConfig(
        name=name,
        method="MPINeuralSDE",
        system="double_well_2d",
        notes="Wave-1 objective wiring; not a result.",
        core=replace(
            CoreConfig(),
            seed=0,
            epochs=epochs,
            t1=0.8,
            dt=0.02,
            dt_obs=0.1,
            mic_batch=16,
            hidden=16,
            layers=2,
            lr=3e-3,
            ic_low=(-0.6, -0.6),
            ic_high=(0.6, 0.6),
        ),
        sde=replace(
            SDEConfig(),
            data_loss=data_loss,
            continuity_loss=cont_loss,
            lambda_cont=lam,
            g_hidden=16,
            g_layers=2,
        ),
        eval=replace(EvalConfig(), n_ics=8),
    )


def _train(method: str, cfg, tmp_path, monkeypatch=None):
    """Run ``sde.train.train`` into ``tmp_path``; optionally counting solver calls."""
    from mpinde.core.ledger import open_run
    from mpinde.sde.train import train
    from mpinde.systems.sde.double_well_2d import DoubleWell2D

    with open_run(cfg, root=tmp_path / "runs", ledger=tmp_path / "ledger.md") as run:
        return train(method, DoubleWell2D(0.5), cfg, run=run, snr_every=0)


def test_em_nll_and_lna_perform_no_model_rollout_in_the_training_loop(tmp_path, monkeypatch):
    """The "needs no rollout" claim, **counted in the loop** rather than assumed.

    ``SDESolver.integrate`` is counted over a whole run.  A 12-epoch ``NeuralSDE+MIC`` run
    makes, unavoidably, ``1`` validation ground truth + ``1`` quadratic-variation batch +
    ``12`` per-epoch ground truths + ``12`` validation predictions = **26** integrations.
    Anything above that is the model's own training rollout.

    Measured, same config, same seed::

        pathwise_mse + pointwise   74 calls   (26 + 12 epochs x K=4 MIC segments)
        em_nll       + lna         26 calls   (no model rollout at all)

    and with the physics anchor on (``method="MPINeuralSDE"``) ``em_nll + lna`` is back to
    **74**, because ``DriftResidual``'s ``pred`` collocation set is half of the symmetric
    residual (§2).  That second arm is what makes this test non-vacuous: it shows the skip is
    conditional on what the objective needs and not an unconditional deletion.
    """
    from mpinde.sde import solvers as solvers_mod

    calls = {"n": 0}
    original = solvers_mod.SDESolver.integrate

    def counting(self, sde, z0, ts, *, bm=None):
        calls["n"] += 1
        return original(self, sde, z0, ts, bm=bm)

    monkeypatch.setattr(solvers_mod.SDESolver, "integrate", counting)

    baseline = 1 + 1 + 12 + 12
    for method, data_loss, cont, want in (
        ("NeuralSDE+MIC", "pathwise_mse", "pointwise", baseline + 12 * 4),
        ("NeuralSDE+MIC", "em_nll", "lna", baseline),
        # "ozaki" + "lna" is refused (known issue G20 -- the two terms are one term), so the
        # A2 arm is counted at the registered second continuity level, which is also the one
        # that keeps the MIC axis live.  It still takes no model rollout.
        ("NeuralSDE+MIC", "ozaki", "lna_boundary", baseline),
        ("MPINeuralSDE", "em_nll", "lna", baseline + 12 * 4),
    ):
        calls["n"] = 0
        cfg = _train_cfg(f"rollout-{method}-{data_loss}", data_loss, cont, epochs=12, lam=1.0)
        res = _train(method, cfg, tmp_path / f"{method}-{data_loss}-{cont}")
        assert calls["n"] == want, (method, data_loss, cont, calls["n"], want)
        # the mandatory §4 F2 curve is complete whatever the objective is
        assert len(res.g_norm_trajectory) == 12
        assert all(v >= res.g_norm_floor for v in res.g_norm_trajectory)


def test_lna_continuity_holds_g_phi_up_where_pointwise_drags_it_down(tmp_path):
    """approach family C, the claim route C1 exists to make -- **same seed, same data loss,
    only the continuity term differs**.

    ``lambda_cont = 50`` so the continuity term, rather than the data term, is what decides
    ``g_phi``; the data loss is ``pathwise_mse`` in both arms, i.e. the §4 F1 failure that
    also pushes ``g_phi`` down, so the continuity term is being asked to hold against it.

    Measured, seed 0, 500 epochs (this test asserts the 120-epoch prefix, which is where the
    separation is already unambiguous)::

        data=pathwise_mse cont=pointwise   g_norm 0.71187 -> 0.55439  (min 0.50278)
        data=pathwise_mse cont=lna         g_norm 0.71187 -> 0.68926  (min 0.66790)

    and with ``data_loss="em_nll"`` in both arms, 0.59841 vs 0.68769.  The LNA arm's curve
    **turns around** -- it has an interior stationary point, which is the strictly-proper
    scoring rule in the training loop -- while the pointwise arm's does not.

    **What this does NOT show, stated plainly:** neither arm reaches
    ``collapse_verdict(...).collapsed`` at this budget (12-16 epochs of half-life against a
    500-epoch run), so this is a difference in *downward pressure*, not a demonstration of a
    completed collapse.  The collapse mechanism itself is proven at the gradient level by
    ``test_pointwise_continuity_pushes_the_diffusion_down_at_every_scale``, which shows the
    pointwise term has ``dL/ds > 0`` at every ``s`` and therefore no stationary point at all.
    """
    traces = {}
    for cont in ("pointwise", "lna"):
        cfg = _train_cfg(f"contrast-{cont}", "pathwise_mse", cont, epochs=120, lam=50.0)
        res = _train("NeuralSDE+MIC", cfg, tmp_path / cont)
        traces[cont] = (res.g_norm_trajectory, res.g_norm_floor)

    pw, floor = traces["pointwise"]
    ln, _ = traces["lna"]
    assert pw[0] == ln[0], "the two arms must start from the same QV-initialised g_phi"
    # the pointwise arm falls further, and by a factor, not a rounding
    assert (pw[0] - min(pw)) > 2.0 * (ln[0] - min(ln)), (pw[0], min(pw), min(ln))
    assert min(ln) > min(pw)
    # neither is at the floor: this is pressure, not a completed collapse
    assert min(ln) > 100 * floor and min(pw) > 100 * floor


def test_train_passes_the_observation_interval_to_both_new_losses(tmp_path, monkeypatch):
    """The two arguments a wrong value of which is silently a different objective.

    * ``EulerMaruyamaNLL(dt=...)`` must receive ``dt_obs`` (the *sampling* interval of the
      supervised data), never ``cfg.core.dt`` (the solver step).  At the defaults those differ
      by 5x here and 10x in ``CoreConfig``, and the recovered diffusion scales with the ratio
      -- the same trap ``nets.quadratic_variation_init`` documents for the QV estimator.
    * ``LNAContinuity`` must be *called* with ``lag = dt_obs`` (interval-wise) and constructed
      with the solver step as its propagation step.  Swapping the two is invisible in every
      value and changes what the term scores.

    Nothing else in the suite reads either argument, so they are recorded here at the call
    site rather than inferred.
    """
    import mpinde.sde.train as train_mod

    seen: dict[str, float] = {}
    real_em, real_lna = train_mod.EulerMaruyamaNLL, train_mod.LNAContinuity

    class _EM(real_em):  # type: ignore[misc, valid-type]
        def __init__(self, *, dt: float) -> None:
            seen["em_dt"] = dt
            super().__init__(dt=dt)

    class _LNA(real_lna):  # type: ignore[misc, valid-type]
        def __init__(self, *, dt: float) -> None:
            seen["lna_dt"] = dt
            super().__init__(dt=dt)

        def __call__(self, drift, diffusion, z_obs, lag):
            seen["lna_lag"] = lag
            return super().__call__(drift, diffusion, z_obs, lag)

    monkeypatch.setattr(train_mod, "EulerMaruyamaNLL", _EM)
    monkeypatch.setattr(train_mod, "LNAContinuity", _LNA)

    cfg = _train_cfg("wiring", "em_nll", "lna", epochs=6, lam=1.0)
    _train("NeuralSDE+MIC", cfg, tmp_path)

    assert seen["em_dt"] == pytest.approx(cfg.core.dt_obs), seen
    assert seen["lna_lag"] == pytest.approx(cfg.core.dt_obs), seen
    assert seen["lna_dt"] == pytest.approx(cfg.core.dt), seen
    # and the two are genuinely different numbers on this config, so the check is not vacuous
    assert cfg.core.dt != cfg.core.dt_obs


def test_ozaki_builds_the_local_linearization_objective_and_gets_both_time_scales(
    tmp_path, monkeypatch
) -> None:
    """``data_loss="ozaki"`` must build :class:`LocalLinearizationNLL`, with **two** time
    scales, and must not fall through to :class:`EulerMaruyamaNLL`.

    Registered a priori against the §8.1 defect this repository has already shipped: the data
    loss was assembled as ``PathwiseMSE if ... == "pathwise_mse" else EulerMaruyamaNLL(...)``,
    so adding ``"ozaki"`` to ``_IMPLEMENTED`` without a third branch would have trained A1
    under an A2 config hash, run directory and ledger row -- exactly what
    :func:`test_lna_boundary_builds_the_boundary_term_and_scores_k_segments` was written after.

    Three assertions, and each fails a different mistake: the constructed **class** (an
    ``else`` fallthrough), ``dt == dt_obs`` (the span it propagates across -- the solver step
    here would shrink the recovered diffusion by their ratio), and ``sub_dt == cfg.core.dt``
    (the step it propagates *with* -- ``sub_dt = dt`` is silently A1 again, per
    :func:`test_ozaki_at_one_substep_is_exactly_the_euler_maruyama_loss`).  The two are
    different numbers on this config, asserted, so none of it is vacuous.
    """
    import mpinde.sde.train as train_mod
    from mpinde.sde.losses.data_ import LocalLinearizationNLL as _Real

    built: list[object] = []
    seen: dict[str, float] = {}

    class _Spy(_Real):  # type: ignore[misc, valid-type]
        def __init__(self, *, dt: float, sub_dt: float | None = None) -> None:
            super().__init__(dt=dt, sub_dt=sub_dt)
            seen["dt"], seen["sub_dt"] = self.dt, self.sub_dt
            built.append(self)

    def _no_em(**kwargs):
        raise AssertionError(f"train built an EulerMaruyamaNLL for data_loss='ozaki': {kwargs}")

    monkeypatch.setattr(train_mod, "LocalLinearizationNLL", _Spy)
    monkeypatch.setattr(train_mod, "EulerMaruyamaNLL", _no_em)

    # "lna_boundary", not the "lna" default: "ozaki" + "lna" is refused because the two terms
    # are then the same tensor (known issue G20).  The wiring under test is unaffected.
    cfg = _train_cfg("ozaki-wiring", "ozaki", "lna_boundary", epochs=6, lam=1.0)
    _train("NeuralSDE+MIC", cfg, tmp_path)

    assert built and isinstance(built[0], _Real), built
    assert seen["dt"] == pytest.approx(cfg.core.dt_obs), seen
    assert seen["sub_dt"] == pytest.approx(cfg.core.dt), seen
    assert cfg.core.dt != cfg.core.dt_obs


def test_lna_continuity_covers_every_observation_interval(tmp_path) -> None:
    r"""``train`` must hand the continuity term the **whole** observation grid.

    ADDED AFTER A MUTATION SURVIVED.  Replacing ``cont_loss(net.drift, net.diffusion, gt, lag)``
    with ``cont_loss(..., gt[:2], lag)`` -- one observation interval out of ``n_obs - 1``
    instead of all of them -- passed the entire suite, because the term was pinned only through
    its ``lag`` **argument** (``test_train_passes_the_observation_interval_to_both_new_losses``)
    and never through its **coverage**.  An argument's value can be pinned while the tensor it
    is paired with is clobbered on the line above.

    Two assertions, and the second is what makes the first non-vacuous: the tensor arriving at
    the term has ``n_obs`` time points, **and** scoring only its first interval is a
    numerically different objective on this very rig -- measured at the first call of this
    config, ``-0.961454`` over the whole grid against ``-0.524542`` over the first interval,
    a gap of 0.436912 nats -- so the shape check is pinning something that moves.
    """
    import mpinde.sde.train as train_mod

    seen: dict[str, float] = {}
    real_call = train_mod.LNAContinuity.__call__

    def spy(self, drift, diffusion, z_obs, lag):
        out = real_call(self, drift, diffusion, z_obs, lag)
        seen.setdefault("n_points", float(z_obs.shape[0]))
        seen.setdefault("full", float(out.detach()))
        seen.setdefault(
            "first_interval",
            float(real_call(self, drift, diffusion, z_obs[:2], lag).detach()),
        )
        return out

    cfg = _train_cfg("coverage", "em_nll", "lna", epochs=6, lam=1.0)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(train_mod.LNAContinuity, "__call__", spy)
        _train("NeuralSDE+MIC", cfg, tmp_path)

    assert seen, "the continuity term was never called"
    assert seen["n_points"] == float(cfg.core.n_obs), seen
    assert abs(seen["full"] - seen["first_interval"]) > 1e-2, seen


def test_em_nll_scores_every_transition_of_a_long_trajectory() -> None:
    r"""The loss's entire data content: the reduction over ``T`` **and** ``B``.

    ADDED AFTER A MUTATION SURVIVED.  Replacing ``traj[:-1] / traj[1:]`` with
    ``traj[:1] / traj[1:2]`` -- i.e. scoring only the first transition pair instead of all
    ``(T-1) x B`` -- passed the entire 394-test suite, because **every** rig in this file
    builds ``torch.stack([z0, z1])``, and at ``T = 2`` the mutation is the identity.  A test
    file whose fixtures are all ``T = 2`` cannot see a reduction bug, and this is the rig that
    can.

    Rig: ``T = 9`` (the smoke config's own ``n_obs``), ``B = 64``, a **state-dependent**
    diffusion and a non-zero drift, and a trajectory whose slices differ from one another --
    so the mean over all transitions is not the first transition's value.  Both are asserted:
    the loss equals the explicit mean over all ``(T-1) x B`` transitions to ``32 eps``, and the
    mutation's value is 4.383228 nats away from it (8.376892 against 12.760120), fifteen orders
    above that agreement.  Dropping the *batch* axis instead moves it by 3.337720.
    """
    dt, t_len, b = 0.05, 9, 64
    g = _gen(77)
    z = torch.zeros(t_len, b, 2)
    z[0] = torch.randn(b, 2, generator=g)
    for k in range(1, t_len):
        # a drifting, spreading trajectory: consecutive slices are genuinely different states
        z[k] = z[k - 1] * 1.15 + 0.35 + torch.randn(b, 2, generator=g) * 0.25

    drift = _LinearDrift(torch.tensor([[-0.7, 0.2], [0.0, -0.4]]), torch.zeros(2))

    class _StateDependent(torch.nn.Module):
        def forward(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
            del t
            return 0.3 + 0.5 * z.abs()

    diff = _StateDependent()
    got = float(EulerMaruyamaNLL(dt=dt)(drift, diff, z).detach())

    # The reference: every consecutive pair over both T and B, reduced once.
    z0 = z[:-1].reshape(-1, 2)
    z1 = z[1:].reshape(-1, 2)
    resid = z1 - z0 - drift(torch.zeros(()), z0) * dt
    want = float(_direct_nll(resid, torch.diag_embed(diff(None, z0) ** 2) * dt).mean().detach())
    assert abs(got - want) <= 32 * EPS * abs(want), (got, want)

    # Non-vacuity: the mutation's value is nowhere near it, so the identity above is pinning
    # the reduction and not a coincidence of this rig.
    first_only = float(EulerMaruyamaNLL(dt=dt)(drift, diff, z[:2]).detach())
    assert abs(first_only - got) > 1.0, (first_only, got)

    # ... and the reduction is over T as well as B: dropping the *batch* axis moves it too.
    one_path = float(EulerMaruyamaNLL(dt=dt)(drift, diff, z[:, :1]).detach())
    assert abs(one_path - got) > 1e-3, (one_path, got)


def test_lna_boundary_builds_the_boundary_term_and_scores_k_segments() -> None:
    """``continuity_loss="lna_boundary"`` must build :class:`LNABoundaryContinuity`.

    ADDED BECAUSE IT DID NOT.  ``train`` had ``PointwiseContinuity() if ... == "pointwise"
    else LNAContinuity(dt=core.dt)``, so ``"lna_boundary"`` silently trained the interval-wise
    term while the config hash, the run directory and the ledger row all said otherwise
    (§8.1).  The class existed, was registered in ``_IMPLEMENTED``, and had no caller.

    Asserted on the object ``train`` constructed (its type and its ``n_segments``) *and* on the
    value, which must differ from the interval-wise arm: at ``K = 4`` on the smoke grid the
    boundary form scores 4 spans of ``L = 0.2`` where ``lna`` scores 8 of ``0.1``, and the LNA
    bias grows with ``L``, so they are different numbers as well as different objects.
    """
    import mpinde.sde.train as train_mod
    from mpinde.sde.losses.continuity import LNABoundaryContinuity

    built: list[object] = []
    real_ctor = train_mod.LNABoundaryContinuity

    class _Spy(real_ctor):  # type: ignore[misc, valid-type]
        def __init__(self, *, dt: float, n_segments: int) -> None:
            super().__init__(dt=dt, n_segments=n_segments)
            built.append(self)

    values: dict[str, float] = {}
    real_call = LNABoundaryContinuity.__call__

    def spy_call(self, drift, diffusion, z_obs, lag):
        out = real_call(self, drift, diffusion, z_obs, lag)
        values.setdefault("boundary", float(out.detach()))
        values.setdefault("interval", float(LNAContinuity.__call__(
            self, drift, diffusion, z_obs, lag
        ).detach()))
        return out

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(train_mod, "LNABoundaryContinuity", _Spy)
        mp.setattr(LNABoundaryContinuity, "__call__", spy_call)
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _train_cfg("boundary", "em_nll", "lna_boundary", epochs=6, lam=1.0)
            _train("NeuralSDE+MIC", cfg, __import__("pathlib").Path(tmp))

    assert built, "train built no LNABoundaryContinuity for continuity_loss='lna_boundary'"
    assert isinstance(built[0], LNABoundaryContinuity)
    assert built[0].n_segments == 4
    # different objective, not merely a different class
    assert abs(values["boundary"] - values["interval"]) > 1e-3, values


def test_em_nll_evaluates_the_diffusion_at_the_left_endpoint() -> None:
    """The Ito transition model reads ``g`` at ``z_k``, never at ``z_{k+1}``.

    ADDED AFTER A MUTATION SURVIVED.  Swapping ``diffusion(t0, z0)`` for
    ``diffusion(t0, z1)`` in :class:`EulerMaruyamaNLL` passed every other test in this file,
    because every exact-identity rig above uses a **constant** diffusion, for which the two
    endpoints are the same number.  With state-dependent ``g`` they are not, and the swap is
    not a rounding difference: it is a different scheme (the covariance would depend on the
    very variable being scored, so the expression stops being a transition density and, for
    multiplicative noise, identifies a different drift -- ``core.protocols`` Convention 2).

    Measured gap on this rig: the two candidates differ by 0.4643 nats per transition, so the
    ``> 1e-3`` separation below is three orders of magnitude above the 32-ULP agreement.
    """
    dt = 0.05
    n = 800
    z0 = torch.randn(n, 2, generator=_gen(51))
    z1 = z0 + torch.randn(n, 2, generator=_gen(52)) * 0.3
    traj = torch.stack([z0, z1])

    class _StateDependent(torch.nn.Module):
        """``g(z) = diag(0.3 + 0.5 |z|)`` -- multiplicative, so the endpoints disagree."""

        def forward(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
            del t
            return 0.3 + 0.5 * z.abs()

    got = EulerMaruyamaNLL(dt=dt)(
        _LinearDrift(torch.zeros(2, 2), torch.zeros(2)), _StateDependent(), traj
    )
    left = _direct_nll(z1 - z0, torch.diag_embed((0.3 + 0.5 * z0.abs()) ** 2) * dt).mean()
    right = _direct_nll(z1 - z0, torch.diag_embed((0.3 + 0.5 * z1.abs()) ** 2) * dt).mean()

    assert abs(float(got.detach() - left)) <= 32 * EPS * abs(float(left))
    assert abs(float(left - right)) > 1e-3, float(left - right)
