r"""The F11 (ii) drift--diffusion coupling anchors, and ``physics_anchor="drift_diffusion"``.

Paper section: §3 (where the novelty lives), §4 F11 (ii), §4 F2 (variance collapse), §9
(circularity and metric gaming), pilot rule P3.

Two things are under test and they are not the same thing:

1. the **residuals** -- :class:`~mpinde.sde.losses.physics.FluctuationDissipation` and
   :class:`~mpinde.sde.losses.physics.CLEConsistency` -- against closed forms;
2. the **wiring** -- that ``cfg.sde.physics_anchor="drift_diffusion"`` causes a coupling term
   to be built, evaluated, weighted and back-propagated, and that the alternative is a
   measurably different objective rather than a different run directory.

(2) is here because it was *not* true when this file was written.  ``"drift_diffusion"`` and
``"lna_boundary"`` were both listed in ``sde.train._IMPLEMENTED``, and both trained the
``"drift"`` / ``"lna"`` objective instead: ``_build_coupling`` had no caller, ``_terms`` took a
``coupling_loss`` it never read, ``FluctuationDissipation.from_covariance`` raised
``TypeError`` on every call, and the ``lambda_diff_coupling == 0`` guard was dead because
``"coupling"`` never entered ``names``.  Every one of those survived a 394-test suite.  The
lesson this file is built around: **a level in an "implemented" tuple is a claim about what
``train`` builds, and only a test that reads what was built can hold it.**

Rig: float64 (autouse fixture, as ``tests/test_cle.py``), so every "exact identity" tolerance
below is a multiple of ``EPS = 2.2e-16``.  Tolerances are ULP counts, closed forms, or
Monte-Carlo standard errors computed from the sample; none was obtained by running the test
and reading a number off it.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from mpinde.core.nets import (
    CholeskyDiffusion,
    DiagonalDiffusion,
    RectangularDiffusion,
    ScalarDiffusion,
)
from mpinde.sde.losses.data_ import gaussian_nll
from mpinde.sde.losses.physics import (
    CLEConsistency,
    FluctuationDissipation,
    _covariance,
)
from mpinde.sde.model import MPINeuralSDE
from mpinde.systems.sde.chemical_langevin import (
    Brusselator,
    Schlogl,
    cle_residual,
    diffusion_from_drift,
)
from mpinde.systems.sde.double_well_2d import DoubleWell2D

#: float64 machine epsilon.
EPS = float(np.finfo(np.float64).eps)

#: The zero-floor of a squared NNLS residual whose right-hand side is exact to ``~eps ||b||``.
#: ``rho^2`` at the truth is ``~1e-28``, **never** ``0.0``; a threshold search written against
#: ``> 0.0`` measures round-off and returns the opposite of the truth.
ZERO2 = (10.0 * EPS) ** 2

#: Bonferroni constant, identical to ``tests/test_gate1_ou.py::K_SIGMA``.  Not re-derived.
K_SIGMA = 4.0


@pytest.fixture(autouse=True)
def _float64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _random_orthogonal(m: int, seed: int) -> torch.Tensor:
    """A Haar-ish ``Q in O(m)`` from a QR of a Gaussian matrix."""
    q, r = torch.linalg.qr(torch.randn(m, m, generator=_gen(seed), dtype=torch.float64))
    return q * torch.sign(torch.diagonal(r))


def _true_pair(system, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(f, C)`` of a :class:`ChemicalLangevin` at states ``x``, both exact."""
    t0 = torch.zeros(())
    return system.drift(t0, x), system.diffusion_covariance(t0, x)


#: Five Schlogl states spanning the registered Tier-3 IC box ``[0.05, 5.0]``, including its
#: left edge (where ``h_1`` is exactly zero) and both macroscopic roots.
_SCHLOGL_STATES = torch.tensor([[0.05], [0.2141], [1.0386], [3.7473], [5.0]], dtype=torch.float64)

#: Brusselator states: the deterministic fixed point, and four off it.
_BRUSS_STATES = torch.tensor(
    [[1.0, 1.7], [0.5, 2.5], [1.5, 1.0], [2.0, 2.0], [0.2, 0.4]], dtype=torch.float64
)


# ---------------------------------------------------------------------------
# A. Only ``g g^T`` is scored.  The gauge is not.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("m", [4, 6])
def test_both_coupling_residuals_are_invariant_under_the_channel_gauge(m: int) -> None:
    r"""T1.  ``g -> g Q`` for ``Q in O(M)`` is the **same law**, so it must be the same loss.

    ``(gQ)(gQ)^T = g g^T`` exactly, so any function of the covariance is invariant; both
    residuals here read :func:`_covariance` and nothing else.  A residual scoring the factor
    entrywise would instead be measuring a 6-parameter gauge on a 1-parameter identifiable
    object (Tier 3 is ``D = 1``, ``M = 4``).

    Tolerance, derived: ``C = g g^T`` is a sum of ``M`` products, so forming ``gQ`` first
    perturbs ``C`` entrywise by at most ``(2M + 1) eps max|C|``; ``rho^2`` is Lipschitz in
    ``b`` with constant ``2||b||``, giving ``|drho^2| <= 4 (2M + 1) eps max|C| ||b||``.  At
    ``M = 4`` on these states that is ``~5e-15``; asserted at ``1e-12``, 200x headroom.

    **Non-vacuity, in this same test, twice over.**  "Both are equal" is passed by a residual
    that never reads ``g`` at all, and by one returning a constant.  So the test also asserts
    (a) the *entrywise* ``||g - gQ||_F^2`` on the same pair is large -- the size of the error a
    gauge-scoring residual would invent -- and (b) the residual is **not** constant: a
    genuinely different covariance moves it by more than any tolerance here.
    """
    system = Schlogl()
    x = _SCHLOGL_STATES
    f, c_true = _true_pair(system, x)
    # A factor realising c_true with M channels; the first D columns carry it.
    g = torch.zeros(x.shape[0], 1, m, dtype=torch.float64)
    g[:, 0, 0] = torch.linalg.cholesky(c_true)[:, 0, 0]
    g = g + 0.0  # keep it a plain tensor
    q = _random_orthogonal(m, seed=7)
    gq = g @ q

    assert torch.allclose(_covariance(g), _covariance(gq), atol=1e-14, rtol=0.0)

    om = float(system.omega)
    r_g = cle_residual(system.stoichiometry, f, _covariance(g), om)
    r_gq = cle_residual(system.stoichiometry, f, _covariance(gq), om)
    assert float((r_g - r_gq).abs().max()) <= 1e-12, (r_g, r_gq)

    # FDT, same pair, against an arbitrary positive-definite target.
    fdt = FluctuationDissipation.from_covariance(torch.eye(1, dtype=torch.float64) * 0.3)
    d_g = fdt._residual(lambda t, z: g, x)
    d_gq = fdt._residual(lambda t, z: gq, x)
    assert abs(float(d_g - d_gq)) <= 1e-12, (float(d_g), float(d_gq))

    # (a) the entrywise alternative is NOT invariant, by a wide margin.
    entrywise = ((g - gq) ** 2).sum(dim=(-1, -2))
    assert float(entrywise.max()) > 0.1, entrywise

    # (b) neither residual is a constant: halve the covariance and both must move.
    r_half = cle_residual(system.stoichiometry, f, _covariance(g) * 0.02, om)
    assert float((r_half - r_g).abs().max()) > 1e-6, (r_g, r_half)
    d_half = fdt._residual(lambda t, z: g * 0.5, x)
    assert abs(float(d_half - d_g)) > 1e-6, (float(d_g), float(d_half))


def test_both_anchors_average_the_pred_and_true_halves_rather_than_one_of_them() -> None:
    r"""§2 symmetry, pinned on the **value** and not on the call site.

    ``tests/test_physics_anchors.py::test_the_coupling_is_evaluated_symmetrically_over_pred_and_true``
    pins that ``train`` hands the residual two different collocation sets.  That is a
    different claim from "the residual uses both": an implementation returning ``r_pred``
    alone -- the degenerate solution the symmetry exists to block, since at ``f = 0`` every
    noise scale is CLE-feasible and the model can steer its rollout onto a fixed point --
    receives both sets and passes the call-site check unchanged.

    So: ``__call__ == 1/2 (terms[pred] + terms[true])``, on two collocation sets whose halves
    are **measurably different**.  The second assertion is what makes the first non-vacuous:
    on a set where ``r_pred == r_true`` a pred-only implementation is indistinguishable.
    """
    system = Brusselator()
    cle = CLEConsistency(system.stoichiometry, float(system.omega), n_sample=None)
    pred = _BRUSS_STATES
    true = _BRUSS_STATES * 0.5 + 0.1

    c_bad = torch.linalg.cholesky(torch.eye(2, dtype=torch.float64) / float(system.omega))
    diff = _ConstCholesky(c_bad)
    drift = _PerturbedDrift(system, 2)

    total = float(cle(drift, diff, pred, true).detach())
    halves = {k: float(v.detach()) for k, v in cle.terms().items()}
    assert total == pytest.approx(0.5 * (halves["cle_pred"] + halves["cle_true"]), abs=1e-14)
    assert abs(halves["cle_pred"] - halves["cle_true"]) > 1e-6, halves

    fdt = FluctuationDissipation.from_covariance(
        torch.eye(2, dtype=torch.float64) * 0.25, n_sample=None
    )

    class _StateDependent(torch.nn.Module):
        def forward(self, t, z):
            del t
            return torch.diag_embed(0.3 + 0.4 * z.abs())

    g = _StateDependent()
    total_f = float(fdt(g, pred, true).detach())
    halves_f = {k: float(v.detach()) for k, v in fdt.terms().items()}
    assert total_f == pytest.approx(
        0.5 * (halves_f["fdt_pred"] + halves_f["fdt_true"]), abs=1e-14
    )
    assert abs(halves_f["fdt_pred"] - halves_f["fdt_true"]) > 1e-6, halves_f


# ---------------------------------------------------------------------------
# B. FluctuationDissipation: the target, and why it is a log-determinant.
# ---------------------------------------------------------------------------


def test_from_covariance_installs_the_covariance_itself_and_not_its_inverse() -> None:
    """The constructor path ``sde/train.py::_build_coupling`` takes for §5 Tiers 0-1.

    ADDED AFTER TWO DEFECTS SHIPPED UNTESTED.  ``from_covariance`` passed a
    ``_mobility_is_friction=True`` keyword ``__init__`` has never accepted (so *every* call
    raised ``TypeError``), and underneath that it handed ``cov`` in as ``friction``, which
    ``__init__`` inverts -- target ``cov^{-1}``, not ``cov``.  Neither was reachable by any
    test in the suite, because nothing called the coupling anchor at all.

    Asserting only "the call returns" would catch the first defect and not the second, so this
    asserts the installed **value**, on a target whose inverse is nowhere near itself.
    """
    cov = torch.tensor([[0.25, 0.1], [0.1, 0.64]], dtype=torch.float64)
    fdt = FluctuationDissipation.from_covariance(cov)

    assert torch.equal(fdt.target, cov), fdt.target
    # ... and the inverse is a genuinely different matrix, so the check is not vacuous.
    assert float((torch.linalg.inv(cov) - cov).abs().max()) > 1.0

    # D_LD is exactly zero at C = target, and only there.
    d = fdt._residual(
        lambda t, z: torch.linalg.cholesky(cov).expand(z.shape[0], 2, 2), torch.zeros(4, 2)
    )
    assert abs(float(d)) <= 64 * EPS, float(d)


def test_fdt_residual_is_the_log_determinant_divergence_in_closed_form() -> None:
    r"""T-W10.  ``D_LD`` diverges at collapse where a Frobenius residual **saturates**.

    For an isotropic ``C = s^2 C*`` the two candidate residuals are exactly

        ``D_LD(C* || C) = D/s^2 + 2 D log s - D``,
        ``||C - C*||_F^2 = ||C*||_F^2 (1 - s^2)^2``,

    so the Frobenius form is bounded above by ``||C*||_F^2`` for every ``s in [0, 1]`` -- total
    variance collapse costs a *finite* price that any competing term with enough weight simply
    pays, which is §4 F2's entire mechanism.  ``D_LD`` has no such bound.

    Asserted against the closed form to ``256 eps`` relative (a ``tr`` + ``logdet`` of a
    ``D x D`` Cholesky), and the boundedness of the alternative is asserted as an inequality
    over the same sweep -- so an implementation that quietly used the Frobenius form fails on
    the closed form, not on a threshold anyone chose.
    """
    d_dim = 2
    sigma = 0.5
    target = torch.eye(d_dim, dtype=torch.float64) * sigma**2
    fdt = FluctuationDissipation.from_covariance(target)
    frob_bound = float((target**2).sum())

    for s in (1.0, 0.9, 0.5, 0.1, 0.01, 0.001):
        g = torch.eye(d_dim, dtype=torch.float64) * (sigma * s)
        got = float(fdt._residual(lambda t, z, g=g: g.expand(z.shape[0], d_dim, d_dim),
                                  torch.zeros(3, d_dim)))
        want = d_dim / s**2 + 2.0 * d_dim * math.log(s) - d_dim
        assert abs(got - want) <= 256 * EPS * max(1.0, abs(want)), (s, got, want)

        frob = float(((g @ g.T - target) ** 2).sum())
        assert frob <= frob_bound * (1.0 + 1e-12), (s, frob, frob_bound)

    # The two disagree by six orders of magnitude at total collapse: that gap is the claim.
    assert d_dim / 0.001**2 > 1e6 * frob_bound


def test_fdt_residual_is_affine_invariant_where_relative_frobenius_is_not() -> None:
    r"""S3.  ``D_LD(A C* A^T || A C A^T) = D_LD(C* || C)`` for every invertible ``A``.

    This is what makes a fixed ``lambda`` on the term a *modelling* choice rather than a
    **unit** choice: an absolute Frobenius residual scales by ``k^4`` under ``z -> k z`` while
    a drift residual scales by ``k^2``, so the same testbed in mM rather than M reweights them
    against each other by ``10^6``.

    **Non-vacuity closer, in the same test:** relative Frobenius passes the *isotropic* case
    and fails the anisotropic one.  With ``A = diag(1, 10)``, ``C* = I``, ``C = diag(1/2, 1)``
    it shifts by exactly ``-9999/80008`` (SymPy).  Both are asserted, so a test that only ever
    saw ``A = k I`` cannot distinguish the two.
    """
    c_star = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float64)
    c_theta = torch.tensor([[0.5, 0.0], [0.0, 1.0]], dtype=torch.float64)

    def d_ld(star: torch.Tensor, theta: torch.Tensor) -> float:
        fdt = FluctuationDissipation.from_covariance(star)
        chol = torch.linalg.cholesky(theta)
        return float(
            fdt._residual(
                lambda t, z: chol.expand(z.shape[0], 2, 2), torch.zeros(2, 2)
            )
        )

    def rel_frob(star: torch.Tensor, theta: torch.Tensor) -> float:
        return float(((theta - star) ** 2).sum() / (star**2).sum())

    base = d_ld(c_star, c_theta)
    for a in (
        torch.eye(2, dtype=torch.float64) * 3.0,
        torch.diag(torch.tensor([1.0, 10.0], dtype=torch.float64)),
        torch.tensor([[1.0, 2.0], [0.5, 3.0]], dtype=torch.float64),
    ):
        moved = d_ld(a @ c_star @ a.T, a @ c_theta @ a.T)
        assert abs(moved - base) <= 512 * EPS * max(1.0, abs(base)), (a, moved, base)

    # relative Frobenius: invariant under the isotropic A, and shifted by exactly
    # -9999/80008 under diag(1, 10).
    iso = torch.eye(2, dtype=torch.float64) * 3.0
    aniso = torch.diag(torch.tensor([1.0, 10.0], dtype=torch.float64))
    rf_base = rel_frob(c_star, c_theta)
    assert abs(rel_frob(iso @ c_star @ iso.T, iso @ c_theta @ iso.T) - rf_base) <= 64 * EPS
    shift = rel_frob(aniso @ c_star @ aniso.T, aniso @ c_theta @ aniso.T) - rf_base
    assert abs(shift - (-9999.0 / 80008.0)) <= 64 * EPS, shift


def test_fdt_excess_pseudo_likelihood_is_exactly_half_the_log_det_divergence() -> None:
    r"""T4.  The residual is in **nats**, hence commensurable with ``L_data`` (§4 F7).

    At a drift-correct model the excess Euler-Maruyama pseudo-NLL over its own optimum is

        ``E[-log N(dz; f D, C_theta D)] - min = 1/2 D_LD(C* || C_theta)``   (SymPy-exact),

    which is the entire reason the FDT residual is scored in nats and not in squared matrix
    entries.  Checked against the **shipped** :func:`gaussian_nll`, not against a private
    re-derivation.

    Error bar: the per-sample sd is measured from the draw itself and the mean's se is
    ``sd / sqrt(N)``; asserted at ``K_SIGMA = 4`` se.

    **Non-vacuity closer:** an implementation dividing the NLL by ``D`` -- which the JAX
    reference ``mpineuralode/sde/losses.py::em_nll_loss`` does -- leaves the argmin unchanged
    and would pass any "the loss decreases" test.  It fails this identity by exactly a factor
    ``D``, so the identity is run at **both** ``D = 2`` and ``D = 3``: one factor cannot
    absorb both.
    """
    n = 200_000
    for d_dim, seed in ((2, 101), (3, 102)):
        a = torch.randn(d_dim, d_dim, generator=_gen(seed), dtype=torch.float64)
        c_star = a @ a.T + d_dim * torch.eye(d_dim, dtype=torch.float64)
        chol = torch.linalg.cholesky(c_star)
        r = torch.randn(n, d_dim, generator=_gen(seed + 50), dtype=torch.float64) @ chol.T

        for scale in (0.5, 2.0):
            c_theta = scale * c_star
            per_sample = gaussian_nll(r, c_theta.expand(n, d_dim, d_dim)) - gaussian_nll(
                r, c_star.expand(n, d_dim, d_dim)
            )
            excess = float(per_sample.mean())
            se = float(per_sample.std()) / math.sqrt(n)

            ratio = torch.linalg.solve(c_theta, c_star)
            half_d_ld = 0.5 * float(
                torch.trace(ratio) - torch.logdet(ratio) - d_dim
            )
            assert abs(excess - half_d_ld) <= K_SIGMA * se, (d_dim, scale, excess, half_d_ld, se)
            # and the identity is not trivially 0 = 0
            assert half_d_ld > 0.05, (d_dim, scale, half_d_ld)


# ---------------------------------------------------------------------------
# C. CLEConsistency: zero at the truth, and how wide the zero set is.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("preset", ["schlogl", "brusselator"])
def test_cle_residual_is_zero_at_the_truth_and_large_at_gross_violations(preset: str) -> None:
    r"""T2.  ``rho^2(f_true, C_true) = 0``, and the residual is not the constant ``0``.

    Tolerance, derived: ``rho^2`` is a squared NNLS residual whose right-hand side is exact to
    ``~eps ||b||``, so the zero-floor is ``(10 eps)^2 = 4.9e-30`` relative to ``||b||^2``.
    ``rho^2`` at the truth is ``~1e-30``, **never** ``0.0`` -- see :data:`ZERO2`.

    **Non-vacuity, mandatory and in the same test:** a residual returning ``0.0``
    unconditionally passes the first half.  So four gross violations must be *large*, and the
    training path (:func:`cle_residual`) must agree with the audit path
    (:func:`diffusion_from_drift`) -- the cheapest check that neither has drifted from the
    other.
    """
    system, states = (
        (Schlogl(), _SCHLOGL_STATES) if preset == "schlogl" else (Brusselator(), _BRUSS_STATES)
    )
    s, om = system.stoichiometry, float(system.omega)
    f, c = _true_pair(system, states)
    b_sq = (f**2).sum(-1) + om**2 * (c**2).sum((-1, -2))

    rho2 = cle_residual(s, f, c, om)
    assert float((rho2 / b_sq).max()) <= ZERO2, rho2

    # audit path == training path
    _, _, rho = diffusion_from_drift(s, f, om, cov=c)
    assert float((rho2 - rho**2).abs().max()) <= 1e-24, (rho2, rho**2)

    # gross violations -- all four large, none a rounding
    d = states.shape[-1]
    # Shrinkage and the wrong *shape* are violations; inflation is NOT, at any D -- the
    # feasible set is a cone unbounded above, and asserting that a 4x covariance is infeasible
    # would be asserting the opposite of S5/S6.  Hence no inflation entry here.
    violations = {
        "shrink_1e-3": c * 1e-3,
        "isotropic": torch.eye(d, dtype=torch.float64).expand_as(c) / om,
    }
    if d > 1:
        off = c.clone()
        off[:, 0, 1] = 0.0
        off[:, 1, 0] = 0.0
        violations["off_diagonal_to_zero"] = off
        scaled = c.clone()
        scaled[:, 1, 1] = scaled[:, 1, 1] * 4.0
        violations["one_variance_x4"] = scaled
    for name, c_bad in violations.items():
        bad = cle_residual(s, f, c_bad, om)
        assert float(bad.max()) > 1e-3, (name, bad)


def test_the_cone_slack_threshold_matches_its_closed_form_and_spans_two_decades() -> None:
    r"""T3.  The exact isotropic shrink factor at which ``rho^2`` leaves zero.

    With ``D = 1`` the covariance is a scalar and the whole residual is the single inequality
    ``Omega C >= |f|``, so the threshold is exactly ``|f| / (Omega C_true)`` (S5).  That number
    **is** the degeneracy: at Schlogl's high state a model may run at 1/121 of the true
    variance rate with an exactly-zero residual and an exactly-zero gradient.

    Tolerance: bisection to ``2^-40`` plus the :data:`ZERO2` floor; asserted at ``1e-9``.

    **Non-vacuity closers, both required:** (a) the bisection predicate must be
    ``rho^2/||b||^2 > ZERO2`` and not ``> 0.0`` -- ``rho^2`` at the truth is ``~1e-30``, so the
    naive predicate returns a threshold of ``1.0`` at every state, i.e. "no slack at all", the
    exact opposite of the truth; (b) the test asserts one **tight** state (the box's left edge,
    threshold ``>= 0.5``) and one **slack** state (the high root, ``<= 0.01``), so a
    threshold-detector pinned to either end of the range fails.
    """
    system = Schlogl()
    s, om = system.stoichiometry, float(system.omega)
    f, c = _true_pair(system, _SCHLOGL_STATES)

    def leaves_zero(i: int, scale: float) -> bool:
        ci = c[i : i + 1] * scale
        fi = f[i : i + 1]
        b_sq = float((fi**2).sum() + om**2 * (ci**2).sum())
        return float(cle_residual(s, fi, ci, om)) / b_sq > ZERO2

    measured, predicted = [], []
    for i in range(_SCHLOGL_STATES.shape[0]):
        want = float(f[i].abs()) / (om * float(c[i, 0, 0]))
        lo, hi = 0.0, 1.0
        assert leaves_zero(i, 0.0) or want == 0.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if leaves_zero(i, mid):
                lo = mid
            else:
                hi = mid
        measured.append(0.5 * (lo + hi))
        predicted.append(want)
        assert abs(measured[-1] - want) <= 1e-9, (i, measured[-1], want)

    # (b) the range is real: one tight state, one slack state.
    assert max(measured) >= 0.5, measured  # x = 0.05, the box's left edge
    assert min(measured) <= 0.01, measured  # x = 3.7473, the high root: >100x of slack


def test_the_degenerate_model_is_at_zero_residual_and_a_fifth_of_the_true_noise() -> None:
    r"""T9 / §9 metric gaming.  ``rho^2 ~= 0`` is **not** a noise-recovery claim.

    The propensity-cone slack family's lower edge is a fully specified model that the model's
    own drift defines, needing no knowledge of the truth: for ``D = 1``,
    ``C_deg(x) := |f_theta(x)| / Omega``.  It sits at machine-zero residual with zero gradient
    while running far below the truth.

    Both halves are asserted **in one statement**, deliberately: a suite that checks only
    ``rho^2 < 1e-28`` is passed by a model that has collapsed to a fifth of the true noise, and
    reporting that as recovered ``sigma`` is the §9 attack this test exists to block.
    """
    system = Schlogl()
    s, om = system.stoichiometry, float(system.omega)
    x = torch.linspace(0.05, 5.0, 65, dtype=torch.float64).unsqueeze(-1)
    f, c_true = _true_pair(system, x)

    c_deg = (f.abs() / om).unsqueeze(-1)
    b_sq = (f**2).sum(-1) + om**2 * (c_deg**2).sum((-1, -2))
    rho2 = cle_residual(s, f, c_deg, om)

    ratio = (c_deg[:, 0, 0] / c_true[:, 0, 0]).clamp(min=0.0)
    amp = float(c_deg[:, 0, 0].sqrt().mean() / c_true[:, 0, 0].sqrt().mean())

    assert float((rho2 / b_sq).max()) <= ZERO2 and amp < 0.3, (float(rho2.max()), amp)
    assert float(ratio.min()) < 1e-2, float(ratio.min())

    # Inflation is unconstrained in the other direction too: 1e6 x the truth is also feasible.
    big = cle_residual(s, f, c_true * 1e6, om)
    b_big = (f**2).sum(-1) + om**2 * ((c_true * 1e6) ** 2).sum((-1, -2))
    assert float((big / b_big).max()) <= ZERO2, float(big.max())


# ---------------------------------------------------------------------------
# D. The gradient property §3 rests on -- and its complementary negative.
# ---------------------------------------------------------------------------


class _ConstCholesky(torch.nn.Module):
    """``g(t, z) == L`` for a fixed lower-triangular ``L``, held as the only parameter."""

    def __init__(self, chol: torch.Tensor) -> None:
        super().__init__()
        self.l = torch.nn.Parameter(chol.clone())

    def forward(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        del t
        return torch.tril(self.l).expand(z.shape[0], *self.l.shape)


class _PerturbedDrift(torch.nn.Module):
    """``f(t, z) = f_true(z) + eps * (z @ W)`` -- ``W`` is the only theta parameter."""

    def __init__(self, system, d: int, eps: float = 1e-3) -> None:
        super().__init__()
        self.system = system
        self.eps = eps
        self.w = torch.nn.Parameter(torch.zeros(d, d, dtype=torch.float64))

    def forward(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return self.system.drift(t, z) + self.eps * (z @ self.w)


def test_the_coupling_gradient_reaches_phi_and_not_only_theta() -> None:
    r"""T7.  The §3 claim, asserted on the **gradient** and split by parameter group.

    A drift residual is ``f``-only and silent on ``g`` by construction; the coupling's whole
    point is that it moves ``phi``.  "The gradient is non-zero somewhere" is passed trivially,
    because ``d rho^2 / d theta`` is non-zero long before ``d rho^2 / d phi`` is -- so the two
    groups are separated on **one backward pass** and the diffusion gradient is required to
    dominate.  A test summing all parameter gradients cannot tell a drift-only anchor from a
    drift--diffusion one, which is exactly the §3 claim failing silently.

    Rig: Brusselator (``D = 2``, so the cone is 2-dimensional inside the 3-dimensional
    symmetric space and there is a *shape* to constrain), drift held at the truth up to a
    parameter that is zero, covariance wrong in **shape** rather than in scale.
    """
    system = Brusselator()
    anchor = CLEConsistency(system.stoichiometry, float(system.omega), n_sample=None)
    x = _BRUSS_STATES
    _, c_true = _true_pair(system, x)

    # A wrong *shape*: the off-diagonal removed, magnitude untouched.
    c_bad = c_true.mean(0).clone()
    c_bad[0, 1] = c_bad[1, 0] = 0.0
    diff = _ConstCholesky(torch.linalg.cholesky(c_bad))
    drift = _PerturbedDrift(system, 2)

    loss = anchor(drift, diff, x, x)
    loss.backward()
    g_phi = float(diff.l.grad.abs().max())
    g_theta = float(drift.w.grad.abs().max())

    assert float(loss.detach()) > 1e-2, float(loss.detach())
    assert g_phi > 10.0 * g_theta, (g_phi, g_theta)
    # and above the autograd noise floor, not merely above a zero theta gradient
    assert g_phi > 100 * EPS * max(1.0, float(loss.detach()))


def test_the_coupling_gradient_is_zero_on_a_feasible_model_and_the_set_decides() -> None:
    r"""T8 / W3.  The complementary negative: **where** the anchor is evaluated decides.

    At a drift-correct, cone-**feasible** model -- including at half the true noise -- the CLE
    residual's gradient on ``phi`` is exactly zero.  That is S5/S6, not a bug: the zero set is
    a cone with a wide interior (1.8x-399x by state on the Brusselator).

    Consequence for the pilot, and the reason both halves are in one test: over the uniform IC
    box the §3 gradient property holds, and at the deterministic fixed point it is **false**.
    Same model, same anchor, same shrink factor, opposite conclusions.  A gradient test that
    does not name its collocation set is a test of the sampler, so ``ic_sampler`` is
    load-bearing for the §3 claim itself and not only for OOS generalisation -- which must be
    pre-registered before P3 runs or it is a degree of freedom available after the fact.
    """
    system = Brusselator()
    anchor = CLEConsistency(system.stoichiometry, float(system.omega), n_sample=None)

    def phi_grad(states: torch.Tensor, s: float) -> tuple[float, float]:
        _, c_true = _true_pair(system, states)
        scale = torch.nn.Parameter(torch.tensor(float(s), dtype=torch.float64))
        chol = torch.linalg.cholesky(c_true)

        class _Scaled(torch.nn.Module):
            def forward(self, t, z):
                del t, z
                return scale * chol

        drift = _PerturbedDrift(system, 2)
        loss = anchor(drift, _Scaled(), states, states)
        loss.backward()
        return float(scale.grad.abs()), float(loss.detach())

    # (i) the deterministic fixed point: every noise scale is feasible (f = 0 => 0 <= sum h).
    fixed = system.fixed_point().reshape(1, 2)
    g_fixed, l_fixed = phi_grad(fixed, 0.1)
    assert g_fixed < 1e-12, (g_fixed, l_fixed)
    assert l_fixed < 1e-24, l_fixed

    # (ii) a uniform IC box, same shrink factor: the gradient is large.
    box = torch.cartesian_prod(
        torch.linspace(0.05, 3.0, 7, dtype=torch.float64),
        torch.linspace(0.05, 3.0, 7, dtype=torch.float64),
    )
    g_box, l_box = phi_grad(box, 0.1)
    assert g_box > 1.0, (g_box, l_box)

    # The two differ by more than twelve orders of magnitude: that gap IS the finding.
    assert g_box > 1e12 * max(g_fixed, EPS)


# ---------------------------------------------------------------------------
# E. The collapse floor, which the F2 diagnostic compares against.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("d_dim", "m"),
    [(1, 4), (2, 4), (4, 2), (3, 1), (2, 1)],
)
def test_the_collapse_floor_is_sqrt_min_d_m_and_not_sqrt_d(d_dim: int, m: int) -> None:
    r"""T6.  ``inf ||g||_F = sqrt(min(D, M)) * g_min``, exactly.

    Only the ``diag_slots`` entries carry the ``g_min + softplus(.)`` guard and there are
    ``min(D, M)`` of them.  ``sde/train.py`` computed ``sqrt(D) * g_min`` inline until
    2026-07-29, which over-states the floor for ``M < D`` -- so the F2 collapse test compared
    ``E||g_phi||`` against a value the head cannot reach and could never fire.

    **Non-vacuity, and it is the whole point of the parameterisation:** ``(D, M) = (1, 4)`` and
    ``(2, 4)`` -- every shape the registered grid uses -- give **identical** answers under both
    formulas.  The disagreement only appears at ``M < D``, so a test written on the registered
    testbeds alone pins nothing.

    Driving the bias uniformly does not test this either: on
    :class:`~mpinde.core.nets.RectangularDiffusion` that leaves the *off-diagonal* raw slots at
    the fill value, and ``||g||_F`` then measures those and not the floor.  Off-diagonal slots
    go to exactly ``0``, diagonal slots to ``-60`` (``softplus(-60) < 1e-26``).
    """
    head = RectangularDiffusion(d_dim, 8, 2, noise_dim=m, g_min=1e-3)
    with torch.no_grad():
        head.head.weight.zero_()
        head.head.bias.zero_()
        head.head.bias[head.diag_slots] = -60.0

    z = torch.randn(5, d_dim, dtype=torch.float64)
    got = float(head.magnitude(z).detach().max())
    want = math.sqrt(min(d_dim, m)) * head.g_min

    assert abs(got - want) <= 1e-12, (got, want)
    assert head.collapse_floor == pytest.approx(want, rel=0.0, abs=1e-15)
    if m < d_dim:  # the two formulas disagree here, and sqrt(D) is the wrong one
        assert abs(got - math.sqrt(d_dim) * head.g_min) > 1e-4, got

    # An infimum, not a minimum: every finite bias is strictly above it, and the computed
    # norm at raw = -60 can sit one ULP *below* the computed floor.  A `>= floor` check is
    # correct only up to that ULP; an `== floor` check never fires.
    with torch.no_grad():
        head.head.bias[head.diag_slots] = -20.0
    assert float(head.magnitude(z).detach().min()) > want


@pytest.mark.parametrize("cls", [ScalarDiffusion, DiagonalDiffusion, CholeskyDiffusion])
def test_the_square_heads_keep_the_sqrt_d_floor(cls: type) -> None:
    """The three square heads have ``M = D``, so ``sqrt(min(D, M)) == sqrt(D)`` for them.

    Guards the fix from over-correcting: lowering the floor for the square heads would make
    the collapse test *stricter* than the head's own arithmetic and fire spuriously.
    """
    head = cls(3, 8, 2, g_min=1e-3)
    assert head.noise_dim == 3
    assert head.collapse_floor == pytest.approx(math.sqrt(3) * 1e-3, rel=0.0, abs=1e-15)


# ---------------------------------------------------------------------------
# F. Wiring: physics_anchor="drift_diffusion" must build, apply and matter.
# ---------------------------------------------------------------------------


def _cfg(name: str, *, anchor: str, cont: str = "pointwise", lam_coupling: float = 1.0):
    """The ``sde/train`` smoke config of ``tests/test_sde_losses.py``, anchor swapped.

    ``t1 = 0.8`` at ``dt_obs = 0.1`` gives ``n_obs = 9``, i.e. 8 intervals divisible by
    ``K = 4``; ``dt = 0.02`` and the ``[-0.6, 0.6]^2`` box are the double well's
    Euler-Maruyama stability constraints, not taste (§4 F12).
    """
    from mpinde.core.config import CoreConfig, EvalConfig, RunConfig, SDEConfig

    return RunConfig(
        name=name,
        method="MPINeuralSDE",
        system="double_well_2d",
        notes="coupling wiring; not a result.",
        core=replace(
            CoreConfig(),
            seed=0,
            epochs=8,
            t1=0.8,
            dt=0.02,
            dt_obs=0.1,
            mic_batch=8,
            hidden=16,
            layers=2,
            lr=3e-3,
            ic_low=(-0.6, -0.6),
            ic_high=(0.6, 0.6),
        ),
        sde=replace(
            SDEConfig(),
            data_loss="em_nll",
            continuity_loss=cont,
            physics_anchor=anchor,
            lambda_diff_coupling=lam_coupling,
            lambda_cont=1.0,
            g_hidden=8,
            g_layers=2,
        ),
        eval=replace(EvalConfig(), n_ics=4),
    )


def _run(cfg, tmp_path, system=None, **kw):
    from mpinde.core.ledger import open_run
    from mpinde.sde.train import train

    with open_run(cfg, root=tmp_path / "runs", ledger=tmp_path / "ledger.md") as run:
        return train(cfg.method, system or DoubleWell2D(0.5), cfg, run=run, snr_every=0, **kw)


def test_drift_diffusion_builds_a_coupling_term_and_drift_alone_does_not(tmp_path) -> None:
    """P3's two arms must be two objectives.  Read off what was **built**, not off the config.

    Until 2026-07-29 they were one objective: ``_build_coupling`` had no caller and
    ``_terms``'s ``coupling_loss`` parameter was never passed, so the ``"drift_diffusion"`` arm
    was the ``"drift"`` arm with a different run directory -- and *nothing in the suite could
    tell*, because every test read the config rather than the loss terms.

    Three assertions, each of which the other two do not imply: the term is **present** in the
    per-epoch history, it is **weighted** (an effective lambda is logged for it), and the two
    arms **descend different objectives** (their loss traces differ).
    """
    both = _run(_cfg("anchor-both", anchor="drift_diffusion"), tmp_path / "both")
    drift = _run(_cfg("anchor-drift", anchor="drift"), tmp_path / "drift")

    assert "coupling" in both.history[0], sorted(both.history[0])
    assert "lambda_coupling" in both.history[0], sorted(both.history[0])
    assert "coupling" not in drift.history[0], sorted(drift.history[0])

    # The physics term is common to both arms, so it is the right thing to compare on: if the
    # coupling did nothing, the two runs would be bit-identical.
    assert [r["phys"] for r in both.history] != [r["phys"] for r in drift.history]
    assert both.g_norm_trajectory != drift.g_norm_trajectory


def test_the_coupling_is_evaluated_symmetrically_over_pred_and_true(tmp_path) -> None:
    r"""§2 symmetry, and here it closes a sharper hole than the drift residual's.

    At ``f = 0`` the CLE feasibility condition is ``0 <= sum_j h_j``: **every** noise scale is
    feasible.  A *pred-only* coupling residual therefore has a global minimiser that is not a
    fit -- steer the rollout onto a deterministic fixed point and the anchor stops constraining
    the noise at all, a gradient direction an optimiser will find.  The true collocation states
    come from the reference and the model cannot move them, which is what shuts that route.

    Pinned at the **call site**, on the tensors actually passed: a pred-only implementation
    would pass the same object twice, or one of them would be under ``no_grad``.  Asserting on
    the argument's *text* (an AST check) cannot see either.
    """
    seen: list[tuple[torch.Tensor, torch.Tensor]] = []
    real = FluctuationDissipation.__call__

    def spy(self, diffusion, pred_states, true_states):
        seen.append((pred_states, true_states))
        return real(self, diffusion, pred_states, true_states)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(FluctuationDissipation, "__call__", spy)
        _run(_cfg("symmetric", anchor="drift_diffusion"), tmp_path)

    assert seen, "the coupling residual was never called"
    for pred, true in seen:
        assert pred is not true
        assert pred.shape == true.shape
        assert not torch.equal(pred, true), "pred and true collocation sets coincide"
        assert pred.requires_grad, "the pred set is detached: no gradient reaches the model"


def test_a_zero_coupling_lambda_with_fixed_weights_is_refused(tmp_path) -> None:
    """An inert knob cannot demonstrate that the term does something (§3).

    ``lambda_diff_coupling`` defaults to ``0.0``, so the natural way to run the arm is also
    the way that makes it identical to ``physics_anchor='drift'``.  The guard existed before
    this file but was **dead**, because ``"coupling"`` never entered the weighting's name
    tuple -- so this test is as much about the name tuple as about the message.
    """
    from mpinde.sde.train import train

    cfg = _cfg("zero-lambda", anchor="drift_diffusion", lam_coupling=0.0)
    from mpinde.core.ledger import open_run

    with pytest.raises(ValueError, match="lambda_diff_coupling"), open_run(
        cfg, root=tmp_path / "runs", ledger=tmp_path / "ledger.md"
    ) as run:
        train(cfg.method, DoubleWell2D(0.5), cfg, run=run, snr_every=0)


def test_drift_diffusion_picks_the_instance_the_system_admits(tmp_path) -> None:
    """FDT for a constant-diffusion system, CLE for a reaction network, refusal otherwise.

    The choice is made from the structure of the ground truth rather than from a config
    string, because the two instances are not interchangeable evidence: FDT's target is
    absolute (and is oracle-grade knowledge of the noise magnitude -- stated in
    ``_build_coupling``), while CLE's is a cone that knows only ``(S, Omega)``.

    **``(S, Omega)`` are asserted on the constructed object, and that is not belt-and-braces.**
    ADDED AFTER A MUTATION SURVIVED: multiplying ``omega`` by 10 inside ``_build_coupling``
    passed all 148 tests of the relevant files.  It has to, and the reason is the derivation
    itself -- the feasible set is a *cone*, so an over-stated ``Omega`` leaves the shape
    constraint untouched and only moves the magnitude lower bound by ``1/kappa``, keeping
    ``rho^2`` at machine zero at the truth.  **No value test can see it.**  Misspecification is
    asymmetric (over-specify freely, never under-specify), which is precisely why the
    construction, not the residual, is where it must be pinned.
    """
    from mpinde.core.seeding import seed_everything
    from mpinde.sde.train import _build_coupling
    from mpinde.systems.sde.double_well_multiplicative import DoubleWellMultiplicative

    ctx = seed_everything(0)
    fdt = _build_coupling(DoubleWell2D(0.5), ctx)
    assert isinstance(fdt, FluctuationDissipation)
    # sigma = 0.5 => the target is sigma^2 I, read off the system and not re-derived here.
    assert torch.allclose(fdt.target, torch.eye(2) * 0.25, atol=1e-7)

    system = Schlogl()
    cle = _build_coupling(system, ctx)
    assert isinstance(cle, CLEConsistency)
    assert cle.omega == float(system.omega), (cle.omega, float(system.omega))
    assert torch.equal(cle.stoichiometry, system.stoichiometry)
    assert not cle.stoichiometry.requires_grad, "S must be detached: it is physics, not a param"

    with pytest.raises(NotImplementedError, match="state-dependent"):
        _build_coupling(DoubleWellMultiplicative(0.5), ctx)


def test_schlogl_is_the_registered_d1_negative_control_and_the_anchor_is_inert_on_it(
    tmp_path,
) -> None:
    r"""Schlögl, the registered ``D = 1`` **negative control** for the §3 coupling anchor.

    The channel mismatch: Schlogl is ``D = 1`` with ``R = 4`` reaction channels, so
    ``system.noise_dim = 4`` while a square head gives the model ``noise_dim = 1`` and
    ``train`` refuses (one shared Brownian path drives both, CRN §4 F1).  Both arms are
    asserted: the square head is *rejected* and the rectangular one runs.

    **And then the finding, which is why this test exists rather than a smoke test.**  With
    ``qv_init`` on, ``g_phi`` starts at the realised quadratic variation -- which puts the
    model deep inside the propensity cone, where ``rho^2`` is machine zero with zero gradient.
    Measured 2026-07-29 over this exact config, all 8 epochs, float64::

        coupling  min 1.079527e-12   max 1.396422e-12
        |data|    min 0.372658       max 0.564294
        max(coupling) / max(|data|)  = 2.475e-12

    **Do not compare that ratio across systems, and do not use the share-of-objective
    statistic this docstring used to quote.**  It carried
    ``Tier 1 double_well_2d 9.673e-02`` against ``Tier 3 schlogl_cle 6.384e-08``, measured
    through the grid's own ``Cell.config()`` at 8 epochs, seed 0.  Both numbers reproduce
    exactly -- and that is the problem.  Re-measured 2026-07-29 on the same tree, same seed,
    same epoch count, the Tier-1 figure is a function of knobs nothing registers::

        mic_batch=4  (the rig that produced 9.673e-02)   9.673404e-02
        mic_batch=64 (the grid's own default)            1.144224e-02
        mic_batch=64, snr_every=0                        2.566303e-02

    An 8.5x swing from the IC batch size and a further 2.2x from whether gradient-SNR logging
    is on -- because both perturb GradNorm's lambda state.  A share of a balancer-adjusted
    objective is not an effect size, so the statistic is **retired** (registered in
    docs/preregistration.md, 2026-07-29) and replaced by the training-free lattice sensitivity
    measured in ``test_the_cle_cone_has_no_shape_channel_at_d1``.

    The **verdict** it supported is unaffected and is what this test pins: on Schlögl the
    repaired wiring makes P3 *runnable* without making it *informative*.  ``D = 1`` leaves the
    covariance a scalar, so there is no shape to constrain and the entire residual is the one
    inequality ``Omega C >= |f|``, with 43x-121x of slack, and the QV-initialised head starts
    well inside it.  §5 Tier 3 is the Brusselator (``D = 2``) since 2026-07-29 for exactly this
    reason; Schlögl is kept here, ungraded, so the ``D = 1`` null stays reproducible.
    """
    system = Schlogl()
    cfg = replace(
        _cfg("tier3", anchor="drift_diffusion", cont="lna_boundary"),
        system="schlogl_cle",
        core=replace(
            _cfg("tier3", anchor="drift_diffusion").core,
            state_dim=1,
            ic_low=(0.5,),
            ic_high=(3.0,),
        ),
        sde=replace(
            _cfg("tier3", anchor="drift_diffusion", cont="lna_boundary").sde,
            noise_type="general",
            diffusion_head="cholesky",
            solver="euler",
        ),
    )

    # (a) the square head the config names is rejected, with the channel counts in the message
    with pytest.raises(ValueError, match="noise_dim=1 != system noise_dim=4"):
        _run(cfg, tmp_path / "square", system=system)

    # (b) the rectangular head runs
    model = MPINeuralSDE(
        1, 16, 2, diffusion_head="rectangular", noise_dim=system.noise_dim, g_hidden=8, g_layers=2
    )
    assert model.noise_dim == 4, "MPINeuralSDE.noise_dim must come from the head, not from D"
    res = _run(cfg, tmp_path / "rect", system=system, model=model)

    coupling = [r["coupling"] for r in res.history]
    assert len(coupling) == cfg.core.epochs
    # (c) ... and it is inert on this preset.  Recorded as a measurement, not a hope.
    data = max(abs(r["data"]) for r in res.history)
    assert max(coupling) < 1e-9, coupling
    # ... and negligible *relative to the term it is competing with*, which is the statement
    # that matters: a lambda large enough to make 1e-12 bite would swamp everything else.
    assert max(coupling) < 1e-6 * data, (max(coupling), data)


# ---------------------------------------------------------------------------
# Admissibility: which (anchor, system) pairs exist, and who is allowed to say so
# ---------------------------------------------------------------------------


def test_coupling_refusal_agrees_with_train_on_every_registered_testbed(tmp_path) -> None:
    """``coupling_refusal`` and ``train`` must refuse the *same* systems, checked by running both.

    Two sources of truth about "does this tier admit a coupling" is §9 baseline sandbagging in
    its cheapest form -- **a cell reported as runnable that raises on its first epoch** -- and
    that is exactly the state this closed.  Measured 2026-07-29 before ``Cell.impl()`` asked:
    all four §5 testbeds reported IMPLEMENTED at ``physics_anchor="drift_diffusion"`` and two
    of them raised inside ``train``.

    So the predicate is not asserted against a hard-coded list of tier names -- that would be
    the second source of truth again, one indirection further out.  It is asserted against
    ``train`` itself: for every registered testbed, ``coupling_refusal`` is empty **iff** a real
    two-epoch run of that testbed at that anchor completes.  The list below can then go stale
    only by a tier changing behaviour, which is the thing being detected.

    Non-vacuity is asserted rather than assumed: both branches must occur among the four, or
    the equivalence is satisfiable by a predicate that is constant.
    """
    from mpinde.core.ledger import open_run
    from mpinde.experiments.grid import HEADLINE_DATA_LOSS, TESTBEDS, Cell, build_system
    from mpinde.sde.train import coupling_refusal, train

    # It is called ~240 times from `coverage()` over the enumerated grid, so if its probe drew
    # from the GLOBAL generator it would silently shift every seeded draw downstream of an
    # enumeration -- a reproducibility break with no symptom, and the exact shape of the
    # "knob nobody checked" failures in this repository's history.  It builds its own
    # `SeedContext`; asserted, not assumed.
    torch.manual_seed(1234)
    before = torch.randn(3)
    torch.manual_seed(1234)
    for tb in TESTBEDS:
        coupling_refusal(build_system(tb))
    assert torch.equal(before, torch.randn(3)), "coupling_refusal consumed the global RNG"

    refused: dict[str, bool] = {}
    raised: dict[str, bool] = {}
    for tb in TESTBEDS:
        system = build_system(tb)
        refused[tb.name] = bool(coupling_refusal(system))

        cell = Cell("grid", tb.name, 0, "drift_diffusion", False, HEADLINE_DATA_LOSS)
        cfg = replace(cell.config(), core=replace(cell.config().core, epochs=8, t1=1.0,
                                                  mic_batch=4, hidden=16, layers=2))
        try:
            with open_run(cfg, root=tmp_path / tb.name, ledger=tmp_path / "ledger.md") as run:
                train(cell.method, system, cfg, run=run, snr_every=0)
            raised[tb.name] = False
        except (NotImplementedError, ValueError):
            raised[tb.name] = True

    assert refused == raised, (refused, raised)
    # Non-vacuity: a predicate that always says "fine" and a trainer that never raises would
    # satisfy the equality above.
    assert any(refused.values()) and not all(refused.values()), refused

    # ...and the enumeration must be the one that asks.  A cell whose system refuses is not
    # implemented, whatever `sde.train._IMPLEMENTED` says about the level in isolation.
    for tb in TESTBEDS:
        cell = Cell("grid", tb.name, 0, "drift_diffusion", False, HEADLINE_DATA_LOSS)
        assert cell.impl().implemented is not refused[tb.name], (tb.name, cell.impl())
        if refused[tb.name]:
            assert any("drift_diffusion" in r for r in cell.impl().reasons), cell.impl().reasons


def test_the_coupling_override_reaches_the_objective_and_is_refused_where_it_would_be_dropped(
    tmp_path,
) -> None:
    r"""``train(..., coupling=...)`` is the §9 escape from the FDT oracle: it must exist and bite.

    ``_build_coupling``'s docstring instructs a deliberately misspecified
    ``FluctuationDissipation`` "for any claim that turns on the anchor doing real work" -- it is
    the *only* stated answer to the confound that the auto-built FDT target is the system's true
    covariance.  Until 2026-07-29 ``train`` had no such keyword and that call raised
    ``TypeError``: a load-bearing instruction that had never been executed.

    Both directions are asserted.  A misspecified target must **change the objective** (a
    keyword that is accepted and ignored is worse than one that raises, because it reads as a
    control that ran).  And passing one where no coupling term is built must **raise**, since a
    silently dropped override is a run that believes it tested §3 and did not.
    """
    from mpinde.core.ledger import open_run
    from mpinde.core.seeding import seed_everything
    from mpinde.sde.train import _build_coupling, train

    cfg = _cfg("override", anchor="drift_diffusion")
    auto = _run(cfg, tmp_path / "auto")

    # kappa = 4 in the temperature => sigma recovered sqrt(kappa) = 2x off *at zero residual*
    # (physics.py records exactly this), so the target is wrong in the way the docstring means.
    truth = _build_coupling(DoubleWell2D(0.5), seed_everything(0)).target
    wrong = FluctuationDissipation.from_covariance(truth * 4.0)
    assert not torch.allclose(wrong.target, truth), "the misspecification must be a real one"
    misspecified = _run(cfg, tmp_path / "wrong", coupling=wrong)

    a = [r["coupling"] for r in auto.history]
    b = [r["coupling"] for r in misspecified.history]
    assert a != b, "the coupling= override was accepted and had no effect on the objective"

    # ...and it is refused where it would be built and never evaluated.
    with pytest.raises(ValueError, match="carries no coupling term"):
        drift_only = _cfg("override-drift", anchor="drift")
        with open_run(drift_only, root=tmp_path / "d", ledger=tmp_path / "l.md") as run:
            train(drift_only.method, DoubleWell2D(0.5), drift_only, run=run, coupling=wrong)


def test_from_covariance_keeps_the_dtype_it_was_given(tmp_path) -> None:
    """The un-inverted target must also be an un-*rounded* one, which is a float64 statement.

    ``from_covariance`` exists because routing the target through ``inv`` twice leaves
    ``O(eps)`` in a residual whose whole contract is being **exactly** zero at the truth.  It
    then undid that by casting to ``torch.get_default_dtype()``: under the float32 default that
    is a far larger perturbation than the double inversion, and under ``core.dtype="float64"``
    -- which every derivation test in this repository runs at -- it silently halved the working
    precision of the one object the residual is measured against.

    Asserted as the thing that matters rather than as a dtype check: ``D_LD`` at the exact truth
    must be zero to float64 roundoff, not to float32 roundoff.

    **The default dtype is forced to float32 here, and that is the whole test.**  This file's
    autouse fixture runs at float64, so ``torch.get_default_dtype()`` is float64 and the
    removed cast is a *no-op* under it -- measured: with the cast restored in a shadow tree,
    this test passed until the ``set_default_dtype`` below was added.  A rig that runs only at
    the dtype the bug cannot occur in is not evidence, and the fixture is what would have made
    this one that.
    """
    cov = torch.tensor([[0.25, 0.03], [0.03, 0.16]], dtype=torch.float64)
    default = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float32)  # the SHIPPED default, where the cast bites
        assert torch.get_default_dtype() is torch.float32  # non-vacuity: the flip took
        fdt = FluctuationDissipation.from_covariance(cov)
    finally:
        torch.set_default_dtype(default)
    assert fdt.target.dtype == torch.float64, fdt.target.dtype
    assert torch.equal(fdt.target, cov), "the target must be the matrix it was handed"

    # D_LD(C* || C*) = 0 exactly.  A float32 round trip of this target lands at ~1e-7, which is
    # what the cast used to buy; the bound below separates the two by three orders.
    chol = torch.linalg.cholesky(cov)
    g = chol.unsqueeze(0).expand(4, 2, 2)
    residual = float(fdt._residual(lambda _t, _z: g, torch.zeros(4, 2, dtype=torch.float64)))
    assert abs(residual) < 1e-12, residual


# ---------------------------------------------------------------------------
# The instrument that replaces the coupling share (registered 2026-07-29)
# ---------------------------------------------------------------------------


def _cle_channels(system, lo, hi, n=15):
    """Relative CLE residual under three perturbations of the TRUE covariance.

    Returns ``{"shape": ..., "collapse_half": ..., "inflate_1e6": ...}``, each a tensor of
    ``sqrt(rho^2) / ||Omega C||_F`` over an ``n x n`` lattice of the IC box with the true
    drift held fixed.  Normalising by ``||Omega C||_F`` is what makes two systems of
    different dimension and system size comparable at all.

    ``"shape"`` is ``C -> isotropic at the same trace``: it perturbs the noise *geometry*
    while leaving its total magnitude alone, so it isolates the one thing the propensity
    cone pins hard.  At ``D = 1`` the covariance is a scalar and this perturbation is the
    identity -- the channel does not exist, which is the whole finding.
    """
    stoich = system.stoichiometry.to(torch.float64)
    om = float(system.omega)
    dim = stoich.shape[0]
    if dim == 1:
        z = torch.linspace(lo[0], hi[0], n * n).unsqueeze(1)
    else:
        z = torch.cartesian_prod(
            torch.linspace(lo[0], hi[0], n), torch.linspace(lo[1], hi[1], n)
        )
    t = torch.zeros(z.shape[0])
    f = system.drift(t, z).to(torch.float64)
    cov = system.diffusion_covariance(t, z).to(torch.float64)
    scale = (om * cov).flatten(1).norm(dim=1).clamp_min(1e-300)

    def rel(c):
        return cle_residual(stoich, f, c, om).detach().clamp_min(0).sqrt() / scale

    iso = torch.zeros_like(cov)
    tr = torch.diagonal(cov, dim1=1, dim2=2).sum(1)
    for i in range(dim):
        iso[:, i, i] = tr / dim
    return {"shape": rel(iso), "collapse_half": rel(0.5 * cov), "inflate_1e6": rel(1e6 * cov)}


def test_the_cle_cone_has_no_shape_channel_at_d1() -> None:
    r"""The registered instrument for "is the CLE anchor informative on this preset?".

    This replaces the coupling-share-of-objective statistic, which moved 8.5x with
    ``mic_batch`` and a further 2.2x with ``snr_every`` on one tree at one seed (see
    :func:`test_schlogl_is_the_registered_d1_negative_control_and_the_anchor_is_inert_on_it`).
    What is asserted here is training-free, seed-free and box-robust: it perturbs the *true*
    covariance and asks whether the repo's own ``cle_residual`` notices.

    Measured 2026-07-29, float64, 225-point lattice, relative residual
    ``sqrt(rho^2)/||Omega C||_F``:

    ============================  =====================  =========================
    channel (true drift)          Schlögl (0.05, 5.0)    Brusselator (0.1,0.1)-(4,4)
    ============================  =====================  =========================
    shape: isotropic @ equal tr   no channel (D = 1)     median 0.4430, fires 100%
    collapse ``C x 0.5``          fires 0.4% (1 of 225)  fires 59%, median 0.0067
    inflate ``C x 1e6``           fires 0% (1.91e-10)    fires 0% (1.86e-10)
    ============================  =====================  =========================

    Three separate facts, all asserted below:

    1. **``D = 1`` has no shape channel at all.**  Not "a weak one" -- the isotropic
       projection of a scalar is that scalar, so the perturbation is the identity and the
       residual is machine zero by construction.  This is §5 Tier 3's whole reason for being
       the Brusselator.
    2. **``D = 2`` pins the shape hard**, everywhere on the box, with no dead zone.
    3. **Neither preset bounds inflation.**  ``C x 1e6`` leaves the residual at ~1e-10
       relative on *both*.  §3 must therefore not claim the diffusion is determined by the
       drift, and a near-zero residual must never be reported as recovered noise (§9).
    """
    sch = _cle_channels(Schlogl(), (0.05,), (5.0,))
    bru = _cle_channels(Brusselator(), (0.1, 0.1), (4.0, 4.0))

    fires = lambda ch: float((ch > 1e-6).double().mean())  # noqa: E731

    # 1. D = 1: the shape perturbation is the identity, so there is nothing to detect.
    assert float(sch["shape"].max()) < 1e-12, float(sch["shape"].max())
    # ... and halving C is invisible almost everywhere.  Asserted on the FRACTION of the
    # lattice that responds, not on the max: exactly one of the 225 points (the box's lowest
    # concentration, where Omega*C is smallest) does respond, at 0.0314.  A max-based bound
    # would hide that the other 224 are at 1e-16, which is the actual finding.
    assert fires(sch["collapse_half"]) < 0.01, fires(sch["collapse_half"])
    assert float(sch["collapse_half"].median()) < 1e-12

    # 2. D = 2: the shape channel fires on every lattice point, with no dead zone at all,
    #    and the collapse channel responds on the majority of it.
    assert float(bru["shape"].min()) > 0.4, float(bru["shape"].min())
    assert fires(bru["shape"]) == 1.0
    assert fires(bru["collapse_half"]) > 0.5, fires(bru["collapse_half"])
    assert fires(bru["collapse_half"]) > 50 * fires(sch["collapse_half"])

    # 3. Inflation is unbounded on BOTH -- the honest limit of the anchor, and the reason
    #    §3's "determined by" wording is wrong.  Asserted so a future edit cannot quietly
    #    turn this into a two-sided constraint and leave the claim stale.
    for name, ch in (("schlogl", sch), ("brusselator", bru)):
        assert float(ch["inflate_1e6"].max()) < 1e-6, (name, float(ch["inflate_1e6"].max()))


def test_the_pilot_scores_each_tier_on_its_own_ic_box() -> None:
    """Regression: the pilot must not infer a tier's IC box from its ``state_dim``.

    ``exp2_pilot._ensemble_score`` used to choose between the Tier-1 and Tier-3 boxes with
    ``TIER1 if reference.state_dim == 2 else TIER3``.  That was correct only while Schlögl's
    ``D = 1`` made Tier 3 the unique non-2-D testbed.  Tier 3 is now the Brusselator at
    ``D = 2``, so the old expression would have scored a chemical system on ``(-1,-1)-(1,1)``
    -- negative concentrations -- and returned a finite number rather than raising.

    Two things are pinned, because the first alone would pass against the old code:

    (a) the box is a **required argument**, so no caller can fall back on an inference; and
    (b) a box whose dimension does not match the reference system is **rejected**, so the
        specific mistake the old line made is now an error rather than a silent score.
    """
    import inspect

    import mpinde.experiments.exp2_pilot as pilot

    sig = inspect.signature(pilot._ensemble_score)
    assert sig.parameters["box"].default is inspect.Parameter.empty, "box must be required"
    assert sig.parameters["box"].kind is inspect.Parameter.KEYWORD_ONLY

    # Both tiers are 2-D now, so state_dim can no longer distinguish them.  That is the
    # premise of the bug; assert it, or this test stops testing anything.
    assert pilot.TIER1.state_dim == pilot.TIER3.state_dim == 2
    assert pilot.TIER3.name == "brusselator_cle"
    assert min(pilot.TIER3.ic_low) > 0.0, "a CLE testbed's IC box must be non-negative"
    assert min(pilot.TIER1.ic_low) < 0.0, "Tier 1's box is signed -- that is the hazard"

    # The guard fires before any sampling or integration, so this costs nothing; `PilotSpec`
    # locks t1/dt/dt_obs to the grid's, so they are deliberately not overridden here.
    spec = pilot.PilotSpec(n_ics=2, n_paths=2)
    system = Brusselator()
    with pytest.raises(ValueError, match="the pilot would score on the wrong region"):
        pilot._ensemble_score(system, system, spec, box=_OneDBox, model_tag="regress")


#: A 1-D IC box, to prove the dimension guard above fires.  Built as a stub rather than by
#: importing Schlögl's retired ``Testbed`` record, which no longer exists in ``TESTBEDS``.
class _OneDBox:
    name = "stub_1d"
    ic_low = (0.05,)
    ic_high = (5.0,)


def test_the_pilot_axis5_residual_is_zero_at_truth_and_positive_off_it() -> None:
    """``exp2_pilot._cle_residual_score`` is P3's axis-5 arm; this is its calibration.

    Registered P3 fires unless the coupling cell beats the drift-only cell on the axis-5 CLE
    consistency residual **and** on axis 1. Until 2026-07-29 only axis 1 was computed, so this
    quantity is new and nothing else pins it. Three properties, each one a way it could be
    silently wrong:

    1. **Zero at the truth.** Handing it the ground-truth system as the "model" must give a
       residual at machine scale -- otherwise every model is penalised by a constant offset
       and the comparison between arms is measuring the offset.
    2. **Strictly positive off it**, and specifically for the perturbation the propensity cone
       is supposed to catch: the *wrong noise geometry* at the right magnitude.
    3. **``inf``, not ``0.0``, for a system with no reaction structure.** A zero there would be
       an automatic axis-5 win for any arm wired to a non-CLE tier; ``inf`` can never win.
    """
    import mpinde.experiments.exp2_pilot as pilot

    # Run at float32, the shipped default and the dtype the pilot actually runs at.  This
    # file's autouse fixture is float64, and `_cle_residual_score` casts its ICs to float32,
    # so leaving the fixture's dtype in place would fault on a dtype mismatch that no real
    # run can hit -- a rig that cannot reach the code path is not evidence about it.  The
    # fixture restores the previous dtype on teardown.
    torch.set_default_dtype(torch.float32)

    spec = pilot.PilotSpec(n_ics=8, n_paths=2)
    system = Brusselator()

    # 1. The truth scores at machine zero.  `Brusselator` satisfies its own drift/diffusion
    #    relation by construction, so it is the exact pair the residual is a distance from.
    at_truth = pilot._cle_residual_score(system, system, spec)
    assert at_truth < 1e-6, at_truth

    # 2. Same total noise magnitude, wrong geometry -> strictly positive.  This is the
    #    perturbation D=1 cannot express and D=2 can, i.e. the reason Tier 3 is the
    #    Brusselator; if this passed at zero the anchor would be inert on it too.
    class _IsotropicNoise:
        """True drift, isotropic diffusion at the same trace."""

        def drift(self, t, z):
            return system.drift(t, z)

        def diffusion(self, t, z):
            cov = system.diffusion_covariance(t, z)
            tr = torch.diagonal(cov, dim1=1, dim2=2).sum(1)
            scale = (tr / cov.shape[-1]).sqrt()
            eye = torch.eye(cov.shape[-1], dtype=cov.dtype).expand_as(cov)
            return scale[:, None, None] * eye

    wrong_shape = pilot._cle_residual_score(_IsotropicNoise(), system, spec)
    assert wrong_shape > 1e3 * max(at_truth, 1e-12), (wrong_shape, at_truth)

    # 3. No reaction structure -> inf, so it can never win the axis by default.
    assert pilot._cle_residual_score(system, DoubleWell2D(0.5), spec) == math.inf
