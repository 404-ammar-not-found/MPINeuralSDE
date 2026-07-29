"""The diffusion heads and their two initialisers -- ``core/nets.py`` and ``sde/model.py``.

Paper section: §4 F3 (quadratic-variation initialisation), §4 F8 (diffusion
parameterisation and the well-posedness guards), §4 F2 (the variance-collapse floor).

Why this file exists.  A mutation audit of the 209-test suite found these paths untested:
``ScalarDiffusion``'s ``g_min`` floor and ``CholeskyDiffusion``'s ``g_min`` floor could
both be **deleted** with the whole suite still green, and so could the ``/ dt``
normalisation inside :func:`~mpinde.core.nets.quadratic_variation_init`.  Zero test files
mentioned ``quadratic_variation_init``, ``ScalarDiffusion``, ``CholeskyDiffusion``,
``set_baseline_``, ``init_diffusion_from_qv`` or ``diffusion_certificate``.  Only
``DiagonalDiffusion``'s floor was covered -- by accident, through the ``sigma -> 0`` gate.

What the floor is load-bearing for, and hence what a silent removal costs.
``core/config.py:245`` states that ``g_min`` "guarantees uniform ellipticity, hence
existence and uniqueness of a strong solution and a non-degenerate transition density";
the §4 F1 Euler-Maruyama pseudo-likelihood divides by that density.  ``CholeskyDiffusion``
is additionally the head §5 Tier 2's ``sigma(x) = [[0.7, x1], [0, 0.5]]`` requires
(``noise_type="general"``).  Measured consequence of deleting a floor: ``g`` at
initialisation moves ``0.10000000894 -> 0.09900000691`` (a 1% shift that no existing
assertion resolves), and -- the part that matters -- the §4 F2 collapse floor
``sqrt(D) * g_min = 1.4142e-3`` silently becomes exactly ``0.0``, so a fully collapsed
model becomes indistinguishable from a merely quiet one.

Every tolerance below is derived from a stated quantity (a float32/float64 unit roundoff, a
Monte-Carlo standard error, a Taylor remainder) and never from an observed value.  Runtime
is under a second on one CPU core; nothing here trains.
"""

from __future__ import annotations

import math
from typing import cast

import pytest
import torch
import torch.nn.functional as F  # noqa: N812  (torch's own conventional alias)
from torch import nn

from mpinde.core.nets import (
    DIFFUSION_HEAD_CLASSES,
    CholeskyDiffusion,
    DiagonalDiffusion,
    DiffusionHead,
    RectangularDiffusion,
    ScalarDiffusion,
    quadratic_variation_init,
)
from mpinde.core.protocols import DIFFUSION_HEADS, DiffusionHeadName
from mpinde.core.seeding import seed_everything
from mpinde.sde.model import MPINeuralSDE

HEADS: list[DiffusionHeadName] = list(DIFFUSION_HEAD_CLASSES)


def _head_kwargs(head: DiffusionHeadName, d: int) -> dict[str, int]:
    """Extra constructor arguments a head needs, keyed by name; ``{}`` for the square three.

    ``"rectangular"`` requires ``noise_dim`` and the other three reject it, so a
    ``@parametrize("head", HEADS)`` test cannot construct all four from one call without
    this.  ``M = D + 1`` rather than ``M = D``: a rectangular head at ``M = D`` is
    :class:`CholeskyDiffusion` without the triangular structure -- what the class docstring
    calls "a worse model chosen by accident" -- so parametrising it that way would report
    coverage of the rectangular shape while exercising the square one.  ``M > D`` is also
    the regime §5 Tier 3 uses and the one where ``set_baseline_`` accepts a ``D``-vector.
    """
    return {"noise_dim": d + 1} if head == "rectangular" else {}

# float32 is the repo default dtype; the unit roundoff is what every tolerance in this file
# that is not an MC standard error is expressed in.
_EPS32 = torch.finfo(torch.float32).eps  # 1.1920929e-07

# A raw head output this negative makes ``softplus`` numerically negligible against the
# floor: softplus(-50) = 1.9287e-22, i.e. 5.2e18 times smaller than g_min = 1e-3.  So with
# the bias driven here, ``g`` IS the floor and nothing else -- which is exactly what makes
# the assertion in test_every_head_holds_its_g_min_floor unambiguous.
_DEEP_NEGATIVE = -50.0
_SOFTPLUS_DEEP = float(F.softplus(torch.tensor(_DEEP_NEGATIVE, dtype=torch.float64)))


def _diag_of(g: torch.Tensor) -> torch.Tensor:
    """Diagonal entries of a head output, for either shape convention.

    ``(B, D)`` diagonal heads already *are* their diagonal; the ``(B, D, D)`` Cholesky head
    keeps it on the matrix diagonal.  The ``g_min`` floor applies to those entries only --
    Cholesky off-diagonals are the raw output and are deliberately unconstrained.
    """
    return g if g.ndim == 2 else torch.diagonal(g, dim1=-2, dim2=-1)


# ---------------------------------------------------------------------------
# §4 F8 / §4 F2 -- the g_min floor.  The two SURVIVED mutations.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("head", HEADS)
def test_every_head_holds_its_g_min_floor(head: DiffusionHeadName) -> None:
    """``g_ii >= g_min`` for every head, driven into the regime where the floor is all there is.

    Parametrised over the whole registry on purpose: the audit found the floor removable from
    ``ScalarDiffusion`` and ``CholeskyDiffusion`` with the suite green, and covered only on
    ``DiagonalDiffusion``.  A per-class test is what stops the next head from shipping
    uncovered -- and ``"rectangular"`` is exactly that next head, reached here for the first
    time on 2026-07-29 because it was registered rather than because this file was edited.

    The ``sqrt(D) * g_min`` comparison below stays correct for it only because
    ``_head_kwargs`` picks ``M = D + 1``, so ``sqrt(min(D, M)) = sqrt(D)``.  At ``M < D`` the
    rectangular floor is genuinely smaller and the equality would be wrong -- that regime is
    covered by ``test_rectangular_head_holds_its_g_min_floor_on_the_min_d_m_diagonal``, which
    computes ``min(D, M)`` rather than assuming it.

    The probe sets the head bias to ``-50`` on the diagonal slots.  The head weight is
    zero-initialised, so the raw output is exactly that bias for every ``z``, and
    ``softplus(-50) = 1.93e-22``.  ``g`` therefore equals ``g_min`` to within that number,
    which is 22 orders of magnitude below ``g_min = 1e-3``: delete the floor and ``g``
    reads 1.93e-22 instead, failing the equality by ~100%.
    """
    d, g_min = 3, 1e-3
    torch.manual_seed(0)
    net: DiffusionHead = DIFFUSION_HEAD_CLASSES[head](
        d, 8, 3, g_min=g_min, g0=0.1, **_head_kwargs(head, d)
    )
    with torch.no_grad():
        net.head.bias.zero_()
        net.head.bias[net.diag_slots] = _DEEP_NEGATIVE

    z = torch.randn(16, d, generator=seed_everything(0).fork("floor-probe")) * 3.0
    g = net(torch.tensor(0.0), z).detach()
    diag = _diag_of(g)

    assert (diag >= g_min).all(), float(diag.min())
    assert float((diag - g_min).abs().max()) <= _SOFTPLUS_DEEP + _EPS32 * g_min

    # Non-vacuity: the floor is the *entire* value here, not a rounding correction on top
    # of a live softplus.  Without this the assertion above would also pass on a head whose
    # softplus term happened to dominate.
    assert g_min > 1e6 * _SOFTPLUS_DEEP

    # §4 F2: `magnitude` is the mandatory collapse diagnostic and its floor is
    # sqrt(D) * g_min, NOT zero (sde/model.py::g_phi_norm).  Remove the g_min floor and
    # this number becomes 0.0, which is precisely the reading that would be misinterpreted
    # as "no collapse yet".  Tolerance: one float32 roundoff on the norm of D terms.
    collapsed = math.sqrt(d) * g_min
    assert abs(float(net.magnitude(z).mean().detach()) - collapsed) <= 4 * _EPS32 * collapsed
    assert collapsed > 0.0  # non-vacuity: the floor is a positive number to compare against


# ``(D, M)`` pairs from §5 Tier 3 itself, not chosen for convenience: Schlogl is one species
# driven by four reaction channels, the Brusselator two by four, and ``(3, 2)`` is the
# ``M < D`` regime :class:`RectangularDiffusion` documents as necessarily rank-deficient --
# the one where the floor's guarantee is weakest and therefore most worth pinning.
_RECTANGULAR_SHAPES = [(1, 4), (2, 4), (3, 2)]


@pytest.mark.parametrize(
    ("d", "m"), _RECTANGULAR_SHAPES, ids=[f"D{d}xM{m}" for d, m in _RECTANGULAR_SHAPES]
)
def test_rectangular_head_holds_its_g_min_floor_on_the_min_d_m_diagonal(d: int, m: int) -> None:
    """The **third** survived ``g_min`` mutation, and the head no test file mentioned at all.

    ``RectangularDiffusion`` **was** deliberately absent from ``DIFFUSION_HEAD_CLASSES``
    when this test was written, so ``HEADS`` -- and therefore every parametrised test above
    -- covered ``scalar``/``diagonal``/``cholesky`` and never reached it.  It was registered
    on 2026-07-29 (that is what made §5 Tier 3 config-selectable), so those tests do reach
    it now, at the single shape ``M = D + 1``.  **This test is not thereby redundant:** the
    three shapes below include ``(1, 4)`` and ``(2, 4)`` -- Schlögl and the Brusselator as
    they actually are -- and ``(3, 2)``, the ``M < D`` regime the parametrised path cannot
    reach at all.  Measured 2026-07-28 at SHA 65e26df, in a shadow tree under ``PYTHONPATH``
    (``mpinde.__file__`` verified inside the copy first, because the editable install
    otherwise makes the mutation a silent no-op):

        ``core/nets.py:560``  ``vals = torch.where(mask, self.g_min + F.softplus(raw), raw)``
        -> ``vals = torch.where(mask, F.softplus(raw), raw)``  ->  ``359 passed in 98.81s``.

    The whole suite is green with the floor deleted.  That is the same removal the two
    sibling mutations above make -- and this is the head it matters most on: ``M != D`` is
    the *only* parameterisation that can meet ``train``'s ``net.noise_dim ==
    system.noise_dim`` check on a Chemical Langevin system, so §5 Tier 3 cannot run on any
    other head.  A silent removal makes the §4 F2 collapse diagnostic bottom out at exactly
    ``0.0`` instead of ``sqrt(min(D, M)) * g_min``, i.e. a fully collapsed Tier-3 model
    reads the same as a quiet one.

    Probe and tolerances are the same construction as the three-head test above: the head
    weight is zero-initialised, so driving the diagonal-slot biases to ``-50`` makes the raw
    output exactly that bias for every ``z`` and ``softplus(-50) = 1.93e-22``, which is 19
    orders of magnitude below ``g_min = 1e-3``.  Nothing here is fitted -- the expected
    values are ``g_min`` and ``sqrt(min(D, M)) * g_min``, both read off the head's own
    stated contract, and the tolerances are one float32 roundoff on each.

    The off-diagonal assertion is a contract statement in the other direction: those slots
    carry the signs of the CLE's stoichiometry matrix and must **not** be floored, so a
    "fix" that floored the whole output would be wrong physics and is caught here.
    """
    g_min = 1e-3
    torch.manual_seed(0)
    net = RectangularDiffusion(d, 8, 3, noise_dim=m, g_min=g_min, g0=0.1)
    with torch.no_grad():
        net.head.bias.zero_()
        net.head.bias[net.diag_slots] = _DEEP_NEGATIVE

    z = torch.randn(16, d, generator=seed_everything(0).fork("rect-floor-probe")) * 3.0
    g = net(torch.tensor(0.0), z).detach()

    assert g.shape == (16, d, m), (
        f"general noise must be (B, D, M) = (16, {d}, {m}); got {tuple(g.shape)}. "
        "torchsde's check_contract reads M from this axis (core/protocols.py Convention 1)"
    )

    diag = _diag_of(g)
    k = min(d, m)
    assert diag.shape == (16, k)
    assert (diag >= g_min).all(), float(diag.min())
    assert float((diag - g_min).abs().max()) <= _SOFTPLUS_DEEP + _EPS32 * g_min, (
        f"D={d}, M={m}: the min(D, M) diagonal entries are {float(diag.max())}, not g_min = "
        f"{g_min}. The floor is gone, so g is unbounded below and the F1 pseudo-likelihood "
        "has no non-degenerate density to divide by"
    )

    # Non-vacuity: the floor is the *entire* value here, not a correction on a live softplus.
    assert g_min > 1e6 * _SOFTPLUS_DEEP

    # The off-diagonal slots are unconstrained in sign and untouched by the floor: with a
    # zeroed bias and a zero-initialised head weight they are exactly 0.0, not g_min.
    flat = g.reshape(g.shape[0], -1)
    off = torch.ones(d * m, dtype=torch.bool)
    off[net.diag_slots] = False
    assert bool(off.any())  # non-vacuity: every shape here has off-diagonal slots
    assert float(flat[:, off].abs().max()) == 0.0, (
        "off-diagonal slots were floored; they carry the signs of the CLE stoichiometry "
        "matrix and a positivity constraint there is wrong physics (core/nets.py:453)"
    )

    # §4 F2: this head's collapse floor is sqrt(min(D, M)) * g_min -- NOT sqrt(D) * g_min,
    # which is what DiffusionHead.magnitude's own docstring says and is wrong whenever
    # M < D.  Delete the floor and this number is exactly 0.0.
    collapsed = math.sqrt(k) * g_min
    assert abs(float(net.magnitude(z).mean().detach()) - collapsed) <= 4 * _EPS32 * collapsed
    assert collapsed > 0.0  # non-vacuity


@pytest.mark.parametrize("head", HEADS)
def test_set_baseline_makes_g_phi_exactly_the_requested_constant(
    head: DiffusionHeadName,
) -> None:
    """``set_baseline_(g)`` must realise ``g_phi(z) == g`` for **all** ``z`` at init.

    This is the hook §4 F3 hangs on, and it is also the second reader of ``g_min``: the
    head realises ``g_min + softplus(bias)``, so the bias is ``inv_softplus(g - g_min)``.
    Drop the floor from ``assemble`` and the constructor's ``set_baseline_(g0)`` lands at
    ``g0 - g_min = 0.099`` instead of ``g0 = 0.1``.

    Tolerance derivation (float32).  The round trip is
    ``softplus(fl(inv_softplus(y)))`` with ``y = g0 - g_min = 0.099``, whose intermediate
    is ``x = log(expm1(y)) = -2.2625``.  Three roundings act on a quantity of magnitude
    ``|x|`` and are mapped forward by ``softplus'(x) <= 1``, so the error is at most
    ``4 * eps32 * (|x| + g0) = 1.1e-6``.  Measured: 7.45e-09.  The removed floor is
    ``g_min = 1e-3``, i.e. ~900x that tolerance, so the bound separates the two cleanly.
    """
    d, g_min, g0 = 3, 1e-3, 0.1
    torch.manual_seed(0)
    net: DiffusionHead = DIFFUSION_HEAD_CLASSES[head](
        d, 8, 3, g_min=g_min, g0=g0, **_head_kwargs(head, d)
    )

    x = abs(math.log(math.expm1(g0 - g_min)))
    tol = 4 * _EPS32 * (x + g0)
    assert g_min > 100 * tol  # non-vacuity: the floor is resolvable at this tolerance

    z = torch.randn(16, d, generator=seed_everything(1).fork("baseline")) * 3.0
    g = net(torch.tensor(0.0), z).detach()
    assert float((_diag_of(g) - g0).abs().max()) <= tol

    # A per-component baseline, which is what init_diffusion_from_qv installs.  The
    # isotropic head has one slot by construction, so it gets a length-1 vector -- and the
    # anisotropy non-vacuity check below only applies where anisotropy is representable.
    wanted = torch.tensor([0.2, 0.05, 1.5])[: net.diag_slots.numel()]
    net.set_baseline_(wanted)
    got = _diag_of(net(torch.tensor(0.0), z).detach())
    assert float((got - wanted).abs().max()) <= 4 * _EPS32 * (5.0 + float(wanted.max()))
    if wanted.numel() > 1:  # non-vacuity: the installed baseline is not a constant vector
        assert float(wanted.max()) / float(wanted.min()) > 2

    # The head cannot realise anything at or below its floor, so asking is an error rather
    # than a silent clamp -- a silently clamped baseline would misreport the QV estimate.
    with pytest.raises(ValueError, match="g_min"):
        net.set_baseline_(g_min)


# ---------------------------------------------------------------------------
# §4 F8 -- the two heads with no coverage at all, and their declared semantics
# ---------------------------------------------------------------------------


def test_scalar_head_is_isotropic_and_declares_diagonal_noise() -> None:
    """``ScalarDiffusion`` is D independent BMs with a shared coefficient, not torchsde "scalar".

    **Convention note.**  torchsde's ``noise_type="scalar"`` means a *single* Brownian
    motion driving all components -- perfectly rank-1 correlated, a different law.  This
    head declares ``"diagonal"``, and mislabelling it would change the process rather than
    the bookkeeping.  Pinned here because nothing else in the suite reads this attribute
    off this class.
    """
    d = 4
    torch.manual_seed(0)
    net = ScalarDiffusion(d, 8, 3, g_min=1e-3, g0=0.1)
    assert net.noise_type == "diagonal"
    assert net.n_out == 1  # one learned scalar, whatever D is

    with torch.no_grad():  # break the zero-init so the columns are not equal by accident
        net.head.weight.normal_(generator=seed_everything(2).fork("scalar-w"))
    z = torch.randn(9, d, generator=seed_everything(2).fork("scalar-z")) * 2.0
    g = net(torch.tensor(0.0), z).detach()

    assert g.shape == (9, d)
    assert torch.equal(g, g[:, :1].expand(9, d))  # bit-exact isotropy, all D columns equal
    assert float(g.std(dim=0).max()) > 1e-3  # non-vacuity: g really varies with z


def test_cholesky_head_is_lower_triangular_with_an_spd_covariance() -> None:
    """``CholeskyDiffusion`` gives ``g g^T`` symmetric positive definite by construction.

    That is the §4 F8 claim the head exists to make: no projection and no eigenvalue
    clipping, so every optimiser iterate is a valid diffusion.  It rests entirely on the
    ``g_min`` floor holding the diagonal strictly positive -- the second SURVIVED mutation.

    **Numerical note.**  ``L`` is *a* factor, not *the* factor (``L Q`` for orthogonal
    ``Q`` gives the same law), so everything asserted here is about ``L L^T``, never about
    ``L`` entrywise.
    """
    d, g_min = 3, 1e-3
    torch.manual_seed(0)
    net = CholeskyDiffusion(d, 8, 3, g_min=g_min, g0=0.1)
    assert net.noise_type == "general"
    assert net.n_out == d * (d + 1) // 2

    with torch.no_grad():  # non-zero off-diagonals: the isotropic init would be too easy
        net.head.weight.normal_(generator=seed_everything(3).fork("chol-w"))
    z = torch.randn(9, d, generator=seed_everything(3).fork("chol-z")) * 2.0
    g = net(torch.tensor(0.0), z).detach()

    assert g.shape == (9, d, d)
    assert torch.equal(g, torch.tril(g))  # strictly lower triangular, bit-exact
    assert (_diag_of(g) >= g_min).all()  # the floor, on the head that Tier 2 needs
    cov = g @ g.transpose(1, 2)
    assert torch.allclose(cov, cov.transpose(1, 2))
    # Positive definiteness via a successful Cholesky of g g^T -- it raises otherwise.
    torch.linalg.cholesky(cov)
    # Note what is *not* claimed: ``lambda_min >= g_min^2``.  Only ``det(L L^T) =
    # prod_i L_ii^2 >= g_min^(2D)`` follows from the floor; a large off-diagonal makes
    # ``L`` ill-conditioned and ``lambda_min`` arbitrarily small while the determinant
    # stays bounded away from 0.  Non-degeneracy of the transition density is a statement
    # about the determinant, so that is the right reading -- measured here,
    # ``lambda_min`` reaches 3.5e-10 while ``det`` stays >= 1e-18.
    assert float(torch.linalg.eigvalsh(cov).min()) > 0.0
    assert float(torch.linalg.det(cov).min()) >= g_min ** (2 * d)
    # Non-vacuity: the covariance is genuinely correlated, so the SPD claim is not being
    # checked on a diagonal matrix where it is trivial.
    off = cov - torch.diag_embed(torch.diagonal(cov, dim1=-2, dim2=-1))
    assert float(off.abs().max()) > 1e-2


# ---------------------------------------------------------------------------
# §4 F3 -- quadratic_variation_init.  SDEConfig.g0 calls this the recommended path,
# so the untested path is the one Wave 1 will use.
# ---------------------------------------------------------------------------


def test_quadratic_variation_init_normalises_by_the_sampling_interval() -> None:
    r"""``ghat = sqrt(mean_k (Delta z_k)^2 / dt)`` -- the ``/ dt`` measured, not assumed.

    Deterministic fixture, no Monte Carlo and no tolerance beyond rounding: a path with a
    constant increment ``a`` per step has ``mean_k (Delta z_k)^2 = a^2`` exactly, so
    ``ghat = a / sqrt(dt)`` exactly.  With ``a = 0.3`` and ``dt = 0.01`` that is ``3.0``.

    This is simultaneously the *pure-drift* case of the documented O(dt) bias: with
    ``g = 0`` and ``f = a / dt``, the docstring's ``E[(Delta z)^2] = (g g^T) dt + f^2 dt^2``
    reduces to ``f^2 dt^2``, giving ``ghat = |f| sqrt(dt)`` -- the same number by a second
    route.  So a reader can check the bias formula against this test directly.

    Kill measurement: drop the ``/ dt`` and the result is ``a = 0.3``, a factor of
    ``1/sqrt(dt) = 10`` low.  (The audit's mutation was a subtler 5% scale error; a factor
    of 10 covers both, and the tolerance below is 1e-6 relative, so any scale error larger
    than one part in a million fails.)

    Tolerance: one float32 roundoff each on the subtraction, the square, the mean, the
    division and the square root -> ``4 * eps32 * expected``.  Measured error 2.38e-07.
    """
    a, dt, n_t, batch, d = 0.3, 0.01, 7, 4, 2
    paths = (a * torch.arange(float(n_t))).reshape(n_t, 1, 1).expand(n_t, batch, d).contiguous()

    expected = a / math.sqrt(dt)
    ghat = quadratic_variation_init(paths, dt)

    assert ghat.shape == (d,)
    assert float((ghat - expected).abs().max()) <= 4 * _EPS32 * expected
    # Non-vacuity: the answer must depend on dt at all.  Halving dt must scale ghat by
    # sqrt(2) -- an implementation that ignored dt would return the same number twice.
    ghat_half = quadratic_variation_init(paths, dt / 2)
    ratio = float((ghat_half / ghat).max())
    assert abs(ratio - math.sqrt(2.0)) <= 4 * _EPS32 * math.sqrt(2.0)

    for bad, match in (
        ((paths[0], dt), "must be"),  # not (T, B, D)
        ((paths[:1], dt), ">= 2 time points"),
        ((paths, 0.0), "dt must be"),
    ):
        with pytest.raises(ValueError, match=match):
            quadratic_variation_init(*bad)


def test_quadratic_variation_init_recovers_a_known_brownian_sigma() -> None:
    r"""Against the analytic QV of a driftless SDE: ``d z_i = sigma_i dW_i``.

    Here ``[z_i]_T = sigma_i^2 T`` exactly (Ito isometry / the QV of Brownian motion), so
    the estimator's target is known in closed form and is *not* a discretisation of
    anything -- Brownian increments are exactly Gaussian at any ``dt``, and with ``f = 0``
    the documented O(dt) upward bias vanishes identically.  What is left is pure
    Monte-Carlo error, which sets the tolerance.

    Standard error.  ``mean_k (Delta z_k)^2`` averages ``n`` i.i.d. ``sigma^2 dt chi^2_1``
    variates, so its relative standard deviation is ``sqrt(2 / n)``; the square root halves
    that, giving a relative standard error of ``sqrt(1 / (2 n))`` on ``ghat``.  With
    ``n = 2000 * 64 = 128000`` that is 1.976e-3, and the tolerance is **4** standard errors
    (the convention already used by ``test_ou_transition_moments_match_monte_carlo``).
    Measured deviation: 0.45% = 2.27 SE on the larger component.

    Convention note: increments are drawn directly, so no Ito/Stratonovich distinction
    arises -- with constant ``sigma`` the two calculi coincide anyway.
    """
    sigma = torch.tensor([0.4, 1.3])
    dt, n_t, batch = 1e-3, 2001, 64
    gen = seed_everything(11).fork("qv-brownian")
    inc = torch.randn(n_t - 1, batch, 2, generator=gen) * sigma * math.sqrt(dt)
    paths = torch.cat([torch.zeros(1, batch, 2), inc.cumsum(dim=0)])

    ghat = quadratic_variation_init(paths, dt)

    n = (n_t - 1) * batch
    rel_se = math.sqrt(1.0 / (2.0 * n))
    assert float(((ghat - sigma) / sigma).abs().max()) <= 4 * rel_se
    # Non-vacuity: 4 SE is 0.79%, so the two components (0.4 vs 1.3) are resolved from each
    # other by a factor of 400 more than the tolerance -- this is not "any number passes".
    assert float(sigma.max() / sigma.min()) > 100 * (4 * rel_se)


# ---------------------------------------------------------------------------
# §4 F3 -- MPINeuralSDE.init_diffusion_from_qv, the wiring of the above into the model
# ---------------------------------------------------------------------------


def _constant_increment_paths(
    increments: torch.Tensor, n_t: int = 9, batch: int = 5
) -> torch.Tensor:
    """``(n_t, batch, D)`` paths whose per-component increment is exactly ``increments``."""
    steps = torch.arange(float(n_t)).reshape(n_t, 1, 1)
    return (steps * increments).expand(n_t, batch, increments.numel()).contiguous()


def test_init_diffusion_from_qv_installs_the_realised_scale_and_floors_a_silent_component() -> None:
    """The §4 F3 path end to end: QV estimate -> ``set_baseline_`` -> constant ``g_phi``.

    Deterministic paths (constant increments 0.6 and 0.0 at ``dt = 0.04``), so the expected
    baseline is ``[0.6 / sqrt(0.04), floored] = [3.0, g_min * 1.001]``.  The second
    component is the case the ``_QV_FLOOR_MARGIN`` clamp exists for: a component with no
    observed noise estimates ~0, which the head cannot realise, so it is lifted to just
    above the floor rather than raising.  Removing the floor makes this component 0.0 and
    the transition density degenerate in that coordinate.
    """
    dt = 0.04
    paths = _constant_increment_paths(torch.tensor([0.6, 0.0]))
    model = MPINeuralSDE(2, hidden=4, layers=2, diffusion_head="diagonal", g_hidden=4, g_layers=2)

    baseline = model.init_diffusion_from_qv(paths, dt)

    expected_live = 0.6 / math.sqrt(dt)
    tol = 4 * _EPS32 * expected_live
    assert abs(float(baseline[0]) - expected_live) <= tol
    assert float(baseline[1]) == pytest.approx(model.diff_head.g_min * 1.001, rel=1e-6)
    assert float(baseline[1]) > model.diff_head.g_min  # the head must be able to realise it

    # The baseline is what g_phi actually reads, for every z -- the return value is a log
    # line, and a test that only checked it would not notice an uninstalled baseline.
    z = torch.randn(7, 2, generator=seed_everything(4).fork("qv-model")) * 2.0
    g = model.diffusion(torch.tensor(0.0), z).detach()
    assert float((g - baseline).abs().max()) <= tol
    # Non-vacuity: the two components differ by 3 orders of magnitude, so "g == baseline"
    # is not being satisfied by a constant vector.
    assert float(baseline[0]) / float(baseline[1]) > 100


def test_init_diffusion_from_qv_uses_the_rms_over_components_for_the_isotropic_head() -> None:
    """One scalar must stand in for D components, and it must be the **RMS**, not the mean.

    The head's single coefficient enters the covariance *rate* quadratically, so the
    variance-preserving summary is ``sqrt(mean_i ghat_i^2)``; the arithmetic mean would
    under-state the total variance (here 2.1213 vs 1.5, a 29% shortfall in ``g`` and 50% in
    ``g g^T``).  Both numbers are asserted, so the test distinguishes them.
    """
    dt = 0.04
    paths = _constant_increment_paths(torch.tensor([0.6, 0.0]))
    model = MPINeuralSDE(2, hidden=4, layers=2, diffusion_head="scalar", g_hidden=4, g_layers=2)

    baseline = model.init_diffusion_from_qv(paths, dt)

    per_component = 0.6 / math.sqrt(dt)  # 3.0; the other component is 0
    rms = math.sqrt((per_component**2 + 0.0**2) / 2)  # 2.1213
    arithmetic_mean = per_component / 2  # 1.5 -- the wrong summary
    assert baseline.shape == (1,)
    assert abs(float(baseline[0]) - rms) <= 4 * _EPS32 * rms
    # Non-vacuity: the RMS and the mean are far apart at this fixture, so the assertion
    # above genuinely selects between them rather than passing for either.
    assert abs(rms - arithmetic_mean) > 1e3 * (4 * _EPS32 * rms)


def test_init_diffusion_from_qv_refuses_a_zero_diffusion_model() -> None:
    """§2 Gate 2 models have their head frozen out of the graph; a baseline there is a lie."""
    gate = MPINeuralSDE(2, hidden=4, layers=2, g_hidden=4, g_layers=2, zero_diffusion=True)
    with pytest.raises(ValueError, match="zero_diffusion"):
        gate.init_diffusion_from_qv(_constant_increment_paths(torch.tensor([0.6, 0.2])), 0.04)


# ---------------------------------------------------------------------------
# §4 F8 -- diffusion_certificate.  A bound that is never attained is not a certificate,
# so both constants are checked for tightness, not merely for holding.
# ---------------------------------------------------------------------------


def test_diffusion_certificate_sup_entry_is_attained_not_merely_an_upper_bound() -> None:
    r"""``sup_entry = g_min + softplus(max_i(||W_i||_1 + |b_i|))`` is the true supremum.

    Construction that makes the bound attainable, rather than a tolerance fitted to an
    observation.  With ``g_layers = 2`` the trunk is ``Linear(D, h) -> tanh``; set that
    ``Linear`` to ``50 * I`` with zero bias and ``h = D``, so ``tanh(50 z_j)`` saturates to
    ``+-1`` (``tanh(10) = 0.9999999958``, which is exactly ``1.0`` in float32) and **every**
    sign pattern in ``{-1, +1}^D`` is reachable by choosing the signs of ``z``.  The head
    argument ``W_i . h + b_i`` then attains ``||W_i||_1 + |b_i|`` at
    ``h = sign(W_i) * sign(b_i)``, which is the exact quantity the certificate maximises.

    Tolerance: the softplus of a value of size ~4 in float32 -> ``8 * eps32 * sup_entry``.
    Measured shortfall 1.8e-08 relative.
    """
    d = 2
    model = MPINeuralSDE(d, hidden=4, layers=2, diffusion_head="diagonal", g_hidden=d, g_layers=2)
    head = model.diff_head
    weight = torch.tensor([[0.7, -1.3], [0.4, 0.9]])
    bias = torch.tensor([2.0, -0.5])
    with torch.no_grad():
        trunk = cast(nn.Linear, head.trunk[0])
        trunk.weight.copy_(50.0 * torch.eye(d))
        trunk.bias.zero_()
        head.head.weight.copy_(weight)
        head.head.bias.copy_(bias)

    cert = model.diffusion_certificate()
    radius = weight.abs().sum(dim=1) + bias.abs()  # ||W_i||_1 + |b_i|
    i = int(radius.argmax())
    corner = 0.2 * torch.sign(weight[i]) * torch.sign(bias[i])  # |50 * 0.2| = 10 -> tanh == 1
    z = torch.stack([corner, -corner, torch.zeros(d)])
    observed = float(model.diffusion(torch.tensor(0.0), z).detach().abs().max())

    assert observed <= cert["sup_entry"] * (1 + 8 * _EPS32)
    # Tightness == non-vacuity: an arbitrarily large "bound" would pass the line above.
    assert observed >= cert["sup_entry"] * (1 - 8 * _EPS32)
    assert cert["sup_entry"] > 10 * head.g_min  # the bound is not sitting at the floor


def test_diffusion_certificate_lipschitz_is_attained_and_carries_the_sqrt_d_factor() -> None:
    r"""``lipschitz = prod_i ||W_i||_2`` (times ``sqrt(D)`` for the isotropic head) is attained.

    The ``sqrt(D)`` factor is the part that is easy to lose: ``ScalarDiffusion`` replicates
    one scalar across ``D`` components, so ``||g(z1) - g(z2)||_F = sqrt(D) |s(z1) - s(z2)|``
    while the product of spectral norms only bounds ``|s(z1) - s(z2)|``.  Drop it and the
    certificate is a **false** bound -- the empirical secant below exceeds it by ``sqrt(2)``.

    Construction (float64, see below).  Trunk ``Linear(2, 1)`` with ``w = (0.6, 0.8)``,
    ``||w||_2 = 1``, zero bias; head ``Linear(1, 1)`` with ``v = 1.7`` and bias ``B = 30``.
    Probe along ``w`` itself, ``z2 - z1 = delta * w`` with ``delta = 1e-4``, so
    ``s(z2) - s(z1) = v * tanh(delta ||w||)`` and the secant is
    ``sqrt(2) |v| ||w|| * (1 - (delta ||w||)^2 / 3 + O(delta^4))``.

    Two deliberate choices, both of which are convention notes worth stating:

    * ``B = 30`` puts **both** endpoints above ``torch.nn.functional.softplus``'s default
      ``threshold = 20``, where the implementation returns its argument exactly.  At
      ``B = 20`` the two endpoints straddle the threshold and the resulting
      ``log(1 + e^-20) = 2.06e-09`` offset contaminates a ``1.7e-4`` increment -- measured,
      it inflates the shortfall from 3.3e-09 to 1.5e-06.  That is an artefact of the
      library, not of the certificate.
    * float64, because a secant with ``delta = 1e-4`` on values of size 30 loses
      ``eps * 30 / 1.7e-4`` to cancellation: 2.4e-03 relative in float32 (which would swamp
      the effect) against 4e-11 in float64.

    Tolerance: the Taylor remainder ``(delta ||w||)^2 / 3 = 3.33e-09`` plus the float64
    cancellation term, rounded up to ``1e-7``.  Measured shortfall: 3.3398e-09.
    """
    model = MPINeuralSDE(2, hidden=4, layers=2, diffusion_head="scalar", g_hidden=1, g_layers=2)
    model = model.double()
    head = model.diff_head
    w = torch.tensor([[0.6, 0.8]], dtype=torch.float64)  # ||w||_2 = 1 exactly
    with torch.no_grad():
        trunk = cast(nn.Linear, head.trunk[0])
        trunk.weight.copy_(w)
        trunk.bias.zero_()
        head.head.weight.copy_(torch.tensor([[1.7]], dtype=torch.float64))
        head.head.bias.copy_(torch.tensor([30.0], dtype=torch.float64))

    cert = model.diffusion_certificate()
    delta, t = 1e-4, torch.tensor(0.0, dtype=torch.float64)
    z1 = torch.zeros(1, 2, dtype=torch.float64)
    z2 = delta * w
    g1 = model.diffusion(t, z1).detach()
    g2 = model.diffusion(t, z2).detach()
    secant = float((g2 - g1).norm() / (z2 - z1).norm())

    assert secant <= cert["lipschitz"]  # the certificate must be a genuine upper bound
    # Tightness == non-vacuity, and simultaneously the sqrt(D) check: the secant is within
    # 1e-7 of the bound, so a bound smaller by sqrt(2) (the no-sqrt(D) variant) is violated.
    assert secant >= cert["lipschitz"] * (1 - 1e-7)
    assert secant > cert["lipschitz"] / math.sqrt(2)


@pytest.mark.parametrize("head", HEADS)
def test_diffusion_certificate_bounds_hold_at_weights_no_optimiser_would_reach(
    head: DiffusionHeadName,
) -> None:
    """The §4 F8 guarantee is claimed for *every* parameter value, not for the initialisation.

    Both constants are recomputed from the weights, never sampled, so this drives the head
    far from init (weights ~ N(0, 1.5^2), states ~ N(0, 5^2)) and checks the two claims the
    non-explosion argument rests on: a uniform entry bound and a Lipschitz secant bound.
    """
    d = 3
    model = MPINeuralSDE(
        d, hidden=4, layers=2, diffusion_head=head, g_hidden=6, g_layers=3,
        **_head_kwargs(head, d),
    )
    gen = seed_everything(5).fork(f"cert-{head}")
    with torch.no_grad():
        for p in model.diff_head.parameters():
            p.copy_(torch.randn(p.shape, generator=gen) * 1.5)

    cert = model.diffusion_certificate()
    z = torch.randn(2000, d, generator=gen) * 5.0
    g = model.diffusion(torch.tensor(0.0), z).detach()
    lo, hi = z[:1000], z[1000:]
    secant = ((g[:1000] - g[1000:]).flatten(1).norm(dim=-1) / (lo - hi).norm(dim=-1)).max()

    assert float(g.abs().max()) <= cert["sup_entry"]
    assert float(secant) <= cert["lipschitz"]
    # Non-vacuity: the probe actually exercises a non-trivial g.  Without this the two
    # assertions above would pass on a head that returned a constant.
    assert float(g.abs().max()) > 1.0
    assert float(secant) > 1e-2


def test_diffusion_certificate_of_a_zero_diffusion_model_is_exactly_zero() -> None:
    """§2 Gate 2: ``g == 0`` has ``sup_entry = lipschitz = 0``, and that is the true answer,
    not a placeholder -- a non-zero certificate here would mean the frozen head is still
    being read.

    Measured aside worth knowing before reading a log: an *unfrozen* head also certifies
    ``lipschitz = 0.0`` at initialisation, because ``DiffusionHead.__init__`` sets
    ``head.weight`` to zeros, so ``g_phi`` really is constant in ``z`` and the constant
    really is 0.  ``lipschitz == 0`` therefore does **not** distinguish a Gate-2 model from
    a fresh one; ``sup_entry`` does.
    """
    gate = MPINeuralSDE(2, hidden=4, layers=2, g_hidden=4, g_layers=2, zero_diffusion=True)
    assert gate.diffusion_certificate() == {"sup_entry": 0.0, "lipschitz": 0.0}
    z = torch.randn(6, 2, generator=seed_everything(6).fork("gate"))
    assert torch.equal(gate.diffusion(torch.tensor(0.0), z), torch.zeros(6, 2))

    fresh = MPINeuralSDE(2, hidden=4, layers=2, g_hidden=4, g_layers=2)
    assert fresh.diffusion_certificate()["lipschitz"] == 0.0  # zero-init head weight
    assert fresh.diffusion_certificate()["sup_entry"] > 0.0

    # Non-vacuity: once the head weight is non-zero both constants are strictly positive,
    # so the zeros above are a property of zero_diffusion rather than of this architecture.
    gen = seed_everything(6).fork("live")
    with torch.no_grad():
        for p in fresh.diff_head.parameters():
            p.copy_(torch.randn(p.shape, generator=gen))
    assert fresh.diffusion_certificate()["sup_entry"] > 0.0
    assert fresh.diffusion_certificate()["lipschitz"] > 0.0


def test_diagonal_head_shape_and_head_registry_agree() -> None:
    """``DIFFUSION_HEAD_CLASSES`` is the only name -> class map; a new head must land here.

    Cheap, but it is what makes every ``@parametrize("head", HEADS)`` above cover the whole
    registry rather than a hard-coded list that silently falls behind.
    """
    expected = {
        "scalar": ScalarDiffusion,
        "diagonal": DiagonalDiffusion,
        "cholesky": CholeskyDiffusion,
        "rectangular": RectangularDiffusion,
    }
    assert expected == DIFFUSION_HEAD_CLASSES
    # The registry is the config vocabulary too, and a name in one and not the other is a
    # config field that either cannot be built or cannot be validated.  `"rectangular"`
    # landed in both on 2026-07-29; before that it was in neither and §5 Tier 3 was
    # unreachable from a config.
    assert set(DIFFUSION_HEAD_CLASSES) == set(DIFFUSION_HEADS)
    assert set(HEADS) == set(DIFFUSION_HEAD_CLASSES)
    torch.manual_seed(0)
    z = torch.randn(5, 3, generator=seed_everything(7).fork("registry"))
    net = DiagonalDiffusion(3, 8, 3, g_min=1e-3, g0=0.1)
    assert net.n_out == 3 and net.noise_type == "diagonal"
    assert net(torch.tensor(0.0), z).shape == (5, 3)
