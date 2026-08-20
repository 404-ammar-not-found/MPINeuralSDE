r"""Tier-1b exactness gate for the Langevin pendulum (§5 Tier 1b, §6 axes 2 and 5, §3).

:class:`~mpinde.systems.sde.langevin_pendulum.LangevinPendulum` is the only system in
``systems/`` that is conservative, noisy **and** ergodic at once, so it is the only one whose
Ito-corrected energy axis has an exact zero-Monte-Carlo-error target.  Everything it claims is
a closed form; this module is where each of those closed forms is compared against something
that was computed a different way -- a tensor Gauss-Legendre quadrature, ``mpmath`` at 40
digits, a Kolmogorov-Smirnov test against the exact CDFs, and a long Euler-Maruyama rollout
that shares no code with any of them.

What is tested, and against what
--------------------------------

=============================================  ==============================================
quantity                                       independent reference
=============================================  ==============================================
``exp(stationary_log_density - log_partition)``  ``1``, by 200x400-node Gauss-Legendre
``log_partition``                              ``mpmath.besseli`` and ``mpmath.quad``, 40 dps
``sample_stationary`` marginals                ``N(0, T)`` and ``vonMises(0, 1/T)``, KS
``sample_stationary`` factorisation            ``corr(cos q, p^2) = 0`` (exact independence)
``ito_hamiltonian_rate``                       ``-gamma p^2 + sigma^2/2``, then ``0`` in mean
``entropy_production_rate``                    ``0.0`` exactly (equilibrium, all parameters)
``fdt_residual`` (momentum slice)              ``0`` at truth, ``|a^2-1|`` at ``sigma -> a sigma``
long Euler rollout                             ``E[p^2] = T``, ``E[cos q] = I_1/I_0``,
                                               ``E[H] =`` :meth:`stationary_mean_energy`, and
                                               ``KL -> 0`` against its own finite-``n`` null
``gamma -> 0``                                 FINDINGS E3: ``dE[H]/dt = sigma^2/2``, via
                                               ``StochasticPendulum.expected_hamiltonian``
``missing_capabilities``                       ``()``
=============================================  ==============================================

Tolerance policy -- ``K_SIGMA = 4``, systematic error budgeted separately
------------------------------------------------------------------------

The policy is ``tests/test_gate1_ou.py``'s, deliberately unchanged so the two gates are
comparable.  Every Monte-Carlo assertion is ``|estimate - exact| <= K_SIGMA * stderr``.
``K_SIGMA = 4`` is Bonferroni, fixed *a priori*: this module makes ~60 scalar comparisons, so
a 1% family-wise false-alarm rate needs a per-comparison two-sided level of ``0.01/60 =
1.7e-4``, i.e. ``z = 3.76``; 4 rounds up.  No tolerance here was obtained by running the test
and picking a number that passed, and the margin has to survive a *change of seed* or the gate
reports the seed rather than the code.  Measured across three seeds at the rig below (the
long-rollout moments, which are the loosest assertions in the file)::

    seed        z(E[p^2])   z(E[cos q])   z(E[H])
    1             -2.25        +1.57        -2.68
    2             -0.25        -0.70        +0.35
    3             +1.60        -0.25        +1.28

so the worst draw of three is 2.68 sigma against a 4 sigma bar.

**Two systematic errors are budgeted separately, at ``BIAS_BUDGET = 0.5`` standard errors
each, and neither is folded into the 4 sigma.**

1. *Euler-Maruyama discretisation.*  Unlike Tier 0 this SDE is nonlinear, so the EM bias has
   no closed form.  It is therefore **measured**, by re-running the identical rig at ``dt/2``
   under **common random numbers** (the same named Brownian stream, so the difference is the
   step size and not the draw) and asserting the shift is under ``BIAS_BUDGET`` MC standard
   errors -- the same licence :func:`test_gate1_ou.
   test_euler_discretisation_bias_is_inside_the_monte_carlo_budget` provides algebraically.
   Measured at ``DT_STAT = 1e-3``: ``0.06 / 0.03 / 0.06`` se for ``E[p^2] / E[cos q] / E[H]``.
   This matters here more than usual: the module docstring of the system measures a **+1.8%**
   weak bias in ``E[p^2]`` at :data:`~mpinde.core.config.CoreConfig.dt` ``= 1e-2``, which is
   5.4 se at this ensemble size, so ``DT_STAT`` is an eighth of the config default on purpose.
2. *Residual friction in the ``gamma -> 0`` arm.*  E3 is the ``gamma = 0`` statement and
   ``gamma > 0`` is enforced by the constructor, so the E3 line is approached, never reached.
   The deficit is exactly ``gamma * int E[p^2] ds``, computed from the run's own ``E[p^2]``
   curve and asserted below ``BIAS_BUDGET`` se.  It is not negligible by assumption: the same
   test asserts that **ten times** this friction would consume more than the budget (measured
   ``1.02`` se), i.e. the ensemble is large enough to see friction if there were any.

Mutation table -- what these assertions actually catch
------------------------------------------------------

A test that has never been made to fail is testimony.  Each mutation below was injected into
``src/mpinde/systems/sde/langevin_pendulum.py``, ``pytest tests/test_langevin_pendulum.py``
was run in a subprocess, and the outcome recorded verbatim.  ``F`` = failed (caught), ``.`` =
passed (blind).  Columns are the nine test functions in file order::

    #  mutation                                   norm logZ  KS  ito zero mom  KL  E3 caps  n
    1  T = sigma^2/gamma  (factor 2 dropped)       .    F    .    F   F    F   F   .   .   5
    2  drift: -gamma*p -> +gamma*p                 .    .    .    F   .    F   F   .   .   3
    3  drift: -sin(q)   -> +sin(q)                 .    .    .    F   .    F   F   F   .   4
    4  diffusion: g[1,0] = sigma -> sigma**2       .    .    .    F   .    F   F   F   .   4
    5  log_partition: drop the log(2*pi) term      F    F    .    .   .    .   F   .   .   3
    6  sample_stationary: q uniform, not vonMises  .    .    F    .   .    .   F   .   .   2
    7  log_partition: ive(0, k) -> i0(k)           .    F    .    .   .    .   .   .   .   1

Every mutation is caught, but the *columns* are where the information is, and four of them
are worth stating plainly.

* **A test whose reference is built from ``system.temperature`` cannot see a wrong
  ``temperature``.**  Mutation 1 halves ``T`` and yet the normalisation test and the KS test
  are blind to it, because both sides of each move together: the density is renormalised, and
  the sampler draws from the same wrong law the reference CDF is built from.  The ``log Z``
  test escapes only because its ``mpmath`` reference recomputes ``T = sigma^2/(2 gamma)``
  from the *constructor arguments*.  That is not an incidental detail of how it was written;
  it is the reason it is a check at all, and any future assertion on this class that takes
  ``T`` from the object is worth exactly nothing against this mutation.
* **The friction sign (2) is invisible to the ``gamma -> 0`` test, by construction.**  That
  test runs at ``GAMMA_E3 = 1e-3``, where a term contributing 0.1 se cannot change sign
  visibly.  This is not a weakness to paper over: the ``gamma -> 0`` arm exists to reconnect
  to E3, and E3 *is* the ``gamma = 0`` statement.  The friction sign is caught hard elsewhere
  -- pointwise at ``1e-12`` by the Ito test, and by the rollout, where ``+gamma p`` is an
  unstable system whose moments run away.
* **A uniform ``q`` (6) is caught by the KS test and by one non-vacuity guard, and by nothing
  else.**  The sampler's ``p`` marginal, the independence check, every ``log Z`` assertion and
  the whole rollout are untouched by it -- the rollout does not consume the sampler at all
  except as the KL null.  The second catch is instructive: the KL test's main assertion
  *loosens* under this mutation (a wrong null inflates the budget it compares against), and
  what fails is the guard that the budget stay far below ``log(2 pi)/2``.  A budget-style
  assertion without such a guard would have been converted into a pass by the bug it exists to
  find.
* **The two families are disjoint, and that is the correct structure.**  Nothing in the
  density family (norm, logZ, KS) catches mutations 2-4, and nothing in the dynamics family
  (ito, zero, mom, E3) catches 5-7.  ``rho_inf`` depends on the drift and the diffusion *only*
  through ``T``, so a drift error that leaves ``T`` alone is invisible to every quadrature
  here, and a normalisation error is invisible to every trajectory.  Neither family implies
  the other, which is why both are present.

Mutation 7 is the narrowest, caught once: ``i0`` overflows only for ``kappa > 713``, so it is
visible only in the ``T = 1e-3, 1e-4`` rows of the ``log Z`` sweep.  Those rows are in the
sweep for exactly this reason -- at the class defaults (``kappa = 5.3``) ``i0`` and ``ive``
agree to round-off and no test in this repository could tell them apart.

Relationship to ``tests/test_systems_symbolic.py``
--------------------------------------------------

That module carries the *symbolic* Fokker-Planck necessity proof for
``T = sigma^2/(2 gamma)`` (SymPy) and a set of moment-level checks on the same class.  This
module is deliberately the numerical-exactness arm: where the two overlap in subject they do
not overlap in reference -- ``dblquad`` there against Gauss-Legendre and ``mpmath`` here,
5-standard-error moments there against KS tests on the full CDF here.  The float32 arm of the
``log_partition_abs_error`` bound (the dtype the harness actually runs at) lives there and is
not repeated.

Runtime: 8.3 s on one CPU core (9 tests), dominated by the two rollouts of :func:`stat_rig`
and the ``gamma -> 0`` ensemble.  All randomness routes through
:func:`~mpinde.core.seeding.seed_everything` and named Brownian streams, so the module is
bit-deterministic given :data:`SEED`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mpmath as mp
import numpy as np
import pytest
import torch
from scipy.special import ive
from scipy.stats import kstest, norm
from torch import Tensor

from mpinde.core.seeding import SeedContext, seed_everything
from mpinde.experiments.evaluation import REQUIRED_CAPABILITIES, missing_capabilities
from mpinde.metrics.deterministic import ito_hamiltonian_rate
from mpinde.metrics.distributional import kl_to_log_density
from mpinde.metrics.thermo import fdt_residual
from mpinde.sde.solvers import SDESolver
from mpinde.systems.ode.pendulum import StochasticPendulum
from mpinde.systems.sde.langevin_pendulum import LangevinPendulum

# --- pre-registered tolerance policy (see module docstring) -------------------------------
K_SIGMA = 4.0
#: Fraction of a Monte-Carlo standard error that systematic (discretisation, residual
#: friction) bias may consume.  Budgeted separately from ``K_SIGMA``, never inside it.
BIAS_BUDGET = 0.5

SEED = 20260810

#: ``(sigma, gamma)`` pairs for the parameter sweeps.  Chosen to span two decades of ``T``
#: (0.0225 / 0.1885 / 1.0), because every closed form here is a function of ``T`` alone and a
#: single-``T`` check cannot separate "correct" from "correct at one point".
PARAMS = ((0.7, 1.3), (0.3, 2.0), (1.0, 0.5))

# --- stationary rollout rig ----------------------------------------------------------------
N_PATHS = 4096
DT_STAT = 1e-3  # 1/10th of CoreConfig.dt; the system's docstring measures +1.8% at 1e-2
T_STAT = 12.0  # ~15 energy relaxation times (rate 2 gamma = 2.6) from the cold start (0, 0)
KL_K = 8  # k-NN order; the least-biased setting for d = 2 measured in test_gate1_ou

# --- gamma -> 0 (FINDINGS E3) rig -----------------------------------------------------------
SIGMA_E3 = 0.5
GAMMA_E3 = 1e-3  # friction deficit = 0.10 se over the horizon; 10x it = 1.02 se (asserted)
T_E3 = 2.0
DT_E3 = 1e-3
N_PATHS_E3 = 8192


@pytest.fixture(scope="module", autouse=True)
def _float64() -> object:
    """Build every system and every reference under float64.

    Autouse **and** module-scoped, like ``test_gate1_ou``: the buffers are created at
    ``torch.get_default_dtype()`` *at construction time*, so a float32 default would put an
    8e-8 relative error into ``T`` and there would be nothing exact left to test.  Torn down
    at the end of the module so it cannot leak into whatever pytest collects next.
    """
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(previous)


def _wrap(q: Tensor) -> Tensor:
    """``q`` into ``[-pi, pi)`` -- the circle the invariant measure actually lives on.

    Not cosmetic.  ``dq = p dt`` carries no wrapping, so the solver returns ``q`` on
    ``\\mathbb R``, where the normaliser diverges and there is no invariant probability
    measure at all.  Any *sample*-based comparison against ``rho_inf`` -- the k-NN KL below,
    or the harness's ``w2`` -- is a comparison against a distribution that does not exist
    unless this is applied first (gap A in the system's module docstring).
    """
    return torch.remainder(q + math.pi, 2.0 * math.pi) - math.pi


def _exact_cos(temperature: float) -> float:
    """``E_rho[cos q] = I_1(1/T)/I_0(1/T)``, via the exponentially scaled Bessels."""
    kappa = 1.0 / temperature
    return float(ive(1, kappa)) / float(ive(0, kappa))


def _mean_and_stderr(values: Tensor) -> tuple[float, float]:
    """``(mean, stderr)`` of an i.i.d. sample -- one path per draw, so ``ddof`` is irrelevant."""
    return float(values.mean()), float(values.std()) / math.sqrt(values.numel())


# ===========================================================================================
# 1.  The invariant measure, by quadrature -- no Monte Carlo, no error bar to hide behind
# ===========================================================================================


def _normalisation(system: LangevinPendulum, n_q: int = 200, n_p: int = 400) -> float:
    r"""``\int\int \exp(\log\rho_\infty)\,dq\,dp`` by tensor-product Gauss-Legendre.

    Gauss-Legendre rather than a uniform grid because the integrand is analytic on the domain,
    where the rule converges geometrically: 200 nodes in ``q`` and 400 in ``p`` reach 4e-14,
    i.e. round-off, so the quadrature is not the error term in the assertion below.  The
    ``p`` range is truncated at 14 stationary standard deviations, where the Gaussian factor
    is ``e^{-98}`` and the omitted tail is ~40 orders below the tolerance.

    **This shares nothing with the implementation.**  ``log_partition`` is a Bessel closed
    form; this is a 2-D quadrature of ``exp(-H/T)`` built here, so agreement is a statement
    about the identity and not about a common subexpression.
    """
    temperature = system.temperature
    x_q, w_q = np.polynomial.legendre.leggauss(n_q)
    limit = 14.0 * math.sqrt(temperature)
    x_p, w_p = np.polynomial.legendre.leggauss(n_p)
    grid_q, grid_p = np.meshgrid(math.pi * x_q, limit * x_p, indexing="ij")
    z = torch.stack([torch.as_tensor(grid_q), torch.as_tensor(grid_p)], dim=-1)
    density = torch.exp(system.stationary_log_density(z) - system.log_partition()).numpy()
    return float(np.einsum("i,j,ij->", math.pi * w_q, limit * w_p, density))


def test_stationary_log_density_normalises_to_exactly_one(_float64: object) -> None:
    r"""``\int \exp(\log\rho_\infty - \log Z) = 1`` on ``[-\pi,\pi) \times \mathbb R``.

    This is the assertion that ties :meth:`stationary_log_density` and :meth:`log_partition`
    to each other *and* to the domain.  ``HasStationaryLogDensity`` only promises a density up
    to an additive constant, so nothing else in the codebase can notice if ``log Z`` is off:
    a self-normalised KL, a score, a Metropolis ratio are all invariant to it.  What is not
    invariant is ``kl_to_log_density(..., log_z=...)``, which axis 2 reports as an **absolute**
    number of nats -- so an error here is a constant offset in a reported table cell, on every
    model, invisible in every relative comparison.

    The domain is the other half.  A ``log Z`` computed over ``q \in \mathbb R`` (there is no
    such thing -- the normaliser diverges) or with a stray ``2\pi`` shifts this integral by
    exactly that factor: dropping the ``log(2\pi)`` term returns ``6.283``, which is ``6e14``
    times the tolerance.  Measured residual at the three parameter pairs: ``3.4e-14``,
    ``3.9e-14``, ``3.0e-14``, i.e. quadrature round-off.
    """
    for sigma, gamma in PARAMS:
        system = LangevinPendulum(sigma=sigma, gamma=gamma)
        assert abs(_normalisation(system) - 1.0) < 1e-11, (sigma, gamma)


def test_log_partition_matches_mpmath_inside_its_own_reported_error_bound(
    _float64: object,
) -> None:
    r"""``\log Z`` against ``mpmath`` at 40 digits, at the tolerance the class itself reports.

    Two independent references, because they fail differently:

    * ``mpmath.besseli(0, 1/T)`` -- a different implementation of the same special function
      than :func:`scipy.special.ive`, at 40 digits, which pins the *value*;
    * ``mpmath.quad`` of ``\int_{-\pi}^{\pi} e^{\cos q/T} dq`` -- no Bessel function at all,
      which pins the *identity* A&S 9.6.16 that the closed form rests on.

    The tolerance is :meth:`log_partition_abs_error`, not a number chosen here.  That is the
    point: a reported error bar that nothing compares against is decoration, and this bound is
    reported as ``axis2_log_partition_abs_error``.  It is also asserted non-vacuous (positive,
    and below ``1e-9``) so the comparison cannot pass by being loose.

    ``T = 1e-3`` and ``1e-4`` are in the sweep as the ``ive``-not-``i0`` regression guard:
    ``math.log(scipy.special.i0(1e3))`` is ``+inf``, which would make ``log Z`` and therefore
    axis 2's KL silently infinite.  Measured errors, float64 buffers: ``0.0`` (T=0.1885),
    ``7.1e-15`` (T=0.0225), ``4.4e-16`` (T=1.0), ``0.0`` (T=1e-3), ``0.0`` (T=1e-4), against
    bounds ``8.4e-15`` ... ``1.3e-11``.
    """
    mp.mp.dps = 40
    cases = [*PARAMS, (math.sqrt(2e-3), 1.0), (math.sqrt(2e-4), 1.0)]
    for sigma, gamma in cases:
        system = LangevinPendulum(sigma=sigma, gamma=gamma)
        bound = system.log_partition_abs_error()
        assert 0.0 < bound < 1e-9, (sigma, gamma, bound)
        assert math.isfinite(system.log_partition()), (sigma, gamma)

        temperature = mp.mpf(sigma) ** 2 / (2 * mp.mpf(gamma))
        kappa = 1 / temperature
        gaussian = mp.sqrt(2 * mp.pi * temperature)
        by_bessel = mp.log(gaussian * 2 * mp.pi * mp.besseli(0, kappa))
        by_quad = mp.log(
            gaussian
            * mp.quad(lambda q, k=kappa: mp.e ** (k * mp.cos(q)), [-mp.pi, 0, mp.pi])
        )
        for reference in (by_bessel, by_quad):
            assert abs(system.log_partition() - float(reference)) <= bound, (sigma, gamma)


# ===========================================================================================
# 2.  sample_stationary: the exact marginals, by KS -- not by moments
# ===========================================================================================


def _von_mises_cdf(x: np.ndarray, kappa: float, n_terms: int = 80) -> np.ndarray:
    r"""Exact ``vonMises(0, \kappa)`` CDF on ``[-\pi, \pi)`` by its Fourier series.

    .. math::
        F(x) = \frac{x+\pi}{2\pi}
             + \frac{1}{\pi}\sum_{j\ge1} \frac{I_j(\kappa)}{I_0(\kappa)}\frac{\sin jx}{j}

    (Abramowitz & Stegun 9.6.19 term by term).  The ratios are formed from
    :func:`~scipy.special.ive`, so the exponential factor cancels and the series is stable at
    every ``\kappa`` used here; ``I_j/I_0`` falls off super-geometrically in ``j`` past
    ``\kappa``, so 80 terms is exact to double precision at ``\kappa = 5.3``.
    """
    ratios = ive(np.arange(1, n_terms + 1), kappa) / ive(0, kappa)
    j = np.arange(1, n_terms + 1)[:, None]
    return (x + math.pi) / (2 * math.pi) + (
        ratios[:, None] * np.sin(j * x[None, :]) / (j * math.pi)
    ).sum(0)


def test_sample_stationary_matches_the_exact_marginals_by_ks(_float64: object) -> None:
    r"""``p \sim N(0,T)`` and ``q \sim vonMises(0, 1/T)``, by Kolmogorov-Smirnov, plus exact
    independence and the wrapping contract.

    **Why KS and not moments.**  The sampler is an inverse-CDF construction on a
    200,001-point grid, i.e. an approximation whose error is a *shape* error spread over the
    whole distribution; ``E[cos q]`` compresses that to one number and a wrong-shape sampler
    can match it.  KS compares the entire CDF, which is exactly the failure mode the grid
    could have.  It is also the only assertion in this file that a uniform ``q`` does not
    survive (mutation 6 in the module docstring).

    The level is Bonferroni over the two KS tests at a 1% family-wise rate: ``0.01/2``, and
    ``1e-3`` rounds that down.  Measured at ``n = 200,000``: ``D = 1.4e-3, p = 0.82`` for
    ``p``; ``D = 2.3e-3, p = 0.25`` for ``q`` (the KS 5% critical value at this ``n`` is
    ``3.0e-3``, so the grid sampler's own ``1.6e-3`` bias is already under the Monte-Carlo
    floor).

    Independence is exact rather than asymptotic here -- ``e^{-H/T}`` factorises on a product
    domain -- so a *correlation* is the right probe: a sampler that reproduced both marginals
    while coupling them through a shared uniform draw would pass both KS tests and fail this.
    """
    n = 200_000
    system = LangevinPendulum()
    temperature = system.temperature
    z = system.sample_stationary(n, generator=seed_everything(SEED).fork("lp-sampler"))
    q, p = z[:, 0].numpy(), z[:, 1].numpy()

    # The wrapping contract: on the real line there is no rho_inf to be a reference for.
    assert q.min() >= -math.pi and q.max() < math.pi

    ks_p = kstest(p, norm(0.0, math.sqrt(temperature)).cdf)
    ks_q = kstest(q, lambda x: _von_mises_cdf(x, 1.0 / temperature))
    assert ks_p.pvalue > 1e-3, ks_p
    assert ks_q.pvalue > 1e-3, ks_q

    # Exact factorisation.  se of a sample correlation under independence is 1/sqrt(n).
    assert abs(float(np.corrcoef(np.cos(q), p**2)[0, 1])) <= K_SIGMA / math.sqrt(n)


# ===========================================================================================
# 3.  The exact zeros -- asserted at machine precision, not "small"
# ===========================================================================================


def test_stationary_ito_energy_rate_is_the_closed_form_and_zero_in_mean(
    _float64: object,
) -> None:
    r"""``L H = -\gamma p^2 + \sigma^2/2`` pointwise, and ``E_\rho[L H] = 0``.

    Two assertions of very different character, and both are needed.

    *Pointwise, at ``1e-12``.*  The repo's generator is autograd (Hessian-vector products
    through ``g``); the reference is the hand derivation, in which ``\nabla H\cdot f`` loses
    its Hamiltonian part exactly (``p\sin q - p\sin q``) and ``tr(gg^\top\nabla^2 H)`` loses
    the ``\cos q`` entry of the Hessian to the structural zero in ``g``.  Every sign in the
    drift and the scale of the diffusion are pinned here to round-off.

    *In mean, at ``K_SIGMA``.*  This is the §4 F4 statement itself and it is a statement about
    ``T``: the rate averages to zero **iff** ``E[p^2] = \sigma^2/(2\gamma)``, which is why a
    factor-2 error in the temperature is caught here and not merely in the density.  It is
    what gives :func:`~mpinde.metrics.deterministic.invariant_drift` a *flat* target on this
    system, and it is checked on exact ``\rho_\infty`` draws so no discretisation error enters.

    Non-vacuity is asserted, not assumed: the ratio of the ``\sigma^2/2`` offset to the
    standard error of the mean is required to exceed ``10 K_SIGMA``, so "zero" here is a
    resolved zero and not an unresolvable one.
    """
    system = LangevinPendulum()
    z = system.sample_stationary(20_000, generator=seed_everything(SEED).fork("lp-ito"))

    rate = ito_hamiltonian_rate(system, z)
    closed = -float(system.gamma) * z[:, 1] ** 2 + 0.5 * float(system.sigma) ** 2
    assert float((rate - closed).abs().max()) < 1e-12

    mean, stderr = _mean_and_stderr(rate)
    assert abs(mean) <= K_SIGMA * stderr, (mean, stderr)
    # ... and the zero is a cancellation of two resolved terms, not of two invisible ones.
    assert 0.5 * float(system.sigma) ** 2 > 10.0 * K_SIGMA * stderr, stderr


def test_entropy_production_and_fdt_residual_are_exact_zeros(_float64: object) -> None:
    r"""``e_p = 0`` exactly at every ``(\gamma,\sigma)``, and ``R_{fdt} = 0`` at truth.

    ``e_p`` is a *structural* zero on this system -- detailed balance under momentum reversal
    -- unlike ``DoubleWell2D``'s, which is the tunable ``circulation = 0``.  Asserted as exact
    equality because the method returns a literal: any arithmetic appearing there would itself
    be the bug.

    The FDT half is the §3 drift-diffusion coupling claim in its measurable form, and the
    **momentum-slice** call is the only exact one on this system: the full 2-D form would need
    ``\gamma_{arg}^{-1} = diag(0,\gamma)``, which is singular, and the harness's
    ``gamma=1.0, temperature=\sigma^2/2`` convention scores a perfect model ``0.7071`` here
    (gap D).  On the slice ``M = 2T\gamma = \sigma^2``, so the residual is zero iff the learned
    noise is ``\sigma`` exactly.

    Zero at truth is the weak half.  The *steepness* is the useful half and is asserted
    against its closed form: under ``\sigma \to a\sigma`` the residual is exactly ``|a^2-1|``,
    so a 5% error in ``\sigma`` is a 10.25% residual -- ten percentage points clear of the
    truth, at a metric whose collapsed-``g`` anchor is exactly ``1``.
    """
    for sigma, gamma in PARAMS:
        assert LangevinPendulum(sigma=sigma, gamma=gamma).entropy_production_rate() == 0.0

    system = LangevinPendulum()
    sigma, gamma = float(system.sigma), float(system.gamma)
    g_true = torch.full((4096, 1), sigma)

    def residual(scale: float) -> float:
        return fdt_residual(
            g_true * scale, gamma=1.0 / gamma, temperature=system.temperature
        ).value

    assert residual(1.0) == 0.0
    for scale in (1.05, 0.95, 1.2):
        assert abs(residual(scale) - abs(scale**2 - 1.0)) < 1e-12, scale
    assert abs(residual(0.0) - 1.0) < 1e-12


# ===========================================================================================
# 4.  A long rollout: the simulated law converges to rho_inf
# ===========================================================================================


@dataclass(frozen=True)
class StatRig:
    """One cold-start Euler rollout to ``T_STAT``, plus its ``dt/2`` common-random-numbers twin."""

    system: LangevinPendulum
    ctx: SeedContext
    final: Tensor  # (B, D) at T_STAT, dt = DT_STAT
    final_half: Tensor  # (B, D) at T_STAT, dt = DT_STAT / 2, same Brownian path


@pytest.fixture(scope="module")
def stat_rig(_float64: object) -> StatRig:
    """Two rollouts from the cold start ``(0,0)``, sharing one Brownian stream.

    Cold start on purpose: starting from :meth:`sample_stationary` would test *invariance*
    (the sampler is already exact, so the ensemble cannot move), whereas the claim under test
    is **convergence** -- that the SDE's own law relaxes onto ``rho_inf`` from somewhere else.
    ``H(0,0) = -1`` against ``E_\\infty[H] = -0.806``, and the energy relaxes at ``2\\gamma``,
    so ``T_STAT = 12`` is ~15 relaxation times.

    The ``dt/2`` twin is drawn from the *same* named stream, so the pair is coupled and their
    difference estimates the discretisation bias alone rather than the bias plus a fresh
    Monte-Carlo draw.
    """
    system = LangevinPendulum()
    ctx = seed_everything(SEED)
    ts = torch.tensor([0.0, T_STAT])
    z0 = torch.zeros(N_PATHS, system.state_dim)

    def roll(dt: float) -> Tensor:
        bm = ctx.brownian(
            (N_PATHS, system.noise_dim),
            0.0,
            T_STAT,
            stream="lp-stationary",
            dtype=torch.float64,
            dt=dt,
        )
        return SDESolver(method="euler", dt=dt).integrate(system, z0, ts, bm=bm)[-1]

    return StatRig(system=system, ctx=ctx, final=roll(DT_STAT), final_half=roll(DT_STAT / 2))


def test_the_long_rollout_reproduces_the_exact_stationary_moments(stat_rig: StatRig) -> None:
    r"""``E[p^2] = T``, ``E[\cos q] = I_1/I_0``, ``E[H] =`` :meth:`stationary_mean_energy`.

    The three quantities are not independent (``H = p^2/2 - \cos q``), and that is the point:
    ``E[H]`` is the number :meth:`stationary_mean_energy` exists to supply as the F4 target,
    and it is only trustworthy if the two moments it is built from are each right.  A model
    that got ``E[p^2]`` and ``E[\cos q]`` wrong in compensating directions would score
    perfectly on the energy axis alone.

    The discretisation bias is asserted separately against ``BIAS_BUDGET``, from the
    common-random-numbers ``dt/2`` twin -- so the ``K_SIGMA`` comparison that follows is a
    statement about the law and not about ``DT_STAT``.  If the bias assertion ever fails,
    ``DT_STAT`` must shrink; loosening the tolerance below it would be recording a
    discretisation artefact as a result (§9).
    """
    system = stat_rig.system
    targets = {
        "p2": (lambda z: z[:, 1] ** 2, system.temperature),
        "cos_q": (lambda z: torch.cos(_wrap(z[:, 0])), _exact_cos(system.temperature)),
        "energy": (system.hamiltonian, system.stationary_mean_energy()),
    }
    for name, (statistic, exact) in targets.items():
        mean, stderr = _mean_and_stderr(statistic(stat_rig.final))
        bias = abs(mean - float(statistic(stat_rig.final_half).mean()))
        assert bias <= BIAS_BUDGET * stderr, (name, bias, stderr)
        assert abs(mean - exact) <= K_SIGMA * stderr, (name, mean, exact, stderr)


def test_the_long_rollout_scores_its_own_kl_null_against_rho_inf(stat_rig: StatRig) -> None:
    r"""``KL(\hat p \| \rho_\infty)`` on the rollout is no worse than on exact draws.

    This is §6 axis 2 run on a *known-correct* model -- the true system integrated by the true
    solver -- so the answer must be the finite-``n`` floor of the estimator rather than zero.
    The Kozachenko-Leonenko entropy term is biased at finite ``n`` and the bias has no closed
    form, so it is **measured on the null** (the same estimator, the same ``n``, the same
    dimension, exact ``\rho_\infty`` draws, truth exactly ``0``) and the assertion is that the
    rollout is no more biased than the null.  Measured at ``n = 4096``: null ``+0.008 +-
    0.006``, rollout ``+0.015 +- 0.006``.

    ``log_z`` is supplied, so this is an **absolute** number of nats and not a shift -- which
    is what makes it sensitive to :meth:`log_partition` at all, and why mutation 5 (a missing
    ``2\pi``) shows up in this column of the table: the KL then misses by ``log(2\pi) = 1.84``
    nats on a perfect model.

    **The non-vacuity guard is load-bearing, not decoration.**  A null-calibrated budget can be
    *widened* by the very bug it is meant to find: under mutation 6 (a uniform ``q`` from the
    sampler) the null is no longer a null, ``budget`` inflates, and the main assertion passes.
    What fails is the second assertion -- that the budget stay far below the ``log(2\pi)``
    scale a wrong ``log Z`` would inject.  Any budget compared against an estimate needs a
    ceiling that does not come from the same estimate.

    The rollout is wrapped first.  Unwrapped, the k-NN entropy is that of a cloud spreading on
    the covering space and the estimator returns a *negative* KL; at these defaults only 0.02%
    of paths have wound by ``T_STAT``, so the effect is small here, but it is the same gap A
    that makes the harness's axis 2 meaningless at ``T = 1``.
    """
    system = stat_rig.system
    log_z = system.log_partition()
    wrapped = torch.stack([_wrap(stat_rig.final[:, 0]), stat_rig.final[:, 1]], dim=-1)

    exact = system.sample_stationary(
        N_PATHS, generator=stat_rig.ctx.fork("lp-kl-null")
    )
    null = kl_to_log_density(exact, system.stationary_log_density, k=KL_K, log_z=log_z)
    got = kl_to_log_density(wrapped, system.stationary_log_density, k=KL_K, log_z=log_z)

    budget = abs(null.value) + K_SIGMA * (null.mc_stderr + got.mc_stderr)
    assert abs(got.value) <= budget, (got, null, budget)
    # Non-vacuity: the budget must be far smaller than the offset a wrong log Z would inject.
    assert budget < 0.5 * math.log(2.0 * math.pi), budget


# ===========================================================================================
# 5.  gamma -> 0: the reconnection to FINDINGS E3
# ===========================================================================================


def test_the_zero_friction_limit_reproduces_the_e3_energy_rate(_float64: object) -> None:
    r"""As ``\gamma \to 0`` this system becomes the E3 fixture: ``dE[H]/dt = \sigma^2/2``.

    FINDINGS **E3** is the established result that the *undamped* pendulum under momentum
    noise has ``E[H(t)] = H(0) + \tfrac12\sigma^2 t`` -- a known straight *line*, which is the
    concrete instance of failure mode F4 (a flat target would rank a collapsed ``g_\phi = 0``
    model first).  This system's generator is ``L H = -\gamma p^2 + \sigma^2/2``, so E3 is
    exactly its ``\gamma \to 0`` limit, and checking the reconnection is the single assertion
    most likely to catch a sign error: it is the only one where the Hamiltonian part of the
    drift has to cancel *against itself* (``p\sin q - p\sin q``) with nothing else present to
    mask a residue.

    Two arms.

    *Pointwise (algebraic).*  ``|L H - \sigma^2/2| = \gamma p^2`` identically, so it is
    asserted against ``\gamma \max p^2`` at three decades of ``\gamma`` -- an equality, not a
    limit, checked to round-off.  The same states are pushed through
    :class:`~mpinde.systems.ode.pendulum.StochasticPendulum`, the E3 fixture itself, and the
    two rates must agree to ``\gamma \max p^2``: this is the tie to the *shipped* E3 system
    rather than to a re-derivation of it.

    *Simulated.*  A cold-start ensemble at ``\gamma = GAMMA_E3``, scored against
    :meth:`~mpinde.systems.ode.pendulum.StochasticPendulum.expected_hamiltonian` -- the E3
    line as the repository ships it, not a copy of the formula.  The residual friction is
    budgeted separately (module docstring, budget 2): the deficit is exactly
    ``\gamma\int E[p^2]ds``, computed from the run's own ``E[p^2]`` curve, and measured at
    ``0.10`` se over this horizon.  That budget is asserted to *bind*: ten times the friction
    would consume ``1.02`` se, more than ``BIAS_BUDGET``, so the ensemble is large enough to
    resolve friction and the agreement with E3 is not agreement by blindness.
    """
    gen = seed_everything(SEED).fork("lp-e3")
    z = torch.randn(2048, 2, generator=gen) * torch.tensor([2.0, 1.0])
    e3_system = StochasticPendulum(sigma=SIGMA_E3)
    e3_rate = ito_hamiltonian_rate(e3_system, z)
    assert float((e3_rate - 0.5 * SIGMA_E3**2).abs().max()) < 1e-14  # E3 itself, state-free

    for gamma in (1e-6, 1e-9, 1e-12):
        rate = ito_hamiltonian_rate(LangevinPendulum(sigma=SIGMA_E3, gamma=gamma), z)
        deficit = gamma * float((z[:, 1] ** 2).max())
        assert float((rate - e3_rate).abs().max()) <= deficit + 1e-14, gamma
        assert deficit > 0.0

    # --- simulated arm -----------------------------------------------------------------
    system = LangevinPendulum(sigma=SIGMA_E3, gamma=GAMMA_E3)
    ctx = seed_everything(SEED + 1)
    ts = torch.arange(0.0, T_E3 + 1e-12, 0.1)
    z0 = torch.zeros(N_PATHS_E3, system.state_dim)
    bm = ctx.brownian(
        (N_PATHS_E3, system.noise_dim), 0.0, T_E3, stream="lp-e3", dtype=torch.float64, dt=DT_E3
    )
    paths = SDESolver(method="euler", dt=DT_E3).integrate(system, z0, ts, bm=bm)

    energy = system.hamiltonian(paths)  # (T, B)
    mean_h, stderr_h = energy.mean(1), energy.std(1) / math.sqrt(N_PATHS_E3)
    line = e3_system.expected_hamiltonian(ts, float(system.hamiltonian(z0[0])))
    assert float(line[-1] - line[0]) == pytest.approx(0.5 * SIGMA_E3**2 * T_E3, rel=1e-12)

    # Systematic arm first: the friction deficit gamma * int E[p^2] ds must be under budget,
    # and 10x it must not be -- otherwise "agrees with E3" would mean "cannot see friction".
    deficit = float(GAMMA_E3 * torch.trapezoid((paths[..., 1] ** 2).mean(1), ts))
    assert deficit <= BIAS_BUDGET * float(stderr_h[-1]), (deficit, float(stderr_h[-1]))
    assert 10.0 * deficit > BIAS_BUDGET * float(stderr_h[-1]), deficit

    z_scores = ((mean_h - line).abs() / stderr_h)[1:]  # t = 0 has zero variance
    assert float(z_scores.max()) <= K_SIGMA, (float(z_scores.max()), mean_h, line)


# ===========================================================================================
# 6.  The harness's own admission check
# ===========================================================================================


def test_missing_capabilities_is_empty_for_this_system(_float64: object) -> None:
    """``missing_capabilities(LangevinPendulum()) == ()`` -- the §5 admission criterion.

    ``hasattr``-based, so this is a weak check by construction and is asserted that way: it
    proves the seven attributes *exist*, and every other test in this file is what proves any
    of them is right.  Two guards against it passing vacuously -- the capability set must be
    non-empty, and an object without the attributes must be refused with the full list.

    It is also the check that must **not** be read as "a six-axis row is producible".  It is
    not: gaps A-G in the system's module docstring are semantic mismatches with a harness
    written against ``DoubleWell2D``'s geometry, none of them expressible as an attribute, and
    :func:`~mpinde.experiments.evaluation.six_axis_report` refuses this system up front.
    """
    assert len(REQUIRED_CAPABILITIES) == 7
    assert missing_capabilities(LangevinPendulum()) == ()
    assert len(missing_capabilities(object())) == len(REQUIRED_CAPABILITIES)
