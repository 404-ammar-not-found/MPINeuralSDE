r"""Gate 1 -- Tier-0 exactness on the Ornstein-Uhlenbeck rig (brief §2, §5 Tier 0).

Every quantity on Tier 0 has a closed form, so this module replaces the published ODE table
as the integration test of the shared core: it checks the **solver**, the **metric library**
and a **drift/diffusion estimator** against analytic truth rather than against previously
published numbers.  Nothing in the SDE comparison is trusted until it passes (§2).

What is tested, and against what
--------------------------------

=========================================  ==========================================
quantity                                   analytic reference
=========================================  ==========================================
transition mean ``m(z_0, dt)``             ``mu + e^{A dt}(z_0 - mu)``
transition covariance ``Q(dt)``            ``P - e^{A dt} P e^{A^T dt}``
stationary law                             ``N(mu, P)``, ``AP + PA^T + Sigma Sigma^T = 0``
``trajectory_mse`` of two draws            ``mean_t 2 tr Q(t) / D``
``ito_hamiltonian_rate`` (``H = |z|^2/2``) ``z^T A z + tr(Sigma Sigma^T)/2``
``ito_invariant_target``                   ``(|m_t|^2 + tr Q_t)/2``
``w2`` / ``mmd2`` / ``energy_distance``    the null floor, and ``W2 = |delta|`` for a shift
``log_partition_grid``                     ``0`` (the OU log density is normalised)
``kl_to_log_density``                      ``KL(N(0,4P) || N(0,P)) = (6 - 2 log 4)/2``
``pit_values`` / ``rank_uniformity``       uniform;  ``reliability_index_null``
``coverage``                               ``coverage_null = level (n-1)/(n+1)``
``crps``                                   ``crps_gaussian`` closed form
``entropy_production_*``                   ``0`` (reversible) / ``1.0`` (non-normal)
``detailed_balance_residual``              ``sqrt(||D^-1 A - (D^-1 A)^T||_F^2 / 2)``
``fdt_residual`` / ``effective_temperature`` ``0`` / ``sigma^2 / 2``
``mfpt`` / ``committor`` (1-D)             Gardiner quadrature / ``erfi`` ratio
drift and diffusion recovery               ``A`` and ``Sigma Sigma^T`` themselves
=========================================  ==========================================

Tolerance policy -- why ``K_SIGMA = 4``
--------------------------------------

No tolerance in this file was chosen by running the test and picking a number that passed.
Every Monte-Carlo assertion is ``|estimate - exact| <= K_SIGMA * stderr`` with ``stderr``
either the estimator's own ``MetricResult.mc_stderr`` or a closed-form standard error derived
here.  ``K_SIGMA = 4`` is a Bonferroni choice fixed *a priori*: this module makes ~50 scalar
comparisons, so a family-wise false-alarm rate of 1% needs a per-comparison two-sided level of
``0.01/50 = 2e-4``, i.e. ``z = 3.66``; 4 rounds that up.  The tests are seeded and therefore
deterministic, but the margin must still be wide enough that a *change of seed* is not a
coin flip -- otherwise the gate reports the seed, not the code.

**Systematic error is budgeted separately from the ``4 sigma``.**  Two systematic effects are
present and neither is absorbed into a fudge factor:

1. *Euler-Maruyama discretisation.*  The EM chain of a linear SDE with additive noise is
   itself exactly Gaussian, with mean ``(I + A dt)^n z_0`` and covariance
   ``sum_k (I+A dt)^k Sigma Sigma^T (I+A dt)^{kT} dt``.  Both are computed here in closed
   form, and :func:`test_euler_discretisation_bias_is_inside_the_monte_carlo_budget` asserts
   that the gap to the continuous-time truth is below ``0.5`` MC standard errors -- so the EM
   bias can consume at most an eighth of the ``4 sigma`` budget.  This is what makes the
   ``4 sigma`` comparisons a statement about the *code* and not about ``dt``.
2. *Discrete monitoring of first passage.*  Detecting a barrier crossing on a grid of spacing
   ``dt_obs`` misses excursions between grid points, which biases MFPT **up** and the
   committor **toward the starting point**.  The bias is ``O(sqrt(dt_obs))``, not ``O(dt_obs)``,
   and is large: uncorrected it is ``+5.6`` sigma on the MFPT here.  The references are
   therefore evaluated at the Broadie-Glasserman-Kou continuity-corrected barrier
   ``b -> b + beta sigma sqrt(dt_obs)``, ``beta = -zeta(1/2)/sqrt(2 pi) = 0.5826``
   (Broadie, Glasserman & Kou, *Math. Finance* 7(4):325-349, 1997).  The measured dt sweep
   validating that correction is in :data:`_BGK_SWEEP`.

What this gate can actually detect (measured, not asserted)
-----------------------------------------------------------

A gate that never fails is not a gate.  Re-running the transition-moment comparison against a
deliberately wrong system, under **common random numbers** so the shift is the mutation and not
the seed (lag 0.25, ``N_PATHS = 4096``, z-scores against the correct closed form)::

    mutation             z(mean)_1   z(cov)_11    verdict at K_SIGMA = 4
    none                  -0.25        +0.26      pass
    A  x 1.01             -1.11        +0.08      pass  (1% drift error is invisible)
    A  x 1.05             -4.54        -0.64      FAIL
    Sigma x 1.005         -0.25        +0.71      pass
    Sigma x 1.05          -0.24        +4.44      FAIL

So the resolution is ``~5%`` on ``A`` and ``~5%`` on ``Sigma`` at ``4 sigma`` and this ``B``;
it scales as ``1/sqrt(N_PATHS)``.  Gate 1 certifies "the stack is correct to a few percent",
not "to machine precision" -- except for the assertions that *are* exact by construction
(``out[0] == z0``, the Ito correction, ``e_p = 0`` on a reversible system, ``R_db``, FDT),
which are checked at ``1e-10`` or tighter.

The stationary covariance ``P`` is the case where the two arms part company, and
:func:`test_k_sigma_four_still_resolves_a_covariance_error_and_by_how_much` measures it rather
than leaving it to be assumed.  Inflating ``P -> f P`` (this session, same rig, same seed)::

    f          1.00   1.02   1.05   1.08   1.10   1.15   1.20
    max z      1.11   0.99   2.35   3.71   4.62   6.89   9.16

so the *statistical* arm resolves ``f >= 1.0863`` at ``K_SIGMA = 4`` -- an **8.6%** error --
and a 5% error is only ``2.35 sigma``, i.e. it is **not** caught there.  What catches 5% is
the *algebraic* arm: the Lyapunov residual is exactly ``(1-f) Sigma Sigma^T``, which at
``f = 1.05`` is ``0.0125``, or ``1.25e10`` times the ``1e-12`` tolerance it is asserted at.
Quote the right arm when quoting what Gate 1 certifies about ``P``.

Numerical-convention notes
--------------------------

* **Ito.**  ``Sigma`` is constant, so the Ito-Stratonovich correction
  ``1/2 sum_{j,k} g_kj d g_ij / d z_k`` vanishes and the two conventions coincide.  Tier 0 is
  the one place in the repository where "the drift is identified exactly" is a statement about
  the data rather than about a convention choice; the recovery test below therefore has no
  convention caveat, which is exactly why it is the Tier-0 test.

  **The corollary is that this module cannot detect a convention error at all** -- not "weakly":
  with ``Sigma`` constant an Ito and a Stratonovich Euler step are the *same arithmetic*, so a
  swap is bit-identical here.  That hole is closed in ``tests/test_gate2_limit.py`` section 4,
  on the Tier-2 multiplicative-noise system, which is the only fixture in either gate where
  the correction is non-zero.  Do not add a convention assertion to this module: on OU there is
  nothing to assert.
* **float64 throughout.**  Systems store parameters in buffers created at
  ``torch.get_default_dtype()`` *at construction*, so a float32 build widened by ``.double()``
  carries an 8e-8 relative error -- fatal for the exact-zero assertions here.  An autouse
  module-scoped fixture sets float64 before any system is built and restores it afterwards
  (same reason as ``tests/test_systems_symbolic.py``).
* **Strong vs weak order.**  Nothing here measures convergence order; that is
  ``tests/test_solver_order.py``.  What is used is only that EM's *transition law* for a
  linear additive-noise SDE is exactly Gaussian, which makes its bias computable rather than
  merely bounded.

Runtime: 6-20 s on one CPU core (22 tests; the spread is machine load, not randomness).  All
randomness routes through ``core.seeding.seed_everything`` and named Brownian streams, so the
module is bit-deterministic given ``SEED``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import pytest
import torch
from numpy.typing import NDArray
from scipy.integrate import quad
from scipy.linalg import expm, logm, solve_discrete_lyapunov
from scipy.special import erf, erfi, zeta
from torch import Tensor

from mpinde.core.seeding import SeedContext, seed_everything
from mpinde.metrics.calibration import (
    coverage,
    coverage_null,
    crps,
    crps_gaussian,
    pit_values,
    rank_histogram,
    rank_uniformity,
    reliability_index_null,
)
from mpinde.metrics.deterministic import (
    invariant_drift,
    ito_hamiltonian_rate,
    ito_invariant_target,
    long_horizon_mse,
    oos_mse,
    trajectory_mse,
)
from mpinde.metrics.distributional import (
    energy_distance,
    kl_to_log_density,
    log_partition_grid,
    mmd2,
    null_floor,
    w2,
)
from mpinde.metrics.rare_events import (
    BGK_BETA,
    bgk_shift,
    committor,
    escape_rate,
    first_passage_times,
    kramers_rate_1d,
    level_target,
    mfpt,
)
from mpinde.metrics.thermo import (
    detailed_balance_residual,
    effective_temperature,
    entropy_production_path,
    entropy_production_score,
    fdt_residual,
)
from mpinde.sde.solvers import SDESolver
from mpinde.systems.sde.ou import OrnsteinUhlenbeck

# --- pre-registered tolerance policy (see module docstring) -------------------------------
K_SIGMA = 4.0
#: Fraction of a Monte-Carlo standard error that systematic (discretisation) bias may consume.
BIAS_BUDGET = 0.5

# --- 2-D rig -------------------------------------------------------------------------------
SEED = 20260726
N_PATHS = 4096  # independent paths; also the number of (z_t, z_{t+lag}) pairs for the fit
DT_SOLVER = 2e-3  # EM step; the bias it induces is asserted, not assumed
DT_FINE = 1e-2  # storage grid on the short window
T_SHORT = 0.5  # short window: transition moments, trajectory metrics, F4 target
T_STAT = 10.0  # burn-in;  exp(-lambda_min * T_STAT) = 3.6e-4 of the initial displacement
LAG_FIT = 0.5  # observation lag for the drift/diffusion fit (§4 F3: dt_obs is a choice)
Z0 = (1.0, -0.5)  # a point well away from mu, so the mean test has something to detect
LAGS = (0.1, 0.25, 0.5)

# --- 1-D rare-event rig ---------------------------------------------------------------------
RE_DECAY = 1.0  # dz = -a z dt + s dW
RE_SIGMA = 0.7
RE_BARRIER = 1.0  # ~2.0 stationary sd (sd = s / sqrt(2a) = 0.495): rare but reachable
RE_X0_COMMITTOR = 0.8
RE_DT = 1e-2  # solver step == storage grid, so dt_obs is the monitoring interval
RE_HORIZON = 40.0  # ~4x the exact MFPT: <5% right-censored
RE_PATHS = 1024

#: Measured validation of the BGK correction (scratchpad sweep, 1024 paths, this rig).
#: ``z`` is ``(measured - reference) / mc_stderr``.  Uncorrected the estimator is 3.8-6.9
#: sigma high on the MFPT; corrected it is inside 1.6 sigma at every dt.  Recorded here so a
#: future reader can see the correction is a bias *model that was checked*, not a fudge.
_BGK_SWEEP = """
dt_obs   MFPT measured      z vs raw exact   z vs BGK-corrected
0.020    13.870 +- 0.444        +6.90              +1.29
0.010    13.168 +- 0.421        +5.62              +1.59
0.005    12.304 +- 0.391        +3.84              +0.85
(exact continuous-monitoring MFPT 0 -> 1.0 = 10.8037)
"""


# ===========================================================================================
# fixtures
# ===========================================================================================


@pytest.fixture(scope="module", autouse=True)
def _float64() -> object:
    """Build every system and every reference under float64.

    Autouse **and** module-scoped so it is torn down at the end of this module: a bare
    ``torch.set_default_dtype`` at import time leaks into whatever pytest collects next.
    """
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(previous)


def _np(t: Tensor) -> NDArray[np.float64]:
    return t.detach().cpu().numpy().astype(np.float64)


def _tt(a: NDArray[np.float64]) -> Tensor:
    return torch.as_tensor(a, dtype=torch.float64)


def _gaussian_draws(mean: Tensor, cov: Tensor, n: int, gen: torch.Generator) -> Tensor:
    """``n`` exact i.i.d. draws from ``N(mean, cov)`` via Cholesky.  ``(n, D)``.

    Exact draws are the only ground truth on this rig that carries no discretisation error at
    all, so every "is the solver ensemble right?" comparison is against these, never against a
    second simulation.
    """
    chol = torch.linalg.cholesky(cov)
    xi = torch.randn(n, mean.shape[-1], generator=gen, dtype=mean.dtype)
    return mean + xi @ chol.transpose(0, 1)


@dataclass(frozen=True)
class Rig2D:
    """The single 2-D Euler-Maruyama run every 2-D test reads from."""

    system: OrnsteinUhlenbeck
    ctx: SeedContext
    ts: Tensor  # (T,) fine short window, then T_STAT and T_STAT + LAG_FIT
    paths: Tensor  # (T, B, D)
    i_stat: int  # index of T_STAT
    i_fit: int  # index of T_STAT + LAG_FIT
    n_short: int  # number of points in the short window


@pytest.fixture(scope="module")
def rig(_float64: object) -> Rig2D:
    """One EM run: short fine window from a fixed ``z0``, plus two stationary snapshots."""
    ctx = seed_everything(SEED)
    system = OrnsteinUhlenbeck.reversible()
    short = torch.arange(0.0, T_SHORT + 1e-12, DT_FINE, dtype=torch.float64)
    ts = torch.cat([short, torch.tensor([T_STAT, T_STAT + LAG_FIT], dtype=torch.float64)])
    z0 = torch.tensor(Z0, dtype=torch.float64).expand(N_PATHS, 2).contiguous()
    bm = ctx.brownian(
        (N_PATHS, system.noise_dim),
        0.0,
        float(ts[-1]),
        stream="gate1-2d",
        dtype=torch.float64,
        dt=DT_SOLVER,
    )
    paths = SDESolver(method="euler", dt=DT_SOLVER).integrate(system, z0, ts, bm=bm)
    return Rig2D(
        system=system,
        ctx=ctx,
        ts=ts,
        paths=paths,
        i_stat=short.numel(),
        i_fit=short.numel() + 1,
        n_short=short.numel(),
    )


@dataclass(frozen=True)
class RigRare:
    """The single 1-D run behind both rare-event metrics (two ``z0`` blocks, one Brownian)."""

    system: OrnsteinUhlenbeck
    ts: Tensor
    passage: Tensor  # (T, B, 1) started at 0
    committor_paths: Tensor  # (T, B, 1) started at RE_X0_COMMITTOR


@pytest.fixture(scope="module")
def rig_rare(_float64: object) -> RigRare:
    ctx = seed_everything(SEED + 1)
    system = OrnsteinUhlenbeck(np.array([[-RE_DECAY]]), np.array([[RE_SIGMA]]))
    ts = torch.arange(0.0, RE_HORIZON + 1e-12, RE_DT, dtype=torch.float64)
    z0 = torch.cat(
        [torch.zeros(RE_PATHS, 1), torch.full((RE_PATHS, 1), RE_X0_COMMITTOR)]
    ).to(torch.float64)
    bm = ctx.brownian(
        (2 * RE_PATHS, 1), 0.0, RE_HORIZON, stream="gate1-1d", dtype=torch.float64, dt=RE_DT
    )
    paths = SDESolver(method="euler", dt=RE_DT).integrate(system, z0, ts, bm=bm)
    return RigRare(
        system=system, ts=ts, passage=paths[:, :RE_PATHS], committor_paths=paths[:, RE_PATHS:]
    )


# ===========================================================================================
# 1.  Solver vs the exact transition law
# ===========================================================================================


def _em_chain_moments(
    a_drift: NDArray[np.float64], cov: NDArray[np.float64], dt: float, n_steps: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    r"""Exact mean/covariance of the Euler-Maruyama chain after ``n_steps``.

    For ``dz = A z dt + Sigma dW`` with constant ``Sigma``, EM is the linear recursion
    ``z_{k+1} = M z_k + Sigma dW_k``, ``M = I + A dt``, ``dW_k ~ N(0, dt I)``.  Its transition
    law is therefore *exactly* Gaussian with

    .. math::
        \mathbb{E}[z_n \mid z_0] = M^n z_0, \qquad
        \mathrm{Cov}[z_n \mid z_0] = \sum_{k=0}^{n-1} M^k \Sigma\Sigma^\top (M^k)^\top \, dt .

    This is what lets the discretisation bias of this gate be *computed* rather than assumed
    small.  ``cov`` is ``Sigma Sigma^T``.
    """
    m_step = np.eye(a_drift.shape[0]) + a_drift * dt
    q_acc = np.zeros_like(cov)
    m_k = np.eye(a_drift.shape[0])
    for _ in range(n_steps):
        q_acc += m_k @ cov @ m_k.T * dt
        m_k = m_step @ m_k
    return m_k, q_acc


def _sample_moments(states: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Sample mean/covariance and their closed-form Gaussian standard errors.

    ``se(mean)_i = sqrt(C_ii / n)``.  ``se(cov)_ij = sqrt((C_ii C_jj + C_ij^2) / n)`` is the
    exact large-``n`` standard error of a Gaussian sample covariance entry (Wishart), which
    reduces to ``C_ii sqrt(2/n)`` on the diagonal.  Using the *sample* ``C`` here rather than
    the exact one keeps the error bar an honest function of the data.
    """
    n = states.shape[0]
    mean = states.mean(0)
    cov = torch.cov(states.T, correction=1)
    diag = torch.diagonal(cov)
    se_mean = (diag / n).sqrt()
    se_cov = ((diag[:, None] * diag[None, :] + cov**2) / n).sqrt()
    return mean, cov, se_mean, se_cov


def test_euler_discretisation_bias_is_inside_the_monte_carlo_budget(rig: Rig2D) -> None:
    """The EM bias is < ``BIAS_BUDGET`` MC stderr, so ``4 sigma`` tests the code not ``dt``.

    Pure algebra plus the closed-form Gaussian standard errors -- no sampling.  This test is
    what licenses every ``K_SIGMA`` comparison below; if it fails, ``DT_SOLVER`` must shrink,
    and loosening a tolerance downstream would be hiding a discretisation artefact (§9).
    """
    a_drift = _np(rig.system.a_drift)
    cov_sig = _np(rig.system.sigma @ rig.system.sigma.T)
    p_inf = _np(rig.system.stationary_cov())
    z0 = np.array(Z0)

    for lag in LAGS:
        n_steps = round(lag / DT_SOLVER)
        m_em, q_em = _em_chain_moments(a_drift, cov_sig, DT_SOLVER, n_steps)
        exp_at = expm(a_drift * lag)
        q_exact = p_inf - exp_at @ p_inf @ exp_at.T
        se_mean = np.sqrt(np.diag(q_exact) / N_PATHS)
        se_cov = np.sqrt(
            (np.diag(q_exact)[:, None] * np.diag(q_exact)[None, :] + q_exact**2) / N_PATHS
        )
        assert np.all(np.abs(m_em @ z0 - exp_at @ z0) < BIAS_BUDGET * se_mean), lag
        assert np.all(np.abs(q_em - q_exact) < BIAS_BUDGET * se_cov), lag

    # Stationary law: P_em solves P - M P M^T = Sigma Sigma^T dt (discrete Lyapunov).
    m_step = np.eye(2) + a_drift * DT_SOLVER
    p_em = solve_discrete_lyapunov(m_step, cov_sig * DT_SOLVER)
    se_cov = np.sqrt(
        (np.diag(p_inf)[:, None] * np.diag(p_inf)[None, :] + p_inf**2) / N_PATHS
    )
    assert np.all(np.abs(p_em - p_inf) < BIAS_BUDGET * se_cov)


def test_solver_reproduces_the_exact_transition_mean_and_covariance(rig: Rig2D) -> None:
    """§2 Gate 1: ``m(z_0, dt)`` and ``Q(dt)`` from the SDE stack, at ``K_SIGMA`` stderr."""
    z0 = torch.tensor(Z0, dtype=torch.float64).unsqueeze(0)
    for lag in LAGS:
        idx = round(lag / DT_FINE)
        assert math.isclose(float(rig.ts[idx]), lag, abs_tol=1e-12)
        mean, cov, se_mean, se_cov = _sample_moments(rig.paths[idx])
        exact_mean = rig.system.transition_mean(z0, lag).squeeze(0)
        exact_cov = rig.system.transition_cov(lag)
        assert torch.all((mean - exact_mean).abs() <= K_SIGMA * se_mean), (lag, mean, exact_mean)
        assert torch.all((cov - exact_cov).abs() <= K_SIGMA * se_cov), (lag, cov, exact_cov)


def test_out_zero_is_exactly_z0(rig: Rig2D) -> None:
    """``out[0] == z0`` **exactly** -- Convention 1, not to solver tolerance."""
    assert torch.equal(rig.paths[0], torch.tensor(Z0, dtype=torch.float64).expand(N_PATHS, 2))


# ===========================================================================================
# 2.  Stationary law (Lyapunov solution)
# ===========================================================================================


def test_stationary_mean_and_covariance_match_the_lyapunov_solution(rig: Rig2D) -> None:
    r"""Long-run samples reproduce ``N(mu, P)`` with ``AP + PA^T + \Sigma\Sigma^T = 0``.

    ``T_STAT = 10`` with slowest eigenvalue ``-0.79`` leaves ``e^{-7.9} = 3.6e-4`` of the
    initial displacement, i.e. 0.09 MC stderr of the mean -- burn-in is not the binding
    error here, and the EM bias in ``P`` is bounded by the test above.
    """
    states = rig.paths[rig.i_stat]
    mean, cov, se_mean, se_cov = _sample_moments(states)
    exact_cov = rig.system.stationary_cov()
    assert torch.all((mean - rig.system.stationary_mean()).abs() <= K_SIGMA * se_mean), mean
    assert torch.all((cov - exact_cov).abs() <= K_SIGMA * se_cov), (cov, exact_cov)

    # The Lyapunov residual itself, as an identity on the exact quantities.
    a_drift, p_inf = _np(rig.system.a_drift), _np(exact_cov)
    residual = a_drift @ p_inf + p_inf @ a_drift.T + _np(rig.system.sigma @ rig.system.sigma.T)
    assert np.abs(residual).max() < 1e-12


def test_k_sigma_four_still_resolves_a_covariance_error_and_by_how_much(rig: Rig2D) -> None:
    r"""Measure the *resolution* of the ``K_SIGMA`` arm, and which arm catches a 5% error.

    ``K_SIGMA = 4`` is fixed a priori (module docstring), so what it can detect is an output of
    the rig, not an input -- and it is only a real constraint if it is measured.  Inflating the
    stationary covariance to ``f P`` shifts entry ``ij`` by ``(f-1)|P_ij|`` while its standard
    error is unchanged, so the smallest inflation the ``|cov - P| <= K se`` comparison rejects
    is, in closed form,

    .. math::
        f_{\min} \;=\; \min_{ij}\Big(\frac{\hat C_{ij}}{P_{ij}}
                     \;+\; K\,\frac{\mathrm{se}_{ij}}{|P_{ij}|}\Big),

    the first term being the (small) sampling offset of this particular realisation.  Measured
    on this rig: ``f_min = 1.0863``, i.e. **the Monte-Carlo arm of Gate 1 resolves an 8.6%
    error in P**, binding on the ``(0,0)`` entry.  The full z-table, this session:

        f      1.00   1.02   1.05   1.08   1.10   1.15   1.20
        max z  1.11   0.99   2.35   3.71   4.62   6.89   9.16

    **So a 5% inflation of P is 2.35 sigma and is NOT caught by the statistical arm.**  It is
    caught -- comfortably -- by the *algebraic* arm in the test above, and the two must not be
    confused when quoting what Gate 1 certifies.  For ``P -> f P`` the Lyapunov residual is
    exactly ``(1-f) Sigma Sigma^T``, because ``AP + PA^T = -Sigma Sigma^T``:

        max |A(fP) + (fP)A^T + Sigma Sigma^T| = |1-f| max|Sigma Sigma^T|
                                              = 0.05 * 0.25 = 0.0125 at f = 1.05,

    which is ``1.25e10`` times the ``1e-12`` tolerance asserted there.  That identity, not a
    Monte-Carlo comparison, is the margin by which the mutation is caught.

    The assertion below is one-sided on purpose: it requires the MC arm to resolve **at least**
    10%, so it can only be broken by a *weakening* of the rig (fewer paths, a coarser
    ``DT_SOLVER``, a shorter burn-in).  Asserting the current 8.6% exactly would forbid
    improving it.
    """
    states = rig.paths[rig.i_stat]
    _, cov, _, se_cov = _sample_moments(states)
    p_inf = rig.system.stationary_cov()
    cov_sig = rig.system.sigma @ rig.system.sigma.transpose(0, 1)

    # --- statistical arm: the smallest inflation of P that lands outside K_SIGMA * se.
    f_min = float((cov / p_inf + K_SIGMA * se_cov / p_inf.abs()).min())
    assert f_min > 1.0, "the rig already rejects the true P; the fit is broken, not sensitive"
    assert f_min - 1.0 <= 0.10, (
        f"the Monte-Carlo arm now needs a {100 * (f_min - 1.0):.1f}% error in P before it "
        f"fails at K_SIGMA={K_SIGMA} (was 8.6%); N_PATHS / DT_SOLVER / T_STAT have been "
        "weakened, and every 4-sigma claim in this module is correspondingly weaker"
    )
    # ... and that resolution must actually bite: a 10% inflation is rejected.
    z_10 = float(((cov - 1.10 * p_inf).abs() / se_cov).max())
    assert z_10 > K_SIGMA, f"a 10% error in P scores only {z_10:.2f} sigma"

    # --- algebraic arm: the exact Lyapunov identity, which is what catches 5%.
    a_drift = _np(rig.system.a_drift)
    for factor in (1.05, 0.95):
        inflated = factor * _np(p_inf)
        residual = float(
            np.abs(a_drift @ inflated + inflated @ a_drift.T + _np(cov_sig)).max()
        )
        predicted = abs(1.0 - factor) * float(_np(cov_sig).max())
        assert abs(residual - predicted) < 1e-14, (factor, residual, predicted)
        assert residual > 1e-6, (  # >= 1e6 x the 1e-12 tolerance of the test above
            f"a {abs(1 - factor):.0%} error in P leaves a Lyapunov residual of only "
            f"{residual:.3e}; the algebraic arm has stopped being the sharp one"
        )


# ===========================================================================================
# 3a.  metrics/deterministic.py
# ===========================================================================================


def _exact_reference_paths(rig: Rig2D, n: int, gen: torch.Generator) -> Tensor:
    """Exact OU sample paths on ``rig.ts[:n_short]`` -- the Gaussian recursion, no solver.

    ``z_{k+1} = m(z_k, h) + chol(Q(h)) xi``, which is the *exact* transition law, so these
    carry no discretisation error of any kind.  They are the reference the solver ensemble is
    compared against and the input to the metrics whose exact value is being checked.
    """
    chol_q = torch.linalg.cholesky(rig.system.transition_cov(DT_FINE))
    out = [torch.tensor(Z0, dtype=torch.float64).expand(n, 2).contiguous()]
    for _ in range(rig.n_short - 1):
        xi = torch.randn(n, 2, generator=gen, dtype=torch.float64)
        out.append(rig.system.transition_mean(out[-1], DT_FINE) + xi @ chol_q.transpose(0, 1))
    return torch.stack(out)


def test_trajectory_mse_of_two_independent_draws_equals_2_tr_q_over_d(rig: Rig2D) -> None:
    r"""``E||z^{(1)}_t - z^{(2)}_t||^2 / D = 2 tr Q(t) / D`` for independent draws.

    A pathwise metric is only admissible under common random numbers or on mean paths (§4 F1).
    Here neither applies and that is deliberate: the *expected* value of the inadmissible
    comparison is exactly known, which makes ``trajectory_mse`` checkable against a closed form
    instead of against another run.  That is precisely the ``comparison="null_floor"``
    declaration the metric now requires -- the OU pair is the case its docstring names -- so
    the number computed here is a reference floor and never a model score.  The
    ``pred`` vs ``pred`` line is ``"deterministic"``: one tensor against itself carries no
    noise at all.
    """
    gen = rig.ctx.fork("gate1-exact-paths")
    reference = _exact_reference_paths(rig, N_PATHS, gen)
    pred = rig.paths[: rig.n_short]

    tr_q = torch.stack(
        [
            torch.zeros((), dtype=torch.float64)
            if float(t) == 0.0
            else torch.diagonal(rig.system.transition_cov(float(t))).sum()
            for t in rig.ts[: rig.n_short]
        ]
    )
    exact = float(2.0 * tr_q.mean() / 2.0)  # D = 2

    got = trajectory_mse(pred, reference, comparison="null_floor")
    assert abs(got.value - exact) <= K_SIGMA * got.mc_stderr, (got, exact)
    assert got.n_samples == N_PATHS
    assert exact > 1e-3, "2 tr Q / D is ~0; the closed-form target would be vacuous"

    # oos_mse is the same arithmetic; a path against itself is exactly zero.
    assert oos_mse(pred, pred, comparison="deterministic").value == 0.0
    # long_horizon_mse restricted to t >= 0.25 has its own exact value.
    keep = rig.ts[: rig.n_short] >= 0.25
    exact_long = float(2.0 * tr_q[keep].mean() / 2.0)
    got_long = long_horizon_mse(
        pred, reference, rig.ts[: rig.n_short], t_start=0.25, comparison="null_floor"
    )
    assert abs(got_long.value - exact_long) <= K_SIGMA * got_long.mc_stderr
    # The tail target must differ from the whole-window one, or the restriction is a no-op.
    assert abs(exact_long / exact - 1.0) > 1e-2


class _QuadraticOU(OrnsteinUhlenbeck):
    r"""OU carrying the quadratic first integral ``H(z) = |z|^2 / 2``.

    Test-local because ``systems/sde/ou.py`` is owned elsewhere and OU has no *conserved*
    quantity to declare -- but the §4 F4 machinery needs some ``H``, and for a quadratic one
    every term of Ito's lemma is closed form:

    .. math::
        \mathcal{L}H = \nabla H \cdot f + \tfrac12 \operatorname{tr}(gg^\top \nabla^2 H)
                     = z^\top A (z-\mu) + \tfrac12 \operatorname{tr}(\Sigma\Sigma^\top),
        \qquad
        \mathbb{E}[H(z_t)] = \tfrac12\big(\|m_t\|^2 + \operatorname{tr} Q_t\big).

    The point of the F4 axis is that the second term is **not** zero under noise; on OU its
    exact size is ``tr(Sigma Sigma^T)/2``, state-independent because ``Sigma`` is constant and
    ``H`` is quadratic.
    """

    def hamiltonian(self, z: Tensor) -> Tensor:
        return 0.5 * (z * z).sum(-1)


def test_ito_hamiltonian_rate_matches_the_closed_form_generator(rig: Rig2D) -> None:
    """``L H`` from autograd equals ``z^T A(z-mu) + tr(Sigma Sigma^T)/2`` to machine precision."""
    system = _QuadraticOU(rig.system.a_drift, rig.system.sigma, rig.system.mu)
    gen = rig.ctx.fork("gate1-lh")
    z = _gaussian_draws(system.stationary_mean(), system.stationary_cov(), 256, gen)

    got = ito_hamiltonian_rate(system, z)
    exact = (z * system.drift(torch.tensor(0.0), z)).sum(-1) + 0.5 * torch.diagonal(
        system.sigma @ system.sigma.transpose(0, 1)
    ).sum()
    assert float((got - exact).abs().max()) < 1e-12

    # The Ito correction is exactly tr(Sigma Sigma^T)/2 = 0.25 here, and state-independent:
    # a g == 0 model would predict dE[H]/dt too low by precisely that, which is the F4 gap.
    drift_only = (z * system.drift(torch.tensor(0.0), z)).sum(-1)
    assert float((got - drift_only - 0.25).abs().max()) < 1e-12


def test_ito_invariant_target_and_invariant_drift_hit_the_exact_energy_curve(
    rig: Rig2D,
) -> None:
    r"""``ito_invariant_target`` reproduces ``(|m_t|^2 + tr Q_t)/2``, and the model scores ~0.

    Also demonstrates the §4 F4 inversion on Tier 0: scored against the *flat* target
    ``H(0) 1``, the correct ensemble looks an order of magnitude worse -- so the flat
    convention would rank a variance-collapsed model first, exactly as on the pendulum.
    """
    system = _QuadraticOU(rig.system.a_drift, rig.system.sigma, rig.system.mu)
    ts = rig.ts[: rig.n_short]
    gen = rig.ctx.fork("gate1-f4")
    reference = _exact_reference_paths(rig, N_PATHS, gen)

    z0 = torch.tensor(Z0, dtype=torch.float64).unsqueeze(0)
    exact_curve = torch.stack(
        [
            0.5
            * (
                system.transition_mean(z0, float(t)).squeeze(0).pow(2).sum()
                + (
                    torch.zeros((), dtype=torch.float64)
                    if float(t) == 0.0
                    else torch.diagonal(system.transition_cov(float(t))).sum()
                )
            )
            for t in ts
        ]
    )

    # (a) the metric's own Monte-Carlo target, on exact reference paths.
    target = ito_invariant_target(system, reference, ts)
    # se of a mean of B iid H values, propagated through the cumulative trapezoid; the
    # dominant term is the H(0) offset plus the integrated rate, so bound it by the largest
    # per-time standard error of E[H(t)] itself.
    se_curve = float(
        (0.5 * (reference * reference).sum(-1)).std(dim=1).max() / math.sqrt(N_PATHS)
    )
    assert float((target - exact_curve).abs().max()) <= K_SIGMA * se_curve, (target, exact_curve)

    # (b) the solver ensemble scored against the exact curve: consistent with zero.
    got = invariant_drift(
        rig.paths[: rig.n_short], system, ts, exact_curve, generator=rig.ctx.fork("gate1-boot")
    )
    assert got.value <= K_SIGMA * got.mc_stderr, got

    # (c) F4 inversion: the flat target is a different, wrong question.
    flat = exact_curve[0].expand_as(exact_curve)
    got_flat = invariant_drift(
        rig.paths[: rig.n_short], system, ts, flat, generator=rig.ctx.fork("gate1-boot")
    )
    assert got_flat.value > 10.0 * got.value, (got_flat, got)


# ===========================================================================================
# 3b.  metrics/distributional.py
# ===========================================================================================


N_CLOUD = 512  # == EvalConfig.n_paths, so the floor below is the floor of the reported table


@pytest.fixture(scope="module")
def null_floors(rig: Rig2D) -> dict[str, tuple[float, float]]:
    """``{metric: (mean, sd)}`` for two independent exact ``N(mu, P)`` samples at ``N_CLOUD``.

    Measured here rather than quoted: the floor is a property of ``(metric, n, law)`` and its
    ``n``-scaling is steep, so a floor imported from another rig would be a fabricated number.
    Shared across the two distributional tests because the exact-OT W2 dominates their runtime.
    """
    gen = rig.ctx.fork("gate1-floor")
    mean, cov = rig.system.stationary_mean(), rig.system.stationary_cov()
    return null_floor(
        lambda k: _gaussian_draws(mean, cov, k, gen), N_CLOUD, n_repeats=8, generator=gen
    )


def test_distributional_metrics_sit_on_their_null_floor(
    rig: Rig2D, null_floors: dict[str, tuple[float, float]]
) -> None:
    """Solver ensemble vs exact ``N(mu, P)`` draws scores the two-independent-samples floor.

    W2 has a large positive floor at finite ``n`` (a mean-shift of one state unit is only a
    few times it at ``n = 512``), while MMD^2 and the energy distance are unbiased and centred
    on zero.  This is the sharp form of "the sampled law is right": not "the error is small"
    but "the error is what two copies of the truth already score".
    """
    n = N_CLOUD
    gen = rig.ctx.fork("gate1-dist")
    mean, cov = rig.system.stationary_mean(), rig.system.stationary_cov()
    floor = null_floors

    model = rig.paths[rig.i_stat][:n]
    truth = _gaussian_draws(mean, cov, n, gen)
    got = {
        "w2": w2(model, truth, n_bootstrap=32, generator=gen),
        "mmd2": mmd2(model, truth, n_bootstrap=32, generator=gen),
        "energy": energy_distance(model, truth, n_bootstrap=32, generator=gen),
    }
    for key, res in got.items():
        mean_floor, sd_floor = floor[key]
        assert abs(res.value - mean_floor) <= K_SIGMA * sd_floor, (key, res, floor[key])


def test_w2_recovers_the_exact_gaussian_wasserstein_distance(
    rig: Rig2D, null_floors: dict[str, tuple[float, float]]
) -> None:
    r"""For equal covariances the Bures formula collapses to ``W_2 = \|\delta\|``.

    ``W_2^2(N(m_1,C), N(m_2,C)) = \|m_1-m_2\|^2 + tr(2C - 2(C^{1/2}CC^{1/2})^{1/2}) =
    \|m_1-m_2\|^2``.  The empirical estimator is biased **upward** by its null floor, so the
    admissible band is ``[exact, exact + floor + K sigma]``, not a symmetric one.
    """
    n = N_CLOUD
    gen = rig.ctx.fork("gate1-w2")
    mean, cov = rig.system.stationary_mean(), rig.system.stationary_cov()
    delta = torch.tensor([1.0, 0.0], dtype=torch.float64)
    floor_mean, floor_sd = null_floors["w2"]

    got = w2(
        _gaussian_draws(mean, cov, n, gen),
        _gaussian_draws(mean + delta, cov, n, gen),
        n_bootstrap=32,
        generator=gen,
    )
    exact = float(delta.norm())
    assert exact - K_SIGMA * got.mc_stderr <= got.value <= exact + floor_mean + K_SIGMA * floor_sd


def test_log_partition_of_the_normalised_stationary_density_is_zero(rig: Rig2D) -> None:
    """``OrnsteinUhlenbeck.stationary_log_density`` is exactly normalised, so ``log Z = 0``.

    ``HasStationaryLogDensity`` only promises "up to an additive constant"; OU is the one
    testbed where the constant is known, which makes it the calibration point for the
    quadrature that Tier 1 has to rely on.
    """
    sd = torch.diagonal(rig.system.stationary_cov()).sqrt()
    mean = rig.system.stationary_mean()
    low = (mean - 8.0 * sd).tolist()
    high = (mean + 8.0 * sd).tolist()
    assert abs(log_partition_grid(rig.system.stationary_log_density, low, high, n=801)) < 1e-9


def test_kl_recovers_the_exact_gaussian_kl(rig: Rig2D) -> None:
    r"""``KL(N(mu, 4P) || N(mu, P)) = (tr 4I - D - log det 4I)/2 = 3 - log 4``.

    The Kozachenko-Leonenko entropy term is biased at finite ``N`` and the bias is not known
    in closed form, so it is **measured on the null** (same estimator, same ``N``, same
    dimension, truth exactly ``0``) and the assertion is that the shifted problem is no more
    biased than the null.  That removes the last hand-picked number from this test.
    """
    n, k = 8192, 8  # k = 8: measured least-biased setting for d = 2 at this N
    gen = rig.ctx.fork("gate1-kl")
    mean, cov = rig.system.stationary_mean(), rig.system.stationary_cov()

    null = kl_to_log_density(
        _gaussian_draws(mean, cov, n, gen), rig.system.stationary_log_density, k=k
    )
    wide = kl_to_log_density(
        _gaussian_draws(mean, 4.0 * cov, n, gen), rig.system.stationary_log_density, k=k
    )
    exact = 3.0 - math.log(4.0)
    budget = abs(null.value) + K_SIGMA * (null.mc_stderr + wide.mc_stderr)
    assert abs(null.value) <= K_SIGMA * null.mc_stderr, null
    assert abs(wide.value - exact) <= budget, (wide, exact, budget)


# ===========================================================================================
# 3c.  metrics/calibration.py -- exactly calibrated by construction
# ===========================================================================================

N_MEMBERS = 32  # ensemble size per block
N_BLOCKS = N_PATHS // N_MEMBERS  # 128 independent (ensemble, observation) pairs
PIT_BINS = 8  # >= 10 expected counts per bin at N = 2 * N_BLOCKS: the RI null needs it


def _calibrated_blocks(rig: Rig2D) -> tuple[Tensor, Tensor]:
    """``(ensemble (N_BLOCKS, n, D), obs (N_BLOCKS, D))`` that are calibrated *exactly*.

    The solver's stationary states are split into ``N_BLOCKS`` disjoint ensembles, so the
    blocks are independent; each observation is a fresh **exact** ``N(mu, P)`` draw.  Under a
    correct solver the observation and the members are then i.i.d. from the same law, which is
    the definition of calibration -- no model, no fitting, nothing to tune.

    Layout matches the calibration module's default ``dim=1``: the ensemble axis is axis 1,
    and dropping it must leave exactly ``obs.shape``.
    """
    gen = rig.ctx.fork("gate1-calib")
    ensemble = rig.paths[rig.i_stat].reshape(N_BLOCKS, N_MEMBERS, 2)
    obs = _gaussian_draws(
        rig.system.stationary_mean(), rig.system.stationary_cov(), N_BLOCKS, gen
    )
    return ensemble, obs


def test_pit_is_uniform_and_the_rank_histogram_is_flat(rig: Rig2D) -> None:
    r"""Randomised PIT of an exactly calibrated forecast: ``U(0,1)``, mean 1/2, var 1/12.

    The randomised rank ``(r^- + U)/(n+1)`` is exactly uniform with no ties, so the target is
    exact and not asymptotic.  RI is compared against :func:`reliability_index_null`, **not**
    against zero: a perfect model scores ``sqrt(2(K-1)/(pi N)) > 0``.
    """
    ensemble, obs = _calibrated_blocks(rig)
    gen = rig.ctx.fork("gate1-pit")
    pit = pit_values(ensemble, obs, generator=gen).reshape(-1)
    n_pit = pit.numel()

    assert abs(float(pit.mean()) - 0.5) <= K_SIGMA * math.sqrt(1.0 / 12.0 / n_pit)
    # se of the sample variance of a uniform: sqrt((mu4 - sigma^4)/N), mu4 = 1/80.
    se_var = math.sqrt((1.0 / 80.0 - (1.0 / 12.0) ** 2) / n_pit)
    assert abs(float(pit.var(unbiased=True)) - 1.0 / 12.0) <= K_SIGMA * se_var

    counts = rank_histogram(ensemble, obs, n_bins=PIT_BINS, generator=gen)
    assert int(counts.sum()) == n_pit
    ri = rank_uniformity(ensemble, obs, n_bins=PIT_BINS, generator=gen)
    null = reliability_index_null(PIT_BINS, n_pit)
    assert abs(ri.value - null) <= K_SIGMA * ri.mc_stderr, (ri, null)


def test_coverage_hits_the_finite_ensemble_null_not_the_nominal_level(rig: Rig2D) -> None:
    """A calibrated ensemble covers ``level (n-1)/(n+1)``, not ``level`` -- assert the null.

    Checked at both 50% and 90% because a model with the right tails and the wrong core passes
    one and fails the other (§6 quotes both bands).
    """
    ensemble, obs = _calibrated_blocks(rig)
    for level in (0.5, 0.9):
        got = coverage(ensemble, obs, level=level)
        null = coverage_null(level, N_MEMBERS)
        assert abs(got.value - null) <= K_SIGMA * got.mc_stderr, (level, got, null)
        # ... and the nominal level is genuinely a different number at this ensemble size.
        assert null < level


def test_crps_of_the_ensemble_matches_the_closed_form_gaussian_crps(rig: Rig2D) -> None:
    r"""The fair ensemble CRPS is unbiased for the CRPS of the law the members are drawn from.

    Target: ``mean_i CRPS(N(mu_d, P_dd), y_id)`` from :func:`crps_gaussian`, exact.  The
    ``fair=True`` estimator removes the ``E|X-X'|/(2n)`` upward bias of the plug-in form -- the
    bias that otherwise *rewards* under-dispersion, i.e. the §4 F2 failure this axis exists to
    detect.  Both estimators are checked so the bias itself is pinned, not just its absence.
    """
    ensemble, obs = _calibrated_blocks(rig)
    mean = rig.system.stationary_mean()
    sd = torch.diagonal(rig.system.stationary_cov()).sqrt()
    exact_per_point = crps_gaussian(mean.expand_as(obs), sd.expand_as(obs), obs)
    exact = float(exact_per_point.mean())

    got = crps(ensemble, obs, fair=True)
    se = math.hypot(
        got.mc_stderr, float(exact_per_point.std(unbiased=True)) / math.sqrt(obs.numel())
    )
    assert abs(got.value - exact) <= K_SIGMA * se, (got, exact)

    # The plug-in ("nrg") form is biased UP by E|X-X'|/(2n); for N(0, s^2) that is
    # s / (n sqrt(pi)).  Assert the measured offset against that closed form.
    plug_in = crps(ensemble, obs, fair=False)
    predicted_bias = float((sd / (N_MEMBERS * math.sqrt(math.pi))).mean())
    assert abs((plug_in.value - got.value) - predicted_bias) <= K_SIGMA * se


# ===========================================================================================
# 3d.  metrics/thermo.py -- the two-point calibration curve of §6 axis 3b
# ===========================================================================================


def _exact_score(system: OrnsteinUhlenbeck) -> Callable[[Tensor], Tensor]:
    r"""``z -> grad log rho_inf(z)`` by autograd through the system's own log density.

    Analytically ``-P^{-1}(z-mu)``; taken through autograd so that the *density method* is
    what is under test, not a second transcription of the algebra.
    """

    def score(z: Tensor) -> Tensor:
        with torch.enable_grad():
            zg = z.detach().clone().requires_grad_(True)
            out = system.stationary_log_density(zg)
            return torch.autograd.grad(out.sum(), zg)[0].detach()

    return score


def test_entropy_production_is_exactly_zero_on_the_reversible_preset(rig: Rig2D) -> None:
    r"""Reversible OU: ``A + D P^{-1} = 0`` identically, so ``e_p = 0`` *pointwise*.

    Not "small": for a reversible linear diffusion the current velocity ``v = f - D grad log
    rho`` cancels state by state, so the plug-in estimator returns float-noise, not a Monte
    Carlo estimate of a small positive number.  ``detailed_balance_residual`` is likewise
    exactly zero because ``D^{-1}A`` is symmetric.
    """
    system = rig.system
    assert system.entropy_production_rate() < 1e-20
    assert system.detailed_balance_residual() < 1e-14

    gen = rig.ctx.fork("gate1-thermo-rev")
    z = _gaussian_draws(system.stationary_mean(), system.stationary_cov(), 4096, gen)
    d_mat = 0.5 * (system.sigma @ system.sigma.transpose(0, 1))
    t0 = torch.tensor(0.0, dtype=torch.float64)

    score = entropy_production_score(lambda x: system.drift(t0, x), _exact_score(system), z, d_mat)
    assert score.value < 1e-18, score

    db = detailed_balance_residual(lambda x: system.drift(t0, x), z, d_mat)
    assert db.value < 1e-12, db


def test_entropy_production_recovers_the_known_non_zero_rate(rig: Rig2D) -> None:
    r"""Non-normal OU: ``e_p = tr(B^T D^{-1} B P) = 1.0`` exactly, ``B = A + D P^{-1}``.

    The second, independent point of the §6 axis-3b calibration curve.  Both estimator
    families are exercised: the plug-in one (needs the score, no discretisation bias) and the
    trajectory one (needs no density, biased at ``O(dt_obs)``).
    """
    system = OrnsteinUhlenbeck.non_normal()
    exact = system.entropy_production_rate()
    assert abs(exact - 1.0) < 1e-12  # the preset is calibrated to a round 1.0; verify it

    ctx = seed_everything(SEED + 2)
    gen = ctx.fork("gate1-thermo-nn")
    d_mat = 0.5 * (system.sigma @ system.sigma.transpose(0, 1))
    t0 = torch.tensor(0.0, dtype=torch.float64)
    z = _gaussian_draws(system.stationary_mean(), system.stationary_cov(), 8192, gen)

    score = entropy_production_score(lambda x: system.drift(t0, x), _exact_score(system), z, d_mat)
    assert abs(score.value - exact) <= K_SIGMA * score.mc_stderr, (score, exact)

    # Density-free detailed-balance residual: sqrt(||D^-1 A - (D^-1 A)^T||_F^2 / 2), constant
    # in z because the drift is linear, so this one is exact rather than statistical.
    jac = np.linalg.solve(_np(d_mat), _np(system.a_drift))
    exact_db = math.sqrt(0.5 * float(np.sum((jac - jac.T) ** 2)))
    db = detailed_balance_residual(lambda x: system.drift(t0, x), z, d_mat)
    assert abs(db.value - exact_db) < 1e-10, (db, exact_db)


def test_entropy_production_path_estimator_converges_to_the_known_rate() -> None:
    r"""Trajectory (Lebowitz-Spohn) estimator, Richardson-extrapolated in ``dt_obs``.

    The estimator's own bias is ``O(dt_obs)``, so ``2 e(h) - e(2h)`` is the like-for-like
    comparison against the exact rate; the raw ``e(h)`` is reported through the assertion
    message when it fails.

    **The midpoint (Stratonovich) rule is mandatory, and Tier 0 says by how much.**  The
    left-point (Ito) sum has its own exact limit,

    .. math::
        \mathbb{E}_{\rho_\infty}\!\big[f^\top D^{-1} f\big]
            = \operatorname{tr}\!\big(A^\top D^{-1} A P\big),

    because ``f(z_k)`` is adapted, so the martingale part of ``dz`` drops out.  On this preset
    that is exactly ``5.0`` against a true rate of ``1.0``: the wrong rule does not return a
    noisy answer, it returns a **confident five-fold overestimate**.  Asserted here against
    its own closed form (Richardson-extrapolated the same way), which pins the size of the
    convention error rather than merely observing that it exists.
    """
    dt_obs, t_burn, t_record, n_paths = 1e-2, 8.0, 20.0, 512
    ctx = seed_everything(SEED + 3)
    system = OrnsteinUhlenbeck.non_normal()
    exact = system.entropy_production_rate()
    d_mat = 0.5 * (system.sigma @ system.sigma.transpose(0, 1))
    t0 = torch.tensor(0.0, dtype=torch.float64)

    ts = torch.arange(0.0, t_burn + t_record + 1e-12, dt_obs, dtype=torch.float64)
    bm = ctx.brownian(
        (n_paths, 2), 0.0, float(ts[-1]), stream="gate1-ep", dtype=torch.float64, dt=dt_obs
    )
    paths = SDESolver(method="euler", dt=dt_obs).integrate(
        system, torch.zeros(n_paths, 2, dtype=torch.float64), ts, bm=bm
    )
    stationary = paths[round(t_burn / dt_obs) :]

    def estimate(rule: str) -> tuple[float, float]:
        """Richardson-extrapolated rate and its (worst-case) standard error, for one rule."""
        fine = entropy_production_path(
            stationary, lambda x: system.drift(t0, x), dt_obs, d_mat, rule=rule
        )
        coarse = entropy_production_path(
            stationary[::2], lambda x: system.drift(t0, x), 2 * dt_obs, d_mat, rule=rule
        )
        # 2 e(h) - e(2h) removes the O(dt_obs) term; the two estimates share paths, so bound
        # the error by the sum of magnitudes rather than assuming independence.
        return 2.0 * fine.value - coarse.value, 2.0 * fine.mc_stderr + coarse.mc_stderr

    value, stderr = estimate("midpoint")
    assert abs(value - exact) <= K_SIGMA * stderr, (value, stderr, exact)

    # The left-point rule converges to tr(A^T D^-1 A P) -- a different, exactly known number.
    exact_left = float(
        np.trace(_np(system.a_drift).T @ np.linalg.solve(_np(d_mat), _np(system.a_drift))
                 @ _np(system.stationary_cov()))
    )
    assert exact_left > 4.0 * exact  # the convention error is a factor, not a rounding
    left_value, left_stderr = estimate("left")
    assert abs(left_value - exact_left) <= K_SIGMA * left_stderr, (left_value, exact_left)


def test_fdt_residual_and_effective_temperature_are_exact_on_ou(rig: Rig2D) -> None:
    r"""``g g^T = sigma^2 I`` with ``gamma = I`` gives ``T = sigma^2/2`` and ``R_fdt = 0``.

    Exact, not statistical: ``Sigma`` is constant, so every state gives the same number and
    the ``mc_stderr`` of the mean is exactly zero.  This is the §3 headline constraint at its
    calibration point -- the temperature alone fixes the whole noise channel.
    """
    system = rig.system
    gen = rig.ctx.fork("gate1-fdt")
    z = _gaussian_draws(system.stationary_mean(), system.stationary_cov(), 256, gen)
    g = system.diffusion(torch.tensor(0.0, dtype=torch.float64), z)  # (B, D, M), additive
    sigma_sq = float(system.sigma[0, 0]) ** 2

    temp = effective_temperature(g, gamma=1.0)
    assert abs(temp.value - sigma_sq / 2.0) < 1e-14, temp
    assert temp.mc_stderr < 1e-15  # constant diffusion => no spread at all

    assert fdt_residual(g, gamma=1.0, temperature=sigma_sq / 2.0).value < 1e-14
    # A collapsed g scores exactly 1.0 -- the fixed scale the §4 F2 diagnostic relies on.
    assert (
        abs(
            fdt_residual(
                torch.zeros_like(g), gamma=1.0, temperature=sigma_sq / 2.0
            ).value
            - 1.0
        )
        < 1e-14
    )


# ===========================================================================================
# 3e.  metrics/rare_events.py -- 1-D OU, exact quadrature references
# ===========================================================================================


def _mfpt_exact(x: float, barrier: float) -> float:
    r"""Exact MFPT of ``dz = -a z dt + s dW`` from ``x`` up to ``barrier`` (Gardiner §5.5.3).

    .. math::
        T(x \to b) = \frac{2}{s^2}\int_x^b\! dy\, e^{2V(y)/s^2}
                     \int_{-\infty}^{y}\! du\, e^{-2V(u)/s^2},
        \qquad V(z) = \tfrac{a}{2} z^2 ,

    with a natural (entrance) boundary at ``-inf``.  The inner integral is a Gaussian, giving

    .. math::
        T(x \to b) = \frac{\sqrt\pi}{s\sqrt a}\int_x^b
                     e^{a y^2/s^2}\Big(1 + \operatorname{erf}(y\sqrt a / s)\Big)\, dy ,

    one 1-D quadrature.  This is the *continuous-monitoring* answer; see ``_bgk_shift``.
    """
    integrand = lambda y: np.exp(  # noqa: E731
        RE_DECAY * y * y / RE_SIGMA**2
    ) * (1.0 + erf(y * math.sqrt(RE_DECAY) / RE_SIGMA))
    value, _ = quad(integrand, x, barrier, limit=200)
    return math.sqrt(math.pi) / (RE_SIGMA * math.sqrt(RE_DECAY)) * value


def _first_coord(z: Tensor) -> Tensor:
    """Reaction coordinate for the 1-D rig: ``(T, B, 1) -> (T, B)``."""
    return z[..., 0]


def _above_barrier(z: Tensor) -> Tensor:
    """The *uncorrected* target set ``{z >= RE_BARRIER}`` -- the thing ``level_target`` fixes."""
    return z[..., 0] >= RE_BARRIER


def _dw_mfpt_exact(sigma: float) -> float:
    r"""Exact min-to-min MFPT of ``V = (x^2-1)^2/4`` at noise ``sigma`` (Gardiner §5.5.3).

    ``T(-1 \to 1) = D^{-1}\int_{-1}^{1} dy\, e^{V(y)/D}\int_{-\infty}^{y} dz\, e^{-V(z)/D}``
    with ``D = \sigma^2/2``.  The reference :func:`kramers_rate_1d` is the steepest-descent
    limit of; a different well from the OU rig above on purpose, because a linear drift has
    no barrier and therefore no Kramers rate to check.
    """
    d = sigma**2 / 2.0

    def v_pot(x: float) -> float:
        return (x * x - 1.0) ** 2 / 4.0

    def inner(y: float) -> float:
        return quad(lambda z: math.exp(-v_pot(z) / d), -np.inf, y, limit=400)[0]

    value, _ = quad(lambda y: math.exp(v_pot(y) / d) * inner(y), -1.0, 1.0, limit=400)
    return value / d


def _committor_exact(x: float, lo: float, hi: float) -> float:
    r"""Exact committor of 1-D OU on ``[lo, hi]``: ``L q = 0``, ``q(lo)=0``, ``q(hi)=1``.

    ``-a x q' + (s^2/2) q'' = 0`` gives ``q' ∝ exp(a x^2 / s^2)``, hence

    .. math::
        q(x) = \frac{\mathrm{erfi}(\sqrt a\, x / s) - \mathrm{erfi}(\sqrt a\, lo / s)}
                    {\mathrm{erfi}(\sqrt a\, hi / s) - \mathrm{erfi}(\sqrt a\, lo / s)} .
    """
    c = math.sqrt(RE_DECAY) / RE_SIGMA
    return float((erfi(c * x) - erfi(c * lo)) / (erfi(c * hi) - erfi(c * lo)))


def _bgk_shift() -> float:
    r"""This rig's Broadie-Glasserman-Kou correction, **from the production function**.

    A barrier monitored on a grid of spacing ``dt_obs`` is crossed later than the continuous
    barrier, because excursions between grid points are missed.  To first order the discretely
    monitored process behaves like the continuous one with the barrier moved *outward* by
    ``beta sigma sqrt(dt_obs)``, ``beta = -zeta(1/2)/sqrt(2 pi) = 0.5826``.  The bias is
    ``O(sqrt(dt_obs))`` -- it is the dominant error here, an order of magnitude larger than
    the ``O(dt)`` Euler-Maruyama error, and it is why a rate is a far harsher test of a solver
    than a trajectory error is (§9 "discretisation artefact").  See :data:`_BGK_SWEEP` for the
    measured validation.

    This used to re-declare ``beta`` as a literal in this file.  A test that carries its own
    copy of the constant it is validating cannot fail when the shipped constant is wrong --
    the two numbers were never compared -- so the copy is gone and every reference below
    routes through :func:`mpinde.metrics.rare_events.bgk_shift`, whose value is pinned
    against its closed form in
    :func:`test_the_bgk_constant_is_siegmunds_closed_form_not_a_local_literal`.
    """
    return bgk_shift(RE_SIGMA, RE_DT)


def test_the_bgk_constant_is_siegmunds_closed_form_not_a_local_literal() -> None:
    r"""``BGK_BETA`` is ``-\zeta(1/2)/\sqrt{2\pi}``, and ``bgk_shift`` is that times ``s√dt``.

    Why this is asserted as an identity rather than measured.  ``beta`` is not a fitted
    number: it is Siegmund's expected overshoot of a mean-zero random walk over a level, and
    it has a closed form.  The rest of this section compares Monte-Carlo estimates against
    quadrature at ``K_SIGMA`` standard errors, which is the right instrument for an
    *estimator* and the wrong one for a *constant* -- at this rig's ``4096`` paths a doubled
    ``beta`` moves the MFPT reference by only ~5 standard errors, so a Monte-Carlo comparison
    is the loosest possible test of a quantity known to sixteen digits.  Here the tolerance
    is the resolution of the shipped literal itself (ten decimals, hence ``1e-9``) rather
    than anything derived from an observation.

    NON-VACUITY.  Three separate ways for this to be comparing nothing:

    * ``beta_exact`` could be 0 (a broken ``zeta``), in which case ``BGK_BETA - beta_exact``
      would be a large number and the pin would fail -- but it is asserted positive anyway,
      with the ``> 0.5`` bound that a doubled ``beta = 1.1652`` misses by 0.5826, i.e. by
      ``5.8e8`` times the tolerance.
    * ``bgk_shift`` could ignore ``BGK_BETA`` and hard-code its own; the third assertion
      multiplies the imported symbol out by hand and demands agreement to 1 part in ``1e12``
      (~4 ULP of a three-factor float64 product).
    * The correction could be applied with the wrong sign or not at all in
      :func:`level_target`; the last block checks the corrected boundary lands *toward the
      source* on a point constructed to sit exactly on it, and that ``dt_obs = 0`` -- the
      explicit continuous-monitoring declaration -- switches the whole thing off.
    """
    beta_exact = float(-zeta(0.5) / math.sqrt(2.0 * math.pi))
    assert abs(BGK_BETA - beta_exact) < 1e-9, (BGK_BETA, beta_exact)
    assert beta_exact > 0.5, beta_exact  # not comparing zeros; and 2*beta = 1.1652 is excluded

    assert bgk_shift(0.35, 0.01) == pytest.approx(BGK_BETA * 0.35 * 0.1, rel=1e-12)
    # Scaling: linear in sigma, *square root* in dt_obs.  Halving dt_obs buys only
    # 1 - 1/sqrt(2) = 29.3% of the bias back, which is why it must be corrected, not resolved.
    assert bgk_shift(2.0, 0.5) == pytest.approx(2.0 * bgk_shift(1.0, 0.5), rel=1e-12)
    assert bgk_shift(1.0, 0.05) / bgk_shift(1.0, 0.1) == pytest.approx(2.0**-0.5, rel=1e-12)
    assert bgk_shift(1.0, 0.0) == 0.0  # continuous monitoring, declared explicitly
    for bad_sigma in (0.0, -1.0):
        with pytest.raises(ValueError):
            bgk_shift(bad_sigma, RE_DT)
    with pytest.raises(ValueError):
        bgk_shift(RE_SIGMA, -1e-12)

    # The sign, on a point sitting exactly on the corrected boundary: for an upward crossing
    # the detection level moves *down* by the shift, so this point is already inside.
    shift = _bgk_shift()
    on_boundary = torch.full((1, 1, 1), RE_BARRIER - shift, dtype=torch.float64)
    corrected = level_target(
        _first_coord, RE_BARRIER, above=True, sigma=RE_SIGMA, dt_obs=RE_DT
    )
    uncorrected = level_target(_first_coord, RE_BARRIER, above=True, sigma=RE_SIGMA, dt_obs=0.0)
    assert bool(corrected(on_boundary).all())
    assert not bool(uncorrected(on_boundary).any())
    # ...and downward crossings move the other way, so the same point is *outside* the set.
    below = level_target(_first_coord, RE_BARRIER, above=False, sigma=RE_SIGMA, dt_obs=RE_DT)
    assert bool(below(on_boundary).all())  # b_eff = 1 + shift, so 1 - shift is inside
    assert not bool(
        level_target(_first_coord, -RE_BARRIER, above=False, sigma=RE_SIGMA, dt_obs=RE_DT)(
            on_boundary
        ).any()
    )


def test_level_target_removes_the_monitoring_bias_from_the_public_mfpt(
    rig_rare: RigRare,
) -> None:
    """The production correction, applied through the production API, on this rig's paths.

    :func:`test_mfpt_matches_the_exact_quadrature` puts the correction on the *reference*
    (it shifts the quadrature barrier and keeps a raw predicate).  That is the right shape
    for a Gate-1 exactness check, but it exercises no shipped code: the number it moves is
    computed in this file.  This test is the other pairing -- raw reference, corrected
    *estimator* via :func:`level_target` -- which is the pairing every reported rare-event
    number in the paper will actually use, and it is the only one that fails if
    ``level_target`` stops applying ``bgk_shift``.

    Measured here (1024 paths, ``dt_obs = 0.01``, exact continuous-monitoring quadrature
    ``T(0 -> 1) = 10.8037``):

    ==========================  ==================  ===========  ==========
    target                      MFPT                rel. error   z
    ==========================  ==================  ===========  ==========
    raw ``z >= 1``              12.4943 +- 0.3991   +15.65%      +4.24
    ``level_target(..., 1)``    10.9308 +- 0.3469   +1.18%       +0.37
    ==========================  ==================  ===========  ==========

    NON-VACUITY is the first assertion, not an afterthought: the *uncorrected* estimator on
    the very same paths must miss the same reference by more than ``K_SIGMA`` standard errors
    **and** by more than half the bias the model predicts, where "predicted" means the
    quadrature re-evaluated at the displaced barrier (``+15.71%``) -- a number computed here
    from the shift, not read off the Monte Carlo.  If that ever passes, the corrected
    assertion below is agreeing with a reference that needed no correction and is testing
    nothing.
    """
    exact = _mfpt_exact(0.0, RE_BARRIER)
    shift = _bgk_shift()
    predicted_bias = _mfpt_exact(0.0, RE_BARRIER + shift) / exact - 1.0

    raw = mfpt(*first_passage_times(rig_rare.passage, rig_rare.ts, _above_barrier))
    times, observed = first_passage_times(
        rig_rare.passage,
        rig_rare.ts,
        level_target(_first_coord, RE_BARRIER, above=True, sigma=RE_SIGMA, dt_obs=RE_DT),
    )
    got, rate = mfpt(times, observed), escape_rate(times, observed)
    assert int(observed.sum()) > int(0.9 * RE_PATHS), "too many censored paths to test MFPT"

    print(f"\nexact continuous-monitoring T(0 -> {RE_BARRIER}) = {exact:.4f}  "
          f"[dt_obs={RE_DT}, shift={shift:.6f}, predicted bias {100 * predicted_bias:+.2f}%]")
    for label, est in (("raw predicate     ", raw), ("level_target (BGK)", got)):
        print(f"  {label} {est.value:.4f} +/- {est.mc_stderr:.4f}  "
              f"({100 * (est.value / exact - 1):+.2f}%, "
              f"{(est.value - exact) / est.mc_stderr:+.2f} s.e.)")
    print(f"  escape rate        {rate.value:.6f} +/- {rate.mc_stderr:.6f}")

    raw_rel = raw.value / exact - 1.0
    assert raw_rel > 0.5 * predicted_bias, (raw, exact, raw_rel, predicted_bias)
    assert raw.value - exact > K_SIGMA * raw.mc_stderr, (raw, exact)
    # ...and with the correction the public API reproduces the quadrature inside the error bar.
    assert abs(got.value - exact) <= K_SIGMA * got.mc_stderr, (got, exact, _BGK_SWEEP)
    # escape_rate is the reciprocal with the same *relative* error bar -- the invariant worth
    # quoting for an exponentially sensitive quantity.
    assert rate.value == pytest.approx(1.0 / got.value, rel=1e-12)
    assert rate.mc_stderr / rate.value == pytest.approx(got.mc_stderr / got.value, rel=1e-12)


def test_kramers_rate_matches_the_exact_quadrature_within_its_asymptotic_deficit() -> None:
    r"""``kramers_rate_1d`` against Gardiner's double quadrature on ``V = (x^2-1)^2/4``.

    No Monte Carlo: both sides are deterministic quadrature, so this costs ~15 ms and has no
    error bar to hide behind.  The rig is the standard symmetric double well
    (``\Delta V = 1/4``, ``V''(\pm1) = 2``, ``V''(0) = -1``), min-to-min (convention note 3),
    and the reference is

    .. math::
        \mathrm{MFPT}(-1 \to 1) = \frac1D \int_{-1}^{1}\!dy\, e^{V(y)/D}
                                  \int_{-\infty}^{y}\!dz\, e^{-V(z)/D}, \quad D = \sigma^2/2 .

    The assertion is the bound the function's own docstring derives: steepest descent drops a
    positive ``O(D/\Delta V)`` term, so Kramers always over-estimates the rate, and the
    deficit ``1 - (1/k)/\mathrm{quadrature}`` is bounded by ``D/\Delta V``.  Measured:

    =========  =====================  ================  ==================
    ``sigma``  ``2\Delta V/\sigma^2``  ``(1/k)``/quad    deficit / (D/dV)
    =========  =====================  ================  ==================
    0.50       2.000                  0.8000            0.400
    0.40       3.125                  0.8426            0.492
    0.35       4.082                  0.8782            0.497
    0.30       5.556                  0.9153            0.470
    0.25       8.000                  0.9460            0.432
    0.20       12.500                 0.9676            0.405
    =========  =====================  ================  ==================

    WHAT THIS PINS.  The bound is two-sided and tight at small ``sigma`` (at ``sigma = 0.2``
    the budget is ``D/\Delta V = 0.08`` and the deficit is ``0.032``), so it is not a
    formality: dropping the factor 2 in ``\exp(-2\Delta V/\sigma^2)`` -- the single most
    common misuse of this formula, per the docstring -- inflates ``1/k`` by ``e^{6.25}`` at
    ``sigma = 0.2`` and drives the deficit hugely negative, and a prefactor error above ~5%
    breaks the upper bound at the same point.  Monotone convergence of the ratio to 1 as
    ``sigma`` falls is asserted separately, because a constant-factor error passes a
    single-``sigma`` check.

    NON-VACUITY: the deficit is required to be *strictly positive and substantial* (>= 3% at
    every ``sigma`` tested, 20% at the largest), so this is not a comparison of two numbers
    that happen to agree trivially, and the ratios are required to be distinct across the
    sweep so the sequence is not accidentally constant.
    """
    barrier, curv_well, curv_saddle = 0.25, 2.0, -1.0
    ratios = []
    print("\nkramers_rate_1d vs exact quadrature, V = (x^2-1)^2/4, min -> min:")
    for sigma in (0.5, 0.4, 0.35, 0.3, 0.25, 0.2):
        rate = kramers_rate_1d(
            barrier=barrier, curv_well=curv_well, curv_saddle=curv_saddle, sigma=sigma
        )
        exact = _dw_mfpt_exact(sigma)
        ratio = (1.0 / rate) / exact
        d_over_dv = (sigma**2 / 2.0) / barrier
        deficit = 1.0 - ratio
        print(f"  sigma={sigma:.2f}  2dV/s^2={2 * barrier / sigma**2:6.3f}  "
              f"(1/k)/quad={ratio:.4f}  deficit={deficit:.4f} = {deficit / d_over_dv:.3f} D/dV")
        # Derived bound, not a fitted one: the Hanggi correction is O(D/dV) and positive.
        assert 0.03 < deficit < d_over_dv, (sigma, ratio, deficit, d_over_dv)
        ratios.append(ratio)

    # Asymptotic consistency: the ratio rises monotonically toward 1 as sigma falls.  A
    # constant multiplicative error in the prefactor survives any single row; it does not
    # survive the requirement that consecutive rows differ and are ordered.
    assert all(lo < hi for lo, hi in pairwise(ratios)), ratios
    assert ratios[-1] - ratios[0] > 0.1, ratios  # non-vacuity: the sweep actually moves

    for kwargs in (
        {"barrier": 0.0},
        {"barrier": -0.25},
        {"curv_well": 0.0},
        {"curv_saddle": 0.0},
        {"sigma": 0.0},
    ):
        args = {
            "barrier": barrier,
            "curv_well": curv_well,
            "curv_saddle": curv_saddle,
            "sigma": 0.3,
            **kwargs,
        }
        with pytest.raises(ValueError):
            kramers_rate_1d(**args)


def test_mfpt_matches_the_exact_quadrature(rig_rare: RigRare) -> None:
    """Censored-MLE MFPT vs the exact 1-D quadrature at the continuity-corrected barrier."""
    times, observed = first_passage_times(
        rig_rare.passage, rig_rare.ts, lambda z: z[..., 0] >= RE_BARRIER
    )
    got = mfpt(times, observed)
    assert int(observed.sum()) > int(0.9 * RE_PATHS), "too many censored paths to test MFPT"

    exact = _mfpt_exact(0.0, RE_BARRIER + _bgk_shift())
    assert abs(got.value - exact) <= K_SIGMA * got.mc_stderr, (got, exact, _BGK_SWEEP)

    # The uncorrected reference is genuinely outside the error bar: the correction is
    # necessary, not decorative.  (Measured here: ~+5.6 sigma.)
    assert abs(got.value - _mfpt_exact(0.0, RE_BARRIER)) > K_SIGMA * got.mc_stderr


def test_committor_matches_the_exact_erfi_formula(rig_rare: RigRare) -> None:
    """``q(0.8)`` between ``x <= -1`` and ``x >= +1``, against the exact ``erfi`` ratio."""
    shift = _bgk_shift()
    got = committor(
        rig_rare.committor_paths,
        lambda z: z[..., 0] <= -RE_BARRIER,
        lambda z: z[..., 0] >= RE_BARRIER,
    )
    assert got.n_samples > int(0.95 * RE_PATHS), "too many undecided paths"
    exact = _committor_exact(RE_X0_COMMITTOR, -RE_BARRIER - shift, RE_BARRIER + shift)
    assert abs(got.value - exact) <= K_SIGMA * got.mc_stderr, (got, exact)


# ===========================================================================================
# 4.  Drift and diffusion recovery -- a linear fit, not a training run
# ===========================================================================================


def _fit_ou(pairs: NDArray[np.float64], lag: float) -> tuple[NDArray[np.float64], ...]:
    r"""Exact-transition MLE of ``(A, Sigma Sigma^T)`` from lagged pairs.  ``pairs`` ``(N,2,D)``.

    The OU transition is *exactly* linear-Gaussian, ``z' = E z + eta`` with
    ``E = e^{A dt}`` and ``Cov(eta) = Q(dt)``, so ordinary least squares on the pairs is the
    exact conditional MLE with **no discretisation bias at all** -- unlike an Euler
    pseudo-likelihood, whose ``O(dt_obs)`` bias is the whole subject of §4 F3.  Recovery is
    then pure algebra:

    .. math::
        \hat A = \log(\hat E)/\Delta t, \qquad
        \hat P: \ \hat P - \hat E \hat P \hat E^\top = \hat Q, \qquad
        \widehat{\Sigma\Sigma^\top} = -(\hat A \hat P + \hat P \hat A^\top).

    ``logm`` is real-valued here because ``e^{A dt}`` of the reversible preset is symmetric
    positive definite.  For a general (spiralling) ``A`` the matrix logarithm has an aliasing
    branch ambiguity at large ``dt`` -- the identifiability limit of §4 F3, worth stating even
    though this preset avoids it.
    """
    z, z_next = pairs[:, 0], pairs[:, 1]
    e_hat = np.linalg.lstsq(z, z_next, rcond=None)[0].T
    resid = z_next - z @ e_hat.T
    q_hat = resid.T @ resid / (z.shape[0] - z.shape[1])
    a_hat = np.real(logm(e_hat)) / lag
    p_hat = solve_discrete_lyapunov(e_hat, q_hat)
    return a_hat, -(a_hat @ p_hat + p_hat @ a_hat.T), e_hat


def _bootstrap_fit(
    pairs: NDArray[np.float64], lag: float, n_boot: int, rng: np.random.Generator
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Nonparametric bootstrap **over paths** -> stderr of ``A_hat`` and ``Sigma Sigma^T_hat``.

    Resampling paths (not (t, t+lag) pairs within a path) is what makes the resamples
    independent: one pair per path, so the bootstrap unit and the independence unit coincide.
    A closed-form standard error would need the delta method through ``logm`` and a discrete
    Lyapunov solve; the bootstrap is three lines and assumes neither.
    """
    n = pairs.shape[0]
    reps = [_fit_ou(pairs[rng.integers(0, n, n)], lag)[:2] for _ in range(n_boot)]
    return (
        np.std(np.stack([r[0] for r in reps]), axis=0, ddof=1),
        np.std(np.stack([r[1] for r in reps]), axis=0, ddof=1),
    )


def test_drift_and_diffusion_are_recovered_from_the_simulated_data(rig: Rig2D) -> None:
    """Recover ``A`` and ``Sigma Sigma^T`` from the solver's own output, at ``K_SIGMA`` stderr.

    One lagged pair per path (``t = 10`` and ``t = 10.5``), so the ``N_PATHS`` observations are
    independent and the bootstrap error bar is honest.  This is a 2x2 least-squares fit, not a
    training run: Gate 1 is about the estimator and the data, not about optimisation.
    """
    pairs = np.stack(
        [_np(rig.paths[rig.i_stat]), _np(rig.paths[rig.i_fit])], axis=1
    )  # (N, 2, D)
    a_hat, cov_hat, e_hat = _fit_ou(pairs, LAG_FIT)
    se_a, se_cov = _bootstrap_fit(pairs, LAG_FIT, 200, np.random.default_rng(SEED))

    a_true = _np(rig.system.a_drift)
    cov_true = _np(rig.system.sigma @ rig.system.sigma.T)
    assert np.all(np.abs(a_hat - a_true) <= K_SIGMA * se_a), (a_hat, a_true, se_a)
    assert np.all(np.abs(cov_hat - cov_true) <= K_SIGMA * se_cov), (cov_hat, cov_true, se_cov)

    # The propagator itself, where the standard error is closed form:
    # Cov(vec E_hat) = Q (x) (Z^T Z)^{-1}, so se(E_ij) = sqrt(Q_ii * [(Z^T Z)^{-1}]_jj).
    gram_inv = np.linalg.inv(pairs[:, 0].T @ pairs[:, 0])
    q_exact = _np(rig.system.transition_cov(LAG_FIT))
    se_e = np.sqrt(np.outer(np.diag(q_exact), np.diag(gram_inv)))
    assert np.all(np.abs(e_hat - expm(a_true * LAG_FIT)) <= K_SIGMA * se_e), (e_hat, se_e)
