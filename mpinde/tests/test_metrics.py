r"""Every metric at truth, and the **null floor** each one must clear to mean anything.

Paper section: brief §6 (the six evaluation axes) and §8.5 (Monte-Carlo error is a real
error bar; a difference below it is a null result).

Two questions are asked of every metric here, and they are different questions:

1. **What does it return at truth?**  Zero, or a known exact value.  A metric that cannot
   return its own truth value is not measuring what its name says.
2. **What does it return between two copies of the truth?**  This is the *null floor*, and
   it is emphatically **not** zero for W2, for the reliability index, or for coverage.  A
   reported model-vs-truth gap at or below the floor is a null result no matter how tight
   its seed CI is, because two draws from the ground truth already score that far apart.

Question 2 is what decides whether a table in the paper says anything, so the floor is
**measured here at several sample sizes** rather than assumed, and re-measured on the law and
at the ``n`` of the table it is quoted beside.

Run for the tables, not just pass/fail::

    python -m pytest tests/test_metrics.py -q -s

THE THREE RESULTS A READER SHOULD TAKE AWAY (all measured below, on §5 Tier 1):

* **W2 has a large positive floor that decays like** ``n^-0.38``.  At
  ``EvalConfig.n_paths = 512`` two copies of the truth score ``0.056`` apart.  More paths is
  not a viable escape: halving the floor costs ~6x the paths, at ``O(n^3 log n)``.
* **MMD^2 and the energy distance have no floor, only a width, and that width decays like**
  ``n^-0.85`` -- more than twice W2's rate.  This is the quantitative form of "lead axis 1
  with MMD/energy", and it only becomes decisive above ``n ~ 512``.
* **``n = 512`` is marginal.**  A 50% error in ``sigma`` -- a large modelling miss -- clears
  the 3-sigma floor for W2 and energy but **not** for MMD^2 at ``n = 512``, and clears all
  three by >11 sigma at ``n = 1024``.  That is an argument about ``EvalConfig``, not about
  any model.

COVERAGE BOUNDARY -- what this file deliberately does *not* re-test.

* ``tests/test_gate1_ou.py`` checks every metric against its closed form on the **OU rig**
  (Gate 1), at one sample size.  That is the exactness gate; this file is the *calibration*
  of the same metrics on the **primary testbed** and across ``n``.  The two overlap by
  design only in spirit, never in fixture.
* ``tests/test_thermo.py`` owns ``metrics/thermo.py`` end to end (entropy production,
  detailed balance, FDT), including its exact zeros at equilibrium.  Not repeated.
* ``tests/test_derivations.py`` owns the Ito-lemma / invariant-measure derivations the
  metrics consume.

BANDWIDTH.  Every MMD number here is computed at a **single fixed bandwidth**, derived once
from the reference law and shared by the floor and by every comparison against it, because
``median_bandwidth``'s own docstring requires it: a per-call bandwidth is not a common
yardstick, since a more spread-out sample earns a flatter kernel and a smaller MMD for free.
That is a comparability requirement, **not** a variance one -- a hypothesis that the adaptive
default also inflates the null width was tested here and **falsified**: at ``n = 1024`` the
MMD^2 null width was ``0.000387`` adaptive against ``0.000383`` fixed, a ratio of 1.01.  The
apparent "plateau" that prompted the hypothesis was noise in an ``sd`` estimated from 12
pairs (~21% relative accuracy, and worse in the tail), not a bandwidth effect.  The test was
deleted rather than weakened; the fixed bandwidth stays for comparability alone.

MONTE-CARLO CONVENTIONS.  Every floor is an average over ``N_REPEATS`` **independent pairs**
of fresh samples; the reported ``sd`` is the spread over those pairs, i.e. how far a single
comparison can land above the mean floor by chance.  Whether that differs from the bootstrap
``mc_stderr`` a single :class:`MetricResult` carries is itself measured, in
:func:`test_bootstrap_stderr_tracks_the_fresh_sample_spread`.

DTYPE.  Systems are constructed inside :func:`_float64`, never by widening a float32 module
afterwards: buffers are registered at ``torch.get_default_dtype()``, so ``.double()`` after
the fact stores the *rounded* float32 value (precision note in ``systems/sde/ou.py``).  A
module-scoped fixture is built before any function-scoped ``autouse`` fixture could run, so
the dtype is pinned explicitly here rather than globally.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from itertools import pairwise
from typing import Any, get_args

import pytest
import torch
from torch import Tensor

from mpinde.core.protocols import Metric
from mpinde.core.seeding import seed_everything
from mpinde.metrics import METRICS, _selfcheck
from mpinde.metrics.calibration import (
    coverage,
    coverage_null,
    crps_ensemble,
    rank_uniformity,
    reliability_index_null,
)
from mpinde.metrics.deterministic import (
    PathwiseComparison,
    long_horizon_mse,
    oos_mse,
    trajectory_mse,
)
from mpinde.metrics.distributional import (
    W2_EXACT_MAX_N,
    energy_distance,
    kl_to_log_density,
    log_partition_grid,
    median_bandwidth,
    mmd2,
    null_floor,
    w2,
)
from mpinde.metrics.rare_events import escape_rate, mfpt
from mpinde.sde.brownian import AntitheticBrownian, BrownianSpec
from mpinde.sde.losses.data_ import PathwiseMSE
from mpinde.sde.solvers import SDESolver
from mpinde.systems.sde.double_well_2d import DoubleWell2D

# -- rig constants -------------------------------------------------------------------------

#: Sample sizes the floor is tabulated at.  512 is ``EvalConfig.n_paths``, i.e. the size every
#: reported distributional number will actually be computed at; the others exist to expose the
#: *scaling*, which is what tells a reader whether more paths can buy their way past the floor.
NS: tuple[int, ...] = (64, 128, 256, 512, 1024)
EVAL_N = 512  # EvalConfig.n_paths -- the n the paper's tables will use
BIG_N = 1024  # the smallest tabulated n at which all three metrics resolve a 50% sigma error

#: Independent pairs per floor estimate.  12 keeps the whole table near ~10 s on one CPU core
#: while giving the spread ~20% relative accuracy (1/sqrt(2*11)) -- enough to separate a floor
#: from zero and to fit a decay exponent, which is all the assertions below need.
N_REPEATS = 12

DW_SIGMA = 0.5  # §5 Tier 1 primary testbed
WRONG_SIGMA = 0.75  # the "model" used as a positive control: a 50% error in the noise level
#: Integration box for ``log Z``.  ``log_partition_grid`` *raises* rather than silently
#: truncating, and +/-2.0 is the box that passes its boundary guard for sigma up to 0.75.
DW_BOX = 2.0
N_SIGMA = 3.0


@contextmanager
def _float64() -> Iterator[None]:
    """Construct systems under float64; restore the previous default afterwards."""
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        yield
    finally:
        torch.set_default_dtype(old)


def _double_well(sigma: float = DW_SIGMA) -> DoubleWell2D:
    with _float64():
        return DoubleWell2D(sigma)


Sampler = Callable[[int], Tensor]


def _floor_table(
    sampler: Sampler, generator: torch.Generator, bandwidth: float
) -> dict[int, dict[str, tuple[float, float]]]:
    """``{n: {metric: (mean_floor, sd_floor)}}`` over :data:`NS`, at one fixed bandwidth."""
    return {
        n: null_floor(sampler, n, n_repeats=N_REPEATS, bandwidth=bandwidth, generator=generator)
        for n in NS
    }


def _print_table(title: str, table: dict[int, dict[str, tuple[float, float]]]) -> None:
    print(f"\n{title}   ({N_REPEATS} independent pairs per row)")
    print(f"  {'n':>5}  {'W2':>22}  {'MMD^2_u':>22}  {'energy':>22}")
    for n, row in table.items():
        cells = "  ".join(
            f"{row[k][0]:+.6f} +/- {row[k][1]:.6f}" for k in ("w2", "mmd2", "energy")
        )
        print(f"  {n:>5}  {cells}")


@pytest.fixture(scope="module")
def dw_bandwidth() -> float:
    """One MMD bandwidth for the whole file, from the reference law (measured ``0.456104``).

    ``median_bandwidth``'s own docstring requires this: a per-call bandwidth is not a common
    yardstick, because a more spread-out sample earns a flatter kernel and a smaller MMD for
    free.  Deriving it once from ``rho_inf`` -- never from a model's output -- is what makes
    the floor and the model comparison the same measurement.
    """
    system = _double_well()
    gen = torch.Generator().manual_seed(11)
    bw = median_bandwidth(
        system.sample_stationary(4096, generator=gen),
        system.sample_stationary(4096, generator=gen),
    )
    print(f"\nfixed MMD bandwidth from rho_inf (sigma={DW_SIGMA}): {bw:.6f}")
    return bw


@pytest.fixture(scope="module")
def dw_floor(dw_bandwidth: float) -> dict[int, dict[str, tuple[float, float]]]:
    """Null floor on the **primary testbed**'s exact invariant measure (§5 Tier 1).

    ``DoubleWell2D.sample_stationary`` draws i.i.d. from ``rho_inf`` by inverting the 1-D
    ``u``-marginal CDF, so the reference carries **no** SDE discretisation bias -- the floor
    is a property of the estimator, the law and ``n`` alone, not of a solver (§9
    "discretisation artefact").  Verified independent of its internal grid: raising
    ``n_grid`` from 4096 to 65536 changed every number by exactly 0.
    """
    system = _double_well()
    gen = torch.Generator().manual_seed(11)
    # Skip the two 4096-draws the bandwidth fixture consumed, so this table is reproducible
    # from its own seed regardless of fixture ordering.
    system.sample_stationary(4096, generator=gen)
    system.sample_stationary(4096, generator=gen)
    table = _floor_table(
        lambda n: system.sample_stationary(n, generator=gen), gen, dw_bandwidth
    )
    _print_table(f"NULL FLOOR -- Tier-1 double well rho_inf (sigma={DW_SIGMA})", table)
    return table


@pytest.fixture(scope="module")
def gauss_floor() -> dict[int, dict[str, tuple[float, float]]]:
    """Null floor on ``N(0, I_2)`` -- a scale reference, not a testbed.

    Present so the floor can be compared across two laws of very different spread, which is
    what exposes the scale-linearity of W2 (see the scale test below).
    """
    gen = torch.Generator().manual_seed(12)

    def sampler(n: int) -> Tensor:
        return torch.randn(n, 2, generator=gen, dtype=torch.float64)

    bw = median_bandwidth(sampler(4096), sampler(4096))
    table = _floor_table(sampler, gen, bw)
    _print_table("NULL FLOOR -- N(0, I_2) reference", table)
    return table


def _loglog_slope(ns: tuple[int, ...], values: list[float]) -> float:
    """Least-squares slope of ``log value`` against ``log n``."""
    xs = [math.log(n) for n in ns]
    ys = [math.log(v) for v in values]
    xbar, ybar = sum(xs) / len(xs), sum(ys) / len(ys)
    num = sum((x - xbar) * (y - ybar) for x, y in zip(xs, ys, strict=True))
    return num / sum((x - xbar) ** 2 for x in xs)


def clears_floor(gap: float, floor: tuple[float, float], *, n_sigma: float = N_SIGMA) -> bool:
    """§8.5 admissibility test: is ``gap`` distinguishable from two copies of the truth?

    ``gap > mean_floor + n_sigma * sd_floor``.  This is the predicate every distributional
    number in the paper must pass before it is quoted as a difference, and it is the reason
    the floor is tabulated rather than assumed.

    ponytail: lives in the test file because no ``src/`` module consumes it yet.  It belongs
    beside the results table in Wave 1's reporting code, so the check is applied automatically
    rather than by someone remembering to read this docstring.
    """
    mean, sd = floor
    return gap > mean + n_sigma * sd


# ===========================================================================================
# 1.  The null floors -- the deliverable
# ===========================================================================================


def test_w2_has_a_large_positive_null_floor_on_the_primary_testbed(
    dw_floor: dict[int, dict[str, tuple[float, float]]],
) -> None:
    """W2 between two draws of the *same* law is far from zero, and shrinks slowly.

    Measured on ``rho_inf`` of the Tier-1 double well (``sigma=0.5``), 12 pairs per row::

        n =   64   W2 floor 0.116456 +/- 0.030323
        n =  128   W2 floor 0.092731 +/- 0.017495
        n =  256   W2 floor 0.072344 +/- 0.012952
        n =  512   W2 floor 0.055889 +/- 0.013439   <- EvalConfig.n_paths
        n = 1024   W2 floor 0.040766 +/- 0.006422

    So at the sample size every reported table will use, **two copies of the ground truth
    score 0.056 apart** -- about a fifth of the density's per-dimension standard deviation
    (0.262).  A model-vs-truth W2 of 0.05 is not a good model; it is an unresolvable one.
    This is the number §6 axis 1 must be quoted against.
    """
    floors = [dw_floor[n]["w2"][0] for n in NS]
    assert all(f > 0.0 for f in floors), floors
    # Strictly decreasing: the floor is a finite-sample artefact, so more samples must help.
    # (Deterministic under the fixture's fixed seed, so this is a real pin, not a coin flip.)
    assert all(b < a for a, b in pairwise(floors)), floors
    # And it is *large* relative to the state scale, which is the whole point of measuring it.
    assert dw_floor[EVAL_N]["w2"][0] > 0.01


def test_w2_floor_decays_far_too_slowly_to_buy_your_way_out_of_it(
    dw_floor: dict[int, dict[str, tuple[float, float]]],
    gauss_floor: dict[int, dict[str, tuple[float, float]]],
) -> None:
    r"""The W2 floor falls like ``n^-0.38``, so 4x the paths buys only ~1.6x.

    Measured log-log slopes of the mean floor over ``n`` in 64..1024::

        double well  -0.3759
        N(0, I_2)    -0.3910

    Both sit near the ``n^{-1/4}``-ish rate of empirical-measure convergence in ``W_2`` for
    ``d = 2`` (Fournier & Guillin, *PTRF* 162:707-738, 2015); the exact exponent is not the
    claim, the *slowness* is.  Practical consequence for §8.3: if a gap does not clear the
    floor at ``n = 512``, raising ``EvalConfig.n_paths`` is a poor fix -- halving the floor
    costs ~6x the paths, and exact OT is ``O(n^3 log n)`` with an ``n x n`` float64 cost
    matrix.  Lead with MMD/energy instead, whose null width decays more than twice as fast
    (next test).
    """
    for name, table in (("double well", dw_floor), ("N(0,I_2)", gauss_floor)):
        slope = _loglog_slope(NS, [table[n]["w2"][0] for n in NS])
        print(f"W2 null-floor log-log slope, {name:>12}: {slope:+.4f}")
        # Bracket excludes both the "no decay" and the "1/sqrt(n)" hypotheses, either of
        # which would change the advice above.
        assert -0.60 < slope < -0.25, (name, slope)


def test_mmd2_and_energy_have_no_floor_only_a_width_that_decays_twice_as_fast(
    dw_floor: dict[int, dict[str, tuple[float, float]]],
) -> None:
    """The unbiased U-statistics are centred on **zero** at truth -- their floor is a spread.

    Measured on the double well (mean +/- spread over 12 pairs, fixed bandwidth 0.456104)::

        n        MMD^2_u                     energy
        64      -0.003742 +/- 0.007211      -0.003325 +/- 0.006858
        128     -0.001713 +/- 0.003837      -0.001643 +/- 0.003365
        256     -0.000414 +/- 0.001502      -0.000283 +/- 0.001463
        512     +0.000102 +/- 0.001832      +0.000042 +/- 0.001645
        1024    -0.000018 +/- 0.000546      -0.000014 +/- 0.000505

    Fitted log-log slopes of the *width*: MMD^2 ``-0.8512``, energy ``-0.8561``, against W2's
    mean-floor slope of ``-0.3759``.  **That factor of ~2.2 in exponent is the quantitative
    case for leading §6 axis 1 with MMD/energy**: they have no offset to climb out of, and
    their resolution improves more than twice as fast per decade of ``n``.

    The fitted value is consistent with theory, which is why the *slope* is asserted and no
    individual row is: under ``P = Q`` these are **degenerate** U-statistics, whose standard
    deviation is ``O(1/n)`` (exponent ``-1``) rather than the ``O(1/sqrt(n))`` of a
    non-degenerate one (Serfling 1980, §5.5).  A single row's ``sd`` estimated from 12 pairs
    carries ~21% relative error and the rows are not individually monotone; the 5-point fit
    is what has the resolving power here.

    The price: the null is a two-sided width and the unbiased estimator goes negative -- a
    negative value reads as "no detectable difference", not as a bug (see ``mmd2``'s
    docstring).  Note also the degeneracy caveat: under ``P = Q`` these are degenerate
    U-statistics with a chi-squared-mixture null, so the spread measured across *fresh pairs*
    -- what this test uses -- is the honest reference rather than any asymptotic formula.
    """
    for key in ("mmd2", "energy"):
        for n in NS:
            mean, sd = dw_floor[n][key]
            # Consistent with zero: the mean floor is inside the pair-to-pair spread.
            assert abs(mean) < N_SIGMA * sd, (key, n, mean, sd)
        slope = _loglog_slope(NS, [dw_floor[n][key][1] for n in NS])
        print(f"{key:>7} null-width log-log slope: {slope:+.4f}")
        assert slope < -0.6, (key, slope)

    w2_slope = _loglog_slope(NS, [dw_floor[n]["w2"][0] for n in NS])
    mmd_slope = _loglog_slope(NS, [dw_floor[n]["mmd2"][1] for n in NS])
    assert mmd_slope < 1.5 * w2_slope  # more negative == decays faster (both are negative)


def test_the_w2_floor_is_scale_linear_so_it_never_transfers_between_systems(
    dw_floor: dict[int, dict[str, tuple[float, float]]],
    gauss_floor: dict[int, dict[str, tuple[float, float]]],
) -> None:
    r"""``W_2`` is 1-homogeneous, so its floor scales with the law -- quoting one law's is wrong.

    First the exact identity: ``W_2(cX, cY) = c W_2(X, Y)``, measured to a relative ``1e-9``
    in float64 (network-simplex OT is exact), so this is an algebraic property of the
    estimator rather than a statistical one.

    The consequence, measured at ``n = 512``::

        N(0, I_2)    W2 floor 0.253815      per-dim sd 1.0000
        double well  W2 floor 0.055889      per-dim sd 0.2624
        ratio        4.54x                  ratio      3.81x

    **A figure of "W2 null floor = 0.257 at n = 512" circulated from the ``N(0,I_2)``
    calibration run; it is 4.6x too large for the primary testbed.**  Applied to the double
    well it would declare real differences to be null results -- including the 50% ``sigma``
    error below, whose W2 gap is 0.107.  The floor must be re-measured on the law being
    compared, at the ``n`` of the table, which is why no floor is hard-coded in ``src/``.
    """
    gen = torch.Generator().manual_seed(13)
    a = torch.randn(256, 2, generator=gen, dtype=torch.float64)
    b = torch.randn(256, 2, generator=gen, dtype=torch.float64)
    scale = 3.0
    base = w2(a, b, n_bootstrap=2).value
    assert w2(scale * a, scale * b, n_bootstrap=2).value == pytest.approx(scale * base, rel=1e-9)

    gauss_n, dw_n = gauss_floor[EVAL_N]["w2"][0], dw_floor[EVAL_N]["w2"][0]
    print(f"W2 floor @n={EVAL_N}: N(0,I_2) {gauss_n:.6f}  double well {dw_n:.6f}  "
          f"ratio {gauss_n / dw_n:.2f}x")
    # The two floors differ by a large factor: a floor is not a constant of the metric.
    assert gauss_n > 3.0 * dw_n


# ===========================================================================================
# 2.  At truth: zero, or the known exact value
# ===========================================================================================


def test_the_metrics_that_are_exactly_zero_at_truth_are_exactly_zero() -> None:
    """Exact zeros, asserted as exact -- no tolerance, because none is needed.

    ``trajectory_mse(p, p)`` is ``0.0`` with ``mc_stderr`` ``0.0``; a tolerance here would
    hide a real bug, since an off-by-one in the reduction axes still returns something tiny.
    ``crps_ensemble`` of a zero-spread ensemble collapses to ``|x - y|`` exactly, which is the
    property that makes CRPS directly comparable with an MAE.
    """
    gen = torch.Generator().manual_seed(14)
    paths = torch.randn(11, 8, 2, generator=gen, dtype=torch.float64)
    # ``comparison`` is mandatory (§4 F1 / §9 CRN leakage).  A tensor against its own clone
    # has no noise on either side, which is exactly what "deterministic" declares.
    at_truth = trajectory_mse(paths, paths.clone(), comparison="deterministic")
    assert at_truth.value == 0.0
    assert at_truth.mc_stderr == 0.0
    assert at_truth.n_samples == 8  # the independent unit is the path, not the time point

    ens = torch.full((4, 5, 1), 2.0, dtype=torch.float64)
    obs = torch.zeros(4, 1, dtype=torch.float64)
    assert torch.all(crps_ensemble(ens, obs, dim=1) == 2.0)


def test_the_pathwise_metrics_refuse_an_undeclared_comparison() -> None:
    """§4 F1 / §9: ``comparison`` is mandatory on every pathwise MSE, and it is validated.

    Squared error against a *single* realisation of a stochastic process rewards a drift that
    absorbs the noise, so ``sde.losses.data_.PathwiseMSE`` refuses ``crn=False``.  A metric
    that quietly accepted what the loss refused would be an asymmetry with no defence, so
    these three refuse too.  The declaration is greppable on purpose: it is how a reviewer
    finds every pathwise number in the repo and checks which pairing produced it.

    NON-VACUITY.  The refusal has to be about the *declaration*, not about the data, so the
    identical tensors are then pushed through all four legal declarations and are required to
    return the same finite, non-zero value.  Were the inputs degenerate, or were the
    declaration silently changing the arithmetic, that loop would not agree.
    """
    gen = torch.Generator().manual_seed(15)
    a = torch.randn(7, 6, 2, generator=gen, dtype=torch.float64)
    b = a + 0.25 * torch.randn(7, 6, 2, generator=gen, dtype=torch.float64)
    ts = torch.linspace(0.0, 1.0, 7, dtype=torch.float64)

    # ``long_horizon_mse`` also takes ``ts`` positionally; bind it so all three are callable
    # through one signature and the declaration is the only thing varying.
    callers: tuple[Callable[..., Any], ...] = (
        lambda **kw: trajectory_mse(a, b, **kw),
        lambda **kw: oos_mse(a, b, **kw),
        lambda **kw: long_horizon_mse(a, b, ts, t_start=0.5, **kw),
    )
    for call in callers:
        with pytest.raises(TypeError):  # omitted entirely
            call()
        for bad in (None, "", "CRN", "crn ", "pathwise", 0):
            with pytest.raises(ValueError):
                call(comparison=bad)

    # The four legal declarations are a *label*: same inputs, same number, every time.
    values = {c: trajectory_mse(a, b, comparison=c).value for c in get_args(PathwiseComparison)}
    assert len(values) == 4, values
    assert len(set(values.values())) == 1, values
    only = next(iter(values.values()))
    assert math.isfinite(only) and only > 1e-3, values  # non-vacuity: not zeros, not NaN

    # long_horizon_mse must actually restrict the window, or its declaration guards nothing.
    late = long_horizon_mse(a, b, ts=ts, t_start=0.5, comparison="deterministic").value
    assert math.isfinite(late) and late > 1e-3
    assert abs(late / only - 1.0) > 1e-3, (late, only)


def test_the_pathwise_data_loss_refuses_undeclared_common_random_numbers() -> None:
    """The **loss** side of the same guard: ``PathwiseMSE(crn=False)`` raises (§4 F1, §9).

    The test above rests its whole argument on this object refusing ``crn=False`` -- it is the
    reason the metric side has a mandatory ``comparison`` at all -- but until now nothing in
    the suite ever constructed it that way, so the docstring was the only thing holding the
    claim up.  A guard that no test enters is a guard that can be deleted without a single
    red dot, and this one is what stops a pathwise squared error being trained against an
    independent noise realisation, where the minimiser drives ``g_phi -> 0`` and makes the
    drift absorb the realised Brownian path.  ``crn=False`` is exactly how a caller who has
    *not* arranged a shared ``BrownianInterval`` declares that fact honestly; it must be the
    loud path, not the quiet one.

    NON-VACUITY, in three parts, because "it raised" is cheap and a guard that raises on
    *everything* would also pass a bare ``pytest.raises``:

    * the message must name ``crn``, so a ValueError thrown for some unrelated reason (a bad
      shape, a missing attribute) cannot be mistaken for this refusal;
    * the ``crn=True`` branch must still construct **and** score -- a guard that broke the
      legal path would be caught here rather than in a training run;
    * the score must be a finite, non-trivial number on inputs that genuinely differ, so this
      is not passing on zeros.  It is also required to equal ``trajectory_mse`` under the
      matching ``comparison="crn"`` declaration, which is what makes the loss side and the
      metric side the same quantity under two names.

    ``crn`` is keyword-only on purpose: ``PathwiseMSE(True)`` is not a declaration anyone can
    grep for, so the positional call is asserted to be a ``TypeError`` too.
    """
    gen = torch.Generator().manual_seed(17)
    pred = torch.randn(9, 6, 2, generator=gen, dtype=torch.float64)
    truth = pred + 0.3 * torch.randn(9, 6, 2, generator=gen, dtype=torch.float64)

    with pytest.raises(ValueError, match="crn"):
        PathwiseMSE(crn=False)
    with pytest.raises(TypeError):  # keyword-only: the declaration has to be spelled out
        PathwiseMSE(True)  # type: ignore[misc]
    with pytest.raises(TypeError):  # and it is mandatory -- there is no default
        PathwiseMSE()  # type: ignore[call-arg]

    loss = PathwiseMSE(crn=True)
    value = float(loss(pred, truth))
    print(f"\nPathwiseMSE(crn=True) on 0.3-sigma perturbed paths: {value:.6f}")
    assert math.isfinite(value) and value > 1e-3, value  # non-vacuity: it scores something
    assert value == pytest.approx(
        trajectory_mse(pred, truth, comparison="crn").value, rel=1e-12
    )
    # The single-term loss reports itself under one key; `terms()` before `__call__` is an
    # error rather than a silent zero, which is the same "declare it" discipline.
    assert float(loss.terms()["data"]) == pytest.approx(value, rel=1e-12)


def test_every_metric_result_function_is_registered() -> None:
    """``mpinde.metrics.METRICS`` is the committed metric set (§8.1) and cannot silently drift.

    ``_selfcheck`` cross-checks the hand-written registry against every public function in the
    five metric submodules whose *resolved* return annotation is ``MetricResult``, so adding a
    metric without registering it fails here rather than at table-writing time.  It also
    asserts each entry satisfies :class:`~mpinde.core.protocols.Metric`.

    It was written as a ``python -m`` entry point with nothing invoking it; a check outside the
    gate is a check that runs when someone remembers.  This is the ~0.2 s of it that belongs in
    the suite.  The three heavy Monte-Carlo ``_selfcheck``s (``deterministic`` 6.9 s,
    ``rare_events`` 3.8 s, ``distributional`` 33.4 s, measured 2026-07-26) stay out: their
    numerical content is already asserted by dedicated tests in this file and in
    ``test_thermo.py``, and 44 s would double the suite.
    """
    _selfcheck()
    # Non-vacuity only -- the *exact* count is asserted inside ``_selfcheck`` and is
    # deliberately not repeated here, so adding a metric means bumping one number, not two.
    # This pair just proves ``_selfcheck`` was not vacuously checking an empty registry.
    assert len(METRICS) > 10
    assert all(isinstance(fn, Metric) for fn in METRICS.values())


def test_kl_is_zero_at_truth_and_fires_on_a_wrong_sigma() -> None:
    r"""§6 axis 2: ``KL(\hat p \| rho_inf)`` at truth is the estimator's floor, and it is small.

    ``log Z`` by 2-D quadrature reproduces the value the system module derives by a completely
    different route (1-D ``u``-separation + ``scipy.quad``): measured ``-1.5094119693`` here
    against ``-1.509411969305`` there.  Two integration schemes agreeing to 10 digits is the
    cross-check that makes the normalisation trustworthy.

    KL of 8192 **exact i.i.d.** draws from ``rho_inf`` against ``rho_inf`` itself, by the
    Kozachenko-Leonenko kNN entropy estimator::

        k = 1   -0.020087 +/- 0.014004
        k = 3   -0.004622 +/- 0.006848
        k = 8   +0.010331 +/- 0.004111

    all small against the true value of **0**.  The residual ~0.01-0.02 nats is the floor of
    this axis: a model scoring below it is indistinguishable from the truth.  Larger ``k`` is
    markedly less *variable* here and no more biased, so ``k = 8`` is the setting to report
    at -- the textbook "k = 1 minimises bias" does not describe this regime.

    The other half -- a metric that never returns non-zero is not a metric.  Against a density
    with ``sigma = 0.75`` instead of ``0.5`` (a 50% error, same functional form)::

        KL = +0.225871 +/- 0.006903      ~11x the largest at-truth value, ~33 s.e. from zero

    so the axis resolves a wrong noise level comfortably -- unlike MMD^2 at ``n = 512``.
    """
    system = _double_well()
    gen = torch.Generator().manual_seed(15)
    log_z = log_partition_grid(
        system.stationary_log_density, [-DW_BOX, -DW_BOX], [DW_BOX, DW_BOX], n=601
    )
    print(f"\nlog Z (quadrature) = {log_z:.10f}  [system module, independent route "
          f"-1.509411969305]")
    assert log_z == pytest.approx(-1.509411969305, abs=1e-6)

    x = system.sample_stationary(8192, generator=gen)
    at_truth = {}
    for k in (1, 3, 8):
        got = kl_to_log_density(x, system.stationary_log_density, k=k, log_z=log_z)
        at_truth[k] = abs(got.value)
        print(f"  KL at truth, k={k}: {got.value:+.6f} +/- {got.mc_stderr:.6f}")
        # Absolute bound, not a multiple of the standard error: the kNN estimator carries a
        # real O(N^{-1/d}) bias, so "consistent with zero at 3 s.e." is the wrong statement.
        # 0.05 nats is an order of magnitude below the 0.23 a 50% sigma error produces.
        assert at_truth[k] < 0.05, (k, got)

    wrong = _double_well(WRONG_SIGMA)
    log_z_wrong = log_partition_grid(
        wrong.stationary_log_density, [-DW_BOX, -DW_BOX], [DW_BOX, DW_BOX], n=601
    )
    fired = kl_to_log_density(x, wrong.stationary_log_density, k=8, log_z=log_z_wrong)
    print(f"  KL vs sigma={WRONG_SIGMA} density: {fired.value:+.6f} +/- {fired.mc_stderr:.6f}")
    assert fired.value > 5.0 * max(at_truth.values()), (fired, at_truth)


def test_mfpt_recovers_a_known_mean_under_right_censoring() -> None:
    """The rare-event axis at truth, where the answer is known exactly by construction.

    Exponential first passage with mean 50, observed through a window of only 20 time units,
    so two thirds of the paths are right-censored -- the regime §6 axis 4 actually runs in.
    The occurrence/exposure MLE uses the censored paths through the exposure sum.  Measured
    (20000 paths, 6658 events)::

        MFPT              49.4169 +/- 0.6056     truth 50      (0.96 s.e.)
        escape rate       0.020236 +/- 0.000248  truth 0.02
        naive mean of the uncensored times only: 9.3388         (-81.3%)

    The naive number is included because dropping censored observations is the natural
    mistake and it is not a small one: it under-estimates by a factor of five, and it does so
    *silently* -- 9.34 looks like a perfectly reasonable answer on its own.
    """
    true_mean, horizon, n_paths = 50.0, 20.0, 20_000
    gen = torch.Generator().manual_seed(16)
    # Inverse-CDF exponential draws: exact, no rejection loop.
    raw = -true_mean * torch.rand(n_paths, generator=gen, dtype=torch.float64).log()
    observed = raw <= horizon
    times = torch.where(observed, raw, torch.full_like(raw, horizon))

    est, rate = mfpt(times, observed), escape_rate(times, observed)
    naive = float(raw[observed].mean())
    print(f"\nMFPT {est.value:.4f} +/- {est.mc_stderr:.4f} (truth {true_mean})  "
          f"events {int(observed.sum())}/{n_paths}")
    print(f"  escape rate {rate.value:.6f} +/- {rate.mc_stderr:.6f} (truth {1 / true_mean})")
    print(f"  naive drop-censored mean {naive:.4f}  ({100 * (naive / true_mean - 1):+.1f}%)")

    assert abs(est.value - true_mean) < N_SIGMA * est.mc_stderr
    assert abs(rate.value - 1.0 / true_mean) < N_SIGMA * rate.mc_stderr
    assert naive < 0.5 * true_mean  # the mistake this estimator exists to avoid


def test_calibration_metrics_sit_on_their_analytic_nulls_not_on_zero() -> None:
    """Coverage's null is **not** the nominal level and the reliability index's is **not** 0.

    Both closed forms are checked against direct Monte Carlo with an exactly calibrated
    forecast (ensemble and observation drawn from the same Gaussian), 6 replicates of
    ``N = 4000`` observations and ``M = 31`` members::

        coverage 0.5 : measured 0.47217 +/- 0.00438   formula 0.46875   nominal 0.5
        coverage 0.9 : measured 0.85042 +/- 0.00180   formula 0.84375   nominal 0.9
        RI (K = 8)   : measured 0.03283               formula 0.03338
        RI (K = 32)  : measured 0.07367               formula 0.07024

    A perfectly calibrated model **under-covers**, by ``level*(n-1)/(n+1)``, because the band
    is built from a finite ensemble; and its RI is ``O(1/sqrt(N))`` rather than 0.  Comparing
    either against the naive target marks a correct model as miscalibrated, and the error does
    not cancel across an ensemble-size sweep.

    ``coverage_null`` IS AN APPROXIMATION AND IS BIASED LOW.  At ``n = 31`` the measured
    coverage sits ``+0.0034`` (level 0.5) and ``+0.0067`` (level 0.9) above it -- 3.7 s.e. at
    the 0.9 band, so this is a real residual, not noise.  The assertion is therefore the
    *ordering* ``formula <= measured < nominal`` plus an absolute bound, not equality at 3
    s.e.: the formula is a lower bound on calibrated coverage at small ensemble size and
    converges only as ``n`` grows (0.4984/0.4980 and 0.8962/0.8965 at ``n = 512``).
    """
    n_obs, n_members, n_reps = 4000, 31, 6
    gen = torch.Generator().manual_seed(17)

    def _calibrated() -> tuple[Tensor, Tensor]:
        ens = torch.randn(n_obs, n_members, 1, generator=gen, dtype=torch.float64)
        return ens, torch.randn(n_obs, 1, generator=gen, dtype=torch.float64)

    print()
    for level in (0.5, 0.9):
        vals = [coverage(*_calibrated(), level).value for _ in range(n_reps)]
        got = sum(vals) / n_reps
        null = coverage_null(level, n_members)
        print(f"coverage {level}: {got:.5f}  null {null:.5f}  nominal {level}  "
              f"residual {got - null:+.5f}")
        assert null <= got < level, (level, got, null)
        assert got - null < 0.01, (level, got, null)  # the formula's residual at n=31

    for n_bins in (8, n_members + 1):
        vals = [
            rank_uniformity(*_calibrated(), n_bins=n_bins, generator=gen, n_bootstrap=0).value
            for _ in range(n_reps)
        ]
        got = sum(vals) / n_reps
        null = reliability_index_null(n_bins, n_obs)
        print(f"RI K={n_bins:>3}: {got:.5f}  null {null:.5f}")
        assert got == pytest.approx(null, rel=0.25), (n_bins, got, null)
        assert null > 0.0  # the floor is not zero, which is the whole point


# ===========================================================================================
# 3.  Monte-Carlo error, characterised
# ===========================================================================================


def test_mfpt_relative_error_is_exactly_one_over_sqrt_of_the_event_count() -> None:
    r"""``se/value = 1/sqrt(d)`` for both MFPT and rate, with ``d`` the **events**, not paths.

    Exact algebraic identity of the exponential MLE (observed Fisher information
    ``d/\lambda^2`` plus the delta method), so it is asserted to float tolerance rather than
    statistically.  Measured ``0.01235793`` against ``1/sqrt(6548) = 0.01235793``.

    Worth stating loudly because it is the trap of §6 axis 4: the error bar is set by how many
    barrier crossings were *seen*.  Ten thousand paths that produce three crossings give a 58%
    standard error, and no number of extra paths at a fixed horizon changes that -- only a
    longer horizon or a lower barrier does.
    """
    gen = torch.Generator().manual_seed(18)
    raw = -50.0 * torch.rand(20_000, generator=gen, dtype=torch.float64).log()
    observed = raw <= 20.0
    times = torch.where(observed, raw, torch.full_like(raw, 20.0))
    n_events = int(observed.sum())

    est, rate = mfpt(times, observed), escape_rate(times, observed)
    predicted = 1.0 / math.sqrt(n_events)
    print(f"\nMFPT rel se {est.mc_stderr / est.value:.8f}  rate rel se "
          f"{rate.mc_stderr / rate.value:.8f}  1/sqrt(d) {predicted:.8f}  (d={n_events})")
    assert est.mc_stderr / est.value == pytest.approx(predicted, rel=1e-12)
    assert rate.mc_stderr / rate.value == pytest.approx(predicted, rel=1e-12)
    # n_samples counts paths, the error bar counts events: they must not be confused.
    assert est.n_samples == 20_000
    assert n_events < 20_000


def test_bootstrap_stderr_tracks_the_fresh_sample_spread(
    dw_floor: dict[int, dict[str, tuple[float, float]]], dw_bandwidth: float
) -> None:
    """The bootstrap ``mc_stderr`` and the fresh-pair spread agree here.  Measured, not assumed.

    They answer different questions -- the bootstrap resamples the ``n`` points already drawn
    and so estimates variability *conditional on that draw*, while the floor's ``sd`` is the
    spread over entirely fresh pairs -- and there was no a-priori reason for them to match.
    At ``n = 512`` on the double well they do, to within ~11%::

        metric    bootstrap mc_stderr    fresh-pair sd    ratio
        w2             0.012999            0.013439       0.97
        mmd2           0.002027            0.001832       1.11
        energy         0.001596            0.001645       0.97

    **So ``MetricResult.mc_stderr`` is a usable error bar for these three at this ``n``**, and
    §8.5's "difference below MC error is a null result" can be applied with the number the
    metric already returns.  Notably this holds for MMD^2 and energy too, whose bootstrap is
    formally inconsistent under ``P = Q`` (degenerate U-statistic, chi-squared-mixture null);
    the inconsistency is evidently not large enough at ``n = 512`` to matter in practice.

    It does **not** license replacing the floor: the floor's *mean* (0.056 for W2) is an
    offset the bootstrap knows nothing about, and that offset is the part that decides
    admissibility.  Both numbers are needed -- the mean to subtract, the spread to divide by.
    """
    system = _double_well()
    gen = torch.Generator().manual_seed(19)
    a = system.sample_stationary(EVAL_N, generator=gen)
    b = system.sample_stationary(EVAL_N, generator=gen)
    boots = {
        "w2": w2(a, b, n_bootstrap=100, generator=gen).mc_stderr,
        "mmd2": mmd2(a, b, bandwidth=dw_bandwidth, n_bootstrap=100, generator=gen).mc_stderr,
        "energy": energy_distance(a, b, n_bootstrap=100, generator=gen).mc_stderr,
    }
    print()
    for key, boot in boots.items():
        fresh = dw_floor[EVAL_N][key][1]
        print(f"{key:>7} @n={EVAL_N}: bootstrap {boot:.6f}  fresh-pair sd {fresh:.6f}  "
              f"ratio {boot / fresh:.2f}x")
        assert boot > 0.0
        assert 0.5 < boot / fresh < 2.0, (key, boot, fresh)


# ===========================================================================================
# 4.  The floor as a gate on what may be reported
# ===========================================================================================


@pytest.mark.parametrize("n", [EVAL_N, BIG_N])
def test_a_gap_below_the_floor_is_not_a_result(
    n: int, dw_floor: dict[int, dict[str, tuple[float, float]]], dw_bandwidth: float
) -> None:
    """:func:`clears_floor` in action, on a real wrong model rather than a synthetic offset.

    The "model" is the same double well with ``sigma = 0.75`` -- a 50% error in the noise
    level, which is a large modelling miss.  Against the true law, with the 3-sigma rule::

        n = 512    W2       +0.107356   floor +0.055889 +/- 0.013439   3.83 sd   CLEARS
                   MMD^2_u  +0.004948   floor +0.000102 +/- 0.001832   2.65 sd   fails
                   energy   +0.005166   floor +0.000042 +/- 0.001645   3.12 sd   CLEARS

        n = 1024   W2       +0.114615   floor +0.040766 +/- 0.006422  11.50 sd   CLEARS
                   MMD^2_u  +0.008182   floor -0.000018 +/- 0.000546  15.02 sd   CLEARS
                   energy   +0.006717   floor -0.000014 +/- 0.000505  13.33 sd   CLEARS

    **``EvalConfig.n_paths = 512`` is marginal and 1024 is not.**  At 512 a 50% error in
    ``sigma`` fails to clear the MMD^2 floor at all; at 1024 every metric clears by more than
    11 sigma.  Anything subtler than a 50% ``sigma`` error -- which is most of what a method
    comparison will actually contain -- needs the larger ``n``.  This is a pre-registration
    input about the evaluation protocol, decided before any model exists, and it is exactly
    the §8.3 question that must be settled in advance rather than after seeing a table.

    The second half is what makes this a test rather than a demonstration: the same comparison
    between two draws of the **true** law clears nothing, at either ``n``.
    """
    system, wrong = _double_well(), _double_well(WRONG_SIGMA)
    gen = torch.Generator().manual_seed(20)
    truth = system.sample_stationary(n, generator=gen)
    model = wrong.sample_stationary(n, generator=gen)
    other_truth = system.sample_stationary(n, generator=gen)

    kwargs: dict[str, dict[str, float]] = {"mmd2": {"bandwidth": dw_bandwidth}}
    cleared = {}
    print()
    for name, fn in (("w2", w2), ("mmd2", mmd2), ("energy", energy_distance)):
        floor = dw_floor[n][name]
        extra = kwargs.get(name, {})
        wrong_gap = fn(truth, model, n_bootstrap=8, generator=gen, **extra).value
        null_gap = fn(truth, other_truth, n_bootstrap=8, generator=gen, **extra).value
        cleared[name] = clears_floor(wrong_gap, floor)
        print(f"n={n} {name:>7}: wrong-sigma {wrong_gap:+.6f}  same-law {null_gap:+.6f}  "
              f"floor {floor[0]:+.6f} +/- {floor[1]:.6f}  "
              f"{(wrong_gap - floor[0]) / floor[1]:5.2f} sd  clears={cleared[name]}")
        # The null control, which must hold at every n: two copies of the truth clear nothing.
        assert not clears_floor(null_gap, floor), (name, n, null_gap, floor)

    if n >= BIG_N:
        assert all(cleared.values()), cleared  # positive control: 1024 resolves the error
    else:
        # Pins the finding rather than papering over it: 512 does NOT resolve all three.
        assert not all(cleared.values()), cleared


# ===========================================================================================
# 5.  Which estimator produced the number (§8.6) -- the two guards that say "no"
# ===========================================================================================


def test_w2_refuses_above_the_exact_ot_cap_instead_of_substituting_an_estimator() -> None:
    r"""``W2_EXACT_MAX_N`` is a hard boundary, and the number below it is the analytic one.

    §8.6 forbids a *silent* metric substitution, so the only thing ``w2`` may do above the
    exact-OT cap is refuse.  The cap is real work being declined -- exact OT is a network
    simplex, ``O(n^3 log n)``, with an ``n x n`` float64 cost matrix (``4096^2`` = 134 MB) --
    and until now nothing entered the branch, so replacing the guard with ``if False:`` left
    the whole suite green while a ``n = 100_000`` call would sit there allocating 80 GB.

    NON-VACUITY, four ways, because ``pytest.raises`` alone would also pass on a function that
    refused *everything*:

    * the legal path returns the **exact analytic value**.  ``W_2`` between two point masses
      separated by ``(1, 1)`` is ``sqrt(2)``, to ``rel=1e-9`` in float64 -- network-simplex OT
      is exact, so this is an algebraic pin, not a statistical one.  It is also what stops the
      estimator silently returning ``W_2^2``: squared it would read ``2.0``, a 41% error that
      no shift-based tolerance would notice.
    * the boundary is asserted *at* the cap, not merely far below it: ``n = W2_EXACT_MAX_N``
      must go through and ``n + 1`` must not, so an off-by-one or a re-tuned constant fails
      here.  The 4096-point side is paired with an 8-point one (0.04 s rather than 4 s) --
      legitimate because the guard reads ``max(n, m)``, which this simultaneously proves.
    * the message names the offending size, so a ``ValueError`` raised for some unrelated
      reason cannot be mistaken for this refusal.
    * the refusal is *before* the solve: it must raise on an oversized cloud without ever
      building the cost matrix, which the 4097-point timing confirms (measured 0.00 s).
    """
    unit = w2(torch.zeros(64, 2, dtype=torch.float64), torch.ones(64, 2, dtype=torch.float64),
              n_bootstrap=2)
    print(f"\nW2 between point masses at 0 and (1,1): {unit.value:.15f}  [analytic sqrt(2)]")
    assert unit.value == pytest.approx(math.sqrt(2.0), rel=1e-9)

    gen = torch.Generator().manual_seed(21)
    big = torch.randn(W2_EXACT_MAX_N, 2, generator=gen, dtype=torch.float64)
    small = torch.randn(8, 2, generator=gen, dtype=torch.float64)
    at_cap = w2(big, small, n_bootstrap=2, generator=gen)
    assert math.isfinite(at_cap.value) and at_cap.value > 0.0, at_cap  # the cap itself passes

    over = torch.zeros(W2_EXACT_MAX_N + 1, 2, dtype=torch.float64)
    with pytest.raises(ValueError, match="exact OT refused above"):
        w2(over, small, n_bootstrap=2, generator=gen)
    with pytest.raises(ValueError, match=f"got {W2_EXACT_MAX_N + 1}"):
        w2(small, over, n_bootstrap=2, generator=gen)  # symmetric: the guard reads max(n, m)


def test_w2_refuses_the_removed_entropic_estimator_by_name() -> None:
    """``method`` is a declaration with exactly one legal value, and the refusal says why.

    The entropic ("sinkhorn") branch was deleted in Wave 0.7 rather than tested.  Measured
    first, on ``N(0, I_2)`` against a unit shift at ``n_bootstrap=2``: POT's Sinkhorn hit its
    200_000-iteration cap and **raised in 5 of 15 (n, seed) configurations**, all at
    ``n <= 384`` (``n = 128``: 2 of 3 seeds; ``256``: 2 of 3; ``384``: 1 of 3; ``512`` and
    ``1024``: 0 of 3).  A third of the calls failing is not an estimator; and the debiasing
    that makes the Sinkhorn divergence vanish at ``P = Q`` also cancels the entropic blur for
    a pure translation, so the value barely moves with the regularisation it was computed at
    (measured at ``n = 1024``: ``0.982`` at ``reg = 0.05 * mean cost`` through ``0.970`` at
    ``1.0 *``, a 20x sweep for a 1.2% change).  That is the part that made it untestable:
    no translation rig can identify the ``reg`` behind a reported number, so a 100x error in
    ``SINKHORN_REG_FRACTION`` was undetectable by construction.  It had no caller and no test.

    Raising ``reg`` would have fixed the convergence -- measured over a 7-configuration sweep
    in which 2 raised at ``0.05 * mean cost``, all 7 converge at ``0.1 *`` and above -- so the
    deletion is not because it was unfixable, it is because nothing needed it.  Exact OT
    covers ``EvalConfig.n_paths = 512`` with an 8x margin, and this file's own headline says
    §6 axis 1 should lead with MMD/energy anyway (null *width* ``n^-0.85`` against W2's mean
    floor ``n^-0.38``).

    NON-VACUITY: the refusal must be about the *declaration*, so the same inputs are required
    to go through under ``method="exact"`` and return exactly what the default returns.  The
    match string pins the wave, so a future re-add cannot quietly reuse the message.
    """
    gen = torch.Generator().manual_seed(22)
    a = torch.randn(64, 2, generator=gen, dtype=torch.float64)
    b = torch.randn(64, 2, generator=gen, dtype=torch.float64) + 1.0

    for bad in ("sinkhorn", "entropic", "auto", "EXACT", ""):
        with pytest.raises(ValueError, match=r"removed in Wave 0\.7"):
            w2(a, b, method=bad, n_bootstrap=2, generator=gen)
    with pytest.raises(TypeError):  # and the removed knob is gone, not silently ignored
        w2(a, b, reg=0.25, n_bootstrap=2, generator=gen)  # type: ignore[call-arg]

    # The legal declaration is a label, not an arithmetic switch.
    explicit = w2(a, b, method="exact", n_bootstrap=2, generator=torch.Generator().manual_seed(1))
    default = w2(a, b, n_bootstrap=2, generator=torch.Generator().manual_seed(1))
    assert explicit.value == default.value == pytest.approx(1.0, abs=0.5)
    assert math.isfinite(default.value) and default.value > 0.1, default


# ===========================================================================================
# 6.  §9 CRN leakage -- reading zeros off the FRONT of a Brownian path
# ===========================================================================================
#
# ponytail: the two halves of ``SDESolver._check_bm_span`` live in different files -- this one
# here, ``test_integrating_past_the_brownian_span_is_rejected`` in ``tests/test_selfchecks.py``
# -- because of the file-ownership split in Wave 0.7.  The split has since lifted and the move
# was CONSIDERED AND DECLINED at the close of the wave: relocating two passing, non-vacuous
# tests plus the ``_rig`` helper is a large diff with no behavioural change, and both halves
# are reachable from either end by their shared message, ``grep -rn "Brownian path is defined
# on" tests/``.  Each docstring names the other, which is what the pairing actually needs.
# Move them only if that file is being restructured for some other reason.


def test_a_grid_starting_before_the_brownian_span_is_rejected() -> None:
    """``SDESolver._check_bm_span`` is two-sided: a ``ts`` starting *before* ``bm`` also raises.

    ``test_integrating_past_the_brownian_span_is_rejected`` (in ``tests/test_selfchecks.py``,
    not ``test_solver_order.py`` as this line said until the close of Wave 0.7) covers
    ``t1 > bm._end``.  The ``t0 < bm._start`` half had no test at all, so deleting it from the
    guard left the suite green -- and the failure it admits is the same one, only at the other
    end: torchsde does not raise on an out-of-span query, it **warns once and clamps**, so a
    query entirely before the start has both ends clamped to ``_start`` and returns exactly
    zero.  The model then integrates a *deterministic* prefix that looks like a perfectly
    ordinary trajectory.  §9 disqualifies any pathwise metric whose CRN story has a hole, and
    "the first 40% of the path had no noise in it" is that hole.

    NON-VACUITY -- the clamp is demonstrated, not assumed, so this test knows what it is
    protecting against:

    * the out-of-span query ``bm(-0.4, -0.2)`` returns **exactly zero in every element**
      (``count_nonzero == 0``), and torchsde's only complaint is a ``UserWarning`` -- caught
      here, which is itself the evidence that nothing below the guard would have stopped it;
    * an in-span query on the *same object* is nonzero in every element, so the zeros above
      are the clamp and not a dead path;
    * the guard is entered through the real ``integrate`` call, and through
      ``AntitheticBrownian``, whose ``_start`` delegation is the reason the wrapper does not
      silently skip the check.
    """
    system = DoubleWell2D(0.5)
    bm = BrownianSpec(size=(4, system.noise_dim), t0=0.0, t1=0.8, stream="train", dt=0.02).build(
        seed_everything(1), dtype=torch.float32
    )
    z0 = 0.2 * torch.ones(4, system.state_dim)
    before = torch.linspace(-0.4, 0.8, 9, dtype=torch.float32)  # bm covers [0.0, 0.8] only

    with pytest.raises(ValueError, match="Brownian path is defined on"):
        SDESolver(method="euler", dt=0.02).integrate(system, z0, before, bm=bm)
    with pytest.raises(ValueError, match="Brownian path is defined on"):
        SDESolver(method="euler", dt=0.02).integrate(
            system, z0, before, bm=AntitheticBrownian(bm)
        )

    # What the guard is standing in front of: torchsde warns and hands back exact zeros.
    # torchsde warns once per clamped endpoint, so *both* warnings have to match or pytest
    # re-raises the unmatched one under the suite's ``filterwarnings = error``.
    with pytest.warns(UserWarning, match=r"Should have t[ab]>=t0"):
        clamped = bm(-0.4, -0.2)
    print(f"\nbm(-0.4, -0.2) off the front of [{bm._start}, {bm._end}]: {clamped.flatten()}")
    assert int(torch.count_nonzero(clamped)) == 0, clamped  # silent, and exactly zero
    inside = bm(0.1, 0.3)
    assert int(torch.count_nonzero(inside)) == inside.numel(), inside  # the path is alive
    # A grid that starts inside is accepted, so the guard is a bound and not a blanket refusal.
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any warning at all becomes an exception
        ok = SDESolver(method="euler", dt=0.02).integrate(
            system, z0, torch.linspace(0.0, 0.8, 9, dtype=torch.float32), bm=bm
        )
    assert ok.shape == (9, 4, 2) and float(ok[-1].std()) > 0.0
