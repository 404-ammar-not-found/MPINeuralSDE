r"""Gate 2 -- the deterministic limit: at ``g == 0`` the SDE stack **is** the ODE stack.

Paper section: §2, "Correctness gates", Gate 2.  This module is the strongest correctness
gate in the repository because it is the only differential test of
:mod:`mpinde.core.protocols` -- the seam where ``torchsde`` (``sdeint``, ``f``/``g``,
``noise_type``) and ``torchdiffeq`` (``odeint``, ``drift``) meet one shared
:class:`~mpinde.core.protocols.BaseSystem`.  A divergence there corrupts every
cross-method number in the paper while nothing visibly fails: the SDE column and the ODE
column would simply be measuring two different vector fields.

What is asserted
----------------
1. **Pathwise agreement.**  The ``sigma = 0`` SDE trajectory equals the deterministic
   trajectory of the *same drift code*.
2. **The data loss reduces to trajectory MSE.**  ``sde.losses.PathwiseMSE`` and
   ``ode.losses.trajectory_mse`` return the same number.
3. **The MIC continuity terms coincide.**  ``sde.losses.PointwiseContinuity`` and
   ``ode.losses.continuity_residual`` agree on a ``K = 4`` multiple-shooting rollout.
4. **The physics anchors coincide.**  ``sde.losses.DriftResidual`` (at ``n_sample=None``,
   i.e. full collocation sets) and ``ode.losses.physics_residual`` agree term by term.
   Together with 2 and 3 that is every term of the composite objective
   ``L_data + lambda_phys L_phys + lambda_cont L_cont``, so no term of the SDE loss can be
   quietly rescaled relative to the published ODE baseline.
5. **The ``sigma -> 0`` rate**, not only ``sigma = 0`` exactly.  A stack divergence that
   switches on the moment noise is non-zero -- a mis-scaled ``g``, a wrong ``noise_type``
   shape -- is invisible at ``sigma = 0`` and shows up here.  Both the exponent *and* the
   **leading coefficient** are asserted: checks (1)-(3) of :func:`_assert_first_order` are
   ratios of errors and so are scale-invariant, which a diffusion head that is uniformly
   ``2x`` too large passes (measured; see :data:`_COEFFICIENT_BAND`).  Check (4) pins the
   scale.
6. **The Ito/Stratonovich law**, on a system where the two conventions actually differ.
   Items 1-5 all run on state-independent ``g``, where the correction
   ``1/2 sum_k g_kj dg_ij/dz_k`` vanishes identically -- so a convention swap is not merely
   hard to see there, it is *bit-identical*.  Section 4 adds the multiplicative Tier-2 fixture
   and asserts the gap equals the analytic correction, plus the ``eta = 0`` control that
   measures the blind spot.

===============================================================================
TOLERANCE POLICY.  Read this before touching a number in this file.
===============================================================================

"Agrees to solver tolerance" (§2's wording) is **not achievable against ``dopri5``** and
the reason has nothing to do with the ODE/SDE contract.  Euler-Maruyama is first order in
the *drift*, and that error is present at ``sigma = 0`` exactly.  Measured here (float64,
pendulum, ``t <= 2``, ``max`` over the grid, against ``dopri5`` at ``rtol = atol = 1e-8``):

    dt = 4e-2 -> 5.04e-2    dt = 2e-2 -> 2.51e-2
    dt = 1e-2 -> 1.25e-2    dt = 5e-3 -> 6.24e-3        fitted order 1.0042

So the gate is asserted in the only two forms that measure the seam rather than the
quadrature (this repo's ``ode/solvers.py`` module docstring reaches the same conclusion
independently):

* **matched scheme** -- ``torchsde`` Euler-Maruyama at ``g == 0`` against
  :meth:`ODESolver.fixed_step` explicit Euler at the *same* ``dt``.  Both stacks then run
  the identical difference equation ``z_{n+1} = z_n + h f(z_n)``, so the only admissible
  discrepancy is floating-point round-off.  Measured: **6.0e-14** on the pendulum over
  ``t <= 30`` and **1.1e-16** on the double well -- in float64, i.e. the two stacks are
  computing the same arithmetic.  This is the assertion that would catch a divergence.
* **convergence rate** -- against ``dopri5``, assert the fitted ``O(dt)`` exponent.  A
  stack that integrated a *different* field would still converge, but not to the same
  limit, so the rate test is paired with the matched-scheme test and neither stands alone.

Consequently every absolute tolerance below is set from a measurement recorded in this
docstring or in the test's own comment, with headroom of about two orders of magnitude.
**Do not loosen one to make a test pass**: at these tolerances a failure is a real
disagreement between the two stacks, not tuning.

The tolerances were mutation-tested rather than assumed to bite.  Two faults were injected
into the SDE side of the pendulum and both were caught:

* drift multiplied by ``1.001`` (a 0.1% divergence between the two stacks) -> matched-scheme
  deviation **5.05e-2**, nine orders above the 1e-11 tolerance;
* ``g`` mis-scaled as ``sigma^2`` instead of ``sigma`` -> **identical** at ``sigma = 0``, so
  every ``sigma = 0`` assertion still passes, and caught only by
  :func:`test_pendulum_discrepancy_is_first_order_in_sigma` at fitted exponent **1.9885**.
  That fault is exactly the reason §2 asks for the rate and not just the endpoint.

A second round of mutation testing (this session) added two more, and both are now caught:

* the learned ``g_phi`` scaled by ``2`` -> passes the exponent (1.0009 -> 1.0062) and both
  convergence checks, and is caught only by the leading-coefficient band of check (4)
  (:data:`_COEFFICIENT_BAND`), at 10.7461 against 5.37311 +- 2%;
* the Ito/Stratonovich convention swapped -> **zero** failures anywhere in this module before
  section 4 existed, because every fixture had state-independent ``g``.

===============================================================================
WHY THESE THREE SYSTEMS (§2 is explicit that no one of them alone suffices)
===============================================================================

* **Tier-2 double well with multiplicative noise** -- the *convention* half, added after a
  mutation audit found that neither gate could detect an Ito/Stratonovich swap.  The two
  fixtures below and Gate 1's OU all have state-independent ``g``, and on those the two
  calculi are the same law; ``sigma_12 = eta x_1`` is the smallest departure from that which
  still has a closed-form correction.  See the header of section 4.
* **Undamped nonlinear pendulum** -- the *sensitivity* half.  Hamiltonian and undamped,
  hence neutrally stable: the Lyapunov exponent is zero, so a discrepancy injected between
  the two stacks is neither amplified nor damped.  It persists for the whole horizon and
  is still visible at ``t = 30``, which is where these tests look.  It is a pure numerical
  fixture connected to no experiment in the paper.
  :class:`~mpinde.systems.ode.pendulum.StochasticPendulum` **subclasses**
  :class:`~mpinde.systems.ode.pendulum.Pendulum`, so the comparison is one implementation
  of ``f`` against itself; and its noise is *additive*, so the Ito-Stratonovich correction
  ``1/2 sum_jk g_kj dg_ij/dz_k`` vanishes identically and the limit cannot be contaminated
  by a convention error (``core.protocols`` Convention 2).
* **Tier-1 double well at ``sigma = 0``** -- the *coverage* half.  It exercises the code
  path the real experiments use (``noise_type="diagonal"``, the production system class).
  It is deliberately weak as a differential test: it is a gradient system, ``f = -grad V``,
  so at ``sigma = 0`` it relaxes to a well and **any stack discrepancy is damped away**.
  Measured here: against ``dopri5`` at ``dt = 1e-2`` the discrepancy is 7.1e-3 during the
  transient and 1.1e-8 at ``t = 10`` -- a factor of **6.3e5** smaller, purely because the
  fixed point ate it.  A test asserting on the endpoint would therefore pass on a stack
  that is measurably wrong.  Every double-well assertion below is on the **transient**,
  and :func:`test_double_well_endpoint_assertion_would_be_vacuous` measures the collapse
  explicitly so the choice cannot be silently reverted.

===============================================================================
NUMERICAL CONVENTION NOTES
===============================================================================

* **float64 everywhere, via an autouse fixture that sets the default dtype** -- not via
  ``.double()`` after construction.  Systems register their scalar parameters in buffers
  created at ``torch.get_default_dtype()``; widening an already-rounded float32 buffer
  turns ``sigma = 0.3`` into ``0.30000001192092896``, an 8e-8 relative error that would
  masquerade here as a stack disagreement.
* **The ``sigma`` sweeps compare against the matched-``dt`` Euler reference, not against
  ``dopri5``.**  Against ``dopri5`` the discrepancy would floor at EM's ``O(dt)`` drift
  error (1.25e-2 above), which does *not* vanish with ``sigma``, and the fitted exponent
  would measure that floor instead of the noise.  Against the matched scheme the ``sigma =
  0`` residue is 1e-14, so the fit sees the noise contribution alone.
* **The sweeps use common random numbers**: one ``BrownianInterval``, addressed by
  ``(seed, stream)`` through :class:`~mpinde.core.seeding.SeedContext`, drives every
  ``sigma``.  The map ``W -> z`` is then deterministic and ``z_sigma - z_0`` is a genuine
  pathwise first variation, which is ``O(sigma)``.  Without CRN each ``sigma`` would draw
  an independent path and the differences would be dominated by sampling noise.
* ``torchsde.sdeint`` called **without** an explicit ``bm`` ignores ``torch.manual_seed``
  (its ``BrownianInterval`` defaults to system entropy).  Every integration here passes a
  ``bm`` from :meth:`SeedContext.brownian`, which is what makes this module deterministic.

Runtime: 13 s on one CPU core, 15 tests (slowest 3.8 s).  No training, no GPU (§8 rule 3).
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np
import pytest
import torch
from torch import Tensor

from mpinde.core.seeding import SeedContext, seed_everything
from mpinde.ode.losses import continuity_residual, physics_residual, trajectory_mse
from mpinde.ode.solvers import ODESolver
from mpinde.sde.losses import DriftResidual, PathwiseMSE, PointwiseContinuity
from mpinde.sde.model import MPINeuralSDE
from mpinde.sde.solvers import SDESolver
from mpinde.systems.ode.pendulum import Pendulum, StochasticPendulum
from mpinde.systems.sde.double_well_2d import DoubleWell2D
from mpinde.systems.sde.double_well_multiplicative import DoubleWellMultiplicative

_SEED = 0

#: Solver step shared by the matched-scheme comparisons.  ``CoreConfig.dt`` is 1e-2 and
#: Tier-1 Euler-Maruyama is only stable to ``dt ~ 4e-2`` (the drift is cubic; Hutzenthaler,
#: Jentzen & Kloeden 2011), so this is the production step and not a convenient one.
_DT = 1e-2

#: ``sigma`` ladder for the limit tests; §2 asks for the rate, not just the endpoint.
_SIGMAS = (1e-1, 1e-2, 1e-3, 1e-4)

#: Fractional band on the **leading coefficient** ``C = error / control`` that
#: :func:`_assert_first_order` pins.
#:
#: Why this exists at all.  Every other check in that function -- the fitted exponent, the
#: convergence of ``C``, the ``O(control^2)`` shrinkage of its deviation -- is a *ratio of
#: errors*, so a constant factor on ``g`` cancels out of all three and the whole ``sigma -> 0``
#: machinery is **scale-invariant**.  Measured in-process with the learned diffusion head
#: doubled (``MPINeuralSDE.diffusion`` x 2), on
#: :func:`test_model_diffusion_amplitude_to_zero_is_first_order`:
#:
#:     g_phi x 1: errors 0.541322 / 0.0536963 / 0.00537279 / 0.000537311, order 1.0009,
#:                C = 5.41322 / 5.36963 / 5.37279 / 5.37311
#:     g_phi x 2: errors 1.12784  / 0.107323  / 0.0107449  / 0.00107461,  order 1.0062,
#:                C = 11.2784 / 10.7323 / 10.7449 / 10.7461
#:
#: -- exponent still inside ``(0.90, 1.10)``, check (2) still passes at 1.2e-4 against its
#: 2e-2 threshold, check (3) still passes -- and the coefficient is exactly doubled
#: (10.746142 / 5.373107 = 2.0000).  A learned head
#: systematically 2x too large therefore passed checks 1-3, and the ``g`` vs ``g g^T``
#: factor/covariance confusion that :mod:`mpinde.core.nets` warns about IS a factor error.
#:
#: Why 0.02, and not a number reverse-engineered from the values observed.  It is the same 2%
#: that check (2) already imposes on *consecutive* coefficients, and it is an upper bound on
#: the residual pre-asymptotic drift at the bottom of the ladder: the measured
#: ``deviations[-1]`` are 8.5e-3 (pendulum), 1.5e-4 (double well), 5.9e-5 (model), so the band
#: contains the extrapolated limit in every case.  Each run is bit-deterministic in float64
#: under a named Brownian stream, so the only other admissible variation is BLAS reassociation
#: at ~1e-12 relative -- ten orders inside the band.  The band resolves any scale error of 2%
#: or more, which covers every factor confusion (1/2, 2, D, sigma vs sigma^2) that can arise.
_COEFFICIENT_BAND = 0.02

#: Four pendulum initial conditions: two librating (``H < 1``), one near the separatrix and
#: one on the far side, so the fixtures do not all sit on one orbit family.
_Z0_PENDULUM = ((1.0, 0.0), (2.0, 0.3), (0.4, -1.2), (-1.5, 0.6))

#: Double-well initial conditions inside the ``|x| < 0.6`` region where the cubic drift is
#: mild enough for Euler-Maruyama at ``_DT``; two relax to each well.
_Z0_DOUBLE_WELL = ((0.6, 0.1), (-0.55, 0.2), (0.05, -0.5), (0.3, 0.45))


@pytest.fixture(autouse=True)
def _float64_default():
    """Construct every system and model under float64 (see the module docstring)."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(previous)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _ctx() -> SeedContext:
    """Seeded randomness handle.  Called per test so import order cannot change a result."""
    return seed_everything(_SEED)


def _grid(t1: float, n_steps: int) -> Tensor:
    """Observation grid ``[0, t1]`` with ``n_steps`` intervals.

    ``linspace``, not ``arange``: it guarantees ``ts[-1] == t1`` exactly, and a grid whose
    last point overshoots ``t1`` by one ulp is outside the ``BrownianInterval``'s domain.
    """
    return torch.linspace(0.0, t1, n_steps + 1)


def _z0(rows: tuple[tuple[float, ...], ...]) -> Tensor:
    return torch.tensor(rows)


def _bm(ctx: SeedContext, batch: int, noise_dim: int, ts: Tensor, stream: str, dt: float):
    """A ``BrownianInterval`` sized ``(B, M)`` over ``[ts[0], ts[-1]]`` (Convention 1)."""
    return ctx.brownian(
        (batch, noise_dim),
        float(ts[0]),
        float(ts[-1]),
        stream=stream,
        dtype=torch.get_default_dtype(),
        dt=dt,
    )


def _scalar(x: Tensor) -> float:
    """0-d tensor -> float.  ``detach`` because a loss on the model still carries grad."""
    return float(x.detach())


def _max_abs(a: Tensor, b: Tensor) -> float:
    # detach: the model's paths carry grad, and float() on a grad-tracking tensor warns.
    return float((a - b).detach().abs().max())


def _fitted_order(controls: list[float], errors: list[float]) -> float:
    """Slope of ``log error`` against ``log control`` -- the empirical convergence order."""
    return float(np.polyfit(np.log(controls), np.log(errors), 1)[0])


def _assert_first_order(
    controls: tuple[float, ...],
    errors: list[float],
    what: str,
    *,
    expected_coefficient: float,
) -> None:
    """Assert ``error = C * control + O(control^2)`` -- the shared ``sigma -> 0`` criterion.

    Four checks, because a fitted exponent alone is a weak statement about a 4-point log-log
    line and this is the assertion §2's rate requirement rests on:

    1. the fitted exponent is 1;
    2. the leading coefficient ``C = error / control`` has **converged** at the bottom of the
       ladder (consecutive values within :data:`_COEFFICIENT_BAND`) -- an exponent near 1 with
       a still-moving coefficient means the fit is pre-asymptotic and the "rate" is a
       coincidence;
    3. the deviation of ``C`` from its limit shrinks by at least 3x per decade.  It should
       shrink by 10x -- that is what ``O(control^2)`` means -- and measured it does:
       pendulum 8.4e-2 -> 8.5e-3, double well 1.6e-3 -> 1.5e-4, model 6.5e-4 -> 5.9e-5.
       This is the check that separates a genuine linear law from an ``O(control^1.5)``
       contamination, which (1) and (2) would both tolerate.
    4. **the value of ``C`` itself** equals ``expected_coefficient``.  Checks 1-3 are all
       *ratios of errors*, so a constant factor on the diffusion cancels from every one of
       them and a systematically mis-scaled ``g`` passes the whole rate machinery -- see
       :data:`_COEFFICIENT_BAND` for the measurement.  ``expected_coefficient`` is keyword-only
       and has **no default** so that a new ``sigma -> 0`` test cannot be added without
       measuring and recording its own scale.
    """
    order = _fitted_order(list(controls), errors)
    assert 0.90 < order < 1.10, f"{what}: fitted order {order:.4f}, errors {errors}"

    coefficients = [e / c for c, e in zip(controls, errors, strict=True)]
    assert abs(coefficients[-1] / coefficients[-2] - 1.0) < _COEFFICIENT_BAND, (
        f"{what}: leading coefficient has not converged: {coefficients}"
    )
    deviations = [abs(c / coefficients[-1] - 1.0) for c in coefficients[:-1]]
    assert deviations[-2] / deviations[-1] > 3.0, (
        f"{what}: the correction to linearity is not O(control^2): {deviations}"
    )

    # Non-vacuity: a coefficient of zero would satisfy any relative band, and it is the
    # signature of the failure this check exists for (a collapsed g_phi, F2/F9).
    assert coefficients[-1] > 0.0, f"{what}: the limit is exact at every control; C = 0"
    assert abs(coefficients[-1] / expected_coefficient - 1.0) < _COEFFICIENT_BAND, (
        f"{what}: leading coefficient {coefficients[-1]:.6g} is outside "
        f"{expected_coefficient:.6g} +- {100 * _COEFFICIENT_BAND:g}%. The exponent and the "
        f"convergence checks are scale-invariant; this one is not, so a re-scaled g "
        f"(the g vs g g^T factor/covariance confusion of core.nets) lands here. "
        f"coefficients={coefficients}"
    )


def _sde_path(system, z0: Tensor, ts: Tensor, *, dt: float, bm) -> Tensor:
    return SDESolver(method="euler", dt=dt).integrate(system, z0, ts, bm=bm)


def _ode_path_matched(
    system, z0: Tensor, ts: Tensor, *, dt: float, drift_only: bool = False
) -> Tensor:
    """Explicit Euler at the same ``dt`` -- the honest comparator (module docstring)."""
    return ODESolver.fixed_step(dt, method="euler").integrate(
        system, z0, ts, drift_only=drift_only
    )


def _ode_path_dopri5(system, z0: Tensor, ts: Tensor, *, drift_only: bool = False) -> Tensor:
    """The published §2 integrator: ``dopri5``, adaptive, ``rtol = atol = 1e-8``."""
    return ODESolver().integrate(system, z0, ts, drift_only=drift_only)


# ===========================================================================
# 1. Pendulum -- the sensitivity half.  Long horizon, pathwise, plus H.
# ===========================================================================


def test_pendulum_sde_at_sigma_zero_equals_ode_pathwise_at_t30():
    """``sdeint(sigma=0)`` == ``odeint`` on the same drift, to round-off, at ``t = 30``.

    The core Gate-2 assertion.  ``StochasticPendulum(0.0)`` goes through ``torchsde``
    (``is_stochastic`` stays ``True`` -- it is derived from the class, not from the value,
    so the *stochastic code path* is exercised) and ``Pendulum`` through ``torchdiffeq``,
    at the same step and the same scheme.  The drift is one implementation: the stochastic
    class subclasses the deterministic one.

    Neutral stability is what makes ``t = 30`` meaningful: nothing here damps a
    discrepancy, so a seam bug introduced at the first step is still on the screen at the
    last one.  Measured max deviation: 6.0e-14 in float64 over 3000 steps.
    """
    ctx = _ctx()
    z0 = _z0(_Z0_PENDULUM)
    ts = _grid(30.0, 300)
    bm = _bm(ctx, z0.shape[0], 1, ts, "gate2-pendulum", _DT)

    sde = _sde_path(StochasticPendulum(0.0), z0, ts, dt=_DT, bm=bm)
    ode = _ode_path_matched(Pendulum(), z0, ts, dt=_DT)

    assert sde.shape == ode.shape == (ts.numel(), z0.shape[0], 2)
    assert torch.equal(sde[0], z0) and torch.equal(ode[0], z0)  # Convention 1: out[0] == z0
    # 1e-11 against a measured 6.0e-14: round-off, with headroom for a different BLAS.
    assert _max_abs(sde, ode) < 1e-11, f"pendulum stacks disagree by {_max_abs(sde, ode):.3e}"


def test_pendulum_hamiltonian_curves_of_the_two_stacks_coincide():
    """The conserved quantity agrees between the stacks, *and* its residual drift is the
    solver's own, not a seam defect.

    Two separate claims, and conflating them is the trap:

    * ``H`` computed along the two ``sigma = 0`` paths agrees to round-off (measured
      2.7e-14).  That is the Gate-2 claim.
    * Explicit Euler does **not** conserve ``H`` on a Hamiltonian system: measured drift
      over ``t = 30`` is 4.34e-1 / 2.17e-1 / 1.07e-1 at ``dt`` = 2e-2 / 1e-2 / 5e-3,
      fitted order 1.0124, while ``dopri5`` holds ``H`` to 2.9e-7 on the same window.  So
      the residual is first-order quadrature error that vanishes with ``dt``.  Asserting
      "H is conserved by the SDE stack" at fixed ``dt`` would fail for a reason that has
      nothing to do with the ODE/SDE contract, and asserting nothing would let a real
      conservation bug hide inside the quadrature error.
    """
    ctx = _ctx()
    z0 = _z0(_Z0_PENDULUM)
    ts = _grid(30.0, 300)
    pendulum = Pendulum()

    bm = _bm(ctx, z0.shape[0], 1, ts, "gate2-pendulum", _DT)
    h_sde = pendulum.hamiltonian(_sde_path(StochasticPendulum(0.0), z0, ts, dt=_DT, bm=bm))
    h_ode = pendulum.hamiltonian(_ode_path_matched(pendulum, z0, ts, dt=_DT))
    assert _max_abs(h_sde, h_ode) < 1e-11, "H curves of the two stacks disagree"

    h_ref = pendulum.hamiltonian(_ode_path_dopri5(pendulum, z0, ts))
    assert float((h_ref - h_ref[0]).abs().max()) < 1e-6  # dopri5 conserves H (measured 2.9e-7)

    steps, drifts = [], []
    for dt in (2e-2, 1e-2, 5e-3):
        bm_dt = _bm(ctx, z0.shape[0], 1, ts, "gate2-pendulum", dt)
        h = pendulum.hamiltonian(_sde_path(StochasticPendulum(0.0), z0, ts, dt=dt, bm=bm_dt))
        steps.append(dt)
        drifts.append(float((h - h[0]).abs().max()))
    order = _fitted_order(steps, drifts)
    assert 0.85 < order < 1.15, f"EM H drift is not O(dt): fitted order {order:.4f}"


def test_pendulum_euler_maruyama_converges_to_dopri5_at_first_order():
    """The ``sigma = 0`` SDE path converges to the ``dopri5`` path at the EM drift rate.

    Short horizon (``t <= 2``) deliberately: over ``t <= 30`` the first-order error
    saturates at the scale of the orbit (measured 3.25e+1 / 2.43e+1 / 5.90e+0 / 3.80e+0 at
    ``dt`` = 4e-2 ... 5e-3, ratios meaningless), so a rate fitted there measures nothing.

    This is the second, weaker half of the pathwise claim -- it says the two stacks share a
    *limit*, where the matched-scheme test says they share the *arithmetic*.  Measured
    order: 1.0042.
    """
    ctx = _ctx()
    z0 = _z0(_Z0_PENDULUM)
    ts = _grid(2.0, 20)
    reference = _ode_path_dopri5(Pendulum(), z0, ts)

    steps, errors = [], []
    for dt in (4e-2, 2e-2, 1e-2, 5e-3):
        bm = _bm(ctx, z0.shape[0], 1, ts, "gate2-pendulum", dt)
        steps.append(dt)
        errors.append(_max_abs(_sde_path(StochasticPendulum(0.0), z0, ts, dt=dt, bm=bm), reference))

    order = _fitted_order(steps, errors)
    assert 0.90 < order < 1.10, f"not first order in dt: {order:.4f} from {errors}"
    for coarse, fine in pairwise(errors):
        assert 1.8 < coarse / fine < 2.2  # each halving must halve the error


def test_pendulum_discrepancy_is_first_order_in_sigma():
    """``sigma -> 0`` **rate**: ``max_t |z_sigma - z_ODE| = O(sigma)`` under CRN.

    ``sigma = 0`` exactly is a single point and a stack divergence that switches on with
    the noise -- a diffusion scaled by ``sigma^2``, a ``(B, D, 1)`` additive ``g`` read as
    a ``(B, D)`` diagonal, an Ito/Stratonovich mismatch -- passes it and fails here.  With
    one shared Brownian path across all ``sigma`` the difference from the deterministic
    path is the pathwise first variation, exactly linear in ``sigma`` to leading order.

    Measured over ``t <= 30`` at ``dt = 1e-2``, ``err/sigma`` = 44.05 / 61.18 / 66.20 /
    66.77 at ``sigma`` = 1e-1 ... 1e-4, fitted exponent 0.9424.  The coefficient converges
    from below with deviations -3.4e-1 / -8.4e-2 / -8.5e-3 -- one decade of ``sigma`` per
    decade of deviation, i.e. the correction really is ``O(sigma^2)``.  Note the pendulum's
    coefficient (~67) is large because it is neutrally stable: a momentum kick changes the
    period, so the two paths dephase and the deviation *accumulates* over ``t = 30``
    instead of relaxing.  That is the sensitivity this fixture is here for.
    """
    ctx = _ctx()
    z0 = _z0(_Z0_PENDULUM)
    ts = _grid(30.0, 300)
    deterministic = _ode_path_matched(Pendulum(), z0, ts, dt=_DT)

    errors = []
    for sigma in _SIGMAS:
        # One stream, one interval per sigma: same entropy, same query schedule => the
        # SAME realisation of W. This is the CRN that makes the coefficient meaningful.
        bm = _bm(ctx, z0.shape[0], 1, ts, "gate2-pendulum-sigma", _DT)
        path = _sde_path(StochasticPendulum(sigma), z0, ts, dt=_DT, bm=bm)
        errors.append(_max_abs(path, deterministic))

    # C = 66.766 re-measured this session on the ladder above (see the docstring); the band
    # is _COEFFICIENT_BAND = 2%, i.e. [65.43, 68.10], which contains the extrapolated limit
    # (C is still 8.5e-3 below it at sigma = 1e-4) and excludes any rescaling of g by >= 2%.
    _assert_first_order(_SIGMAS, errors, "pendulum sigma->0", expected_coefficient=66.766)
    assert errors[-1] < 1e-2  # sigma = 1e-4 must actually be close (measured 6.68e-3)


# ===========================================================================
# 2. Tier-1 double well -- the coverage half.  Transient only; see the module docstring.
# ===========================================================================


def _double_well_at_zero_sigma() -> DoubleWell2D:
    """The production Tier-1 system with ``g == 0``.

    ``DoubleWell2D.__init__`` **rejects** ``sigma = 0``, correctly: at zero noise there is
    no invariant density ``rho_inf ~ exp(-2V/sigma^2)`` and every closed form on the class
    divides by ``sigma^2``.  Gate 2 needs none of those -- it needs the drift code and the
    ``noise_type="diagonal"`` code path with the diffusion switched off -- so the buffer is
    zeroed after construction rather than the guard being weakened or a second, parallel
    "deterministic double well" class being written.  A parallel class is precisely the
    ODE/SDE divergence this gate exists to detect, so it must not exist.
    """
    system = DoubleWell2D(sigma=0.5)
    with torch.no_grad():
        system.sigma.zero_()
    assert float(system.diffusion(torch.zeros(()), _z0(_Z0_DOUBLE_WELL)).abs().max()) == 0.0
    return system


def test_double_well_sde_at_sigma_zero_equals_ode_on_the_transient():
    """Matched-scheme agreement on the production code path, asserted on the transient.

    The double well is a gradient system: the ICs relax into the wells at ``(1/4, 1/4)`` /
    ``(-1/4, -1/4)`` with local relaxation rates 8 and 4, i.e. everything is over by
    ``t ~ 1``.  The assertion therefore covers ``t <= 1``, where the two stacks are still
    doing arithmetic that differs; see
    :func:`test_double_well_endpoint_assertion_would_be_vacuous` for the measurement that
    justifies restricting it.

    Measured max deviation over the whole window: 1.1e-16.  (It is asserted on the full
    grid here because at ``sigma = 0`` the matched schemes agree to round-off everywhere;
    what the transient restriction protects is the *dopri5* and *sigma* comparisons below,
    where the damping is real.)
    """
    ctx = _ctx()
    system = _double_well_at_zero_sigma()
    z0 = _z0(_Z0_DOUBLE_WELL)
    ts = _grid(10.0, 200)
    bm = _bm(ctx, z0.shape[0], 2, ts, "gate2-double-well", _DT)

    sde = _sde_path(system, z0, ts, dt=_DT, bm=bm)
    ode = _ode_path_matched(system, z0, ts, dt=_DT, drift_only=True)

    assert torch.equal(sde[0], z0)
    assert _max_abs(sde, ode) < 1e-12, f"double-well stacks disagree by {_max_abs(sde, ode):.3e}"

    transient = ts <= 1.0
    assert _max_abs(sde[transient], ode[transient]) < 1e-12
    # The transient must actually contain motion, or "agreement" is agreement about nothing.
    assert float((sde[transient] - z0).abs().max()) > 0.1


def test_double_well_endpoint_assertion_would_be_vacuous():
    """Measure the vacuity the module docstring claims, so it cannot be silently reverted.

    A deliberately *wrong* comparison -- Euler-Maruyama at ``dt = 1e-2`` against ``dopri5``
    -- carries a real 7.1e-3 discrepancy through the transient.  By ``t = 10`` the gradient
    flow has pulled every path onto the same fixed point and the discrepancy is 1.1e-8: a
    factor of 6.3e5 smaller.  A Gate-2 test that asserted ``|z_SDE(T) - z_ODE(T)| < 1e-6``
    at the endpoint would therefore pass on a stack with a first-order-in-``dt`` bug, and
    by extension on any stack error the fixed point can absorb.  This test asserts that the
    damping is real, i.e. that the transient restriction elsewhere in this module is load
    bearing rather than decorative.
    """
    ctx = _ctx()
    system = _double_well_at_zero_sigma()
    z0 = _z0(_Z0_DOUBLE_WELL)
    ts = _grid(10.0, 200)
    bm = _bm(ctx, z0.shape[0], 2, ts, "gate2-double-well", _DT)

    deviation = (
        _sde_path(system, z0, ts, dt=_DT, bm=bm) - _ode_path_dopri5(system, z0, ts, drift_only=True)
    ).abs().amax(dim=(1, 2))

    transient_max = float(deviation[ts <= 1.0].max())
    endpoint = float(deviation[-1])
    assert transient_max > 1e-3, f"transient carries no signal ({transient_max:.3e})"
    assert transient_max / endpoint > 1e3, (
        f"the fixed point is not damping the discrepancy (transient {transient_max:.3e} vs "
        f"endpoint {endpoint:.3e}); the transient restriction in this module needs revisiting"
    )


def test_double_well_transient_converges_to_dopri5_at_first_order():
    """``O(dt)`` convergence of the ``sigma = 0`` SDE path, measured on the transient.

    Measured on ``t <= 1``: 1.56e-2 / 7.08e-3 / 3.34e-3 / 1.62e-3 at ``dt`` = 2e-2 ...
    2.5e-3, fitted order 1.0885 (slightly above 1: the cubic drift is stiff enough at these
    steps that the fit is mildly pre-asymptotic, which is why the band below is not tight).
    """
    ctx = _ctx()
    system = _double_well_at_zero_sigma()
    z0 = _z0(_Z0_DOUBLE_WELL)
    ts = _grid(1.0, 20)
    reference = _ode_path_dopri5(system, z0, ts, drift_only=True)

    steps, errors = [], []
    for dt in (2e-2, 1e-2, 5e-3, 2.5e-3):
        bm = _bm(ctx, z0.shape[0], 2, ts, "gate2-double-well", dt)
        steps.append(dt)
        errors.append(_max_abs(_sde_path(system, z0, ts, dt=dt, bm=bm), reference))

    order = _fitted_order(steps, errors)
    assert 0.85 < order < 1.30, f"double-well transient is not O(dt): {order:.4f} from {errors}"


def test_double_well_transient_discrepancy_is_first_order_in_sigma():
    """``sigma -> 0`` rate on the production system, again on the transient.

    Measured ``err/sigma`` over ``t <= 1``: 0.7392 / 0.7282 / 0.7271 / 0.7270 at ``sigma``
    = 1e-1 ... 1e-4, fitted exponent 1.0022, deviations 1.7e-2 / 1.6e-3 / 1.5e-4 -- exactly
    a factor of ten per decade.  Diagonal noise here, additive on the pendulum, so between
    the two tests both ``noise_type`` shapes of Convention 1 are exercised in the limit.
    """
    ctx = _ctx()
    z0 = _z0(_Z0_DOUBLE_WELL)
    ts = _grid(10.0, 200)
    transient = ts <= 1.0
    deterministic = _ode_path_matched(
        _double_well_at_zero_sigma(), z0, ts, dt=_DT, drift_only=True
    )

    errors = []
    for sigma in _SIGMAS:
        bm = _bm(ctx, z0.shape[0], 2, ts, "gate2-double-well-sigma", _DT)
        path = _sde_path(DoubleWell2D(sigma=sigma), z0, ts, dt=_DT, bm=bm)
        errors.append(_max_abs(path[transient], deterministic[transient]))

    # C = 0.72702 re-measured this session; band [0.71248, 0.74156].  This one pins the
    # production ``noise_type="diagonal"`` path, so a diagonal head returning a variance where
    # a standard deviation is expected shows up here and nowhere else in the module.
    _assert_first_order(_SIGMAS, errors, "double-well sigma->0", expected_coefficient=0.72702)


# ===========================================================================
# 3. The learned model at ``g_phi == 0``, and the losses (§2's literal Gate-2 list)
# ===========================================================================


def _model(*, zero_diffusion: bool = False, g0: float = 0.1, g_min: float = 1e-3) -> MPINeuralSDE:
    """A small :class:`MPINeuralSDE` with deterministically seeded weights.

    ``hidden=32, layers=3`` rather than the published ``128, 4``: the seam under test is
    the ``BaseSystem`` -> ``sdeint`` / ``odeint`` contract, which is independent of the
    width, and the small net keeps the whole module inside the specification's CPU-seconds budget.
    ``wrapper="softclamp"`` is the §4 F9 setting an SDE run should use; at these state
    magnitudes it is in its identity region, so it is not doing anything here beyond being
    the honest configuration.
    """
    seed_everything(_SEED)  # weights are drawn from the global RNG inside MLPField
    return MPINeuralSDE(
        2, hidden=32, layers=3, wrapper="softclamp", g_min=g_min, g0=g0,
        zero_diffusion=zero_diffusion,
    )


def test_zero_diffusion_model_reduces_to_its_own_drift_ode():
    """``MPINeuralSDE(zero_diffusion=True)`` through ``sdeint`` == ``drift_only()`` through
    ``odeint``.

    This is §2's literal instruction ("set ``g_phi == 0``") applied to the *learned* object
    rather than to a testbed.  :meth:`MPINeuralSDE.drift_only` shares the very same
    ``nn.Parameter`` tensors -- it does not copy them -- so the two integrations differ in
    the diffusion and in nothing else, not even in a re-initialised drift.

    Measured: matched scheme 3.1e-15; against ``dopri5``, fitted order 0.9966 over
    ``dt`` = 4e-2 ... 5e-3.
    """
    ctx = _ctx()
    model = _model(zero_diffusion=True)
    deterministic = model.drift_only()
    z0 = _z0(_Z0_PENDULUM)
    ts = _grid(4.0, 40)

    bm = _bm(ctx, z0.shape[0], 2, ts, "gate2-model", _DT)
    sde = _sde_path(model, z0, ts, dt=_DT, bm=bm)
    ode = _ode_path_matched(deterministic, z0, ts, dt=_DT)
    assert _max_abs(sde, ode) < 1e-12, f"model stacks disagree by {_max_abs(sde, ode):.3e}"
    assert float((sde - z0).detach().abs().max()) > 0.1  # the field must move the state

    reference = _ode_path_dopri5(deterministic, z0, ts)
    steps, errors = [], []
    for dt in (4e-2, 2e-2, 1e-2, 5e-3):
        bm_dt = _bm(ctx, z0.shape[0], 2, ts, "gate2-model", dt)
        steps.append(dt)
        errors.append(_max_abs(_sde_path(model, z0, ts, dt=dt, bm=bm_dt), reference))
    order = _fitted_order(steps, errors)
    assert 0.90 < order < 1.10, f"model limit is not first order in dt: {order:.4f}"


def test_model_diffusion_amplitude_to_zero_is_first_order():
    """The ``g_phi -> 0`` rate for the *learned* diffusion head, not just a testbed's sigma.

    A freshly constructed :class:`~mpinde.core.nets.DiffusionHead` has a zero-weight final
    layer, so ``g_phi == g0`` identically (verified below to 1.4e-17), which turns ``g0``
    into an exact noise-amplitude knob on the model itself.  ``g_min`` is lowered to 1e-8
    so the ladder can reach ``g0 = 1e-4``; the default 1e-3 floor would clip it.

    Measured ``err/g0``: 5.4132 / 5.3696 / 5.3728 / 5.3731; fitted exponent 1.0009,
    deviations 7.5e-3 / 6.5e-4 / 5.9e-5.

    The leading coefficient is pinned, not only the exponent.  This is the *only* place in the
    module where the scale of the **learned** ``g_phi`` is constrained by the rate machinery
    (the ``g_phi == g0`` identity below is an incidental sanity check on the zero-init head,
    and it stops applying the moment the head is trained); see :data:`_COEFFICIENT_BAND` for
    the doubled-head measurement that shows checks 1-3 cannot do it.
    """
    ctx = _ctx()
    z0 = _z0(_Z0_PENDULUM)
    ts = _grid(4.0, 40)

    errors = []
    for g0 in _SIGMAS:
        model = _model(g0=g0, g_min=1e-8)
        g_phi = model.diffusion(torch.zeros(()), z0)
        # head weight is zero-init, so g_phi is the constant g0 (measured max dev 1.4e-17)
        assert float((g_phi - g0).detach().abs().max()) < 1e-15
        deterministic = _ode_path_matched(model.drift_only(), z0, ts, dt=_DT)
        bm = _bm(ctx, z0.shape[0], 2, ts, "gate2-model-g0", _DT)
        errors.append(_max_abs(_sde_path(model, z0, ts, dt=_DT, bm=bm), deterministic))

    # C = 5.37311 re-measured this session; band [5.26565, 5.48057].  Doubling the head moves
    # C to 10.7461 -- 100x outside the band, while the exponent moves 1.0009 -> 1.0062.
    _assert_first_order(_SIGMAS, errors, "learned g_phi->0", expected_coefficient=5.37311)


def test_sde_data_loss_reduces_to_trajectory_mse():
    """§2: "the SDE data loss reduces to trajectory MSE".  Two distinct claims, both asserted.

    1. *Definition.*  Fed identical tensors,
       :class:`~mpinde.sde.losses.PathwiseMSE` and
       :func:`~mpinde.ode.losses.trajectory_mse` must return the **same float**, bit for
       bit.  This is the regression guard: the two are independently maintained modules and
       a reduction changed on one side (mean over ``T`` vs sum over ``D``, say) would
       silently rescale every SDE data loss relative to the ODE baseline.
    2. *Limit.*  Each stack rolls out its own trajectory at ``g == 0`` and scores it against
       the same ``dopri5`` reference on the true pendulum; the two losses must agree to
       round-off (measured relative difference 3.4e-16).

    ``PathwiseMSE`` is constructed with ``crn=True``, which is truthful here in the
    strongest possible sense: at ``g == 0`` the model consumes no noise at all, so the
    "shared Brownian path" requirement of §4 F1 is vacuous rather than merely arranged.
    """
    ctx = _ctx()
    model = _model(zero_diffusion=True)
    z0 = _z0(_Z0_PENDULUM)
    ts = _grid(4.0, 40)
    truth = _ode_path_dopri5(Pendulum(), z0, ts)

    bm = _bm(ctx, z0.shape[0], 2, ts, "gate2-model", _DT)
    sde = _sde_path(model, z0, ts, dt=_DT, bm=bm)
    ode = _ode_path_matched(model.drift_only(), z0, ts, dt=_DT)

    assert _scalar(PathwiseMSE(crn=True)(sde, truth)) == _scalar(trajectory_mse(sde, truth))

    loss_sde = _scalar(PathwiseMSE(crn=True)(sde, truth))
    loss_ode = _scalar(trajectory_mse(ode, truth))
    assert loss_ode > 1e-3, "the losses are ~0; agreement would be vacuous"
    assert abs(loss_sde - loss_ode) / loss_ode < 1e-11


def test_mic_continuity_terms_of_the_two_stacks_coincide():
    """§2: "the MIC continuity terms coincide".  ``K = 4`` multiple shooting, both stacks.

    Each segment is launched from the **true** state at its left interface and its predicted
    endpoint is penalised against the **true** state at the right interface -- the published
    §2 definition.  The target must never be the next segment's detached initial condition:
    that computes ``mse(x, x.detach())``, which is identically zero with identically zero
    gradient, and MIC degenerates into ``K`` independent short rollouts with the loss curve
    still looking healthy.  The ``assert loss_ode > 1e-3`` below is what makes this test
    unable to pass in that degenerate arrangement.

    Measured: segment endpoints agree to 1.1e-15 between the stacks, and the two continuity
    scalars to 2.2e-16 relative, at a value of 0.5016.
    """
    ctx = _ctx()
    model = _model(zero_diffusion=True)
    deterministic = model.drift_only()
    z0 = _z0(_Z0_PENDULUM)
    ts = _grid(4.0, 40)
    truth = _ode_path_dopri5(Pendulum(), z0, ts)

    n_segments = 4  # K = 4, the published MIC setting (§2)
    per_segment = (ts.numel() - 1) // n_segments
    assert (ts.numel() - 1) % n_segments == 0, "grid must split evenly (CoreConfig.n_segments_ok)"

    ends_sde, ends_ode, interfaces = [], [], []
    for k in range(n_segments - 1):  # only segments with a successor have an interface
        segment_ts = ts[k * per_segment : (k + 1) * per_segment + 1]
        ic = truth[k * per_segment]
        bm = _bm(ctx, z0.shape[0], 2, segment_ts, f"gate2-mic-{k}", _DT)
        ends_sde.append(_sde_path(model, ic, segment_ts, dt=_DT, bm=bm)[-1])
        ends_ode.append(_ode_path_matched(deterministic, ic, segment_ts, dt=_DT)[-1])
        interfaces.append(truth[(k + 1) * per_segment])

    seg_sde, seg_ode, true_at_interface = (
        torch.stack(ends_sde), torch.stack(ends_ode), torch.stack(interfaces)
    )
    assert _max_abs(seg_sde, seg_ode) < 1e-12, "segment endpoints differ between the stacks"

    # Same tensors, both definitions: bit-exact, or the two terms are not the same loss.
    assert _scalar(PointwiseContinuity()(seg_sde, true_at_interface)) == _scalar(
        continuity_residual(seg_sde, true_at_interface)
    )

    loss_sde = _scalar(PointwiseContinuity()(seg_sde, true_at_interface))
    loss_ode = _scalar(continuity_residual(seg_ode, true_at_interface))
    assert loss_ode > 1e-3, "L_cont is ~0: the interface target is degenerate, not satisfied"
    assert abs(loss_sde - loss_ode) / loss_ode < 1e-11


def test_physics_anchors_of_the_two_stacks_coincide():
    """The third composite-loss term at ``sigma -> 0``: the symmetric drift residual.

    ``L_data`` and ``L_cont`` are checked above; ``L_phys`` is the remaining seam between
    :func:`~mpinde.ode.losses.physics_residual` and
    :class:`~mpinde.sde.losses.DriftResidual`, and the two were written by different authors
    from the same §2 definition.  The SDE class defaults to the published 64-point
    subsample, so the comparison is made at ``n_sample=None`` (full collocation sets), which
    is the *only* setting at which the two are the same estimator rather than one being a
    Monte-Carlo draw from the other.

    ``L_phys`` scores the vector field, not a trajectory, so it has no ``sigma`` dependence
    to take a limit of: the ``g == 0`` rollout only supplies the ``pred`` collocation set.
    Both halves of the symmetric average are asserted separately, because a residual that
    silently evaluated one set twice would still match on the total for a model whose two
    sets happen to be close.
    """
    ctx = _ctx()
    model = _model(zero_diffusion=True)
    true_system = Pendulum()
    z0 = _z0(_Z0_PENDULUM)
    ts = _grid(4.0, 40)
    truth = _ode_path_dopri5(true_system, z0, ts)

    bm = _bm(ctx, z0.shape[0], 2, ts, "gate2-phys", _DT)
    pred = _sde_path(model, z0, ts, dt=_DT, bm=bm)

    # f_phys is the exact pendulum drift here: this test is about two implementations of one
    # formula, not about identification, so §9's circularity objection does not apply.
    sde_loss = DriftResidual(true_system.drift, n_sample=None)
    assert _scalar(sde_loss(model.drift, pred, truth)) == _scalar(
        physics_residual(model.drift, true_system.drift, pred, truth)
    )

    terms = {k: _scalar(v) for k, v in sde_loss.terms().items()}
    assert terms["phys_pred"] == _scalar(
        physics_residual(model.drift, true_system.drift, pred, pred)
    )
    assert terms["phys_true"] == _scalar(
        physics_residual(model.drift, true_system.drift, truth, truth)
    )
    total = _scalar(sde_loss(model.drift, pred, truth))
    assert total > 1e-3, "L_phys is ~0: an untrained field already matches, agreement is vacuous"
    assert abs(0.5 * (terms["phys_pred"] + terms["phys_true"]) - total) < 1e-15


# ===========================================================================
# 4. Multiplicative noise -- the Ito/Stratonovich arm (Convention 2)
# ===========================================================================
#
# WHY THIS SECTION EXISTS.  Everything above this line has state-independent ``g``: the
# pendulum is additive (``g = sigma``), the double well is ``g = sigma I``, and Gate 1's OU has
# constant ``Sigma``.  On all three the Ito-Stratonovich correction
#
#     (f_Ito - f_Strat)_i = 1/2 sum_{j,k} g_kj dg_ij/dz_k
#
# is **identically zero**, so the two conventions describe the same law and both gates are
# blind by construction to the one convention error ``core/protocols.py`` Convention 2 devotes
# a whole section to.  Measured (this session, ``DoubleWellMultiplicative``, four ICs, t <= 1,
# dt = 2e-3, one shared Brownian path, Euler-Maruyama against Euler-Heun):
#
#     coupling = 1 (sigma_12 = eta x1, state-dependent):  max |z_Ito - z_Strat| = 3.54e-1
#     coupling = 0 (sigma constant, i.e. every system above): max |z_Ito - z_Strat| = 0.0
#
# -- not "small", *exactly zero*, and for an algebraic reason: with ``g`` constant Euler-Heun's
# corrector ``g(y')`` equals its predictor ``g(y0)``, so ``(g_prod + g_prod')*0.5 == g_prod``
# bit for bit in IEEE-754 and the two schemes are the same arithmetic.
# ``test_stratonovich_solver_on_an_ito_system_is_rejected`` in ``tests/test_core.py`` tests the
# *declaration*; these two tests are the only ones that test the *law*.
#
# The fixture is Tier 2 (``DoubleWellMultiplicative``) rather than Tier 4
# (``StochasticVanDerPol``, whose ``g`` is also constant and therefore equally blind).

#: One step is enough and one step is exact: see the derivation in
#: :func:`test_ito_minus_stratonovich_equals_the_analytic_correction`.
_MULT_H = _DT

#: Paths behind the one-step Monte-Carlo estimate.  Its per-step summand is
#: ``-eta (s_1 xi_1 + eta x_1 xi_2) xi_2 / 2`` with ``xi ~ N(0, I)`` (see the test), whose
#: standard deviation is ``|eta| sqrt(s_1^2 + 2 eta^2 x_1^2) / 2 = 0.5500`` in closed form at
#: the IC below; measured 0.5397, the 1.9% gap being the sampling error of an sd estimator on a
#: product-of-normals summand, whose kurtosis makes it wider than the Gaussian
#: ``sd / sqrt(2n) = 0.003``.  So ``se = 4.216e-3`` here against a signal of ``0.3`` -- a 71:1
#: signal-to-noise ratio, and the Bonferroni ``K = 4`` band is 5.6% of the signal.  The size is
#: set by that ratio, not by what made the test pass: at ``n = 1024`` the band would be 22% of
#: the signal and a 20%-wrong correction would slip through.
_MULT_N_PATHS = 16384

#: ``x_1 != 0``, or the correction ``eta^2 x_1 / 2`` is zero and the test is vacuous.  Inside
#: ``|x_1| < 1`` so Euler-Maruyama is stable on the cubic drift at ``_DT`` (Hutzenthaler,
#: Jentzen & Kloeden 2011, as for Tier 1).
_MULT_Z0 = (0.6, -0.4)

#: Bonferroni band for the two Monte-Carlo comparisons in this section: a 1% family-wise
#: false-alarm rate over 2 two-sided comparisons needs ``z = 2.81``; 4 rounds up and matches
#: the module-wide choice in ``tests/test_gate1_ou.py``.  Fixed a priori, not fitted.
_K_SIGMA = 4.0


class _StratonovichDoubleWell(DoubleWellMultiplicative):
    """The *same* ``f`` and ``g``, declared Stratonovich instead of Ito.

    Test-local: ``systems/sde/double_well_multiplicative.py`` correctly declares
    ``sde_type="ito"`` and must keep declaring it -- the point here is to read one pair of
    coefficients under both conventions, which is exactly what a convention bug does
    accidentally.  Subclassing (rather than a second implementation of ``f`` and ``g``) is
    what makes the comparison a statement about the *calculus* and not about two transcriptions
    of the same algebra.
    """

    sde_type = "stratonovich"


def test_ito_minus_stratonovich_equals_the_analytic_correction() -> None:
    r"""One step, one Brownian path: the two conventions differ by exactly the correction.

    ``DoubleWellMultiplicative`` has ``sigma(x) = [[s_1, eta x_1], [0, s_2]]``, whose only
    state-dependent entry is ``sigma_12``.  Convention 2 gives

        (f_Ito - f_Strat)_1 = 1/2 sum_{j,k} sigma_kj d(sigma_1j)/dz_k
                            = 1/2 sigma_12 * eta = eta^2 x_1 / 2,   (f_Ito - f_Strat)_2 = 0.

    So the *Stratonovich* reading of this ``(f, g)`` carries **more** drift than the Ito
    reading by ``+corr``, and ``z_Ito - z_Strat = -corr * h + o(h)``.

    Why a single step, and why it is exact rather than asymptotic.  Euler-Maruyama and
    Euler-Heun (torchsde's Ito and Stratonovich Euler schemes, both strong order 0.5 on
    ``general`` noise) share the drift term and the predictor, so from the same ``z_0`` and the
    same increment ``dW`` they differ by exactly

        z_Ito - z_Strat = -1/2 [ sigma(z_0 + sigma(z_0) dW) - sigma(z_0) ] dW ,

    and ``sigma`` is *affine* in ``z`` here, so that bracket is exact with no truncated Taylor
    tail.  Taking ``E[dW_j dW_k] = h delta_jk`` gives ``E[z_Ito - z_Strat] = -corr(z_0) h``
    **exactly**, for every ``h``.  The estimator is therefore unbiased and the only error is
    Monte Carlo -- which is why the tolerance below is ``K sigma`` of a measured standard error
    and not a discretisation budget.

    Two consequences are asserted as well, because each rules out a different way of passing by
    accident:

    * ``(z_Ito - z_Strat)/h`` is **invariant in h**.  The Brownian increment is ``sqrt(h) xi``
      with ``xi`` fixed by the stream, so the identity above is homogeneous of degree ``h``.
      Measured: ``h = 1e-2`` and ``h = 1e-3`` agree to 1.1e-15 relative.  A gap coming from a
      discretisation difference between the two schemes would not do that.
    * the second component is **exactly** zero (row 2 of ``sigma`` is constant), which is the
      structure of the correction and not merely its size.

    Measured this session at ``n = 16384``: ``mean = -0.2916380`` against an exact
    ``-corr_1 = -0.3``, ``se = 4.216e-3``, i.e. ``z = +1.98`` -- inside ``K = 4`` -- while the
    signal itself is ``71`` standard errors from zero.
    """
    ctx = _ctx()
    system = DoubleWellMultiplicative()
    z0 = torch.tensor(_MULT_Z0).expand(_MULT_N_PATHS, 2).contiguous()

    # Guard against circularity: the reference must not be only the object under test.  The
    # closed form eta^2 x_1 / 2 is re-derived in this test's docstring from Convention 2 and
    # is checked against the system's own method (itself SymPy-proved in
    # tests/test_systems_symbolic.py) before either is used.
    correction = system.ito_stratonovich_correction(z0[:1])[0]
    eta, x1 = float(system.coupling), _MULT_Z0[0]
    local = torch.tensor([0.5 * eta * eta * x1, 0.0])
    assert float((correction - local).abs().max()) < 1e-15, (correction, local)
    assert float(correction[0]) > 1e-3, "the correction is ~0; pick an IC with x_1 != 0"

    def gap(h: float) -> tuple[Tensor, Tensor]:
        """``mean`` and ``stderr`` of ``(z_Ito - z_Strat)/h`` over one step of size ``h``."""
        ts = torch.tensor([0.0, h])
        bm = _bm(ctx, _MULT_N_PATHS, system.noise_dim, ts, "gate2-ito-strat", h)
        ito = SDESolver(method="euler", dt=h).integrate(system, z0, ts, bm=bm)
        strat = SDESolver(method="euler_heun", dt=h).integrate(
            _StratonovichDoubleWell(), z0, ts, bm=bm
        )
        per_path = (ito[-1] - strat[-1]) / h
        return per_path.mean(0), per_path.std(0, unbiased=True) / _MULT_N_PATHS**0.5

    mean, stderr = gap(_MULT_H)

    # NON-VACUITY, before the equality: the correction must be visible at all.  Both the
    # analytic size and the measured size are checked -- an assertion that only compared two
    # numbers would pass on a stack where BOTH are zero, which is precisely the blind spot
    # this section exists to remove.
    assert float(mean.abs().max()) > 1e-3, f"Ito and Stratonovich are indistinguishable: {mean}"
    assert float(correction[0] / stderr[0]) > 10.0, (
        f"the correction is only {float(correction[0] / stderr[0]):.1f} standard errors from "
        f"zero; raise _MULT_N_PATHS before trusting the equality below"
    )

    # THE LAW.  z_Ito - z_Strat = -corr * h, to Monte-Carlo error.
    z_score = float(((mean + correction) / stderr.clamp_min(1e-300)).abs().max())
    assert z_score <= _K_SIGMA, (
        f"measured Ito-Stratonovich gap {mean.tolist()} is {z_score:.2f} sigma from the "
        f"analytic -1/2 sum_k g_kj dg_ij/dz_k = {(-correction).tolist()} (se {stderr.tolist()})"
    )
    # Structure, not just size: row 2 of sigma is constant, so its correction is exactly 0.
    assert float(mean[1]) == 0.0 and float(stderr[1]) == 0.0

    # h-invariance: the gap is an O(h) drift term, not a scheme difference.  Measured 1.1e-15
    # relative, i.e. ~880x inside the 1e-12 band below.
    mean_fine, _ = gap(_MULT_H / 10.0)
    assert float((mean_fine - mean).abs().max()) < 1e-12 * float(mean.abs().max())


def test_state_independent_g_makes_the_two_conventions_bit_identical() -> None:
    """Measure the blind spot itself, so the multiplicative arm above cannot be dropped.

    Same drift, same Brownian path, same ``dt``, same horizon; the *only* difference between
    the two runs is ``coupling`` (``eta``), i.e. whether ``sigma`` depends on the state:

    * ``eta = 1`` -- ``sigma_12 = eta x_1``.  Ito and Stratonovich are different laws and the
      paths separate by 3.54e-1 over ``t <= 1``, on states of order 1.
    * ``eta = 0`` -- ``sigma`` constant.  Euler-Heun's corrector ``g(y')`` *is* its predictor
      ``g(y_0)``, so ``(g_prod + g_prod)*0.5 == g_prod`` exactly in IEEE-754 and the two
      schemes execute identical arithmetic.  Measured separation: **0.0**, exactly.

    ``eta = 0`` is the noise structure of every other system in this module and of Gate 1's OU,
    so this test is the statement "a convention swap is undetectable on the additive/constant
    fixtures" turned into an assertion.  If a future edit makes the ``eta = 0`` arm non-zero,
    the reason will be a change in the solvers, not a discovery that the old gates were fine.
    """
    ctx = _ctx()
    z0 = _z0(((0.6, -0.4), (-0.5, 0.3), (0.2, 0.5), (-0.1, -0.6)))
    ts = _grid(1.0, 20)
    dt = 2e-3  # finer than _DT: 500 steps of the cubic drift, well inside EM's stable region

    def separation(coupling: float) -> float:
        bm = _bm(ctx, z0.shape[0], 2, ts, "gate2-ito-strat-traj", dt)
        ito = SDESolver(method="euler", dt=dt).integrate(
            DoubleWellMultiplicative(coupling=coupling), z0, ts, bm=bm
        )
        strat = SDESolver(method="euler_heun", dt=dt).integrate(
            _StratonovichDoubleWell(coupling=coupling), z0, ts, bm=bm
        )
        return _max_abs(ito, strat)

    state_dependent = separation(1.0)
    constant = separation(0.0)

    assert state_dependent > 1e-2, (
        f"multiplicative noise no longer separates the conventions ({state_dependent:.3e}); "
        "the arm above has stopped testing anything"
    )
    assert constant == 0.0, (
        f"constant g no longer makes the two schemes bit-identical ({constant:.3e}); the "
        "blind-spot argument in this section's header needs re-deriving against torchsde"
    )
