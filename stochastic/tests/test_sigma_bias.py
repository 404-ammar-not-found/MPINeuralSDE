"""Pins the EM-NLL sigma-bias facts adjudicated in docs/wave2_sigma_adjudication.md.

Two wave-1 agents measured "the oracle EM sigma" and disagreed by ~2x. The
disagreement was protocol, not arithmetic, and the load-bearing facts are:

1. With the drift frozen at the truth and ``g = m * g_true``, the EM pseudo-NLL
   is minimised at the CLOSED FORM ``m*^2 = mean_{k,d}[ R^2 / (g^2 dt) ]``,
   ``R = z_{k+1} - z_k - f(z_k) dt``.  (Everything both agents reported is some
   aggregate of this; both quote SIGMA units, not sigma-squared.)
2. ``m*`` is a property of (initial condition, horizon, obs dt), NOT of the
   estimator alone.  On Lotka-Volterra at obs dt=0.1 it ranges from exactly 1 at
   the interior equilibrium to >20x the medium-orbit value on the OOS corner IC
   ``cfg.test_ic_oos[-1] = (15, 20)``.  Quoting a single "+52% at dt=0.1"
   without the orbit is under-specified.
3. The excess collapses as dt shrinks (it is drift-curvature, O(dt^3) in
   sigma^2), so ``m*`` is monotone decreasing in dt on every orbit.

Everything here is deterministic: the state distribution is the noiseless LV
orbit and the one-step error is an exact tight-tolerance flow solve, so there is
no Monte-Carlo noise and no seed dependence.  Fast (< 2 s).
"""
from __future__ import annotations

import os

os.environ.setdefault("MPINODE_DEVICE", "cpu")

import pytest
import torch

from mpinode_core.systems import LotkaVolterra
from mpinode_sde.integrate import integrate_ode
from mpinode_sde.losses import em_nll_loss

SIGMA = 0.05
_ZERO = torch.zeros(())


@pytest.fixture(scope="module")
def lv():
    return LotkaVolterra().double()


def _orbit(lv, ic, dt, horizon=30.0):
    """Noiseless LV orbit states on the observation grid (T, d), float64."""
    ts = torch.arange(0.0, horizon + dt, dt, dtype=torch.float64)
    z0 = torch.tensor([ic], dtype=torch.float64)
    with torch.no_grad():
        return integrate_ode(lv, z0, ts, rtol=1e-12, atol=1e-12)[:, 0]


def _oracle_m(lv, ic, dt, horizon=30.0):
    """Oracle EM sigma multiplier on the orbit through ``ic``.

    m*^2 = mean[ E[R^2 | z] / (g^2 dt) ] with the drift frozen at the truth.
    E[R^2|z] = e_det(z)^2 + g^2 dt + O(dt) Ito, and the deterministic one-step
    flow error e_det dominates by >98% on LV at these dt (see the wave-2 doc),
    so this closed form is used instead of a Monte-Carlo rollout: same number,
    zero variance.
    """
    z = _orbit(lv, ic, dt, horizon)[:-1]
    f = lv(_ZERO, z)
    step = torch.tensor([0.0, dt], dtype=torch.float64)
    with torch.no_grad():
        e_det = integrate_ode(lv, z, step, rtol=1e-12, atol=1e-12)[-1] - z - f * dt
    return float(torch.sqrt((1.0 + e_det ** 2 / ((SIGMA * z.abs()) ** 2 * dt)).mean()))


class _ScaledField:
    """True drift, diffusion scaled by ``m`` off the true ``g = sigma|z|``."""

    def __init__(self, lv, m):
        self.lv, self.m = lv, m

    def f(self, t, z):
        return self.lv(_ZERO, z)

    def g(self, t, z):
        return self.m * SIGMA * z.abs()


def test_scalar_multiplier_minimiser_is_the_closed_form(lv):
    """argmin_m em_nll_loss(f=f_true, g=m*g_true) == sqrt(mean R^2/(g^2 dt))."""
    dt = 0.05
    ts = torch.arange(0.0, 3.0 + dt, dt, dtype=torch.float64)
    z0 = torch.tensor([[2.0, 1.0], [4.0, 3.0]], dtype=torch.float64)
    with torch.no_grad():
        traj = integrate_ode(lv, z0, ts, rtol=1e-12, atol=1e-12)
    gen = torch.Generator().manual_seed(0)
    traj = traj + 0.02 * torch.randn(traj.shape, generator=gen, dtype=torch.float64)

    z = traj[:-1]
    R = traj[1:] - z - lv(_ZERO, z) * dt
    m_star = float(torch.sqrt((R ** 2 / ((SIGMA * z.abs()) ** 2 * dt)).mean()))

    m = torch.tensor(m_star, dtype=torch.float64, requires_grad=True)

    class _Grad(_ScaledField):
        def g(self, t, zz):
            return m * SIGMA * zz.abs()

    em_nll_loss(_Grad(lv, None), traj, ts).backward()
    assert abs(float(m.grad)) < 1e-5          # stationary at the closed form

    at_star = float(em_nll_loss(_ScaledField(lv, m_star), traj, ts))
    for scale in (0.9, 0.99, 1.01, 1.1):      # and it is a minimum, not a saddle
        assert float(em_nll_loss(_ScaledField(lv, m_star * scale), traj, ts)) > at_star


def test_oracle_sigma_bias_is_ic_dependent_not_a_constant(lv):
    """The +52%-at-dt=0.1 constant is a medium-orbit number, not universal.

    Adjudicates wave1_identifiability (m ~ 1.4-1.5, IC (5,2)) against
    wave1_redteam (m ~ 2.8-3.0, ICs drawn uniform on the training support):
    both are right for their own orbit.
    """
    dt = 0.1
    m_equil = _oracle_m(lv, (3.0, 1.5), dt)     # interior equilibrium: no curvature
    m_medium = _oracle_m(lv, (5.0, 2.0), dt)    # the repo's "medium LV orbit"
    m_corner = _oracle_m(lv, (15.0, 20.0), dt)  # cfg.test_ic_oos[-1]

    assert m_equil == pytest.approx(1.0, abs=1e-6)
    assert m_medium == pytest.approx(1.366, rel=0.02)
    assert m_corner > 20.0 * m_medium           # measured ratio ~59x


@pytest.mark.parametrize("ic", [(5.0, 2.0), (1.0, 1.0), (10.0, 10.0)])
def test_oracle_sigma_bias_shrinks_with_dt(lv, ic):
    # short horizon: one orbit is enough for monotonicity and keeps this fast
    ms = [_oracle_m(lv, ic, dt, horizon=8.0) for dt in (0.1, 0.05, 0.025)]
    assert ms[0] > ms[1] > ms[2] > 1.0
