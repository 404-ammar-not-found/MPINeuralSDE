"""Tests for ``mpinode_sde.anchors`` -- physics anchors that constrain g.

Every mathematical assertion the module makes is pinned twice: once
symbolically (SymPy, exact arithmetic) and once numerically (Monte-Carlo or an
exact-flow reference).  The two headline checks the module exists for are

  (a) ``martingale_residual`` is statistically ZERO at the true (f, g)
      -- ``test_zero_at_the_true_model``, and at higher precision in
      ``test_zero_at_the_true_model_high_precision`` (slow);
  (b) it is non-zero and INCREASING when g is wrong and f is right, whereas
      ``losses.physics_residual`` is bit-identically flat
      -- ``test_increasing_in_g_error_while_drift_residual_is_flat``.

All numerics run in float64 on CPU (conftest pins ``MPINODE_DEVICE=cpu``); the
pipeline trains in float32, which is fine because every threshold here is
>= 1e-9 except the exact-degeneracy checks, which are float64 eps-level.
"""
from __future__ import annotations

import math

import pytest
import torch

from mpinode_core.systems import LotkaVolterra
from mpinode_sde.anchors import (
    FOKKER_PLANCK_BLOCKED,
    Observable,
    default_observables,
    fokker_planck_residual,
    gibbs_stationary_residual,
    ito_generator,
    lv_observables,
    martingale_rates,
    martingale_residual,
    martingale_stats,
    square_observables,
)
from mpinode_sde.integrate import integrate_ode, integrate_sde
from mpinode_sde.losses import em_nll_loss, physics_residual
from mpinode_sde.systems import TrueDiagonalSDE

ALPHA, BETA, GAMMA, DELTA = 1.5, 1.0, 3.0, 1.0
SIGMA = 0.05
# L H = sigma^2 (alpha + gamma) / 2 for LV with g = sigma * z  (proved below).
LH_RATE = SIGMA ** 2 * (ALPHA + GAMMA) / 2


class ScaledSDE:
    """True LV SDE with the drift and/or diffusion scaled.

    ``ito=True`` adds the Stratonovich->Ito correction ``0.5 sigma^2 z`` for
    ``g = sigma z``, which is the drift the *Heun* solver actually integrates.
    """

    def __init__(self, base, cf=1.0, cg=1.0, ito=True):
        self.base, self.cf, self.ito = base, cf, ito
        self.cg = torch.as_tensor(cg, dtype=torch.float64)

    def f(self, t, z):
        d = self.base.f(t, z)
        if self.ito:
            d = d + 0.5 * self.base.sigma ** 2 * z
        return self.cf * d

    def g(self, t, z):
        return self.cg * self.base.g(t, z)

    def __call__(self, t, z):
        return self.f(t, z)


@pytest.fixture(scope="module")
def lv():
    return LotkaVolterra(ALPHA, BETA, GAMMA, DELTA).double()


@pytest.fixture(scope="module")
def true_sde(lv):
    return TrueDiagonalSDE(lv, sigma=SIGMA, mode="multiplicative").double()


@pytest.fixture(scope="module")
def paths(true_sde):
    """One shared Heun-generated batch: (ts, traj) with traj (T, B, 2).

    Heun, not Euler: Euler-Maruyama's O(dt) deterministic error is a systematic
    energy injection that swamps the sigma^2 signal (see
    ``test_euler_solver_swamps_the_hamiltonian_signal``).
    """
    B, dt_obs, span, dt_solver = 384, 0.1, 12.0, 0.004
    ts = torch.arange(0.0, span + 0.5 * dt_obs, dt_obs, dtype=torch.float64)
    z0 = torch.tensor([[1.0, 1.0]], dtype=torch.float64).repeat(B, 1)
    traj = integrate_sde(true_sde, z0, ts, dt=dt_solver, solver="heun",
                         generator=torch.Generator().manual_seed(1234))
    assert torch.isfinite(traj).all()
    return ts, traj


# ---------------------------------------------------------------- symbolic
class TestSymbolic:

    def test_trace_reduces_to_hessian_diagonal(self):
        """tr(g g^T Hess phi) == sum_i g_i^2 d_ii phi for DIAGONAL g."""
        sp = pytest.importorskip("sympy")
        x, y = sp.symbols("x y")
        gx, gy = sp.symbols("g_x g_y")
        phi = sp.Function("phi")(x, y)
        G = sp.diag(gx, gy)
        lhs = sp.trace(G * G.T * sp.hessian(phi, (x, y)))
        rhs = gx**2 * sp.diff(phi, x, 2) + gy**2 * sp.diff(phi, y, 2)
        assert sp.simplify(lhs - rhs) == 0

    def test_lv_hamiltonian_generator_identities(self):
        """grad(H).f == 0; Hess(H) == diag(gamma/x^2, alpha/y^2); and with
        g = sigma z the trace term is the CONSTANT sigma^2 (alpha+gamma)/2."""
        sp = pytest.importorskip("sympy")
        x, y = sp.symbols("x y", positive=True)
        a, b, g, d = sp.symbols("alpha beta gamma delta", positive=True)
        sig = sp.symbols("sigma", positive=True)
        f = sp.Matrix([a*x - b*x*y, d*x*y - g*y])
        H = d*x - g*sp.log(x) + b*y - a*sp.log(y)
        gradH = sp.Matrix([sp.diff(H, x), sp.diff(H, y)])
        assert sp.simplify((gradH.T * f)[0]) == 0

        HH = sp.hessian(H, (x, y))
        assert sp.simplify(HH[0, 1]) == 0
        assert sp.simplify(HH[0, 0] - g/x**2) == 0
        assert sp.simplify(HH[1, 1] - a/y**2) == 0

        trace = sp.Rational(1, 2)*((sig*x)**2*HH[0, 0] + (sig*y)**2*HH[1, 1])
        assert sp.simplify(trace - sig**2*(a + g)/2) == 0
        assert sp.diff(sp.simplify(trace), x) == 0        # state-independent

    def test_stratonovich_correction_vanishes_on_orbit_average_for_H(self):
        """Heun reads noise as Stratonovich => Ito drift f + sigma^2 z / 2.
        grad(H).(sigma^2 z/2) is non-zero pointwise but vanishes at LV's orbit
        time-averages <x> = gamma/delta, <y> = alpha/beta -- so H is immune to
        the Ito/Stratonovich ambiguity while log x / log y are not."""
        sp = pytest.importorskip("sympy")
        x, y = sp.symbols("x y", positive=True)
        a, b, g, d = sp.symbols("alpha beta gamma delta", positive=True)
        sig = sp.symbols("sigma", positive=True)
        H = d*x - g*sp.log(x) + b*y - a*sp.log(y)
        corr = sp.Matrix([sig**2*x/2, sig**2*y/2])
        gradH = sp.Matrix([sp.diff(H, x), sp.diff(H, y)])
        extra = sp.expand((gradH.T * corr)[0])
        assert sp.simplify(extra) != 0                              # pointwise
        assert sp.simplify(extra.subs({x: g/d, y: a/b})) == 0       # orbit mean
        # log x picks up exactly sigma^2 / 2, everywhere.
        gl = sp.Matrix([1/x, 0])
        assert sp.simplify((gl.T * corr)[0] - sig**2/2) == 0

    def test_martingale_is_the_weak_form_of_fokker_planck(self):
        """phi L*p - p L phi == div J exactly, so int phi (L*p) = int (L phi) p
        under decay BCs.  This is WHY (ii) needs no density: the derivatives
        move off the unknown p onto the known phi."""
        sp = pytest.importorskip("sympy")
        x, y = sp.symbols("x y")
        p = sp.Function("p")(x, y)
        phi = sp.Function("phi")(x, y)
        fx, fy = sp.Function("f_x")(x, y), sp.Function("f_y")(x, y)
        gx, gy = sp.Function("g_x")(x, y), sp.Function("g_y")(x, y)
        half = sp.Rational(1, 2)
        Lphi = (fx*sp.diff(phi, x) + fy*sp.diff(phi, y)
                + half*(gx**2*sp.diff(phi, x, 2) + gy**2*sp.diff(phi, y, 2)))
        Lstar = (-sp.diff(fx*p, x) - sp.diff(fy*p, y)
                 + half*(sp.diff(gx**2*p, x, 2) + sp.diff(gy**2*p, y, 2)))
        Jx = -fx*p*phi + half*(sp.diff(gx**2*p, x)*phi - gx**2*p*sp.diff(phi, x))
        Jy = -fy*p*phi + half*(sp.diff(gy**2*p, y)*phi - gy**2*p*sp.diff(phi, y))
        div = sp.diff(Jx, x) + sp.diff(Jy, y)
        assert sp.simplify(sp.expand(phi*Lstar - p*Lphi - div)) == 0

    def test_gibbs_drift_form_annihilates_the_adjoint(self):
        """f_i = 0.5 d_i(g_i^2) - 0.5 g_i^2 d_i V  =>  L* exp(-V) == 0."""
        sp = pytest.importorskip("sympy")
        x, y = sp.symbols("x y")
        V = sp.Function("V")(x, y)
        gx, gy = sp.Function("g_x")(x, y), sp.Function("g_y")(x, y)
        half = sp.Rational(1, 2)
        pg = sp.exp(-V)
        fx = half*sp.diff(gx**2, x) - half*gx**2*sp.diff(V, x)
        fy = half*sp.diff(gy**2, y) - half*gy**2*sp.diff(V, y)
        Lstar = (-sp.diff(fx*pg, x) - sp.diff(fy*pg, y)
                 + half*(sp.diff(gx**2*pg, x, 2) + sp.diff(gy**2*pg, y, 2)))
        assert sp.simplify(sp.expand(Lstar)) == 0

    def test_quadrature_bias_orders(self):
        """Exact on geometric Brownian motion, where E[z_t^n] is closed form:
        left-rectangle bias == -D^2/2 * L h, trapezoid == +D^3/12 * L^2 h."""
        sp = pytest.importorskip("sympy")
        x, s, D = sp.symbols("x s Delta", positive=True)
        mu, sig = sp.symbols("mu sigma", positive=True)
        lam = 2*mu + sig**2                      # E[z_t^2] = z0^2 e^{lam t}
        h0 = x**2

        def Eh(tau):
            return h0*sp.exp(lam*tau)

        exact = sp.integrate(Eh(s), (s, 0, D))
        left = sp.series(sp.simplify(D*Eh(0) - exact), D, 0, 4).removeO()
        trap = sp.series(sp.simplify(D/2*(Eh(0) + Eh(D)) - exact),
                         D, 0, 5).removeO()
        assert sp.simplify(left.coeff(D, 2) + lam*h0/2) == 0     # -D^2/2 L h
        assert sp.simplify(trap.coeff(D, 2)) == 0                # no D^2 term
        assert sp.simplify(trap.coeff(D, 3) - lam**2*h0/12) == 0  # +D^3/12 L^2h


# ------------------------------------------------------------- observables
class TestObservables:

    def test_analytic_derivatives_match_autograd(self, lv):
        """The closed-form grad / diagonal Hessian of every shipped observable
        equals autograd's, to float64 precision."""
        z = torch.rand(64, 2, dtype=torch.float64) * 4 + 0.15
        for obs in lv_observables(lv) + square_observables(2):
            val, grad, hess = obs.derivs(z)
            bare = Observable(obs.name, obs.phi)          # forces autograd
            aval, agrad, ahess = bare.derivs(z)
            assert torch.allclose(val, aval, atol=1e-12), obs.name
            assert torch.allclose(grad, agrad, atol=1e-9), obs.name
            assert torch.allclose(hess, ahess, atol=1e-7), obs.name

    def test_H_observable_matches_the_system_hamiltonian(self, lv):
        z = torch.rand(32, 2, dtype=torch.float64) * 4 + 0.1
        assert torch.allclose(lv_observables(lv)[0].phi(z), lv.hamiltonian(z),
                              atol=1e-14)

    def test_generator_of_H_is_constant_under_multiplicative_noise(
            self, lv, true_sde):
        """L H == sigma^2 (alpha + gamma) / 2 everywhere -- the closed form that
        makes the H anchor an exactly quadrature-free sigma estimator."""
        z = torch.rand(256, 2, dtype=torch.float64) * 6 + 0.05
        lh = ito_generator(lv_observables(lv)[0], true_sde, z)
        assert torch.allclose(lh, torch.full_like(lh, LH_RATE), atol=1e-14)

    def test_hamiltonian_alone_has_an_exact_blind_spot_family(self, lv,
                                                              true_sde):
        """Every (c_x, c_y) with gamma c_x^2 + alpha c_y^2 = gamma + alpha gives
        a BIT-IDENTICAL L H.  One observable cannot identify a d=2 diffusion."""
        obs_H = lv_observables(lv)[0]
        z = torch.rand(256, 2, dtype=torch.float64) * 6 + 0.05
        ref = ito_generator(obs_H, ScaledSDE(true_sde, cg=[1.0, 1.0]), z)
        for cx in (0.6, 0.8, 1.2):
            cy = math.sqrt((GAMMA + ALPHA - GAMMA*cx**2) / ALPHA)
            got = ito_generator(obs_H, ScaledSDE(true_sde, cg=[cx, cy]), z)
            assert (got - ref).abs().max() < 1e-15, (cx, cy)
        # ... and the full set does separate them.
        full = default_observables(lv)
        ref_all = torch.stack([ito_generator(o, ScaledSDE(true_sde, cg=[1., 1.]),
                                             z) for o in full])
        got_all = torch.stack([ito_generator(o, ScaledSDE(true_sde,
                                                          cg=[1.2, 0.34641]), z)
                               for o in full])
        assert (got_all - ref_all).abs().max() > 1e-3

    def test_default_observables_falls_back_to_squares(self):
        from mpinode_core.systems import Lorenz63
        names = [o.name for o in default_observables(Lorenz63().double())]
        assert names == ["z0^2", "z1^2", "z2^2"]


# -------------------------------------------------- (a) zero at the truth
class TestZeroAtTruth:

    def test_zero_at_the_true_model(self, lv, true_sde, paths):
        """(a) At the true (f, g) every observable's rate is within ~3 MC
        standard errors of zero.  B=384, span=12, dt_obs=0.1."""
        ts, traj = paths
        names, mu, se = martingale_stats(ScaledSDE(true_sde), lv, traj, ts)
        for n, m, s in zip(names, mu.tolist(), se.tolist()):
            assert abs(m) < 3.5 * s, f"{n}: mean={m:.3e} se={s:.3e}"
        # ... and the H rate is small against the signal it must resolve.
        assert abs(mu[0]) < 0.25 * LH_RATE

    def test_loss_at_truth_is_near_its_monte_carlo_floor(self, lv, true_sde,
                                                         paths):
        """The residual cannot be below Var/B; check it is not far above it
        either (i.e. what is left is noise, not bias)."""
        ts, traj = paths
        fld = ScaledSDE(true_sde)
        loss = float(martingale_residual(fld, lv, traj, ts))
        rates = martingale_rates(fld, traj, ts, default_observables(lv))
        w = 1.0 / rates.var(-1, unbiased=True)
        floor = float((w * rates.var(-1, unbiased=True) / rates.shape[-1]).sum()
                      / w.sum())
        assert 0.0 < loss < 25.0 * floor, (loss, floor)

    def test_no_observation_dt_bias_for_the_hamiltonian(self, lv, true_sde,
                                                        paths):
        """With the LV drift and multiplicative noise, ``L H = sigma^2
        (alpha+gamma)/2`` is state-INDEPENDENT, so the quadrature is exact and
        the H rate is bit-identical at dt_obs = 0.1 and 0.2.  This is the
        property the EM pseudo-NLL lacks (its sigma moves +142% -> +4% over the
        same refinement on this batch).  With the Stratonovich->Ito corrected
        drift ``L H`` picks up ``sigma^2(delta x + beta y - gamma - alpha)/2``
        and is only *approximately* dt-free: still < 0.02% of the signal."""
        ts, traj = paths
        H = lv_observables(lv)[:1]

        def rate(fld, k):
            return float(martingale_rates(fld, traj[::k], ts[::k], H).mean())

        # exact up to float64 summation order (differ in the last 2 bits)
        assert rate(true_sde, 2) == pytest.approx(rate(true_sde, 1), rel=1e-13)
        ito = ScaledSDE(true_sde)
        assert abs(rate(ito, 2) - rate(ito, 1)) < 2e-4 * LH_RATE

    @pytest.mark.slow
    def test_zero_at_the_true_model_high_precision(self, lv, true_sde):
        """Same as (a) but B=2048, span=20 -- tightens the standard error ~3x
        so a bias of ~10% of the sigma^2 signal would be caught."""
        B = 2048
        ts = torch.arange(0.0, 20.0001, 0.1, dtype=torch.float64)
        z0 = torch.tensor([[1.0, 1.0]], dtype=torch.float64).repeat(B, 1)
        traj = integrate_sde(true_sde, z0, ts, dt=0.0025, solver="heun",
                             generator=torch.Generator().manual_seed(1234))
        names, mu, se = martingale_stats(ScaledSDE(true_sde), lv, traj, ts)
        for n, m, s in zip(names, mu.tolist(), se.tolist()):
            assert abs(m) < 3.0 * s, f"{n}: mean={m:.3e} se={s:.3e}"
        assert abs(float(mu[0])) < 0.2 * LH_RATE       # H rate vs its signal


# --------------------------------------------- (b) sensitivity to g error
class TestSensitiveToDiffusion:

    def test_increasing_in_g_error_while_drift_residual_is_flat(
            self, lv, true_sde, paths):
        """(b) The whole point.  With f_theta correct and g_theta = c * g_true,
        the martingale loss grows with |c - 1| while ``losses.physics_residual``
        is BIT-IDENTICAL for every c."""
        ts, traj = paths
        H = lv_observables(lv)[:1]
        mart, drift = [], []
        for c in (1.0, 1.5, 2.0, 3.0):
            fld = ScaledSDE(true_sde, cg=c)
            mart.append(float(martingale_residual(fld, lv, traj, ts,
                                                  observables=H)))
            drift.append(float(physics_residual(
                fld, lv, traj, traj, n_sample=128,
                generator=torch.Generator().manual_seed(7))))
        assert mart[0] < mart[1] < mart[2] < mart[3], mart
        assert mart[3] > 100 * mart[0], mart
        assert len(set(drift)) == 1, drift        # exactly flat in g

    def test_matches_the_closed_form_quadratic_in_c(self, lv, true_sde, paths):
        """H-only rate == LH_RATE * (1 - c^2) in closed form; check the measured
        rate tracks it to within the Monte-Carlo error for large c."""
        ts, traj = paths
        H = lv_observables(lv)[:1]
        for c in (2.0, 3.0):
            r = float(martingale_rates(ScaledSDE(true_sde, cg=c), traj, ts,
                                       H).mean())
            assert math.isclose(r, LH_RATE * (1 - c**2), rel_tol=0.15), (c, r)

    def test_gradient_reaches_the_diffusion_head(self, lv):
        """Gradient-level proof: d(martingale)/d(diffusion params) != 0, while
        d(physics_residual)/d(diffusion params) does not exist at all."""
        from mpinode_core.config import Config
        from mpinode_sde.fields import make_sde_field
        cfg = Config()
        cfg.hidden, cfg.layers, cfg.sde_hidden = 16, 2, 8
        field = make_sde_field(2, cfg,
                               generator=torch.Generator().manual_seed(0))
        field = field.double()
        ts = torch.arange(0.0, 2.01, 0.1, dtype=torch.float64)
        traj = torch.rand(len(ts), 8, 2, dtype=torch.float64) * 2 + 0.3
        dp = list(field.diffusion.parameters())

        loss = martingale_residual(field, lv, traj, ts)
        gm = torch.autograd.grad(loss, dp, allow_unused=True)
        assert all(g is not None for g in gm)
        assert sum(float(g.abs().sum()) for g in gm) > 0

        pr = physics_residual(field, lv, traj, traj, n_sample=16,
                              generator=torch.Generator().manual_seed(0))
        gp = torch.autograd.grad(pr, dp, allow_unused=True)
        assert all(g is None for g in gp), "drift residual must not see g"

    def test_inverse_variance_weighting_separates_the_blind_spot_family(
            self, lv, true_sde, paths):
        """Both weightings must rank the truth above a member of H's blind-spot
        family, but the default inverse-variance one must do so by a far wider
        margin: unweighted is dominated by the noisiest observable (x^2), and on
        the larger B=2048/span=20 batch that inverts the ranking outright."""
        ts, traj = paths
        cx = 0.8
        blind = ScaledSDE(true_sde,
                          cg=[cx, math.sqrt((GAMMA + ALPHA - GAMMA*cx**2)
                                            / ALPHA)])
        good_f = ScaledSDE(true_sde)

        def margin(**kw):
            g = float(martingale_residual(good_f, lv, traj, ts, **kw))
            b = float(martingale_residual(blind, lv, traj, ts, **kw))
            assert g < b, (g, b, kw)
            return b / g

        assert margin() > 4.0 * margin(weights=None)
        # H alone: bit-identical, so it cannot rank them at all.
        H = lv_observables(lv)[:1]
        assert float(martingale_residual(good_f, lv, traj, ts, observables=H)) \
            == pytest.approx(float(martingale_residual(blind, lv, traj, ts,
                                                       observables=H)),
                             rel=1e-9)

    @pytest.mark.slow
    def test_sigma_recovery_is_dt_unbiased_unlike_em_nll(self, lv, true_sde,
                                                         paths):
        """The reason to want this anchor.  Minimising over a scalar multiplier
        c on g at the repo's observation dt = 0.1: the H martingale residual is
        minimised at c ~ 1, the Euler-Maruyama pseudo-NLL at c >> 1 (its known
        O(dt_obs) sigma bias).  Reference run: martingale c = 0.95, em_nll
        c = 2.42 (+142%); a scalar fit gives -3.5% / +6.3% vs +142%."""
        ts, traj = paths
        H = lv_observables(lv)[:1]
        grid = torch.linspace(0.5, 3.0, 51, dtype=torch.float64)
        mart, nll = [], []
        for c in grid.tolist():
            fld = ScaledSDE(true_sde, cg=c)
            mart.append(float(martingale_residual(fld, lv, traj, ts,
                                                  observables=H)))
            nll.append(float(em_nll_loss(fld, traj, ts)))
        c_mart = float(grid[int(torch.tensor(mart).argmin())])
        c_nll = float(grid[int(torch.tensor(nll).argmin())])
        assert 0.8 < c_mart < 1.2, c_mart
        assert c_nll > 1.5, c_nll


# ------------------------------------------------ discretisation / solver
class TestDiscretisation:

    def test_trapezoid_converges_one_order_faster_than_left_rectangle(self, lv):
        """On the exact (sigma=0) flow the residual IS the quadrature error.  In
        RATE units: left-rectangle O(dt_obs), trapezoid O(dt_obs^2)."""
        x2 = lv_observables(lv)[3]
        z0 = torch.tensor([[1.0, 1.0]], dtype=torch.float64)
        errs = {}
        for dto in (0.2, 0.1, 0.05):
            ts = torch.arange(0.0, 8.0 + 0.5 * dto, dto, dtype=torch.float64)
            tr = integrate_ode(lv, z0, ts, rtol=1e-12, atol=1e-12)
            val, grad, _ = x2.derivs(tr)
            lphi = (grad * lv(0.0, tr)).sum(-1)
            span = float(ts[-1] - ts[0])
            errs[dto] = (
                abs(float(((val[-1] - val[0] - (lphi[:-1] * dto).sum(0))
                           / span)[0])),
                abs(float(((val[-1] - val[0]
                            - torch.trapezoid(lphi, x=ts, dim=0)) / span)[0])),
            )
        for a, b in ((0.2, 0.1), (0.1, 0.05)):
            assert 1.7 < errs[a][0] / errs[b][0] < 2.4      # O(dt)
            assert 3.2 < errs[a][1] / errs[b][1] < 5.5      # O(dt^2)
        assert errs[0.1][1] < 0.1 * errs[0.1][0]

    def test_euler_solver_swamps_the_hamiltonian_signal(self, lv):
        """Euler-Maruyama's O(dt) error is a systematic ENERGY INJECTION on a
        conservative system.  At sigma=0 the whole H rate is solver error: euler
        produces many times LV's real sigma^2 signal, heun a tiny fraction.
        Data for this anchor must not be generated with cfg.sde_solver='euler'.
        """
        det = TrueDiagonalSDE(lv, sigma=0.0, mode="multiplicative").double()
        ts = torch.arange(0.0, 10.0001, 0.1, dtype=torch.float64)
        z0 = torch.tensor([[1.0, 1.0]], dtype=torch.float64)
        H = lv_observables(lv)[:1]
        rate = {}
        for solver in ("euler", "heun"):
            tr = integrate_sde(det, z0, ts, dt=0.01, solver=solver,
                               generator=torch.Generator().manual_seed(0))
            rate[solver] = abs(float(martingale_rates(det, tr, ts, H).mean()))
        assert rate["euler"] > 5.0 * LH_RATE, rate
        assert rate["heun"] < 0.01 * LH_RATE, rate

    @pytest.mark.slow
    def test_euler_energy_injection_is_first_order_in_dt(self, lv):
        """Halving dt_solver halves euler's spurious H rate (O(dt)) and quarters
        heun's (O(dt^2))."""
        det = TrueDiagonalSDE(lv, sigma=0.0, mode="multiplicative").double()
        ts = torch.arange(0.0, 10.0001, 0.1, dtype=torch.float64)
        z0 = torch.tensor([[1.0, 1.0]], dtype=torch.float64)
        H = lv_observables(lv)[:1]
        for solver, lo, hi in (("euler", 1.8, 2.6), ("heun", 3.2, 6.0)):
            r = []
            for dt in (0.01, 0.005, 0.0025):
                tr = integrate_sde(det, z0, ts, dt=dt, solver=solver,
                                   generator=torch.Generator().manual_seed(0))
                r.append(abs(float(martingale_rates(det, tr, ts, H).mean())))
            assert lo < r[0] / r[1] < hi, (solver, r)
            assert lo < r[1] / r[2] < hi, (solver, r)


# ----------------------------------------------------- (iii) and (iv)
class TestOtherAnchors:

    def test_fokker_planck_is_blocked(self):
        with pytest.raises(NotImplementedError) as e:
            fokker_planck_residual()
        msg = str(e.value)
        assert msg == FOKKER_PLANCK_BLOCKED
        for key in ("BLOCKED", "density estimator", "SELF-CONSISTENCY",
                    "martingale_residual"):
            assert key in msg

    def test_gibbs_residual_zero_for_ou_and_positive_off_it(self):
        """OU: dz = -a z dt + sigma dW has p_inf ~ exp(-V), V = a|z|^2/sigma^2,
        which is the reversible/Gibbs case the anchor assumes."""
        a, sig = 1.3, 0.4

        class OU(torch.nn.Module):
            def __init__(self, cg=1.0):
                super().__init__()
                self.scale = torch.nn.Parameter(
                    torch.tensor(cg, dtype=torch.float64))

            def f(self, t, z):
                return -a * z

            def g(self, t, z):
                return self.scale * torch.full_like(z, sig)

        def grad_V(z):
            return 2.0 * a / sig ** 2 * z

        states = torch.randn(128, 2, dtype=torch.float64)
        assert float(gibbs_stationary_residual(OU(1.0), grad_V,
                                              states).detach()) < 1e-24
        prev = 0.0
        for cg in (1.1, 1.5, 2.0):
            r = float(gibbs_stationary_residual(OU(cg), grad_V,
                                                states).detach())
            assert r > prev
            prev = r
        # differentiable w.r.t. the diffusion parameter
        m = OU(1.4)
        g, = torch.autograd.grad(gibbs_stationary_residual(m, grad_V, states),
                                 [m.scale])
        assert float(g.abs()) > 0

    def test_gibbs_residual_rejects_lotka_volterra(self, lv, true_sde):
        """Sanity for the documented inapplicability: LV is circulatory, not
        reversible, so no V makes the residual vanish -- in particular the
        obvious candidate V = H does not."""
        states = torch.rand(128, 2, dtype=torch.float64) * 3 + 0.2
        hgrad = lv_observables(lv)[0].grad
        assert float(gibbs_stationary_residual(true_sde, hgrad,
                                               states).detach()) > 1e-2


# ------------------------------------------------------------- plumbing
class TestPlumbing:

    def test_shapes_dtypes_and_single_path(self, lv, true_sde):
        ts = torch.arange(0.0, 1.01, 0.1, dtype=torch.float64)
        obs = default_observables(lv)
        multi = torch.rand(len(ts), 5, 2, dtype=torch.float64) + 0.5
        assert martingale_rates(true_sde, multi, ts, obs).shape == (5, 5)
        single = multi[:, 0]                             # (T, d) -> B = 1
        assert martingale_rates(true_sde, single, ts, obs).shape == (5, 1)
        loss = martingale_residual(true_sde, lv, single, ts)
        assert loss.ndim == 0 and torch.isfinite(loss)

        f32 = LotkaVolterra(ALPHA, BETA, GAMMA, DELTA)
        s32 = TrueDiagonalSDE(f32, sigma=SIGMA, mode="multiplicative")
        l32 = martingale_residual(s32, f32, multi.float(), ts.float())
        assert l32.dtype == torch.float32 and torch.isfinite(l32)

    def test_weights_forms_agree_and_reject_junk(self, lv, true_sde, paths):
        ts, traj = paths
        obs = default_observables(lv)
        fld = ScaledSDE(true_sde, cg=1.4)
        mu = martingale_rates(fld, traj, ts, obs).mean(-1)
        assert float(martingale_residual(fld, lv, traj, ts, weights=None)) \
            == pytest.approx(float((mu * mu).mean()), rel=1e-12)
        w = torch.ones(len(obs), dtype=torch.float64)
        assert float(martingale_residual(fld, lv, traj, ts, weights=w)) \
            == pytest.approx(float((mu * mu).mean()), rel=1e-12)
        with pytest.raises(ValueError):
            martingale_residual(fld, lv, traj, ts, weights="nope")

    def test_deterministic(self, lv, true_sde, paths):
        ts, traj = paths
        a = float(martingale_residual(ScaledSDE(true_sde, cg=1.3), lv, traj, ts))
        b = float(martingale_residual(ScaledSDE(true_sde, cg=1.3), lv, traj, ts))
        assert a == b
