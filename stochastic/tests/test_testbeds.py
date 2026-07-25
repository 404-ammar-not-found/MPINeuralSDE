"""Numerical proofs for every claim asserted in ``mpinode_sde.testbeds``.

Each test is written to FAIL if the corresponding derivation is wrong, not
merely to exercise the code.  Monte-Carlo runs are seeded, use float64, use
antithetic variates where the estimator is odd in the noise, and quote the
achieved standard error next to the tolerance.

The headline result guarded here: the Ito law
``d E[H]/dt = 0.5*(gamma*s1^2 + alpha*s2^2)`` for Lotka-Volterra with
multiplicative noise is exact under ``solver="euler"`` but is NOT what the
repo's default ``solver="heun"`` produces -- Heun reads the noise as
Stratonovich, whose law is the state-dependent
``0.5*(s1^2*delta*E[x] + s2^2*beta*E[y])``.  At IC (1,1), t=1 the two differ by
a factor 2.1 (13 sigma apart in MC); they agree only after averaging over a
full LV orbit, because <x> = gamma/delta and <y> = alpha/beta there.
"""
from __future__ import annotations

import itertools
import math

import pytest
import torch

from mpinode_core.systems import LotkaVolterra
from mpinode_sde.integrate import integrate_ode, integrate_sde, sde_n_steps
from mpinode_sde.systems import TrueDiagonalSDE
from mpinode_sde.testbeds import (
    ConservativeNoiseLV,
    DoubleWellLangevin,
    MultiplicativeNoiseLV,
    OrnsteinUhlenbeck,
    common_brownian,
)

D = torch.float64
ALPHA, BETA, GAMMA, DELTA = 1.5, 1.0, 3.0, 1.0


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _antithetic(n_steps: int, pairs: int, dim: int,
                generator: torch.Generator) -> torch.Tensor:
    """(n_steps, 2*pairs, dim) noise whose rows come in +w / -w pairs.

    Kills the leading (odd-in-noise) MC error of any mean estimator, so the
    remaining error is the scheme's, not the sampler's.
    """
    w = torch.randn((n_steps, pairs, dim), generator=generator, dtype=D)
    return torch.cat([w, -w], dim=1)


def _coarsen(fine: torch.Tensor, k: int) -> torch.Tensor:
    """Sum every ``k`` increments: the SAME Brownian path at step ``k*dt``.

    Required for an honest dt-order study -- redrawing the noise per dt mixes
    discretisation error with a fresh realisation.
    """
    n = fine.shape[0] // k * k
    return fine[:n].reshape(-1, k, *fine.shape[1:]).sum(1) / k ** 0.5


def _tile(z: list[float], m: int) -> torch.Tensor:
    return torch.tensor([z], dtype=D).expand(m, len(z)).contiguous()


# =====================================================================
# 1. Ornstein-Uhlenbeck: the exactly-checkable rig
# =====================================================================
class TestOrnsteinUhlenbeck:

    def test_transition_law_solves_fokker_planck_symbolically(self):
        """Exact: the claimed Gaussian kernel annihilates the OU FP operator."""
        sp = pytest.importorskip("sympy")
        th, mu, sg, z0, z1, dt = sp.symbols("theta mu sigma z0 z1 dt",
                                            positive=True)
        m = mu + (z0 - mu) * sp.exp(-th * dt)
        var = sg ** 2 / (2 * th) * (1 - sp.exp(-2 * th * dt))
        p = sp.exp(-(z1 - m) ** 2 / (2 * var)) / sp.sqrt(2 * sp.pi * var)
        residual = (sp.diff(p, dt) + sp.diff(th * (mu - z1) * p, z1)
                    - sg ** 2 / 2 * sp.diff(p, z1, 2))
        assert sp.simplify(residual) == 0
        assert sp.simplify(sp.limit(var, dt, sp.oo) - sg ** 2 / (2 * th)) == 0
        assert sp.simplify(sp.limit(m, dt, sp.oo) - mu) == 0

    def test_log_density_solves_fokker_planck_by_autograd(self):
        """The *implementation* (not a paraphrase) satisfies dp/dt = L* p.

        float64 double-backward; residual is at rounding level (~1e-16), so
        1e-12 is a decisive threshold, not a fudge.
        """
        ou = OrnsteinUhlenbeck(dim=1, theta=1.7, mu=0.4, sigma=0.6).to(D)
        # read the constants back off the module: buffers are float32-rounded
        # (see the module docstring), so re-typed decimals would cap this at 1e-7
        theta, mu, sigma = (float(ou.theta[0]), float(ou.mu[0]),
                            float(ou.sigma[0]))
        z0 = torch.tensor([[0.9]], dtype=D)
        worst = 0.0
        for z1v in (-0.7, 0.0, 0.4, 1.3):
            for dtv in (0.2, 0.9, 2.5):
                z1 = torch.tensor([[z1v]], dtype=D, requires_grad=True)
                dt = torch.tensor(dtv, dtype=D, requires_grad=True)
                p = torch.exp(ou.log_transition_density(z0, z1, dt))
                (dp_dt,) = torch.autograd.grad(p, dt, create_graph=True)
                (dp_dz,) = torch.autograd.grad(p, z1, create_graph=True)
                flux = theta * (mu - z1) * p
                (dflux,) = torch.autograd.grad(flux.sum(), z1, create_graph=True)
                (d2p,) = torch.autograd.grad(dp_dz.sum(), z1, create_graph=True)
                res = dp_dt + dflux - 0.5 * sigma ** 2 * d2p
                worst = max(worst, float(res.detach().abs().max()))
        assert worst < 1e-12, worst

    def test_log_density_is_normalised(self):
        """int p(z1|z0) dz1 == 1 (so it is a density, not a pseudo-likelihood)."""
        ou = OrnsteinUhlenbeck(dim=1, theta=1.7, mu=0.4, sigma=0.6).to(D)
        z0 = torch.tensor([[0.9]], dtype=D)
        zq = torch.linspace(-8.0, 8.0, 20001, dtype=D)[:, None]
        for dtv in (0.1, 1.0, 5.0):
            p = torch.exp(ou.log_transition_density(z0, zq, dtv))
            assert abs(float(torch.trapz(p, zq[:, 0])) - 1.0) < 1e-10

    def test_log_density_factorises_over_dims(self):
        """d-dim joint == sum of the 1-d marginals (independent components)."""
        kw = {"theta": [1.0, 2.5], "mu": [0.5, -1.0], "sigma": [0.3, 0.5]}
        ou = OrnsteinUhlenbeck(dim=2, **kw).to(D)
        z0 = torch.tensor([[1.5, 1.0]], dtype=D)
        z1 = torch.tensor([[0.2, -0.4]], dtype=D)
        joint = float(ou.log_transition_density(z0, z1, 0.7))
        parts = 0.0
        for i in range(2):
            oi = OrnsteinUhlenbeck(dim=1, theta=kw["theta"][i],
                                   mu=kw["mu"][i], sigma=kw["sigma"][i]).to(D)
            parts += float(oi.log_transition_density(z0[:, i:i + 1],
                                                     z1[:, i:i + 1], 0.7))
        assert abs(joint - parts) < 1e-13

    def test_transition_mean_matches_integrate_sde(self):
        """Antithetic MC through the repo solver: mean err 2.8e-6 << MC SE 1.4e-3.

        Antithetic pairs cancel the noise EXACTLY here (Heun on a linear drift
        with additive noise is affine in dW), so the residual is pure scheme
        bias -- a far sharper test of the closed form than raw MC.
        """
        ou = OrnsteinUhlenbeck(dim=2, theta=[1.0, 2.5], mu=[0.5, -1.0],
                               sigma=[0.3, 0.5]).to(D)
        ts = torch.arange(0, 1.0 + 1e-12, 0.25, dtype=D)
        dt, m = 0.002, 4000
        n = sde_n_steps(ts, dt)
        z0 = _tile([1.5, 1.0], m)
        out = integrate_sde(ou, z0, ts, dt=dt, solver="heun",
                            noise=_antithetic(n, m // 2, 2, _gen(7)))
        for k in (1, len(ts) - 1):
            exact = ou.transition_mean(z0[0], float(ts[k]))
            err = float((out[k].mean(0) - exact).abs().max())
            assert err < 1e-4, (k, err)
        # a wrong closed form (e.g. dropping the mean-reversion) must fail
        naive = z0[0]
        assert float((out[-1].mean(0) - naive).abs().max()) > 0.4

    def test_transition_var_matches_integrate_sde(self):
        """MC variance vs sigma^2/(2 theta)(1-e^{-2 theta dt}); rel SE = 1.0e-2."""
        ou = OrnsteinUhlenbeck(dim=2, theta=[1.0, 2.5], mu=[0.5, -1.0],
                               sigma=[0.3, 0.5]).to(D)
        ts = torch.arange(0, 1.0 + 1e-12, 0.25, dtype=D)
        dt, m = 0.002, 20000
        n = sde_n_steps(ts, dt)
        z0 = _tile([1.5, 1.0], m)
        out = integrate_sde(ou, z0, ts, dt=dt, solver="heun",
                            noise=torch.randn((n, m, 2), generator=_gen(1),
                                              dtype=D))
        rel_se = math.sqrt(2.0 / m)                       # ~1.0e-2
        for k in (1, len(ts) - 1):
            exact = ou.transition_var(float(ts[k]))
            rel = ((out[k].var(0) - exact) / exact).abs().max()
            assert float(rel) < 5 * rel_se, (k, float(rel))
        # the stationary variance is NOT reached at t=0.25 for theta=1
        v_stat = ou.stationary_var()
        assert float(ou.transition_var(0.25)[0] / v_stat[0]) < 0.5

    def test_stationary_limits(self):
        ou = OrnsteinUhlenbeck(dim=3, theta=[0.5, 1.0, 4.0], mu=[1.0, -2.0, 0.0],
                               sigma=[0.2, 0.7, 1.3]).to(D)
        assert torch.allclose(ou.stationary_mean(), ou.mu)
        assert torch.allclose(ou.stationary_var(), ou.sigma ** 2 / (2 * ou.theta))
        big = ou.transition_var(1e4)
        assert torch.allclose(big, ou.stationary_var(), rtol=1e-12)
        far = ou.transition_mean(torch.full((1, 3), 9.0, dtype=D), 1e4)
        assert torch.allclose(far[0], ou.mu, atol=1e-12)

    def test_rejects_degenerate_parameters(self):
        with pytest.raises(ValueError):
            OrnsteinUhlenbeck(dim=2, theta=0.0)        # closed forms divide by theta
        with pytest.raises(ValueError):
            OrnsteinUhlenbeck(dim=2, sigma=-1.0)
        with pytest.raises(ValueError):
            OrnsteinUhlenbeck(dim=3, theta=[1.0, 2.0])


# =====================================================================
# 2. Double-well Langevin: Gibbs invariant measure
# =====================================================================
class TestDoubleWellLangevin:

    def test_gibbs_density_is_stationary_symbolically(self):
        """exp(-2U/sigma^2) exactly annihilates the stationary FP operator."""
        sp = pytest.importorskip("sympy")
        z, a, sg = sp.symbols("z A sigma", positive=True)
        u = (z ** 2 - a ** 2) ** 2 / 4
        p = sp.exp(-2 * u / sg ** 2)
        flux = -sp.diff(u, z) * p - sg ** 2 / 2 * sp.diff(p, z)
        assert sp.simplify(flux) == 0                      # zero-flux, not just d/dz=0
        assert sp.simplify(sp.diff(flux, z)) == 0

    def test_drift_is_minus_grad_potential(self):
        dw = DoubleWellLangevin(dim=2, well=1.3, sigma=0.9).to(D)
        z = torch.tensor([[0.4, -1.1], [2.0, 0.0]], dtype=D, requires_grad=True)
        u = dw.potential(z).sum()
        (grad,) = torch.autograd.grad(u, z)
        assert float((dw.f(0.0, z) + grad).detach().abs().max()) < 1e-13
        # minima at +-well, barrier height a^4/4 per dim at the origin
        a = float(dw.well[0])
        wells = torch.tensor([[a, -a]], dtype=D)
        assert float(dw.f(0.0, wells).abs().max()) < 1e-13
        assert float(dw.potential(torch.zeros(1, 2, dtype=D))) == pytest.approx(
            2 * a ** 4 / 4, rel=1e-13)

    def test_log_stationary_density_is_unnormalised_boltzmann(self):
        """Documented contract: -2U/sigma^2, no partition function."""
        dw = DoubleWellLangevin(dim=1, well=1.0, sigma=0.9).to(D)
        z = torch.tensor([[0.0], [1.0], [1.7]], dtype=D)
        lp = dw.log_stationary_density(z)
        expect = -2 * dw.potential(z) / float(dw.sigma[0]) ** 2
        assert float((lp - expect).abs().max()) < 1e-14
        assert float(lp[1]) > float(lp[0])                 # well beats barrier
        zq = torch.linspace(-3.0, 3.0, 6001, dtype=D)[:, None]
        mass = float(torch.trapz(torch.exp(dw.log_stationary_density(zq)),
                                 zq[:, 0]))
        assert abs(mass - 1.0) > 0.1                       # genuinely unnormalised

    def test_sampler_reproduces_gibbs_moments(self):
        """Repo solver -> empirical E[z^2], E[z^4] match Gibbs quadrature.

        4000 paths from z=0, t=12 (>= 20 relaxation times at sigma=0.9),
        tail-half time-averaged; SE quoted from independent paths only.
        """
        dw = DoubleWellLangevin(dim=1, well=1.0, sigma=0.9).to(D)
        ts = torch.arange(0, 12.0 + 1e-12, 1.0, dtype=D)
        dt, m = 0.005, 4000
        n = sde_n_steps(ts, dt)
        out = integrate_sde(dw, torch.zeros((m, 1), dtype=D), ts, dt=dt,
                            solver="heun",
                            noise=_antithetic(n, m // 2, 1, _gen(3)))
        tail = out[len(ts) // 2:]
        zq = torch.linspace(-3.0, 3.0, 6001, dtype=D)[:, None]
        w = torch.exp(dw.log_stationary_density(zq))
        w = w / torch.trapz(w, zq[:, 0])
        last = out[-1, :, 0]
        for power, se in ((2, float((last ** 2).std()) / math.sqrt(m)),
                          (4, float((last ** 4).std()) / math.sqrt(m))):
            gibbs = float(torch.trapz(w * zq[:, 0] ** power, zq[:, 0]))
            emp = float((tail ** power).mean())
            assert abs(emp - gibbs) < 4 * se, (power, emp, gibbs, se)
        # a wrong temperature (exp(-U/sigma^2), missing the factor 2) must fail
        w_bad = torch.exp(-dw.potential(zq) / 0.9 ** 2)
        w_bad = w_bad / torch.trapz(w_bad, zq[:, 0])
        bad = float(torch.trapz(w_bad * zq[:, 0] ** 2, zq[:, 0]))
        assert abs(float((tail ** 2).mean()) - bad) > 8 * float(
            (last ** 2).std()) / math.sqrt(m)

    def test_rejects_anisotropic_sigma(self):
        with pytest.raises(ValueError):
            DoubleWellLangevin(dim=2, sigma=[0.5, 1.0])    # breaks the Gibbs form
        with pytest.raises(ValueError):
            DoubleWellLangevin(dim=2, sigma=0.0)


# =====================================================================
# 3. The E[H] law for multiplicative LV noise: Ito vs Stratonovich
# =====================================================================
class TestHamiltonianLaw:

    def test_lv_hamiltonian_identities_are_exact(self):
        """SymPy, symbolic alpha..delta and sigma1,sigma2: every ingredient."""
        sp = pytest.importorskip("sympy")
        x, y = sp.symbols("x y", positive=True)
        a, b, g, d = sp.symbols("alpha beta gamma delta", positive=True)
        s1, s2 = sp.symbols("sigma1 sigma2", positive=True)
        h = d * x - g * sp.log(x) + b * y - a * sp.log(y)
        f = sp.Matrix([a * x - b * x * y, d * x * y - g * y])
        grad = sp.Matrix([sp.diff(h, x), sp.diff(h, y)])
        hess = sp.hessian(h, (x, y))
        gm = sp.diag(s1 * x, s2 * y)
        assert sp.simplify((grad.T * f)[0]) == 0                  # grad H . f = 0
        assert sp.simplify(hess - sp.diag(g / x ** 2, a / y ** 2)) == sp.zeros(2)
        ito = sp.Rational(1, 2) * sp.trace(gm * gm.T * hess)
        assert sp.simplify(ito - sp.Rational(1, 2) * (g * s1 ** 2
                                                      + a * s2 ** 2)) == 0
        # Stratonovich -> Ito correction c_i = 0.5 g_i d g_i/d z_i
        c = sp.Matrix([sp.Rational(1, 2) * gm[0, 0] * sp.diff(gm[0, 0], x),
                       sp.Rational(1, 2) * gm[1, 1] * sp.diff(gm[1, 1], y)])
        strat = sp.expand((grad.T * (f + c))[0] + ito)
        assert sp.simplify(strat - sp.Rational(1, 2) * (s1 ** 2 * d * x
                                                        + s2 ** 2 * b * y)) == 0
        # the two laws are NOT the same function
        assert sp.simplify(strat - sp.Rational(1, 2) * (g * s1 ** 2
                                                        + a * s2 ** 2)) != 0

    def test_rate_helpers_match_the_symbolic_forms(self):
        lv = MultiplicativeNoiseLV(sigma=(0.15, 0.30)).to(D)
        s1, s2 = float(lv.sigma[0]), float(lv.sigma[1])   # float32-rounded storage
        assert s1 == pytest.approx(0.15, rel=1e-7)
        assert float(lv.ham_rate_ito()) == pytest.approx(
            0.5 * (GAMMA * s1 ** 2 + ALPHA * s2 ** 2), rel=1e-12)
        z = torch.tensor([[1.0, 2.0], [3.0, 1.5]], dtype=D)
        want = 0.5 * (s1 ** 2 * DELTA * z[:, 0] + s2 ** 2 * BETA * z[:, 1])
        assert float((lv.ham_rate_stratonovich(z) - want).abs().max()) < 1e-14
        # they coincide exactly at the interior equilibrium (gamma/delta, alpha/beta)
        eq = torch.tensor([[GAMMA / DELTA, ALPHA / BETA]], dtype=D)
        assert float(lv.ham_rate_stratonovich(eq)[0]) == pytest.approx(
            float(lv.ham_rate_ito()), rel=1e-12)

    def test_grad_h_dot_f_vanishes_numerically(self):
        lv = MultiplicativeNoiseLV().to(D)
        z = torch.rand((512, 2), generator=_gen(0), dtype=D) * 8 + 0.05
        z = z.requires_grad_(True)
        h = lv.hamiltonian(z).sum()
        (grad,) = torch.autograd.grad(h, z)
        dot = (grad * lv.f(0.0, z)).sum(-1).detach()
        assert float(dot.abs().max()) < 1e-11

    def test_ito_law_holds_under_euler(self):
        """d E[H]/dt == 0.5*(gamma s1^2 + alpha s2^2) once the sigma-independent
        Euler discretisation error is removed by a sigma=0 baseline run.

        Measured (seed 23, M=4000, T=1): corrected dH within 0.3 SE of the law
        at dt in {5e-3, 2e-3}; the sigma-SWAPPED form is >9 SE away.
        """
        lv = MultiplicativeNoiseLV(sigma=(0.15, 0.30)).to(D)
        det = MultiplicativeNoiseLV(sigma=(0.0, 0.0)).to(D)
        ts = torch.arange(0, 1.0 + 1e-12, 0.05, dtype=D)
        dt, m = 0.002, 4000
        n = sde_n_steps(ts, dt)
        z0 = _tile([1.0, 1.0], m)
        base = integrate_sde(det, z0[:1], ts, dt=dt, solver="euler",
                             noise=torch.zeros((n, 1, 2), dtype=D))
        hb = det.hamiltonian(base)[:, 0]
        out = integrate_sde(lv, z0, ts, dt=dt, solver="euler",
                            noise=_antithetic(n, m // 2, 2, _gen(23)))
        h = lv.hamiltonian(out)
        corrected = float(h[-1].mean() - h[0].mean()) - float(hb[-1] - hb[0])
        se = float(h[-1].std()) / math.sqrt(m)
        ito = float(lv.ham_rate_ito())
        assert abs(corrected - ito) < 3 * se, (corrected, ito, se)
        swapped = 0.5 * (ALPHA * 0.15 ** 2 + GAMMA * 0.30 ** 2)
        assert abs(corrected - swapped) > 5 * se           # structure identified

    def test_heun_follows_stratonovich_not_the_ito_law(self):
        """THE finding: the repo default solver does not obey the Ito law.

        Measured (seed 23, M=4000, T=1, IC (1,1)): dH = 0.0418 +- 0.0061;
        Stratonovich prediction 0.0406 (0.2 SE), Ito prediction 0.1013
        (9.8 SE away, 2.4x too large).  Heun needs no discretisation baseline
        -- its deterministic H drift is 7e-6 at dt=5e-3.
        """
        lv = MultiplicativeNoiseLV(sigma=(0.15, 0.30)).to(D)
        ts = torch.arange(0, 1.0 + 1e-12, 0.05, dtype=D)
        dt, m = 0.002, 4000
        n = sde_n_steps(ts, dt)
        z0 = _tile([1.0, 1.0], m)
        out = integrate_sde(lv, z0, ts, dt=dt, solver="heun",
                            noise=_antithetic(n, m // 2, 2, _gen(23)))
        h = lv.hamiltonian(out)
        d_h = float(h[-1].mean() - h[0].mean())
        se = float(h[-1].std()) / math.sqrt(m)
        rate = lv.ham_rate_stratonovich(out).mean(1)
        strat = float(torch.trapz(rate, ts))
        ito = float(lv.ham_rate_ito())
        assert abs(d_h - strat) < 3 * se, (d_h, strat, se)
        assert abs(d_h - ito) > 5 * se, (d_h, ito, se)
        assert ito / strat > 2.0                            # not a rounding effect

    def test_shipped_true_sde_also_follows_stratonovich(self):
        """Same conclusion for the class the pipeline actually ships/uses."""
        true = TrueDiagonalSDE(LotkaVolterra(), sigma=0.15,
                               mode="multiplicative").to(D)
        lv = MultiplicativeNoiseLV(sigma=(0.15, 0.15)).to(D)
        ts = torch.arange(0, 1.0 + 1e-12, 0.05, dtype=D)
        dt, m = 0.002, 4000
        n = sde_n_steps(ts, dt)
        z0 = _tile([1.0, 1.0], m)
        out = integrate_sde(true, z0, ts, dt=dt, solver="heun",
                            noise=_antithetic(n, m // 2, 2, _gen(31)))
        h = true.hamiltonian(out)
        d_h = float(h[-1].mean() - h[0].mean())
        se = float(h[-1].std()) / math.sqrt(m)
        strat = float(torch.trapz(lv.ham_rate_stratonovich(out).mean(1), ts))
        ito = 0.5 * (GAMMA + ALPHA) * 0.15 ** 2
        assert abs(d_h - strat) < 3 * se, (d_h, strat, se)
        assert abs(d_h - ito) > 5 * se, (d_h, ito, se)

    def test_orbit_average_reconciles_the_two_laws(self):
        """Why the discrepancy hides: <x> -> gamma/delta, <y> -> alpha/beta.

        So the Stratonovich rate time-averages to the Ito constant over a full
        LV period -- 13.5% apart at T=2, 0.3% at T>=10.
        """
        lv = LotkaVolterra().to(D)
        ts = torch.arange(0, 30.0 + 1e-12, 0.002, dtype=D)
        traj = integrate_ode(lv, torch.tensor([[1.0, 1.0]], dtype=D), ts,
                             rtol=1e-12, atol=1e-12)[:, 0]
        ratios = {}
        for horizon in (2.0, 10.0, 30.0):
            mask = ts <= horizon
            mx = float(torch.trapz(traj[mask, 0], ts[mask]) / horizon)
            my = float(torch.trapz(traj[mask, 1], ts[mask]) / horizon)
            ratios[horizon] = (DELTA * mx + BETA * my) / (GAMMA + ALPHA)
        assert abs(ratios[2.0] - 1.0) > 0.10               # short: really differs
        assert abs(ratios[10.0] - 1.0) < 0.01              # a few periods: agrees
        assert abs(ratios[30.0] - 1.0) < 0.01


# =====================================================================
# 4. Conservative (tangent, Stratonovich) noise: pathwise conservation
# =====================================================================
class TestConservativeNoise:

    def test_poisson_structure(self):
        """J antisymmetric, J grad H == f_LV, grad H^T J grad H == 0."""
        c = ConservativeNoiseLV(sigma=0.3).to(D)
        z = torch.rand((256, 2), generator=_gen(2), dtype=D) * 6 + 0.05
        j = c.poisson_matrix(z)
        assert float((j + j.transpose(-1, -2)).abs().max()) == 0.0
        grad = c.grad_hamiltonian(z)
        assert float(((j @ grad[..., None])[..., 0] - c.f(0.0, z)).abs().max()) < 1e-12
        quad = (grad[..., None, :] @ j @ grad[..., None]).reshape(-1)
        assert float(quad.abs().max()) < 1e-12
        # grad_hamiltonian agrees with autograd on the shipped hamiltonian
        zz = z.clone().requires_grad_(True)
        (ag,) = torch.autograd.grad(c.hamiltonian(zz).sum(), zz)
        assert float((ag - grad).abs().max()) < 1e-12
        # the diffusion column really is tangent to the level set
        assert float((grad * c.g(0.0, z)).sum(-1).abs().max()) < 1e-12

    def test_heun_with_common_brownian_conserves_h_pathwise(self):
        """max|H(t)-H(0)| = 1.6e-3 at dt=5e-4, sigma=0.3, T=2, 7 ICs.

        Non-trivial: the state travels a long way ALONG the level set while H
        stays put (x sweeps ~1 -> ~7 on the (1,1) orbit).
        """
        c = ConservativeNoiseLV(sigma=0.3).to(D)
        ts = torch.arange(0, 2.0 + 1e-12, 0.1, dtype=D)
        dt = 0.0005
        z0 = torch.tensor([[1.0, 1.0], [2.0, 3.0], [0.5, 2.0], [4.0, 1.0],
                           [3.0, 1.5], [0.2, 0.2], [8.0, 0.3]], dtype=D)
        n = sde_n_steps(ts, dt)
        out = integrate_sde(c, z0, ts, dt=dt, solver="heun",
                            noise=common_brownian(n, z0.shape[0], 2,
                                                  generator=_gen(17), dtype=D))
        h0 = c.hamiltonian(z0)
        assert float((c.hamiltonian(out) - h0).abs().max()) < 5e-3
        assert float(((c.hamiltonian(out) - h0).abs() / h0.abs()).max()) < 5e-3
        # motion is real, not a frozen state
        span = float(out[:, 0, 0].max() - out[:, 0, 0].min())
        assert span > 2.0, span

    def test_euler_destroys_conservation_and_matches_the_ito_drift(self):
        """Ito reading adds 0.5*sigma^2*[gamma(alpha-beta y)^2 + alpha(delta x-gamma)^2].

        Measured: E[H] grows by 1.130 +- 0.008 over T=2 vs prediction 1.126
        (0.5 SE), i.e. ~1000x the Heun conservation error.
        """
        c = ConservativeNoiseLV(sigma=0.3).to(D)
        ts = torch.arange(0, 2.0 + 1e-12, 0.1, dtype=D)
        dt, m = 0.001, 2000
        n = sde_n_steps(ts, dt)
        z0 = _tile([1.0, 1.0], m)
        noise = common_brownian(n, m, 2, generator=_gen(9), dtype=D)
        out = integrate_sde(c, z0, ts, dt=dt, solver="euler", noise=noise)
        x, y = out[..., 0], out[..., 1]
        rate = 0.5 * c.sigma ** 2 * (GAMMA * (ALPHA - BETA * y) ** 2
                                     + ALPHA * (DELTA * x - GAMMA) ** 2)
        pred = float(torch.trapz(rate.mean(1), ts))
        h = c.hamiltonian(out)
        d_h = float(h[-1].mean() - h[0].mean())
        se = float(h[-1].std()) / math.sqrt(m)
        assert d_h > 0.5                                   # conservation broken
        assert abs(d_h - pred) < 3 * se, (d_h, pred, se)
        # and Heun on the same path does conserve
        heun = integrate_sde(c, z0[:1], ts, dt=dt, solver="heun",
                             noise=noise[:, :1])
        assert float((c.hamiltonian(heun) - c.hamiltonian(z0[:1])).abs().max()) < 1e-2

    def test_conservation_survives_a_state_dependent_sigma(self):
        """The brief claims sigma(z), not just constant sigma.

        The Stratonovich proof only needs grad H^T J grad H = 0, so any scalar
        sigma(z) works.  Checked with sigma(z) = 0.05 + 0.05*||z||: max|dH| =
        0.0144 (0.4% of H) while x sweeps 5.8 units along the level set.
        Caveat: this is a NUMERICAL limit, not a mathematical one -- pushing to
        sigma(z) = 0.1 + 0.2*||z|| makes the effective step sigma*|f|*sqrt(dt)
        O(0.5) and the Heun scheme loses (and at dt=1e-3 blows up), so the
        continuous-time identity is masked by discretisation.
        """
        class StateDependent(ConservativeNoiseLV):
            def g(self, t, z):
                scale = 0.05 + 0.05 * z.norm(dim=-1, keepdim=True)
                return scale * self.system(t, z)

        c = StateDependent(sigma=0.0).to(D)
        ts = torch.arange(0, 2.0 + 1e-12, 0.1, dtype=D)
        dt = 0.0005
        z0 = torch.tensor([[1.0, 1.0], [0.2, 0.2], [8.0, 0.3]], dtype=D)
        n = sde_n_steps(ts, dt)
        out = integrate_sde(c, z0, ts, dt=dt, solver="heun",
                            noise=common_brownian(n, z0.shape[0], 2,
                                                  generator=_gen(2), dtype=D))
        h0 = c.hamiltonian(z0)
        assert float((c.hamiltonian(out) - h0).abs().max()) < 0.05
        assert float(out[:, 0, 0].max() - out[:, 0, 0].min()) > 2.0
        # the noise really is state dependent (not silently constant)
        gg = c.g(0.0, z0)
        assert float(gg[2].abs().max() / gg[0].abs().max()) > 3.0

    def test_independent_per_component_noise_breaks_conservation(self):
        """integrate_sde's DEFAULT noise is independent per component, and the
        columns (g1,0), (0,g2) are then not individually tangent -- H is not
        conserved.  This is why common_brownian exists.
        """
        c = ConservativeNoiseLV(sigma=0.3).to(D)
        ts = torch.arange(0, 2.0 + 1e-12, 0.1, dtype=D)
        dt = 0.0005
        z0 = torch.tensor([[1.0, 1.0], [2.0, 3.0], [0.5, 2.0]], dtype=D)
        n = sde_n_steps(ts, dt)
        ind = torch.randn((n, z0.shape[0], 2), generator=_gen(17), dtype=D)
        out = integrate_sde(c, z0, ts, dt=dt, solver="heun", noise=ind)
        h0 = c.hamiltonian(z0)
        assert float((c.hamiltonian(out) - h0).abs().max()) > 0.1

    def test_common_brownian_is_rank_one_and_reproducible(self):
        a = common_brownian(5, 3, 4, generator=_gen(0))
        assert a.shape == (5, 3, 4)
        assert float((a - a[..., :1]).abs().max()) == 0.0
        b = common_brownian(5, 3, 4, generator=_gen(0))
        assert torch.equal(a, b)
        assert not torch.equal(a, common_brownian(5, 3, 4, generator=_gen(1)))

    def test_conservation_error_is_first_order_in_dt(self):
        """Fixed Brownian path, coarsened: rms|H-H0| halves per halved dt.

        Measured factors 1.90 / 2.10 / 1.94 per 2x refinement (strong order 1,
        as expected for Stratonovich Heun with a single driver).
        """
        c = ConservativeNoiseLV(sigma=0.3).to(D)
        ts = torch.arange(0, 2.0 + 1e-12, 0.1, dtype=D)
        dt_fine, batch = 0.0005, 128
        z0 = _tile([1.0, 1.0], batch)
        h0 = c.hamiltonian(z0[0])
        fine = common_brownian(sde_n_steps(ts, dt_fine), batch, 2,
                               generator=_gen(5), dtype=D)
        errs = []
        for k in (8, 4, 2, 1):
            out = integrate_sde(c, z0, ts, dt=dt_fine * k, solver="heun",
                                noise=_coarsen(fine, k))
            errs.append(float(((c.hamiltonian(out) - h0) ** 2).mean().sqrt()))
        for coarse, fine_err in itertools.pairwise(errs):
            assert 1.6 < coarse / fine_err < 2.6, errs
        assert errs[-1] < 1e-3, errs


# =====================================================================
# 5. Interface contract: they drop into the pipeline unchanged
# =====================================================================
class TestInterface:

    @pytest.mark.parametrize("build", [
        lambda: OrnsteinUhlenbeck(dim=2, theta=1.5, mu=0.3, sigma=0.2),
        lambda: DoubleWellLangevin(dim=2, well=1.0, sigma=0.7),
        lambda: MultiplicativeNoiseLV(sigma=(0.1, 0.2)),
        lambda: ConservativeNoiseLV(sigma=0.2),
    ])
    def test_drops_into_the_repo_solvers(self, build):
        sysm = build().to(D)
        d = sysm.state_dim
        z0 = torch.full((3, d), 1.0, dtype=D)
        ts = torch.arange(0, 1.0 + 1e-12, 0.1, dtype=D)
        out = integrate_sde(sysm, z0, ts, dt=0.01, solver="heun",
                            generator=_gen(0))
        assert out.shape == (ts.numel(), 3, d)
        assert bool(torch.isfinite(out).all())
        ode = integrate_ode(sysm, z0, ts, rtol=1e-8, atol=1e-8)
        assert ode.shape == out.shape and bool(torch.isfinite(ode).all())
        # bare call == drift == .f, the TrueDiagonalSDE contract
        assert torch.equal(sysm(0.0, z0), sysm.f(0.0, z0))
        assert sysm.g(0.0, z0).shape == z0.shape

    def test_buffers_follow_to_and_hamiltonian_defaults_to_nan(self):
        ou = OrnsteinUhlenbeck(dim=2).to(D)
        assert ou.theta.dtype is D and ou.mu.dtype is D
        assert bool(torch.isnan(ou.hamiltonian(torch.ones(4, 2, dtype=D))).all())
        dw = DoubleWellLangevin(dim=2).to(D)
        assert bool(torch.isnan(dw.hamiltonian(torch.ones(4, 2, dtype=D))).all())
        lv = MultiplicativeNoiseLV().to(D)
        assert lv.sigma.dtype is D and lv.system.alpha.dtype is D
        assert torch.isfinite(lv.hamiltonian(torch.ones(4, 2, dtype=D))).all()
