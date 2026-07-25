"""Measured convergence order and Ito-vs-Stratonovich behaviour of the
hand-written SDE integrator (``mpinode_sde.integrate.integrate_sde``).

The integrator's docstring makes two numerical claims that had never been
measured: that Heun buys "order-2" accuracy, and that its Stratonovich reading
of the noise makes the Ito correction "negligible" for the diffusions used
here.  These tests measure both.

Instrument: geometric Brownian motion ``dz = mu z dt + sigma z dW``, whose two
exact solutions depend on the driving path only through ``W_T`` and so can be
reconstructed from the SAME increments the integrator consumed
(``integrate_sde(noise=...)`` takes raw standard normals, scaled by
``sqrt(dt)`` internally):

    Ito:           z_T = z_0 exp((mu - sigma^2/2) T + sigma W_T)
    Stratonovich:  z_T = z_0 exp( mu          T + sigma W_T)

Increments are drawn once on the finest grid and coarsened by summation, so
every step size sees the *same* Brownian path (Higham's nested-grid scheme) and
the fitted slopes are correlated across levels -- which is why the slope error
bars come from a bootstrap over paths, not from OLS residuals.  All of this
runs in float64: it measures the *scheme*, not float32 round-off.

Measured (see docs/wave1_numerics.md):
  euler  strong 0.50, weak 1.00   -- textbook Euler-Maruyama
  heun   strong 1.00, weak 1.00   -- order 2 only in the g -> 0 limit
  heun integrates the Stratonovich solution, euler the Ito one; the gap does
  NOT vanish as dt -> 0 for multiplicative noise, and is exactly zero for
  additive noise.
"""
from __future__ import annotations

import math

import pytest
import torch

from mpinode_core.config import Config
from mpinode_core.systems import LotkaVolterra
from mpinode_sde.integrate import integrate_sde, sde_n_steps

_DT = torch.float64


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


class _GBM:
    """dz = mu z dt + sigma z dW."""

    def __init__(self, mu: float, sigma: float):
        self.mu, self.sigma = mu, sigma

    def f(self, t, y):
        return self.mu * y

    def g(self, t, y):
        return self.sigma * y


class _OUAdditive:
    """dz = -a (z - m) dt + sigma dW; constant g => Ito == Stratonovich."""

    def __init__(self, a: float, m: float, sigma: float):
        self.a, self.m, self.sigma = a, m, sigma

    def f(self, t, y):
        return -self.a * (y - self.m)

    def g(self, t, y):
        return torch.full_like(y, self.sigma)


class _MultiplicativeSystem:
    """A known drift with the repo's ``multiplicative`` diffusion g = sigma|z|.

    ``ito=True`` subtracts the Stratonovich->Ito correction 0.5*g*dg/dz =
    0.5*sigma^2*z, so running the SAME Heun scheme on it yields the *Ito*
    solution of dz = f dt + sigma|z| dW.  Comparing the two under one noise
    block isolates the Ito/Stratonovich gap with no discretisation confound.
    """

    def __init__(self, system, sigma: float, ito: bool):
        self.system, self.sigma = system, sigma
        self.shift = -0.5 * sigma ** 2 if ito else 0.0

    def f(self, t, z):
        return self.system(t, z) + self.shift * z

    def g(self, t, z):
        return self.sigma * z.abs()


def _coarsen(xi: torch.Tensor, m: int) -> torch.Tensor:
    """Raw normals on a grid m times coarser, driving the SAME Brownian path.

    ``integrate_sde`` scales by ``sqrt(dt)``, so summing m fine normals must be
    divided by ``sqrt(m)`` for ``noise * sqrt(m*dt_fine)`` to equal
    ``sqrt(dt_fine) * sum(xi)``.
    """
    n_fine, b, d = xi.shape
    return xi.reshape(n_fine // m, m, b, d).sum(dim=1) / math.sqrt(m)


def _ols_slope(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    xm, ym = x.mean(), y.mean()
    return ((x - xm) * (y - ym)).sum() / ((x - xm) ** 2).sum()


def _slope_with_error(logdt: torch.Tensor, per_path: torch.Tensor,
                      seed: int, n_boot: int = 150) -> tuple[float, float]:
    """OLS slope of log(mean_paths |.|) vs log(dt), + a bootstrap-over-paths sd.

    ``per_path`` is (n_levels, n_paths); resampling whole *paths* keeps the
    level-to-level correlation induced by the shared Brownian path, which an
    OLS residual error bar would ignore.
    """
    n_paths = per_path.shape[1]
    point = _ols_slope(logdt, torch.log(per_path.mean(dim=1).abs()))
    g = _gen(seed)
    boot = torch.stack([
        _ols_slope(logdt,
                   torch.log(per_path[:, torch.randint(0, n_paths, (n_paths,),
                                                       generator=g)]
                             .mean(dim=1).abs().clamp_min(1e-300)))
        for _ in range(n_boot)])
    return float(point), float(boot.std())


def _order_scan(mu: float, sigma: float, *, t_end: float = 1.0,
                n_paths: int = 8192, n_fine: int = 1024,
                levels: tuple[int, ...] = (64, 32, 16, 8, 4, 2, 1),
                seed: int = 0) -> dict:
    """Strong / weak error vs dt for both solvers on GBM, common Brownian path."""
    dt_fine = t_end / n_fine
    xi = torch.randn((n_fine, n_paths, 1), generator=_gen(seed), dtype=_DT)
    w_t = math.sqrt(dt_fine) * xi.sum(dim=0)                  # (n_paths, 1)
    z0 = torch.ones((n_paths, 1), dtype=_DT)
    ts = torch.tensor([0.0, t_end], dtype=_DT)
    field = _GBM(mu, sigma)
    exact = {                                                 # (n_paths,)
        "euler": (z0 * torch.exp((mu - 0.5 * sigma ** 2) * t_end
                                 + sigma * w_t)).squeeze(-1),
        "heun": (z0 * torch.exp(mu * t_end + sigma * w_t)).squeeze(-1),
    }

    dts, err = [], {"euler": [], "heun": []}
    for m in levels:
        n = n_fine // m
        dts.append(t_end / n)
        noise = _coarsen(xi, m)
        for solver in ("euler", "heun"):
            z_t = integrate_sde(field, z0, ts, dt=t_end / n, solver=solver,
                                noise=noise)[-1].squeeze(-1)
            err[solver].append(z_t - exact[solver])           # signed, (n_paths,)

    logdt = torch.log(torch.tensor(dts, dtype=_DT))
    out: dict = {"dts": dts}
    for solver in ("euler", "heun"):
        e = torch.stack(err[solver])                          # (levels, paths)
        # phi(z) = z^2 : num^2 - exact^2 == e * (e + 2*exact)
        e2 = e * (e + 2.0 * exact[solver])
        out[solver] = {
            "strong": _slope_with_error(logdt, e.abs(), seed + 11),
            "weak_z": _slope_with_error(logdt, e, seed + 22),
            "weak_z2": _slope_with_error(logdt, e2, seed + 33),
            "strong_err": e.abs().mean(dim=1).tolist(),
            "weak_z_err": e.mean(dim=1).tolist(),
        }
    return out


@pytest.fixture(scope="module")
def scan() -> dict:
    """mu=1, sigma=0.5, T=1: the shared drift+noise scan (~1 s)."""
    return _order_scan(mu=1.0, sigma=0.5)


@pytest.fixture(scope="module")
def scan_driftless() -> dict:
    """mu=0: removes the O(dt) drift bias that inflates Euler's measured
    strong slope pre-asymptotically, exposing the clean 1/2."""
    return _order_scan(mu=0.0, sigma=0.5, n_fine=256,
                       levels=(16, 8, 4, 2, 1), seed=5)


class TestConvergenceOrder:
    """Measured (not asserted-by-docstring) strong and weak orders."""

    def test_euler_strong_order_is_one_half(self, scan, scan_driftless):
        """Measured: 0.5406 +/- 0.0036 at mu=1 (pre-asymptotically inflated by
        the O(dt) drift error; 0.528 +/- 0.003 when the scan is pushed to
        dt=1/4096), 0.4972 +/- 0.0049 driftless -- Euler-Maruyama's textbook
        strong order 1/2, and unambiguously below Heun's 1."""
        s, sd = scan["euler"]["strong"]
        assert 0.45 < s < 0.65, f"euler strong order {s:.3f} +/- {sd:.3f}"
        assert sd < 0.02
        s0, sd0 = scan_driftless["euler"]["strong"]
        assert abs(s0 - 0.5) < 4.0 * sd0 + 0.03, \
            f"driftless euler strong order {s0:.3f} +/- {sd0:.3f}"

    def test_euler_weak_order_is_one(self, scan):
        """Measured: 0.9993 +/- 0.0346 for phi(z)=z, 0.9846 +/- 0.0304 for z^2.

        The weak error is estimated as E[phi(num) - phi(exact)] under a common
        Brownian path -- exactly the weak error, at a fraction of the variance
        of two independent MC means.
        """
        for phi in ("weak_z", "weak_z2"):
            s, sd = scan["euler"][phi]
            assert 0.85 < s < 1.20, f"euler {phi} order {s:.3f} +/- {sd:.3f}"

    def test_heun_strong_order_is_one(self, scan):
        """Measured: 1.0015 +/- 0.0016 -- Stratonovich Heun is strong order 1,
        twice Euler's, which is the real justification for the default."""
        s, sd = scan["heun"]["strong"]
        assert abs(s - 1.0) < 6.0 * sd + 0.05, \
            f"heun strong order {s:.4f} +/- {sd:.4f}"

    def test_heun_weak_order_is_one_not_two(self, scan):
        """Measured: 1.0024 +/- 0.0016 (phi=z), 1.0063 +/- 0.0021 (phi=z^2).

        The integrator docstring's "order-2" is the *deterministic* order and
        holds only in the g -> 0 limit; with the noise on, Heun is weak order
        1 like Euler.  This test pins that, so the claim cannot silently drift.
        """
        for phi in ("weak_z", "weak_z2"):
            s, sd = scan["heun"][phi]
            assert 0.85 < s < 1.25, f"heun {phi} order {s:.3f} +/- {sd:.3f}"
            assert s < 1.6, "heun is NOT weak order 2 once g > 0"

    def test_heun_beats_euler_at_matched_step(self, scan):
        """At every step size the Heun error is smaller than Euler's."""
        for a, b in zip(scan["heun"]["strong_err"], scan["euler"]["strong_err"]):
            assert a < b


class TestItoVersusStratonovich:
    """The integrator's Stratonovich reading of the noise, measured."""

    def test_heun_solves_stratonovich_and_euler_solves_ito(self):
        """Measured at dt=1/512, 32768 paths, mu=1, sigma=0.5, T=1:
        E[z_T] = 2.7176 (euler) vs the Ito mean e^{mu T} = 2.7183 (0.03% off,
        Stratonovich mean 3.0802 is 11.8% off), and 3.0817 (heun) vs the
        Stratonovich mean 3.0802 (0.05% off, Ito mean 13.4% off)."""
        mu, sigma, t_end, n_paths, n = 1.0, 0.5, 1.0, 32768, 512
        z0 = torch.ones((n_paths, 1), dtype=_DT)
        ts = torch.tensor([0.0, t_end], dtype=_DT)
        xi = torch.randn((n, n_paths, 1), generator=_gen(3), dtype=_DT)
        mean_ito = math.exp(mu * t_end)
        mean_strat = math.exp((mu + 0.5 * sigma ** 2) * t_end)
        want = {"euler": (mean_ito, mean_strat), "heun": (mean_strat, mean_ito)}
        for solver, (hit, miss) in want.items():
            z_t = integrate_sde(_GBM(mu, sigma), z0, ts, dt=t_end / n,
                                solver=solver, noise=xi)[-1]
            got = float(z_t.mean())
            se = float(z_t.std() / math.sqrt(n_paths))
            assert abs(got - hit) < max(3.0 * se, 0.01 * hit), \
                f"{solver}: E[z_T]={got:.4f}+-{se:.4f}, expected {hit:.4f}"
            assert abs(got - miss) > 0.05 * miss

    def test_multiplicative_gap_persists_but_additive_gap_vanishes(self):
        """The Ito/Stratonovich gap is a property of g, not of dt.

        Measured |heun - euler| at dt = T/64 ... T/512 with a common path:
        GBM 3.76e-1 -> 3.63e-1 (plateau, ratio 1.03 -- a real gap), additive
        OU 1.90e-3 -> 2.34e-4 (ratio 8.09 for an 8x step cut -- pure O(dt)
        discretisation, no gap).  Confirms TrueDiagonalSDE's docstring:
        ``additive`` is Ito == Stratonovich, ``multiplicative`` is not.
        """
        t_end, n_paths, n_fine = 1.0, 8192, 512
        z0 = torch.ones((n_paths, 1), dtype=_DT)
        ts = torch.tensor([0.0, t_end], dtype=_DT)
        xi = torch.randn((n_fine, n_paths, 1), generator=_gen(7), dtype=_DT)
        ratios = {}
        for name, field in (("multiplicative", _GBM(1.0, 0.5)),
                            ("additive", _OUAdditive(1.0, 1.5, 0.5))):
            gaps = []
            for m in (8, 1):
                n = n_fine // m
                noise = _coarsen(xi, m)
                z = {s: integrate_sde(field, z0, ts, dt=t_end / n, solver=s,
                                      noise=noise)[-1]
                     for s in ("heun", "euler")}
                gaps.append(float((z["heun"] - z["euler"]).abs().mean()))
            ratios[name] = gaps[0] / gaps[1]
        assert ratios["additive"] > 4.0, \
            f"additive gap should shrink ~8x with an 8x finer step, got " \
            f"{ratios['additive']:.2f}"
        assert ratios["multiplicative"] < 1.5, \
            f"multiplicative gap should plateau, got {ratios['multiplicative']:.2f}"

    def test_ito_bias_is_negligible_at_repo_defaults(self):
        """Quantifies "negligible" at the benchmark settings, LV with
        cfg.sde_true_noise='multiplicative', sigma=0.05, t_train=30, dt=0.01.

        Heun on (f, g) integrates the Stratonovich SDE == Ito with the extra
        drift +0.5 sigma^2 z (for g_i = sigma|z_i|), so running Heun on
        (f - 0.5 sigma^2 z, g) with the SAME noise gives the Ito solution and
        isolates the gap with zero discretisation confound.

        Measured offline at 512 paths x 6 ICs x 3 seeds: mean-path relative
        bias 0.36% +/- 0.01% (time-RMS and at t=30), Hamiltonian tail bias
        0.061% +/- 0.011% against a 9.4% noise-induced H inflation.  The
        spurious drift is 0.10% of |f_LV| along a typical orbit.  Negligible
        -- and 4x to 40x below the MC noise floor of cfg.sde_n_paths=32.
        This test reruns the same measurement at 128 paths / 1 seed with
        thresholds loose enough for that MC budget (see docs/wave1_numerics.md).
        """
        cfg = Config()
        assert cfg.sde_true_sigma == 0.05 and cfg.sde_dt == 0.01
        system = LotkaVolterra(cfg.alpha, cfg.beta, cfg.gamma,
                               cfg.delta).to(_DT)
        sigma, n_paths = cfg.sde_true_sigma, 128
        ics = torch.tensor(cfg.test_ic_in, dtype=_DT)
        ts = torch.arange(0, cfg.t_train + cfg.dt, cfg.dt, dtype=_DT)
        n_steps = sde_n_steps(ts, cfg.sde_dt)
        b = ics.shape[0]
        noise = torch.randn((n_steps, n_paths * b, 2), generator=_gen(0),
                            dtype=_DT)
        z0 = ics.repeat(n_paths, 1)

        def roll(ito: bool) -> torch.Tensor:
            tr = integrate_sde(_MultiplicativeSystem(system, sigma, ito),
                               z0, ts, dt=cfg.sde_dt, solver=cfg.sde_solver,
                               noise=noise)
            return tr.reshape(tr.shape[0], n_paths, b, 2)

        strat, ito = roll(False), roll(True)
        m_s, m_i = strat.mean(dim=1), ito.mean(dim=1)          # (T, b, 2)
        rel = (((m_s - m_i) ** 2).sum(-1).mean(0).sqrt()
               / (m_i ** 2).sum(-1).mean(0).sqrt()).mean()
        assert float(rel) < 0.01, f"mean-path Ito bias {float(rel):.4f}"

        h_s = system.hamiltonian(strat).mean(dim=1)
        h_i = system.hamiltonian(ito).mean(dim=1)
        tail = h_s.shape[0] // 3
        h_bias = float(((h_s - h_i).abs() / h_i.abs())[-tail:].mean())
        assert h_bias < 0.005, f"Hamiltonian Ito bias {h_bias:.5f}"

        # the mechanism: |0.5 sigma^2 z| as a fraction of |f_LV(z)| on-orbit
        orbit = strat[:, 0, 0]
        ratio = ((0.5 * sigma ** 2 * orbit).norm(dim=-1)
                 / system(torch.zeros((), dtype=_DT), orbit).norm(dim=-1))
        assert float(ratio.median()) < 3e-3


@pytest.mark.slow
def test_ito_bias_grows_steeply_with_sigma():
    """The "negligible" verdict is a statement about sigma=0.05, not about the
    scheme.  Measured mean-path bias (512 paths x 6 ICs, 3 seeds):
    0.36% at sigma=0.05, 0.95% at 0.10, 2.96% at 0.20 -- the spurious drift is
    exactly ~sigma^2, so raising sigma an order of magnitude makes Heun's
    Stratonovich reading a first-order modelling error, not a rounding one."""
    cfg = Config()
    system = LotkaVolterra(cfg.alpha, cfg.beta, cfg.gamma, cfg.delta).to(_DT)
    ics = torch.tensor(cfg.test_ic_in, dtype=_DT)
    ts = torch.arange(0, cfg.t_train + cfg.dt, cfg.dt, dtype=_DT)
    n_steps, b, n_paths = sde_n_steps(ts, cfg.sde_dt), ics.shape[0], 256
    noise = torch.randn((n_steps, n_paths * b, 2), generator=_gen(0), dtype=_DT)
    z0 = ics.repeat(n_paths, 1)

    def bias(sigma: float) -> float:
        out = []
        for ito in (False, True):
            tr = integrate_sde(_MultiplicativeSystem(system, sigma, ito),
                               z0, ts, dt=cfg.sde_dt, solver=cfg.sde_solver,
                               noise=noise)
            out.append(tr.reshape(tr.shape[0], n_paths, b, 2).mean(dim=1))
        m_s, m_i = out
        return float((((m_s - m_i) ** 2).sum(-1).mean(0).sqrt()
                      / (m_i ** 2).sum(-1).mean(0).sqrt()).mean())

    small, large = bias(0.05), bias(0.20)
    assert small < 0.01
    assert large > 3.0 * small, f"bias(0.20)={large:.4f} vs bias(0.05)={small:.4f}"
