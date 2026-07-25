"""Tests for ``mpinode_sde.sigma_init`` and the identifiability facts it rests on.

Every derivation asserted in ``docs/wave1_identifiability.md`` that the estimator
depends on has a test here that fails if the derivation is wrong:

* the second-difference estimator is unbiased under a locally-linear drift, with
  the derived ``SE = 0.866 sigma/sqrt(n)``  (``test_recovers_*``)
* the leakage identity's ``delta_f^2`` coefficient is exactly 1, with an
  ``O(delta_f dt^2)`` cross term  (``test_leakage_*``)
* the dominant dt bias is deterministic drift curvature and enters at
  **exactly** ``dt^3``  (``test_curvature_bias_is_cubic_in_dt``)
* the genuine Ito term enters at ``O(dt)`` with coefficient ``g^2 f'``
  (``test_ito_term_matches_ou_closed_form``)

All numbers are float64 and either closed-form or seeded; nothing here runs
longer than ~1 s.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from mpinode_core.systems import LotkaVolterra
from mpinode_sde.fields import DiffusionHead
from mpinode_sde.integrate import integrate_ode
from mpinode_sde.sigma_init import estimate_sigma, init_diffusion_head

F64 = torch.float64
SIGMA_TRUE = (0.3, 0.2)          # per-coordinate, deliberately unequal
# SE(sigma_hat)/sigma for n second differences (module docstring of sigma_init).
SE_COEF = 0.866


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _random_walk(n_t, n_b, dt, sigma, drift, seed):
    """Exact Brownian motion with a CONSTANT drift: zero curvature, so the
    second-difference estimator is exactly unbiased and any deviation is pure
    sampling error."""
    sig = torch.tensor(sigma, dtype=F64)
    dw = torch.randn((n_t - 1, n_b, len(sigma)), generator=_gen(seed),
                     dtype=F64) * np.sqrt(dt)
    steps = torch.tensor(drift, dtype=F64) * dt + sig * dw
    z0 = torch.zeros((1, n_b, len(sigma)), dtype=F64)
    return torch.cat([z0, torch.cumsum(steps, dim=0)], dim=0)


class TestEstimator:
    """estimate_sigma recovers a known sigma inside the derived MC error."""

    @pytest.mark.parametrize("dt", [0.2, 0.05, 0.01])
    def test_recovers_additive_sigma(self, dt):
        """Parametrised over dt: a wrong power of dt in the normalisation would
        recover sigma correctly at one dt and be off by (dt2/dt1)^(1/2) at
        another. Tolerance is 4 SE = 3.1%; a missing factor 2 is +41%."""
        n_t, n_b = 200, 64
        traj = _random_walk(n_t, n_b, dt, SIGMA_TRUE, (2.0, -1.0), seed=0)
        est = estimate_sigma(traj, dt, mode="additive")
        se = SE_COEF / np.sqrt((n_t - 2) * n_b)
        assert est.shape == (2,)
        for e, s in zip(est.tolist(), SIGMA_TRUE):
            assert abs(e / s - 1.0) < 4 * se, f"{e} vs {s} (4 SE = {4*se:.4f})"

    def test_recovers_multiplicative_sigma_from_gbm(self):
        """g = sigma|z|: log z is a Brownian motion with constant drift, so the
        log-coordinate estimator is again exactly unbiased."""
        dt, n_t, n_b = 0.05, 200, 64
        drift = tuple(m - 0.5 * s**2 for m, s in zip((0.4, -0.3), SIGMA_TRUE))
        traj = torch.exp(_random_walk(n_t, n_b, dt, SIGMA_TRUE, drift, seed=1))
        est = estimate_sigma(traj, dt, mode="multiplicative")
        se = SE_COEF / np.sqrt((n_t - 2) * n_b)
        for e, s in zip(est.tolist(), SIGMA_TRUE):
            assert abs(e / s - 1.0) < 4 * se, f"{e} vs {s} (4 SE = {4*se:.4f})"

    def test_additive_mode_on_gbm_data_is_wrong(self):
        """Guard against the modes being silently interchangeable: on |z|~e^1
        data the additive reading returns ~sigma*|z|, not sigma."""
        dt = 0.05
        traj = torch.exp(_random_walk(200, 64, dt, SIGMA_TRUE, (0.0, 0.0), seed=1))
        wrong = estimate_sigma(traj, dt, mode="additive")
        assert wrong[0] > 1.5 * SIGMA_TRUE[0]

    def test_second_difference_beats_plain_qv_under_drift(self):
        """The design claim: plain QV is the EM estimator at delta_f = -f, so it
        inherits f^2 dt; the second difference removes the linear drift exactly.
        With drift 2.0, sigma 0.3, dt 0.2: plain QV should be ~sqrt(1+f^2 dt/s^2)
        = 3.5x high, the second difference exact."""
        dt = 0.2
        traj = _random_walk(400, 32, dt, SIGMA_TRUE, (2.0, -1.0), seed=2)
        d1 = traj[1:] - traj[:-1]
        plain = (d1.reshape(-1, 2).pow(2).mean(0) / dt).sqrt()
        second = estimate_sigma(traj, dt, mode="additive")
        assert plain[0] / SIGMA_TRUE[0] > 3.0          # badly biased
        assert abs(second[0] / SIGMA_TRUE[0] - 1) < 0.03

    def test_rejects_bad_input(self):
        traj = _random_walk(10, 2, 0.1, SIGMA_TRUE, (0.0, 0.0), seed=3)
        with pytest.raises(ValueError):
            estimate_sigma(traj, 0.1, mode="nonsense")
        with pytest.raises(ValueError):
            estimate_sigma(traj[:2], 0.1)
        with pytest.raises(ValueError):
            estimate_sigma(traj, 0.0)


class TestInitialiser:
    """init_diffusion_head sets the MODEL OUTPUT, not just the parameter."""

    def test_additive_init_sets_model_output(self):
        dt = 0.05
        traj = _random_walk(200, 64, dt, SIGMA_TRUE, (1.0, 1.0), seed=4).float()
        head = DiffusionHead(state_dim=2, hidden=8, generator=_gen(0))
        with torch.no_grad():
            assert float(head(0.0, traj[0]).max()) < 1e-2    # the 1e-3 default

        level = init_diffusion_head(head, traj, dt, mode="additive")
        with torch.no_grad():
            out = head(0.0, traj.reshape(-1, 2)[:256])
        assert torch.allclose(out, level.expand_as(out), rtol=2e-5, atol=1e-7)
        for lv, s in zip(level.tolist(), SIGMA_TRUE):
            assert abs(lv / s - 1.0) < 0.05

    def test_multiplicative_init_sets_model_output_to_mean_level(self):
        """For g = sigma|z| the head can only carry the SCALE at init (its final
        layer is zero-initialised, so the output is constant in z). Assert both:
        the level is sigma_hat * mean|z|, and it is genuinely constant."""
        dt = 0.05
        traj = torch.exp(_random_walk(200, 64, dt, SIGMA_TRUE,
                                      (0.0, 0.0), seed=5)).float()
        head = DiffusionHead(state_dim=2, hidden=8, generator=_gen(1))
        level = init_diffusion_head(head, traj, dt, mode="multiplicative")

        flat = traj.reshape(-1, 2)
        expect = estimate_sigma(traj, dt, mode="multiplicative") * flat.abs().mean(0)
        assert torch.allclose(level, expect, rtol=1e-6)

        with torch.no_grad():
            out = head(0.0, flat[:512])
        assert torch.allclose(out, level.expand_as(out), rtol=2e-5, atol=1e-7)
        # constant ACROSS STATES (per coordinate) — the documented limitation
        assert float(out.std(dim=0).max()) < 1e-6

    def test_init_keeps_head_trainable(self):
        dt = 0.05
        traj = _random_walk(50, 8, dt, SIGMA_TRUE, (0.0, 0.0), seed=6).float()
        head = DiffusionHead(state_dim=2, hidden=8, generator=_gen(2))
        init_diffusion_head(head, traj, dt)
        head(0.0, traj[0]).sum().backward()
        assert head.raw_bias.grad is not None
        assert float(head.raw_bias.grad.abs().min()) > 0.0

    def test_rejects_dimension_mismatch(self):
        traj = _random_walk(50, 8, 0.05, SIGMA_TRUE, (0.0, 0.0), seed=7).float()
        with pytest.raises(ValueError):
            init_diffusion_head(DiffusionHead(state_dim=3, hidden=8), traj, 0.05)


class TestIdentifiabilityFacts:
    """The derivations the estimator and the report stand on."""

    def test_leakage_coefficient_is_exactly_one(self):
        """E[ghat^2] with drift error dfe = <R^2>/dt + dfe^2 dt - 2 dfe <R>.
        Algebraic identity in the residuals, so it holds to machine precision on
        ARBITRARY data: any coefficient other than 1 on dfe^2 fails here."""
        rng = np.random.default_rng(0)
        R = torch.tensor(rng.normal(size=(500, 3)))
        dt = 0.07
        for dfe in (0.05, -0.3, 2.0):
            lhs = ((R - dfe * dt) ** 2).mean() / dt
            rhs = (R**2).mean() / dt + dfe**2 * dt - 2 * dfe * R.mean()
            assert abs(float(lhs - rhs)) < 1e-12

    def test_leakage_predicts_lv_sigma_inflation(self):
        """On real noisy LV data the measured inflation of sigma_hat^2 under a
        relative drift error c matches c^2<f^2/z^2>dt minus the cross term to
        better than 2%. The quadratic term ALONE is off by a factor that SHRINKS
        as c grows — the signature of a term linear in c, i.e. the derived
        O(delta_f dt^2) cross term and not a mis-stated dfe^2 coefficient."""
        dt = 0.1
        traj = _lv_noisy_traj()[:: round(dt / _DT_FINE)]
        z = traj[:-1].reshape(-1, 2)
        f = _f_lv(z)
        base = _sigma_hat_lv(traj, dt, 0.0)
        q = torch.mean((f / z) ** 2).item()
        e_det = _flow(z, dt) - z - f * dt
        cross = torch.mean(f * e_det / z**2).item()

        quad_err = []
        for c in (0.05, 0.4):
            meas = _sigma_hat_lv(traj, dt, c) - base
            full = c**2 * q * dt - 2 * c * cross
            assert abs(meas / full - 1.0) < 0.02, f"c={c}: {meas} vs {full}"
            quad_err.append(abs(meas / (c**2 * q * dt) - 1.0))
        assert quad_err[0] > 4 * quad_err[1] > 0.0, quad_err

    def test_curvature_bias_is_cubic_in_dt(self):
        """The dominant coarse-dt bias is the DETERMINISTIC one-step flow error,
        excess sigma_hat^2 = <e_det^2/(z^2 dt)>. Noise-free (exact flow), so the
        exponent is measurable without MC error: it must be 3, not 2 (which the
        naive 'O(dt) Ito bias' reading would give)."""
        z = torch.tensor([[5.0, 2.0], [1.0, 1.0], [3.0, 1.5], [0.5, 4.0],
                          [8.0, 3.0], [2.0, 0.5]], dtype=F64)
        dts = [0.001, 0.002, 0.004, 0.008]
        excess = [float(torch.mean((_flow(z, d) - z - _f_lv(z) * d) ** 2
                                   / (z**2 * d))) for d in dts]
        slope = np.polyfit(np.log(dts), np.log(excess), 1)[0]
        assert 2.95 < slope < 3.05, f"exponent {slope}"
        # leading coefficient: excess -> 0.25 <(zddot/z)^2> dt^3
        zdd = _jac_lv(z) @ _f_lv(z).unsqueeze(-1)
        lead = float(0.25 * torch.mean((zdd.squeeze(-1) / z) ** 2))
        assert abs(excess[0] / (lead * dts[0] ** 3) - 1.0) < 0.02

    def test_ito_term_matches_ou_closed_form(self):
        """OU dz = -a z dt + s dW has an exact Gaussian transition law, so
        E[ghat^2] is closed-form. It must equal s^2(1 + f' dt) + O(dt^2) with
        f' = -a (the genuine Ito O(dt) term), and its z-dependent part must be
        0.25 (zddot)^2 dt^3 with zddot = a^2 z."""
        a, s, z = 1.7, 0.1, 2.3
        for dt in (1e-3, 1e-4):
            noise = s**2 * (1 - np.exp(-2 * a * dt)) / (2 * a * dt)
            det = (z * (np.exp(-a * dt) - 1 + a * dt)) ** 2 / dt
            assert abs((noise - s**2) / (s**2 * dt) + a) < 2 * a**2 * dt
            assert abs(det / (0.25 * (a**2 * z) ** 2 * dt**3) - 1) < 3 * a * dt

    def test_second_difference_bias_matches_derived_law(self):
        """Drift-free estimator on real noisy LV: bias = hdot^2 dt^3/(2 s^2)
        relative in sigma^2, i.e. the SAME dt^3 order as the oracle estimator
        that knows the true drift (a plain-QV implementation would be ~10x off)."""
        traj_fine = _lv_noisy_traj()
        for dt, tol in ((0.05, 0.10), (0.025, 0.10)):
            traj = traj_fine[:: round(dt / _DT_FINE)]
            lg = torch.log(traj)
            d2 = lg[2:] - 2 * lg[1:-1] + lg[:-2]
            est = float((d2.pow(2).mean() / (2 * dt)).sqrt())
            z = traj[1:-1].reshape(-1, 2)
            # hdot = d/dt (f/z): (-(xy - gamma y), (alpha x - x y)) for LV
            hdot = torch.stack([-(z[:, 0] * z[:, 1] - 3.0 * z[:, 1]),
                                1.5 * z[:, 0] - z[:, 0] * z[:, 1]], dim=-1)
            pred = np.sqrt(_SIGMA**2 + float((hdot**2).mean()) * dt**3 / 2)
            assert abs(est / pred - 1.0) < tol, f"dt={dt}: {est} vs {pred}"
            assert est > _SIGMA                       # bias is upward


# --- shared LV helpers (module level so the noisy trajectory is built once) ---
_SIGMA, _DT_FINE, _NB, _T = 0.05, 0.005, 64, 6.0
_SYS = LotkaVolterra().double()
_TRAJ_CACHE: list = []


def _f_lv(z):
    return _SYS(torch.zeros((), dtype=F64), z)


def _jac_lv(z):
    x, y = z[:, 0], z[:, 1]
    return torch.stack([torch.stack([1.5 - y, -x], -1),
                        torch.stack([y, x - 3.0], -1)], dim=-2)


def _flow(z, dt):
    """Exact one-step flow of the LV ODE (tight dopri5), batched."""
    ts = torch.tensor([0.0, dt], dtype=F64)
    with torch.no_grad():
        return integrate_ode(_SYS, z, ts, rtol=1e-12, atol=1e-12)[-1]


def _lv_noisy_traj():
    """Fine-grid LV sample paths, g = sigma|z|, Heun on the Stratonovich form
    (drift - 0.5 s^2 z) so the simulated law is exactly the Ito SDE and the fine
    grid contributes no deterministic drift-integration error of its own."""
    if _TRAJ_CACHE:
        return _TRAJ_CACHE[0]
    gen = _gen(11)
    z = torch.tensor([5.0, 2.0], dtype=F64).repeat(_NB, 1)
    out, h = [z], _DT_FINE

    def fs(u):
        return _f_lv(u) - 0.5 * _SIGMA**2 * u

    for _ in range(round(_T / h)):
        dw = torch.randn((_NB, 2), generator=gen, dtype=F64) * np.sqrt(h)
        gz = _SIGMA * z.abs()
        zp = z + fs(z) * h + gz * dw
        z = z + 0.5 * (fs(z) + fs(zp)) * h + 0.5 * (gz + _SIGMA * zp.abs()) * dw
        out.append(z)
    _TRAJ_CACHE.append(torch.stack(out))
    return _TRAJ_CACHE[0]


def _sigma_hat_lv(traj, dt, c):
    """Pooled EM MLE of sigma for g = sigma|z| with drift (1+c) f_true."""
    z, zn = traj[:-1], traj[1:]
    R = zn - z - (1 + c) * _f_lv(z) * dt
    return float(torch.mean(R**2 / (z**2 * dt)))
