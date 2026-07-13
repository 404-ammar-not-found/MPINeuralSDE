"""Regression tests encoding the adversarially verified mathematical facts
behind the Neural SDE extension (mpineuralode.sde).

Each test pins a fact from the 2026-07 verification pass (EM pseudo-NLL
formula, diffusion-head init, torch bridge parity, Heun order, symbolic
identities, mean-ODE closure). The SDE pipeline is now pure PyTorch, so these
always run (torch + torchdiffeq are base dependencies).
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from mpineuralode.losses import physics_residual_loss  # noqa: E402
from mpineuralode.models import NeuralODEField  # noqa: E402
from mpineuralode.sde.fields import (  # noqa: E402
    DiffusionHead,
    _softplus_inv,
    drift_from_torch,
)
from mpineuralode.sde.integrate import integrate_ode, integrate_sde  # noqa: E402
from mpineuralode.sde.losses import em_nll_loss, physics_residual  # noqa: E402

# Lotka-Volterra benchmark parameters (Config defaults).
_ALPHA, _BETA, _GAMMA, _DELTA = 1.5, 1.0, 3.0, 1.0


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


class _LinField:
    """OU-style field: f(z) = -a z, g(z) = sigma (constant per dim)."""

    def __init__(self, a, sigma):
        self.a = torch.as_tensor(a, dtype=torch.float64)
        self.sigma = torch.as_tensor(sigma, dtype=torch.float64)

    def f(self, t, z):
        return -self.a * z

    def g(self, t, z):
        return torch.broadcast_to(self.sigma, z.shape)


class TestEmNll:
    """em_nll_loss == mean per-transition Gaussian NLL of the EM scheme."""

    def test_matches_hand_rolled_gaussian_nll(self):
        """Verified: |impl - hand-rolled NumPy MEAN NLL| ~ 7e-15 (float64) on a
        seeded random NON-uniform-ts trajectory; impl * (T-1)*d == summed NLL."""
        rng = np.random.default_rng(0)
        n_t, d = 12, 3
        traj = rng.normal(size=(n_t, d))
        ts = np.sort(rng.uniform(0.0, 2.0, size=n_t))  # non-uniform, increasing
        ts[0] = 0.0
        a = rng.uniform(0.2, 1.5, size=d)
        sigma = rng.uniform(0.3, 1.2, size=d)
        var_eps = 1e-10

        # hand-rolled NumPy reference (float64)
        dt = ts[1:] - ts[:-1]
        z, z_next = traj[:-1], traj[1:]
        f = -a * z  # drift at LEFT endpoint z_k
        g = np.broadcast_to(sigma, z.shape)
        mean = z + f * dt[:, None]
        var = g ** 2 * dt[:, None] + var_eps
        elem = 0.5 * ((z_next - mean) ** 2 / var + np.log(2.0 * np.pi * var))

        # torch implementation in float64 for a fair comparison
        impl = float(em_nll_loss(
            _LinField(a, sigma),
            torch.as_tensor(traj, dtype=torch.float64),
            torch.as_tensor(ts, dtype=torch.float64),
            var_eps=var_eps))
        assert abs(impl - elem.mean()) < 1e-12
        # documents mean-vs-sum: the implementation is the MEAN over the
        # (T-1)*d transition elements, not the summed log-likelihood.
        assert abs(impl * (n_t - 1) * d - elem.sum()) < 1e-9

    def test_ou_closed_form_em_mle_recovers_params(self):
        """Verified: on a seeded EM-simulated OU path (a=1.0, sigma=0.6,
        dt=0.01, N=200000) the closed-form EM MLE gives a_hat=1.0125,
        sigma_hat=0.6017 — the em_nll argmin sits at the truth."""
        a_true, sig_true, dt, n = 1.0, 0.6, 0.01, 200_000
        rng = np.random.default_rng(42)
        noise = rng.standard_normal(n)
        z = np.zeros(n + 1)
        for k in range(n):
            z[k + 1] = z[k] - a_true * z[k] * dt + sig_true * math.sqrt(dt) * noise[k]

        zk, zk1 = z[:-1], z[1:]
        a_hat = -np.sum((zk1 - zk) * zk * dt) / np.sum((zk * dt) ** 2)
        resid = zk1 - zk + a_hat * zk * dt
        sig_hat = math.sqrt(np.mean(resid ** 2) / dt)

        assert abs(a_hat - a_true) < 0.05
        assert abs(sig_hat - sig_true) < 0.01


class TestDiffusionHead:
    """DiffusionHead is exactly constant g_min + g0 at init (zero-init final
    layer + raw_bias = softplus^-1(g0))."""

    def test_init_is_constant_g_min_plus_g0(self):
        g0, g_min = 1e-3, 1e-5
        target = g_min + g0
        xs = np.linspace(-50.0, 50.0, 25)
        ys = np.linspace(1e-4, 50.0, 25)
        grid = np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 2)
        extremes = np.array([[0.0, 0.0], [1e-3, 1e-3], [1e6, -1e6],
                             [100.0, 100.0], [-100.0, -100.0]])
        pts = torch.tensor(np.concatenate([grid, extremes], 0),
                           dtype=torch.float32)
        for seed in range(4):
            head = DiffusionHead(state_dim=2, hidden=64, g0=g0, g_min=g_min,
                                 generator=_gen(seed))
            g = head(0.0, pts)
            # verified max deviation ~1.2e-10
            assert float(torch.max(torch.abs(g - target))) < 1e-6
            # exactly constant: final layer is zero-initialised
            assert float(torch.max(g) - torch.min(g)) == 0.0
        # gradient flows into raw_bias at init: softplus'(raw_bias) > 0
        assert 1.0 / (1.0 + math.exp(-_softplus_inv(g0))) > 0.0

    def test_softplus_inv_roundtrip(self):
        for g0 in (1e-3, 1e-2, 0.1, 1.0, 5.0):
            back = math.log1p(math.exp(_softplus_inv(g0)))  # softplus, float64
            assert abs(back - g0) <= 1e-12


def _bridged_pair(hidden=128, layers=4):
    """Two independent torch fields + their DriftMLP bridges."""
    torch.manual_seed(1)
    model_t = NeuralODEField(state_dim=2, hidden=hidden, layers=layers,
                             neg_mode="clamp")
    torch.manual_seed(2)
    fphys_t = NeuralODEField(state_dim=2, hidden=hidden, layers=layers,
                             neg_mode="clamp")
    model_b = drift_from_torch(model_t.state_dict(), 2, hidden, layers)
    fphys_b = drift_from_torch(fphys_t.state_dict(), 2, hidden, layers)
    return model_t, fphys_t, model_b, fphys_b


class TestPhysicsResidualParity:
    """sde.losses.physics_residual == torch losses.physics_residual_loss when
    n_sample >= all collocation points (both then use every point and the
    MSE is permutation-invariant)."""

    def test_full_sample_parity(self):
        model_t, fphys_t, model_b, fphys_b = _bridged_pair()
        rng = np.random.default_rng(42)
        n_t, b, d = 5, 8, 2
        pred = rng.uniform(0.05, 10.0, size=(n_t, b, d)).astype(np.float32)
        true = rng.uniform(0.05, 10.0, size=(n_t, b, d)).astype(np.float32)
        n_sample = n_t * b  # >= points per set -> full sample on both sides

        loss_t = physics_residual_loss(
            model_t, fphys_t,
            pred_states=torch.from_numpy(pred),
            true_states=torch.from_numpy(true),
            n_sample=n_sample,
        ).item()
        loss_b = float(physics_residual(
            model_b, fphys_b, torch.from_numpy(pred), torch.from_numpy(true),
            n_sample=n_sample, generator=_gen(0),
        ))
        assert abs(loss_t - loss_b) < 1e-6

    def test_zero_at_truth(self):
        model_t, _, model_b, _ = _bridged_pair(hidden=32, layers=3)
        rng = np.random.default_rng(7)
        pred = rng.uniform(0.05, 10.0, size=(4, 6, 2)).astype(np.float32)
        true = rng.uniform(0.05, 10.0, size=(4, 6, 2)).astype(np.float32)

        loss_t = physics_residual_loss(
            model_t, model_t,
            pred_states=torch.from_numpy(pred),
            true_states=torch.from_numpy(true),
            n_sample=24,
        ).item()
        loss_b = float(physics_residual(
            model_b, model_b, torch.from_numpy(pred), torch.from_numpy(true),
            n_sample=24, generator=_gen(0),
        ))
        assert loss_t == 0.0
        assert loss_b == 0.0

    def test_empty_collocation_set_parity(self):
        """An empty pred set is SKIPPED by both losses: both return the same
        partial value 0.5 * MSE(true)."""
        model_t, fphys_t, model_b, fphys_b = _bridged_pair(hidden=32, layers=3)
        rng = np.random.default_rng(3)
        true = rng.uniform(0.05, 10.0, size=(4, 6, 2)).astype(np.float32)
        empty = np.zeros((0, 6, 2), dtype=np.float32)

        loss_t = physics_residual_loss(
            model_t, fphys_t,
            pred_states=torch.from_numpy(empty),
            true_states=torch.from_numpy(true),
            n_sample=24,
        ).item()
        loss_b = float(physics_residual(
            model_b, fphys_b, torch.from_numpy(empty), torch.from_numpy(true),
            n_sample=24, generator=_gen(0),
        ))
        assert math.isfinite(loss_b)  # regression: used to be NaN
        assert abs(loss_t - loss_b) < 1e-6

        # independent reference for the partial value: 0.5 * MSE over true
        flat = torch.from_numpy(true.reshape(-1, 2))
        with torch.no_grad():
            ref = 0.5 * float(torch.mean(
                (model_t(torch.zeros(()), flat) - fphys_t(torch.zeros(()), flat)) ** 2))
        assert abs(loss_t - ref) < 1e-6

        # both sets empty -> exactly zero on both sides
        zero_t = physics_residual_loss(
            model_t, fphys_t,
            pred_states=torch.from_numpy(empty),
            true_states=torch.from_numpy(empty),
            n_sample=24,
        ).item()
        zero_b = float(physics_residual(
            model_b, fphys_b, torch.from_numpy(empty), torch.from_numpy(empty),
            n_sample=24, generator=_gen(0),
        ))
        assert zero_t == 0.0
        assert zero_b == 0.0


class TestDriftFromTorch:
    """drift_from_torch is an exact bridge for neg_handling='clamp'."""

    def test_pointwise_parity_float32(self):
        torch.manual_seed(123)
        field = NeuralODEField(state_dim=2, hidden=128, layers=4,
                               neg_mode="clamp")
        drift = drift_from_torch(field.state_dict(), state_dim=2,
                                 hidden=128, layers=4)
        rng = np.random.default_rng(7)
        states = torch.from_numpy(
            rng.uniform(1e-3, 10.0, size=(2000, 2)).astype(np.float32))
        with torch.no_grad():
            out_t = field(torch.zeros(()), states)
            out_b = drift(torch.zeros(()), states)
        assert float(torch.abs(out_t - out_b).max()) < 1e-5

    def test_rejects_non_clamp_neg_mode(self):
        torch.manual_seed(0)
        field = NeuralODEField(state_dim=2, hidden=16, layers=2,
                               neg_mode="sigmoid")
        with pytest.raises(ValueError):
            drift_from_torch(field.state_dict(), state_dim=2, hidden=16,
                             layers=2, neg_mode="sigmoid")


class _NoiselessLV:
    """Nonlinear (LV-like) drift with zero diffusion: pure-ODE path through
    the actual SDE solver."""

    def f(self, t, y):
        x1, x2 = y[..., 0], y[..., 1]
        d1 = 1.2 * x1 - 0.9 * x1 * x2
        d2 = -1.5 * x2 + 0.8 * x1 * x2
        return torch.stack([d1, d2], dim=-1)

    def g(self, t, y):
        return torch.zeros_like(y)


class TestHeunOrder:
    @pytest.mark.slow
    def test_heun_deterministic_order_two(self):
        """Verified: Heun through integrate_sde with g == 0 converges at
        order 2 (log-log slope ~2.0). Needs float64 — float32 floors the
        terminal error near 1e-6 and destroys the slope."""
        field = _NoiselessLV()
        z0 = torch.tensor([[1.5, 1.0]], dtype=torch.float64)
        ts = torch.tensor([0.0, 2.0], dtype=torch.float64)
        ref = integrate_ode(field.f, z0, ts, rtol=1e-12, atol=1e-12)
        ref = ref[-1, 0].detach().cpu().numpy()

        dts = np.array([0.05, 0.025, 0.0125, 0.00625, 0.003125])
        errs = []
        for dt in dts:
            traj = integrate_sde(field, z0, ts, dt=float(dt),
                                 generator=_gen(0), solver="heun",
                                 span=(0.0, 2.0))
            errs.append(np.linalg.norm(
                traj[-1, 0].detach().cpu().numpy() - ref))
        slope = np.polyfit(np.log(dts), np.log(np.array(errs)), 1)[0]
        assert 1.85 <= slope <= 2.1


class TestSymbolicIdentities:
    def test_ito_stratonovich_correction(self):
        """(1/2) g dg/dz == sigma^2 z / 2 for multiplicative g = sigma*z,
        and == 0 for additive g = sigma (SymPy-exact)."""
        sp = pytest.importorskip("sympy")
        z, sigma = sp.symbols("z sigma", positive=True)
        g_mult = sigma * z
        corr = sp.Rational(1, 2) * g_mult * sp.diff(g_mult, z)
        assert sp.simplify(corr - sigma ** 2 * z / 2) == 0
        g_add = sigma  # additive: dg/dz == 0 -> Ito == Stratonovich
        assert sp.simplify(sp.Rational(1, 2) * g_add * sp.diff(g_add, z)) == 0

    def test_lv_hamiltonian_invariance(self):
        """grad H . f_LV == 0 with symbolic positive params (SymPy-exact),
        and Hxx == gamma/x^2, Hyy == alpha/y^2."""
        sp = pytest.importorskip("sympy")
        x, y, al, be, ga, de = sp.symbols("x y alpha beta gamma delta",
                                          positive=True)
        ham = de * x - ga * sp.log(x) + be * y - al * sp.log(y)
        fx = al * x - be * x * y
        fy = de * x * y - ga * y
        assert sp.simplify(sp.diff(ham, x) * fx + sp.diff(ham, y) * fy) == 0
        assert sp.simplify(sp.diff(ham, x, 2) - ga / x ** 2) == 0
        assert sp.simplify(sp.diff(ham, y, 2) - al / y ** 2) == 0


class TestMeanOdeClosure:
    def test_covariance_correction_exact_structure(self):
        """E[f_LV(z)] == f_LV(E[z]) + [-beta*Cov(x,y), +delta*Cov(x,y)] —
        exact for the bilinear LV drift; the uncorrected mean-field closure
        misses by exactly the covariance term."""
        rng = np.random.default_rng(123)
        m = 400_000
        mu = np.array([2.0, 1.0])
        cov = np.array([[0.09, 0.05], [0.05, 0.09]])
        z = rng.multivariate_normal(mu, cov, size=m)

        x, y = z[:, 0], z[:, 1]
        f = np.stack([_ALPHA * x - _BETA * x * y,
                      _DELTA * x * y - _GAMMA * y], -1)
        emp = f.mean(0)
        se = f.std(0, ddof=1) / math.sqrt(m)

        f_at_mean = np.array([_ALPHA * mu[0] - _BETA * mu[0] * mu[1],
                              _DELTA * mu[0] * mu[1] - _GAMMA * mu[1]])
        corr = np.array([-_BETA * cov[0, 1], _DELTA * cov[0, 1]])

        # corrected closure holds to MC accuracy (true moments)
        assert np.all(np.abs(emp - (f_at_mean + corr)) < 5.0 * se)
        # the uncorrected version fails by ~|Cov| >> MC noise
        assert np.all(np.abs(emp - f_at_mean) > 10.0 * se)

        # with SAMPLE moments the identity is exact (bilinear drift)
        mu_s = z.mean(0)
        cov_s = np.mean((x - mu_s[0]) * (y - mu_s[1]))  # ddof=0
        f_s = np.array([_ALPHA * mu_s[0] - _BETA * mu_s[0] * mu_s[1],
                        _DELTA * mu_s[0] * mu_s[1] - _GAMMA * mu_s[1]])
        exact = f_s + np.array([-_BETA * cov_s, _DELTA * cov_s])
        assert np.allclose(emp, exact, atol=1e-9)
