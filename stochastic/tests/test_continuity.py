"""Tests for mpinode_sde.continuity (Wave-1 route F: shooting for an SDE).

The headline test is ``TestDiffusionMinimiser``: on a toy with a KNOWN true
diffusion it sweeps the model's diffusion multiplier and shows that the penalty
the repo currently uses bottoms out at g == 0 while the two replacements bottom
out at the truth.  It prints the full sweep so the numbers are inspectable.
"""
from __future__ import annotations

import math
from itertools import pairwise

import pytest
import torch

from mpinode_core.config import Config
from mpinode_sde.continuity import (
    CONTINUITY_LOSSES,
    crn_continuity_loss,
    crn_noise,
    crn_segment_noise,
    energy_continuity_loss,
    energy_distance,
)
from mpinode_sde.integrate import integrate_sde, sde_n_steps
from mpinode_sde.losses import continuity_loss

# Toy: dz = -a z dt + (c * sigma) dW  (Ornstein-Uhlenbeck, additive noise, so
# Ito == Stratonovich and Heun integrates it unbiased).  Endpoint variance after
# time T from a fixed start is sigma^2 (1 - e^{-2aT}) / (2a) per dimension.
_A, _SIGMA, _T, _DT, _D = 0.5, 0.3, 1.0, 0.05, 2
_VAR = _SIGMA ** 2 * (1.0 - math.exp(-2.0 * _A * _T)) / (2.0 * _A)
_MULTS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)


class _OU:
    """f(z) = -a z, g(z) = mult * sigma. mult == 1 is the data-generating truth."""

    def __init__(self, mult: float = 1.0):
        self.mult = mult

    def f(self, t, z):
        return -_A * z

    def g(self, t, z):
        return torch.full_like(z, self.mult * _SIGMA)


def _ts() -> torch.Tensor:
    return torch.tensor([0.0, _T], dtype=torch.float64)


def _roll(mult: float, noise: torch.Tensor) -> torch.Tensor:
    """Endpoint of the toy SDE driven by ``noise``; z0 == 1 everywhere."""
    z0 = torch.ones((noise.shape[1], _D), dtype=torch.float64)
    return integrate_sde(_OU(mult), z0, _ts(), dt=_DT, solver="heun",
                         noise=noise)[-1]


def _draw(seed: int, batch: int) -> torch.Tensor:
    return crn_noise(_ts(), batch, _D, dt=_DT,
                     generator=torch.Generator().manual_seed(seed),
                     dtype=torch.float64)


class TestDiffusionMinimiser:
    """The central claim: the pointwise penalty is minimised BELOW the truth."""

    def test_pointwise_penalty_is_minimised_at_zero_diffusion(self):
        """Independent noise => E||X-Y||^2 = ||dmu||^2 + trVar(X) + trVar(Y).

        Means coincide here (same drift, same IC), so the sweep must trace
        (c^2 + 1) * _VAR: strictly increasing in c, minimised at c = 0, and
        equal to 2 * _VAR at the truth instead of 0.
        """
        B = 20_000
        noise_data = _draw(7, B)
        noise_model = _draw(101, B)          # INDEPENDENT stream, as in training
        y = _roll(1.0, noise_data)

        vals = {}
        for c in _MULTS:
            x = _roll(c, noise_model)
            vals[c] = float(continuity_loss([x], [y]))

        print("\n  pointwise / independent noise  (repo's current penalty)")
        print(f"  {'g_mult':>8} {'penalty':>12} {'predicted':>12}")
        for c, v in vals.items():
            print(f"  {c:8.2f} {v:12.6f} {(c * c + 1) * _VAR:12.6f}")

        # exact decomposition, to Monte-Carlo accuracy
        for c, v in vals.items():
            assert v == pytest.approx((c * c + 1) * _VAR, rel=0.02)
        assert min(vals, key=vals.get) == 0.0
        assert vals[1.0] > 1.9 * vals[0.0]      # truth costs ~2x the zero-noise fit
        assert all(vals[b] > vals[a] for a, b in pairwise(_MULTS))

    def test_crn_penalty_is_minimised_at_the_true_diffusion(self):
        """Shared Brownian path => the gap is (c - 1) * sigma * int dW."""
        B = 20_000
        noise = _draw(7, B)
        y = _roll(1.0, noise)

        vals = {c: float(crn_continuity_loss([_roll(c, noise)], [y]))
                for c in _MULTS}

        print("\n  CRN / shared noise")
        print(f"  {'g_mult':>8} {'penalty':>12} {'predicted':>12}")
        for c, v in vals.items():
            print(f"  {c:8.2f} {v:12.6f} {(c - 1) ** 2 * _VAR:12.6f}")

        for c, v in vals.items():
            assert v == pytest.approx((c - 1) ** 2 * _VAR, rel=0.02, abs=1e-12)
        assert min(vals, key=vals.get) == 1.0
        assert vals[1.0] < 1e-20                # exactly zero at the truth

    def test_energy_penalty_is_minimised_at_the_true_diffusion(self):
        """No shared noise, no access to the data Brownian path: the model
        ensemble is scored against ONE observed boundary state per IC, so the
        estimator is twice the (strictly proper) energy score."""
        B, P = 400, 64
        y = _roll(1.0, _draw(7, B))                              # (B, d)
        x_noise = _draw(101, P * B)
        vals = {}
        for c in _MULTS:
            x = _roll(c, x_noise).reshape(P, B, _D)
            vals[c] = float(energy_continuity_loss([x], [y]))

        print("\n  energy score / independent noise, ensemble vs 1 observation")
        print(f"  {'g_mult':>8} {'penalty':>12}")
        for c, v in vals.items():
            print(f"  {c:8.2f} {v:12.6f}")

        assert min(vals, key=vals.get) == 1.0
        assert vals[0.0] > vals[1.0]            # a dead diffusion is now penalised


class TestEnergyDistance:
    def test_unbiased_at_equal_laws(self):
        """E[Ehat] == 0 when P == Q, and individual estimates go negative --
        the signature of the U-statistic (a plug-in V-statistic is > 0)."""
        g = torch.Generator().manual_seed(3)
        x = torch.randn((512, 16, 3), generator=g, dtype=torch.float64)
        y = torch.randn((512, 16, 3), generator=g, dtype=torch.float64)
        vals = energy_distance(x, y)
        assert abs(float(vals.mean())) < 0.02
        assert float(vals.min()) < 0.0

    def test_positive_and_symmetric_for_different_laws(self):
        g = torch.Generator().manual_seed(4)
        x = torch.randn((256, 32, 2), generator=g, dtype=torch.float64)
        y = torch.randn((256, 32, 2), generator=g, dtype=torch.float64) * 2.0
        fwd, bwd = energy_distance(x, y), energy_distance(y, x)
        assert float(fwd.mean()) > 0.1
        assert torch.allclose(fwd, bwd)

    def test_rejects_single_model_path(self):
        x = torch.zeros((4, 1, 2))
        with pytest.raises(ValueError, match="m >= 2"):
            energy_distance(x, torch.zeros((4, 1, 2)))

    def test_differentiable_through_coincident_points(self):
        """Duplicate rows make some pairwise distances exactly zero; the
        gradient must stay finite (the reason this uses cdist, not a hand-rolled
        sqrt of an expanded square)."""
        x = torch.tensor([[[0.0, 0.0], [1.0, 2.0], [1.0, 2.0]]],
                         requires_grad=True)
        energy_distance(x, torch.tensor([[[0.5, 0.5]]])).sum().backward()
        assert bool(torch.isfinite(x.grad).all())


class TestCrnPlumbing:
    def test_segment_slices_reproduce_the_full_rollout(self):
        """Rolling K segments in relay with the sliced increments reproduces the
        single full rollout exactly -- the property CRN continuity relies on."""
        B, K = 8, 4
        cfg = Config()
        ts = torch.arange(0.0, 2.0 + 0.1, 0.1, dtype=torch.float64)
        noise = crn_noise(ts, B, _D, dt=cfg.sde_dt,
                          generator=torch.Generator().manual_seed(5),
                          dtype=torch.float64)
        z0 = torch.ones((B, _D), dtype=torch.float64)
        full = integrate_sde(_OU(1.0), z0, ts, dt=cfg.sde_dt, solver="heun",
                             noise=noise)

        seg_len = (ts.shape[0] - 1) // K
        z = z0
        for k in range(K):
            seg_ts = ts[k * seg_len:(k + 1) * seg_len + 1]
            seg_noise = crn_segment_noise(noise, ts, seg_ts, dt=cfg.sde_dt)
            assert seg_noise.shape[0] == sde_n_steps(seg_ts, cfg.sde_dt)
            z = integrate_sde(_OU(1.0), z, seg_ts, dt=cfg.sde_dt, solver="heun",
                              noise=seg_noise)[-1]
        assert torch.allclose(z, full[-1], atol=1e-12)

    def test_rejects_off_grid_and_overlong_segments(self):
        ts = torch.arange(0.0, 1.0 + 0.1, 0.1, dtype=torch.float64)
        noise = crn_noise(ts, 2, _D, dt=0.01, dtype=torch.float64)
        with pytest.raises(ValueError, match="fine grid"):
            crn_segment_noise(noise, ts, torch.tensor([0.005, 0.1]), dt=0.01)
        with pytest.raises(ValueError, match="crn_noise"):
            crn_segment_noise(noise, ts, torch.tensor([0.9, 2.0]), dt=0.01)


class TestSwapCompatibility:
    """Every entry of the registry accepts the call convention training.py uses."""

    def test_registry_is_call_compatible(self):
        dev = torch.device("cpu")
        assert set(CONTINUITY_LOSSES) == {"pointwise", "crn", "energy"}
        for name, fn in CONTINUITY_LOSSES.items():
            assert float(fn([], [], device=dev)) == 0.0, name
        ends = [torch.randn(6, _D), torch.randn(6, _D)]
        starts = [torch.randn(6, _D), torch.randn(6, _D)]
        for name in ("pointwise", "crn"):
            out = CONTINUITY_LOSSES[name](ends, starts, device=dev)
            assert out.shape == () and bool(torch.isfinite(out)), name
        ens = [torch.randn(4, 6, _D), torch.randn(4, 6, _D)]
        out = CONTINUITY_LOSSES["energy"](ens, starts, device=dev)
        assert out.shape == () and bool(torch.isfinite(out))

    def test_energy_accepts_a_reference_ensemble(self):
        g = torch.Generator().manual_seed(9)
        ens = [torch.randn(8, 5, _D, generator=g)]
        ref = [torch.randn(3, 5, _D, generator=g)]
        assert bool(torch.isfinite(energy_continuity_loss(ens, ref)))

    def test_gradients_flow_to_the_diffusion(self):
        """Both replacements must actually train g_theta."""
        cfg = Config()
        cfg.sde_g0 = 0.1
        from mpinode_sde.fields import make_sde_field

        field = make_sde_field(_D, cfg, generator=torch.Generator().manual_seed(0))
        ts = torch.tensor([0.0, 0.2])
        z0 = torch.ones((4, _D))
        noise = crn_noise(ts, 4, _D, dt=cfg.sde_dt,
                          generator=torch.Generator().manual_seed(1))
        end = integrate_sde(field, z0, ts, dt=cfg.sde_dt, solver=cfg.sde_solver,
                            noise=noise)[-1]
        crn_continuity_loss([end], [torch.ones((4, _D))]).backward()
        assert float(field.diffusion.raw_bias.grad.abs().sum()) > 0.0
