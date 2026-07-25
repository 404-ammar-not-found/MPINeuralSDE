"""Correctness tests for mpinode_sde.metrics.

These are not smoke tests. Every metric is pinned in two independent ways:

1. against a naive Python double-loop reference on tiny data (catches any
   indexing / normalisation / diagonal-handling bug exactly), and
2. against a closed form on Gaussian ensembles large enough that the Monte-Carlo
   error is small compared to the asserted tolerance (catches a *formula* that
   is self-consistently wrong, which (1) cannot).

Where an estimator's unbiasedness is the whole point (energy distance, MMD,
CRPS), there is an explicit small-P / many-marginal test that the biased
V-statistic variant would fail by a wide, stated margin.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch

from mpinode_sde.metrics import (
    coverage,
    crps,
    energy_distance,
    ensemble_report,
    mc_stderr,
    mmd_rbf,
    pit_ranks,
    rank_histogram,
    sliced_w2,
    w2_1d,
)


def _gen(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _ens(rng, n_paths, n_t, n_ic, dim, loc=0.0, scale=1.0):
    """(P, T, B, d) float64 ensemble of iid Gaussians."""
    a = rng.normal(loc, scale, size=(n_paths, n_t, n_ic, dim))
    return torch.as_tensor(a, dtype=torch.float64)


# --------------------------------------------------------------------------- #
# closed forms                                                                 #
# --------------------------------------------------------------------------- #
def _folded_mean(m, s):
    """E|Z| for Z ~ N(m, s^2)."""
    return s * math.sqrt(2 / math.pi) * math.exp(-m * m / (2 * s * s)) \
        + m * math.erf(m / (s * math.sqrt(2)))


def _energy_gauss_1d(delta):
    """Energy distance between N(0,1) and N(delta,1) in 1-D."""
    return 2 * _folded_mean(delta, math.sqrt(2.0)) - 2 * _folded_mean(0.0, math.sqrt(2.0))


def _crps_gauss(y, mu=0.0, sigma=1.0):
    """CRPS(N(mu, sigma^2), y) = sigma[w(2 Phi(w)-1) + 2 phi(w) - 1/sqrt(pi)]."""
    w = (y - mu) / sigma
    phi = math.exp(-0.5 * w * w) / math.sqrt(2 * math.pi)
    cdf = 0.5 * (1 + math.erf(w / math.sqrt(2)))
    return sigma * (w * (2 * cdf - 1) + 2 * phi - 1 / math.sqrt(math.pi))


# --------------------------------------------------------------------------- #
# naive Python references (tiny data only)                                     #
# --------------------------------------------------------------------------- #
def _naive_energy(x, y):
    px, py = len(x), len(y)
    cross = sum(np.linalg.norm(x[i] - y[j])
                for i in range(px) for j in range(py)) / (px * py)
    sxx = sum(np.linalg.norm(x[i] - x[j])
              for i in range(px) for j in range(px) if i != j) / (px * (px - 1))
    syy = sum(np.linalg.norm(y[i] - y[j])
              for i in range(py) for j in range(py) if i != j) / (py * (py - 1))
    return 2 * cross - sxx - syy


def _naive_mmd(x, y):
    px, py = len(x), len(y)
    z = np.concatenate([x, y], 0)
    off = [np.linalg.norm(z[i] - z[j])
           for i in range(len(z)) for j in range(i + 1, len(z))]
    sig = float(np.median(off))
    def k(a, b):
        return math.exp(-float(np.sum((a - b) ** 2)) / (2 * sig * sig))
    kxx = sum(k(x[i], x[j]) for i in range(px) for j in range(px)
              if i != j) / (px * (px - 1))
    kyy = sum(k(y[i], y[j]) for i in range(py) for j in range(py)
              if i != j) / (py * (py - 1))
    kxy = sum(k(x[i], y[j]) for i in range(px) for j in range(py)) / (px * py)
    return kxx + kyy - 2 * kxy, sig


def _naive_crps(x, y):
    """x: (P,) model samples, y: (Q,) reference samples -> mean fair CRPS."""
    px = len(x)
    exx = sum(abs(x[i] - x[j]) for i in range(px) for j in range(px)
              if i != j) / (px * (px - 1))
    return float(np.mean([np.mean(np.abs(x - yj)) - 0.5 * exx for yj in y]))


def _naive_w2sq(x, y):
    return float(np.mean((np.sort(x) - np.sort(y)) ** 2))


# --------------------------------------------------------------------------- #
# 1. energy distance                                                           #
# --------------------------------------------------------------------------- #
class TestEnergyDistance:
    def test_matches_naive_loop(self):
        """Exact agreement with an explicit O(P^2) Python reference, averaged
        over 3 marginals (also pins the marginal aggregation)."""
        rng = np.random.default_rng(0)
        xs = rng.normal(size=(5, 3, 1, 2))
        ys = rng.normal(0.7, 1.3, size=(6, 3, 1, 2))
        got = energy_distance(torch.as_tensor(xs), torch.as_tensor(ys),
                              n_boot=0)["energy_distance"]
        want = np.mean([_naive_energy(xs[:, t, 0], ys[:, t, 0])
                        for t in range(3)])
        assert abs(got - want) < 1e-10

    def test_identical_laws_give_zero_unbiased(self):
        """P=8 paths, 2000 independent marginals, X and Y both N(0, I_2).

        Truth is exactly 0. The BIASED V-statistic would report
        +(1/P)(E||X-X'|| + E||Y-Y'||) = 2*sqrt(pi)/8 = 0.443 here, i.e. ~10x
        the asserted tolerance -- this test is what pins unbiasedness.
        """
        rng = np.random.default_rng(1)
        x = _ens(rng, 8, 2000, 1, 2)
        y = _ens(rng, 8, 2000, 1, 2)
        out = energy_distance(x, y, n_boot=16, generator=_gen(3))
        assert abs(out["energy_distance"]) < 0.05
        assert out["energy_distance_stderr"] > 0.0
        assert math.isfinite(out["energy_distance_stderr"])

    def test_gaussian_shift_closed_form(self):
        """1-D N(0,1) vs N(1,1): E = 2*E|N(1,2)| - 2*E|N(0,2)| = 0.541807.

        Tolerance is ~4x the measured seed-to-seed spread at this size (sd
        0.006 over 12 seeds, mean bias -0.0019 +- 0.0018 sem == unbiased).
        """
        rng = np.random.default_rng(2)
        x = _ens(rng, 256, 256, 1, 1)
        y = _ens(rng, 256, 256, 1, 1, loc=1.0)
        want = _energy_gauss_1d(1.0)
        assert abs(want - 0.5418066) < 1e-6             # pins the closed form
        got = energy_distance(x, y, n_boot=8, generator=_gen(4))
        assert abs(got["energy_distance"] - want) < 0.025

    def test_stderr_shrinks_as_sqrt_paths(self):
        """Bootstrap SE over the path axis must fall like 1/sqrt(P)."""
        rng = np.random.default_rng(5)
        se = []
        for p in (64, 256):
            x = _ens(rng, p, 1, 1, 1)
            y = _ens(rng, p, 1, 1, 1, loc=1.0)
            se.append(energy_distance(x, y, n_boot=200,
                                      generator=_gen(6))["energy_distance_stderr"])
        assert 1.3 < se[0] / se[1] < 3.0                # nominal 2.0

    def test_chunking_is_exact(self):
        """Chunking the (t, IC) axis must not change the answer."""
        rng = np.random.default_rng(7)
        x, y = _ens(rng, 12, 9, 2, 2), _ens(rng, 12, 9, 2, 2, loc=0.4)
        a = energy_distance(x, y, n_boot=8, generator=_gen(8), chunk=None)
        b = energy_distance(x, y, n_boot=8, generator=_gen(8), chunk=1)
        assert abs(a["energy_distance"] - b["energy_distance"]) < 1e-12
        assert abs(a["energy_distance_stderr"] - b["energy_distance_stderr"]) < 1e-12

    def test_rejects_single_path_ensemble(self):
        rng = np.random.default_rng(9)
        with pytest.raises(ValueError, match=">= 2 paths"):
            energy_distance(_ens(rng, 4, 2, 1, 1), _ens(rng, 1, 2, 1, 1))

    def test_rejects_shape_mismatch(self):
        rng = np.random.default_rng(10)
        with pytest.raises(ValueError, match=r"\(T, B, d\)"):
            energy_distance(_ens(rng, 4, 3, 1, 2), _ens(rng, 4, 3, 1, 3))


# --------------------------------------------------------------------------- #
# 2. Wasserstein                                                               #
# --------------------------------------------------------------------------- #
class TestW2:
    def test_matches_naive_sort(self):
        rng = np.random.default_rng(11)
        xs = rng.normal(size=(7, 3, 2, 2))
        ys = rng.normal(0.5, 2.0, size=(7, 3, 2, 2))
        out = w2_1d(torch.as_tensor(xs), torch.as_tensor(ys), n_boot=0)
        flat_x = xs.transpose(1, 2, 0, 3).reshape(6, 7, 2)
        flat_y = ys.transpose(1, 2, 0, 3).reshape(6, 7, 2)
        for c in range(2):
            want = math.sqrt(np.mean([_naive_w2sq(flat_x[m, :, c], flat_y[m, :, c])
                                      for m in range(6)]))
            assert abs(out["w2_1d_per_dim"][c] - want) < 1e-10
        assert abs(out["w2_1d"] - np.mean(out["w2_1d_per_dim"])) < 1e-12

    def test_gaussian_closed_form(self):
        """W2(N(m1,s1^2), N(m2,s2^2))^2 = (m1-m2)^2 + (s1-s2)^2.

        Component 0: N(0,1) vs N(2,1)   -> W2 = 2.
        Component 1: N(0,1) vs N(0,3^2) -> W2 = 2.
        Un-sorted (i.e. a broken coupling) would give E|X-Y| ~ 2.45 / 3.16.
        """
        rng = np.random.default_rng(12)
        x = _ens(rng, 2000, 32, 1, 2)
        y0 = rng.normal(2.0, 1.0, size=(2000, 32, 1, 1))
        y1 = rng.normal(0.0, 3.0, size=(2000, 32, 1, 1))
        y = torch.as_tensor(np.concatenate([y0, y1], axis=-1))
        out = w2_1d(x, y, n_boot=8, generator=_gen(13))
        assert abs(out["w2_1d_per_dim"][0] - 2.0) < 0.03
        assert abs(out["w2_1d_per_dim"][1] - 2.0) < 0.05
        assert out["w2_1d_stderr"] > 0.0

    def test_empirical_w2_is_biased_upward_at_zero(self):
        """Documented bias: identical laws do NOT give 0 (unlike the energy
        distance) -- the estimator is the W2 between two empirical measures."""
        rng = np.random.default_rng(14)
        x, y = _ens(rng, 64, 200, 1, 1), _ens(rng, 64, 200, 1, 1)
        got = w2_1d(x, y, n_boot=0)["w2_1d"]
        assert 0.05 < got < 0.5                          # ~sqrt(log P / P)

    def test_sliced_equals_1d_when_d_is_one(self):
        """In d=1 the unit sphere is {+-1}, so SW2 == W2_1d exactly."""
        rng = np.random.default_rng(15)
        x, y = _ens(rng, 64, 20, 2, 1), _ens(rng, 64, 20, 2, 1, loc=0.8)
        a = sliced_w2(x, y, n_proj=16, n_boot=0, generator=_gen(16))["sliced_w2"]
        b = w2_1d(x, y, n_boot=0)["w2_1d"]
        assert abs(a - b) < 1e-10

    def test_sliced_isotropic_gaussian_closed_form(self):
        """For N(m1, s^2 I_d) vs N(m2, s^2 I_d): SW2^2 = ||m1-m2||^2 / d.
        Here delta = (1,1), d = 2 -> SW2 = 1.

        Needs many projections: (theta.delta)^2 has SD 0.707 over the sphere,
        so a K-direction slice carries a 0.707/sqrt(K) error in SW2^2 that a
        fixed seed does NOT average away with more paths.  K=1024 -> 0.011 in
        SW2, plus the +0.006 empirical-W2 bias at P=512; tolerance is 0.04.
        A broken projection or coupling gives 1.41 (||delta||) or 1.73
        (E|X-Y|), i.e. 10x outside.
        """
        rng = np.random.default_rng(17)
        x = _ens(rng, 512, 32, 1, 2)
        y = torch.as_tensor(rng.normal(1.0, 1.0, size=(512, 32, 1, 2)))
        out = sliced_w2(x, y, n_proj=1024, n_boot=0, generator=_gen(18))
        assert abs(out["sliced_w2"] - 1.0) < 0.04
        assert out["sliced_w2_n_proj"] == 1024

    def test_projections_are_seed_reproducible(self):
        rng = np.random.default_rng(19)
        x, y = _ens(rng, 32, 10, 1, 3), _ens(rng, 32, 10, 1, 3, loc=0.5)
        a = sliced_w2(x, y, n_proj=8, n_boot=4, generator=_gen(20))
        b = sliced_w2(x, y, n_proj=8, n_boot=4, generator=_gen(20))
        c = sliced_w2(x, y, n_proj=8, n_boot=4, generator=_gen(21))
        assert a == b
        assert a["sliced_w2"] != c["sliced_w2"]          # projections differ

    def test_rejects_unequal_path_counts(self):
        rng = np.random.default_rng(22)
        with pytest.raises(ValueError, match="equal path counts"):
            w2_1d(_ens(rng, 8, 2, 1, 1), _ens(rng, 6, 2, 1, 1))


# --------------------------------------------------------------------------- #
# 3. MMD                                                                       #
# --------------------------------------------------------------------------- #
class TestMmdRbf:
    def test_matches_naive_loop_including_bandwidth(self):
        rng = np.random.default_rng(23)
        xs = rng.normal(size=(6, 2, 1, 2))
        ys = rng.normal(0.6, 1.1, size=(5, 2, 1, 2))
        out = mmd_rbf(torch.as_tensor(xs), torch.as_tensor(ys), n_boot=0)
        vals, sigs = zip(*[_naive_mmd(xs[:, t, 0], ys[:, t, 0])
                           for t in range(2)])
        assert abs(out["mmd_rbf"] - float(np.mean(vals))) < 1e-10
        assert abs(out["mmd_rbf_bandwidth"] - float(np.mean(sigs))) < 1e-10

    def test_identical_laws_give_zero_unbiased(self):
        """P=8, 2000 marginals, both N(0, I_2). The V-statistic variant would
        report ~+2/P = +0.25; the unbiased one sits on 0 and may dip negative.
        """
        rng = np.random.default_rng(24)
        x, y = _ens(rng, 8, 2000, 1, 2), _ens(rng, 8, 2000, 1, 2)
        out = mmd_rbf(x, y, n_boot=16, generator=_gen(25))
        assert abs(out["mmd_rbf"]) < 0.02
        assert out["mmd_rbf_bandwidth"] > 0.0
        assert out["mmd_rbf_stderr"] > 0.0

    def test_degenerate_t0_marginal_is_zero_not_nan(self):
        """Regression: every SDE ensemble shares its t=0 initial condition, so
        the pooled median distance there is exactly 0.  Flooring sigma at
        ``tiny`` underflows sigma**2 and turned the WHOLE report into NaN on
        real pipeline output; the marginal must contribute exactly 0."""
        rng = np.random.default_rng(60)
        x = _ens(rng, 8, 4, 1, 2)
        y = _ens(rng, 8, 4, 1, 2)
        x[:, 0] = 1.234                                 # collapse t=0 in both
        y[:, 0] = 1.234
        out = mmd_rbf(x, y, n_boot=4, generator=_gen(61))
        assert math.isfinite(out["mmd_rbf"])
        assert math.isfinite(out["mmd_rbf_stderr"])
        # the degenerate marginal contributes exactly 0 to the mean
        rest = mmd_rbf(x[:, 1:], y[:, 1:], n_boot=0)["mmd_rbf"]
        assert abs(mmd_rbf(x, y, n_boot=0)["mmd_rbf"] - rest * 3 / 4) < 1e-12

    def test_increases_with_separation(self):
        rng = np.random.default_rng(26)
        x = _ens(rng, 64, 200, 1, 2)
        vals = [mmd_rbf(x, _ens(rng, 64, 200, 1, 2, loc=s), n_boot=0)["mmd_rbf"]
                for s in (0.0, 0.5, 1.5)]
        assert vals[0] < 0.01 < vals[1] < vals[2]


# --------------------------------------------------------------------------- #
# 4. CRPS                                                                      #
# --------------------------------------------------------------------------- #
class TestCrps:
    def test_matches_naive_loop(self):
        rng = np.random.default_rng(27)
        xs = rng.normal(size=(6, 2, 1, 2))
        ys = rng.normal(0.3, 1.4, size=(4, 2, 1, 2))
        out = crps(torch.as_tensor(xs), torch.as_tensor(ys), n_boot=0)
        for c in range(2):
            want = np.mean([_naive_crps(xs[:, t, 0, c], ys[:, t, 0, c])
                            for t in range(2)])
            assert abs(out["crps_per_dim"][c] - want) < 1e-10

    def test_gaussian_closed_form_against_point_mass(self):
        """Perfect N(0,1) ensemble scored against a single verification point.

        y=0   -> (sqrt(2)-1)/sqrt(pi) = 0.2336950
        y=1.5 -> the full Gaussian CRPS formula

        Tolerance is 5x the measured spread at P=400, 512 marginals (sd
        0.0016 over 6 seeds x 2 targets, mean err +0.0008 == unbiased).
        """
        assert abs(_crps_gauss(0.0)
                   - (math.sqrt(2) - 1) / math.sqrt(math.pi)) < 1e-12
        assert abs(_crps_gauss(0.0) - 0.2336950) < 1e-6
        rng = np.random.default_rng(28)
        x = _ens(rng, 400, 512, 1, 2)
        for c, yv in enumerate((0.0, 1.5)):
            x_c = x[..., c:c + 1]
            ref = torch.full((1, 512, 1, 1), yv, dtype=torch.float64)
            out = crps(x_c, ref, n_boot=8, generator=_gen(29))
            assert abs(out["crps"] - _crps_gauss(yv)) < 0.008

    def test_fair_estimator_beats_v_statistic_bias(self):
        """The V-statistic form inflates a PERFECT forecast by
        0.5*E|X-X'|/P = 0.5*(2/sqrt(pi))/8 = 0.0705. The unbiased form must
        land on the closed form to well inside that."""
        rng = np.random.default_rng(30)
        x = _ens(rng, 8, 4000, 1, 1)
        ref = _ens(rng, 1, 4000, 1, 1)
        got = crps(x, ref, n_boot=0)["crps"]
        want = _crps_gauss(0.0, sigma=1.0)  # E over y~N(0,1) of CRPS(N(0,1), y)
        analytic = 1.0 / math.sqrt(math.pi)  # = E_y CRPS(N(0,1), y), y~N(0,1)
        assert abs(analytic - 0.5641896) < 1e-6
        assert want < analytic               # sanity: y=mu is the best case
        assert abs(got - analytic) < 0.02
        assert abs(got - (analytic + 0.0705)) > 0.04     # V-stat would fail

    def test_perfect_ensemble_scores_better_than_biased_one(self):
        rng = np.random.default_rng(31)
        ref = _ens(rng, 32, 100, 1, 1)
        good = crps(_ens(rng, 32, 100, 1, 1), ref, n_boot=0)["crps"]
        bad = crps(_ens(rng, 32, 100, 1, 1, loc=2.0), ref, n_boot=0)["crps"]
        assert good < bad


# --------------------------------------------------------------------------- #
# 5. PIT ranks / rank histogram                                                #
# --------------------------------------------------------------------------- #
class TestRanks:
    def test_hand_computed_rank(self):
        model = torch.tensor([0.0, 1.0, 2.0]).reshape(3, 1, 1, 1)
        ref = torch.tensor([1.5]).reshape(1, 1, 1, 1)
        r = pit_ranks(model, ref)
        assert tuple(r.shape) == (1, 1, 1, 1)
        assert int(r[0, 0, 0, 0]) == 2                  # #{x < 1.5}
        assert int(pit_ranks(model, torch.tensor([-1.0]).reshape(1, 1, 1, 1))) == 0
        assert int(pit_ranks(model, torch.tensor([9.0]).reshape(1, 1, 1, 1))) == 3

    def test_ranks_match_naive_loop(self):
        rng = np.random.default_rng(32)
        xs = rng.normal(size=(5, 3, 2, 2))
        ys = rng.normal(size=(4, 3, 2, 2))
        r = pit_ranks(torch.as_tensor(xs), torch.as_tensor(ys)).numpy()
        want = (xs[:, None] < ys[None, :]).sum(axis=0)   # (P_ref, T, B, d)
        assert np.array_equal(r, want.transpose(1, 2, 0, 3))

    def test_calibrated_ensemble_is_uniform(self):
        """Model and reference from the same law -> flat histogram: reduced
        chi^2 near 1 (chi^2_20 exceeds 3.0 with p ~ 1e-5) and the two extreme
        bins carry their nominal 2/(P+1) share."""
        rng = np.random.default_rng(33)
        x, y = _ens(rng, 20, 2000, 1, 2), _ens(rng, 20, 2000, 1, 2)
        out = rank_histogram(x, y, n_boot=8, generator=_gen(34))
        assert len(out["rank_hist"]) == 21
        assert out["rank_hist_n"] == 2000 * 2 * 20
        assert abs(sum(out["rank_hist"]) - 1.0) < 1e-9
        assert out["rank_chisq_reduced"] < 3.0
        tails = out["rank_hist"][0] + out["rank_hist"][-1]
        assert abs(tails - 2 / 21) < 0.03
        assert out["rank_reliability_index"] < 0.15
        assert out["rank_chisq_reduced_stderr"] > 0.0

    def test_underdispersed_ensemble_is_u_shaped(self):
        """Model spread 0.3x the reference -> reference lands outside the
        ensemble most of the time: extreme bins dominate, chi^2 explodes."""
        rng = np.random.default_rng(35)
        x = _ens(rng, 20, 2000, 1, 2, scale=0.3)
        y = _ens(rng, 20, 2000, 1, 2)
        out = rank_histogram(x, y, n_boot=8, generator=_gen(36))
        tails = out["rank_hist"][0] + out["rank_hist"][-1]
        assert tails > 0.4                              # nominal is 2/21=0.095
        assert out["rank_chisq_reduced"] > 50.0
        assert out["rank_reliability_index"] > 0.5

    def test_overdispersed_ensemble_is_dome_shaped(self):
        rng = np.random.default_rng(37)
        x = _ens(rng, 20, 2000, 1, 2, scale=3.0)
        y = _ens(rng, 20, 2000, 1, 2)
        out = rank_histogram(x, y, n_boot=0)
        tails = out["rank_hist"][0] + out["rank_hist"][-1]
        mid = out["rank_hist"][10]
        assert tails < 0.02 < 2 / 21 < mid
        assert out["rank_chisq_reduced"] > 20.0


# --------------------------------------------------------------------------- #
# 6. coverage                                                                  #
# --------------------------------------------------------------------------- #
class TestCoverage:
    def test_hand_computed_intervals(self):
        """model = linspace(0,1,101): q25=0.25, q75=0.75, q05=0.05, q95=0.95.
        refs 0.1/0.3/0.5/0.7/0.9 -> 3/5 inside the 50%, 5/5 inside the 90%."""
        model = torch.linspace(0, 1, 101, dtype=torch.float64).reshape(101, 1, 1, 1)
        ref = torch.tensor([0.1, 0.3, 0.5, 0.7, 0.9],
                           dtype=torch.float64).reshape(5, 1, 1, 1)
        out = coverage(model, ref, n_boot=0)
        assert abs(out["coverage_50"] - 0.6) < 1e-12
        assert abs(out["coverage_90"] - 1.0) < 1e-12

    def test_calibrated_ensemble_hits_nominal(self):
        rng = np.random.default_rng(38)
        x, y = _ens(rng, 200, 200, 1, 1), _ens(rng, 20, 200, 1, 1)
        out = coverage(x, y, n_boot=8, generator=_gen(39))
        assert abs(out["coverage_50"] - 0.5) < 0.035
        assert abs(out["coverage_90"] - 0.9) < 0.025
        assert out["coverage_50"] < out["coverage_90"]
        assert out["coverage_50_stderr"] > 0.0

    def test_misspecified_dispersion_moves_coverage(self):
        rng = np.random.default_rng(40)
        y = _ens(rng, 20, 200, 1, 1)
        under = coverage(_ens(rng, 200, 200, 1, 1, scale=0.5), y, n_boot=0)
        over = coverage(_ens(rng, 200, 200, 1, 1, scale=2.0), y, n_boot=0)
        assert under["coverage_50"] < 0.35
        assert over["coverage_50"] > 0.70
        assert under["coverage_90"] < 0.70

    def test_custom_levels(self):
        rng = np.random.default_rng(41)
        x, y = _ens(rng, 100, 100, 1, 1), _ens(rng, 10, 100, 1, 1)
        out = coverage(x, y, levels=(0.8,), n_boot=4, generator=_gen(42))
        assert set(out) == {"coverage_80", "coverage_80_stderr"}
        assert abs(out["coverage_80"] - 0.8) < 0.05


# --------------------------------------------------------------------------- #
# 7. stderr plumbing + report                                                  #
# --------------------------------------------------------------------------- #
class TestStderrAndReport:
    def test_mc_stderr_is_ddof1_std(self):
        v = torch.tensor([1.0, 2.0, 3.0, 4.0])
        assert abs(mc_stderr(v) - float(np.std([1, 2, 3, 4], ddof=1))) < 1e-6
        assert math.isnan(mc_stderr(torch.tensor([1.0])))
        assert math.isnan(mc_stderr(torch.empty(0)))

    def test_point_estimates_are_generator_independent(self):
        """Bootstrap row 0 is the identity, so only the *stderr* may move with
        the seed (sliced_w2 excepted: its projections are random)."""
        rng = np.random.default_rng(43)
        x, y = _ens(rng, 16, 20, 2, 2), _ens(rng, 16, 20, 2, 2, loc=0.4)
        for fn, key in ((energy_distance, "energy_distance"),
                        (mmd_rbf, "mmd_rbf"), (crps, "crps"),
                        (w2_1d, "w2_1d"), (coverage, "coverage_50"),
                        (rank_histogram, "rank_chisq_reduced")):
            a = fn(x, y, n_boot=8, generator=_gen(44))[key]
            b = fn(x, y, n_boot=8, generator=_gen(45))[key]
            assert a == b, key

    def test_rejects_non_cpu_generator(self):
        if not torch.cuda.is_available():
            pytest.skip("needs CUDA to build a non-CPU generator")
        rng = np.random.default_rng(46)
        with pytest.raises(ValueError, match="CPU torch.Generator"):
            energy_distance(_ens(rng, 8, 2, 1, 1), _ens(rng, 8, 2, 1, 1),
                            generator=torch.Generator(device="cuda"))

    def test_report_keys_and_json_roundtrip(self):
        rng = np.random.default_rng(47)
        x, y = _ens(rng, 16, 12, 2, 2), _ens(rng, 16, 12, 2, 2, loc=0.3)
        rep = ensemble_report(x, y, generator=_gen(48), n_boot=8, n_proj=8)
        expected = {
            "energy_distance", "energy_distance_stderr",
            "mmd_rbf", "mmd_rbf_stderr", "mmd_rbf_bandwidth",
            "sliced_w2", "sliced_w2_stderr", "sliced_w2_n_proj",
            "w2_1d", "w2_1d_stderr", "w2_1d_per_dim",
            "crps", "crps_stderr", "crps_per_dim",
            "rank_chisq_reduced", "rank_chisq_reduced_stderr",
            "rank_reliability_index", "rank_reliability_index_stderr",
            "rank_hist", "rank_hist_n",
            "coverage_50", "coverage_50_stderr",
            "coverage_90", "coverage_90_stderr",
            "n_paths_model", "n_paths_ref", "n_times", "n_ics", "state_dim",
        }
        assert set(rep) == expected
        assert rep["n_paths_model"] == 16 and rep["n_times"] == 12
        assert rep["n_ics"] == 2 and rep["state_dim"] == 2
        assert len(rep["rank_hist"]) == 17
        assert len(rep["crps_per_dim"]) == 2
        for k, v in rep.items():
            if isinstance(v, float):
                assert math.isfinite(v), k
        json.loads(json.dumps(rep))                     # JSON-ready

    def test_report_survives_single_sample_reference(self):
        """A one-path reference kills the U-statistics and the sorted W2, but
        CRPS / ranks / coverage still apply."""
        rng = np.random.default_rng(49)
        x, y = _ens(rng, 16, 8, 1, 2), _ens(rng, 1, 8, 1, 2)
        rep = ensemble_report(x, y, generator=_gen(50), n_boot=4)
        assert "energy_distance" not in rep and "sliced_w2" not in rep
        assert {"crps", "coverage_50", "rank_chisq_reduced"} <= set(rep)

    def test_identical_ensembles_are_a_null_result(self):
        """The headline use: model == reference in distribution, so every
        divergence sits inside its own MC stderr and must be read as null."""
        rng = np.random.default_rng(51)
        x, y = _ens(rng, 32, 300, 2, 2), _ens(rng, 32, 300, 2, 2)
        rep = ensemble_report(x, y, generator=_gen(52), n_boot=32, n_proj=16)
        assert abs(rep["energy_distance"]) < 3 * rep["energy_distance_stderr"]
        assert abs(rep["mmd_rbf"]) < 3 * rep["mmd_rbf_stderr"]

    @pytest.mark.slow
    def test_large_ensemble_chunking_matches_unchunked(self):
        """Exercises the chunked path at a size where the pairwise block would
        otherwise be several hundred MB."""
        rng = np.random.default_rng(53)
        x = _ens(rng, 128, 400, 2, 2).float()
        y = _ens(rng, 128, 400, 2, 2, loc=0.2).float()
        a = crps(x, y, n_boot=4, generator=_gen(54), chunk=None)["crps"]
        b = crps(x, y, n_boot=4, generator=_gen(54), chunk=7)["crps"]
        assert abs(a - b) < 1e-5
