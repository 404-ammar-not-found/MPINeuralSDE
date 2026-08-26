"""Audit 2026-08-21: unit tests with known answers for the evaluation / training code paths
named in AUDIT.md (E1-E10, T1-T6).  Eval-only; nothing here trains a model.
"""

from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from mpinde.core.config import RunConfig
from mpinde.core.ic_samplers import MICSampler, UniformSampler
from mpinde.core.seeding import SeedContext, entropy_for, split_context, split_stream
from mpinde.experiments import evaluation as ev
from mpinde.experiments.power import exact_permutation_p, paired_gap
from mpinde.metrics import calibration, distributional, rare_events, thermo
from mpinde.sde.brownian import BrownianSpec
from mpinde.sde.losses.continuity import LNAContinuity, lna_moments
from mpinde.sde.losses.data_ import EulerMaruyamaNLL, gaussian_nll
from mpinde.sde.losses.physics import DriftResidual
from mpinde.sde.model import MPINeuralSDE
from mpinde.sde.solvers import SDESolver
from mpinde.sde.train import _build_weighting, _terms, collapse_verdict
from mpinde.systems.sde.double_well_2d import DoubleWell2D

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
BASELINE_RUN = RESULTS / "extrap" / "extrap.NeuralSDE-4307d3bcd30c-0"
needs_results = pytest.mark.skipif(not BASELINE_RUN.exists(), reason="shipped results/ absent")
sys.path.insert(0, str(ROOT))
from configs.extrapolation import CELLS, build_cfg  # noqa: E402

T0 = torch.zeros(())


def _cfg(label: str = "NeuralSDE", seed: int = 0, **kw) -> RunConfig:
    phys, mic = next((p, m) for lab, p, m in CELLS if lab == label)
    return build_cfg(label, phys, mic, seed, epochs=3000, ic_region="full", n_ics=32,
                     n_paths=32, dt_eval=1e-3, weighting="pinned_phys", **kw)


# ----------------------------------------------------------------------------- E1
def test_e1_crn_same_spec_same_increments_and_streams_disjoint() -> None:
    cfg = _cfg()
    system = DoubleWell2D(sigma=0.5)
    ts = torch.linspace(0.0, 1.0, 11)
    z0 = torch.tensor([[0.3, -0.2], [-0.6, 0.4]])
    spec = BrownianSpec(size=(2, 2), t0=0.0, t1=1.0, stream="eval:extrap", dt=1e-3)
    ctx = SeedContext(3, torch.Generator().manual_seed(3))
    solver = SDESolver(method="euler", dt=1e-3)
    a = solver.integrate(system, z0, ts, bm=spec.build(ctx))
    b = solver.integrate(system, z0, ts, bm=spec.build(ctx))       # rebuilt: same entropy
    assert torch.equal(a, b)
    c = solver.integrate(system, z0, ts, bm=BrownianSpec(size=(2, 2), t0=0.0, t1=1.0,
                                                         stream="train:0", dt=1e-3).build(ctx))
    assert not torch.allclose(a, c)
    # train / selection / evaluation streams are distinct entropy sources at every seed
    for seed in range(10):
        ents = {entropy_for(seed, s) for s in
                (f"{cfg.sde.brownian_stream}:0", cfg.eval.brownian_stream, "eval:extrap",
                 "eval:axis1:0", f"{cfg.sde.brownian_stream}:data")}
        assert len(ents) == 5
    assert cfg.sde.brownian_stream == "train" and cfg.eval.brownian_stream == "eval"
    assert cfg.eval.dt_eval == 1e-3 and cfg.eval.solver == "euler"


@needs_results
def test_e1_shipped_runs_evaluated_at_dt_1e3_with_disjoint_streams() -> None:
    for d in sorted((RESULTS / "extrap").glob("extrap.*"))[:60]:
        c = json.loads((d / "config.json").read_text())
        assert c["eval"]["dt_eval"] == 1e-3
        assert c["sde"]["brownian_stream"] != c["eval"]["brownian_stream"]
    for f in sorted(RESULTS.glob("derived/six_axis/*.json"))[:60]:
        assert json.loads(f.read_text())["budget"]["dt_eval"] == 1e-3


# ----------------------------------------------------------------------------- E2
def test_e2_strata_bounds_counts_and_supnorm_membership() -> None:
    cfg = _cfg()
    assert ev._stratum_bounds(cfg) == (("interior", 0.0, 0.5), ("boundary", 0.5, 1.0),
                                       ("exterior", 1.0, 4.0))
    ics, labels = ev._stratified_ics(cfg, 32, split_context("val").fork(
        split_stream("val", "held_out_ics")), torch.device("cpu"), torch.float32)
    assert labels.count("interior") == 12 and labels.count("boundary") == 12
    assert labels.count("exterior") == 8
    r = ics.abs().amax(dim=-1)
    for lo, hi, name in ((0.0, 0.5, "interior"), (0.5, 1.0, "boundary"), (1.0, 4.0, "exterior")):
        sel = torch.tensor([lab == name for lab in labels])
        assert bool((r[sel] >= lo).all() and (r[sel] <= hi).all())
    # exterior ceiling: coarser eval step than the one the ceiling was measured at -> no band
    from dataclasses import replace
    coarse = replace(cfg, eval=replace(cfg.eval, dt_eval=1e-2))
    assert "exterior" not in {n for n, _, _ in ev._stratum_bounds(coarse)}


def test_e2_exterior_radius_four_justification_reproduces() -> None:
    """The recorded measurement (evaluation.EXTRAP_CEILING_DT): true system finite from
    sup-radius 2.8 at dt=1e-3 over 10 units, divergent at dt=1e-2.  The band's outer edge 4.0
    is NOT a measured finiteness radius: from the corner (4,4) the reference diverges at 1e-3
    too (AUDIT E2).  What holds for the paper: every shipped held-out IC integrates finitely
    at 1e-3 (0 censored paths in results/)."""
    system = DoubleWell2D(sigma=0.5)
    ctx = SeedContext(0, torch.Generator().manual_seed(0))
    corners = torch.tensor([[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]])
    ts = torch.linspace(0.0, 10.0, 101)
    for dt, radius, finite in ((1e-3, 2.8, True), (1e-2, 2.8, False), (1e-3, 4.0, False)):
        bm = BrownianSpec(size=(4, 2), t0=0.0, t1=10.0, stream="audit:e2", dt=dt).build(ctx)
        out = SDESolver(method="euler", dt=dt).integrate(system, radius * corners, ts, bm=bm)
        assert bool(torch.isfinite(out).all()) == finite
    cfg = _cfg()
    ics, _labels = ev._stratified_ics(cfg, 32, split_context("val").fork(
        split_stream("val", "held_out_ics")), torch.device("cpu"), torch.float32)
    z0 = ics.repeat_interleave(32, dim=0)
    bm = BrownianSpec(size=(z0.shape[0], 2), t0=0.0, t1=10.0, stream="eval:extrap",
                      dt=1e-3).build(ctx)
    true = SDESolver(method="euler", dt=1e-3).integrate(system, z0, ts, bm=bm)
    assert bool(torch.isfinite(true).all())
    assert max(float(v) for v in ics.abs().amax(-1)) < 4.0


# ----------------------------------------------------------------------------- E4
def test_e4_selection_ics_are_not_the_reported_held_out_ics() -> None:
    """Checkpoint selection draws 32 uniform in-box ICs from the RUN seed (sde/train.py);
    the reported held-out set is the stratified draw from split 'val' (run_extrapolation)."""
    held, _labels = ev._stratified_ics(_cfg(), 32, split_context("val").fork(
        split_stream("val", "held_out_ics")), torch.device("cpu"), torch.float32)
    for seed in range(10):
        ctx = SeedContext(seed, torch.Generator().manual_seed(seed))
        val_ic = UniformSampler((-1.0, -1.0), (1.0, 1.0)).sample(32, generator=ctx.fork("val_ic"))
        d = torch.cdist(val_ic, held).min()
        assert float(d) > 1e-3                     # no shared point, any seed
        # and the held-out set does not move with the seed
        held2, _ = ev._stratified_ics(_cfg(seed=seed), 32, split_context("val").fork(
            split_stream("val", "held_out_ics")), torch.device("cpu"), torch.float32)
        assert torch.equal(held, held2)
    with pytest.raises(ValueError):
        split_context("val", run_seed=3)           # the val split refuses a run seed


# ----------------------------------------------------------------------------- E5
def test_e5_floor_is_max_of_sd_of_paired_diffs_and_mc_and_signflip_is_exhaustive() -> None:
    rng = np.random.default_rng(0)
    for n in (5, 10):
        base, v = rng.normal(1.0, 0.1, n), rng.normal(0.9, 0.1, n)
        g = paired_gap(base, v, 0.02, 0.03)
        d = base - v
        assert g.seed_sd == pytest.approx(d.std(ddof=1)) and g.gap == pytest.approx(d.mean())
        assert g.noise_floor == max(d.std(ddof=1), math.hypot(0.02, 0.03))
        assert g.wins == (d.mean() > g.noise_floor)
        p, pmin = exact_permutation_p(base, v, paired=True)
        obs = abs(d.mean())
        hits = sum(abs(np.dot(e, d)) / n >= obs - 1e-15
                   for e in itertools.product((1.0, -1.0), repeat=n))
        assert p == pytest.approx(hits / 2**n) and pmin == 2.0 ** (1 - n)


# ----------------------------------------------------------------------------- E7
def test_e7_w2_mmd_kl_known_answers() -> None:
    gen = torch.Generator().manual_seed(1)
    x = torch.randn(400, 2, generator=gen, dtype=torch.float64)
    assert distributional.w2(x, x.clone(), n_bootstrap=2).value == pytest.approx(0.0, abs=1e-6)
    assert abs(distributional.mmd2(x, x.clone(), n_bootstrap=2).value) < 5e-3  # U-stat: -2/n bias
    y = torch.randn(400, 2, generator=gen, dtype=torch.float64) + torch.tensor([3.0, 0.0])
    # W2 between N(0,I) and N((3,0),I) is 3 exactly; empirical at n=400 within sampling error
    assert abs(distributional.w2(x, y, n_bootstrap=2).value - 3.0) < 0.25
    assert distributional.mmd2(x, y, n_bootstrap=2).value > 0.3
    # KL(N(0,1)^2 || N(0,1)^2) = 0 and KL(N(m,1)^2 || N(0,1)^2) = |m|^2 / 2
    z = torch.randn(20_000, 2, generator=gen, dtype=torch.float64)
    log_std = lambda u: -0.5 * (u**2).sum(-1) - math.log(2 * math.pi)  # noqa: E731
    k0 = distributional.kl_to_log_density(z, log_std, k=8).value
    assert abs(k0) < 0.02
    k1 = distributional.kl_to_log_density(z + torch.tensor([0.8, 0.6]), log_std, k=8).value
    assert abs(k1 - 0.5) < 0.04


def test_e7_crps_coverage_rank_on_calibrated_gaussian_ensemble() -> None:
    gen = torch.Generator().manual_seed(2)
    n_members, n_obs, sigma = 64, 4000, 0.7
    ens = torch.randn(n_members, n_obs, generator=gen) * sigma
    obs = torch.randn(n_obs, generator=gen) * sigma
    crps = calibration.crps_ensemble(ens, obs, dim=0, fair=True).mean()
    exact = sigma / math.sqrt(math.pi)                 # CRPS of N(0,s^2) vs its own draw
    assert abs(float(crps) - exact) < 0.02 * exact
    for level in (0.5, 0.9):
        cov = calibration.coverage(ens, obs, dim=0, level=level).value
        assert abs(cov - calibration.coverage_null(level, n_members)) < 0.03
    ru = calibration.rank_uniformity(ens, obs, dim=0, generator=gen, n_bootstrap=2)
    assert ru.value < calibration.reliability_index_null(n_members + 1, n_obs) * 2.5
    # an under-dispersed ensemble is visibly worse on all three
    bad = ens * 0.4
    assert float(calibration.crps_ensemble(bad, obs, dim=0).mean()) > float(crps)
    assert calibration.coverage(bad, obs, dim=0, level=0.9).value < 0.6
    assert calibration.rank_uniformity(bad, obs, dim=0, generator=gen,
                                       n_bootstrap=2).value > 3 * ru.value


def test_e7_thermo_targets_vanish_on_the_true_sde() -> None:
    system = DoubleWell2D(sigma=0.5).double()
    gen = torch.Generator().manual_seed(3)
    z = system.sample_stationary(4096, generator=gen).double()
    drift = lambda u: system.drift(T0, u)                                        # noqa: E731
    score = lambda u: torch.func.vmap(torch.func.grad(                           # noqa: E731
        lambda r: system.stationary_log_density(r[None])[0]))(u)
    d_mat = 0.5 * 0.25
    assert abs(thermo.entropy_production_score(drift, score, z, d_mat).value) < 1e-8
    assert thermo.detailed_balance_residual(drift, z, d_mat).value < 1e-6
    g = system.diffusion(T0, z)
    assert thermo.fdt_residual(g, gamma=1.0, temperature=0.5**2 / 2).value < 1e-12
    assert thermo.fdt_residual(0.0 * g, gamma=1.0, temperature=0.5**2 / 2).value == 1.0
    assert system.entropy_production_rate() == 0.0


def test_e7_mfpt_on_1d_well_against_kramers_quadrature() -> None:
    """1-D V = (x^2-1)^2/4, sigma = 0.6, start x=+1, target x<=0: estimator vs exact MFPT."""
    sigma, dt, n, t1 = 0.6, 2e-3, 4096, 60.0
    v = lambda x: (x * x - 1.0) ** 2 / 4.0                                       # noqa: E731
    # Gardiner's quadrature for the MFPT from a to the boundary b (reflecting at +inf):
    # T(a) = (2/s^2) int_b^a dy e^{2V(y)/s^2} int_y^inf dz e^{-2V(z)/s^2}
    ys = np.linspace(0.0, 1.0, 2001)
    zs = np.linspace(0.0, 4.0, 8001)
    inner = np.array([np.trapezoid(np.exp(-2 * v(zs[zs >= y]) / sigma**2), zs[zs >= y])
                      for y in ys])
    exact = 2.0 / sigma**2 * np.trapezoid(np.exp(2 * v(ys) / sigma**2) * inner, ys)
    gen = torch.Generator().manual_seed(4)
    steps = int(t1 / dt)
    x = torch.ones(n, dtype=torch.float64)
    ts = torch.arange(0, steps + 1, 50, dtype=torch.float64) * dt      # stored every 0.1
    stored = [x.clone()]
    for k in range(1, steps + 1):
        x = x + (-(x**3 - x)) * dt + sigma * math.sqrt(dt) * torch.randn(n, generator=gen,
                                                                         dtype=torch.float64)
        if k % 50 == 0:
            stored.append(x.clone())
    paths = torch.stack(stored)[:, :, None]
    target = rare_events.level_target(lambda z: z[..., 0], 0.0, above=False, sigma=sigma,
                                      dt_obs=0.1)
    times, observed = rare_events.first_passage_times(paths, ts, target)
    est = rare_events.mfpt(times, observed)
    assert observed.float().mean() > 0.9
    assert abs(est.value - exact) < max(0.08 * exact, 3 * est.mc_stderr)


# ----------------------------------------------------------------------------- E8
@needs_results
def test_e8_true_mfpt_reference_is_a_per_seed_simulation_2p19_vs_2p18() -> None:
    rows = [json.loads(f.read_text()) for f in sorted(RESULTS.glob("derived/six_axis/*.json"))]
    by_seed = {}
    for r in rows:
        by_seed.setdefault(r["seed"], set()).add(round(r["results"]["mfpt_true"]["value"], 9))
    assert all(len(v) == 1 for v in by_seed.values())      # one MC reference per seed
    assert all(0.08 < r["results"]["mfpt_true"]["mc_stderr"] < 0.11 for r in rows)
    def fam(rows_):
        return np.mean([r["results"]["mfpt_true"]["value"] for r in rows_])
    exploratory = [r for r in rows if r["lambda_phys"] in (0.0, 0.01)]
    registered = [r for r in rows if r["lambda_phys"] in (0.0, 1.0)]
    assert f"{fam(exploratory):.2f}" == "2.19" and f"{fam(registered):.2f}" == "2.18"


# ----------------------------------------------------------------------------- E10
@needs_results
def test_e10_collapse_guard_logic_and_the_baselines_20pct_underestimate() -> None:
    floor = math.sqrt(2) * 1e-3
    n = 300
    decay = [0.7 * 0.5 ** (k / 30) + floor for k in range(n)]            # to the floor
    assert collapse_verdict(decay, floor=floor).collapsed
    rising = [0.5 + 0.001 * k for k in range(n)]
    assert not collapse_verdict(rising, floor=floor).collapsed
    drift_down = [0.64 - 0.08 * k / n for k in range(n)]                   # 0.64 -> 0.56
    v = collapse_verdict(drift_down, floor=floor)
    assert not v.collapsed and v.half_lives < 1.0                          # a 20% fall: no flag
    traj = json.loads((BASELINE_RUN / "g_norm_trajectory.json").read_text())
    v = collapse_verdict(traj, floor=floor)
    assert not v.collapsed and v.tail_over_floor > 300
    assert abs(v.tail / (0.5 * math.sqrt(2)) - 0.8) < 0.05                # ~20% under sigma*sqrt(D)


# ----------------------------------------------------------------------------- T1
def test_t1_em_nll_logdet_delta_factors_and_ou_mle_targets() -> None:
    gen = torch.Generator().manual_seed(5)
    dt = 0.1
    traj = torch.randn(6, 3, 2, generator=gen, dtype=torch.float64)
    f = lambda t, z: torch.stack([-z[:, 0] + 0.5 * z[:, 1], -2.0 * z[:, 1]], -1)   # noqa: E731
    g = lambda t, z: torch.stack([0.3 + 0.1 * z[:, 0] ** 2, 0.5 + 0 * z[:, 1]], -1)  # noqa: E731
    loss = EulerMaruyamaNLL(dt=dt)(f, g, traj)
    z0, z1 = traj[:-1].reshape(-1, 2), traj[1:].reshape(-1, 2)
    r = z1 - z0 - f(T0, z0) * dt
    var = g(T0, z0) ** 2 * dt
    direct = 0.5 * ((r**2 / var).sum(-1) + torch.log(var).sum(-1) + 2 * math.log(2 * math.pi))
    assert float(loss) == pytest.approx(float(direct.mean()), rel=1e-10)
    # gaussian_nll against scipy's multivariate normal on a full covariance
    from scipy.stats import multivariate_normal
    cov = torch.tensor([[0.5, 0.2], [0.2, 0.3]], dtype=torch.float64)
    res = torch.tensor([[0.1, -0.4]], dtype=torch.float64)
    assert float(gaussian_nll(res, cov[None])) == pytest.approx(
        -multivariate_normal(cov=cov.numpy()).logpdf(res[0].numpy()), rel=1e-10)
    # OU: minimising the EM NLL over (a, s) on exact transitions recovers the closed-form
    # targets Ahat = (e^{-k D} - 1)/D and Ghat = s^2 (1 - e^{-2kD})/(2kD), not (k, s^2).
    kappa, sigma, delta, n = 1.5, 0.7, 0.1, 400_000
    x0 = torch.randn(n, 1, generator=gen, dtype=torch.float64) * sigma / math.sqrt(2 * kappa)
    a = math.exp(-kappa * delta)
    x1 = a * x0 + sigma * math.sqrt((1 - a * a) / (2 * kappa)) * torch.randn(
        n, 1, generator=gen, dtype=torch.float64)
    traj = torch.stack([x0, x1])
    theta = torch.tensor([-1.0, math.log(0.5)], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([theta], max_iter=200, tolerance_grad=1e-12,
                            line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad()
        val = EulerMaruyamaNLL(dt=delta)(lambda t, z: theta[0] * z,
                                         lambda t, z: torch.exp(theta[1]).expand_as(z), traj)
        val.backward()
        return val
    opt.step(closure)
    a_hat, g_hat = float(theta[0].detach()), float(torch.exp(2 * theta[1].detach()))
    assert abs(a_hat - (a - 1) / delta) < 0.01
    assert abs(g_hat - sigma**2 * (1 - a * a) / (2 * kappa * delta)) < 0.01 * sigma**2
    assert g_hat < 0.9 * sigma**2                                   # the O(Delta) under-estimate


# ----------------------------------------------------------------------------- T2
def test_t2_lna_moments_exact_on_a_linear_sde_and_sigma_argmin_on_the_double_well() -> None:
    a_mat = torch.tensor([[-1.0, 2.0], [0.0, -3.0]], dtype=torch.float64)
    g_diag = torch.tensor([0.5, 0.25], dtype=torch.float64)
    drift = lambda t, z: z @ a_mat.T                                              # noqa: E731
    diffusion = lambda t, z: g_diag.expand_as(z)                                  # noqa: E731
    z0 = torch.tensor([[0.6, -0.3], [1.0, 1.0]], dtype=torch.float64)
    span = 0.5
    m, p = lna_moments(drift, diffusion, z0, span=span, dt=1e-4)
    exp_a = torch.linalg.matrix_exp(a_mat * span)
    mean_exact = z0 @ exp_a.T
    # Q = int_0^span e^{As} G e^{A^T s} ds by fine quadrature
    ss = torch.linspace(0, span, 20_001, dtype=torch.float64)
    gg = torch.diag(g_diag**2)
    integrand = torch.stack([torch.linalg.matrix_exp(a_mat * s) @ gg
                             @ torch.linalg.matrix_exp(a_mat * s).T for s in ss])
    q_exact = torch.trapezoid(integrand, ss, dim=0)
    assert torch.allclose(m, mean_exact, atol=2e-4)
    assert torch.allclose(p[0], q_exact, atol=2e-4) and torch.allclose(p[1], q_exact, atol=2e-4)
    # On the double well at Delta = 0.1 with the TRUE drift, the LNA interval likelihood's
    # sigma argmin sits within a few % of sigma, where the frozen-drift EM term's sits ~15%
    # low (M4 / T1): the +MIC cells carry this second, less biased transition term.
    system = DoubleWell2D(sigma=0.5).double()
    gen = torch.Generator().manual_seed(6)
    ctx = SeedContext(6, torch.Generator().manual_seed(6))
    z_init = system.sample_stationary(2048, generator=gen).double()
    ts = torch.linspace(0.0, 1.0, 11, dtype=torch.float64)
    bm = BrownianSpec(size=(2048, 2), t0=0.0, t1=1.0, stream="audit:t2", dt=1e-3).build(
        ctx, dtype=torch.float64)
    gt = SDESolver(method="euler", dt=1e-3).integrate(system, z_init, ts, bm=bm)
    scales = torch.linspace(0.7, 1.15, 19, dtype=torch.float64)
    lna = LNAContinuity(dt=1e-2)
    em = EulerMaruyamaNLL(dt=0.1)
    def nll(term, s):
        return float(term(lambda t, z: system.drift(t, z),
                          lambda t, z: (s * system.sigma).expand_as(z), gt) if term is em
                     else term(lambda t, z: system.drift(t, z),
                               lambda t, z: (s * system.sigma).expand_as(z), gt, 0.1))
    s_lna = float(scales[int(np.argmin([nll(lna, s) for s in scales]))])
    s_em = float(scales[int(np.argmin([nll(em, s) for s in scales]))])
    print(f"T2 double well Delta=0.1 sigma argmin: LNA {s_lna:.3f} sigma, EM {s_em:.3f} sigma")
    assert 0.97 <= s_lna <= 1.08 and s_em <= 0.9


# ----------------------------------------------------------------------------- T3
def test_t3_f_phys_is_the_exact_drift_minus_grad_v() -> None:
    src = (ROOT / "scripts" / "run_extrapolation.py").read_text()
    assert "f_phys=system" in src                     # scripts/run_extrapolation.py, train(...)
    system = DoubleWell2D(sigma=0.5).double()
    z = torch.randn(256, 2, dtype=torch.float64, generator=torch.Generator().manual_seed(7))
    zz = z.clone().requires_grad_(True)
    grad_v = torch.autograd.grad(system.potential(zz).sum(), zz)[0]
    assert torch.allclose(system.drift(T0, z), -grad_v, atol=1e-10)
    res = DriftResidual(system.drift, n_sample=None)
    assert float(res(system.drift, z, z)) == 0.0      # zero at the exact drift


# ----------------------------------------------------------------------------- T4
def test_t4_mic_sampler_half_half_and_k4_segments_inert_for_the_lna_term() -> None:
    s = MICSampler(low=(-1.0, -1.0), high=(1.0, 1.0), log_low=(1e-3, 1e-3),
                   log_high=(1.0, 1.0), signed=True)
    z = s.sample(2000, generator=torch.Generator().manual_seed(8))
    small = (z.abs() < 1e-2).all(-1).float().mean()
    assert 0.04 < float(small) < 0.07                 # log half: P(both |.|<1e-2) = (1/3)^2 / 2
    assert bool((z.abs() <= 1.0).all())
    cfg = _cfg("NeuralSDE+MIC")
    assert cfg.core.mic_num_segments == 4 and cfg.sde.continuity_loss == "lna"
    assert cfg.core.mic_batch == 64 and _cfg("NeuralSDE").core.mic_batch == 64
    # the continuity term under `lna` is independent of the number of shooting segments
    torch.manual_seed(0)
    net = MPINeuralSDE(state_dim=2, hidden=16, layers=3, g_hidden=8, g_layers=2,
                       wrapper="softclamp").double()
    system = DoubleWell2D(sigma=0.5).double()
    ts = torch.linspace(0.0, 0.8, 9, dtype=torch.float64)
    z0 = torch.tensor([[0.3, 0.2], [-0.5, 0.1], [0.9, -0.9], [0.0, 0.0]], dtype=torch.float64)
    solver = SDESolver(method="euler", dt=1e-2)
    ctx = SeedContext(0, torch.Generator().manual_seed(0))
    out = {}
    for k in (2, 4):
        bm = BrownianSpec(size=(4, 2), t0=0.0, t1=0.8, stream="audit:t4", dt=1e-2).build(
            ctx, dtype=torch.float64)
        out[k] = _terms(net, system, solver, z0, ts, bm, use_mic=True, n_segments=k,
                        data_loss=EulerMaruyamaNLL(dt=0.1), cont_loss=LNAContinuity(dt=1e-2),
                        phys_loss=None)
    assert float(out[2]["cont"].detach()) == float(out[4]["cont"].detach())
    assert set(out[4]) == {"data", "cont", "reg"}


# ----------------------------------------------------------------------------- T5 / T6
@needs_results
def test_t5_t6_weighting_rule_and_architecture_constants_from_shipped_configs() -> None:
    for label in ("NeuralSDE", "NeuralSDE+phys", "NeuralSDE+MIC", "MPINeuralSDE"):
        cfg = _cfg(label)
        assert cfg.sde.lambda_reg == 1e-5 and cfg.sde.pinned_terms == ("reg", "phys")
        assert cfg.sde.weighting == "gradnorm" and cfg.sde.lambda_cont == 1.0
        names = ("data", *(("phys",) if "phys" in label or label == "MPINeuralSDE" else ()),
                 *(("cont",) if "MIC" in label or label == "MPINeuralSDE" else ()), "reg")
        w = _build_weighting(cfg, names)
        assert type(w).__name__ == ("PinnedTerms")
        assert type(w.inner).__name__ == "GradNormBalancer" and w.inner.ref == "data"
        assert w.inner.alpha == 0.1 and w.inner.lam_max == 1e3
    c = json.loads((BASELINE_RUN / "config.json").read_text())
    core, sde = c["core"], c["sde"]
    assert (core["hidden"], core["layers"], core["out_wrapper"], core["wrapper_limit"],
            core["softclamp_leak"]) == (128, 4, "softclamp", 20.0, 0.01)
    assert (sde["g_hidden"], sde["g_layers"], sde["g_min"], sde["g0"],
            sde["diffusion_head"]) == (64, 3, 1e-3, 0.1, "diagonal")
    assert (core["t1"], core["dt"], core["dt_obs"], core["epochs"], core["mic_batch"],
            core["mic_num_segments"]) == (10.0, 0.01, 0.1, 3000, 64, 4)
    assert sde["data_loss"] == "em_nll" and sde["continuity_loss"] == "lna"
    phys_run = next(RESULTS.glob("extrap/extrap.NeuralSDE+phys-*/config.json"))
    phys_cfg = json.loads(phys_run.read_text())
    assert phys_cfg["sde"]["physics_anchor"] == "drift"
