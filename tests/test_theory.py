"""Audit 2026-08-21: independent numerical / symbolic checks of the paper's theory (M1-M7).

Each test re-derives the stated result by a route that does not share code with the
implementation it checks (closed forms, brute-force enumeration, exact-transition sampling,
SymPy), and pins the numbers the manuscript quotes.  Item IDs (M1-M7) are the 2026-08-21 audit's.
"""

from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import sympy as sp
import torch

from mpinde.experiments.power import holm
from mpinde.sde.model import MPINeuralSDE
from mpinde.systems.sde.double_well_2d import DoubleWell2D

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "scripts"))
from shipped import load_checkpoint  # noqa: E402  (scripts/ is not a package)

RESULTS = _ROOT / "results"
BASELINE_RUN = RESULTS / "extrap" / "extrap.NeuralSDE-4307d3bcd30c-0"
needs_results = pytest.mark.skipif(not BASELINE_RUN.exists(), reason="shipped results/ absent")


def _load(run_dir: Path) -> MPINeuralSDE:
    return load_checkpoint(run_dir)[0].double().eval()


# ----------------------------------------------------------------------------- M1
@needs_results
def test_m1_lemma2_constants_dominate_bruteforce_on_trained_weights() -> None:
    """Lemma 2 / Thm 3: certificate constants vs brute-force maxima on a shipped checkpoint."""
    model = _load(BASELINE_RUN)
    drift, head = model.drift_net, model.diff_head
    leak, limit = drift.wrapper.leak, drift.wrapper.limit
    lin = [m for m in drift.net if isinstance(m, torch.nn.Linear)]
    lip_f = (1.0 + leak) * math.prod(float(torch.linalg.matrix_norm(m.weight.detach(), 2))
                                     for m in lin)
    cert = model.diffusion_certificate()

    g = torch.linspace(-4.0, 4.0, 161, dtype=torch.float64)
    gx, gy = torch.meshgrid(g, g, indexing="ij")
    far = torch.randn(2000, 2, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    far = far * torch.logspace(-2, 3, 2000, dtype=torch.float64)[:, None]
    z = torch.cat([torch.stack([gx.ravel(), gy.ravel()], -1), far])
    t0 = torch.zeros((), dtype=torch.float64)

    jac_f = torch.func.vmap(torch.func.jacrev(lambda r: drift(t0, r[None])[0]))(z).detach()
    assert float(torch.linalg.matrix_norm(jac_f, 2).max()) <= lip_f
    jac_g = torch.func.vmap(torch.func.jacrev(lambda r: head(t0, r[None])[0]))(z).detach()
    assert float(torch.linalg.matrix_norm(jac_g, "fro").max()) <= cert["lipschitz"]
    with torch.no_grad():
        gv = head(t0, z)
        assert float(gv.max()) <= cert["sup_entry"] and float(gv.min()) > head.g_min
        # The drift is BOUNDED, not merely of linear growth: the last hidden layer is tanh,
        # so |h| <= ||W_n||_1 + |c_n| and Phi_L of a bounded input is bounded.
        w_last, b_last = lin[-1].weight.detach(), lin[-1].bias.detach()
        h_bound = float((w_last.abs().sum(1) + b_last.abs()).max())
        f_bound = limit * math.tanh(h_bound / limit) + leak * h_bound
        huge = torch.tensor([[1e6, -1e6], [1e9, 1e9], [-3e7, 2e5]], dtype=torch.float64)
        assert float(drift(t0, huge).abs().max()) <= f_bound + 1e-9
        assert float(drift(t0, z).abs().max()) <= f_bound + 1e-9


# ----------------------------------------------------------------------------- M2
def test_m2_prop1_prop4_identity_non_gaussian_monte_carlo() -> None:
    """Prop 1 / Prop 4: E||X - Xhat||^2 = V + Vhat + ||mu - m||^2 for independent X, Xhat."""
    rng = np.random.default_rng(2026)
    n = 4_000_000
    x = np.stack([rng.exponential(2.0, n), rng.uniform(-1.0, 3.0, n)], 1)      # non-Gaussian
    xh = np.stack([rng.standard_t(5, n), rng.laplace(0.7, 0.3, n)], 1)           # non-Gaussian
    mu, m = x.mean(0), xh.mean(0)
    v, vh = ((x - mu) ** 2).sum(1).mean(), ((xh - m) ** 2).sum(1).mean()
    lhs = ((x - xh) ** 2).sum(1).mean()
    rhs = v + vh + ((mu - m) ** 2).sum()
    assert abs(lhs - rhs) < 3e-3 * rhs
    # Prop 1: same-law independent draw pays 2V; the mean pays V.
    x2 = np.stack([rng.exponential(2.0, n), rng.uniform(-1.0, 3.0, n)], 1)
    assert abs(((x - x2) ** 2).sum(1).mean() - 2 * v) < 3e-3 * 2 * v
    assert abs(((x - mu) ** 2).sum(1).mean() - v) < 1e-12


# ----------------------------------------------------------------------------- M3
def test_m3_prop6iii_ou_crn_collapsed_error_exact_transitions() -> None:
    """Prop 6(iii): E e_t^2 = sigma^2 (1 - e^{-2 kappa t}) / (2 kappa), exact OU sampling."""
    kappa, sigma, x0 = 1.7, 0.8, 0.4
    rng = np.random.default_rng(3)
    n, h, steps = 2_000_000, 0.05, 60
    x = np.full(n, x0)
    xh = x0
    a, s = math.exp(-kappa * h), sigma * math.sqrt((1 - math.exp(-2 * kappa * h)) / (2 * kappa))
    for k in range(1, steps + 1):
        x = a * x + s * rng.standard_normal(n)   # exact OU transition, same W for both
        xh = a * xh                                # collapsed model: same drift, g = 0
        t = k * h
        exact = sigma**2 * (1 - math.exp(-2 * kappa * t)) / (2 * kappa)
        if k in (4, 20, 60):
            e2 = np.mean((x - xh) ** 2)
            assert abs(e2 - exact) < 4e-3 * exact
    assert exact < sigma**2 / (2 * kappa) and abs(exact - sigma**2 / (2 * kappa)) < 1e-4


# ----------------------------------------------------------------------------- M4
def test_m4_thm7_ou_leading_bias_is_minus_kappa_delta_g() -> None:
    """Theorem 2 (thm:embias) on OU at several Delta: (Ghat - G)/(Delta G) -> -kappa.

    Closed form and Monte Carlo.
    """
    kappa, sigma = 2.0, 0.6
    g_true = sigma**2
    rng = np.random.default_rng(4)
    n = 3_000_000
    for delta in (0.2, 0.1, 0.05, 0.025):
        x0 = rng.normal(0.0, sigma / math.sqrt(2 * kappa), n)            # stationary start
        a = math.exp(-kappa * delta)
        s = sigma * math.sqrt((1 - a * a) / (2 * kappa))
        x1 = a * x0 + s * rng.standard_normal(n)
        y = x1 - x0 - (-kappa * x0) * delta                               # EM residual, true f
        ghat = np.mean(y * y) / delta
        closed = g_true * ((1 - a * a) / (2 * kappa * delta) + (a - 1 + kappa * delta) ** 2
                           / (2 * kappa * delta))
        assert abs(ghat - closed) < 4e-3 * closed
        # leading bias -kappa*Delta*G: relative slope within O(Delta) of -kappa
        slope = (closed - g_true) / (delta * g_true)
        assert abs(slope + kappa) < 1.6 * kappa * kappa * delta + 1e-9
    # and it is -kappa exactly in the limit (the series of the closed form)
    d = sp.symbols("Delta", positive=True)
    k = sp.Rational(2)
    expr = ((1 - sp.exp(-2 * k * d)) / (2 * k * d)
            + (sp.exp(-k * d) - 1 + k * d) ** 2 / (2 * k * d))
    assert sp.series(expr, d, 0, 2).removeO() == 1 - k * d


def _em_sigma2_ratio(system: DoubleWell2D, z0: torch.Tensor, delta: float,
                     dt: float, gen: torch.Generator) -> float:
    """sigma_hat^2 / sigma^2 of the EM moment estimator at the TRUE drift from states z0."""
    z = z0.clone()
    steps = round(delta / dt)
    t0 = torch.zeros(())
    with torch.no_grad():
        for _ in range(steps):
            z = z + system.drift(t0, z) * dt + float(system.sigma) * math.sqrt(dt) * torch.randn(
                z.shape, generator=gen, dtype=z.dtype)
        y = z - z0 - system.drift(t0, z0) * delta
    return float((y * y).sum(-1).mean() / (2.0 * delta)) / float(system.sigma) ** 2


def test_m4_em_bias_on_the_double_well_at_delta_0p1() -> None:
    """Theorem 2 (thm:embias) on the paper's double well at Delta = 0.1.

    Stationary vs near-origin vs MIC states.

    Numbers recorded by the 2026-08-21 audit (M4); the assertions pin the qualitative content only:
    stationary states under-estimate (as the baseline's 20% does), near-origin states do not.
    """
    torch.manual_seed(0)
    system = DoubleWell2D(sigma=0.5).double()
    gen = torch.Generator().manual_seed(5)
    n = 20_000
    z_stat = system.sample_stationary(n, generator=gen).double()
    z_origin = (torch.rand(n, 2, generator=gen, dtype=torch.float64) * 2 - 1) * 0.05
    mag = torch.exp(torch.rand(n, 2, generator=gen, dtype=torch.float64)
                    * (math.log(1.0) - math.log(1e-3)) + math.log(1e-3))
    sign = torch.randint(0, 2, (n, 2), generator=gen).double() * 2 - 1
    z_mic_log = mag * sign                       # the MIC sampler's log-uniform half
    r_stat = _em_sigma2_ratio(system, z_stat, 0.1, 1e-3, gen)
    r_origin = _em_sigma2_ratio(system, z_origin, 0.1, 1e-3, gen)
    r_miclog = _em_sigma2_ratio(system, z_mic_log, 0.1, 1e-3, gen)
    print(f"M4 double well Delta=0.1: sigma2 ratio stationary={r_stat:.3f} "
          f"near-origin={r_origin:.3f} MIC-log-half={r_miclog:.3f}")
    assert 0.6 < r_stat < 0.85        # under-estimate; paper quotes 0.72 and baseline 0.80 sigma
    # J has eigenvalues +8, -4 at the saddle (Tr J = 4): first-order bias is +2*Delta*sigma^2 > 0
    assert r_origin > 0.95
    assert r_miclog > 1.0             # cubic drift growth past the wells over-inflates the residual


# ----------------------------------------------------------------------------- M5
def test_m5_prop8_divergence_free_current_wells_saddle_hessian() -> None:
    """Prop 8: div J[rho_inf] = 0 symbolically; wells +-(1/4,1/4), saddle 0; curvatures."""
    x1, x2 = sp.symbols("x1 x2", real=True)
    s = sp.symbols("sigma", positive=True)
    v_pot = ((4 * (x1 + x2) ** 2 - 1) ** 2 + 4 * (x1 - x2) ** 2) / 4
    rho = sp.exp(-2 * v_pot / s**2)
    grad = lambda f: sp.Matrix([sp.diff(f, x1), sp.diff(f, x2)])  # noqa: E731
    cur = -grad(v_pot) * rho - (s**2 / 2) * grad(rho)
    div = sp.diff(cur[0], x1) + sp.diff(cur[1], x2)
    assert sp.simplify(div) == 0
    assert sp.simplify(cur[0]) == 0 and sp.simplify(cur[1]) == 0
    crit = sp.solve(list(grad(v_pot)), [x1, x2], dict=True)
    pts = {(sp.nsimplify(c[x1]), sp.nsimplify(c[x2])) for c in crit}
    q = sp.Rational(1, 4)
    assert pts == {(q, q), (-q, -q), (0, 0)}
    hess = sp.hessian(v_pot, (x1, x2))
    for w in ((q, q), (-q, -q)):
        ev = sorted(float(e) for e in hess.subs({x1: w[0], x2: w[1]}).eigenvals())
        assert ev == [4.0, 16.0]                # eigenvalues of -grad^2 V: -16, -4
        assert v_pot.subs({x1: w[0], x2: w[1]}) == 0
    ev0 = sorted(float(e) for e in hess.subs({x1: 0, x2: 0}).eigenvals())
    # saddle: Hessian [[-2,-6],[-6,-2]] -> eigenvalues -8, 4 (NOT -4, 4); V(0) = 1/4
    assert ev0 == [-8.0, 4.0] and v_pot.subs({x1: 0, x2: 0}) == sp.Rational(1, 4)
    # Jacobian of the drift is symmetric (Prop 8 iii)
    jac = -hess
    assert sp.simplify(jac - jac.T) == sp.zeros(2, 2)


# ----------------------------------------------------------------------------- M6
def _p_signflip(d: np.ndarray) -> float:
    obs = abs(d.sum())
    hits = sum(abs(float(np.dot(e, d))) >= obs - 1e-12
               for e in itertools.product((-1.0, 1.0), repeat=len(d)))
    return hits / 2 ** len(d)


def _holm(p: list[float]) -> list[float]:
    m = len(p)
    order = np.argsort(p)
    adj = [0.0] * m
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def test_m6_lemma10_signflip_and_holm_minima_by_enumeration() -> None:
    """Lemma (lem:pmin): min sign-flip p = 2^{1-n} at n=5,10; Holm floors for the paper's
    families, M=27 (0.0527 at n=10) and 42 (0.082); and the mixed-n floor of the 27-family."""
    rng = np.random.default_rng(6)
    for n in (5, 10):
        best = min(_p_signflip(np.abs(rng.normal(size=n)) + 0.1) for _ in range(20))
        assert best == 2.0 ** (1 - n)
        mixed = rng.normal(size=n)
        mixed[0] = -abs(mixed[0]) if (mixed[1:] > 0).all() else mixed[0]
        if (mixed > 0).sum() not in (0, n):
            assert _p_signflip(mixed) >= 2.0 ** (2 - n)
    for m, n, want in ((27, 10, 0.0527), (42, 10, 0.082), (27, 5, 1.0), (15, 10, 0.0293)):
        ps = [2.0 ** (1 - n)] + [1.0] * (m - 1)
        assert abs(min(_holm(ps)) - min(1.0, m * 2.0 ** (1 - n))) < 1e-12
        assert abs(min(_holm(ps)) - want) < 6e-4
    # the paper's accuracy family mixes 18 contrasts at n=10 with 9 at n=5: an n=5 contrast
    # ranked after the eighteen n=10 ones cannot fall below 9 * 2^-4 = 0.5625 (appendix, after
    # the lemma), while the family-wide floor 27 * 2^-9 is attained only by an n=10 contrast.
    adj = _holm([2.0**-9] * 18 + [2.0**-4] * 9)
    assert abs(min(adj[:18]) - 27 * 2.0**-9) < 1e-12
    assert abs(min(adj[18:]) - 0.5625) < 1e-12
    # the repository's holm() agrees with the independent one on random inputs
    for _ in range(50):
        ps = list(rng.uniform(0, 1, size=rng.integers(1, 20)))
        assert np.allclose(holm(ps), _holm(ps))


def test_m6_lemma9_additive_scores_give_s_zero_and_old_rule_fires() -> None:
    """Lemma 9 against the implementation: S = 0 and verdict ADDITIVE on additive data."""
    from mpinde.experiments.power import closure_interaction
    rng = np.random.default_rng(7)
    mu, a, b = 1.0, -0.3, -0.2
    eps = rng.normal(0, 1e-9, size=5)             # seed noise tiny; exact additivity otherwise
    base, phys, mic, both = mu + eps, mu + a + eps, mu + b + eps, mu + a + b + eps
    ci = closure_interaction(both=both, phys_only=phys, mic_only=mic, baseline=base)
    # Lemma 9 holds: S = 0 (to round-off) on the scale where the score is additive (raw).
    assert abs(ci.by_scale["raw"].s) < 1e-8
    # DEFECT E6 (2026-08-21 audit): the primary scale is log, on which raw-additive data reads
    # S_log = log(0.7*0.8/0.5) = +0.113 >> floor, and the raw-scale "agreement" check is a
    # bare sign test (`v.s > 0.0`) with no floor, so a round-off S_raw = +4e-17 counts as
    # agreement and the ruling is SYNERGY on exactly additive data.  Remove this assertion
    # when the rule is repaired.
    assert ci.by_scale["log"].s > 0 and ci.verdict == "SYNERGY"
    assert min(phys.mean(), mic.mean()) - both.mean() == pytest.approx(min(abs(a), abs(b)))
    # log-additive (multiplicative) data: S_log = 0 and the ruling is ADDITIVE
    base, phys, mic, both = mu + eps, mu * 0.7 + eps, mu * 0.8 + eps, mu * 0.56 + eps
    ci = closure_interaction(both=both, phys_only=phys, mic_only=mic, baseline=base)
    assert abs(ci.by_scale["log"].s) < 1e-7 and ci.verdict == "ADDITIVE"


# ----------------------------------------------------------------------------- M7
@needs_results
def test_m7_appendix_b_mechanism_ratio_recomputed_from_stored_init_logs() -> None:
    """App. B: 8.93e6 / 1404 = 6,364x from history.json[0]['phys'] of the lambda=1 runs."""
    vals: dict[str, list[float]] = {"NeuralSDE+phys": [], "MPINeuralSDE": []}
    for d in sorted((RESULTS / "extrap").glob("extrap.*")):
        if not (d / "history.json").exists():
            continue
        cfg = json.loads((d / "config.json").read_text())
        if cfg["core"]["epochs"] != 3000 or cfg["sde"]["lambda_phys"] != 1.0:
            continue
        if cfg["name"] != f"extrap.{cfg['method']}":
            continue  # main-sweep runs only: later arms (resid2, box, ozaki, ...) tag the name
        if cfg["method"] in vals:
            vals[cfg["method"]].append(json.loads((d / "history.json").read_text())[0]["phys"])
    assert len(vals["NeuralSDE+phys"]) == 5 and len(vals["MPINeuralSDE"]) == 5
    phys_only, both = np.mean(vals["NeuralSDE+phys"]), np.mean(vals["MPINeuralSDE"])
    assert abs(phys_only / 8.93e6 - 1) < 5e-3 and abs(both - 1404) < 1
    assert round(phys_only / both) == 6364


# ----------------------------------------------------------------------------- M8
@needs_results
def test_m8_gerr_mechanism_stationary_average_and_lambda_ceiling() -> None:
    """Appendix remark 'why the MIC cells escape the bias', pinned by independent routes.

    (i)  Averaging the drift-absorbed EM factor (1-e^{-2 k D})/(2 k D) over the exact
         stationary law -- Hessian eigenvalues from the closed form 2p'(u) and 4, not from
         autograd -- predicts the baseline g_err ~ 0.19, matching the shipped six-axis mean.
         Square root last (E[factor]^{1/2}, the likelihood-optimal global scale), not the
         mean of square roots, which Jensen puts at 0.23.
    (ii) The shipped checkpoints are spatially flat: baseline ||g_hat||/||g|| ~ 0.81 at
         wells, saddle and stationary probe alike; the MIC cells sit at ~1.
    (iii) Every MIC run's metrics.json records lambda_cont in [98, 1000] (median at the
         1e3 gradnorm ceiling) with lambda_data = 1; no non-MIC run carries a lambda_cont.
    """
    delta, sigma = 0.1, 0.5
    system = DoubleWell2D(sigma=sigma).double()
    gen = torch.Generator().manual_seed(0)
    z = system.sample_stationary(20000, generator=gen).double()
    u = z[:, 0] + z[:, 1]
    kap = torch.stack((96.0 * u * u - 8.0, torch.full_like(u, 4.0)), dim=-1)  # 2p'(u), 4
    x = 2.0 * kap * delta
    factor = torch.where(x.abs() < 1e-12, torch.ones_like(x), (1.0 - torch.exp(-x)) / x)
    predicted_gerr = float(1.0 - factor.mean().sqrt())
    assert abs(predicted_gerr - 0.19) < 0.01

    shards = sorted((RESULTS / "derived" / "six_axis").glob("NeuralSDE.lam0.s*.json"))
    assert len(shards) == 10
    measured = np.mean(
        [json.loads(p.read_text())["results"]["g_err"]["value"] for p in shards])
    assert abs(predicted_gerr - measured) < 0.02

    probes = {
        "wells": torch.tensor([[0.25, 0.25], [-0.25, -0.25]], dtype=torch.float64),
        "saddle": torch.zeros(1, 2, dtype=torch.float64),
        "stationary": z[:4096],
    }
    runs = {
        "NeuralSDE": "extrap.NeuralSDE-4307d3bcd30c-0",
        "NeuralSDE+MIC": "extrap.NeuralSDE+MIC-2296301d10ec-0",
        "MPINeuralSDE": "extrap.MPINeuralSDE-4033bdca050c-0",
    }
    zero = torch.zeros((), dtype=torch.float64)
    for method, name in runs.items():
        model = _load(RESULTS / "extrap" / name)
        with torch.no_grad():
            ratios = [float((model.diffusion(zero, pts).norm(dim=-1)
                             / (sigma * math.sqrt(2.0))).mean()) for pts in probes.values()]
        lo, hi = (0.78, 0.84) if method == "NeuralSDE" else (0.97, 1.02)
        assert all(lo < r < hi for r in ratios), (method, ratios)
        assert max(ratios) - min(ratios) < 0.02, (method, ratios)  # spatially flat

    lam_cont: list[float] = []
    for d in sorted((RESULTS / "extrap").glob("extrap.*")):
        if not (d / "metrics.json").exists():
            continue
        metrics = json.loads((d / "metrics.json").read_text())
        cfg = json.loads((d / "config.json").read_text())
        if cfg["method"] in ("NeuralSDE+MIC", "MPINeuralSDE"):
            lam_cont.append(metrics["lambda_cont"])
            assert 98.0 <= metrics["lambda_cont"] <= 1000.0, d.name
            assert metrics["lambda_data"] == 1.0, d.name
        else:
            assert "lambda_cont" not in metrics, d.name
    assert len(lam_cont) > 100 and float(np.median(lam_cont)) > 900.0
