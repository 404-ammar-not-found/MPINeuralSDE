"""Two-point calibration of the §6 axis-3b metrics against exact Tier-1 targets.

Run for the numbers, not just the pass/fail::

    python -m pytest tests/test_thermo.py -s          # asserts + printed calibration table
    python tests/test_thermo.py                       # same, no pytest

The rig is ``systems.sde.DoubleWell2D`` with its controlled divergence-free circulation
``kappa`` switched on, which is what turns axis 3b from "is it zero" into a two-point curve:

    f_kappa(x) = -grad V(x) + kappa * J grad V(x),     J = [[0, -1], [1, 0]] .

``J`` is antisymmetric and ``div(J grad V) = 0``, and ``(J grad V) . grad rho = 0`` because
``grad rho ∝ grad V``, so ``div(f_kappa rho_inf) = 0`` for every ``kappa``: the circulation
leaves the exact invariant density untouched and adds only a stationary current.

**Independent targets.**  Everything the metrics are scored against is derived here a second
time, by a different route from the system module's, and the two are asserted equal:

    system module   e_p = (2 kappa^2 / sigma^2) E[||grad V||^2]      (scipy quad in u)
    this file       e_p = kappa^2 E[lap V],  lap V = 96(x1+x2)^2 - 4 (400k-point grid in u)
    R_db            = kappa sqrt(E[(lap V)^2])                       (curl of J grad V = lap V)

The two ``e_p`` routes are equal only through the integration-by-parts identity
``E[||grad V||^2] = (sigma^2/2) E[lap V]``, so their agreement is a real check of both, not a
tautology.  Measured: both give ``16.451267652280023`` at ``sigma = 0.5, kappa = 1``.
"""

from __future__ import annotations

import math
from functools import cache

import pytest
import torch

from mpinde.metrics.thermo import (
    detailed_balance_residual,
    effective_temperature,
    entropy_production_path,
    entropy_production_score,
    fdt_residual,
)
from mpinde.systems.sde.double_well_2d import DoubleWell2D


@pytest.fixture(scope="module", autouse=True)
def _float64() -> object:
    """Targets here are exact; float32 noise would mask the zero at ``kappa = 0``.

    Autouse **and** module-scoped with a restore, never a bare module-level
    ``torch.set_default_dtype``: that leaks into every module pytest collects afterwards and
    silently changes their arithmetic (it did -- it broke ``test_integration.py``, which
    builds a float32 system and feeds it to torchsde).
    """
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(previous)


# sigma = 0.5 puts the barrier at 2 V_barrier / sigma^2 = 2 k_B T, shallow enough that a
# 20-time-unit run mixes between wells.  A *calibration* choice (honest stationary averages in
# seconds), not the science setting -- the paper's noise sweep is separate.
SIGMA = 0.5
KAPPA = 1.0  # circulation strength for the non-equilibrium calibration point
D_MAT = SIGMA**2 / 2  # Fokker-Planck diffusion matrix D = 1/2 g g^T, isotropic

N_PATHS = 512
DT_SIM = 1e-3
DT_STORE = 5e-3  # observation interval fed to the path estimator
T_TOTAL = 20.0
N_STATES = 8192  # i.i.d. rho_inf draws for the plug-in / Jacobian estimators
SEED = 0
T0 = torch.tensor(0.0)  # the system is autonomous; t is bound once and never varies


def _system(kappa: float) -> DoubleWell2D:
    return DoubleWell2D(sigma=SIGMA, circulation=kappa)


def _drift_fn(kappa: float):
    """``z -> f(z)``: the autonomous field the metrics consume (module-level ``DriftFn``)."""
    sys = _system(kappa)
    return lambda z: sys.drift(T0, z)


def _score(z: torch.Tensor) -> torch.Tensor:
    """grad log rho_inf = -2 grad V / sigma^2, analytic; checked against the system below."""
    return -2.0 * _system(0.0).grad_potential(z) / SIGMA**2


# --------------------------------------------------- independent closed-form reference


def _lap_v(z: torch.Tensor) -> torch.Tensor:
    """lap V = 96 (x1+x2)^2 - 4;  also the curl of (J grad V), hence *both* targets below."""
    return 96 * (z[..., 0] + z[..., 1]) ** 2 - 4


@cache
def _quad() -> dict[str, float]:
    """E_rho[.] by 1-D quadrature in u = x1+x2 (w = x1-x2 integrates out analytically).

    rho factorises as exp(-(4u^2-1)^2 / 2 sigma^2) * exp(-2 w^2 / sigma^2), so w is exactly
    N(0, sigma^2/4) and only u needs a grid.  Support [-2, 2]: the integrand is
    exp(-2(4u^2-1)^2) at sigma = 0.5, ~e^-450 at |u| = 2, far below float64 resolution.
    """
    u = torch.linspace(-2.0, 2.0, 400_001)
    logp = -((4 * u**2 - 1) ** 2) / (2 * SIGMA**2)
    p = torch.exp(logp - logp.max())
    p = p / p.sum()

    def e(f: torch.Tensor) -> float:
        return float((p * f).sum())

    lap = 96 * u**2 - 4
    return {
        "E_lapV": e(lap),
        "E_lapV2": e(lap**2),
        # ||grad V||^2 = 2 (16u^3 - 4u)^2 + 8 w^2, and E[w^2] = sigma^2/4
        "E_gradV2": 2 * e((16 * u**3 - 4 * u) ** 2) + 2 * SIGMA**2,
    }


def _simulate(kappa: float, z0: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Euler-Maruyama, returning (T, B, D) states every DT_STORE.  Ito, additive noise.

    Deliberately *not* the repo solver wrapper: the point of a calibration file is that the
    metric and the data-generating code do not share a bug.  EM's own bias in ``rho_inf`` is
    measured, not assumed -- see :func:`test_path_estimator_dt_bias`.
    """
    drift = _drift_fn(kappa)
    sub = round(DT_STORE / DT_SIM)
    z, out = z0.clone(), [z0.clone()]
    root_dt = math.sqrt(DT_SIM)
    for k in range(round(T_TOTAL / DT_SIM)):
        z = z + drift(z) * DT_SIM + SIGMA * root_dt * torch.randn(z.shape, generator=gen)
        if (k + 1) % sub == 0:
            out.append(z.clone())
    return torch.stack(out)


@cache
def _rig() -> dict[str, torch.Tensor]:
    """One simulation run shared by every test (module cache, ~3 s on one CPU core)."""
    gen = torch.Generator().manual_seed(SEED)
    eq = _system(0.0)  # rho_inf is kappa-independent, so one sampler serves both points
    out = {"states": eq.sample_stationary(N_STATES, generator=gen)}
    z0 = eq.sample_stationary(N_PATHS, generator=gen)
    for kappa in (0.0, KAPPA):
        paths = _simulate(kappa, z0, gen)
        assert torch.isfinite(paths).all(), f"EM blew up at kappa={kappa}"
        out[f"paths{kappa}"] = paths
    return out


# --------------------------------------------------------------------------- derivations


def test_derivation_drift_score_and_laplacian():
    """Rule 2: the stated drift, the score and lap V are checked by autograd, not trusted."""
    z = _system(0.0).sample_stationary(256, generator=torch.Generator().manual_seed(1))
    zg = z.clone().requires_grad_(True)

    # the specification writes the gradient drift out explicitly; the system must reproduce it
    u = zg[..., 0] + zg[..., 1]
    brief = torch.stack(
        [
            -16 * u**3 + 2 * zg[..., 0] + 6 * zg[..., 1],
            -16 * u**3 + 6 * zg[..., 0] + 2 * zg[..., 1],
        ],
        dim=-1,
    )
    assert (brief - _drift_fn(0.0)(zg)).abs().max() < 1e-10, "system drift != brief drift"

    # score: analytic form vs autograd through the system's own log-density
    lr = _system(0.0).stationary_log_density(zg)
    (g,) = torch.autograd.grad(lr.sum(), zg, create_graph=True)
    assert (g - _score(zg)).abs().max() < 1e-10, "grad log rho_inf disagrees with -2 grad V/s^2"

    lap = sum(torch.autograd.grad(g[:, i].sum(), zg, retain_graph=True)[0][:, i] for i in range(2))
    # g = -2 grad V / sigma^2, so div g = -2 lap V / sigma^2
    assert (lap * (-(SIGMA**2) / 2) - _lap_v(zg)).abs().max() < 1e-8, "lap V != 96(x1+x2)^2-4"


def test_derivation_circulation_preserves_rho():
    """div(f_kappa rho) = 0 for every kappa: the circulation is a pure stationary current."""
    z = _system(0.0).sample_stationary(256, generator=torch.Generator().manual_seed(2))
    grad_v = _system(0.0).grad_potential(z)
    rot = torch.stack([-grad_v[..., 1], grad_v[..., 0]], dim=-1)  # J grad V
    for kappa in (0.0, 0.5, KAPPA):
        zg = z.clone().requires_grad_(True)
        # current velocity v = f - D grad log rho;  claim: v == kappa J grad V exactly
        v = _drift_fn(kappa)(zg) - D_MAT * _score(zg)
        assert (v - kappa * rot).abs().max() < 1e-10, "current velocity != kappa J grad V"
        # div(rho v) = rho (div v + v . grad log rho);  the bracket must vanish
        div_v = sum(
            torch.autograd.grad(v[:, i].sum(), zg, retain_graph=True)[0][:, i] for i in range(2)
        )
        flux = div_v + (v * _score(zg)).sum(-1)
        assert flux.abs().max() < 1e-8, f"nonzero stationary flux at kappa={kappa}"


def test_targets_agree_with_system_module():
    """The two independent routes to e_p, and the identity that links them."""
    q = _quad()
    # E[||grad V||^2] = (sigma^2/2) E[lap V] -- integration by parts against rho_inf
    lhs, rhs = q["E_gradV2"], (SIGMA**2 / 2) * q["E_lapV"]
    assert abs(lhs - rhs) / rhs < 1e-9, (lhs, rhs)
    for kappa in (0.0, KAPPA):
        mine = kappa**2 * q["E_lapV"]
        theirs = _system(kappa).entropy_production_rate()
        print(f"kappa={kappa}: e_p  this file {mine!r}   system module {theirs!r}")
        assert abs(mine - theirs) <= 1e-9 * max(theirs, 1.0)


# --------------------------------------------------------------------- two-point calibration


def test_entropy_production_two_point():
    """Both estimator families, at kappa = 0 (target 0) and kappa = 1 (target kappa^2 E[lap V])."""
    rig, q = _rig(), _quad()
    states = rig["states"]
    print(f"\nexact: E[lap V]={q['E_lapV']:.6f}  sqrt(E[(lap V)^2])={q['E_lapV2'] ** 0.5:.6f}")
    for kappa in (0.0, KAPPA):
        target = kappa**2 * q["E_lapV"]
        plug = entropy_production_score(_drift_fn(kappa), _score, states, D_MAT)
        path = entropy_production_path(rig[f"paths{kappa}"], _drift_fn(kappa), DT_STORE, D_MAT)
        print(
            f"kappa={kappa}: target e_p={target:10.5f} | "
            f"plug-in {plug.value:11.7f} +/- {plug.mc_stderr:.7f} | "
            f"path {path.value:9.5f} +/- {path.mc_stderr:.5f} "
            f"(bias {path.value - target:+.5f} at dt_obs={DT_STORE})"
        )
        # plug-in is exact in expectation: MC error only, so 4 sigma is a real test
        assert abs(plug.value - target) < 4 * plug.mc_stderr + 1e-12 * max(target, 1.0)
        if kappa == 0.0:
            # equilibrium: nothing to hide behind, both estimators must be consistent with 0
            assert plug.value == 0.0, "v = f - D grad log rho must cancel identically"
            assert abs(path.value) < 4 * path.mc_stderr
        else:
            # the path estimator's O(dt_obs) bias is characterised in the refinement test;
            # here only assert it sits inside the band that test measures (~5% at dt_obs=5e-3)
            assert abs(path.value - target) < 0.07 * target


def test_path_estimator_left_rule_is_wrong():
    """The Ito (left-point) sum is *not* an entropy production estimator -- quantify it.

    It converges to E[f^T D^-1 f] = (1 + kappa^2) E[lap V], missing the E[div f] = -E[lap V]
    term, so at equilibrium it reports a large positive rate where the truth is exactly zero.
    This number is why the midpoint rule is not presented as a tuning knob.
    """
    rig, q = _rig(), _quad()
    for kappa in (0.0, KAPPA):
        bad = entropy_production_path(
            rig[f"paths{kappa}"], _drift_fn(kappa), DT_STORE, D_MAT, rule="left"
        )
        expect = (1 + kappa**2) * q["E_lapV"]
        print(f"kappa={kappa}: left-point rule -> {bad.value:9.5f} (Ito limit {expect:9.5f})")
        assert abs(bad.value - expect) < 0.06 * expect
    equilibrium = entropy_production_path(
        rig["paths0.0"], _drift_fn(0.0), DT_STORE, D_MAT, rule="left"
    )
    assert equilibrium.value > 0.5 * q["E_lapV"], "left rule fabricates e_p at equilibrium"


def test_path_estimator_dt_bias():
    """O(dt_obs) bias (§4 F3): subsample the *same* paths, so only the estimator's dt changes.

    Two claims, because "the number is close" is not evidence for an estimator with a known
    bias: (i) the error halves when dt_obs halves, so the bias really is first order, and
    (ii) Richardson extrapolation ``2 e(dt) - e(2dt)``, which cancels that first-order term,
    lands on the closed-form target within Monte-Carlo error.  The EM simulation's own
    discretisation of ``rho_inf`` is not what is being measured: the plug-in estimator on
    EM-simulated stationary states agrees with the same estimator on exact i.i.d. draws to
    within MC error (measured 16.085 +/- 1.199 vs 16.710 +/- 0.332).
    """
    rig, q = _rig(), _quad()
    paths = rig[f"paths{KAPPA}"]
    target = KAPPA**2 * q["E_lapV"]
    vals, errs, ses = [], [], []
    for stride in (1, 2, 4, 8):
        res = entropy_production_path(
            paths[::stride], _drift_fn(KAPPA), DT_STORE * stride, D_MAT
        )
        vals.append(res.value)
        ses.append(res.mc_stderr)
        errs.append(abs(res.value - target))
        rel = (res.value - target) / (DT_STORE * stride)
        print(
            f"dt_obs={DT_STORE * stride:.4f}: e_p={res.value:9.5f} +/- {res.mc_stderr:.5f}"
            f"  err={res.value - target:+.5f}  err/dt={rel:+.2f}"
        )
    for k in range(len(errs) - 1):
        ratio = errs[k + 1] / errs[k]
        assert 1.7 < ratio < 2.3, f"bias should be O(dt): halving dt gave ratio {ratio:.2f}"
    richardson = 2 * vals[0] - vals[1]
    # conservative error bar: the two estimates share paths, so treat their SEs as additive
    tol = 2 * ses[0] + ses[1]
    print(f"Richardson 2e(dt)-e(2dt) = {richardson:.5f}  target {target:.5f}  tol {tol:.5f}")
    assert abs(richardson - target) < tol


def test_detailed_balance_two_point():
    """Density-free residual: exactly 0 for the gradient field, kappa*sqrt(E[(lap V)^2]) with
    circulation, because curl(J grad V) = lap V."""
    rig, q = _rig(), _quad()
    for kappa in (0.0, KAPPA):
        res = detailed_balance_residual(_drift_fn(kappa), rig["states"])
        target = kappa * math.sqrt(q["E_lapV2"])
        print(
            f"kappa={kappa}: target R_db={target:10.5f} | "
            f"got {res.value:10.5f} +/- {res.mc_stderr:.5f}"
        )
        if kappa == 0.0:
            assert res.value < 1e-10, "gradient field must have zero curl to float precision"
        else:
            assert abs(res.value - target) < 4 * res.mc_stderr


def test_fdt_residual_and_temperature():
    """FDT: exact at the truth, exactly 1.0 under total variance collapse (the useful scale)."""
    gen = torch.Generator().manual_seed(3)
    k_b, temp = 1.0, 0.35
    gamma = torch.tensor([[2.0, 0.0], [0.0, 5.0]])
    # g g^T = 2 k_B T gamma^-1 -> diagonal factors g_ii = sqrt(2 k_B T / gamma_ii)
    g_true = torch.sqrt(2 * k_b * temp / torch.diagonal(gamma)).expand(64, 2).clone()
    exact = fdt_residual(g_true, gamma=gamma, temperature=temp, k_b=k_b)
    t_hat = effective_temperature(g_true, gamma=gamma, k_b=k_b)
    collapsed = fdt_residual(g_true * 1e-6, gamma=gamma, temperature=temp, k_b=k_b)
    half = effective_temperature(g_true * math.sqrt(0.5), gamma=gamma, k_b=k_b)
    print(
        f"FDT: R at truth={exact.value:.3e}  T_hat={t_hat.value:.6f} (true {temp})  "
        f"R collapsed={collapsed.value:.6f}  T_hat at half-variance={half.value:.6f}"
    )
    assert exact.value < 1e-12
    assert abs(t_hat.value - temp) < 1e-12
    assert abs(collapsed.value - 1.0) < 1e-5, "variance collapse must score exactly 1"
    assert abs(half.value - temp / 2) < 1e-12
    # a general (B, D, M) factor with the same g g^T must score identically (gauge freedom:
    # g and g Q generate the same law, so a metric that saw the factor would be wrong)
    q, _ = torch.linalg.qr(torch.randn(2, 2, generator=gen))
    rotated = torch.diag_embed(g_true) @ q
    assert abs(fdt_residual(rotated, gamma=gamma, temperature=temp, k_b=k_b).value) < 1e-12


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)  # no pytest, so the autouse fixture never runs
    for fn in [v for k, v in sorted(globals().items()) if k.startswith("test_")]:
        print(f"--- {fn.__name__}")
        fn()
    print("ALL CHECKS PASSED")
