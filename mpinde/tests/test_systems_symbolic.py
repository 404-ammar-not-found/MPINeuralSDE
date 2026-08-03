r"""Machine-checkable proofs for the §5 testbed derivations (§8.8).

Every formula this repository *relies on* from ``mpinde.systems.sde`` is proved here, either
symbolically with SymPy (exact -- no tolerance to argue about) or numerically against an
independent computation (stated tolerance).  The root agent checked several of these by hand;
a hand check is not a test.

Runtime target: the whole module runs on one CPU core in seconds (rule 3), so the Monte
Carlo checks are deliberately small and their tolerances are set from the estimator's own
standard error rather than from wishful thinking.

Contents map to:

* §5 Tier 1  -- ``-grad V`` equals the stated drift; ``V`` minima; ``rho_inf`` invariance;
  the circulation field preserves ``rho_inf``; the ``(u,v)`` separation of ``Z``.
* §5 Tier 0  -- OU transition mean/covariance/stationary covariance satisfy their defining
  ODEs and the Lyapunov equation; the log-densities are proper; entropy production is zero
  exactly in the reversible preset and positive in the non-normal one.
* §5 Tier 2  -- ``b = -grad U``; Milstein's commutativity condition **fails**; the
  Ito-Stratonovich correction.
* §5 Tier 4  -- Hormander's condition holds at every point with noise on ``p`` only.
* §4 F12     -- Tier-1 Euler-Maruyama viability at the configured step.
* Convention 1 -- every system round-trips through ``torchsde.sdeint`` at its declared
  ``noise_type`` and returns ``(T, B, D)`` with ``out[0] == z0`` exactly.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import sympy as sp
import torch

from mpinde.systems.sde.double_well_2d import DoubleWell2D
from mpinde.systems.sde.double_well_multiplicative import DoubleWellMultiplicative
from mpinde.systems.sde.ou import OrnsteinUhlenbeck
from mpinde.systems.sde.stochastic_van_der_pol import StochasticVanDerPol

# Symbols shared by the symbolic sections.  ``real=True`` only: an assumption such as
# ``positive=False`` would be read by SymPy as "<= 0" and would silently drop the (1/4, 1/4)
# well from every solve.
X1, X2, KAPPA = sp.symbols("x1 x2 kappa", real=True)
SIGMA_POS = sp.Symbol("sigma", real=True, positive=True)


@pytest.fixture(autouse=True)
def _float64_default() -> object:
    """Build every system under float64.

    Systems store their scalar parameters in buffers created at ``torch.get_default_dtype()``
    (precision note in :mod:`mpinde.systems.sde.ou`).  Constructing at float32 and calling
    ``.double()`` afterwards widens the *rounded* value -- ``sigma=0.3`` becomes
    ``0.30000001192092896`` -- which shows up here as an ~8e-8 relative disagreement with the
    SymPy/quadrature references.  That is a real property of the code, not a test artefact, so
    it is fixed by constructing correctly rather than by loosening a tolerance.
    """
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(previous)


# =====================================================================================
# Tier 1 -- double well: potential, drift, wells, invariant density, circulation
# =====================================================================================


def _sym_potential() -> sp.Expr:
    """``V(x) = ([4(x1+x2)^2 - 1]^2 + 4(x1-x2)^2) / 4`` as a SymPy expression."""
    return (((4 * (X1 + X2) ** 2 - 1) ** 2) + 4 * (X1 - X2) ** 2) / 4


def test_double_well_drift_is_minus_grad_v_symbolically() -> None:
    """§5 Tier 1: ``-grad V`` equals the specification's stated drift, as an exact identity."""
    v = _sym_potential()
    stated = sp.Matrix(
        [
            -16 * (X1 + X2) ** 3 + 2 * X1 + 6 * X2,
            -16 * (X1 + X2) ** 3 + 6 * X1 + 2 * X2,
        ]
    )
    minus_grad = -sp.Matrix([sp.diff(v, X1), sp.diff(v, X2)])
    assert sp.simplify(sp.expand(minus_grad - stated)) == sp.zeros(2, 1)


def test_double_well_minima_are_exactly_at_quarter() -> None:
    """``V >= 0`` with equality exactly at ``(1/4, 1/4)`` and ``(-1/4, -1/4)``; both are minima."""
    v = _sym_potential()
    grad = [sp.diff(v, s) for s in (X1, X2)]

    # ``V`` is a sum of two squares divided by 4, so ``V >= 0`` and ``V = 0`` iff both squares
    # vanish: 4(x1+x2)^2 = 1 and x1 = x2.  Assert the sum-of-squares form itself, since that
    # is what makes the global-minimum claim (not merely local) true.
    u_, v_ = X1 + X2, X1 - X2
    assert sp.simplify(v - ((4 * u_**2 - 1) ** 2 + 4 * v_**2) / 4) == 0

    real_crit = set(sp.nonlinsolve(grad, [X1, X2]))
    # The only real critical points are the two wells and the saddle at the origin.
    assert real_crit == {
        (sp.Rational(1, 4), sp.Rational(1, 4)),
        (sp.Rational(-1, 4), sp.Rational(-1, 4)),
        (sp.Integer(0), sp.Integer(0)),
    }

    hess = sp.hessian(v, (X1, X2))
    for point, expect_min in (
        ((sp.Rational(1, 4), sp.Rational(1, 4)), True),
        ((sp.Rational(-1, 4), sp.Rational(-1, 4)), True),
        ((sp.Integer(0), sp.Integer(0)), False),
    ):
        sub = {X1: point[0], X2: point[1]}
        h = hess.subs(sub)
        eigs = [sp.nsimplify(e) for e in h.eigenvals()]
        assert sp.simplify(v.subs(sub)) == (0 if expect_min else sp.Rational(1, 4))
        if expect_min:
            assert all(e > 0 for e in eigs), f"{point} is not a strict minimum: {eigs}"
        else:
            assert any(e < 0 for e in eigs), f"origin should be a saddle, got {eigs}"


def test_stationary_density_has_zero_flux_for_the_gradient_system() -> None:
    r"""``rho_inf ∝ exp(-2V/sigma^2)`` gives identically zero probability current.

    Current ``J = -grad V rho - (sigma^2/2) grad rho``; zero *pointwise*, not merely
    divergence-free, which is the definition of detailed balance.
    """
    v = _sym_potential()
    rho = sp.exp(-2 * v / SIGMA_POS**2)
    for coord in (X1, X2):
        flux = -sp.diff(v, coord) * rho - SIGMA_POS**2 / 2 * sp.diff(rho, coord)
        assert sp.simplify(flux) == 0


def test_circulation_preserves_the_stationary_density() -> None:
    r"""``div(c rho_inf) = 0`` for ``c = kappa J grad V`` -- exactly, for every kappa.

    This is the condition stated in :mod:`mpinde.systems.sde.double_well_2d`; if it failed the
    perturbed system would have a *different* invariant measure and the axis-2 target would be
    silently wrong.  Both factors of the product rule are checked separately as well, since
    that is the construction's actual argument.
    """
    v = _sym_potential()
    rho = sp.exp(-2 * v / SIGMA_POS**2)
    c = KAPPA * sp.Matrix([-sp.diff(v, X2), sp.diff(v, X1)])

    assert sp.simplify(sp.diff(c[0], X1) + sp.diff(c[1], X2)) == 0  # div c = 0
    grad_v = sp.Matrix([sp.diff(v, X1), sp.diff(v, X2)])
    assert sp.simplify((c.T * grad_v)[0, 0]) == 0  # c . grad V = 0, hence c . grad log rho = 0
    assert sp.simplify(sp.diff(c[0] * rho, X1) + sp.diff(c[1] * rho, X2)) == 0


def test_full_fokker_planck_stationarity_with_circulation() -> None:
    r"""The complete stationary FP operator annihilates ``rho_inf`` for the perturbed drift.

    Stronger than the previous test: it checks the object that actually matters,
    ``-div(b rho) + (sigma^2/2) laplacian(rho) = 0`` with ``b = -grad V + kappa J grad V``.
    """
    v = _sym_potential()
    rho = sp.exp(-2 * v / SIGMA_POS**2)
    b = sp.Matrix(
        [
            -sp.diff(v, X1) + KAPPA * (-sp.diff(v, X2)),
            -sp.diff(v, X2) + KAPPA * (+sp.diff(v, X1)),
        ]
    )
    div_flux = sp.diff(b[0] * rho, X1) + sp.diff(b[1] * rho, X2)
    lap = sp.diff(rho, X1, 2) + sp.diff(rho, X2, 2)
    assert sp.simplify(-div_flux + SIGMA_POS**2 / 2 * lap) == 0


def test_double_well_torch_matches_sympy_drift_and_potential() -> None:
    """The implementation, not just the maths: lambdified SymPy vs the torch module."""
    v = _sym_potential()
    grad = sp.Matrix([sp.diff(v, X1), sp.diff(v, X2)])
    kappa = 0.37
    b_sym = sp.lambdify(
        (X1, X2),
        sp.Matrix([-grad[0] + kappa * (-grad[1]), -grad[1] + kappa * grad[0]]),
        "numpy",
    )
    v_sym = sp.lambdify((X1, X2), v, "numpy")

    sys = DoubleWell2D(sigma=0.5, circulation=kappa)
    z = torch.tensor(
        [[0.25, 0.25], [-0.25, -0.25], [0.0, 0.0], [1.3, -0.7], [-2.0, 0.9]],
        dtype=torch.float64,
    )
    got = sys.drift(torch.tensor(0.0, dtype=torch.float64), z).numpy()
    want = np.array([np.asarray(b_sym(*p)).reshape(2) for p in z.numpy()])
    assert np.allclose(got, want, rtol=0, atol=1e-12)
    assert np.allclose(
        sys.potential(z).numpy(), [v_sym(*p) for p in z.numpy()], rtol=0, atol=1e-12
    )
    assert torch.allclose(sys.potential(sys.wells), torch.zeros(2, dtype=torch.float64))


def test_partition_function_separation_matches_2d_quadrature() -> None:
    """The ``(u,v)`` separation used for ``log Z`` vs an independent 2-D ``dblquad``.

    This validates a *derivation* (the change of variables and its Jacobian), so §8.8 requires
    it.  The 2-D reference is slow and inaccurate by comparison -- that is the point of the
    separation -- so the tolerance is the 2-D quadrature's own reported error.
    """
    from scipy.integrate import dblquad

    for sigma in (0.3, 0.5, 1.0):
        sys = DoubleWell2D(sigma=sigma)
        lim = 3.0

        def rho(x2: float, x1: float, s: float = sigma) -> float:
            u, v = x1 + x2, x1 - x2
            return math.exp(-(((4 * u * u - 1) ** 2) + 4 * v * v) / (2 * s * s))

        ref, ref_err = dblquad(rho, -lim, lim, -lim, lim, epsabs=1e-12, epsrel=1e-12)
        assert abs(math.exp(sys.log_partition()) - ref) <= max(10 * ref_err, 1e-9 * ref)
        # The module's own error bound must be real (positive) and must actually bound the
        # realised error.  It is QUADPACK's conservative estimate plus an analytic tail, so it
        # is ~5 orders of magnitude looser than the measured agreement above -- as a bound
        # should be.  Asserting it is non-vacuous is the point.
        bound = sys.log_partition_abs_error()
        assert 0.0 < bound < 1e-6
        assert abs(math.exp(sys.log_partition()) - ref) / ref < bound


def test_stationary_sampler_reproduces_the_exact_density() -> None:
    """``sample_stationary`` draws from ``rho_inf``: moments vs closed form and quadrature.

    ``v = x1 - x2`` is exactly ``N(0, sigma^2/4)`` under ``rho_inf`` (module docstring), so its
    variance is a closed-form target.  The ``u = x1 + x2`` marginal is bimodal with no closed
    form, so its moments are referenced against ``scipy.integrate.quad`` -- adaptive
    Gauss-Kronrod, which is independent of the trapezoidal inverse-CDF the sampler uses, so
    this is not a self-consistency check.  Tolerances are 5 standard errors of the estimator.
    """
    from scipy.integrate import quad

    sigma, n = 0.5, 200_000
    sys = DoubleWell2D(sigma=sigma)
    z = sys.sample_stationary(n, generator=torch.Generator().manual_seed(0))

    v = (z[:, 0] - z[:, 1]).numpy()
    var_exact = sigma**2 / 4
    assert abs(float(v.var()) - var_exact) < 5 * var_exact * math.sqrt(2.0 / n)
    assert abs(float(v.mean())) < 5 * math.sqrt(var_exact / n)

    def u_moment(power: int) -> float:
        w = lambda u: math.exp(-((4 * u * u - 1) ** 2) / (2 * sigma**2))  # noqa: E731
        num, _ = quad(lambda u: abs(u) ** power * w(u), -4.0, 4.0, limit=200)
        den, _ = quad(w, -4.0, 4.0, limit=200)
        return num / den

    u = (z[:, 0] + z[:, 1]).numpy()
    for power in (1, 2, 4):
        exact = u_moment(power)
        sample = float((np.abs(u) ** power).mean())
        stderr = float((np.abs(u) ** power).std()) / math.sqrt(n)
        assert abs(sample - exact) < 5 * stderr, f"E|u|^{power}: {sample} vs {exact}"


def test_tier1_euler_maruyama_is_stable_at_the_configured_step() -> None:
    """§4 F12 viability guard: EM does not blow up at ``CoreConfig.dt = 1e-2`` over ``t = 30``.

    The drift is cubic, so explicit EM diverges at fixed step size for superlinear drift
    (Hutzenthaler, Jentzen & Kloeden 2011) and the safety margin here is a factor of ~4, not
    orders of magnitude -- measured divergence at ``dt = 0.05`` (module docstring table).  This
    test locks in the step the repo actually configures; the divergent steps are documented
    rather than asserted, because asserting a blow-up would be testing a bug.
    """
    dt, horizon, n_paths = 1e-2, 30.0, 128
    sys = DoubleWell2D(sigma=0.5, circulation=0.8)
    torch.manual_seed(0)
    z = sys.wells.repeat(n_paths // 2, 1)
    t0 = torch.tensor(0.0)
    root_dt = math.sqrt(dt)
    for _ in range(round(horizon / dt)):
        z = z + sys.drift(t0, z) * dt + sys.diffusion(t0, z) * torch.randn_like(z) * root_dt
    assert torch.isfinite(z).all()
    # The invariant measure lives within |z| ~ 1; anything larger means the cascade started.
    assert float(z.abs().max()) < 2.0


def test_entropy_production_matches_direct_2d_quadrature() -> None:
    r"""``e_p = (2 kappa^2/sigma^2) E[||grad V||^2]`` via the 1-D reduction vs a 2-D integral.

    The reduction ``||grad V||^2 = 2 p(u)^2 + 8 v^2`` plus the exact ``v``-marginal is a
    derivation; the 2-D quadrature is the independent check.
    """
    from scipy.integrate import dblquad

    sigma, kappa, lim = 0.5, 0.8, 3.0
    sys = DoubleWell2D(sigma=sigma, circulation=kappa)

    def weight(x2: float, x1: float) -> float:
        u, v = x1 + x2, x1 - x2
        return math.exp(-(((4 * u * u - 1) ** 2) + 4 * v * v) / (2 * sigma * sigma))

    def weighted_grad2(x2: float, x1: float) -> float:
        u, v = x1 + x2, x1 - x2
        p_u = 16 * u**3 - 4 * u
        return (2 * p_u**2 + 8 * v * v) * weight(x2, x1)

    z_ref, _ = dblquad(weight, -lim, lim, -lim, lim, epsabs=1e-12, epsrel=1e-12)
    num, _ = dblquad(weighted_grad2, -lim, lim, -lim, lim, epsabs=1e-12, epsrel=1e-12)
    ep_ref = 2 * kappa**2 / sigma**2 * (num / z_ref)
    assert abs(sys.entropy_production_rate() - ep_ref) < 1e-8 * ep_ref
    assert DoubleWell2D(sigma=sigma, circulation=0.0).entropy_production_rate() == 0.0


# =====================================================================================
# Tier 0 -- OU closed forms satisfy their defining equations
# =====================================================================================


@pytest.fixture(params=["reversible", "non_normal"])
def ou(request: pytest.FixtureRequest) -> OrnsteinUhlenbeck:
    """Both presets, so every closed-form test covers the reversible and irreversible cases."""
    factory = {
        "reversible": OrnsteinUhlenbeck.reversible,
        "non_normal": OrnsteinUhlenbeck.non_normal,
    }[request.param]
    return factory()  # type: ignore[no-any-return]


def test_ou_stationary_cov_solves_the_lyapunov_equation(ou: OrnsteinUhlenbeck) -> None:
    """``A P + P A^T + Sigma Sigma^T = 0`` to machine precision, and ``P`` is SPD."""
    a = ou.a_drift.numpy()
    sig = ou.sigma.numpy()
    p = ou.stationary_cov().numpy()
    resid = a @ p + p @ a.T + sig @ sig.T
    assert np.abs(resid).max() < 1e-12
    assert np.allclose(p, p.T, atol=0, rtol=0)
    assert np.linalg.eigvalsh(p).min() > 0


def test_ou_transition_cov_solves_the_differential_lyapunov_equation(
    ou: OrnsteinUhlenbeck,
) -> None:
    r"""``dQ/dt = A Q + Q A^T + Sigma Sigma^T`` with ``Q(0) = 0``, checked by central differences.

    This is the defining equation of the Van Loan block-exponential identity used in
    :meth:`OrnsteinUhlenbeck.transition_cov`; a transposed block or a sign slip there would
    still produce a plausible-looking SPD matrix, and only this test would catch it.
    """
    a = ou.a_drift.numpy()
    sig = ou.sigma.numpy()
    gg = sig @ sig.T
    h = 1e-6
    for t in (0.05, 0.5, 2.0):
        q = ou.transition_cov(t).numpy()
        dq = (ou.transition_cov(t + h).numpy() - ou.transition_cov(t - h).numpy()) / (2 * h)
        assert np.abs(dq - (a @ q + q @ a.T + gg)).max() < 1e-6
    assert np.abs(ou.transition_cov(1e-9).numpy()).max() < 1e-8  # Q(0+) -> 0


def test_ou_transition_cov_converges_to_the_stationary_cov(ou: OrnsteinUhlenbeck) -> None:
    """``Q(dt) -> P`` as ``dt -> inf``: the two closed forms must agree in the limit."""
    p = ou.stationary_cov().numpy()
    assert np.abs(ou.transition_cov(1e3).numpy() - p).max() < 1e-10


def test_ou_transition_mean_solves_its_ode(ou: OrnsteinUhlenbeck) -> None:
    """``dm/dt = A(m - mu)``: the noise contributes nothing to the mean (Ito martingale)."""
    a = ou.a_drift.numpy()
    mu = ou.mu.numpy()
    z0 = torch.tensor([[1.3, -0.7], [0.0, 2.0]], dtype=torch.float64)
    h = 1e-6
    for t in (0.05, 0.5, 2.0):
        m = ou.transition_mean(z0, t).numpy()
        dm = (ou.transition_mean(z0, t + h).numpy() - ou.transition_mean(z0, t - h).numpy()) / (
            2 * h
        )
        assert np.abs(dm - (m - mu) @ a.T).max() < 1e-6
    assert np.abs(ou.transition_mean(z0, 1e-12).numpy() - z0.numpy()).max() < 1e-10


def test_ou_log_densities_are_proper_normalised_gaussians(ou: OrnsteinUhlenbeck) -> None:
    """Both densities integrate to 1 on a wide grid, and match ``scipy`` exactly."""
    from scipy.stats import multivariate_normal

    p = ou.stationary_cov().numpy()
    mu = ou.mu.numpy()
    grid = np.linspace(-6.0, 6.0, 401)
    gx, gy = np.meshgrid(grid, grid, indexing="ij")
    pts = torch.tensor(np.stack([gx.ravel(), gy.ravel()], -1), dtype=torch.float64)

    dens = np.exp(ou.stationary_log_density(pts).numpy())
    mass = np.trapezoid(np.trapezoid(dens.reshape(gx.shape), grid, axis=1), grid)
    assert abs(mass - 1.0) < 1e-6
    ref = multivariate_normal(mean=mu, cov=p).logpdf(pts.numpy())
    assert np.abs(ou.stationary_log_density(pts).numpy() - ref).max() < 1e-10

    dt = 0.3
    z0 = torch.zeros(pts.shape[0], 2, dtype=torch.float64) + torch.tensor([0.5, -0.5])
    ref_t = multivariate_normal(
        mean=ou.transition_mean(z0[:1], dt).numpy()[0], cov=ou.transition_cov(dt).numpy()
    ).logpdf(pts.numpy())
    assert np.abs(ou.transition_log_density(z0, pts, dt).numpy() - ref_t).max() < 1e-10


def test_ou_transition_moments_match_monte_carlo() -> None:
    """Euler-Maruyama simulation reproduces the closed-form mean and covariance.

    The estimator's own error sets the tolerance: 4 standard errors on each entry.  This is the
    only test here that touches the *process* rather than the formulas, so it is what would
    catch a drift/diffusion sign error that is self-consistent across the closed forms.
    """
    torch.manual_seed(7)
    ou = OrnsteinUhlenbeck.non_normal()
    # dt_step is chosen so EM's O(dt) weak bias (~|A| dt / 2 ~ 4e-4 relative) stays below the
    # Monte-Carlo standard error of the mean (~9e-4); shrinking it further only costs runtime.
    n_paths, dt_step, horizon = 60_000, 2.5e-4, 0.25
    n_steps = round(horizon / dt_step)
    z0 = torch.tensor([1.0, -0.5], dtype=torch.float64).expand(n_paths, 2).clone()
    z = z0.clone()
    t0 = torch.tensor(0.0, dtype=torch.float64)
    root_dt = math.sqrt(dt_step)
    for _ in range(n_steps):
        dw = torch.randn(n_paths, ou.noise_dim, dtype=torch.float64) * root_dt
        z = z + ou.drift(t0, z) * dt_step + dw @ ou.sigma.transpose(0, 1)

    mean_exact = ou.transition_mean(z0[:1], horizon)[0].numpy()
    cov_exact = ou.transition_cov(horizon).numpy()
    mean_mc = z.mean(0).numpy()
    cov_mc = np.cov(z.numpy(), rowvar=False)
    se_mean = np.sqrt(np.diag(cov_exact) / n_paths)
    assert np.abs(mean_mc - mean_exact).max() < 4 * se_mean.max()
    se_cov = np.sqrt(2.0 / n_paths) * np.abs(cov_exact).max()
    assert np.abs(cov_mc - cov_exact).max() < 4 * se_cov


def test_ou_detailed_balance_and_entropy_production_presets() -> None:
    """Reversible preset: residual and ``e_p`` are exactly zero.  Non-normal: both non-zero.

    Also checks the *sharp* criterion against the loose one the specification states: the
    normal (but non-symmetric) rotation generator is irreversible too, so "non-normal" is
    sufficient, not necessary.
    """
    rev = OrnsteinUhlenbeck.reversible()
    assert rev.detailed_balance_residual() < 1e-12
    assert rev.entropy_production_rate() < 1e-12

    irr = OrnsteinUhlenbeck.non_normal()
    assert irr.detailed_balance_residual() > 1e-3
    assert irr.entropy_production_rate() > 1e-3

    # Normal but non-symmetric A: AA^T == A^T A, yet detailed balance still fails.
    omega = 2.0
    a_rot = np.array([[-1.0, omega], [-omega, -1.0]])
    assert np.allclose(a_rot @ a_rot.T, a_rot.T @ a_rot)
    rot = OrnsteinUhlenbeck(a_rot, 0.5 * np.eye(2))
    assert rot.detailed_balance_residual() > 1e-3
    assert rot.entropy_production_rate() > 1e-3


def test_ou_entropy_production_matches_direct_grid_integration(ou: OrnsteinUhlenbeck) -> None:
    r"""``e_p = tr(B^T D^-1 B P)`` vs the defining integral ``int J^T D^-1 J / rho``.

    The trace identity is a derivation (§8.8), and a round number like ``e_p = 1`` for the
    ``non_normal`` preset is exactly the kind of coincidence that hides an algebra error.  The
    reference here evaluates the integrand pointwise on a grid and integrates it, sharing no
    code with :meth:`OrnsteinUhlenbeck.entropy_production_rate` beyond ``P``.
    """
    a = ou.a_drift.numpy()
    sig = ou.sigma.numpy()
    diff_mat = 0.5 * sig @ sig.T
    p = ou.stationary_cov().numpy()
    b_irrev = a + diff_mat @ np.linalg.inv(p)

    grid = np.linspace(-4.0, 4.0, 801)
    gx, gy = np.meshgrid(grid, grid, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel()], -1) - ou.mu.numpy()
    rho = np.exp(ou.stationary_log_density(torch.as_tensor(pts + ou.mu.numpy())).numpy())
    bz = pts @ b_irrev.T
    integrand = np.einsum("ni,ij,nj->n", bz, np.linalg.inv(diff_mat), bz) * rho
    ref = np.trapezoid(np.trapezoid(integrand.reshape(gx.shape), grid, axis=1), grid)
    assert abs(ou.entropy_production_rate() - ref) < 1e-8 + 1e-6 * abs(ref)


def test_ou_entropy_production_is_independent_of_the_noise_amplitude() -> None:
    r"""For a *linear* diffusion ``e_p`` does not depend on ``sigma``.

    ``D`` and ``P`` both scale as ``sigma^2``, so ``B = A + D P^-1`` is ``sigma``-free and the
    ``D^-1`` and ``P`` factors in ``tr(B^T D^-1 B P)`` cancel.  A consequence worth locking in:
    the axis-3b calibration target for Tier 0 can be set without re-tuning the noise.
    """
    values = [OrnsteinUhlenbeck.non_normal(noise=s).entropy_production_rate() for s in
              (0.2, 0.5, 1.5)]
    assert max(values) - min(values) < 1e-12


def test_ou_rejects_a_non_hurwitz_drift_matrix() -> None:
    """A non-stationary rig would make every Gate-1 assertion vacuous; fail loudly instead."""
    with pytest.raises(ValueError, match="Hurwitz"):
        OrnsteinUhlenbeck(np.array([[0.1, 0.0], [0.0, -1.0]]), np.eye(2))


# =====================================================================================
# Tier 2 -- multiplicative noise: gradient drift, Milstein commutativity, Ito correction
# =====================================================================================


def test_multiplicative_drift_is_minus_grad_of_its_potential() -> None:
    """``b = -grad U`` with ``U = (a/4)x1^4 - (a/2)x1^2 + (beta/2)x2^2``, symbolically."""
    a, beta = sp.symbols("a beta", positive=True)
    u = a / 4 * X1**4 - a / 2 * X1**2 + beta / 2 * X2**2
    b = sp.Matrix([a * X1 - a * X1**3, -beta * X2])
    assert sp.simplify(-sp.Matrix([sp.diff(u, X1), sp.diff(u, X2)]) - b) == sp.zeros(2, 1)


def test_milstein_commutativity_condition_fails_symbolically() -> None:
    r"""§4 F5: ``L^1 sigma^{.2} != L^2 sigma^{.1}``, so Levy areas cannot be dropped.

    ``L^j = sum_i sigma_ij d/dx_i`` (Kloeden & Platen §10.3).  The residual is proved to be the
    non-zero constant ``(s1*eta, 0)``, i.e. the condition fails *everywhere*, not just on a
    null set that a solver might avoid.
    """
    s1, s2, eta = sp.symbols("s1 s2 eta", positive=True)
    sigma = sp.Matrix([[s1, eta * X1], [0, s2]])
    coords = (X1, X2)

    def lie(j: int, col: int) -> sp.Matrix:
        """``L^j`` applied componentwise to column ``col`` of ``sigma``."""
        return sp.Matrix(
            [
                sum(sigma[i, j] * sp.diff(sigma[row, col], coords[i]) for i in range(2))
                for row in range(2)
            ]
        )

    residual = sp.simplify(lie(0, 1) - lie(1, 0))
    assert residual == sp.Matrix([s1 * eta, 0])
    assert residual != sp.zeros(2, 1)

    sys = DoubleWellMultiplicative()
    assert sys.milstein_commutativity_residual() == pytest.approx(0.7 * 1.0)
    # coupling = 0 is the commutative ablation control.
    assert DoubleWellMultiplicative(coupling=0.0).milstein_commutativity_residual() == 0.0


def test_ito_stratonovich_correction_symbolically() -> None:
    r"""``(f_Ito - f_Strat)_i = 1/2 sum_{j,k} sigma_kj d(sigma_ij)/dz_k`` (Convention 2)."""
    eta = sp.Symbol("eta", positive=True)
    s1, s2 = sp.symbols("s1 s2", positive=True)
    sigma = sp.Matrix([[s1, eta * X1], [0, s2]])
    coords = (X1, X2)
    corr = sp.Matrix(
        [
            sp.Rational(1, 2)
            * sum(
                sigma[k, j] * sp.diff(sigma[i, j], coords[k]) for j in range(2) for k in range(2)
            )
            for i in range(2)
        ]
    )
    assert sp.simplify(corr - sp.Matrix([eta**2 * X1 / 2, 0])) == sp.zeros(2, 1)

    sys = DoubleWellMultiplicative(coupling=1.3)
    z = torch.tensor([[0.4, -1.1], [-2.0, 0.3]], dtype=torch.float64)
    want = torch.stack((0.5 * 1.3**2 * z[:, 0], torch.zeros(2, dtype=torch.float64)), dim=-1)
    assert torch.allclose(sys.ito_stratonovich_correction(z), want, atol=1e-14)


def test_multiplicative_covariance_is_the_identifiable_object() -> None:
    """``sigma sigma^T`` matches the closed form, and is SPD everywhere (uniform ellipticity)."""
    sys = DoubleWellMultiplicative()
    z = torch.tensor([[0.0, 0.0], [1.0, -2.0], [-3.0, 0.5]], dtype=torch.float64)
    s1, s2, eta = 0.7, 0.5, 1.0
    x1 = z[:, 0]
    want = torch.stack(
        [
            torch.stack((s1**2 + (eta * x1) ** 2, eta * s2 * x1), -1),
            torch.stack((eta * s2 * x1, torch.full_like(x1, s2**2)), -1),
        ],
        dim=-2,
    )
    got = sys.covariance(torch.tensor(0.0, dtype=torch.float64), z)
    assert torch.allclose(got, want, atol=1e-14)
    assert torch.linalg.eigvalsh(got).min() > 0


def test_multiplicative_does_not_advertise_a_potential() -> None:
    """It must NOT satisfy ``HasPotential``: that protocol promises detailed balance, which is
    false under this state-dependent anisotropic noise."""
    from mpinde.core.protocols import HasPotential

    assert not isinstance(DoubleWellMultiplicative(), HasPotential)
    assert isinstance(DoubleWell2D(), HasPotential)  # the gradient system does


# =====================================================================================
# Tier 4 -- Van der Pol: Hormander's condition under momentum-only noise
# =====================================================================================


def test_van_der_pol_hormander_condition_holds_everywhere() -> None:
    r"""With ``sigma_q = 0`` the generator is degenerate but hypoelliptic.

    ``g = (0, sigma_p)`` and ``[g, f] = (grad f) g`` span R^2 at every ``(q, p)``:
    ``det[g, [g,f]] = -sigma_p^2 != 0``.  Hormander's condition therefore holds, so a smooth
    transition density exists -- which is what makes the degenerate default admissible at all.
    """
    q, p, mu, sp_ = sp.symbols("q p mu sigma_p", real=True)
    f = sp.Matrix([p, mu * (1 - q**2) * p - q])
    g = sp.Matrix([0, sp_])
    jac = f.jacobian([q, p])
    bracket = sp.simplify(jac * g)  # (grad f) g, since g is constant
    span = sp.Matrix.hstack(g, bracket)
    assert sp.simplify(span.det()) == -(sp_**2)


def test_van_der_pol_torch_drift_matches_sympy() -> None:
    """Implementation vs formula, plus the diagonal diffusion shape and the phase helper."""
    mu = 1.0
    sys = StochasticVanDerPol(mu=mu, sigma_p=0.3)
    z = torch.tensor([[0.0, 1.0], [2.0, 0.0], [-1.5, 0.8]], dtype=torch.float64)
    q, p = z[:, 0], z[:, 1]
    want = torch.stack((p, mu * (1 - q * q) * p - q), dim=-1)
    t0 = torch.tensor(0.0, dtype=torch.float64)
    assert torch.allclose(sys.drift(t0, z), want, atol=1e-14)
    assert sys.diffusion(t0, z).shape == (3, 2)
    assert torch.allclose(sys.diffusion(t0, z)[:, 0], torch.zeros(3, dtype=torch.float64))
    assert torch.allclose(sys.phase(z), torch.atan2(p, q))


# =====================================================================================
# Shared contract: every system speaks core.protocols
# =====================================================================================


@pytest.mark.parametrize(
    "build",
    [
        OrnsteinUhlenbeck.reversible,
        OrnsteinUhlenbeck.non_normal,
        DoubleWell2D,
        lambda: DoubleWell2D(circulation=0.5),
        DoubleWellMultiplicative,
        StochasticVanDerPol,
    ],
    ids=["ou_rev", "ou_nonnormal", "dw2d", "dw2d_circ", "dw_mult", "svdp"],
)
def test_systems_satisfy_the_shape_and_type_contract(build: object) -> None:
    """Convention 1 shapes, ``NOISE_TYPES``/``SDE_TYPES`` membership, and ``is_stochastic``.

    Parametrised over *factories*, not instances: a module-level instance would be built at
    collection time, before the float64 fixture runs.
    """
    from mpinde.core.protocols import NOISE_TYPES, SDE_TYPES, DynamicalSystem
    from mpinde.core.seeding import seed_everything

    # §8 rule 4 / README:88 -- every input in this suite is seeded.  Through the repo
    # helper rather than a bare manual_seed so the draws below cannot be perturbed by
    # whatever else ran first in the session.
    gen = seed_everything(0).fork("shape-contract")

    system = build()  # type: ignore[operator]
    assert isinstance(system, DynamicalSystem)
    assert system.noise_type in NOISE_TYPES  # type: ignore[attr-defined]
    assert system.sde_type in SDE_TYPES  # type: ignore[attr-defined]
    assert system.is_stochastic  # type: ignore[attr-defined]

    batch = 5
    z = torch.randn(batch, system.state_dim, generator=gen)  # type: ignore[attr-defined]
    t = torch.tensor(0.0)
    assert system.drift(t, z).shape == (batch, system.state_dim)  # type: ignore[attr-defined]
    g = system.diffusion(t, z)  # type: ignore[attr-defined]
    expected = {
        "diagonal": (batch, system.state_dim),  # type: ignore[attr-defined]
        "additive": (batch, system.state_dim, system.noise_dim),  # type: ignore[attr-defined]
        "general": (batch, system.state_dim, system.noise_dim),  # type: ignore[attr-defined]
    }[system.noise_type]  # type: ignore[attr-defined]
    assert g.shape == expected

    # The declaration is only meaningful if torchsde accepts it: a wrong noise_type either
    # raises here or, worse, is silently reinterpreted as a different law.
    import torchsde

    z0 = 0.1 * torch.randn(batch, system.state_dim, generator=gen)  # type: ignore[attr-defined]
    # Seeded ``bm``: ``sdeint`` without one seeds from OS entropy and ignores
    # ``torch.manual_seed`` (hazard note in ``sde/model.py``).  The shape and ``out[0] == z0``
    # assertions below are noise-invariant, but ``isfinite`` is **not** -- it is a statement
    # about the realisation that was drawn -- so this arm has to be reproducible for the
    # failure to be reproducible.  Size is ``(batch, noise_dim)``, which differs from
    # ``state_dim`` for ``general``/``additive`` noise.
    bm = seed_everything(0).brownian(
        (batch, system.noise_dim),  # type: ignore[attr-defined]
        0.0,
        0.5,
        stream="shape-contract",
        dtype=z0.dtype,
        dt=1e-3,
    )
    out = torchsde.sdeint(
        system, z0, torch.linspace(0.0, 0.5, 6), method="euler", dt=1e-3, bm=bm
    )
    assert out.shape == (6, batch, system.state_dim)  # type: ignore[attr-defined]
    assert torch.equal(out[0], z0)  # Convention 1: out[0] == z0 exactly
    assert torch.isfinite(out).all()
