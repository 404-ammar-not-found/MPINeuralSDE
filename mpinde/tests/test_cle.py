"""Tier 3 (§5) -- Chemical Langevin Equation, Gillespie SSA, and the drift-diffusion coupling.

Every number quoted in ``chemical_langevin.py``'s docstrings is regenerated here, and every
derivation it relies on is checked numerically rather than asserted (brief §8 rule 2).

The reference used throughout is the **exact chemical master equation**, not a Monte-Carlo
estimate of it: Schlogl is a birth-death chain, so its generator is tridiagonal and both the
transient (``expm(Qt)``) and the stationary law (detailed-balance product) are closed form on
a truncation.  That is what makes "SSA agrees with the CLE" a measurement rather than two
approximations agreeing with each other.

Runtime: the whole file is a few seconds on one CPU core.  Path counts are sized so that the
Monte-Carlo standard error is small enough for a real test but the run stays interactive; the
larger runs quoted in the module docstrings are the same code at larger ``n_paths``.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
import torch
import torchsde
from scipy.linalg import expm

from mpinde.core.protocols import BaseSystem, DynamicalSystem
from mpinde.core.seeding import seed_everything
from mpinde.systems.sde.chemical_langevin import (
    Brusselator,
    ChemicalLangevin,
    Schlogl,
    birth_death_rates,
    cle_stationary_density,
    diffusion_from_drift,
    gillespie_ssa,
    master_equation_stationary,
)

# float64 everywhere: the SSA time accumulator and the master-equation product formula both
# need it, and the moment comparisons are at the 1e-3 level.
pytestmark = pytest.mark.usefixtures("float64")

SEED = 20260726
BARRIER = 1.0386  # Schlogl unstable root; recomputed in test_schlogl_macroscopic_roots


@pytest.fixture(autouse=True)
def float64():
    """Repo default dtype is float32; this tier needs float64.  Restored after each test."""
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def _generator(offset: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(SEED + offset)


def _master_equation_generator(system: ChemicalLangevin, n_max: int) -> np.ndarray:
    """Tridiagonal CME generator ``Q`` over counts ``0..n_max`` from the birth/death rates."""
    births, deaths = birth_death_rates(system, n_max)
    b = births.numpy()
    d = deaths.numpy()
    q = np.zeros((n_max + 1, n_max + 1))
    idx = np.arange(n_max)
    q[idx, idx + 1] = b[:-1]
    q[idx + 1, idx] = d[1:]
    q[np.arange(n_max + 1), np.arange(n_max + 1)] = -(b + d)
    return q


# ---------------------------------------------------------------------------
# Contract conformance (core/protocols.py)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("factory", [Schlogl, Brusselator])
def test_satisfies_the_system_protocol(factory: type[ChemicalLangevin]) -> None:
    """A CLE system must be a ``BaseSystem`` and pass the structural ``DynamicalSystem`` check."""
    system = factory()
    assert isinstance(system, BaseSystem)
    assert isinstance(system, DynamicalSystem)
    assert system.is_stochastic
    assert system.sde_type == "ito"
    # noise_dim is R (one BM per reaction), NOT D -- the rectangular-factor consequence.
    assert system.noise_type == "general"
    assert system.noise_dim == system.n_reactions
    assert system.noise_dim != system.state_dim


@pytest.mark.parametrize("factory", [Schlogl, Brusselator])
def test_shapes_follow_convention_1(factory: type[ChemicalLangevin]) -> None:
    """``(B,D) -> drift (B,D)``, ``diffusion (B,D,R)``, ``cov (B,D,D)``; solve ``(T,B,D)``."""
    system = factory()
    batch, dim, n_rx = 7, system.state_dim, system.n_reactions
    z = torch.rand(batch, dim, generator=_generator(10)) + 0.5
    t = torch.tensor(0.0)
    assert system.propensities(z).shape == (batch, n_rx)
    assert system.drift(t, z).shape == (batch, dim)
    assert system.diffusion(t, z).shape == (batch, dim, n_rx)
    assert system.diffusion_covariance(t, z).shape == (batch, dim, dim)

    ts = torch.linspace(0.0, 0.05, 6)
    out = torchsde.sdeint(system, z, ts, method="euler", dt=1e-3)
    assert out.shape == (6, batch, dim)
    assert torch.equal(out[0], z)  # Convention 1: out[0] == z0 exactly


# ---------------------------------------------------------------------------
# The square root -- the claim in the module docstring, measured
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("factory", [Schlogl, Brusselator])
def test_rectangular_factor_reproduces_the_covariance_to_the_rounding_floor(
    factory: type[ChemicalLangevin],
) -> None:
    r"""``g g^T == Omega^{-1} S diag(h) S^T`` to the floating-point rounding floor.

    **This is not bit exactness, and the tolerance is not fitted.**  The two sides are
    algebraically the same product, but they are *evaluated by different sequences of
    operations* (one squares a rounded square root, the other contracts ``h`` directly),
    so they agree only to rounding.  The previous form of this test asserted
    ``err < 1e-15`` on an unseeded input; measured over 2000 seeds that failed 60 times on
    Schlogl with a worst error of 1.7764e-15, because 1e-15 is **below one ULP** of the
    contraction (1 ULP of ``max|C| = 4.636`` in float64 is 1.0294e-15).  The arithmetic was
    never wrong; the assertion was unachievable.

    Derivation of the bound (Higham, *Accuracy and Stability of Numerical Algorithms*,
    2nd ed., Thm 3.1 and Sec. 3.5).  Let ``u = eps/2`` be the unit roundoff, ``M = R`` the
    number of reactions summed over, and ``gamma_n = n u / (1 - n u)``.  Write
    ``a_m = fl(h_m / Omega)``: this is computed by the *same* expression on both sides, so
    its own error is common to them and cancels.  Then

    * LHS ``(g g^T)_ij = sum_m fl(S_im sqrt(a_m)) * fl(S_jm sqrt(a_m))`` -- each factor
      carries the ``sqrt`` rounding and one multiply (2u), their product one more (u), so
      <= 4u per term, plus ``gamma_{M-1}`` for the summation;
    * RHS ``einsum(S, a, S)`` -- two multiplies (2u) plus the same ``gamma_{M-1}``.

    Adding the two and absorbing ``2 gamma_{M-1} <= gamma_{2M-2}``:

        |(g g^T)_ij - C_ij|  <=  gamma_{2M+4} * sum_m |g_im| |g_jm| .

    Measured over 2000 seeds of the input below, the worst entrywise ``|error| / bound`` is
    0.3300 (Schlogl) and 0.3849 (Brusselator): the bound holds with ~2.6x headroom and is
    not seed-fragile.  The input is seeded regardless (§8 rule 4 / README:88), so this test
    is one fixed measurement, not a lottery.
    """
    system = factory()
    z = torch.rand(64, system.state_dim, generator=_generator(11)) * 4.0
    t = torch.tensor(0.0)
    g = system.diffusion(t, z)
    cov = system.diffusion_covariance(t, z)

    eps = torch.finfo(z.dtype).eps
    c = 2 * system.n_reactions + 4
    gamma = c * (eps / 2.0) / (1.0 - c * (eps / 2.0))
    bound = gamma * (g.abs() @ g.abs().transpose(1, 2))  # entrywise, not a single scalar
    err = (g @ g.transpose(1, 2) - cov).abs()
    assert (err <= bound).all(), (float(err.max()), float(bound.max()))

    # Non-vacuity, both directions.
    # (i) the quantity being compared is not zeros -- a covariance of 0 would satisfy the
    #     assertion above trivially;
    assert float(cov.abs().max()) > 1e-3
    # (ii) the tolerance is still a *rounding-level* tolerance rather than a loosened
    #      number: at most 100 ULP of the largest compared entry.  (Measured: 6.18e-15 for
    #      Schlogl against a 100-ULP allowance of 1.03e-13.)
    assert float(bound.max()) < 100.0 * eps * float(cov.abs().max())


def test_cholesky_and_eigh_fail_where_the_rectangular_factor_does_not() -> None:
    """The documented failure modes of the two "obvious" square roots.

    (i) ``cholesky`` raises on the singular ``C`` at the boundary; (ii) ``eigh`` returns a
    negative ``lambda_min`` on general networks, whose ``sqrt`` is NaN; (iii) the rectangular
    factor is finite in both cases.  Numbers here are the ones quoted in the module docstring.
    """
    brusselator = Brusselator()
    t = torch.tensor(0.0)
    boundary = torch.zeros(1, 2)
    cov = brusselator.diffusion_covariance(t, boundary)
    assert torch.allclose(cov[0], torch.tensor([[1.0 / 200.0, 0.0], [0.0, 0.0]]))
    with pytest.raises(torch.linalg.LinAlgError):
        torch.linalg.cholesky(cov)
    assert torch.isfinite(brusselator.diffusion(t, boundary)).all()

    # (ii) General networks: cancellation drives lambda_min negative.  Same search as the
    # docstring, shrunk to stay fast; the assertion is on the sign, not on the exact value.
    torch.manual_seed(0)
    negatives = 0
    worst = 0.0
    for _ in range(400):
        dim = int(torch.randint(2, 7, (1,)))
        n_rx = int(torch.randint(dim, 12, (1,)))
        stoich = torch.randint(-2, 3, (dim, n_rx)).double()
        scale = 10.0 ** torch.randint(-8, 2, (n_rx,)).double()
        h = torch.rand(n_rx, dtype=torch.float64) * torch.randint(0, 2, (n_rx,)).double() * scale
        eig = torch.linalg.eigvalsh(torch.einsum("ij,j,kj->ik", stoich, h, stoich))
        worst = min(worst, float(eig.min()))
        negatives += int(eig.min() < 0)
        # The rectangular factor never needs the eigenvalues at all.
        factor = stoich * h.clamp_min(0.0).sqrt()
        assert torch.isfinite(factor).all()
    assert negatives > 0, "expected some random networks to have a negative eigenvalue"
    assert worst < 0.0
    # torch.sqrt, not np.sqrt: numpy emits a RuntimeWarning that pyproject turns into an
    # error, which would mask the very NaN this test exists to exhibit.
    assert bool(torch.tensor(worst).sqrt().isnan())


def test_no_nan_escapes_at_or_below_the_boundary() -> None:
    """Negative states and sub-molecule concentrations must not produce NaN anywhere.

    The CLE genuinely wanders to ``x < 0`` at finite ``Omega``; this is the guard that the
    two clamps documented in :meth:`ChemicalLangevin.propensities` hold.
    """
    t = torch.tensor(0.0)
    for system in (Schlogl(), Brusselator()):
        eps = 0.5 / float(system.omega)  # half a molecule: where the combinatorics go negative
        probe = torch.tensor(
            [[-5.0], [-1e-12], [0.0], [eps], [1.0]] if system.state_dim == 1
            else [[-5.0, -5.0], [-1e-12, 3.0], [0.0, 0.0], [eps, eps], [1.0, 1.7]]
        )
        h = system.propensities(probe)
        assert (h >= 0).all(), h
        for out in (system.drift(t, probe), system.diffusion(t, probe)):
            assert torch.isfinite(out).all(), out


# ---------------------------------------------------------------------------
# Schlogl: macroscopic structure and the exact master equation
# ---------------------------------------------------------------------------


def test_schlogl_macroscopic_roots() -> None:
    """Bistability is a property of the parameters, so verify it rather than assume it."""
    roots = Schlogl().macroscopic_roots()
    assert roots.numel() == 3, roots
    assert torch.allclose(roots, torch.tensor([0.2141, 1.0386, 3.7473]), atol=1e-4)
    assert abs(float(roots[1]) - BARRIER) < 1e-4


def test_ssa_reproduces_the_exact_master_equation_transient() -> None:
    """Validates the SSA itself against ``expm(Qt)`` -- the only unapproximated reference.

    Without this, an SSA bug and a CLE bug could cancel in the moment-matching test below.
    """
    system = Schlogl(omega=20.0)
    omega, n_max = 20.0, 160
    q = _master_equation_generator(system, n_max)
    counts = np.arange(n_max + 1.0)
    x_lattice = counts / omega

    start = round(3.7473 * omega) / omega
    p0 = np.zeros(n_max + 1)
    p0[round(start * omega)] = 1.0

    ts = torch.tensor([0.0, 0.5, 2.0])
    n_paths = 8000
    ssa = gillespie_ssa(
        system, torch.tensor([start]), ts, n_paths=n_paths, generator=_generator(1)
    )
    assert ssa.shape == (3, n_paths, 1)
    assert torch.allclose(ssa[0], torch.full((n_paths, 1), start))

    for k, t_end in enumerate(ts.tolist()[1:], start=1):
        p_t = p0 @ expm(q * t_end)
        exact_mean = float((x_lattice * p_t).sum())
        sample = ssa[k, :, 0]
        stderr = float(sample.std() / np.sqrt(n_paths))
        gap = abs(float(sample.mean()) - exact_mean)
        assert gap < 4.0 * stderr, (t_end, gap, stderr, exact_mean)


def test_master_equation_stationary_is_the_generator_null_vector() -> None:
    """The detailed-balance product formula must agree with ``pi Q = 0`` (two derivations)."""
    system = Schlogl(omega=20.0)
    n_max = 160
    pi = master_equation_stationary(system, n_max).numpy()
    q = _master_equation_generator(system, n_max)
    assert abs(pi.sum() - 1.0) < 1e-12
    # pi Q = 0 up to the truncation, whose leaked mass is pi[-1].
    assert np.abs(pi @ q).max() < 1e-9
    assert pi[-1] < 1e-12, "truncation too tight"


def test_cle_stationary_density_solves_the_stationary_fokker_planck() -> None:
    """``rho prop C^{-1} exp(int 2f/C)`` must give zero probability flux ``J = f rho - (C rho)'/2``.

    Verified by finite differences on the returned density -- i.e. the Ito 1/C prefactor is
    checked, not trusted.  This is the derivation the module docstring states.
    """
    system = Schlogl(omega=20.0)
    x = torch.linspace(0.05, 6.0, 4001)
    rho = cle_stationary_density(system, x)
    prop = system.propensities(x.unsqueeze(1))
    drift = prop @ system.stoichiometry[0]
    cov = prop.sum(dim=1) / float(system.omega)
    dx = float(x[1] - x[0])
    flux = drift * rho - 0.5 * torch.gradient(cov * rho, spacing=dx)[0]
    # Compare against the scale of the two terms that cancel, not against zero in absolute
    # units: the density spans several orders of magnitude across the barrier.
    scale = (drift * rho).abs().max()
    assert float(flux[2:-2].abs().max() / scale) < 1e-4


def test_omega_choice_is_the_measured_tradeoff() -> None:
    """Regenerates the Omega table in :class:`Schlogl`'s docstring (§5's warning, quantified).

    Two monotone facts, both asserted: the CLE gets *better* with Omega, and the bistability
    it is supposed to reproduce *disappears* with Omega.  Omega = 20 is the compromise.
    """
    expected_tv = {5: 0.065174, 10: 0.026546, 15: 0.012332, 20: 0.005475, 50: 0.000092}
    tvs, p_high = {}, {}
    for omega, want in expected_tv.items():
        system = Schlogl(omega=float(omega))
        n_max = omega * 8
        pi = master_equation_stationary(system, n_max)
        x = torch.arange(n_max + 1.0) / omega
        rho = cle_stationary_density(system, x)
        tvs[omega] = 0.5 * float((pi - rho).abs().sum())
        p_high[omega] = float(pi[x > BARRIER].sum())
        assert abs(tvs[omega] - want) < 1e-5, (omega, tvs[omega], want)

    omegas = sorted(expected_tv)
    pairs = list(itertools.pairwise(omegas))
    assert all(tvs[a] > tvs[b] for a, b in pairs)
    assert all(p_high[a] < p_high[b] for a, b in pairs)
    # The default: both modes populated, and the CLE faithful to better than 1% TV.
    assert 0.3 < p_high[20] < 0.7
    assert tvs[20] < 0.01
    # ...while the "safe" large-Omega choice has no low mode left to model.
    assert p_high[50] > 0.99


# ---------------------------------------------------------------------------
# The headline measurement: CLE moments match SSA moments within MC error
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("factory", "start", "times"),
    [
        (Schlogl, [75.0 / 20.0], [0.0, 0.5, 2.0]),
        (Brusselator, [1.0, 1.7], [0.0, 1.0, 6.0]),  # t = 6 is one quasi-period
    ],
    ids=["schlogl", "brusselator"],
)
def test_cle_moments_match_ssa_moments_within_mc_error(
    factory: type[ChemicalLangevin], start: list[float], times: list[float]
) -> None:
    """The Tier-3 acceptance test: the CLE is a faithful surrogate at the chosen ``Omega``.

    Both simulators share one propensity function, so the only difference under test is
    jump-vs-diffusion.  ``start`` is on the count lattice so the SSA's quantisation is a no-op.

    The tolerance is ``4 sigma`` on the mean (Monte-Carlo error of the *difference* of two
    independent estimators) and 5% relative on the standard deviation, which at ``n_paths``
    below is the looser of the two.  Note this is a *weak* (distributional) comparison: the
    two simulators are not path-coupled and a pathwise comparison would be meaningless.
    """
    system = factory()
    z0 = torch.tensor(start)
    ts = torch.tensor(times)
    n_paths = 4000
    # dt well below the fastest reaction timescale 1/max_j a_j; the CLE's own O(Omega^{-1/2})
    # error dominates the O(sqrt(dt)) Euler-Maruyama error here, which is the point.
    dt = 5e-3
    ssa = gillespie_ssa(system, z0, ts, n_paths=n_paths, generator=_generator(2))
    z0_batch = z0.unsqueeze(0).expand(n_paths, system.state_dim).contiguous()
    # REPRODUCIBILITY.  ``sdeint`` without an explicit ``bm`` builds a ``BrownianInterval``
    # seeded from OS entropy and **ignores** ``torch.manual_seed`` (hazard note in
    # ``sde/model.py``), so this arm was the only unseeded input to a 4-sigma assertion while
    # the SSA arm was already seeded via ``_generator(2)`` -- an asymmetry, not a choice.  The
    # size is ``(n_paths, noise_dim)``: noise_dim is the number of *reactions* (4 here), not
    # ``state_dim``, because the CLE's ``g`` is the rectangular ``(B, D, R)`` factor.
    bm = seed_everything(SEED).brownian(
        (n_paths, system.noise_dim),
        float(ts[0]),
        float(ts[-1]),
        stream="cle-vs-ssa",
        dtype=z0_batch.dtype,
        dt=dt,
    )
    cle = torchsde.sdeint(system, z0_batch, ts, method="euler", dt=dt, bm=bm)

    for k in range(1, len(ts)):
        mean_ssa, mean_cle = ssa[k].mean(0), cle[k].mean(0)
        std_ssa, std_cle = ssa[k].std(0), cle[k].std(0)
        stderr = ((std_ssa**2 + std_cle**2) / n_paths).sqrt()
        n_sigma = ((mean_ssa - mean_cle).abs() / stderr).max()
        rel_std = ((std_cle - std_ssa).abs() / std_ssa).max()
        assert float(n_sigma) < 4.0, (ts[k].item(), n_sigma, mean_ssa, mean_cle)
        assert float(rel_std) < 0.05, (ts[k].item(), rel_std, std_ssa, std_cle)


def test_ssa_conserves_the_reaction_invariant() -> None:
    """Brusselator: ``x + y`` changes only via ``R1`` (+1) and ``R4`` (-1), never via R2/R3.

    A cheap structural check that the SSA applies the right stoichiometry column: R2 and R3
    are the only reactions that move mass between species, and both leave ``x + y`` fixed.
    """
    system = Brusselator(omega=200.0)
    stoich = system.stoichiometry
    assert torch.equal(stoich.sum(0), torch.tensor([1.0, 0.0, 0.0, -1.0]))
    ts = torch.linspace(0.0, 1.0, 3)
    paths = gillespie_ssa(system, torch.tensor([1.0, 1.7]), ts, n_paths=64, generator=_generator(3))
    # Counts are integers, so Omega*(x+y) must be an integer at every step.
    totals = (paths.sum(-1) * 200.0)
    assert torch.allclose(totals, totals.round(), atol=1e-9)


def test_ssa_is_deterministic_given_a_generator() -> None:
    """§8 rule 4.  Two runs with the same seed are bit-identical; a different seed is not."""
    system = Schlogl(omega=20.0)
    ts = torch.linspace(0.0, 0.5, 4)
    kwargs = {"n_paths": 32}
    a = gillespie_ssa(system, torch.tensor([3.75]), ts, generator=_generator(4), **kwargs)
    b = gillespie_ssa(system, torch.tensor([3.75]), ts, generator=_generator(4), **kwargs)
    c = gillespie_ssa(system, torch.tensor([3.75]), ts, generator=_generator(5), **kwargs)
    assert torch.equal(a, b)
    assert not torch.equal(a, c)


def test_ssa_absorbing_state_is_frozen_not_hung() -> None:
    """A network that can die out must fill the remaining grid, not spin forever.

    Pure decay ``X -> 0`` reaches ``n = 0`` with all propensities zero; the ``tau = inf``
    branch must carry the state to the end of the grid.
    """

    class Decay(ChemicalLangevin):
        def __init__(self) -> None:
            super().__init__(torch.tensor([[-1.0]]), omega=5.0)

        def propensities(self, z: torch.Tensor) -> torch.Tensor:
            return (2.0 * z.clamp_min(0.0)).clamp_min(0.0)

    ts = torch.linspace(0.0, 20.0, 21)
    out = gillespie_ssa(Decay(), torch.tensor([1.0]), ts, n_paths=256, generator=_generator(6))
    assert torch.isfinite(out).all()
    assert float(out[-1].max()) == 0.0  # every chain extinct by t = 20 at rate 2
    assert (out[1:] <= out[:-1] + 1e-12).all()  # monotone decreasing: only the -1 channel


# ---------------------------------------------------------------------------
# The drift-diffusion coupling -- the §3 novelty's target
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("factory", [Schlogl, Brusselator])
def test_consistency_residual_is_zero_at_the_truth(factory: type[ChemicalLangevin]) -> None:
    """The Wave-1 target: residual == 0 exactly at ``(f, C)`` generated by a real ``h``."""
    system = factory()
    t = torch.tensor(0.0)
    z = torch.rand(16, system.state_dim, generator=_generator(12)) * 3.0 + 0.2
    cov_hat, h_hat, residual = diffusion_from_drift(
        system.stoichiometry,
        system.drift(t, z),
        float(system.omega),
        cov=system.diffusion_covariance(t, z),
    )
    assert float(residual.max()) < 1e-12, residual
    assert (h_hat >= 0).all()
    assert torch.allclose(cov_hat, system.diffusion_covariance(t, z), atol=1e-12)

    # Whether h itself is recovered is a rank question, and the two presets differ -- a
    # measured fact the Wave-1 head must respect.  Brusselator: 2 drift + 3 covariance
    # equations for R = 4 unknowns, and the pairs (s_1, s_4), (s_2, s_3) are sign-flips of
    # each other, so (f, C) pins h exactly.  Schlogl: D = 1 gives 1 + 1 = 2 equations for
    # R = 4 unknowns, so the consistency set is a 2-parameter family and NNLS returns a
    # basic (two-support) solution that is drift- and covariance-equivalent but not equal
    # to the truth.  The residual is still exactly zero, which is what is scored.
    true_h = system.propensities(z)
    if system.state_dim == 1:
        assert not torch.allclose(h_hat, true_h, atol=1e-3)
        assert int((h_hat > 0).sum(dim=1).max()) <= 2  # basic solution
    else:
        assert torch.allclose(h_hat, true_h, atol=1e-9)


def test_consistency_residual_is_positive_off_the_manifold() -> None:
    """A wrong-shape covariance is caught; the measured values quoted in the docstring."""
    system = Brusselator()
    t = torch.tensor(0.0)
    z = torch.tensor([[1.0, 1.7]])
    drift = system.drift(t, z)
    cov = system.diffusion_covariance(t, z)

    def residual(c: torch.Tensor) -> float:
        return float(diffusion_from_drift(system.stoichiometry, drift, 200.0, cov=c)[2][0])

    zeroed = cov.clone()
    zeroed[0, 0, 1] = zeroed[0, 1, 0] = 0.0
    inflated = cov.clone()
    inflated[0, 1, 1] *= 4.0
    assert residual(cov) < 1e-12
    assert abs(residual(zeroed) - 2.769) < 1e-3
    assert abs(residual(inflated) - 8.394) < 1e-3
    assert abs(residual(torch.eye(2).unsqueeze(0) / 200.0) - 0.816) < 1e-3


def test_drift_alone_does_not_determine_the_diffusion() -> None:
    """Corrects §3's "the diffusion is determined by the drift".

    ``S`` is rank 1 with four columns for Schlogl, so ``h`` and ``h + c (1, 1, 0, 0)`` are
    drift-equivalent.  Demonstrated two ways: an explicit drift-preserving perturbation that
    changes the covariance, and the gap between the true covariance and the one NNLS returns
    from the drift alone.
    """
    system = Schlogl(omega=20.0)
    t = torch.tensor(0.0)
    z = torch.tensor([[3.7473]])
    stoich = system.stoichiometry
    h = system.propensities(z)

    shifted = h + torch.tensor([[5.0, 5.0, 0.0, 0.0]])
    assert torch.allclose(shifted @ stoich.T, h @ stoich.T, atol=1e-12)  # same drift
    cov_true = torch.einsum("ij,bj,kj->bik", stoich, h, stoich) / 20.0
    cov_shift = torch.einsum("ij,bj,kj->bik", stoich, shifted, stoich) / 20.0
    assert float(cov_shift[0, 0, 0] - cov_true[0, 0, 0]) > 0.4  # different diffusion

    cov_from_drift, _, res = diffusion_from_drift(stoich, system.drift(t, z), 20.0)
    assert float(res.max()) < 1e-12  # the drift *is* matched...
    ratio = float(system.diffusion_covariance(t, z)[0, 0, 0] / cov_from_drift[0, 0, 0])
    assert ratio > 100.0, ratio  # ...yet the implied diffusion is off by two orders


def test_brusselator_quasicycle_amplitude() -> None:
    """The linear noise approximation at the fixed point: ``J Sigma + Sigma J^T + C = 0``.

    Regenerates the numbers in :class:`Brusselator`'s docstring and checks the design intent:
    ``b = 1.7`` is below the Hopf point ``b = 2`` (so the macroscopic system is a *stable*
    focus and every oscillation is noise-induced), yet the fluctuation is 25% of the fixed
    point because the mode is weakly damped.
    """
    from scipy.linalg import eigvals, solve_continuous_lyapunov

    system = Brusselator(omega=200.0)
    fixed = system.fixed_point().unsqueeze(0)
    assert torch.allclose(fixed[0], torch.tensor([1.0, 1.7]))
    # fixed_point() is the MACROSCOPIC (Omega -> inf) fixed point, and the finite-Omega drift
    # does not vanish there: the combinatorial x(x - 1/Omega) in R2 shifts it by O(1/Omega).
    # Measured -0.00850 at Omega = 200 -- exactly 1.7/200. The LNA is itself an Omega -> inf
    # theory, so evaluating it at the macroscopic point is the consistent choice.
    drift_at_fp = system.drift(torch.tensor(0.0), fixed)
    assert float(drift_at_fp.abs().max() * 200.0) < 2.0, drift_at_fp

    jac = torch.autograd.functional.jacobian(
        lambda z: system.drift(torch.tensor(0.0), z).sum(0), fixed
    )[:, 0, :].numpy()
    eig = eigvals(jac)
    assert eig[0].real < 0.0, "b = 1.7 must be below the Hopf bifurcation (stable focus)"
    assert abs(eig[0].imag) > 0.0, "must be a focus, not a node -- oscillation needs it"
    assert abs(abs(eig[0].real) - 0.1518) < 1e-3
    assert abs(2 * np.pi / abs(eig[0].imag) - 6.373) < 1e-2  # quasi-period

    cov = system.diffusion_covariance(torch.tensor(0.0), fixed)[0].numpy()
    sigma = solve_continuous_lyapunov(jac, -cov)
    assert abs(np.sqrt(sigma[0, 0]) - 0.2466) < 1e-3
    assert abs(sigma[0, 1] / np.sqrt(sigma[0, 0] * sigma[1, 1]) + 0.704) < 1e-3


def test_base_class_accepts_a_supplied_propensity_function() -> None:
    """The generic path: ``ChemicalLangevin(S, omega, propensity)`` with no subclass."""
    stoich = torch.tensor([[1.0, -1.0]])
    system = ChemicalLangevin(
        stoich, omega=10.0, propensity=lambda z, omega: torch.cat([torch.ones_like(z), z], dim=1)
    )
    z = torch.tensor([[2.0], [3.0]])
    t = torch.tensor(0.0)
    assert torch.allclose(system.drift(t, z), torch.tensor([[-1.0], [-2.0]]))
    assert torch.allclose(system.diffusion_covariance(t, z), torch.tensor([[[0.3]], [[0.4]]]))

    with pytest.raises(NotImplementedError):
        ChemicalLangevin(stoich, omega=10.0).drift(t, z)
    with pytest.raises(ValueError, match="omega"):
        ChemicalLangevin(stoich, omega=0.0)
    with pytest.raises(ValueError, match="stoichiometry"):
        ChemicalLangevin(torch.ones(3), omega=1.0)
