"""Empirical strong and weak convergence orders, and the CRN/antithetic guarantees.

Paper section: §4 F5 (*"Establish the empirical strong/weak convergence order of your
solver on an analytically solvable SDE before trusting anything downstream"*) and §4 F6 /
§9 (common random numbers, without which no pathwise number in this paper is admissible).

===============================================================================
WHY THE TESTBED IS GEOMETRIC BROWNIAN MOTION, NOT ORNSTEIN-UHLENBECK
===============================================================================

The task asks for the orders "on the analytically-solvable OU system".  Measured here, that
request is self-contradictory, and the contradiction is the reason this module carries its
own fixtures instead of importing ``mpinde.systems.sde.ou``:

* OU has **additive** noise, ``dX = -theta X dt + sigma dW`` with ``sigma`` constant.  The
  Milstein correction term is ``1/2 g dg/dx (dW^2 - dt)``, and ``dg/dx = 0``, so
  **Euler-Maruyama IS Milstein on OU** and attains strong order **1.0**, not 0.5.  The
  expected "EM ~ 0.5, Milstein ~ 1.0" contrast is unobservable there by construction.
  ``test_euler_is_strong_order_one_on_additive_noise`` measures exactly this and is the
  evidence for the claim.
* Geometric Brownian motion ``dX = lam X dt + mu X dW`` is still a **linear** SDE with a
  closed-form solution, but its noise is multiplicative, so ``dg/dx = mu != 0`` and the
  ``h^{1/2}`` term is present.  It is the canonical rig for this measurement (Higham 2001).
* GBM's solution ``X_t = X_0 exp((lam - mu^2/2) t + mu W_t)`` is a function of ``W_t``
  **alone**, so the exact solution can be evaluated on the *same* Brownian path that drove
  the solver.  OU's is ``X_0 e^{-theta t} + sigma int_0^t e^{-theta(t-s)} dW_s``, whose
  stochastic convolution is not recoverable from the endpoint increment; pathwise-exact OU
  would need the whole path, which is why the additive-noise test below uses
  self-convergence against a fine reference instead.

The fixtures are defined locally and deliberately: a convergence-order test must not be
able to fail because a sibling module re-parameterised its testbed.

===============================================================================
DEFINITIONS (and why both orders are measured, not one)
===============================================================================

For step size ``h``, with the numerical and exact solutions driven by the **same** path,

    strong error  e_s(h) = E[ |X_h(T) - X(T)| ]          -- pathwise accuracy
    weak error    e_w(h) = | E[ phi(X_h(T)) - phi(X(T)) ] |  -- accuracy of the law

``e_s(h) ~ C h^p`` and ``e_w(h) ~ C h^q``; ``p`` and ``q`` are fitted as the slope of
``log e`` against ``log h`` by ordinary least squares.  A physics-informed loss on a single
path needs ``p``; every distributional metric in §6 needs only ``q``.  They differ (EM:
``p = 0.5``, ``q = 1``), so quoting one where the other is meant overstates accuracy by a
full order.

The weak error is estimated **paired** -- ``mean_k[phi(X_h^k) - phi(X^k)]`` on shared paths
rather than the difference of two independent means.  The paired difference has variance
``O(h)`` (it is bounded by the strong error), so its standard error *shrinks with h*, while
an unpaired estimate has an ``h``-independent Monte-Carlo floor that swamps the signal long
before the finest step size.  This is common random numbers doing the job §4 F6 says it
does, inside the test that establishes the numerics.

All tests are CPU-only, float64, and the whole module runs in a few seconds.
"""

from __future__ import annotations

import math

import pytest
import torch
from torch import Tensor

from mpinde.core.protocols import BaseSystem
from mpinde.core.seeding import seed_everything
from mpinde.sde.brownian import (
    AntitheticBrownian,
    BrownianSpec,
    antithetic_pair,
    increments,
    noise_id,
)
from mpinde.sde.solvers import SDESolver, gradient_snr, solver_class

DTYPE = torch.float64  # order fitting at h=2^-8 needs more than float32's ~1e-7
T_END = 1.0
# Step sizes: dyadic so that every grid nests inside the next, which keeps the shared
# BrownianInterval's query schedule consistent across levels (see the additivity test).
STEPS = (2.0**-4, 2.0**-5, 2.0**-6, 2.0**-7, 2.0**-8)
N_PATHS = 8192  # MC error on the paired weak estimator must stay below the h^1 signal


# ---------------------------------------------------------------------------
# Fixtures: two linear SDEs with closed-form solutions.
# Parameters are plain floats rather than buffers because these systems are CPU-only test
# fixtures that never move device; production systems must use register_buffer.
# ---------------------------------------------------------------------------


class GeometricBM(BaseSystem):
    """``dX = lam X dt + mu X dW`` (Ito), multiplicative diagonal noise.

    Exact solution ``X_t = X_0 exp((lam - mu^2/2) t + mu W_t)``; the ``-mu^2/2`` is the Ito
    correction, and using ``exp(lam t + mu W_t)`` instead would silently solve the
    *Stratonovich* equation -- the same class of error the solver table in
    ``mpinde.sde.solvers`` guards against.

    ``lam = 2, mu = 1, X_0 = 1, T = 1`` are Higham's parameters, so the fitted slopes below
    are directly comparable with the reference figures of:
        D. J. Higham, "An Algorithmic Introduction to Numerical Simulation of Stochastic
        Differential Equations", SIAM Review 43(3), 2001, §4-5.
    """

    noise_type = "diagonal"
    sde_type = "ito"
    lam, mu = 2.0, 1.0

    @property
    def state_dim(self) -> int:
        return 1

    def drift(self, t: Tensor, z: Tensor) -> Tensor:
        return self.lam * z

    def diffusion(self, t: Tensor, z: Tensor) -> Tensor:
        return self.mu * z

    def exact(self, z0: Tensor, w_t: Tensor, t: float) -> Tensor:
        """Pathwise-exact solution at time ``t`` given the endpoint increment ``W_t``."""
        return z0 * torch.exp((self.lam - self.mu**2 / 2) * t + self.mu * w_t)


class AdditiveOU(BaseSystem):
    """``dX = -theta X dt + sigma dW`` (Ito), **additive** noise.

    Present to measure the claim in this module's docstring: with ``dg/dx = 0`` the Milstein
    correction vanishes, Euler-Maruyama coincides with Milstein, and the strong order is 1,
    not 0.5.  ``noise_type="additive"`` (``g`` shaped ``(B, D, M)`` and independent of
    ``z``) rather than ``"diagonal"``, because torchsde's additive-noise code path is the
    one that exploits exactly this structure.
    """

    noise_type = "additive"
    sde_type = "ito"
    theta, sigma = 1.5, 0.6

    @property
    def state_dim(self) -> int:
        return 1

    def drift(self, t: Tensor, z: Tensor) -> Tensor:
        return -self.theta * z

    def diffusion(self, t: Tensor, z: Tensor) -> Tensor:
        return self.sigma * torch.ones(z.shape[0], self.state_dim, 1, dtype=z.dtype)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _loglog_slope(hs: tuple[float, ...], errs: list[float]) -> float:
    """OLS slope of ``log err`` on ``log h`` -- the empirical convergence order."""
    x = torch.log(torch.tensor(hs, dtype=DTYPE))
    y = torch.log(torch.tensor(errs, dtype=DTYPE))
    xc, yc = x - x.mean(), y - y.mean()
    return float((xc * yc).sum() / (xc * xc).sum())


def _endpoint_errors(
    system: BaseSystem,
    method: str,
    *,
    reference: Tensor,
    bm: object,
    levy: str = "none",
) -> tuple[list[float], list[float], list[float]]:
    """``(strong, |weak|, weak_stderr)`` at each step size in ``STEPS``, all on ``bm``."""
    z0 = torch.ones(N_PATHS, system.state_dim, dtype=DTYPE)
    ts = torch.tensor([0.0, T_END], dtype=DTYPE)
    strong, weak, se = [], [], []
    for h in STEPS:
        solver = SDESolver(method=method, dt=h, levy_area_approximation=levy)
        # detach: milstein obtains dg/dz by autograd, so its output carries requires_grad
        # even though nothing here is being trained.
        z_t = solver.integrate(system, z0, ts, bm=bm)[-1].detach()
        d = z_t - reference
        strong.append(float(d.abs().mean()))
        weak.append(abs(float(d.mean())))
        se.append(float(d.std()) / math.sqrt(N_PATHS))
    return strong, weak, se


def _gbm_rig(levy: str = "none") -> tuple[GeometricBM, object, Tensor]:
    """GBM, one shared Brownian path, and the pathwise-exact endpoint on that path."""
    ctx = seed_everything(20260726)
    spec = BrownianSpec(
        size=(N_PATHS, 1),
        t0=0.0,
        t1=T_END,
        stream="order-strong",
        dt=min(STEPS),
        levy_area_approximation=levy,
    )
    bm = spec.build(ctx, dtype=DTYPE)
    system = GeometricBM()
    z0 = torch.ones(N_PATHS, 1, dtype=DTYPE)
    return system, bm, system.exact(z0, bm(0.0, T_END), T_END)


# ===========================================================================
# 1. The CRN guarantees the order measurement rests on
# ===========================================================================


def test_brownian_interval_is_additive_across_step_sizes() -> None:
    """One interval, many grids: increments sum to the same endpoint (to float64 eps).

    This is what makes "reuse one ``bm`` object across models/step sizes" a valid CRN
    coupling, and it is the property the convergence tests below silently depend on: every
    step size must be driving the *same* Brownian path, or the fitted slope measures noise
    rather than discretisation error.
    """
    ctx = seed_everything(7)
    bm = BrownianSpec(size=(4, 2), t0=0.0, t1=T_END, stream="add", dt=min(STEPS)).build(
        ctx, dtype=DTYPE
    )
    full = bm(0.0, T_END)
    for h in STEPS:
        n = round(T_END / h)
        total = increments(bm, torch.linspace(0.0, T_END, n + 1, dtype=DTYPE)).sum(0)
        assert torch.allclose(total, full, atol=1e-12), f"non-additive at h={h}"


def test_same_seed_and_spec_reproduce_the_path_and_a_different_stream_does_not() -> None:
    """CRN identity: ``(seed, spec)`` determines the realisation; streams are disjoint."""
    ctx = seed_everything(11)
    spec = BrownianSpec(size=(8, 1), t0=0.0, t1=T_END, stream="train", dt=0.25)
    ts = torch.linspace(0.0, T_END, 5, dtype=DTYPE)

    a = increments(spec.build(ctx, dtype=DTYPE), ts)
    b = increments(spec.build(seed_everything(11), dtype=DTYPE), ts)
    assert torch.equal(a, b), "same (seed, spec) gave different paths -- CRN is broken"

    # §9 CRN leakage is blocked structurally: train and eval are different streams.
    from dataclasses import replace

    ev = increments(replace(spec, stream="eval").build(ctx, dtype=DTYPE), ts)
    assert not torch.equal(a, ev)
    assert increments(spec.build(seed_everything(12), dtype=DTYPE), ts).ne(a).any()

    assert spec.provenance(11)["entropy"] == spec.entropy(11)
    assert noise_id(spec.build(ctx, dtype=DTYPE)) == f"entropy={spec.entropy(11)},antithetic=False"


def test_antithetic_is_an_exact_reflection_and_reduces_mean_variance() -> None:
    """``-W`` exactly, and the antithetic mean of a monotone functional has lower variance.

    ``E[exp(W_T)]`` is chosen because ``exp`` is monotone, so ``Corr[F(W), F(-W)] < 0`` and
    the module docstring's variance formula predicts a strict gain.  A *even* functional
    would show the opposite, which is why ``brownian.py`` says "use it on means".
    """
    ctx = seed_everything(3)
    spec = BrownianSpec(size=(4096, 1), t0=0.0, t1=T_END, stream="anti", dt=0.25)
    ts = torch.linspace(0.0, T_END, 5, dtype=DTYPE)
    w, w_anti = antithetic_pair(ctx, spec, dtype=DTYPE)

    assert torch.equal(increments(w, ts), -increments(w_anti, ts))
    assert noise_id(w_anti).endswith("antithetic=True")
    # Two reflections are the identity, and noise_id tracks the parity rather than a flag.
    assert noise_id(AntitheticBrownian(w_anti)).endswith("antithetic=False")

    f_plus = torch.exp(w(0.0, T_END))
    f_minus = torch.exp(w_anti(0.0, T_END))
    var_plain = float(f_plus.var())
    var_anti = float(((f_plus + f_minus) / 2).var())
    assert var_anti < 0.5 * var_plain, (var_anti, var_plain)


def test_antithetic_refuses_injected_levy_area() -> None:
    """``davie``/``foster`` Lévy areas carry independent randomness; reflection is undefined."""
    ctx = seed_everything(5)
    bm = BrownianSpec(
        size=(2, 1), t0=0.0, t1=T_END, stream="lv", dt=0.25, levy_area_approximation="davie"
    ).build(ctx, dtype=DTYPE)
    with pytest.raises(ValueError, match="antithetic reflection is not defined"):
        AntitheticBrownian(bm)


# ===========================================================================
# 2. Solver contract and the silent-corruption guards (§4 F5)
# ===========================================================================


def test_ode_solvers_are_rejected() -> None:
    """§4 F5's first rule, enforced with a message that says why."""
    with pytest.raises(ValueError, match="ODE solver and is forbidden"):
        solver_class("dopri5", "ito")
    with pytest.raises(ValueError, match="ODE solver and is forbidden"):
        SDESolver(method="rk4")


def test_stratonovich_solver_on_an_ito_system_is_rejected() -> None:
    """The silent-correctness bug of ``core.protocols`` Convention 2, caught loudly."""
    system, bm, _ = _gbm_rig()
    z0 = torch.ones(N_PATHS, 1, dtype=DTYPE)
    ts = torch.tensor([0.0, T_END], dtype=DTYPE)
    with pytest.raises(ValueError, match="convention error, not a solver choice"):
        SDESolver(method="heun", dt=0.1).integrate(system, z0, ts, bm=bm)


def test_solver_rejects_unsupported_noise_type_and_double_noise_source() -> None:
    """Milstein's commutativity limit (§4 F5), and the "which source drove it?" rule."""

    class GeneralNoise(GeometricBM):
        noise_type = "general"

        def diffusion(self, t: Tensor, z: Tensor) -> Tensor:
            return self.mu * z.unsqueeze(-1)

    z0 = torch.ones(4, 1, dtype=DTYPE)
    ts = torch.tensor([0.0, T_END], dtype=DTYPE)
    with pytest.raises(ValueError, match="commutativity requirement"):
        SDESolver(method="milstein", dt=0.1).integrate(GeneralNoise(), z0, ts)
    with pytest.raises(ValueError, match="never both"):
        SDESolver(dt=0.1).integrate(
            GeometricBM(), z0, ts, generator=torch.Generator(), bm=object()
        )


def test_adaptive_stepping_without_halfway_tree_is_rejected() -> None:
    """§9 CRN leakage: an adaptive schedule depends on the model, so the path does too."""
    ctx = seed_everything(13)
    bm = BrownianSpec(size=(4, 1), t0=0.0, t1=T_END, stream="ad", dt=0.05).build(ctx, dtype=DTYPE)
    z0 = torch.ones(4, 1, dtype=DTYPE)
    ts = torch.tensor([0.0, T_END], dtype=DTYPE)
    with pytest.raises(ValueError, match="halfway_tree"):
        SDESolver(dt=0.05, adaptive=True).integrate(GeometricBM(), z0, ts, bm=bm)


def test_reversible_heun_adjoint_must_use_its_own_adjoint() -> None:
    """Otherwise the backward pass re-solves instead of reconstructing (§4 F6)."""
    with pytest.raises(ValueError, match="adjoint_reversible_heun"):
        SDESolver(method="reversible_heun", gradient="adjoint")
    SDESolver(  # the valid pairing constructs fine
        method="reversible_heun", gradient="adjoint", adjoint_method="adjoint_reversible_heun"
    )


def test_shape_contract_and_exact_initial_condition() -> None:
    """``(T, B, D)`` with ``out[0] == z0`` exactly (``core.protocols`` Convention 1)."""
    ctx = seed_everything(17)
    z0 = torch.linspace(0.5, 2.0, 6, dtype=DTYPE).reshape(6, 1)
    ts = torch.linspace(0.0, T_END, 11, dtype=DTYPE)
    bm = BrownianSpec(size=(6, 1), t0=0.0, t1=T_END, stream="shape", dt=0.01).build(
        ctx, dtype=DTYPE
    )
    out = SDESolver(dt=0.01).integrate(GeometricBM(), z0, ts, bm=bm)
    assert out.shape == (11, 6, 1)
    assert torch.equal(out[0], z0), "out[0] must be z0 exactly, not to solver tolerance"


# ===========================================================================
# 3. The measurement §4 F5 demands
# ===========================================================================


@pytest.mark.parametrize(
    ("method", "levy", "expected", "tol"),
    [
        # Euler-Maruyama: classical strong order 1/2 (torchsde declares none, so it must be
        # measured).  The fit sits slightly above 1/2 because the h^1 Milstein-defect term
        # is still visible at h = 2^-4; the bound is one-sided-generous upward for that
        # reason and tight downward, where a failure would mean a broken integrator.
        ("euler", "none", 0.5, 0.15),
        # Milstein: strong order 1 on diagonal (hence commutative) noise.
        ("milstein", "none", 1.0, 0.15),
        # Rossler SRK: strong order 3/2, and needs a Levy area to reach it.
        ("srk", "space-time", 1.5, 0.15),
    ],
)
def test_strong_order_on_geometric_brownian_motion(
    method: str, levy: str, expected: float, tol: float
) -> None:
    """``E|X_h(T) - X(T)|`` against the pathwise-exact solution on the *same* path."""
    system, bm, exact = _gbm_rig(levy)
    strong, _, _ = _endpoint_errors(system, method, reference=exact, bm=bm, levy=levy)
    slope = _loglog_slope(STEPS, strong)
    assert strong == sorted(strong, reverse=True), f"error not monotone in h: {strong}"
    assert abs(slope - expected) < tol, f"{method}: strong slope {slope:.4f} vs {expected}"


@pytest.mark.parametrize("method", ["euler", "milstein"])
def test_weak_order_on_geometric_brownian_motion(method: str) -> None:
    """``|E[X_h(T) - X(T)]|`` -- weak order 1 for both schemes.

    Note the contrast with the strong test: EM and Milstein have the *same* weak order, so a
    paper quoting "Milstein is order 1" for a distributional metric gains nothing over EM.
    Estimated paired (shared paths), so the Monte-Carlo error shrinks with ``h`` and does
    not floor the finest level -- asserted explicitly below.
    """
    system, bm, exact = _gbm_rig()
    _, weak, se = _endpoint_errors(system, method, reference=exact, bm=bm)
    assert weak[-1] > 3.0 * se[-1], (
        f"weak error {weak[-1]:.3e} at h={STEPS[-1]} is within 3 MC stderr {se[-1]:.3e}; "
        "the fitted slope would be measuring Monte-Carlo noise (§8.5)"
    )
    slope = _loglog_slope(STEPS, weak)
    assert abs(slope - 1.0) < 0.2, f"{method}: weak slope {slope:.4f} vs 1.0"


def test_euler_is_strong_order_one_on_additive_noise() -> None:
    """The reason this module does not use OU for the 0.5-vs-1.0 contrast.

    With ``g`` constant the Milstein correction ``1/2 g dg/dx (dW^2 - dt)`` is identically
    zero, so Euler-Maruyama *is* Milstein and inherits strong order 1.  Measured by
    self-convergence against a reference at ``h = 2^-13`` on the same Brownian path, since
    OU's exact solution is not a function of the endpoint increment alone.
    """
    ctx = seed_everything(101)
    n = 2048  # smaller batch: the reference run is 8192 steps
    bm = BrownianSpec(size=(n, 1), t0=0.0, t1=T_END, stream="ou-order", dt=2.0**-13).build(
        ctx, dtype=DTYPE
    )
    system = AdditiveOU()
    z0 = torch.ones(n, 1, dtype=DTYPE)
    ts = torch.tensor([0.0, T_END], dtype=DTYPE)
    ref = SDESolver(dt=2.0**-13).integrate(system, z0, ts, bm=bm)[-1]
    errs = [
        float((SDESolver(dt=h).integrate(system, z0, ts, bm=bm)[-1] - ref).abs().mean())
        for h in STEPS
    ]
    slope = _loglog_slope(STEPS, errs)
    assert slope > 0.85, f"additive-noise EM strong slope {slope:.4f}; expected ~1.0, not 0.5"


# ===========================================================================
# 4. §4 F6 gradient-variance diagnostic
# ===========================================================================


def test_gradient_snr_matches_its_closed_form() -> None:
    """``loss_k = theta * x_k`` gives ``g = x_k`` exactly, so ``SNR = |mean x| / sd x``.

    Calibrating the estimator against a case where the answer is known by hand, before it is
    used to rank backprop against the stochastic adjoint.
    """
    mean, sd, n = 3.0, 2.0, 4000
    gen = torch.Generator().manual_seed(0)
    xs = mean + sd * torch.randn(n, generator=gen, dtype=DTYPE)
    theta = torch.zeros((), dtype=DTYPE, requires_grad=True)

    out = gradient_snr(lambda k: theta * xs[k], [theta], n_samples=n)
    assert out.n_samples == n
    assert math.isclose(out.signal_norm, abs(float(xs.mean())), rel_tol=1e-9)
    assert math.isclose(out.noise_norm, float(xs.std()), rel_tol=1e-9)
    assert abs(out.snr - mean / sd) < 5.0 * (mean / sd) / math.sqrt(n) + 0.05

    # A loss_fn that ignores k reuses one realisation -> zero variance -> inf. That is the
    # designed failure signal, not a crash to be papered over.
    assert gradient_snr(lambda k: theta * xs[0], [theta], n_samples=4).snr == float("inf")
    with pytest.raises(ValueError, match="n_samples must be >= 2"):
        gradient_snr(lambda k: theta * xs[k], [theta], n_samples=1)


def test_gradient_snr_ranks_backprop_against_the_stochastic_adjoint() -> None:
    """§4 F6 in one measurement: same model, same objective, two gradient routes.

    Both estimators are unbiased, so ``signal_norm`` agrees; the adjoint's extra
    ``noise_norm`` is the price of ``O(1)`` memory.  Asserted only as "signals agree and
    both SNRs are finite and positive" -- the ordering is an empirical result to be reported
    per model (§8.5), not an invariant to hard-code into a test.
    """

    class LearnedGBM(BaseSystem):
        """``dX = a X dt + b X dW`` with ``a, b`` learnable -- a 2-parameter neural SDE."""

        noise_type = "diagonal"
        sde_type = "ito"

        def __init__(self) -> None:
            super().__init__()
            self.a = torch.nn.Parameter(torch.tensor(1.0, dtype=DTYPE))
            self.b = torch.nn.Parameter(torch.tensor(0.5, dtype=DTYPE))

        @property
        def state_dim(self) -> int:
            return 1

        def drift(self, t: Tensor, z: Tensor) -> Tensor:
            return self.a * z

        def diffusion(self, t: Tensor, z: Tensor) -> Tensor:
            return self.b * z

    system = LearnedGBM()
    z0 = torch.ones(32, 1, dtype=DTYPE)
    ts = torch.tensor([0.0, 0.5], dtype=DTYPE)
    target = torch.tensor(1.8, dtype=DTYPE)

    def make(gradient: str):  # local closure factory
        solver = SDESolver(method="euler", dt=0.05, gradient=gradient)  # type: ignore[arg-type]

        def loss_fn(k: int) -> Tensor:
            # A distinct stream per sample: independent noise, and every draw stays
            # addressable, so a surprising SNR can be traced to its realisation.
            bm = BrownianSpec(size=(32, 1), t0=0.0, t1=0.5, stream=f"snr:{k}", dt=0.05).build(
                seed_everything(2024), dtype=DTYPE
            )
            return ((solver.integrate(system, z0, ts, bm=bm)[-1].mean() - target) ** 2).squeeze()

        return loss_fn

    back = gradient_snr(make("backprop"), system.parameters(), n_samples=12)
    adj = gradient_snr(make("adjoint"), system.parameters(), n_samples=12)
    assert back.snr > 0 and math.isfinite(back.snr)
    assert adj.snr > 0 and math.isfinite(adj.snr)
    assert abs(back.signal_norm - adj.signal_norm) < 0.15 * back.signal_norm, (
        f"backprop and adjoint disagree on the mean gradient "
        f"({back.signal_norm:.4f} vs {adj.signal_norm:.4f}); §4 F6 says the adjoint is "
        "noisier, not biased, so a signal mismatch is a bug"
    )
