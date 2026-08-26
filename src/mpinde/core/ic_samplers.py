"""Initial-condition distributions for MIC multiple shooting, shared by the ODE and SDE stacks.

Spec section: §7 (``core/ic_samplers.py``), §2 (the published ODE MIC sampler), §4 F10
(what changes about IC sampling once the dynamics are stochastic).

===============================================================================
THE TENSION THIS MODULE DOES NOT RESOLVE (§4 F10)
===============================================================================

Two correct statements that pull in opposite directions:

1. **MIC exists to cover states the data does not visit.**  That is the published claim of
   §2: multiple shooting from a broad, per-epoch-resampled IC distribution supplies the
   state-space support that the physics residual needs, and the residual in turn pins the
   field magnitude that broad support alone leaves loose.  A sampler concentrated where the
   training trajectories already are gives the residual nothing new to constrain.
2. **An IC distribution that ignores the invariant measure trains the field where the
   process never goes.**  Deterministically this costs accuracy in regions nobody scores.
   Stochastically it is worse: the objects being learned -- transition density, invariant
   measure, mean first-passage time -- are *expectations under the process's own law*.
   Capacity spent on states of vanishing stationary probability is capacity removed from
   the states every reported metric integrates over, and for a bistable system the mass
   ratio between "inside a well" and "far outside both wells" is exponential in ``1/sigma^2``.

These cannot both be maximised, so this module exposes both ends and the interpolation
between them:

* :class:`UniformSampler` / :class:`MICSampler` -- broad, invariant-measure-blind (end 1).
* :class:`OccupationMeasureSampler` -- draws ICs from the empirical occupation measure of
  simulated paths, i.e. exactly where the process goes (end 2).
* :class:`AnnealedSampler` -- broad early, invariant-measure-weighted late.

Every reported run uses :class:`UniformSampler` (``sde/train.py`` builds it for
``ic_sampler="uniform"``); the occupation and annealed samplers are implemented and tested
but not exercised by the paper.  Note the outcome of that comparison is *not* obviously
"end 2": §5 Tier 1 asks whether MIC recovers the second well when training data is
confined to the first, and an occupation-measure sampler built from single-well data
cannot propose ICs in the other well at all.

===============================================================================
CONVENTIONS
===============================================================================

* Output shape is ``(n, D)`` -- a batch of states, matching the ``z0`` argument of
  :class:`~mpinde.core.protocols.Solver` (Convention 1).
* Every sampler takes an explicit ``torch.Generator``; none of them touch the global RNG.
  Draw it from :meth:`~mpinde.core.seeding.SeedContext.fork` so that held-out evaluation
  ICs are identical across methods and seeds (§8.3) regardless of how much randomness the
  training loop consumed first.
* Tensors are created on ``generator.device``: a generator is device-bound in torch, so
  deriving the device from it is the one choice that cannot mismatch.
* ``progress`` is the training fraction in ``[0, 1]``.  Only :class:`AnnealedSampler` uses
  it; the others accept and ignore it so the training loop has a single call signature.
* "Resampled fresh every epoch" (§2) is a property of the *caller*: these objects are
  stateless w.r.t. epochs, the training loop calls :meth:`ICSampler.sample` once per epoch.

No name -> class registry is provided on purpose: :class:`OccupationMeasureSampler` needs a
path bank and :class:`AnnealedSampler` needs two sub-samplers, so a factory keyed on
``CoreConfig.ic_sampler`` alone could only build half the entries.  The training code that
owns the bank constructs the sampler.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import torch
from torch import Tensor

__all__ = [
    "IC_REGIONS",
    "AnnealedSampler",
    "HalfSpaceSampler",
    "ICSampler",
    "MICSampler",
    "OccupationMeasureSampler",
    "UniformSampler",
    "inverse_cdf_draw",
]


def inverse_cdf_draw(
    grid: np.ndarray, weight: np.ndarray, n: int, generator: torch.Generator | None
) -> Tensor:
    """``n`` float64 draws from the 1-D density ``weight`` tabulated on ``grid``.

    Trapezoidal CDF on the grid, one ``torch.rand`` call on ``generator``, linear
    interpolation of the inverse.  The grid is the only approximation, ``O(n_grid^-2)`` on
    the CDF.  Shared by every analytic stationary sampler so they agree on the construction.
    """
    cdf = np.concatenate(([0.0], np.cumsum(0.5 * (weight[1:] + weight[:-1]) * np.diff(grid))))
    cdf /= cdf[-1]
    unif = torch.rand(n, generator=generator, dtype=torch.float64).numpy()
    return torch.as_tensor(np.interp(unif, cdf, grid))

#: ``region name -> (half-space normal, offset)`` for :class:`HalfSpaceSampler`.
#:
#: **One definition, read by training and by evaluation.**  ``sde.train`` builds the training
#: sampler from it and ``experiments.evaluation`` derives the ``cross_basin`` stratum as its
#: exact complement.  Two definitions would let the held-out region drift away from the
#: region actually held out, which is the failure this table exists to prevent -- and it is
#: not hypothetical, since the two live in different packages.
#:
#: ``"upper_basin"`` is Tier 1's: :math:`x_1 + x_2 > 0`, the basin of the well at
#: :math:`(\tfrac14, \tfrac14)`.  The separatrix of ``DoubleWell2D``'s gradient flow is
#: **exactly** the line :math:`x_1 + x_2 = 0` -- at ``circulation = 0`` the flow decouples in
#: :math:`u = x_1 + x_2`, :math:`v = x_1 - x_2` as :math:`\dot u = -8u(2u-1)(2u+1)`,
#: :math:`\dot v = -4v`, so :math:`u` never changes sign and basin membership is
#: :math:`\operatorname{sign}(u)`, verified against a deterministic lattice integration at
#: 100.00% agreement.  It is **not** the separatrix at ``circulation != 0`` (measured 94.4% at
#: :math:`\kappa = 0.4`, 89.6% at 0.8, where the stable-manifold tangent tilts to
#: :math:`u = -0.2368 v`); every registered config has ``circulation = 0``, and a config that
#: does not must not use this region.
IC_REGIONS: dict[str, tuple[tuple[float, ...], float]] = {
    "upper_basin": ((1.0, 1.0), 0.0),
}


def _as_bounds(
    low: tuple[float, ...] | Tensor,
    high: tuple[float, ...] | Tensor,
) -> tuple[Tensor, Tensor]:
    """Validate and normalise a box to two 1-D float tensors.

    Bounds follow ``torch.get_default_dtype()`` rather than a hardcoded ``float32``: under
    ``torch.set_default_dtype(torch.float64)`` a hardcoded float32 box would round the
    bounds to ~1e-8 relative *before* the caller's cast to float64, silently degrading a
    float64 run's ICs to float32 precision.
    """
    dtype = torch.get_default_dtype()
    lo = torch.as_tensor(low, dtype=dtype).reshape(-1)
    hi = torch.as_tensor(high, dtype=dtype).reshape(-1)
    if lo.numel() != hi.numel():
        raise ValueError(f"low has {lo.numel()} entries, high has {hi.numel()}")
    if lo.numel() == 0:
        raise ValueError("bounds must be non-empty")
    if bool((lo >= hi).any()):
        raise ValueError(f"low {low} must be strictly below high {high} componentwise")
    return lo, hi


class ICSampler(ABC):
    """Base class: draw ``n`` initial conditions.

    Subclasses implement :meth:`sample`.  The class is an ABC rather than a Protocol
    because the samplers share the bound-validation helpers above, and because a
    ``NotImplementedError`` at the point of use is easier to diagnose than a duck-typing
    failure three frames into a training loop.
    """

    #: Display name for repr/logging only; the run config records the strategy separately
    #: (``cfg.core.ic_sampler``).
    name: str = "ic_sampler"

    @abstractmethod
    def sample(self, n: int, *, generator: torch.Generator, progress: float = 0.0) -> Tensor:
        """Draw ``(n, D)`` initial conditions.

        Args:
            n: batch size (``CoreConfig.mic_batch`` in training).
            generator: seeded, device-bound RNG; the sampler creates tensors on its device.
            progress: training fraction in ``[0, 1]``.  Ignored except by
                :class:`AnnealedSampler`.
        """

    def __call__(self, n: int, *, generator: torch.Generator, progress: float = 0.0) -> Tensor:
        return self.sample(n, generator=generator, progress=progress)


def _check_n(n: int) -> None:
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")


class UniformSampler(ICSampler):
    r"""Uniform on the box, ``z_0 ~ U([low, high])``.

    The trivial baseline: no knowledge of the dynamics, no knowledge of the invariant
    measure.  It is the ``ic_sampler="uniform"`` default of
    :class:`~mpinde.core.config.CoreConfig` and the reference point against which the
    §4 F10 alternatives must earn their complexity.
    """

    name = "uniform"

    def __init__(self, low: tuple[float, ...] | Tensor, high: tuple[float, ...] | Tensor) -> None:
        self.low, self.high = _as_bounds(low, high)

    @property
    def state_dim(self) -> int:
        return int(self.low.numel())

    def sample(self, n: int, *, generator: torch.Generator, progress: float = 0.0) -> Tensor:
        del progress
        _check_n(n)
        device = generator.device
        lo, hi = self.low.to(device), self.high.to(device)
        u = torch.rand(n, self.state_dim, generator=generator, device=device)
        return lo + u * (hi - lo)


class MICSampler(ICSampler):
    r"""The published ODE MIC sampler (§2): half uniform, half log-uniform.

    .. math::

        z_0 \sim \tfrac12\,\mathcal{U}([a, b]^D)
              + \tfrac12\,\exp\!\big(\mathcal{U}([\ln c, \ln d]^D)\big)

    The log-uniform half is the part that matters and the part that is easy to get wrong:
    it makes the IC batch cover *orders of magnitude*, so a fixed number of ICs constrains
    the field near the domain boundary (small components) as densely as it does in the bulk.
    A single uniform box devotes essentially all of its samples to the largest decade.

    Bounds are **required arguments with no defaults**.  The published values were
    ``[0.1, 10]^2`` uniform and ``[1e-3, 10]^2`` log-uniform, chosen for the Lotka-Volterra
    testbed of the ODE paper; §5 removes Lotka-Volterra from this repository entirely, so
    baking its numbers in as defaults would smuggle back the one testbed the specification excludes.
    What is inherited here is the *construction*, not the constants.

    **Sign note.**  A log-uniform law is defined on the positive orthant, which suits a
    population model but not the sign-symmetric §5 Tier-1 double well (wells at
    ``(1/4, 1/4)`` and ``(-1/4, -1/4)``).  With ``signed=True`` the log-uniform half draws a
    log-uniform *magnitude* and an independent uniform sign per component, which keeps the
    orders-of-magnitude coverage -- including arbitrarily close to the origin, the saddle
    region -- on a domain that straddles zero.

    Args:
        low, high: uniform-half box, componentwise.
        log_low, log_high: log-uniform-half magnitude range; must be strictly positive.
        frac_uniform: fraction of the batch from the uniform half.  ``0.5`` is the
            published split.
        signed: attach a random sign to the log-uniform magnitudes (see above).
    """

    name = "mic"

    def __init__(
        self,
        low: tuple[float, ...] | Tensor,
        high: tuple[float, ...] | Tensor,
        log_low: tuple[float, ...] | Tensor,
        log_high: tuple[float, ...] | Tensor,
        *,
        frac_uniform: float = 0.5,
        signed: bool = False,
    ) -> None:
        self.low, self.high = _as_bounds(low, high)
        self.log_low, self.log_high = _as_bounds(log_low, log_high)
        if self.log_low.numel() != self.low.numel():
            raise ValueError("uniform and log-uniform bounds must have the same dimension")
        if bool((self.log_low <= 0).any()):
            raise ValueError(f"log_low must be strictly positive, got {log_low}")
        if not 0.0 <= frac_uniform <= 1.0:
            raise ValueError(f"frac_uniform must be in [0,1], got {frac_uniform}")
        self.frac_uniform = frac_uniform
        self.signed = signed

    @property
    def state_dim(self) -> int:
        return int(self.low.numel())

    def sample(self, n: int, *, generator: torch.Generator, progress: float = 0.0) -> Tensor:
        del progress
        _check_n(n)
        device = generator.device
        dim = self.state_dim
        # Stratified split rather than a per-sample Bernoulli: same mixture, lower variance,
        # and the composition of an epoch's IC batch stops fluctuating for free.
        n_uniform = round(n * self.frac_uniform)
        n_log = n - n_uniform

        parts: list[Tensor] = []
        if n_uniform:
            lo, hi = self.low.to(device), self.high.to(device)
            u = torch.rand(n_uniform, dim, generator=generator, device=device)
            parts.append(lo + u * (hi - lo))
        if n_log:
            log_lo = self.log_low.to(device).log()
            log_hi = self.log_high.to(device).log()
            u = torch.rand(n_log, dim, generator=generator, device=device)
            mag = torch.exp(log_lo + u * (log_hi - log_lo))
            if self.signed:
                sign = torch.randint(
                    0, 2, (n_log, dim), generator=generator, device=device, dtype=torch.int64
                )
                mag = mag * (sign * 2 - 1).to(mag.dtype)
            parts.append(mag)

        out = torch.cat(parts, dim=0)
        # Shuffle: without it the first half of every batch is always the uniform half, and
        # any caller that slices the batch (train/val split, per-segment assignment) would
        # silently get a single component of the mixture.
        return out[torch.randperm(n, generator=generator, device=device)]


class OccupationMeasureSampler(ICSampler):
    r"""Draw ICs from the empirical occupation measure of simulated paths (§4 F10, end 2).

    Given paths :math:`\{z_t^{(b)}\}`, the empirical occupation measure is

    .. math::  \hat\mu_T = \frac{1}{TB}\sum_{t,b} \delta_{z_t^{(b)}},

    which for an ergodic process converges weakly to the invariant measure
    :math:`\mu_\infty` as :math:`T \to \infty`.  Sampling ICs from :math:`\hat\mu_T` trains
    the field in proportion to how often the process is actually there -- the states every
    §6 metric integrates over.

    **What this cannot do**, stated here because it is the whole §4 F10 tension: the support
    of :math:`\hat\mu_T` is the set of states already visited.  If the training paths never
    cross the barrier of a bistable system, no IC in the far well is proposable, and the
    §5 Tier-1 question "with data confined to one well, does MIC recover the other?" is
    answered "no" by construction rather than by measurement.  ``jitter`` widens the support
    by a Gaussian kernel of fixed bandwidth (a crude density-kernel smoothing) but cannot
    manufacture a distant mode.  Combine with a broad sampler through
    :class:`AnnealedSampler` when that matters.

    **Bank hygiene.**  What goes in is the caller's responsibility and is a real modelling
    choice: paths that have not equilibrated make :math:`\hat\mu_T` a transient measure, not
    the invariant one, so drop the burn-in before calling :meth:`update`.  The bank is FIFO
    with a cap, so a bank refreshed during training tracks the *current* model's occupation
    measure rather than accumulating one from an early, wrong model.

    Args:
        paths: initial bank, ``(T, B, D)`` (Convention 1) or ``(N, D)`` already flattened.
        jitter: standard deviation of Gaussian smoothing added to each drawn state, in
            state units.  ``0.0`` samples visited states exactly.
        max_states: FIFO cap on retained states.  Default 100k covers ``T=1000`` paths at
            ``B=100`` and costs 800 kB at ``D=2`` in float32 -- large enough that the cap
            never binds by accident, small enough to stay in cache-friendly memory.
    """

    name = "occupation"

    def __init__(self, paths: Tensor, *, jitter: float = 0.0, max_states: int = 100_000) -> None:
        if jitter < 0.0:
            raise ValueError(f"jitter must be >= 0, got {jitter}")
        if max_states < 1:
            raise ValueError(f"max_states must be >= 1, got {max_states}")
        self.jitter = jitter
        self.max_states = max_states
        self.bank = self._flatten(paths)

    @staticmethod
    def _flatten(paths: Tensor) -> Tensor:
        """``(T, B, D)`` or ``(N, D)`` -> ``(N, D)``."""
        if paths.ndim == 3:
            paths = paths.reshape(-1, paths.shape[-1])
        if paths.ndim != 2:
            raise ValueError(f"paths must be (T,B,D) or (N,D), got shape {tuple(paths.shape)}")
        if paths.shape[0] == 0:
            raise ValueError("paths bank is empty")
        return paths.detach()

    def update(self, paths: Tensor) -> None:
        """Append fresh states, keeping the most recent ``max_states`` (FIFO)."""
        new = self._flatten(paths).to(self.bank.device, self.bank.dtype)
        if new.shape[-1] != self.bank.shape[-1]:
            raise ValueError(f"state_dim {new.shape[-1]} != bank's {self.bank.shape[-1]}")
        self.bank = torch.cat([self.bank, new], dim=0)[-self.max_states :]

    @property
    def state_dim(self) -> int:
        return int(self.bank.shape[-1])

    def sample(self, n: int, *, generator: torch.Generator, progress: float = 0.0) -> Tensor:
        del progress
        _check_n(n)
        device = generator.device
        # With replacement, necessarily: n routinely exceeds the bank early in training, and
        # sampling without replacement would silently change the law being drawn from.
        idx = torch.randint(0, self.bank.shape[0], (n,), generator=generator, device=device)
        out = self.bank.to(device)[idx]
        if self.jitter > 0.0:
            out = out + self.jitter * torch.randn(
                out.shape, generator=generator, device=device, dtype=out.dtype
            )
        return out


class AnnealedSampler(ICSampler):
    r"""Interpolate broad -> invariant-measure-weighted over training (§4 F10).

    The mixture is

    .. math::  z_0 \sim w(p)\,\pi_{\text{broad}} + (1 - w(p))\,\pi_{\text{target}},
               \qquad w(p) = (1 - p)^{\gamma},

    with ``p`` the training progress in ``[0, 1]`` and ``gamma = power``.  ``w(0) = 1`` (all
    broad: cover the space while the field is still wrong everywhere) and ``w(1) = 0`` (all
    target: spend the final capacity where the process actually lives).  ``gamma > 1`` holds
    the broad phase longer; ``gamma < 1`` switches early.

    Why anneal at all rather than pick a side: early in training the model's own paths are
    wrong, so an occupation measure built from them is the occupation measure of a *wrong*
    model -- a self-confirming loop with no mechanism for discovering a missed mode.  Broad
    coverage first breaks the loop; concentration later buys accuracy where it is scored.
    That is an argument, not a result: the schedule shape, and whether annealing beats
    either endpoint, is not measured here.

    Args:
        broad: sampler used at ``progress = 0`` (typically :class:`MICSampler`).
        target: sampler used at ``progress = 1`` (typically
            :class:`OccupationMeasureSampler`).
        power: schedule exponent ``gamma > 0``.
    """

    name = "annealed"

    def __init__(self, broad: ICSampler, target: ICSampler, *, power: float = 1.0) -> None:
        if power <= 0.0:
            raise ValueError(f"power must be > 0, got {power}")
        self.broad = broad
        self.target = target
        self.power = power

    def broad_fraction(self, progress: float) -> float:
        """``w(p) = (1-p)^gamma``, clipped to ``[0, 1]`` so an overrunning loop is harmless."""
        return float(min(max(1.0 - progress, 0.0), 1.0) ** self.power)

    def sample(self, n: int, *, generator: torch.Generator, progress: float = 0.0) -> Tensor:
        _check_n(n)
        n_broad = round(n * self.broad_fraction(progress))
        parts = [
            sampler.sample(count, generator=generator, progress=progress)
            for sampler, count in ((self.broad, n_broad), (self.target, n - n_broad))
            if count > 0
        ]
        out = torch.cat(parts, dim=0)
        # Same reason as MICSampler: unshuffled, any slice of the batch is one component.
        return out[torch.randperm(n, generator=generator, device=out.device)]


class HalfSpaceSampler(ICSampler):
    r"""Restrict any sampler to the half-space :math:`\{z : n^\top z > c\}` by rejection.

    **Why this exists: without it the extrapolation claim cannot be tested at all.**

    The §6 evaluation asks whether a model is faithful on initial conditions the training
    curriculum did not cover -- and the reviewer's sharpest form of that question is an IC in
    a *different basin* from any training IC.  Under the registered Tier-1 setup that
    question is **vacuous**: the training box is symmetric about the origin
    (``ic_low = -ic_high``), the double well's separatrix is the line :math:`x_1 + x_2 = 0`,
    and both the uniform and the MIC sampler are symmetric under :math:`z \mapsto -z`, so
    ``P(u > 0) = 1/2`` exactly and *every* training run already sees both basins densely.
    There is no such IC to hold out.  "Extrapolation" could not be measured because the
    training support was never restricted.

    This sampler restricts it.  With ``normal = (1, 1)`` and ``offset = 0`` on Tier 1 the
    training ICs occupy exactly one basin, and the evaluation's ``cross_basin`` stratum --
    the reflected half -- becomes a region no training IC ever came from.  The *evaluation*
    stratification alone cannot create that; only narrowing the training support can, which
    is why this is a change to training and not only to measurement.

    **Rejection, not projection.**  Projecting rejected draws onto the boundary would pile
    mass on the separatrix -- the saddle, the least representative state in the domain -- and
    the resulting curriculum would be about the barrier rather than about the well.
    Rejection preserves the base sampler's shape exactly, conditioned on the half-space,
    which is what makes a restricted arm comparable with its unrestricted twin.

    Args:
        base: the sampler to restrict.  Its own semantics (MIC's mixture, an annealed
            schedule) are preserved, conditioned on the constraint.
        normal: :math:`n`, the half-space normal.  Need not be unit.
        offset: :math:`c`.  The kept set is the **open** half-space :math:`n^\top z > c`, so
            the boundary itself is never drawn -- on Tier 1 that is the separatrix, where the
            basin label is undefined.
        max_tries: rejection rounds before giving up.  A guard against a constraint that
            keeps (almost) nothing, which would otherwise hang: better a named failure than
            a run that never starts.

    Raises:
        ValueError: on an empty ``normal``, or a non-positive ``max_tries``.
        RuntimeError: from :meth:`sample`, when ``max_tries`` rounds did not fill the batch.
    """

    name = "half_space"

    def __init__(
        self,
        base: ICSampler,
        normal: tuple[float, ...] | Tensor,
        offset: float = 0.0,
        *,
        max_tries: int = 64,
    ) -> None:
        dtype = torch.get_default_dtype()
        self.normal = torch.as_tensor(normal, dtype=dtype).reshape(-1)
        if self.normal.numel() == 0:
            raise ValueError("normal must be non-empty")
        if not bool((self.normal != 0).any()):
            raise ValueError("normal must have a non-zero component, else it keeps nothing")
        if max_tries < 1:
            raise ValueError(f"max_tries must be >= 1, got {max_tries}")
        self.base = base
        self.offset = float(offset)
        self.max_tries = int(max_tries)

    @property
    def state_dim(self) -> int:
        return int(self.normal.numel())

    def keeps(self, z: Tensor) -> Tensor:
        """Boolean mask of the rows of ``z`` inside the half-space.  ``(..., D) -> (...)``."""
        return (z * self.normal.to(z.device, z.dtype)).sum(dim=-1) > self.offset

    def sample(self, n: int, *, generator: torch.Generator, progress: float = 0.0) -> Tensor:
        _check_n(n)
        kept: list[Tensor] = []
        have = 0
        for _ in range(self.max_tries):
            # Over-draw: at an acceptance rate of ~1/2 (the symmetric Tier-1 case) asking for
            # exactly the shortfall each round would need ~log2(n) rounds to converge.
            draw = self.base.sample(
                max(2 * (n - have), 8), generator=generator, progress=progress
            )
            good = draw[self.keeps(draw)]
            if good.numel():
                kept.append(good)
                have += int(good.shape[0])
            if have >= n:
                out = torch.cat(kept, dim=0)[:n]
                # Shuffle for the same reason MICSampler does: the concatenation is
                # round-major, so any caller slicing the batch would get one round.
                return out[torch.randperm(n, generator=generator, device=out.device)]
        raise RuntimeError(
            f"{type(self).__name__} drew {self.max_tries} rounds and filled only {have} of "
            f"{n} ICs inside {{z : n.z > {self.offset}}} with n={self.normal.tolist()}. The "
            "constraint and the base sampler's support are (nearly) disjoint -- check the "
            "half-space against the IC box rather than raising max_tries."
        )
