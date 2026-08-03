"""Initial-condition distributions for MIC multiple shooting, shared by the ODE and SDE stacks.

Paper section: §7 (``core/ic_samplers.py``), §2 (the published ODE MIC sampler), §4 F10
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

These cannot both be maximised.  The honest resolution is empirical, so this module
**exposes both ends and the interpolation between them and resolves nothing**:

* :class:`UniformSampler` / :class:`MICSampler` -- broad, invariant-measure-blind (end 1).
* :class:`OccupationMeasureSampler` -- draws ICs from the empirical occupation measure of
  simulated paths, i.e. exactly where the process goes (end 2).
* :class:`AnnealedSampler` -- broad early, invariant-measure-weighted late; the schedule is
  the knob and its shape is a Wave-1 measurement, not a claim made here.

v1 measures which wins on the §6 axes.  Note the outcome is *not* obviously "end 2":
§5 Tier 1 explicitly asks whether MIC recovers the second well when training data is
confined to the first, and an occupation-measure sampler built from single-well data
cannot propose ICs in the other well at all.  That failure mode is the point of the
comparison.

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

import torch
from torch import Tensor

__all__ = [
    "AnnealedSampler",
    "ICSampler",
    "MICSampler",
    "OccupationMeasureSampler",
    "UniformSampler",
]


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

    #: Short identifier recorded in the run's config / ledger row.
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
    either endpoint, is a Wave-1 measurement.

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
