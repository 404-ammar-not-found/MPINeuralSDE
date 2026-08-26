"""The ODE<->SDE contract: ABCs and Protocols that every stack in ``mpinde`` speaks.

Spec section: §7 (repository architecture).  The correctness gates of §2 are stated
*against this module*: Gate 2 (the sigma -> 0 deterministic limit) is only a genuine
differential test because an ODE system and an SDE system are described by the **same**
:class:`BaseSystem` ABC and integrated through the **same** :class:`Solver` interface.
If the two stacks were allowed to diverge here, every cross-method number in the paper
would be silently corrupted without any run visibly failing (§9, "Core gates").

===============================================================================
CONVENTION 1 -- TENSOR SHAPES.  **Time-first: ``(T, B, D)``.  Repo-wide, no exceptions.**
===============================================================================

    T  number of time points in the requested grid ``ts``
    B  batch of initial conditions / Monte-Carlo paths (always present, even if B == 1)
    D  state dimension (``system.state_dim``)

* ``z0``  : ``(B, D)``       -- initial states.
* ``ts``  : ``(T,)``         -- strictly increasing 1-D grid; ``ts[0]`` is the time of ``z0``.
* output  : ``(T, B, D)``    -- ``out[0] == z0`` exactly.
* drift   : ``(B, D)`` -> ``(B, D)``

Rationale: ``torchdiffeq.odeint`` and ``torchsde.sdeint`` both return time-first, so
this convention needs zero permutes on either side and cannot drift out of sync.  A
``(B, T, D)`` convention would require a transpose in exactly one of the two stacks --
which is precisely the kind of asymmetry Gate 2 exists to catch.

Diffusion output shape depends on ``noise_type`` (torchsde's contract, reproduced here
so callers do not have to read torchsde's source):

    ``"diagonal"``   ``(B, D)``      -- ``g_ii``; D independent driving BMs.
    ``"scalar"``     ``(B, D, 1)``   -- one driving BM shared by all components.
    ``"additive"``   ``(B, D, M)``   -- must not depend on ``z`` (torchsde does not check).
    ``"general"``    ``(B, D, M)``   -- full ``g``; ``M == system.noise_dim``.

===============================================================================
CONVENTION 2 -- ITO vs STRATONOVICH.  **Ito is the repo default.**
===============================================================================

Every system, loss and metric in ``mpinde`` is written in the **Ito** convention unless
its docstring says otherwise, i.e. ``dz = f(t,z) dt + g(t,z) dW_t`` interpreted as an Ito
integral.  This matters and is not cosmetic:

* The two conventions describe the *same* SDE only after the drift correction

      f_Ito(t,z)_i = f_Strat(t,z)_i + 1/2 * sum_{j,k} g_kj(t,z) * d g_ij(t,z) / d z_k .

  For **additive** noise (``g`` independent of ``z``) the correction vanishes and the two
  conventions coincide -- which is why additive-noise testbeds are the honest place to
  claim "drift is identified exactly".
* Ito is what the transition-density / pseudo-likelihood losses (§4 F1) are derived in,
  what the Fokker-Planck generator ``L = f.grad + 1/2 tr(g g^T Hess)`` (§4 F11 iii) is
  written in, and what the Ito lemma correction ``1/2 tr(g g^T Hess H)`` in the §4 F4
  invariant-drift target assumes.
* torchsde's ``reversible_heun``, ``midpoint``, ``heun`` and ``adjoint_reversible_heun``
  solvers are **Stratonovich-only**.  Selecting one of them with ``sde_type="ito"`` is a
  silent convention error, not a solver choice: it changes the law being sampled by exactly
  the correction above.  :class:`Solver` implementations must reject the mismatch loudly.
  The log-ODE midpoint scheme belongs on that Stratonovich-only list too, but *under the
  name it dispatches on*.  torchsde 0.2.6 has exactly one entry whose attribute name and
  value differ -- ``settings.METHODS.log_ode_midpoint == 'log_ode'`` -- and it dispatches
  on the **value**.  So the string ``'log_ode_midpoint'`` is rejected under both
  ``sde_type`` values while ``'log_ode'`` runs (Stratonovich-only, and it additionally
  needs ``levy_area_approximation`` in ``('davie', 'foster')``).  Do not "fix" this by
  concluding the scheme is unavailable: it is the *spelling* that is unselectable, not the
  solver.  ``sde.solvers.SDE_METHODS`` is derived from ``METHODS.all()`` (values) for this
  reason.

===============================================================================
CONVENTION 3 -- BROWNIAN STREAM NAMES ARE A CLOSED SET.
===============================================================================

A Brownian realisation in this repo is addressed by ``(seed, stream)`` and is
**byte-identical** whenever both match (``core.seeding.entropy_for``).  §9 disqualifies any
pathwise metric evaluated on the noise realisation the model trained on, and because the
collision is exact rather than statistical, an accidental leak is completely silent.

:data:`BROWNIAN_STREAMS` is therefore a closed vocabulary, one name per data split, and the
config layer validates against it: :class:`~mpinde.core.config.SDEConfig` and
:class:`~mpinde.core.config.EvalConfig` may only name a stream in this set, and
:meth:`~mpinde.core.config.RunConfig.__post_init__` rejects a run whose two names are equal.
That check is what makes the §9 leakage attack structural; the vocabulary alone would not,
since two configs could both say ``"train"``.

Scope of the guarantee, stated exactly so nobody over-trusts it: the enforcement is at the
config boundary.  ``SeedContext.brownian`` and ``sde.brownian.BrownianSpec`` still accept a
free-form ``stream`` string, deliberately -- test rigs need throwaway streams
(``"gate1-2d"``, ``"snr:7"``) that must never appear in a run config.  A caller that hard-codes
a stream name instead of reading it from the :class:`~mpinde.core.config.RunConfig` is
outside the check.

===============================================================================
CONVENTION 4 -- ``MetricResult.mc_stderr`` is mandatory, not decorative.
===============================================================================

§8.5 makes Monte-Carlo error a real error bar reported alongside seed spread; a
difference below MC error is a null result.  Hence :class:`MetricResult` has no default
for ``mc_stderr``: a metric author must state, per metric, either the estimated standard
error of the estimator or ``0.0`` meaning "computed in closed form, no sampling".
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

import torch
from torch import Tensor, nn

__all__ = [
    "BROWNIAN_STREAMS",
    "DIFFUSION_HEADS",
    "IC_REGION_NAMES",
    "IC_SAMPLERS",
    "NOISE_TYPES",
    "SDE_TYPES",
    "WRAPPERS",
    "BaseSystem",
    "BrownianStreamName",
    "DiffusionHeadName",
    "DynamicalSystem",
    "HasHamiltonian",
    "HasPotential",
    "HasStationaryLogDensity",
    "ICRegionName",
    "ICSamplerName",
    "Loss",
    "Metric",
    "MetricResult",
    "NoiseType",
    "SDEType",
    "Solver",
    "WrapperName",
]

# ---------------------------------------------------------------------------
# Shared vocabulary.  These live here rather than in config.py or nets.py so that
# there is exactly one spelling of each option string in the repository; config,
# nets and the solver wrappers all import from this module.
# ---------------------------------------------------------------------------

SDEType = Literal["ito", "stratonovich"]
NoiseType = Literal["diagonal", "scalar", "additive", "general"]
WrapperName = Literal["none", "sigmoid", "squared", "clamp", "softclamp"]
DiffusionHeadName = Literal["scalar", "diagonal", "cholesky", "rectangular"]
#: Names of the samplers in ``core.ic_samplers`` (§4 F10).  A *name*, not a factory key:
#: "occupation" needs a path bank and "annealed" needs two sub-samplers, so the object is
#: always constructed by the caller.  The vocabulary lives here so config cannot drift
#: from what ``core.ic_samplers`` actually implements.
ICSamplerName = Literal["uniform", "mic", "occupation", "annealed"]
#: Named restrictions of the *training* IC support (§5 Tier 1, §6 axis 1).  ``"full"`` is the
#: registered default and the whole box.  Any other value names a row of
#: ``core.ic_samplers.IC_REGIONS`` and makes the training curriculum cover only part of the
#: state space -- which is what turns the evaluation's out-of-support strata from a
#: measurement of "unseen ICs" into a measurement of **extrapolation**.  Without a restricted
#: region the held-out set is drawn from the training distribution's own support and the
#: cross-basin stratum is empty by construction, because a box symmetric about the separatrix
#: puts exactly half its mass in each basin.
ICRegionName = Literal["full", "upper_basin"]
#: Names a run config may give a Brownian stream (Convention 3).  One per data split, and
#: closed on purpose: a free-form string lets a typo ("evel") or a copy-paste silently point
#: evaluation at the training realisation, which is byte-identical, not merely similar.
#: ``"val"`` is reserved and currently unused by any Brownian path; the in-training
#: validation rollout uses the stream named ``"eval"`` (``EvalConfig.brownian_stream``) and
#: the held-out score uses ``"eval:extrap"`` (``scripts/run_extrapolation.py``).
BrownianStreamName = Literal["train", "val", "eval"]

SDE_TYPES: tuple[str, ...] = ("ito", "stratonovich")
NOISE_TYPES: tuple[str, ...] = ("diagonal", "scalar", "additive", "general")
WRAPPERS: tuple[str, ...] = ("none", "sigmoid", "squared", "clamp", "softclamp")
DIFFUSION_HEADS: tuple[str, ...] = ("scalar", "diagonal", "cholesky", "rectangular")
IC_SAMPLERS: tuple[str, ...] = ("uniform", "mic", "occupation", "annealed")
#: Runtime twin of :data:`ICRegionName`, for ``config._check_in``.  Same reason as
#: :data:`IC_SAMPLERS`: a typo here would name a run trained on a different support.
IC_REGION_NAMES: tuple[str, ...] = ("full", "upper_basin")
BROWNIAN_STREAMS: tuple[str, ...] = ("train", "val", "eval")


# ---------------------------------------------------------------------------
# Systems
# ---------------------------------------------------------------------------


@runtime_checkable
class DynamicalSystem(Protocol):
    """Structural type of anything integrable by this repository, ODE or SDE.

    Implements ``dz = f(t,z) dt [+ g(t,z) dW_t]``.  A system with
    ``diffusion(...) is None`` is a deterministic ODE; the *same* protocol covers both,
    which is what lets the sigma -> 0 gate compare one object against itself rather than
    two unrelated code paths (§2 Gate 2).

    Note: this is a *data* protocol (``state_dim`` is an attribute, not a method), so
    ``isinstance(obj, DynamicalSystem)`` works but ``issubclass(cls, DynamicalSystem)``
    raises ``TypeError``.  Use ``isinstance``.  Runtime checks verify attribute
    *presence* only, never signatures -- they are a smoke test, not a proof.

    ``state_dim`` / ``noise_dim`` are declared **read-only** (``@property``, not a bare
    annotation) and this is load-bearing, not cosmetic.  :class:`BaseSystem` implements
    both as ``@property``; a read-only attribute does not satisfy a *mutable* protocol
    variable, so declaring them ``state_dim: int`` made every ``BaseSystem`` subclass fail
    to type-check as a ``DynamicalSystem`` -- while ``isinstance`` still passed, hiding it
    at runtime.  Three modules independently grew a local workaround for that
    (a ``DynamicalSystem | BaseSystem`` union, a re-declared narrower protocol).  Nothing
    in the repo assigns to either attribute, so read-only is also the honest declaration.
    """

    @property
    def state_dim(self) -> int:
        """Dimension ``D`` of the state vector."""
        ...

    @property
    def noise_dim(self) -> int:
        """Dimension ``M`` of the driving Brownian motion."""
        ...

    noise_type: str  # one of NOISE_TYPES; torchsde-compatible spelling
    sde_type: str  # one of SDE_TYPES; torchsde-compatible spelling

    def drift(self, t: Tensor, z: Tensor) -> Tensor:
        """``f(t, z)``.  ``t`` scalar tensor, ``z`` ``(B, D)`` -> ``(B, D)``."""
        ...

    def diffusion(self, t: Tensor, z: Tensor) -> Tensor | None:
        """``g(t, z)``, or ``None`` for a deterministic system.

        Shape follows ``noise_type`` (see module docstring, Convention 1).
        """
        ...


@runtime_checkable
class HasHamiltonian(Protocol):
    """Capability marker: the system carries a first integral ``H(z)`` of its drift.

    Under noise ``H`` is no longer conserved -- ``dE[H]/dt = E[grad H . f] +
    1/2 E[tr(g g^T Hess H)]`` by Ito's lemma -- so a metric consuming this must use the
    derived target, not zero (§4 F4).
    """

    def hamiltonian(self, z: Tensor) -> Tensor:
        """``H(z)``.  ``(..., D) -> (...)``."""
        ...


@runtime_checkable
class HasPotential(Protocol):
    """Capability marker: gradient system, ``f = -grad V``.

    Implies detailed balance and zero stationary entropy production (§5 Tier 1, §6 3b).
    """

    def potential(self, z: Tensor) -> Tensor:
        """``V(z)``.  ``(..., D) -> (...)``."""
        ...


@runtime_checkable
class HasStationaryLogDensity(Protocol):
    """Capability marker: the invariant density is known in closed form.

    Returns ``log rho_inf(z)`` **up to an additive constant** (the normalisation is
    generally not available analytically).  Every consumer must therefore be
    normalisation-invariant or estimate ``log Z`` itself -- KL against a self-normalised
    estimate is fine, a raw log-density comparison is not.
    """

    def stationary_log_density(self, z: Tensor) -> Tensor:
        """``log rho_inf(z) + const``.  ``(..., D) -> (...)``."""
        ...


class BaseSystem(nn.Module, ABC):
    """Concrete ABC for every system in ``mpinde/systems/``; satisfies :class:`DynamicalSystem`.

    Subclasses implement :meth:`drift` and, if stochastic, :meth:`diffusion`.  Parameters
    (sigma, rate constants, ...) must be registered with ``register_buffer`` so that
    ``.to(device)`` moves them -- a python float will silently pin the system to CPU and
    produce a device-mismatch error deep inside the solver.

    ``f`` / ``g`` are aliases required by ``torchsde``.  The repo-facing names stay
    ``drift`` / ``diffusion`` so an ODE system and an SDE system read identically; the
    aliases exist purely as the adapter to torchsde's naming and must never contain
    logic (any logic here would be a place for the two stacks to diverge -- §2 Gate 2).
    """

    #: torchsde-compatible noise structure; see Convention 1 for the ``g`` output shape.
    noise_type: str = "diagonal"
    #: Stochastic calculus convention; see Convention 2.  Ito unless stated otherwise.
    sde_type: str = "ito"

    @property
    @abstractmethod
    def state_dim(self) -> int:
        """Dimension ``D`` of the state vector."""

    @property
    def noise_dim(self) -> int:
        """Dimension ``M`` of the driving Brownian motion.

        Defaults to ``state_dim``, correct for ``diagonal`` and for square ``general``
        noise.  Override for ``scalar`` (``M = 1``) or rank-deficient noise.
        """
        return self.state_dim

    @property
    def is_stochastic(self) -> bool:
        """Whether this system defines a diffusion.

        Derived from the class, never from a hand-maintained flag: a boolean attribute
        that a subclass forgot to flip would be exactly the kind of silent ODE/SDE
        divergence this module exists to prevent.
        """
        return type(self).diffusion is not BaseSystem.diffusion

    @abstractmethod
    def drift(self, t: Tensor, z: Tensor) -> Tensor:
        """``f(t, z)``.  ``t`` scalar tensor, ``z`` ``(B, D)`` -> ``(B, D)``."""

    def diffusion(self, t: Tensor, z: Tensor) -> Tensor | None:
        """``g(t, z)``; ``None`` (the default) marks a deterministic system."""
        del t, z
        return None

    # -- torchsde adapter -------------------------------------------------
    def f(self, t: Tensor, y: Tensor) -> Tensor:
        """torchsde alias for :meth:`drift`."""
        return self.drift(t, y)

    def g(self, t: Tensor, y: Tensor) -> Tensor:
        """torchsde alias for :meth:`diffusion`; errors on a deterministic system."""
        out = self.diffusion(t, y)
        if out is None:
            raise TypeError(
                f"{type(self).__name__} is deterministic (diffusion is None); "
                "integrate it with the ODE solver, not sdeint."
            )
        return out

    def forward(self, t: Tensor, z: Tensor) -> Tensor:
        """``nn.Module`` entry point == the drift, so a system is a drop-in vector field."""
        return self.drift(t, z)


# ---------------------------------------------------------------------------
# Solvers
# ---------------------------------------------------------------------------


@runtime_checkable
class Solver(Protocol):
    """Uniform integration interface over ``torchdiffeq`` (ODE) and ``torchsde`` (SDE).

    Shape contract (module docstring, Convention 1), restated because every other module
    codes against it:

        ``integrate(system, z0, ts) -> (T, B, D)``  with  ``z0: (B, D)``, ``ts: (T,)``.

    ``out[0]`` must equal ``z0`` exactly (not to solver tolerance -- the solver is not
    called on the first point).  ``ts`` must be strictly increasing and 1-D, and ``ts[0]``
    is the time attached to ``z0``.  ``B`` is always present; there is no unbatched path.

    Randomness.  Deterministic solvers ignore both keyword arguments.  Stochastic solvers
    consume **exactly one** source, in this priority:

    * ``bm`` -- a ``torchsde.BrownianInterval``.  Pass this whenever the *same* noise
      realisation must be reused across models or methods (common random numbers, §4 F6).
      This is the only form under which a pathwise metric is admissible (§9 "CRN leakage").
    * ``generator`` -- a seeded ``torch.Generator``, used to construct a fresh
      ``BrownianInterval`` internally.  Reproducible, but *not* shared across calls.

    Passing both is an error, not a preference: it hides which one actually drove the run.
    """

    name: str

    def integrate(
        self,
        system: DynamicalSystem,
        z0: Tensor,
        ts: Tensor,
        *,
        generator: torch.Generator | None = None,
        bm: Any | None = None,
    ) -> Tensor:
        """Integrate ``system`` from ``z0`` over ``ts``; returns ``(T, B, D)``."""
        ...


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------


@runtime_checkable
class Loss(Protocol):
    """A scalar training objective that can report its own decomposition.

    ``__call__`` returns a **0-d** tensor still attached to the autograd graph.

    :meth:`terms` returns the individual, *unweighted* contributions from the most recent
    ``__call__``, each also still attached to the graph.  They must be live tensors rather
    than floats because §4 F7 requires per-term **gradient norms**
    (``torch.autograd.grad(term, params, retain_graph=True)``) to diagnose the gradient
    imbalance that makes the ODE-tuned ``lambda_phys = 10`` meaningless once the terms are
    a log-likelihood and a kernel score rather than two MSEs.  Detaching them here would
    delete the diagnostic.

    Signatures deliberately vary (a data loss needs an ensemble, a physics residual needs
    the system, a continuity term needs segment boundaries), so the protocol pins only the
    return contract.
    """

    name: str

    def __call__(self, *args: Any, **kwargs: Any) -> Tensor:
        """Return the weighted scalar objective."""
        ...

    def terms(self) -> Mapping[str, Tensor]:
        """Unweighted per-term values from the last ``__call__``, still differentiable."""
        ...


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class MetricResult:
    """One evaluation number with its Monte-Carlo error bar (§6, §8.5).

    Attributes:
        value: the point estimate.
        mc_stderr: standard error **of the estimator**, i.e. how much ``value`` would move
            under a fresh draw of the ``n_samples`` Monte-Carlo samples at fixed model and
            fixed seed.  This is *not* the seed spread; §8.5 requires both, reported
            separately.  Use ``0.0`` only when the metric is computed in closed form.
        n_samples: number of Monte-Carlo samples behind ``value``.  For a metric evaluated
            in closed form, the number of evaluation points (>= 1).
    """

    value: float
    mc_stderr: float
    n_samples: int

    def __post_init__(self) -> None:
        if self.mc_stderr < 0.0:
            raise ValueError(f"mc_stderr must be >= 0, got {self.mc_stderr}")
        if self.n_samples < 1:
            raise ValueError(f"n_samples must be >= 1, got {self.n_samples}")

    @property
    def ci95(self) -> float:
        """Half-width of the normal 95% Monte-Carlo interval, ``1.96 * mc_stderr``.

        Normal approximation: valid for the sample-mean-style estimators used here at the
        sample sizes in ``EvalConfig``; a metric whose estimator is not asymptotically
        normal (a quantile, a rare-event rate at few crossings) must bootstrap instead and
        say so in its docstring.
        """
        return 1.959963984540054 * self.mc_stderr

    def as_dict(self) -> dict[str, float | int]:
        """Ledger-ready flat record (§8.1: every number traces to a run directory)."""
        return {
            "value": self.value,
            "mc_stderr": self.mc_stderr,
            "n_samples": self.n_samples,
            "ci95": self.ci95,
        }


@runtime_checkable
class Metric(Protocol):
    """An evaluation quantity returning a value *and* its Monte-Carlo error.

    Metrics are evaluation-only: they return python floats inside a :class:`MetricResult`,
    not graph-attached tensors.  A quantity that needs to be differentiated belongs in
    :class:`Loss`.  Signatures vary by metric family (pathwise, distributional,
    rare-event, thermodynamic), so the protocol pins only the return type -- which is the
    part §8.5 depends on.

    **No ``name`` attribute, unlike :class:`Solver` and :class:`Loss`, and that asymmetry is
    the fix to a real defect rather than an oversight.**  Every metric in ``mpinde.metrics``
    is a module-level function; functions carry ``__name__`` but not ``name``, so requiring
    ``name: str`` here made ``isinstance(fn, Metric)`` ``False`` for all nineteen of them --
    a protocol with zero conformers, which type-checks nothing and documents a shape the
    repo does not use.  The name of a metric is the key it is registered under in
    ``mpinde.metrics.METRICS``; carrying it a second time on the object would let the two
    disagree.  A stateful metric object (one holding a
    fitted reference cloud, say) still conforms: it only needs ``__call__``.
    """

    def __call__(self, *args: Any, **kwargs: Any) -> MetricResult:
        """Compute the metric and its Monte-Carlo standard error."""
        ...
