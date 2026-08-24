"""Frozen, hashable configuration objects.  One config -> one run directory.

Paper section: §7 (repository architecture, ``configs/``), §8.1 (every reported number
traces to a committed run directory with config, git SHA and seed).

Design rules this module enforces:

* **Frozen and hashable.**  Every field is an immutable scalar or ``tuple``; a config can
  therefore be a dict key and cannot be mutated after a run starts.  Vary a setting with
  ``dataclasses.replace(cfg, lr=1e-4)`` -- stdlib, no bespoke ``.with_()`` helper.
* **Stable hashing across processes.**  :meth:`Config.config_hash` is a SHA-256 over
  canonical JSON.  Python's built-in ``hash()`` is salted per process
  (``PYTHONHASHSEED``), so a run directory named from it would change between the
  training process and the analysis process -- an untraceable-number bug of exactly the
  kind §8.1 forbids.
* **dt is first class.**  §4 F3: drift and diffusion are jointly identifiable only in
  favourable sampling regimes, and their errors trade off as the observation interval
  coarsens.  Both the solver step ``dt`` and the observation interval ``dt_obs`` are
  explicit top-level fields of :class:`CoreConfig` and both go into the hash, so a
  ``dt`` sweep produces distinct run directories automatically.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mpinde.core.protocols import (
    BROWNIAN_STREAMS,
    DIFFUSION_HEADS,
    IC_REGION_NAMES,
    IC_SAMPLERS,
    NOISE_TYPES,
    SDE_TYPES,
    WRAPPERS,
    BrownianStreamName,
    DiffusionHeadName,
    ICRegionName,
    ICSamplerName,
    NoiseType,
    SDEType,
    WrapperName,
)

__all__ = [
    "Config",
    "CoreConfig",
    "EvalConfig",
    "ODEConfig",
    "RunConfig",
    "SDEConfig",
]

# Length of the hash prefix used to name run directories.  12 hex chars = 48 bits: the
# birthday-collision probability over the ~1e4 runs this project will produce is ~1e-6.
_RUN_DIR_HASH_CHARS = 12


def _check_in(name: str, value: str, allowed: tuple[str, ...]) -> None:
    if value not in allowed:
        raise ValueError(f"{name}={value!r} must be one of {allowed}")


def _check_pos(name: str, value: float) -> None:
    if not value > 0:
        raise ValueError(f"{name} must be > 0, got {value}")


@dataclass(frozen=True)
class Config:
    """Base for all config dataclasses: canonical serialisation and a stable hash."""

    def to_dict(self) -> dict[str, Any]:
        """Plain nested dict; tuples survive as tuples, JSON turns them into arrays."""
        return dataclasses.asdict(self)

    def to_json(self, indent: int | None = 2) -> str:
        """Human-readable JSON for ``runs/<hash>/config.json``."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    def config_hash(self) -> str:
        """SHA-256 over canonical JSON.  Identical in every process, on every machine.

        Canonical = keys sorted, no whitespace.  Float ``repr`` in Python 3 is the
        shortest round-tripping decimal, so it is deterministic; the digest is therefore
        stable across interpreter runs, unlike ``hash()``.
        """
        d = self.to_dict()
        # Fields added after runs were shipped are omitted from the digest at their default,
        # so every pre-existing run directory keeps its hash (the directory name IS the
        # identity, see `ledger.run_dir_for`).  A non-default value is hashed as usual.
        for path, default in _HASH_OMIT_AT_DEFAULT:
            node = d
            for key in path[:-1]:
                node = node.get(key, {}) if isinstance(node, dict) else {}
            if isinstance(node, dict) and node.get(path[-1], default) == default:
                node.pop(path[-1], None)
        payload = json.dumps(d, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


#: (path in the config dict, default) pairs hashed only when non-default -- see Config.config_hash.
_HASH_OMIT_AT_DEFAULT: tuple[tuple[tuple[str, ...], object], ...] = (
    (("core", "fixed_data"), False), (("sde", "physics_norm"), "none"),
    (("sde", "physics_floor"), 3.0), (("sde", "physics_mask"), 0.0),
    (("sde", "physics_colloc_half_width"), 0.0),
    (("sde", "physics_support_bandwidth"), 0.0))


@dataclass(frozen=True)
class CoreConfig(Config):
    """Everything the ODE and SDE stacks share *identically*.

    Anything that must differ between the two stacks lives in :class:`ODEConfig` or
    :class:`SDEConfig` instead.  Keeping the shared part in one object is what makes an
    ODE/SDE comparison exact by construction rather than by convention (§2 Gate 2).
    """

    seed: int = 42
    device: str = "cpu"
    dtype: str = "float32"

    # -- vector field.  Architecture is inherited from the published ODE Phase-1 sweep
    #    (§2: width 128, 4 Linear layers == 3 hidden, tanh, Xavier) and is NOT re-swept.
    #    The diffusion head has its own, separate architecture question -- see SDEConfig.
    state_dim: int = 2
    hidden: int = 128
    layers: int = 4  # count of nn.Linear layers; 4 => 3 hidden. 33,666 params at D=2,h=128
    out_wrapper: WrapperName = "clamp"
    # ``clamp`` reproduces the published ODE net, where at width 128 it is the identity on
    # essentially every forward pass.  §4 F9: stochastic excursions reach the boundary far
    # more often than deterministic orbits, and a saturating clamp has exactly zero
    # gradient there -- SDE configs should select "softclamp".
    wrapper_limit: float = 20.0
    softclamp_leak: float = 0.01  # residual slope outside the soft bound; see nets.softclamp

    # -- time grid.  dt_obs is the reported sampling interval of §4 F3.
    t0: float = 0.0
    t1: float = 10.0
    dt: float = 1e-2  # solver step (fixed-step SDE solvers; ignored by adaptive ODE solvers)
    dt_obs: float = 1e-1  # interval between observed / supervised states

    # -- optimiser
    lr: float = 1e-3  # §4 F7: the published ODE lr=3e-3 does not transfer to a likelihood
    epochs: int = 3000
    grad_clip: float = 10.0
    lr_schedule: str = "cosine"

    # -- MIC (multiple-initial-condition multiple shooting), shared sampler
    mic: bool = False
    mic_num_segments: int = 4  # K = 4, as in the published ODE method (§2)
    mic_batch: int = 64  # ICs resampled per epoch (or the size of the fixed dataset, below)
    #: Data-limited regime: when True the training set is ONE fixed batch of ``mic_batch``
    #: trajectories, drawn once at the start of the run (ICs from the sampler, one fixed
    #: Brownian stream) and reused every epoch.  ``False`` is the curriculum regime, where a
    #: fresh batch is simulated from the true system every epoch.  The physics residual is
    #: motivated for scarce data; this is the switch that creates such a regime.
    fixed_data: bool = False
    ic_sampler: ICSamplerName = "uniform"
    # §4 F10: an IC distribution ignoring the invariant measure trains the field where the
    # process never goes; "occupation" / "annealed" samplers are the alternatives to test.
    # Validated against IC_SAMPLERS: an unvalidated free-form string here would let a typo
    # name a run that silently trained under a different curriculum (§8.1).  Note that
    # ``core.ic_samplers`` deliberately has no name -> object factory ("occupation" needs a
    # path bank, "annealed" needs two sub-samplers), so this field *names* the sampler for
    # the ledger; the object itself is constructed by the caller and passed in.
    ic_region: ICRegionName = "full"
    # Restricts the TRAINING IC support to a named half-space (``core.ic_samplers.IC_REGIONS``),
    # applied on top of ``ic_sampler`` by the runner, exactly as ``ic_sampler`` itself is.
    #
    # WHY IT IS A CONFIG FIELD AND NOT AN EVALUATION SETTING.  §6 axis 1 is reported as
    # evidence about extrapolation across initial conditions.  With ``"full"`` it cannot be:
    # the box is symmetric about the double well's separatrix, so every training run already
    # sees both basins densely and "an IC in a basin no training IC came from" describes an
    # IC that does not exist.  Only narrowing the training support makes that region real,
    # which makes this a property of the run and therefore of its hash -- a restricted-support
    # run and its unrestricted twin are different experiments and must not collide in the
    # ledger.  ``"full"`` reproduces the pre-2026-08-14 behaviour exactly.

    ic_low: tuple[float, ...] = (-2.0, -2.0)
    ic_high: tuple[float, ...] = (2.0, 2.0)

    def __post_init__(self) -> None:
        _check_in("out_wrapper", self.out_wrapper, WRAPPERS)
        _check_in("ic_sampler", self.ic_sampler, IC_SAMPLERS)
        _check_in("ic_region", self.ic_region, IC_REGION_NAMES)
        for name in ("hidden", "state_dim", "mic_batch", "epochs", "mic_num_segments"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1, got {getattr(self, name)}")
        if self.layers < 2:
            raise ValueError(f"layers must be >= 2 (input + output), got {self.layers}")
        _check_pos("dt", self.dt)
        _check_pos("dt_obs", self.dt_obs)
        _check_pos("lr", self.lr)
        if self.dt > self.dt_obs:
            raise ValueError(f"dt={self.dt} must not exceed dt_obs={self.dt_obs}")
        if self.t1 <= self.t0:
            raise ValueError(f"t1={self.t1} must exceed t0={self.t0}")
        if len(self.ic_low) != len(self.ic_high):
            raise ValueError("ic_low and ic_high must have the same length")
        if any(lo >= hi for lo, hi in zip(self.ic_low, self.ic_high, strict=True)):
            raise ValueError(f"ic_low {self.ic_low} must be strictly below ic_high {self.ic_high}")

    @property
    def n_obs(self) -> int:
        """Number of points on the observation grid, **both endpoints included**.

        ``t0`` and ``t1`` are both observed, so a 10-unit window at ``dt_obs=0.1`` has 101
        points, not 100.  Stated here so the off-by-one is decided once for the repo.
        """
        return round((self.t1 - self.t0) / self.dt_obs) + 1

    @property
    def n_segments_ok(self) -> bool:
        """Whether the observation grid splits evenly into ``mic_num_segments`` segments."""
        return (self.n_obs - 1) % self.mic_num_segments == 0


@dataclass(frozen=True)
class ODEConfig(Config):
    """Deterministic stack: MPINeuralODE as baseline and sigma -> 0 limit (§2).

    Loss weights are the published ones.  They are recorded here so the ODE baseline is
    reproducible, and are explicitly *not* inherited by :class:`SDEConfig` (§4 F7).
    """

    solver: str = "dopri5"
    rtol: float = 1e-8
    atol: float = 1e-8
    adjoint: bool = False  # backprop through the solver; the published setting

    lambda_phys: float = 10.0
    lambda_cont: float = 1.0
    lambda_reg: float = 1e-5  # L1 on theta

    def __post_init__(self) -> None:
        _check_pos("rtol", self.rtol)
        _check_pos("atol", self.atol)


@dataclass(frozen=True)
class SDEConfig(Config):
    """Stochastic stack: MPINeuralSDE (§3, §4).

    Numerical conventions worth reading before changing a field:

    * ``sde_type="ito"`` is the repo default (``core.protocols`` Convention 2).  torchsde's
      ``reversible_heun``/``midpoint``/``heun`` are Stratonovich-only; pairing one with
      ``"ito"`` changes the law being sampled.  The log-ODE midpoint scheme is Stratonovich-
      only as well, but spell it ``"log_ode"``: torchsde dispatches on the *value* of
      ``settings.METHODS.log_ode_midpoint``, which is ``'log_ode'``, so the string
      ``"log_ode_midpoint"`` is rejected under both ``sde_type`` values while ``"log_ode"``
      runs.  See ``core.protocols`` Convention 2.
    * ``solver="euler"`` (Euler-Maruyama) is strong order 0.5 and is the default because it
      is valid for *every* ``noise_type``.  ``milstein`` is strong order 1 but requires
      commutative noise (or Levy areas) -- §4 F5 requires the empirical strong/weak order to
      be measured on the OU rig before any of this is trusted.
    """

    sde_type: SDEType = "ito"
    noise_type: NoiseType = "diagonal"

    # -- solver
    solver: str = "euler"
    adaptive: bool = False
    rtol: float = 1e-4
    atol: float = 1e-5
    levy_area_approximation: str = "none"  # "space-time"/"davie"/"foster" for srk/log_ode

    # -- diffusion head g_phi (§4 F8).  This architecture *does* need its own sweep: the
    #    published ODE Phase-1 result says nothing about it.
    diffusion_head: DiffusionHeadName = "diagonal"
    g_noise_dim: int | None = None
    # ``M``, the number of driving Brownian channels, for ``diffusion_head="rectangular"``
    # only (§5 Tier 3: the CLE has one channel per *reaction*, ``D = 1, R = 4`` for Schlögl).
    # ``None`` on the three square heads, which are ``M = D`` by construction.  It lives in
    # the config -- rather than being read off ``system.noise_dim`` inside
    # ``MPINeuralSDE.from_config`` -- because the config hash is the ledger row (§8.1): a
    # model derived from the system is a head the recorded config does not describe.
    g_hidden: int = 64
    g_layers: int = 3
    g_min: float = 1e-3
    # Floor added after softplus, on every positive entry of every head.  Non-zero keeps the
    # transition density non-degenerate -- an exactly-zero diffusion makes the §4 F1
    # pseudo-likelihood infinite.  It buys *uniform* ellipticity only for the "scalar" and
    # "diagonal" heads; for "cholesky" the unconstrained off-diagonals mean it bounds
    # det(g g^T) but not lambda_min (measured in nets.DiffusionHead's docstring).
    g0: float = 0.1
    # Constant value of g_phi at initialisation (low-noise start).  §4 F3 prefers
    # overwriting this with nets.quadratic_variation_init(train_paths, dt_obs).

    # -- objective
    data_loss: str = "em_nll"  # §4 F1: pathwise MSE is inadmissible without declared CRN
    # "ozaki" is approach route A2: the same transition score with the drift linearised
    # inside the interval, which removes em_nll's O(dt_obs) truncation (data_.py).
    continuity_loss: str = "lna"  # §4 F2: a pointwise segment-end penalty biases g_phi -> 0
    physics_anchor: str = "drift"  # §4 F11 (i)-(v); "drift_diffusion" is the §3 novelty
    weighting: str = "fixed"  # fixed | gradnorm | ntk | uncertainty (§4 F7)
    lambda_phys: float = 1.0  # NOT the ODE's 10.0; units differ (§4 F7)
    #: Residual v2 (post-review): ``physics_norm="floored"`` divides each state's squared
    #: drift residual by ``(||f_phys|| + physics_floor)^2`` so the wells and the saddle are not
    #: out-weighted ~10^4:1 by the box corners; ``physics_mask`` > 0 drops collocation states
    #: with ``||f_phys|| > physics_mask * wrapper_limit``, the region the clamped head cannot
    #: represent.  Defaults reproduce the original squared residual in state units.
    physics_norm: str = "none"
    physics_floor: float = 3.0
    physics_mask: float = 0.0
    #: Extrapolation arm: when > 0, the drift residual is also evaluated on collocation states
    #: drawn uniformly from ``[-h, h]^D`` every epoch (a third set beside the rollout and the
    #: data states), so the physics prior supervises the drift where no trajectory goes.
    physics_colloc_half_width: float = 0.0
    #: Support-aware residual: when > 0, each collocation state's squared residual is weighted
    #: by 1 / (rho_data(z) / max rho_data + 0.05), with rho_data a Gaussian kernel density of
    #: the epoch's observed states at this bandwidth -- the prior speaks where the data are
    #: thin and is quiet where the likelihood already sees the drift.
    physics_support_bandwidth: float = 0.0
    lambda_cont: float = 1.0
    lambda_reg: float = 1e-5
    pinned_terms: tuple[str, ...] = ("reg",)
    # Loss terms held at their fixed `lambda_*` even under an adaptive weighting
    # (`core.weighting.PinnedTerms`). Default `("reg",)`: an L1 penalty is not an objective
    # whose scale must be discovered, and balancing it against the data likelihood collapsed
    # every arm's weights by ~17x (FINDINGS E14).
    #
    # `"phys"` is supported and is deliberately NOT the default, because the choice is not
    # free. The two auxiliary terms have measured, OPPOSITE requirements (E26): a large lambda
    # inverts the physics arm's likelihood on 3/3 seeds, while a small one stops the MIC
    # escape on 3/3. Pinning `phys` while leaving `cont` adaptive is the only composition that
    # is correct for both -- and it changes the registered objective, so it belongs in a dated
    # preregistration amendment rather than in a default.
    lambda_diff_coupling: float = 0.0  # FDT / CLE drift-diffusion residual (§3)

    # -- sigma -> 0 gate (§2 Gate 2)
    zero_diffusion: bool = False
    # Force ``g_phi == 0``, turning the SDE stack into an ODE while keeping every other code
    # path identical.  It lives in the *config* rather than only as a constructor keyword
    # because it changes the law being sampled: without it a Gate-2 run and its stochastic
    # twin hash identically and collide in the same run directory, so the two would be
    # indistinguishable in the ledger (§8.1).

    # -- Monte Carlo and randomness
    n_paths: int = 32  # paths per IC per training step
    crn: bool = True  # reuse one Brownian path across compared methods (§4 F6, §9)
    antithetic: bool = False
    brownian_stream: BrownianStreamName = "train"
    # Named entropy stream (see core.seeding), validated against BROWNIAN_STREAMS.  Equality
    # with EvalConfig.brownian_stream is what the §9 "CRN leakage" attack needs, and it is
    # rejected by RunConfig.__post_init__ -- not by this default value.  See protocols
    # Convention 4 for the exact scope of that guarantee.

    def __post_init__(self) -> None:
        _check_in("sde_type", self.sde_type, SDE_TYPES)
        _check_in("brownian_stream", self.brownian_stream, BROWNIAN_STREAMS)
        _check_in("noise_type", self.noise_type, NOISE_TYPES)
        _check_in("diffusion_head", self.diffusion_head, DIFFUSION_HEADS)
        # Mirrors MPINeuralSDE.__init__'s rule rather than trusting it: a rectangular head
        # whose M silently defaulted to D is CholeskyDiffusion without the triangular
        # structure -- a worse model chosen by accident -- and a square head handed M != D
        # would be a config that lies about the channel count.  Rejected here so it is a
        # config error and not a TypeError out of model construction.
        if (self.g_noise_dim is None) != (self.diffusion_head != "rectangular"):
            raise ValueError(
                f"diffusion_head={self.diffusion_head!r} with g_noise_dim="
                f"{self.g_noise_dim!r}: M is required by 'rectangular' and rejected by the "
                "square heads, which are M = D by construction. See "
                "core/nets.py::RectangularDiffusion."
            )
        if self.g_noise_dim is not None and self.g_noise_dim < 1:
            raise ValueError(f"g_noise_dim (M) must be >= 1, got {self.g_noise_dim}")
        _check_pos("g0", self.g0)
        if self.g_min < 0:
            raise ValueError(f"g_min must be >= 0, got {self.g_min}")
        if self.g0 <= self.g_min:
            raise ValueError(
                f"g0={self.g0} must exceed g_min={self.g_min}: g0 is realised as "
                "g_min + softplus(bias), which is strictly greater than g_min."
            )
        if self.n_paths < 1:
            raise ValueError(f"n_paths must be >= 1, got {self.n_paths}")


@dataclass(frozen=True)
class EvalConfig(Config):
    """Evaluation protocol (§6 axes, §8.3-8.5 hygiene).

    ``seeds`` is the model-training seed set, not a Monte-Carlo control: §8.4 requires >= 5
    seeds and reports a gap smaller than the seed spread as a null result.  Monte-Carlo
    error over ``n_paths`` is a *separate* error bar (§8.5) carried by
    :class:`~mpinde.core.protocols.MetricResult`.
    """

    n_paths: int = 512  # MC paths per IC for distributional metrics
    n_ics: int = 32  # held-out initial conditions
    t_long: float = 30.0  # long-horizon / invariant-measure window
    dt_eval: float = 1e-3  # finer than training dt: §9 "discretisation artefact"
    solver: str = "euler"
    rtol: float = 1e-6
    atol: float = 1e-7
    n_bootstrap: int = 1000  # bootstrap resamples for the seed-level 95% CI
    ci_level: float = 0.95
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    brownian_stream: BrownianStreamName = "eval"
    # Disjointness from SDEConfig.brownian_stream is enforced in RunConfig.__post_init__,
    # not by this default -- a default is a suggestion, and §9 needs a check.

    def __post_init__(self) -> None:
        for name in ("n_paths", "n_ics", "n_bootstrap"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1, got {getattr(self, name)}")
        _check_in("brownian_stream", self.brownian_stream, BROWNIAN_STREAMS)
        _check_pos("dt_eval", self.dt_eval)
        if not 0.0 < self.ci_level < 1.0:
            raise ValueError(f"ci_level must be in (0,1), got {self.ci_level}")
        if not self.seeds:
            raise ValueError("seeds must be non-empty (§8.4 requires >= 5 for reported runs)")

    @property
    def mc_stderr_floor(self) -> float:
        """Order of magnitude below which a metric difference is Monte-Carlo noise.

        ``1/sqrt(n_paths)`` -- the scaling of the standard error of any sample-mean
        estimator.  A convenience for sanity-checking a reported gap, not a substitute for
        the per-metric ``mc_stderr`` that §8.5 actually requires.
        """
        return 1.0 / math.sqrt(self.n_paths)


@dataclass(frozen=True)
class RunConfig(Config):
    """One complete experiment: the object whose hash names the run directory.

    ``ode`` and ``sde`` are both always present so that a single :class:`RunConfig` can
    describe an ODE run, an SDE run, or the sigma -> 0 gate that compares the two -- and so
    that a run directory records the settings of *both* stacks even when only one was
    exercised.  Unused settings cost a few bytes of JSON and remove any doubt later about
    what the other stack would have done.
    """

    name: str = "unnamed"
    method: str = "MPINeuralSDE"
    system: str = "double_well_2d"
    notes: str = ""
    core: CoreConfig = field(default_factory=CoreConfig)
    ode: ODEConfig = field(default_factory=ODEConfig)
    sde: SDEConfig = field(default_factory=SDEConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    def __post_init__(self) -> None:
        """Cross-validate the sub-configs.  Only checks no sub-config can make alone go here.

        **§9 "CRN leakage".**  A Brownian realisation is a deterministic function of
        ``(seed, stream)`` (``core.seeding.entropy_for``), so training and evaluation naming
        the same stream do not get *similar* noise -- they get the **byte-identical** path.
        §9 disqualifies any pathwise metric evaluated on the realisation the model trained
        on, and this particular leak fails silently and exactly: MSE, W2 and CRPS all move
        the right way, and no run errors.  Each sub-config's own default is the disjoint
        pair, but a default only describes the config nobody edited; the check below is what
        makes the disjointness hold for the ones that were edited.

        Not checked here, because it is out of reach of a config: whether the code that runs
        actually *reads* these fields.  See ``core.protocols`` Convention 4.
        """
        if self.eval.brownian_stream == self.sde.brownian_stream:
            raise ValueError(
                f"eval.brownian_stream and sde.brownian_stream are both "
                f"{self.sde.brownian_stream!r}: identical (seed, stream) gives a "
                "byte-identical Brownian path, so evaluation would run on the training "
                "noise realisation (§9 CRN leakage).  Pick two different names from "
                f"{BROWNIAN_STREAMS}."
            )

    def run_dir(self, root: str | Path = "runs") -> Path:
        """``<root>/<name>-<hash12>``.  Deterministic, collision-resistant, greppable.

        The name is cosmetic; the hash is the identity.  Two configs differing in any
        field -- including ``notes`` -- get different directories, which is deliberate:
        §8.7 keeps losing runs in the ledger, so overwriting is never the right behaviour.
        """
        return Path(root) / f"{self.name}-{self.config_hash()[:_RUN_DIR_HASH_CHARS]}"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunConfig:
        """Rebuild from :meth:`Config.to_dict` output (e.g. ``runs/<id>/config.json``).

        Round-trips exactly: ``RunConfig.from_dict(json.loads(c.to_json())).config_hash()
        == c.config_hash()``.  JSON turns tuples into lists, so tuple fields are restored
        here -- otherwise the reloaded config would hash differently from the one that
        produced the run, quietly breaking the number -> run-directory trace of §8.1.
        """
        data = dict(data)
        core = dict(data.pop("core", {}))
        for key in ("ic_low", "ic_high"):
            if key in core:
                core[key] = tuple(core[key])
        ev = dict(data.pop("eval", {}))
        if "seeds" in ev:
            ev["seeds"] = tuple(ev["seeds"])
        sde = dict(data.pop("sde", {}))
        if "pinned_terms" in sde:
            sde["pinned_terms"] = tuple(sde["pinned_terms"])
        return cls(
            core=CoreConfig(**core),
            ode=ODEConfig(**data.pop("ode", {})),
            sde=SDEConfig(**sde),
            eval=EvalConfig(**ev),
            **data,
        )
