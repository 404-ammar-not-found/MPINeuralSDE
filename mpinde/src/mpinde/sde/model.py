"""The learnable object: ``dz = f_theta(z,t) dt + g_phi(z,t) dW_t``.

Paper section: §3 (the target object and where the novelty lives), §4 F2 (variance
collapse), §4 F3 (quadratic-variation initialisation), §4 F8 (diffusion parameterisation
and the well-posedness guards), §2 Gate 2 (the sigma -> 0 deterministic limit).

Shapes follow ``core.protocols`` Convention 1 throughout: ``z`` is ``(B, D)``, a diagonal
diffusion is ``(B, D)``, a general one is ``(B, D, D)``, an integrated trajectory is
``(T, B, D)``.

===============================================================================
CONVENTION -- ITO vs STRATONOVICH.  Flipping ``sde_type`` changes the LAW, not the code.
===============================================================================

:class:`MPINeuralSDE` carries ``sde_type`` as a declaration of which stochastic integral
the *same* pair ``(f_theta, g_phi)`` is to be read under.  Nothing in the coefficients
changes when you flip it; what changes is the process they define.  The two agree only
after the drift correction (``core.protocols`` Convention 2)

    f_Ito(t,z)_i = f_Strat(t,z)_i + 1/2 * sum_{j,k} g_kj(t,z) * d g_ij(t,z) / d z_k ,

which vanishes iff ``g_phi`` is state-independent (additive noise).  Consequences that
bite in this repository:

* A model trained under ``"ito"`` and then evaluated under ``"stratonovich"`` is a
  *different model*, by exactly the correction above.  The flag is part of the run
  identity, which is why it lives in :class:`~mpinde.core.config.SDEConfig` and enters the
  config hash.
* torchsde's ``reversible_heun`` / ``midpoint`` / ``heun`` / ``euler_heun`` / ``log_ode`` /
  ``adjoint_reversible_heun`` are Stratonovich-only.  This module records the convention;
  rejecting an incompatible solver is the solver wrapper's job (``sde/solvers.py``).
  Note the spelling: the runnable method string is ``'log_ode'``.  ``'log_ode_midpoint'``
  is only the *attribute name* in ``torchsde.settings.METHODS`` and is rejected by
  ``sdeint`` for both ``sde_type`` values and all four Lévy settings -- see the
  "method-name trap" section of ``sde/solvers.py``.
* The conversion itself is **not implemented here**: nothing in Wave 0 needs to convert a
  trained model between conventions, and an unused autograd Jacobian is an untested
  Jacobian.  The formula above is what to implement if Wave 1 needs it.

===============================================================================
CONVENTION -- WHICH WELL-POSEDNESS GUARD IS ACTIVE (§4 F8), AND WHAT IT COSTS.
===============================================================================

F8 warns that an unconstrained ``g_phi`` produces explosions and NaNs that masquerade as
optimiser bugs.  The guard active here is **boundedness by construction**, and it is a
property of the architecture rather than a penalty, a projection or a clip:

* :class:`~mpinde.core.nets.DiffusionHead` ends its trunk in ``tanh``, so the input to the
  final ``Linear`` lies in ``[-1, 1]^h``.  Hence every entry of ``g_phi`` obeys
  ``|g_ij(z)| <= g_min + softplus(max_i(||W_i||_1 + |b_i|))`` **uniformly in z**.
* Every map in the composition (``Linear``, ``tanh``, ``softplus``, the assembly) is
  globally Lipschitz, so ``g_phi`` is globally Lipschitz in ``z`` with constant at most the
  product of the layer spectral norms.
* The same argument applies to ``f_theta`` (:class:`~mpinde.core.nets.MLPField`): its final
  ``Linear`` also reads a ``tanh``-bounded activation, and every output wrapper in
  ``core.nets`` is non-expansive or (``softclamp``) Lipschitz with constant ``1 + leak``.

Bounded + globally Lipschitz coefficients give existence and uniqueness of a strong
solution and non-explosion for all finite time (Oksendal Thm 5.2.1; Karatzas & Shreve Thm
5.2.9) for **every** parameter value the optimiser can reach.  So no additional guard is
imposed, and there is no penalty term to tune.  :meth:`MPINeuralSDE.diffusion_certificate`
returns the two constants so a run can log them rather than assume them.

**The cost, stated plainly.**  ``g_phi`` is *bounded*, so it cannot represent a diffusion
that grows without bound in the state -- notably the multiplicative ``g = sigma |z|`` of
§5 Tier 2/3 outside the region where the network has capacity to track it.  Inside the
training region the head fits it fine; far outside, ``g_phi`` saturates to a constant
instead of growing.  That is a modelling bias in the tails, and it is the direct price of
having no explosion mode.  A run that needs genuine linear growth wants a head of the form
``g(z) = softplus(a) * ||z|| + ...`` -- a different parameterisation, not a flag on this
one.  The bias is invisible to pathwise metrics near the data and visible to rare-event
metrics (§6), which is where to look for it.

===============================================================================
REPRODUCIBILITY HAZARD -- measured, and it bites every caller of this class.
===============================================================================

``torchsde.sdeint(model, z0, ts, ...)`` **without an explicit** ``bm=`` constructs its
``BrownianInterval`` with ``entropy=None``, i.e. from system randomness.  It does **not**
read ``torch.manual_seed``.  Verified here: two calls in one process, each preceded by
``torch.manual_seed(0)`` and a freshly seeded model, produced different terminal states
(``[0.0752, -0.1498, ...]`` vs ``[-0.1425, 0.1004, ...]``).  So a run seeded through
``core.seeding.seed_everything`` is *still* irreproducible unless every integration passes a
``bm`` built by :meth:`~mpinde.core.seeding.SeedContext.brownian`.  That is also the only
form under which CRN (§4 F6, §9) means anything.  Route integration through the solver
wrappers in ``sde/solvers.py`` rather than calling ``sdeint`` directly.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from mpinde.core.config import RunConfig
from mpinde.core.nets import (
    DIFFUSION_HEAD_CLASSES,
    DiffusionHead,
    MLPField,
    RectangularDiffusion,
    ScalarDiffusion,
    quadratic_variation_init,
)
from mpinde.core.protocols import SDE_TYPES, BaseSystem, DiffusionHeadName, SDEType, WrapperName

__all__ = ["DriftOnlySystem", "MPINeuralSDE"]

# Multiplicative safety margin used when a quadratic-variation estimate lands at or below
# the head's floor ``g_min``.  A component with no observed noise legitimately estimates
# ~0, but the head cannot realise anything <= g_min, so the baseline is lifted to
# g_min * this factor rather than raising.  Kept tiny: the point is to start *at* the
# floor, visibly, not to invent noise the data does not show.
_QV_FLOOR_MARGIN = 1.001


class DriftOnlySystem(BaseSystem):
    """Deterministic view of a learned SDE: integrate ``f_theta`` as an ODE (§2 Gate 2).

    The drift module is **shared, not copied**: ``DriftOnlySystem(model.drift_net)`` holds
    the very same ``nn.Parameter`` objects as the SDE it came from.  That is what makes
    Gate 2 a differential test -- the deterministic and stochastic runs differ in the
    diffusion and in nothing else, not even in a re-initialised copy of the drift.

    Because :meth:`diffusion` is *not* overridden here it stays the inherited ``None``, so
    :attr:`~mpinde.core.protocols.BaseSystem.is_stochastic` is ``False`` and
    :meth:`~mpinde.core.protocols.BaseSystem.g` raises: passing this object to
    ``torchsde.sdeint`` is an error you get told about instead of a silent zero-noise run.
    """

    def __init__(self, field: MLPField) -> None:
        super().__init__()
        self.field = field

    @property
    def state_dim(self) -> int:
        return self.field.state_dim

    def drift(self, t: Tensor, z: Tensor) -> Tensor:
        """``f_theta(t, z)``; ``(B, D) -> (B, D)``."""
        return self.field(t, z)


class MPINeuralSDE(BaseSystem):
    """Neural SDE ``dz = f_theta(z,t) dt + g_phi(z,t) dW_t`` (§3).

    Composes the two blocks of ``core.nets`` and nothing else: the drift is
    :class:`~mpinde.core.nets.MLPField` -- literally the class the ODE stack uses, so the
    ``sigma -> 0`` limit compares one architecture against itself -- and the diffusion is
    one of the :class:`~mpinde.core.nets.DiffusionHead` parameterisations selected by
    ``diffusion_head`` (§4 F8).

    Satisfies :class:`~mpinde.core.protocols.DynamicalSystem` (so every metric written
    against the true system runs unchanged on the model) and, via
    :class:`~mpinde.core.protocols.BaseSystem`, exposes the ``f`` / ``g`` /
    ``noise_type`` / ``sde_type`` quadruple ``torchsde.sdeint`` requires.

    ``noise_type`` is taken from the head, never passed in: the head's output *shape* and
    the declared noise structure are the same fact, and letting a caller state them
    separately is how a ``(B, D)`` diagonal output ends up being read as a ``(B, D, 1)``
    scalar-noise column, which is a different law rather than an error.

    Args:
        state_dim: ``D``.
        hidden, layers: drift MLP width and ``nn.Linear`` count (§2 Phase-1 winner:
            ``128``, ``4``).
        diffusion_head: ``"scalar" | "diagonal" | "cholesky" | "rectangular"`` (§4 F8).  The
            first three are square (``M = D``); ``"rectangular"`` requires ``noise_dim`` and
            is §5 Tier 3's shape.
        noise_dim: ``M``, the number of driving Brownian channels.  ``None`` (the default)
            means ``M = D`` and is the only value the three square heads accept.  Required
            with ``diffusion_head="rectangular"`` and forbidden with the others -- a
            rectangular head whose ``M`` silently defaulted to ``D`` is a worse model chosen
            by accident, and a square head handed an ``M != D`` would be a silent lie about
            the channel count.
        g_hidden, g_layers: diffusion trunk width and layer count.  Swept separately from
            the drift -- the published ODE sweep says nothing about the diffusion head.
        g_min: strictly positive floor on every diagonal entry of ``g_phi``; guarantees
            uniform ellipticity, hence a non-degenerate transition density for the §4 F1
            pseudo-likelihood.
        g0: constant value of ``g_phi`` at initialisation.  Prefer overwriting it from data
            with :meth:`init_diffusion_from_qv` (§4 F3).
        sde_type: ``"ito"`` (repo default) or ``"stratonovich"``; see the module docstring
            -- this is a declaration about the law, not a switch on the coefficients.
        wrapper, wrapper_limit, softclamp_leak: drift output guard (§4 F9).  ``"clamp"``
            reproduces the published ODE net; ``"softclamp"`` is the non-saturating
            alternative F9 asks for and is what an SDE run should use, because stochastic
            excursions reach the boundary -- where ``clamp`` has *exactly* zero gradient --
            far more often than deterministic orbits do.
        zero_diffusion: freeze ``g_phi == 0`` exactly (§2 Gate 2).  The head is still
            constructed, so a checkpoint round-trips between a frozen and an unfrozen
            instance, but its parameters are detached from the graph and
            :meth:`diffusion` returns exact zeros.  Note ``is_stochastic`` remains ``True``
            -- it is derived from the class, per the ``core.protocols`` contract -- so use
            :meth:`drift_only` when you want an object that *is* an ODE rather than an SDE
            whose noise happens to vanish.
    """

    def __init__(
        self,
        state_dim: int = 2,
        hidden: int = 128,
        layers: int = 4,
        *,
        diffusion_head: DiffusionHeadName = "diagonal",
        noise_dim: int | None = None,
        g_hidden: int = 64,
        g_layers: int = 3,
        g_min: float = 1e-3,
        g0: float = 0.1,
        sde_type: SDEType = "ito",
        wrapper: WrapperName = "clamp",
        wrapper_limit: float = 20.0,
        softclamp_leak: float = 0.01,
        zero_diffusion: bool = False,
    ) -> None:
        super().__init__()
        if sde_type not in SDE_TYPES:
            raise ValueError(f"sde_type={sde_type!r} must be one of {SDE_TYPES}")
        if diffusion_head not in DIFFUSION_HEAD_CLASSES:
            raise ValueError(
                f"diffusion_head={diffusion_head!r} must be one of "
                f"{tuple(DIFFUSION_HEAD_CLASSES)}"
            )
        m_mismatch = ValueError(
            f"diffusion_head={diffusion_head!r} with noise_dim={noise_dim!r}: M is "
            "required by 'rectangular' and rejected by the square heads, which are "
            "M = D by construction. See core/nets.py::RectangularDiffusion."
        )

        self.drift_net = MLPField(
            state_dim,
            hidden,
            layers,
            wrapper=wrapper,
            wrapper_limit=wrapper_limit,
            softclamp_leak=softclamp_leak,
        )
        # Branch on the *name*, not on `noise_dim is not None`: the two are equivalent only
        # because of the mismatch check, and a type-checker cannot see that -- so the
        # `noise_dim is not None` form silently indexes the square-head table with a name it
        # does not contain whenever the check is ever weakened.
        if diffusion_head == "rectangular":
            if noise_dim is None:
                raise m_mismatch
            head: DiffusionHead = RectangularDiffusion(
                state_dim, g_hidden, g_layers, noise_dim=noise_dim, g_min=g_min, g0=g0
            )
        else:
            if noise_dim is not None:
                raise m_mismatch
            head = DIFFUSION_HEAD_CLASSES[diffusion_head](
                state_dim, g_hidden, g_layers, g_min=g_min, g0=g0
            )
        self.diff_head: DiffusionHead = head

        # Instance attributes shadowing the BaseSystem class defaults: torchsde reads both
        # off the instance, and the noise structure is a property of the head that was
        # actually built.
        self.noise_type = self.diff_head.noise_type
        self.sde_type = sde_type

        self.zero_diffusion = zero_diffusion
        if zero_diffusion:
            # No gradient path reaches these once diffusion() short-circuits to zeros;
            # detaching them makes that explicit to the optimiser instead of leaving
            # parameters with a permanently None .grad in the param group.
            self.diff_head.requires_grad_(False)

    # -- construction from a run config ------------------------------------
    @classmethod
    def from_config(cls, cfg: RunConfig) -> MPINeuralSDE:
        """Build from a :class:`~mpinde.core.config.RunConfig`; the single config->model map.

        Cross-checks ``cfg.sde.noise_type`` against the noise structure the selected head
        actually produces and raises on a mismatch.  A ``"cholesky"`` head declared as
        ``"diagonal"`` would hand torchsde a ``(B, D, D)`` tensor where it expects
        ``(B, D)``; torchsde does not validate this for every solver, so the run would
        either crash deep inside a solver or -- worse -- sample a different law.

        ``zero_diffusion`` is read from ``cfg.sde`` and is deliberately **not** also a
        keyword here: a keyword override would let a Gate-2 model be built from a config
        that says it is stochastic, and the two runs would then share a config hash and a
        run directory (§8.1).  Build the gate model from
        ``replace(cfg.sde, zero_diffusion=True)``, or call the constructor directly.

        ``diffusion_head="rectangular"`` carries its ``M`` in ``cfg.sde.g_noise_dim``, which
        ``SDEConfig.__post_init__`` requires for that head and rejects for the other three.
        ``M`` is **not** read off ``system.noise_dim`` here, and that is the point: the
        config hash is the ledger row (§8.1), so a head sized from the system at build time
        is a head the recorded config does not describe.  The place that knows both the
        system and the config is the enumeration -- ``experiments/grid.py::Cell.config``
        writes ``g_noise_dim`` from ``Testbed.noise_dim``, and ``grid._selfcheck`` pins that
        against the instantiated system so the two cannot drift.
        """
        head_cls = DIFFUSION_HEAD_CLASSES[cfg.sde.diffusion_head]
        if head_cls.noise_type != cfg.sde.noise_type:
            raise ValueError(
                f"config mismatch: diffusion_head={cfg.sde.diffusion_head!r} produces "
                f"noise_type={head_cls.noise_type!r}, but cfg.sde.noise_type="
                f"{cfg.sde.noise_type!r}"
            )
        return cls(
            cfg.core.state_dim,
            cfg.core.hidden,
            cfg.core.layers,
            diffusion_head=cfg.sde.diffusion_head,
            noise_dim=cfg.sde.g_noise_dim,
            g_hidden=cfg.sde.g_hidden,
            g_layers=cfg.sde.g_layers,
            g_min=cfg.sde.g_min,
            g0=cfg.sde.g0,
            sde_type=cfg.sde.sde_type,
            wrapper=cfg.core.out_wrapper,
            wrapper_limit=cfg.core.wrapper_limit,
            softclamp_leak=cfg.core.softclamp_leak,
            zero_diffusion=cfg.sde.zero_diffusion,
        )

    # -- DynamicalSystem / torchsde surface --------------------------------
    @property
    def state_dim(self) -> int:
        return self.drift_net.state_dim

    @property
    def noise_dim(self) -> int:
        """``M``, **from the head that was actually built** -- not ``BaseSystem``'s ``= D``.

        This override is the whole difference between "the rectangular head is constructed"
        and "the rectangular head works".  ``sde/train.py`` refuses to start unless
        ``net.noise_dim == system.noise_dim``, because model and reference are driven by one
        shared Brownian path (CRN, §4 F6/F1) -- and without this property that check compares
        the model's *state* dimension against the system's *channel* count.  Measured on the
        Tier-3 pairing before this existed: hot-swapping a ``noise_dim=4``
        :class:`~mpinde.core.nets.RectangularDiffusion` onto a ``D = 1`` model gave
        ``model.noise_dim = 1``, ``head.noise_dim = 4``, ``diffusion().shape = (B, 1, 4)``,
        and the run still died on ``1 != 4`` -- with the *same* error message as the original
        bug, so it reads as "the fix did not take" rather than "the fix was incomplete".
        """
        return self.diff_head.noise_dim

    def drift(self, t: Tensor, z: Tensor) -> Tensor:
        """``f_theta(t, z)``; ``(B, D) -> (B, D)``."""
        return self.drift_net(t, z)

    def diffusion(self, t: Tensor, z: Tensor) -> Tensor:
        """``g_phi(t, z)``.

        Shape follows :attr:`noise_type`: ``(B, D)`` for ``"diagonal"``, ``(B, D, M)`` for
        ``"general"`` with ``M = noise_dim`` (``= D`` for the square heads).  Returns the
        **factor** ``g``, never the covariance rate ``g g^T``.

        With ``zero_diffusion=True`` this returns exact zeros without evaluating the head:
        the shape is derived from :attr:`noise_type`, so the Gate-2 path costs one
        ``new_zeros`` rather than a forward pass whose result is discarded.
        """
        if self.zero_diffusion:
            d = self.state_dim
            shape = (
                (z.shape[0], d, self.noise_dim)
                if self.noise_type == "general"
                else (z.shape[0], d)
            )
            return z.new_zeros(shape)
        return self.diff_head(t, z)

    # -- Gate 2 -------------------------------------------------------------
    def drift_only(self) -> DriftOnlySystem:
        """Deterministic view sharing this model's drift parameters (§2 Gate 2).

        Use it for the apples-to-apples comparison against the ODE baselines: the returned
        object is a genuine ODE (``diffusion() is None``, ``is_stochastic`` False) driven
        by the *same* tensors as ``self``, so any difference in the resulting trajectory is
        attributable to the noise and to nothing else.

        Not cached -- the wrapper is a few bytes and holds no state, and caching it would
        create a second reference that outlives a ``.to(device)`` on the parent.
        """
        return DriftOnlySystem(self.drift_net)

    # -- §4 F2: the mandatory variance-collapse diagnostic ------------------
    def g_phi_norm(self, z: Tensor) -> float:
        """``E||g_phi(z)||_F`` over the supplied states -- **log this every epoch (§4 F2)**.

        F2 is the most likely single failure of the whole method: ``L_cont`` stitches
        segment ends to a *point* while the true segment end is a *distribution*, so the
        penalty is a bias term dragging ``g_phi`` toward zero and silently turning the
        Neural SDE back into a Neural ODE.  The symptom is monotone decay of this number.

        The collapse floor is ``sqrt(D) * g_min`` for a diagonal head, **not** zero: the
        head cannot go below its floor, so "it stopped at 4.5e-3" with ``D=2,
        g_min=1e-3`` is a fully collapsed model, not a small residual noise level.
        Compare against ``sqrt(D) * g_min``, never against 0.

        ``z`` should be the states the run actually visits (the empirical occupation
        measure), not a fixed grid -- for a state-dependent ``g_phi`` this is an average
        over whatever distribution you hand it, and averaging over a region the process
        never enters measures nothing (§4 F10).

        Returns a python float: it is a log line, not a training signal.  Differentiate
        :meth:`~mpinde.core.nets.DiffusionHead.magnitude` if you want a gradient.
        """
        if self.zero_diffusion:
            return 0.0
        with torch.no_grad():
            return float(self.diff_head.magnitude(z).mean())

    # -- §4 F3: quadratic-variation initialisation --------------------------
    def init_diffusion_from_qv(self, paths: Tensor, dt: float) -> Tensor:
        """Initialise ``g_phi`` at the realised noise scale of ``paths`` (§4 F3).

        ``ghat_i = sqrt(mean_k (Delta z_{k,i})^2 / dt)`` from
        :func:`~mpinde.core.nets.quadratic_variation_init`, installed as the head's
        constant baseline.  F3's point is that drift and diffusion are jointly identifiable
        only in favourable sampling regimes; starting ``g_phi`` at the data's own scale
        removes one of the two directions in which that trade-off can fail, at zero cost.

        Args:
            paths: ``(T, B, D)`` observed trajectories (Convention 1).
            dt: the **observation** interval of ``paths`` (``CoreConfig.dt_obs``), not the
                solver step.  Passing the solver step to coarser data inflates the estimate
                by exactly the ratio of the two.

        Returns:
            ``(D,)`` -- the baseline actually installed, after the ``g_min`` floor.  Log it:
            it differs from the raw estimate exactly when a component showed no noise, and
            that is worth seeing rather than inferring.

        Note:
            The estimator is biased **upward** by a relative ``f_i^2 dt / (g g^T)_ii``
            (see the source function's docstring).  It is an initialiser; it is not a
            reported sigma estimate, and a recovery number must not be read off it.
        """
        if self.zero_diffusion:
            raise ValueError(
                "init_diffusion_from_qv() on a zero_diffusion model: the head is frozen "
                "out of the graph, so the baseline would never be used."
            )
        ghat = quadratic_variation_init(paths, dt)
        slots = self.diff_head.diag_slots.numel()
        if slots == 1:
            # Isotropic head: one scalar must stand in for D components.  RMS, because the
            # head's single coefficient enters the covariance rate quadratically -- the
            # arithmetic mean of the magnitudes would under-state the total variance.
            ghat = torch.sqrt((ghat * ghat).mean()).reshape(1)
        baseline = ghat.clamp(min=self.diff_head.g_min * _QV_FLOOR_MARGIN)
        self.diff_head.set_baseline_(baseline)
        return baseline

    # -- §4 F8: the well-posedness constants --------------------------------
    def diffusion_certificate(self) -> dict[str, float]:
        """Upper bounds certifying linear growth and Lipschitz continuity of ``g_phi`` (§4 F8).

        Both are computed from the weights, not sampled, so they hold for **all** ``z``:

        * ``sup_entry`` -- ``max_ij sup_z |g_ij(z)|``.  The trunk ends in ``tanh``, so its
          output ``h`` satisfies ``||h||_inf <= 1`` and every raw head output obeys
          ``|raw_i| <= ||W_i||_1 + |b_i| =: R``.  Diagonal entries are
          ``g_min + softplus(raw) <= g_min + softplus(R)``; off-diagonal entries (Cholesky
          head) are ``raw`` itself, and ``softplus(R) >= R``, so the same number bounds
          them.  A **bounded** ``g`` trivially satisfies the linear-growth condition
          ``||g(z)|| <= C(1 + ||z||)``.
        * ``lipschitz`` -- ``prod_i ||W_i||_2`` over the trunk and head ``Linear`` layers,
          times ``sqrt(D)`` for the isotropic head (whose assembly replicates one scalar
          across ``D`` components, inflating the Frobenius norm by that factor).  ``tanh``
          and ``softplus`` are 1-Lipschitz and the diagonal/Cholesky assemblies are
          coordinate placements, so they contribute a factor of 1.

        Together these give existence, uniqueness and non-explosion of the strong solution
        for every reachable parameter value -- which is why this module imposes no
        additional guard (module docstring).  The Lipschitz constant is not fixed during
        training, though: it grows with the weights and it sets the step size a fixed-step
        solver needs, so a run that starts stiffening shows up here first.

        Returns zeros for a ``zero_diffusion`` model, which is the true certificate.
        """
        if self.zero_diffusion:
            return {"sup_entry": 0.0, "lipschitz": 0.0}
        with torch.no_grad():  # a diagnostic, never a training signal
            head = self.diff_head.head
            r = (head.weight.abs().sum(dim=1) + head.bias.abs()).max()
            sup_entry = self.diff_head.g_min + float(torch.nn.functional.softplus(r))

            lip = 1.0
            for m in self.diff_head.modules():
                if isinstance(m, nn.Linear):
                    lip *= float(torch.linalg.matrix_norm(m.weight, 2))
            if isinstance(self.diff_head, ScalarDiffusion):
                lip *= math.sqrt(self.state_dim)
        return {"sup_entry": sup_entry, "lipschitz": lip}
