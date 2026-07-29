"""Neural building blocks: the drift field, the diffusion heads, the output wrappers.

Paper section: §2 (the published ODE architecture, inherited verbatim), §4 F8 (diffusion
parameterisation), §4 F9 (the ``[-20, 20]`` clamp), §4 F3 (quadratic-variation
initialisation of ``g_phi``).

Shapes follow ``core.protocols`` Convention 1: states are ``(B, D)``, a diagonal diffusion
is ``(B, D)``, a full Cholesky factor is ``(B, D, D)``, and a rectangular ``"general"``
factor is ``(B, D, M)`` with ``M = noise_dim`` free of ``D`` (:class:`RectangularDiffusion`,
which is what §5 Tier 3's one-Brownian-motion-per-reaction-channel structure requires).

**Convention note -- what the diffusion heads return.**  A head returns the factor ``g``,
never the covariance ``g g^T``.  The instantaneous covariance rate of the state is
``g g^T`` (Ito), so anything reading a "noise magnitude" off a head must square it.  The
distinction is invisible in 1-D and is the standard place a factor of 2 or a square root
gets lost.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod

import torch
import torch.nn.functional as F  # noqa: N812  (torch's own conventional alias)
from torch import Tensor, nn

from mpinde.core.protocols import WRAPPERS, DiffusionHeadName, NoiseType, WrapperName

__all__ = [
    "DIFFUSION_HEAD_CLASSES",
    "CholeskyDiffusion",
    "DiagonalDiffusion",
    "DiffusionHead",
    "MLPField",
    "OutputWrapper",
    "RectangularDiffusion",
    "ScalarDiffusion",
    "quadratic_variation_init",
    "wrap_output",
]

# Bound used by the published "sigmoid" positivity mode: 18.0 * tanh(r / 18.0).  Kept as a
# named constant, and separate from CoreConfig.wrapper_limit, because it is part of the
# reproduction of the published ODE net (§2) and must not move when the clamp bound is
# swept.
_SIGMOID_MODE_SCALE = 18.0


def _inv_softplus(y: Tensor) -> Tensor:
    """Inverse of ``softplus``: ``x = log(exp(y) - 1)``, computed stably for large ``y``.

    ``log(expm1(y))`` overflows for ``y >~ 20``; there ``softplus(y) ~ y`` to within float32
    epsilon, so the branch returns ``y`` unchanged.
    """
    return torch.where(y > 20.0, y, torch.log(torch.expm1(y.clamp(min=1e-12))))


# ---------------------------------------------------------------------------
# Output wrappers
# ---------------------------------------------------------------------------


def wrap_output(
    r: Tensor,
    mode: WrapperName = "clamp",
    *,
    limit: float = 20.0,
    leak: float = 0.01,
) -> Tensor:
    """Bound the raw vector-field output; blow-up guard, not a physical constraint.

    Modes (``none``/``sigmoid``/``squared``/``clamp`` reproduce the published ODE net, §2):

    * ``none``      -- identity.
    * ``sigmoid``   -- ``18 tanh(r/18)``; smooth, bounded, saturating.
    * ``squared``   -- ``r|r|``; sign-preserving quadratic, unbounded.
    * ``clamp``     -- ``clip(r, -L, L)``.  Selected in the published ODE work, where at
      width 128 it is the identity on essentially every forward pass.
    * ``softclamp`` -- ``L tanh(r/L) + leak * r``.

    **Why ``softclamp`` exists (§4 F9).**  ``clamp`` has *exactly zero* gradient outside
    ``[-L, L]``: a component that leaves the box receives no learning signal at all and can
    only be rescued by the other components.  In the deterministic setting this was
    provably inert, but stochastic excursions reach the boundary far more often, so the
    same guard can be a training killer.  A plain ``L tanh(r/L)`` is smooth but its
    gradient still decays exponentially -- "soft" saturation is still saturation.  The
    ``+ leak * r`` term makes the derivative ``sech^2(r/L) + leak >= leak > 0`` everywhere,
    so the gradient is genuinely non-vanishing; the output grows only linearly with slope
    ``leak``, so the blow-up guard survives.  ``leak = 0`` recovers pure tanh.
    """
    if mode == "none":
        return r
    if mode == "sigmoid":
        return _SIGMOID_MODE_SCALE * torch.tanh(r / _SIGMOID_MODE_SCALE)
    if mode == "squared":
        return r * r.abs()
    if mode == "clamp":
        return torch.clamp(r, -limit, limit)
    if mode == "softclamp":
        return limit * torch.tanh(r / limit) + leak * r
    raise ValueError(f"unknown wrapper mode {mode!r}; expected one of {WRAPPERS}")


class OutputWrapper(nn.Module):
    """:func:`wrap_output` as a stateless ``nn.Module`` so it composes into ``Sequential``."""

    def __init__(
        self,
        mode: WrapperName = "clamp",
        *,
        limit: float = 20.0,
        leak: float = 0.01,
    ) -> None:
        super().__init__()
        if mode not in WRAPPERS:
            raise ValueError(f"unknown wrapper mode {mode!r}; expected one of {WRAPPERS}")
        self.mode: WrapperName = mode
        self.limit = limit
        self.leak = leak

    def forward(self, r: Tensor) -> Tensor:
        return wrap_output(r, self.mode, limit=self.limit, leak=self.leak)

    def extra_repr(self) -> str:
        return f"mode={self.mode!r}, limit={self.limit}, leak={self.leak}"


# ---------------------------------------------------------------------------
# Drift field
# ---------------------------------------------------------------------------


class MLPField(nn.Module):
    """The learned vector field ``f_theta``; identical for the ODE and the SDE drift.

    Reproduces the published ODE architecture (§2): ``layers`` ``nn.Linear`` layers
    (``layers=4`` => 3 hidden), ``tanh`` activations, Xavier-normal weights with zero
    biases, output passed through a positivity/blow-up wrapper.

    Parameter count at ``state_dim=2, hidden=128``, measured: ``layers=4`` -> **33,666**;
    ``layers=6`` -> 66,690.  RESEARCH_BRIEF §2 describes the published net as
    "3 hidden layers x 128 units, ~67k params", which is internally inconsistent -- 67k is
    the 5-hidden-layer net.  ``layers=4`` (33,666) is what the published implementation
    actually instantiates and what the Phase-1 sweep selected, so it is what is reproduced
    here; this class is verified parameter-for-parameter and forward-exact against it.

    Sharing one class between the two stacks is deliberate: §2 Gate 2 compares an SDE at
    ``g_phi = 0`` against the ODE on the same system, and that is only a differential test
    if the drift is literally the same module, not a re-implementation of it.

    The architecture is **not** re-swept -- §2 inherits the Phase-1 winner.  Only ``tanh``
    is supported, because an activation sweep is not in the inherited result and adding a
    knob nobody turns is how a config grows unfalsifiable defaults.

    ``t`` is accepted and ignored: every system in the testbed ladder (§5) is autonomous,
    but the signature must match ``DynamicalSystem.drift`` so a field and a system are
    interchangeable wherever a drift is expected.  A non-autonomous variant would
    concatenate ``t`` to ``z``; do that in a subclass, not with a flag.
    """

    def __init__(
        self,
        state_dim: int,
        hidden: int = 128,
        layers: int = 4,
        *,
        wrapper: WrapperName = "clamp",
        wrapper_limit: float = 20.0,
        softclamp_leak: float = 0.01,
    ) -> None:
        super().__init__()
        if layers < 2:
            raise ValueError(f"layers must be >= 2 (input + output), got {layers}")
        if state_dim < 1 or hidden < 1:
            raise ValueError(f"state_dim and hidden must be >= 1, got {state_dim}, {hidden}")

        self.state_dim = state_dim
        self.hidden = hidden
        self.layers = layers

        mods: list[nn.Module] = [nn.Linear(state_dim, hidden), nn.Tanh()]
        for _ in range(layers - 2):
            mods += [nn.Linear(hidden, hidden), nn.Tanh()]
        mods.append(nn.Linear(hidden, state_dim))
        self.net = nn.Sequential(*mods)

        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

        self.wrapper = OutputWrapper(wrapper, limit=wrapper_limit, leak=softclamp_leak)

    def forward(self, t: Tensor, z: Tensor) -> Tensor:
        """``f_theta(t, z)``; ``z`` ``(B, D)`` -> ``(B, D)``.  ``t`` is ignored (autonomous)."""
        del t
        out: Tensor = self.net(z)
        return self.wrapper(out)


# ---------------------------------------------------------------------------
# Diffusion heads
# ---------------------------------------------------------------------------


class DiffusionHead(nn.Module, ABC):
    """Base for the learned diffusion ``g_phi`` (§4 F8).

    Common structure, shared by all three parameterisations:

    * **Softplus with a floor.**  Every positive entry is ``g_min + softplus(raw)``, in all
      three heads identically (:meth:`ScalarDiffusion.assemble`,
      :meth:`DiagonalDiffusion.assemble`, and the diagonal branch of
      :meth:`CholeskyDiffusion.assemble`).  The floor is not cosmetic: ``g -> 0`` makes the
      diffusion degenerate, so the transition density collapses to a delta and the
      Euler-Maruyama pseudo-likelihood of §4 F1 diverges
      (``-log N(dz; f dt, g^2 dt)`` -> ``+inf``).

      **What the floor does and does not guarantee.**  For :class:`ScalarDiffusion` and
      :class:`DiagonalDiffusion` the covariance rate is diagonal, so every eigenvalue of
      ``g g^T`` is at least ``g_min^2`` and the diffusion is *uniformly* elliptic: strong
      existence and uniqueness and a smooth transition density follow, which is the
      regularity every estimator here assumes.  For :class:`CholeskyDiffusion` the
      off-diagonals are unconstrained, and then the floor bounds only the **determinant**,
      ``det(L L^T) = (prod_i L_ii)^2 >= g_min^(2D) > 0``, not the smallest eigenvalue.
      Measured at ``D = 2, g_min = 1e-3`` (so ``g_min^2 = 1e-6``), sweeping the single
      off-diagonal of ``L``: ``lambda_min(L L^T)`` = 1e-6 / 1e-12 / 1e-14 / 1e-16 / 1e-18 at
      off-diagonal 0 / 1 / 10 / 100 / 1000, with ``det`` pinned at 1e-12 throughout.  So the
      Cholesky head is elliptic pointwise but **not uniformly**, and a run using it should
      log ``lambda_min`` alongside the §4 F2 magnitude diagnostic; a large off-diagonal is a
      near-singular covariance wearing a healthy-looking ``||g||``.
    * **Zero-initialised final layer.**  The last ``Linear`` has zero weight and a bias set
      so that ``g_phi(t, z) == g0`` for all ``z`` at initialisation: a constant, low-noise
      start, with the state dependence learned from there rather than assumed.  Note the
      standard side effect: at the very first optimiser step the gradient w.r.t. the hidden
      activations is ``W_last^T delta == 0``, so only the final layer moves on step 1.  The
      final-layer gradient itself is non-zero, so the symmetry breaks immediately after.
    * **Sign.**  A head returns the *factor* ``g``, not ``g g^T``.  See the module docstring.

    §4 F2 makes the mandatory run diagnostic ``E||g_phi||`` per epoch: monotone decay
    toward the floor means the continuity penalty has silently turned the Neural SDE back
    into a Neural ODE.  :meth:`magnitude` computes it.
    """

    #: torchsde noise structure this head's output shape is valid for.
    noise_type: NoiseType

    def __init__(
        self,
        state_dim: int,
        hidden: int = 64,
        layers: int = 3,
        *,
        g_min: float = 1e-3,
        g0: float = 0.1,
    ) -> None:
        super().__init__()
        if layers < 2:
            raise ValueError(f"layers must be >= 2 (input + output), got {layers}")
        if g_min < 0.0:
            raise ValueError(f"g_min must be >= 0, got {g_min}")
        if g0 <= g_min:
            raise ValueError(
                f"g0={g0} must exceed g_min={g_min}: the head realises "
                "g = g_min + softplus(bias) > g_min for any finite bias."
            )
        self.state_dim = state_dim
        self.g_min = g_min

        trunk: list[nn.Module] = [nn.Linear(state_dim, hidden), nn.Tanh()]
        for _ in range(layers - 2):
            trunk += [nn.Linear(hidden, hidden), nn.Tanh()]
        self.trunk = nn.Sequential(*trunk)
        self.head = nn.Linear(hidden, self.n_out)

        for m in self.trunk.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.zeros_(self.head.weight)
        self.set_baseline_(g0)

    # -- subclass contract ------------------------------------------------
    @property
    @abstractmethod
    def n_out(self) -> int:
        """Width of the raw head output before it is assembled into ``g``."""

    @property
    @abstractmethod
    def diag_slots(self) -> Tensor:
        """Indices of the raw output that become strictly positive diagonal entries.

        Used by :meth:`set_baseline_` to place a constant baseline; all other slots are
        off-diagonal and are zero-initialised so ``g0`` starts isotropic.
        """

    @abstractmethod
    def assemble(self, raw: Tensor) -> Tensor:
        """Map raw head output ``(B, n_out)`` to ``g`` in this head's noise-type shape."""

    # -- shared behaviour -------------------------------------------------
    @property
    def noise_dim(self) -> int:
        """``M``: how many driving Brownian channels this head's output is sized for.

        ``D`` for all three square heads -- ``"diagonal"`` output ``(B, D)`` means ``D``
        independent BMs, and :class:`CholeskyDiffusion`'s ``(B, D, D)`` is square by
        construction -- and overridden by :class:`RectangularDiffusion`, which is the whole
        point of that class.

        Declared here rather than left implicit because ``M`` and ``D`` are **different
        numbers** in general (``core.protocols`` Convention 1: ``"general"`` noise is
        ``(B, D, M)`` with ``M == system.noise_dim``), and the Brownian path a caller
        allocates must be sized ``(B, M)``.  Reading ``state_dim`` where ``M`` was meant
        does not raise -- it silently drives a ``D x M`` diffusion with the wrong number of
        channels, which torchsde catches only if ``bm`` is passed explicitly.
        """
        return self.state_dim

    @property
    def collapse_floor(self) -> float:
        """``sqrt(min(D, M)) * g_min`` -- the infimum of :meth:`magnitude` (§4 F2).

        The one place this number is computed.  Every caller must read it from here rather
        than writing ``sqrt(D) * g_min`` inline: only the ``diag_slots`` entries carry the
        ``g_min + softplus(.)`` guard and there are ``min(D, M)`` of them, so the inline form
        over-states the floor whenever ``M < D`` -- which makes a collapse detector compare
        against a value the head cannot reach and therefore never fire.  ``sde/train.py``
        computed it inline until 2026-07-29; :meth:`magnitude` has the measured table.

        An **infimum**, not a minimum: see :meth:`magnitude` for why an ``== floor`` check
        never fires and a ``>= floor`` one can miss by one ULP.
        """
        return math.sqrt(min(self.state_dim, self.noise_dim)) * self.g_min

    def forward(self, t: Tensor, z: Tensor) -> Tensor:
        """``g_phi(t, z)``.  ``t`` ignored (autonomous testbeds; see :class:`MLPField`)."""
        del t
        h: Tensor = self.trunk(z)
        raw: Tensor = self.head(h)
        return self.assemble(raw)

    def set_baseline_(self, g: Tensor | float) -> None:
        """Set the final bias so that ``g_phi == g`` everywhere while the head weight is 0.

        This is the hook §4 F3 asks for: initialise ``g_phi`` from the realised quadratic
        variation of the training paths rather than from a guessed constant, via
        ``head.set_baseline_(quadratic_variation_init(paths, dt))``.

        ``g`` may be a scalar or a vector matching :attr:`diag_slots`.  It must exceed
        ``g_min`` elementwise, since the head can only realise ``g_min + softplus(.)``.
        """
        slots = self.diag_slots
        bias = self.head.bias
        g_t = torch.as_tensor(g, dtype=bias.dtype, device=bias.device).reshape(-1)
        if (g_t <= self.g_min).any():
            raise ValueError(f"baseline g must exceed g_min={self.g_min} elementwise, got {g!r}")
        raw = _inv_softplus(g_t - self.g_min)
        with torch.no_grad():
            bias.zero_()
            bias[slots] = raw.expand(slots.numel())

    def magnitude(self, z: Tensor) -> Tensor:
        r"""``||g_phi(z)||_F`` per sample -- the §4 F2 variance-collapse diagnostic.

        Log ``magnitude(z).mean()`` every epoch.  Monotone decay toward the floor (not
        toward zero) is variance collapse.

        **The floor is ``sqrt(min(D, M)) * g_min``, not ``sqrt(D) * g_min``.**  Only the
        ``diag_slots`` entries carry the ``g_min + softplus(.)`` guard, and there are
        ``min(D, M)`` of them -- ``D`` for the three square heads, but
        :class:`RectangularDiffusion` at ``M < D`` has fewer.  Measured, every off-diagonal
        raw slot driven to exactly ``0`` and every diagonal slot to ``-60`` (float64)::

            (D, M) = (1, 4)  1.000000e-03   = sqrt(1)*g_min   (both formulas agree)
            (D, M) = (2, 4)  1.414214e-03   = sqrt(2)*g_min   (both formulas agree)
            (D, M) = (4, 2)  1.414214e-03   NOT sqrt(4)*g_min = 2.000e-03
            (D, M) = (3, 1)  1.000000e-03   NOT sqrt(3)*g_min = 1.732e-03
            (D, M) = (2, 1)  1.000000e-03   NOT sqrt(2)*g_min = 1.414e-03
            DiagonalDiffusion / CholeskyDiffusion, D = 3:  1.732051e-03 = sqrt(3)*g_min

        Every shape the registered grid uses has ``M >= D``, where the two formulas coincide,
        which is why the wrong one survived; ``M < D`` is where it bites.

        **It is an infimum in exact arithmetic and *not* a lower bound in floating point.**
        ``g_min + softplus(raw) > g_min`` strictly for every finite ``raw``, so the floor is
        approached and never attained -- but the excess underflows first.  Measured at
        ``(D, M) = (4, 2)``, ``g_min = 1e-3``, float64::

            raw = -60   ||g||_F = 0.001414213562373095   < sqrt(2)*g_min = 0.0014142135623730952
            raw = -40   ||g||_F = 0.0014142135623731011  >
            raw = -20   ||g||_F = 0.0014142164772844993  >

        At ``raw = -60`` the computed norm is **one ULP below** the computed floor, because
        ``sqrt(2e-6)`` and ``math.sqrt(2) * 1e-3`` are different roundings of the same real
        number.  A collapse check written ``magnitude >= sqrt(min(D, M)) * g_min`` therefore
        fails by one ULP on a fully collapsed head, and one written ``== floor`` never fires
        at all.  Compare with a relative tolerance.
        """
        t = torch.zeros((), dtype=z.dtype, device=z.device)
        g = self.forward(t, z)
        return g.flatten(start_dim=1).norm(dim=-1)


class ScalarDiffusion(DiffusionHead):
    """Isotropic diagonal noise: one learned scalar ``s(z)``, ``g = s(z) I``.

    Output ``(B, D)`` with every column equal.  The cheapest non-trivial parameterisation
    and the right null model for the F8 comparison.

    **Convention note.**  This is *not* torchsde's ``noise_type="scalar"``.  torchsde's
    "scalar" means a single Brownian motion driving all components; this head means ``D``
    **independent** Brownian motions with a common coefficient, i.e. ``noise_type =
    "diagonal"``.  The two have different laws (the former is perfectly rank-1 correlated),
    so mislabelling it would change the model, not just the bookkeeping.
    """

    noise_type: NoiseType = "diagonal"

    @property
    def n_out(self) -> int:
        return 1

    @property
    def diag_slots(self) -> Tensor:
        return torch.zeros(1, dtype=torch.long)

    def assemble(self, raw: Tensor) -> Tensor:
        s = self.g_min + F.softplus(raw)  # (B, 1)
        return s.expand(-1, self.state_dim)


class DiagonalDiffusion(DiffusionHead):
    """Diagonal state-dependent noise: ``g = diag(g_1(z), ..., g_D(z))``, output ``(B, D)``.

    The default (``noise_type="diagonal"``): ``D`` independent Brownian motions, no
    cross-component correlation.  Milstein's method needs no Levy areas here, since
    diagonal noise is trivially commutative.

    **Blind spot to test, not to assume (§5 Tier 2).**  If the truth has correlated or
    non-diagonal noise, a diagonal head cannot represent it and will compensate by
    inflating the marginal variances -- a failure that pathwise and marginal metrics are
    almost blind to.  Use :class:`CholeskyDiffusion` on Tier 2.
    """

    noise_type: NoiseType = "diagonal"

    @property
    def n_out(self) -> int:
        return self.state_dim

    @property
    def diag_slots(self) -> Tensor:
        return torch.arange(self.state_dim, dtype=torch.long)

    def assemble(self, raw: Tensor) -> Tensor:
        return self.g_min + F.softplus(raw)


class CholeskyDiffusion(DiffusionHead):
    """Full state-dependent noise via a lower-triangular factor; output ``(B, D, D)``.

    Parameterises ``g(z) = L(z)`` lower triangular with ``L_ii = g_min + softplus(.) > 0``
    and unconstrained off-diagonals, so the covariance rate ``g g^T = L L^T`` is symmetric
    positive definite by construction -- no projection, no eigenvalue clipping, and every
    intermediate iterate is a valid diffusion.  Use with ``noise_type="general"``.

    ``D(D+1)/2`` outputs, laid out in ``torch.tril_indices`` order (row-major over the
    lower triangle).  Off-diagonals start at zero, so ``g(z) = g0 * I`` at initialisation:
    the head begins isotropic and learns correlation, rather than starting from an
    arbitrary correlated state.

    **Numerical note.**  ``L`` is *a* factor, not *the* factor: ``L`` and ``L Q`` for any
    orthogonal ``Q`` give the same law.  Only ``g g^T`` is identifiable from data, so a
    recovery metric must compare covariances, never the factors entrywise.
    """

    noise_type: NoiseType = "general"

    @property
    def n_out(self) -> int:
        return self.state_dim * (self.state_dim + 1) // 2

    @property
    def diag_slots(self) -> Tensor:
        rows, cols = torch.tril_indices(self.state_dim, self.state_dim)
        return torch.nonzero(rows == cols, as_tuple=False).flatten()

    def assemble(self, raw: Tensor) -> Tensor:
        d = self.state_dim
        rows, cols = torch.tril_indices(d, d, device=raw.device)
        diag = rows == cols
        vals = torch.where(diag, self.g_min + F.softplus(raw), raw)
        out = raw.new_zeros(raw.shape[0], d, d)
        out[:, rows, cols] = vals
        return out


class RectangularDiffusion(DiffusionHead):
    r"""Rectangular general noise: ``g(z)`` is ``D x M`` with ``M != D`` allowed; ``(B, D, M)``.

    **Why this head has to exist (§5 Tier 3).**  The other three heads all hard-wire
    ``M = D``.  That is a limitation of the *parameterisation*, not of the modelling
    problem: the Chemical Langevin Equation of Tier 3 is

        ``dX = S h(X) dt + Omega^{-1/2} S diag(sqrt(h(X))) dW`` ,   ``W in R^R`` ,

    whose diffusion factor is genuinely ``D x R`` with ``R`` the number of **reaction
    channels** -- one driving Brownian motion per reaction, which has no reason to equal the
    number of species.  Schlogl is ``D = 1, R = 4``; the Brusselator is ``D = 2, R = 4``.
    A learned model of either needs ``M = R`` for
    ``mpinde.sde.train.train``'s ``net.noise_dim == system.noise_dim`` check to pass at all,
    and that check is not bureaucracy: model and reference are driven by the *same* Brownian
    path under CRN (§4 F6, §9), so a mismatched channel count is not a reshape, it is a
    different process.

    **Do not "fix" Tier 3 by declaring the system diagonal instead.**  Collapsing
    ``S diag(sqrt h)`` into ``D`` independent per-species channels changes ``g g^T``, and
    ``g g^T`` is exactly the object the drift--diffusion coupling of §3 constrains.  The
    rectangular shape *is* the structure the tier exists to test.

    **torchsde contract, checked against torchsde 0.2.6.**  ``sdeint``'s ``check_contract``
    requires ``g`` to be ``(batch, state_channels, noise_channels)`` for every
    ``noise_type`` other than ``"diagonal"``, and constrains ``noise_channels`` only to
    agree with ``bm.shape[1]``; ``M != D`` is fully supported.  The real restriction is on
    the *solver*: for ``sde_type="ito"``, ``euler`` is the only method in torchsde 0.2.6
    accepting ``noise_type="general"`` (``milstein`` and ``srk`` list only
    ``additive``/``diagonal``/``scalar``, because strong order 1 needs commuting diffusion
    columns or Levy areas -- §4 F5).  ``SDEConfig.solver`` already defaults to ``"euler"``.

    Parameterisation: ``D * M`` raw outputs read row-major into ``(D, M)``.  Entries are
    **unconstrained in sign** -- the CLE truth has the signs of ``S``, so a positivity
    constraint here would be wrong physics -- except the ``min(D, M)`` entries on the main
    diagonal, which carry the usual ``g_min + softplus(.)`` floor.  All other slots are
    zero-initialised, so at initialisation ``g = [g0 I_D | 0]`` and ``g g^T = g0^2 I_D``
    when ``M >= D``: the head starts isotropic, exactly as the other three do, and
    :meth:`DiffusionHead.set_baseline_` (hence §4 F3 quadratic-variation initialisation)
    works unchanged.

    **What the floor guarantees here, stated exactly.**  Less than in any other head.  It
    bounds ``||g||_F >= sqrt(min(D, M)) * g_min > 0``, which is what makes the §4 F2
    collapse diagnostic have a known floor rather than a limit of zero.  It bounds
    **neither** ``lambda_min(g g^T)`` **nor** ``det(g g^T)``: the off-diagonals are free, and
    for ``M < D`` the covariance rate has rank at most ``M`` and is *necessarily* singular,
    so uniform ellipticity is not merely unproven, it is false.  A run using ``M < D`` must
    not pair this head with a loss that needs a non-degenerate transition density (the §4 F1
    Euler--Maruyama pseudo-likelihood inverts ``g g^T``).  ``M >= D`` is the intended regime
    and is what Tier 3 needs.

    ``set_baseline_`` takes a scalar for any ``M``, or a ``D``-vector when ``M >= D``.  With
    ``M < D`` there are only ``M`` diagonal slots for ``D`` components, so a ``D``-vector
    baseline has nowhere to go and ``set_baseline_`` raises on the shape -- pass the RMS
    scalar instead, as :meth:`~mpinde.sde.model.MPINeuralSDE.init_diffusion_from_qv` already
    does for the isotropic head.

    **Identifiability note.**  Only ``g g^T`` is identifiable: ``g Q`` for any ``M x M``
    orthogonal ``Q`` gives the same law, and when ``M > D`` the gauge group is large.  A
    recovery metric must compare covariances, never factors -- the same warning as
    :class:`CholeskyDiffusion`, but with more room to be wrong.

    Args:
        noise_dim: ``M``.  Required, with no default, deliberately: a rectangular head whose
            ``M`` silently defaulted to ``D`` is :class:`CholeskyDiffusion` without the
            triangular structure, which is a worse model chosen by accident.
    """

    noise_type: NoiseType = "general"

    def __init__(
        self,
        state_dim: int,
        hidden: int = 64,
        layers: int = 3,
        *,
        noise_dim: int,
        g_min: float = 1e-3,
        g0: float = 0.1,
    ) -> None:
        if noise_dim < 1:
            raise ValueError(f"noise_dim (M) must be >= 1, got {noise_dim}")
        # Set before super().__init__(): the base constructor sizes its final Linear from
        # self.n_out, which reads this.  Plain ints bypass nn.Module's parameter/buffer
        # bookkeeping, so assigning before nn.Module.__init__ is safe.
        self._noise_dim = int(noise_dim)
        super().__init__(state_dim, hidden, layers, g_min=g_min, g0=g0)

    @property
    def noise_dim(self) -> int:
        """``M``, the number of driving Brownian channels; independent of ``D``."""
        return self._noise_dim

    @property
    def n_out(self) -> int:
        return self.state_dim * self._noise_dim

    @property
    def diag_slots(self) -> Tensor:
        """Flat indices of ``(i, i)`` for ``i < min(D, M)`` in the row-major ``(D, M)`` layout."""
        k = min(self.state_dim, self._noise_dim)
        return torch.arange(k, dtype=torch.long) * (self._noise_dim + 1)

    def assemble(self, raw: Tensor) -> Tensor:
        d, m = self.state_dim, self._noise_dim
        mask = raw.new_zeros(self.n_out, dtype=torch.bool)
        mask[self.diag_slots.to(raw.device)] = True
        vals = torch.where(mask, self.g_min + F.softplus(raw), raw)
        return vals.reshape(-1, d, m)


DIFFUSION_HEAD_CLASSES: dict[DiffusionHeadName, type[DiffusionHead]] = {
    "scalar": ScalarDiffusion,
    "diagonal": DiagonalDiffusion,
    "cholesky": CholeskyDiffusion,
    "rectangular": RectangularDiffusion,
}
# ``"rectangular"`` became config-selectable on 2026-07-29.  It is the one entry whose class
# takes an argument -- ``noise_dim`` -- that the other three neither take nor tolerate, so
# ``MPINeuralSDE.__init__`` branches on the *name* before it ever indexes this dict and this
# dict is what ``from_config`` reads ``noise_type`` off.  The four steps, all now closed:
#   1. ``core/protocols.py``: ``"rectangular"`` in ``DiffusionHeadName``/``DIFFUSION_HEADS``;
#   2. ``core/config.py``: ``SDEConfig.g_noise_dim: int | None``, required by this head and
#      rejected by the other three, validated in ``__post_init__``;
#   3. ``sde/model.py``: forwarded into the head, and ``MPINeuralSDE.noise_dim`` overridden
#      to return ``self.diff_head.noise_dim``;
#   4. this dict.
# Step 3 is the one a "just swap the head" fix omits, and omitting it reproduces the *same*
# error message as the unfixed bug: measured before it existed, a hot-swapped noise_dim=4
# head on a D=1 model gave model.noise_dim=1 / head.noise_dim=4 / g shape (B, 1, 4), and
# ``sde.train``'s check still raised on ``1 != 4``.  Until step 2 landed, §5 Tier 3 (then
# ``schlogl_cle``, ``D = 1``, ``R = 4``) was unrunnable from a config at **every** physics
# anchor, not merely at ``drift_diffusion`` -- measured 2026-07-29, all 30 of its grid cells
# raising that 1 != 4 while ``Cell.impl()`` called them IMPLEMENTED.  Tier 3 is the
# Brusselator (``D = 2``, ``R = 4``) since ``DECISIONS.md`` D16; ``M != D`` is what the CLE
# needs either way, since it is one Brownian channel per *reaction*.
# ``M`` is carried by the config rather than derived from the system inside ``from_config``
# on purpose: the config hash is the ledger row (§8.1), and a head derived at build time is
# a head the recorded config does not describe.


# ---------------------------------------------------------------------------
# Quadratic-variation initialisation (§4 F3)
# ---------------------------------------------------------------------------


def quadratic_variation_init(paths: Tensor, dt: float) -> Tensor:
    """Realised-quadratic-variation estimate of the diffusion magnitude, per component.

    For ``dz = f dt + g dW`` the realised quadratic variation over ``[0, T]`` converges in
    probability to the integrated covariance rate,

        sum_k (z_{k+1} - z_k)^2  ->  int_0^T (g g^T)_ii dt      as  dt -> 0,

    so an estimator of the (RMS, over the visited states) diagonal magnitude is

        ghat_i = sqrt( mean_k (Delta z_{k,i})^2 / dt ).

    This is the §4 F3 initialiser: feed it to
    :meth:`DiffusionHead.set_baseline_` so ``g_phi`` starts at the data's own noise scale
    instead of a guessed constant, which removes one of the two failure directions of the
    drift/diffusion identifiability trade-off.

    **Discretisation-bias note -- read before reporting this as a sigma estimate.**
    At finite ``dt`` the increment is ``Delta z = f dt + g Delta W + O(dt^{3/2})``, so

        E[(Delta z_i)^2] = (g g^T)_ii dt + f_i^2 dt^2 + O(dt^3),

    and the estimator is biased **upward** by a relative ``f_i^2 dt / (g g^T)_ii``, i.e.
    O(dt).  It is an *initialiser*, not an estimator of the truth: at a ``dt`` where the
    drift displacement is comparable to the noise displacement the bias is order one.  The
    Monte-Carlo error is a separate, additive ``sqrt(2 / n_increments)`` relative term.

    For multiplicative noise this returns the RMS of ``g`` over the states the paths
    actually visited, which is the right thing to *initialise* a constant baseline with and
    the wrong thing to compare against a pointwise ``g(z)``.

    Args:
        paths: ``(T, B, D)`` observed trajectories, on the ``dt`` grid (Convention 1).
        dt: the sampling interval of ``paths``, i.e. ``CoreConfig.dt_obs`` -- **not** the
            internal solver step.  Passing the solver step to data sampled more coarsely
            inflates the estimate by exactly the ratio.

    Returns:
        ``(D,)`` non-negative tensor of per-component diffusion magnitudes.
    """
    if paths.ndim != 3:
        raise ValueError(f"paths must be (T, B, D); got shape {tuple(paths.shape)}")
    if paths.shape[0] < 2:
        raise ValueError(f"need >= 2 time points to form an increment, got {paths.shape[0]}")
    if not dt > 0:
        raise ValueError(f"dt must be > 0, got {dt}")
    dz = paths[1:] - paths[:-1]
    return torch.sqrt((dz * dz).mean(dim=(0, 1)) / dt)
