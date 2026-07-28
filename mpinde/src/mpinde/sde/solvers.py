"""torchsde wrappers: solver choice, Itô/Stratonovich safety, and gradient-path choice.

Paper section: §4 F5 (convergence order -- *"establish the empirical strong/weak order
before trusting anything downstream"*) and §4 F6 (*"gradient variance, not bias, kills
Neural SDE training"*).  The measured orders live in ``tests/test_solver_order.py``.

===============================================================================
NO ``dopri5``.  (§4 F5, first sentence.)
===============================================================================

``dopri5`` and its family are *ODE* solvers.  Applying an adaptive Runge-Kutta scheme to an
SDE is not merely inaccurate: the local error estimate it adapts on is meaningless for a
path of unbounded variation, and its Richardson-style embedding assumes a Taylor expansion
in ``h`` that a Brownian path does not admit (the leading term is ``h^{1/2}``).  Passing an
ODE method name here raises; the check is explicit rather than left to torchsde's generic
"unknown method" error, because this is a correctness rule of the paper, not a typo.

===============================================================================
SOLVER TABLE -- ITO vs STRATONOVICH.  Read before choosing.
===============================================================================

Reproduced from ``torchsde``'s own class attributes (and re-derived from them at import
time by :func:`solver_class`, so this table cannot silently rot against the installed
version).  ``strong`` is the strong order **on the noise structures listed**; where
torchsde declares no strong order, the classical value for the scheme is given in
parentheses and is *measured*, not assumed, in ``tests/test_solver_order.py``.

    method                   calculus        strong   weak   noise types
    ---------------------------------------------------------------------------------
    euler   (Euler-Maruyama) Ito             (0.5)    1.0    all four
    milstein                 Ito *and* Strat 1.0      1.0    additive, diagonal, scalar
    srk     (Rossler SRK)    Ito             1.5      1.5    additive, diagonal, scalar
                                                            (needs a Levy area:
                                                            space-time / davie / foster)
    midpoint                 Stratonovich    (1.0)    1.0    all four
    heun                     Stratonovich    (1.0)    1.0    all four
    euler_heun               Stratonovich    (0.5)    1.0    all four
    reversible_heun          Stratonovich    (1.0)    1.0    all four
    log_ode  (log-ODE midpt) Stratonovich    (1.0)    1.0    all four (needs davie or
                                                            foster; space-time is NOT
                                                            enough -- measured)
    adjoint_reversible_heun  Stratonovich    --       --     adjoint partner only; NOT a
                                                            forward method (see below)

===============================================================================
THE METHOD-NAME TRAP.  ``dir(torchsde.settings.METHODS)`` IS NOT THE DISPATCH SET.
===============================================================================

``torchsde.settings.METHODS`` is a plain class whose *attribute names* and *attribute
values* differ for one entry::

    METHODS.log_ode_midpoint == 'log_ode'          # every other entry is name == value

``torchsde._core.methods.select`` dispatches on the **value**.  So a validator built from
``dir(METHODS)`` -- as this module's did until it was measured -- advertises the string
``'log_ode_midpoint'``, which torchsde then rejects at integrate time for both ``sde_type``
values and all four Lévy settings::

    ValueError: Method 'log_ode_midpoint' does not match any known method.

while hiding the string that actually runs (``'log_ode'``).  A validator that accepts a
method the solver rejects is worse than no validator, so :data:`SDE_METHODS` is now built
from ``METHODS.all()`` -- torchsde's own list of dispatchable *values*, the same object
``sdeint``'s contract check uses -- with the adjoint-only entries removed
(:data:`ADJOINT_ONLY_METHODS`).  Measured on torchsde 0.2.6, every remaining name
integrates under at least one ``(sde_type, levy_area_approximation)`` pairing, and every
rejection left is one this module raises itself with a reason.

**Why the mismatch is a silent bug, not a preference.**  A Stratonovich solver applied to a
system declared ``sde_type="ito"`` does not sample the requested law; it samples the law of
the SDE whose Itô drift is

    f_Ito(t,z)_i = f_Strat(t,z)_i + 1/2 sum_{j,k} g_kj(t,z) d g_ij(t,z)/d z_k

(``core.protocols`` Convention 2).  Nothing crashes, no metric flags it, and the resulting
drift is wrong by an ``O(g dg)`` term.  For **additive** noise the correction vanishes and
the two conventions coincide -- which is why an additive-noise testbed is the only place a
"drift identified exactly" claim is safe.  :meth:`SDESolver.integrate` therefore compares
``solver_class(...).sde_type`` against ``system.sde_type`` on every call and refuses the
mismatch.

**Milstein's commutativity caveat (§4 F5).**  ``milstein`` attains strong order 1 only for
noise whose diffusion columns commute (``sum_k g_ki d g_lj/d z_k`` symmetric in ``i, j``);
diagonal and scalar noise are automatically commutative, general noise is not, and torchsde
consequently refuses ``noise_type="general"`` for milstein rather than quietly degrading.
§5 Tier 2 (``sigma(x) = [[0.7, x1], [0, 0.5]]``) is exactly the non-commutative case, so it
must use ``euler`` / ``heun`` / ``midpoint``, not ``milstein`` or ``srk``.

===============================================================================
GRADIENTS (§4 F6): bias is not the problem, variance is.
===============================================================================

Three routes, all exposed:

* ``gradient="backprop"`` -- differentiate through the solver's unrolled tape.  Lowest
  gradient variance, memory ``O(steps)``.  The default.
* ``gradient="adjoint"`` -- ``torchsde.sdeint_adjoint``, the stochastic adjoint of Li et al.
  (AISTATS 2020).  Memory ``O(1)``, but the backward pass re-simulates the path from a
  ``BrownianInterval``, so the reconstruction error of the forward path *adds variance* to
  the gradient.  It is not biased; it is noisier, and §4 F6's claim is that this is what
  actually kills training.
* ``gradient="adjoint"`` with ``method="reversible_heun"`` and
  ``adjoint_method="adjoint_reversible_heun"`` -- algebraically reversible, so the backward
  pass reconstructs the forward path *exactly* rather than re-solving it, giving adjoint
  memory at near-backprop gradient noise.  Stratonovich only.

Which of the three to use is an empirical question about gradient variance, answered by
:func:`gradient_snr` -- not by an argument about which is "more accurate".
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torchsde
from torch import Tensor, nn
from torchsde._core import methods as _torchsde_methods

from mpinde.core.protocols import DynamicalSystem

__all__ = [
    "ADJOINT_ONLY_METHODS",
    "ODE_ONLY_METHODS",
    "SDE_METHODS",
    "GradientSNR",
    "SDESolver",
    "gradient_snr",
    "solver_class",
]

GradientMode = Literal["backprop", "adjoint"]

#: Method strings ``torchsde`` dispatches on but which are only valid as an *adjoint*
#: method.  ``AdjointReversibleHeun.__init__`` raises ``"... can only be used for
#: adjoint_method."`` unless it is handed an ``AdjointSDE``, so it is not a forward scheme
#: and must not appear in :data:`SDE_METHODS`.  Derived from torchsde's own naming rather
#: than hardcoded, so a future adjoint-only partner is excluded automatically.
ADJOINT_ONLY_METHODS: tuple[str, ...] = tuple(
    m for m in torchsde.settings.METHODS.all() if m.startswith("adjoint_")
)

#: Every method string ``torchsde`` will actually *run* as a forward scheme.
#:
#: ``METHODS.all()`` returns the attribute **values**, which is what
#: ``torchsde._core.methods.select`` dispatches on and what ``sdeint``'s contract check
#: validates against; ``dir(METHODS)`` returns the attribute *names*, which differ for
#: ``log_ode_midpoint = 'log_ode'`` and would advertise a string no solver accepts (module
#: docstring, "the method-name trap").  Reading torchsde's own list means a version bump
#: that adds or removes a scheme is picked up without editing this file.
SDE_METHODS: tuple[str, ...] = tuple(
    m for m in torchsde.settings.METHODS.all() if m not in ADJOINT_ONLY_METHODS
)

#: ODE method names that are commonly (and wrongly) reached for here.  §4 F5 forbids them;
#: the list exists only so the error message says *why* instead of "unknown method".
ODE_ONLY_METHODS: tuple[str, ...] = (
    "dopri5",
    "dopri8",
    "bosh3",
    "fehlberg2",
    "adaptive_heun",
    "rk4",
    "tsit5",
    "explicit_adams",
    "implicit_adams",
)


def solver_class(method: str, sde_type: str) -> type[Any]:
    """The ``torchsde`` solver class for ``(method, sde_type)``, or a loud error.

    The class carries ``sde_type``, ``noise_types``, ``levy_area_approximations`` and the
    declared strong/weak orders, so every compatibility check in this module is derived
    from the installed torchsde rather than from a hand-copied table that can drift.

    Raises on the three ways to name a method torchsde will not run as a forward scheme:
    an ODE method (§4 F5), an adjoint-only partner, and an attribute *name* of
    ``METHODS`` that is not its dispatch *value* (module docstring, "the method-name
    trap") -- the last of which is answered with the value that does work.
    """
    if method in ODE_ONLY_METHODS:
        raise ValueError(
            f"{method!r} is an ODE solver and is forbidden for SDEs (brief §4 F5): its "
            "adaptive step control estimates a local error via a Taylor expansion in h, "
            "which a Brownian path (leading term h^0.5) does not admit. Use one of "
            f"{SDE_METHODS}."
        )
    if method in ADJOINT_ONLY_METHODS:
        raise ValueError(
            f"{method!r} is an adjoint-only partner: torchsde's solver refuses any sde "
            "that is not an AdjointSDE, so it cannot integrate a forward pass. Pass it as "
            "SDESolver(method='reversible_heun', gradient='adjoint', "
            f"adjoint_method={method!r}) instead."
        )
    if method not in SDE_METHODS:
        alias = getattr(torchsde.settings.METHODS, method, None)
        hint = (
            f" Did you mean {alias!r}? torchsde's METHODS.{method} has the *value* "
            f"{alias!r}, and it dispatches on the value, not on the attribute name."
            if isinstance(alias, str) and alias in SDE_METHODS
            else ""
        )
        raise ValueError(
            f"unknown SDE method {method!r}; torchsde runs {SDE_METHODS}.{hint}"
        )
    cls: type[Any] = _torchsde_methods.select(method, sde_type)
    return cls


@dataclass(frozen=True)
class SDESolver:
    """Frozen, hashable configuration of one integration scheme; a ``core.protocols.Solver``.

    ``integrate(system, z0, ts) -> (T, B, D)`` with ``z0: (B, D)``, ``ts: (T,)``, and
    ``out[0] == z0`` exactly (``core.protocols`` Convention 1).

    Attributes:
        method: torchsde scheme name.  See the module docstring's table; the Itô /
            Stratonovich column is enforced, not advisory.
        dt: fixed solver step.  This is *not* ``dt_obs``: the observation grid is ``ts``,
            and ``dt`` may be much finer (§4 F3 separates the two, and ``CoreConfig``
            carries both).
        adaptive: adaptive stepping.  Reproducible only through a ``BrownianInterval``, and
            a CRN comparison against a fixed-step run additionally needs
            ``halfway_tree=True`` -- enforced in :meth:`integrate`, see §9 "CRN leakage".
        rtol, atol, dt_min: adaptive-stepping controls; ignored when ``adaptive=False``.
        levy_area_approximation: what to request when *this* object builds the Brownian
            path.  ``srk`` requires ``"space-time"`` or better and ``log_ode`` requires
            ``"davie"``/``"foster"`` specifically (measured: ``"space-time"`` is rejected);
            everything else works with ``"none"`` and should use it, because Lévy areas
            cost memory.  :meth:`_check_bm` reads the requirement off the solver class, so
            the pairing is checked rather than assumed.
        gradient: ``"backprop"`` or ``"adjoint"`` -- see the module docstring §4 F6.
        adjoint_method: scheme for the reverse pass; defaults to ``method``.  Pairing
            ``method="reversible_heun"`` with anything other than
            ``"adjoint_reversible_heun"`` throws away the exact path reconstruction that
            was the only reason to pick reversible Heun, so it is rejected.
    """

    method: str = "euler"
    dt: float = 1e-2
    adaptive: bool = False
    rtol: float = 1e-4
    atol: float = 1e-5
    dt_min: float = 1e-5
    levy_area_approximation: str = "none"
    gradient: GradientMode = "backprop"
    adjoint_method: str | None = None

    def __post_init__(self) -> None:
        if self.dt <= 0:
            raise ValueError(f"dt must be > 0, got {self.dt}")
        if self.gradient not in ("backprop", "adjoint"):
            raise ValueError(f"gradient must be 'backprop' or 'adjoint', got {self.gradient!r}")
        if self.method in ODE_ONLY_METHODS or self.method not in SDE_METHODS:
            # Re-uses solver_class's message; sde_type is unknown here, so probe with the
            # repo default -- the two failure modes above are independent of it.
            solver_class(self.method, "ito")
        if self.adjoint_method is not None and self.adjoint_method not in (
            *SDE_METHODS,
            *ADJOINT_ONLY_METHODS,
        ):
            # Unvalidated until Wave 0.5: an adjoint_method torchsde cannot dispatch used
            # to survive construction and fail only on the backward pass, i.e. after the
            # forward rollout had already been paid for.
            raise ValueError(
                f"unknown adjoint_method {self.adjoint_method!r}; torchsde dispatches "
                f"{(*SDE_METHODS, *ADJOINT_ONLY_METHODS)}"
            )
        if (
            self.method == "reversible_heun"
            and self.gradient == "adjoint"
            and self.adjoint_method != "adjoint_reversible_heun"
        ):
            raise ValueError(
                "method='reversible_heun' with gradient='adjoint' requires "
                "adjoint_method='adjoint_reversible_heun'. Any other adjoint re-solves the "
                "forward path instead of reconstructing it exactly, which discards the "
                "gradient-variance advantage that is the whole point of reversible Heun "
                "(§4 F6)."
            )

    @property
    def name(self) -> str:
        """Ledger-friendly identity, e.g. ``euler/backprop/dt=0.01``  (§8.1)."""
        step = "adaptive" if self.adaptive else f"dt={self.dt:g}"
        return f"{self.method}/{self.gradient}/{step}"

    # -- introspection ----------------------------------------------------
    def strong_order(self, sde_type: str = "ito") -> float | None:
        """Declared strong order, or ``None`` where torchsde declares none.

        ``None`` is not "unknown to science" -- it is "torchsde does not assert it", which
        is precisely why §4 F5 requires the order to be *measured*.
        """
        order = getattr(solver_class(self.method, sde_type), "strong_order", None)
        return float(order) if isinstance(order, (int, float)) else None

    def weak_order(self, sde_type: str = "ito") -> float | None:
        """Declared weak order, or ``None``.  See :meth:`strong_order`."""
        order = getattr(solver_class(self.method, sde_type), "weak_order", None)
        return float(order) if isinstance(order, (int, float)) else None

    # -- integration ------------------------------------------------------
    def integrate(
        self,
        system: DynamicalSystem,
        z0: Tensor,
        ts: Tensor,
        *,
        generator: torch.Generator | None = None,
        bm: Any | None = None,
    ) -> Tensor:
        """Integrate ``system`` from ``z0`` over ``ts``; returns ``(T, B, D)``.

        Exactly one noise source may be supplied.  ``bm`` is the CRN form: hand the *same*
        ``BrownianInterval`` to two models and their difference is a paired estimate (§4
        F6, §9).  ``generator`` seeds a fresh interval, reproducible but not shared.
        Supplying **neither** falls back to torchsde's internal path, which is reproducible
        within a process seeded by :func:`~mpinde.core.seeding.seed_everything` but has no
        addressable identity -- do not back a pathwise metric with it.
        """
        if generator is not None and bm is not None:
            raise ValueError(
                "pass either `generator` or `bm`, never both: with both supplied it is not "
                "recoverable from the call site which one drove the run (protocols.Solver)."
            )
        if ts.ndim != 1 or ts.numel() < 2:
            raise ValueError(f"ts must be 1-D with >= 2 points, got shape {tuple(ts.shape)}")
        if not bool(torch.all(ts[1:] > ts[:-1])):
            raise ValueError("ts must be strictly increasing")
        if z0.ndim != 2:
            raise ValueError(f"z0 must be (B, D); got shape {tuple(z0.shape)} (Convention 1)")

        cls = self._check_compatible(system)

        if bm is None:
            bm = self._build_bm(system, z0, ts, generator)
        self._check_bm(bm, cls, ts)

        integrator = torchsde.sdeint_adjoint if self.gradient == "adjoint" else torchsde.sdeint
        kwargs: dict[str, Any] = {}
        if self.gradient == "adjoint":
            kwargs["adjoint_method"] = self.adjoint_method or self.method
            kwargs["adjoint_adaptive"] = self.adaptive
            if isinstance(system, nn.Module) and not list(system.parameters()):
                raise ValueError(
                    f"gradient='adjoint' on {type(system).__name__}, which has no "
                    "parameters; the stochastic adjoint exists to get dL/dtheta in O(1) "
                    "memory, so there is nothing for it to do. Use gradient='backprop'."
                )
        out: Tensor = integrator(
            system,
            z0,
            ts,
            bm=bm,
            method=self.method,
            dt=self.dt,
            adaptive=self.adaptive,
            rtol=self.rtol,
            atol=self.atol,
            dt_min=self.dt_min,
            **kwargs,
        )
        return out

    # -- validation helpers ----------------------------------------------
    def _check_compatible(self, system: DynamicalSystem) -> type[Any]:
        """Reject the two silent-corruption pairings: wrong calculus, wrong noise type."""
        cls = solver_class(self.method, system.sde_type)
        if cls.sde_type != system.sde_type:
            raise ValueError(
                f"solver {self.method!r} is a {cls.sde_type} scheme but "
                f"{type(system).__name__} declares sde_type={system.sde_type!r}. This is a "
                "convention error, not a solver choice: the sampled law differs from the "
                "requested one by the Ito-Stratonovich drift correction "
                "1/2 sum_jk g_kj dg_ij/dz_k (core.protocols Convention 2), which no metric "
                "in this repo would flag."
            )
        if system.noise_type not in cls.noise_types:
            raise ValueError(
                f"solver {self.method!r} supports noise_types {tuple(cls.noise_types)} but "
                f"{type(system).__name__} declares {system.noise_type!r}. For milstein/srk "
                "this is the commutativity requirement of §4 F5, not an implementation "
                "gap: strong order 1 needs commuting diffusion columns or Levy areas."
            )
        return cls

    def _build_bm(
        self,
        system: DynamicalSystem,
        z0: Tensor,
        ts: Tensor,
        generator: torch.Generator | None,
    ) -> torchsde.BaseBrownian:
        """A ``BrownianInterval`` sized ``(B, M)``; entropy drawn from ``generator``.

        ``M = system.noise_dim``, *not* ``state_dim``: for ``general`` noise with a
        non-square ``g`` the driving BM has fewer (or more) channels than the state.
        """
        entropy = (
            None
            if generator is None
            else int(torch.randint(0, 2**31 - 1, (1,), generator=generator).item())
        )
        return torchsde.BrownianInterval(
            t0=float(ts[0]),
            t1=float(ts[-1]),
            size=(z0.shape[0], system.noise_dim),
            dtype=z0.dtype,
            device=z0.device,
            entropy=entropy,
            dt=None if self.adaptive else self.dt,
            levy_area_approximation=self.levy_area_approximation,
        )

    def _check_bm(self, bm: Any, cls: type[Any], ts: Tensor) -> None:
        """Lévy-area sufficiency, the span of the path, and the CRN hazard of §9."""
        self._check_bm_span(bm, ts)
        levy = getattr(bm, "levy_area_approximation", "none")
        if levy not in cls.levy_area_approximations:
            # The required set is read off the solver class, never guessed: `srk` accepts
            # 'space-time' but `log_ode` does not (measured on torchsde 0.2.6 -- it needs
            # 'davie' or 'foster'), so a hardcoded suggestion would be wrong half the time.
            wanted = tuple(cls.levy_area_approximations)
            raise ValueError(
                f"solver {self.method!r} needs levy_area_approximation in {wanted}, but "
                f"the Brownian path provides {levy!r}. Set "
                f"BrownianSpec(levy_area_approximation={wanted[0]!r})."
            )
        if self.adaptive and getattr(bm, "_halfway_tree", True) is False:
            raise ValueError(
                "adaptive=True with a BrownianInterval built without halfway_tree=True. "
                "The interval is deterministic given (entropy, query schedule), and an "
                "adaptive solver's schedule depends on the model being integrated -- so "
                "two models handed this same object do NOT see the same path and the CRN "
                "claim of §9 is false. Rebuild with halfway_tree=True (tol > 0)."
            )

    @staticmethod
    def _check_bm_span(bm: Any, ts: Tensor) -> None:
        """Refuse a ``bm`` whose declared span does not cover ``ts``.

        torchsde treats an out-of-span query as a *warning*, not an error: it emits
        ``"Should have tb<=t1 ..."`` and then **clamps** the query to the interval
        (``torchsde/_brownian/brownian_interval.py`` L599-609).  Two consequences, both
        silent:

        * a query straddling ``t1`` returns the increment over the *shorter* interval
          ``[ta, t1]`` while the solver charges it ``tb - ta`` of drift;
        * a query entirely beyond ``t1`` clamps **both** ends, so ``ta == tb`` and the
          returned increment is exactly ``0`` -- the SDE silently degenerates to its ODE
          past the end of the path, with no exception and no non-finite value to catch.

        The second is the reason this raises rather than warns: rolling a model out past
        the horizon its ``bm`` was built for is the natural Wave-1 mistake, and it produces
        a plausible-looking noiseless trajectory.

        The tolerance is one ulp of ``ts``'s own dtype at the endpoint magnitude
        (``finfo(ts.dtype).eps * max(|t0|, |t1|, 1)``) -- the exact size of the float32
        round-trip that makes ``float(linspace(0, 0.8, 9)[-1]) == 0.800000011920929``.  It
        is a representation bound, not a fitted one, and that sub-ulp band is separately
        removed at source by :meth:`mpinde.sde.brownian.BrownianSpec.build`, which widens
        the constructed span to survive the round-trip.
        """
        lo, hi = getattr(bm, "_start", None), getattr(bm, "_end", None)
        if not isinstance(lo, float) or not isinstance(hi, float):
            return  # a path type that does not declare a span (e.g. a tensor-backed one)
        t0, t1 = float(ts[0]), float(ts[-1])
        tol = float(torch.finfo(ts.dtype).eps) * max(abs(lo), abs(hi), 1.0)
        if t0 < lo - tol or t1 > hi + tol:
            raise ValueError(
                f"the Brownian path is defined on [{lo}, {hi}] but ts spans [{t0}, {t1}]. "
                "torchsde does not raise here: it warns once and then clamps the query, so "
                "an increment queried past the end comes back as exactly zero and the "
                "integration silently becomes deterministic. Build the path over the "
                "interval you intend to integrate (BrownianSpec(t0=..., t1=...))."
            )


# ---------------------------------------------------------------------------
# §4 F6 diagnostic
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GradientSNR:
    """Per-step gradient signal-to-noise ratio (§4 F6's mandatory diagnostic).

    Attributes:
        snr: ``||E[g]||_2 / ||sd[g]||_2`` for a **single-sample** stochastic gradient
            ``g``.  The averaged gradient over ``n`` samples has ``snr * sqrt(n)``; scale
            before comparing against a batch size.
        signal_norm: ``||E[g]||_2``, the deterministic part being descended.
        noise_norm: ``||sd[g]||_2``, i.e. ``sqrt(sum_i Var[g_i])`` -- the total per-step
            gradient standard deviation, aggregated over parameters.
        n_samples: number of independent gradient draws behind the estimate.

    ``snr < 1`` means a single step moves the parameters further by noise than by signal.
    Adam's normalisation hides this in the loss curve, which is why §4 F6 asks for it to be
    logged explicitly rather than inferred from training instability.
    """

    snr: float
    signal_norm: float
    noise_norm: float
    n_samples: int


def gradient_snr(
    loss_fn: Callable[[int], Tensor],
    params: Iterable[nn.Parameter] | Iterable[Tensor],
    *,
    n_samples: int = 16,
) -> GradientSNR:
    """Estimate the per-step gradient SNR of a stochastic objective.

    Implements, for the flattened gradient ``g in R^P``,

        signal = || (1/n) sum_k g^(k) ||_2 ,
        noise  = || sd_k[ g^(k) ] ||_2 = sqrt( sum_i Var_k[ g_i^(k) ] ) ,
        SNR    = signal / noise .

    Args:
        loss_fn: ``k -> scalar loss``, called once per sample.  It **must draw fresh
            randomness per call** -- typically by addressing Brownian stream ``f"snr:{k}"``
            (:class:`~mpinde.sde.brownian.BrownianSpec`).  Passing ``k`` rather than taking
            no argument is deliberate: the samples stay reproducible and addressable, so a
            surprising SNR can be traced back to the exact realisation that produced it.
            If ``loss_fn`` ignores ``k`` and reuses one path, this returns ``inf`` and the
            diagnostic is meaningless -- that is the intended failure signal.
        params: the parameters to differentiate w.r.t.  Order fixes the flattening; any
            fixed order works since only norms are reported.
        n_samples: independent gradient draws.  The estimator is a ratio of norms, so it is
            biased upward at small ``n``; 16 is enough to rank backprop against adjoint,
            not enough to quote three significant figures.

    Returns:
        :class:`GradientSNR`.

    This is the §4 F6 comparison instrument: run it with ``gradient="backprop"`` and again
    with ``gradient="adjoint"`` on the *same* model and objective.  Both are unbiased, so
    ``signal_norm`` should agree; the adjoint's ``noise_norm`` is the cost of ``O(1)``
    memory, and reversible Heun exists to remove it.

    Reference: Shalev-Shwartz et al., "Failures of Gradient-Based Deep Learning" (ICML
    2017), which introduced gradient SNR as the diagnostic for objectives that are
    optimisable in principle and untrainable in practice.
    """
    if n_samples < 2:
        raise ValueError(f"n_samples must be >= 2 to estimate a variance, got {n_samples}")
    plist = list(params)
    if not plist:
        raise ValueError("params is empty; nothing to differentiate")

    grads = []
    for k in range(n_samples):
        loss = loss_fn(k)
        if loss.ndim != 0:
            raise ValueError(f"loss_fn must return a 0-d tensor, got shape {tuple(loss.shape)}")
        g = torch.autograd.grad(loss, plist, allow_unused=True)
        grads.append(
            torch.cat(
                [
                    (torch.zeros_like(p) if gi is None else gi).reshape(-1)
                    for p, gi in zip(plist, g, strict=True)
                ]
            ).detach()
        )
    stacked = torch.stack(grads)  # (n_samples, P)
    signal = float(stacked.mean(0).norm())
    noise = float(stacked.std(0, unbiased=True).norm())
    return GradientSNR(
        snr=signal / noise if noise > 0 else float("inf"),
        signal_norm=signal,
        noise_norm=noise,
        n_samples=n_samples,
    )
