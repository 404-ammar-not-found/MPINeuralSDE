"""Brownian paths with provenance: common random numbers and antithetic variates.

Paper section: §4 F6 (variance reduction is mandatory, not optional) and §9 ("CRN
leakage": *any pathwise metric without an explicit CRN justification is disqualified*).

The whole point of this module is that the question **"which noise realisation was this?"**
must always have an answer.  Three mechanisms provide it, in increasing strength:

1. :class:`BrownianSpec` -- a frozen, hashable record of every argument that determines a
   path except the seed (which belongs to the run).  ``spec.provenance(seed)`` is a flat
   dict for ``runs/<id>/`` (§8.1); two runs whose specs and seeds match provably saw the
   same path, and the claim is checkable from the ledger alone rather than from memory.
2. :func:`noise_id` -- read the identity back off an *already-built* path object, whatever
   its wrapper stack.  This works on a ``bm`` that arrived from someone else's code, which
   is the case the audit of §9 actually has to handle.
3. :func:`increments` -- dump the realisation itself and compare it bit-for-bit.  The only
   form of evidence that survives an adversarial reviewer.

===============================================================================
COMMON RANDOM NUMBERS (CRN)
===============================================================================

CRN means: hand the *same* ``BrownianInterval`` object to every model being compared, so
that ``E[L_A - L_B]`` is estimated from paired samples and the shared path variance
cancels.  There is no CRN class here because CRN is not a class -- it is the discipline of
building one path and reusing it, expressed as::

    bm = BrownianSpec(size=(B, M), t0=0.0, t1=10.0, stream="train").build(ctx)
    y_a = solver.integrate(model_a, z0, ts, bm=bm)
    y_b = solver.integrate(model_b, z0, ts, bm=bm)   # same realisation, by construction

**Hazard (inherited from ``core.seeding``, restated because it silently breaks CRN).**
``BrownianInterval`` is deterministic given ``(entropy, query schedule)``, not given
``entropy`` alone.  Reusing *one object* across models is always safe -- its increments are
consistent by construction, and this is verified numerically in
``tests/test_solver_order.py::test_brownian_interval_is_additive_across_step_sizes``.
Building *two* intervals with the same entropy but querying them on different grids
(adaptive vs fixed step) is **not** safe: set ``halfway_tree=True`` (and ``tol > 0``) then.

===============================================================================
ANTITHETIC VARIATES
===============================================================================

If ``W`` is a Brownian motion then so is ``-W``, with the same law.  Averaging a functional
over the pair ``(W, -W)`` is unbiased and has variance
``½ Var[F(W)] (1 + Corr[F(W), F(-W)])``, i.e. a strict improvement over two independent
draws whenever ``F`` is negatively correlated under path reflection -- which holds for any
``F`` with a monotone component, and in particular for the first-order (drift-dominated)
part of a short-horizon SDE solution.  It is *not* a free win: for an ``F`` that is even in
``W`` (a variance or a quadratic-variation estimator) the correlation is ``+1`` and
antithetic sampling halves the effective sample size.  Use it on means, not on spreads.

**Lévy-area convention note.**  Under ``W -> -W`` the space-time Lévy area
``U = int (W_s - W_ta) ds`` is linear in the path and flips sign, but the Lévy area
``A_ij = int (W_i - W_ta,i) dW_j`` is *bilinear* and is therefore **unchanged**.  Negating
``A`` would produce a triple that is not the law of any Brownian path.
:class:`AntitheticBrownian` implements exactly that (negate ``W`` and ``U``, pass ``A``
through) and refuses the ``davie``/``foster`` approximations, whose ``A`` carries
independent injected randomness for which no such elementary reflection argument holds.

References:
    Glasserman, *Monte Carlo Methods in Financial Engineering* (2003), §4.2 (antithetics),
    §4.4 (common random numbers).
    Li, Wong, Chen & Duvenaud, "Scalable Gradients for SDEs" (AISTATS 2020) -- the
    ``BrownianInterval`` construction, and why a seeded reusable path is what makes the
    stochastic adjoint reproducible at all.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import pairwise
from typing import Any

import torch
from torch import Tensor
from torchsde import BaseBrownian

from mpinde.core.seeding import SeedContext, entropy_for

__all__ = [
    "AntitheticBrownian",
    "BrownianSpec",
    "antithetic_pair",
    "increments",
    "noise_id",
]

# Lévy-area approximations whose ``A`` is not a deterministic bilinear functional of the
# sampled path, so the reflection argument in the module docstring does not cover them.
_NON_REFLECTABLE_LEVY = ("davie", "foster")


class AntitheticBrownian(BaseBrownian):
    """The reflected path ``-W`` of a base Brownian motion, as a drop-in ``bm``.

    Implements ``W~_t = -W_t``.  ``-W`` is a Brownian motion with the same law, so any
    solver driven by this object samples the correct law; paired with the base path it
    gives the antithetic estimator ``½(F(W) + F(-W))`` (module docstring).

    Subclasses ``torchsde``'s ``BaseBrownian`` rather than duck-typing it so that
    ``sdeint``'s own ``isinstance`` check accepts it; the shape/dtype/device/Lévy
    properties delegate, exactly as ``torchsde``'s own ``ReverseBrownian`` does.
    """

    # ``BaseBrownian`` sets ``__slots__ = ()``; declaring our own keeps instances slotted.
    __slots__ = ("base",)

    def __init__(self, base: BaseBrownian) -> None:
        super().__init__()
        if base.levy_area_approximation in _NON_REFLECTABLE_LEVY:
            raise ValueError(
                f"antithetic reflection is not defined for "
                f"levy_area_approximation={base.levy_area_approximation!r}: its Levy area "
                "carries independently injected randomness, so -W does not determine a "
                "consistent (W, U, A) triple. Use 'space-time' or 'none'."
            )
        self.base = base

    def __call__(
        self,
        ta: float,
        tb: float | None = None,
        return_U: bool = False,  # noqa: N803 - torchsde passes these by keyword; renaming
        return_A: bool = False,  # noqa: N803   would break every solver that drives us
    ) -> Any:
        out = self.base(ta, tb, return_U=return_U, return_A=return_A)
        if not (return_U or return_A):
            return -out
        # torchsde returns (W,), (W, U), (W, A) or (W, U, A) depending on the flags.
        # W and U are linear in the path -> negate; A is bilinear -> leave it alone.
        if return_U and return_A:
            w, u, a = out
            return -w, -u, a
        if return_U:
            w, u = out
            return -w, -u
        w, a = out
        return -w, a

    def __repr__(self) -> str:
        return f"{type(self).__name__}(base={self.base!r})"

    @property
    def dtype(self) -> torch.dtype:
        return self.base.dtype

    @property
    def device(self) -> torch.device:
        return self.base.device

    @property
    def shape(self) -> tuple[int, ...]:
        return self.base.shape

    @property
    def levy_area_approximation(self) -> str:
        return self.base.levy_area_approximation

    # ``_start`` / ``_end`` are torchsde's (private) span attributes; there is no public
    # accessor on ``BrownianInterval``.  Delegated so that a span check on a ``bm`` --
    # :meth:`mpinde.sde.solvers.SDESolver._check_bm` -- sees through the wrapper instead of
    # silently skipping the check on every antithetic path.
    @property
    def _start(self) -> float:
        start: float = self.base._start
        return start

    @property
    def _end(self) -> float:
        end: float = self.base._end
        return end


@dataclass(frozen=True)
class BrownianSpec:
    """Everything that determines a Brownian realisation *except* the run's seed.

    Frozen and hashable, so a spec can key a cache and can be compared for equality in a
    test that asserts two methods were driven by the same noise.  Vary one field with
    ``dataclasses.replace``.

    The seed is deliberately *not* a field: the seed is the identity of the run (§8.4
    reports a spread over seeds), while the spec is the identity of the *stream within* a
    run.  ``entropy(seed)`` and ``provenance(seed)`` combine the two.

    Attributes:
        size: shape of one Brownian sample, ``(B, M)`` with ``M = system.noise_dim``
            (``core.protocols`` Convention 1).  Note ``M``, not ``D``: for ``general``
            noise with a non-square ``g`` these differ.
        t0, t1: the interval the path is defined on.  Queries outside it raise.
        stream: entropy stream name.  This argument stays a free-form ``str`` on purpose --
            test rigs use throwaway names like ``"gate1-2d"`` or ``"snr:7"``.  It carries
            **no** CRN-leakage protection: ``brownian(stream="train")`` called from eval
            code returns the training realisation byte for byte and raises nothing.  The
            defaults ``SDEConfig.brownian_stream="train"`` / ``EvalConfig.brownian_stream=
            "eval"`` are a suggestion; the enforcement that the §9 attack actually needs is
            the equality check in ``RunConfig.__post_init__``, and the closed name set is
            ``core.protocols.BROWNIAN_STREAMS`` (Convention 4).
        dt: solver-step hint for the internal dyadic tree; ``None`` when
            ``halfway_tree=True`` (torchsde's rule).  A hint only -- never a step size.
        levy_area_approximation: ``"space-time"`` is required by ``srk``; ``"none"``
            otherwise.  Lévy areas cost memory, so they are not the default.
        halfway_tree: make the path a function of the entropy *alone*, independent of the
            query schedule.  Needed only when two compared runs query on different grids.
        tol: Brownian resolution; must be ``> 0`` when ``halfway_tree=True``.
        antithetic: build ``-W`` instead of ``W`` (see :class:`AntitheticBrownian`).
    """

    size: tuple[int, ...]
    t0: float
    t1: float
    stream: str = "train"
    dt: float | None = None
    levy_area_approximation: str = "none"
    halfway_tree: bool = False
    tol: float = 0.0
    antithetic: bool = False

    def entropy(self, seed: int) -> int:
        """The integer entropy this spec resolves to under ``seed``.

        Equal to :func:`mpinde.core.seeding.entropy_for`; exposed here so a caller holding
        only a spec can log the realisation identity without building the path.
        """
        return entropy_for(seed, self.stream)

    def build(self, ctx: SeedContext, **kwargs: Any) -> BaseBrownian:
        """Construct the path.  ``kwargs`` forwards ``device`` / ``dtype``.

        Delegates to :meth:`mpinde.core.seeding.SeedContext.brownian` -- the single
        builder in the repo, so its ``halfway_tree`` guards cannot be bypassed by
        constructing a ``BrownianInterval`` here.

        **The span is widened to survive the dtype round-trip.**  A solver queries the path
        at ``float(ts[k])``, and ``ts`` is a tensor in the run's dtype: for ``t1=0.8`` and
        ``dtype=float32`` that endpoint comes back as ``0.800000011920929``, one ulp
        *outside* ``[t0, t1]``.  torchsde does not raise on an out-of-span query -- it warns
        and then **clamps** (``brownian_interval.py`` L605-609), so the final step receives
        the increment over ``[ta, t1]`` while the solver charges it ``tb - ta`` of drift, and
        a query fully past ``t1`` clamps *both* ends to ``t1`` and returns exactly zero.
        Building on ``[min(t0, rt(t0)), max(t1, rt(t1))]`` removes the one-ulp case at
        source rather than suppressing the warning.

        The widened bound depends on ``dtype``, which :meth:`provenance` does not record --
        but ``dtype`` already determines the realisation (the increments are *sampled* in
        it), so this adds no new provenance gap.
        """
        dtype = kwargs.get("dtype", torch.float32)
        t0 = min(self.t0, float(torch.tensor(self.t0, dtype=dtype)))
        t1 = max(self.t1, float(torch.tensor(self.t1, dtype=dtype)))
        bm: BaseBrownian = ctx.brownian(
            tuple(self.size),
            t0,
            t1,
            stream=self.stream,
            dt=self.dt,
            levy_area_approximation=self.levy_area_approximation,
            halfway_tree=self.halfway_tree,
            tol=self.tol,
            **kwargs,
        )
        return AntitheticBrownian(bm) if self.antithetic else bm

    def provenance(self, seed: int) -> dict[str, Any]:
        """Flat, JSON-safe record of the realisation, for ``runs/<id>/`` (§8.1).

        Two runs agreeing on this dict saw the same Brownian path -- that is the CRN
        justification §9 demands, in a form a reviewer can check from the artefact instead
        of taking on trust.
        """
        return {
            "seed": seed,
            "stream": self.stream,
            "entropy": self.entropy(seed),
            "size": list(self.size),
            "t0": self.t0,
            "t1": self.t1,
            "dt_hint": self.dt,
            "levy_area_approximation": self.levy_area_approximation,
            "halfway_tree": self.halfway_tree,
            "tol": self.tol,
            "antithetic": self.antithetic,
        }


def antithetic_pair(
    ctx: SeedContext, spec: BrownianSpec, **kwargs: Any
) -> tuple[BaseBrownian, BaseBrownian]:
    """``(W, -W)`` from one spec: the antithetic estimator's two halves.

    Average a functional over both to get the variance reduction of the module docstring.
    Raises if ``spec.antithetic`` is already set, because ``(-W, -(-W))`` is the same pair
    with the labels swapped and silently accepting it would let a caller believe they had
    four independent draws when they have two.
    """
    if spec.antithetic:
        raise ValueError("antithetic_pair expects the base spec (antithetic=False)")
    base = spec.build(ctx, **kwargs)
    return base, AntitheticBrownian(base)


def noise_id(bm: BaseBrownian) -> str:
    """Identity of an *already-built* path, read back through any wrapper stack.

    Answers §9's "which noise realisation was this?" for a ``bm`` that arrived from
    somewhere else, e.g. ``"entropy=1167387915,antithetic=True"``.  Falls back to
    ``entropy=?`` for a path type that does not expose one (``BrownianPath`` built from a
    tensor), which is itself the useful signal: such a path has no reproducible identity
    and must not back a pathwise claim.
    """
    antithetic = False
    while isinstance(bm, AntitheticBrownian):
        antithetic = not antithetic  # two reflections are the identity, so track parity
        bm = bm.base
    entropy = getattr(bm, "entropy", None)
    return f"entropy={'?' if entropy is None else entropy},antithetic={antithetic}"


def increments(bm: BaseBrownian, ts: Tensor) -> Tensor:
    """Materialise ``[W_{t_{k+1}} - W_{t_k}]_k`` -> ``(T-1, *bm.shape)``.

    The evidence-grade CRN check: two runs are on the same realisation iff this tensor is
    bit-identical.  Used by ``tests/test_solver_order.py``; also the honest way to answer a
    reviewer who does not accept a provenance dict.

    Costs one query per interval, so it is a diagnostic, not something to call in a
    training loop.
    """
    if ts.ndim != 1 or ts.numel() < 2:
        raise ValueError(f"ts must be 1-D with at least 2 points, got shape {tuple(ts.shape)}")
    return torch.stack([bm(a, b) for a, b in pairwise(float(t) for t in ts)])


def _selftest() -> None:  # pragma: no cover - runnable check, not part of the suite
    from mpinde.core.seeding import seed_everything

    ctx = seed_everything(42)
    spec = BrownianSpec(size=(4, 2), t0=0.0, t1=1.0, stream="train", dt=2.0**-6)
    ts = torch.linspace(0.0, 1.0, 5, dtype=torch.float64)

    a, b = antithetic_pair(ctx, spec, dtype=torch.float64)
    ia, ib = increments(a, ts), increments(b, ts)
    assert torch.equal(ia, -ib), "antithetic path is not the exact reflection"

    # CRN: rebuilding the same spec under the same seed reproduces the path exactly.
    again = spec.build(ctx, dtype=torch.float64)
    assert torch.equal(increments(again, ts), ia), "same (seed, spec) gave a different path"

    # A different stream must not.
    other = replace(spec, stream="eval").build(ctx, dtype=torch.float64)
    assert not torch.equal(increments(other, ts), ia), "eval stream reproduced the train path"

    assert noise_id(b) == f"entropy={spec.entropy(42)},antithetic=True", noise_id(b)
    assert noise_id(AntitheticBrownian(b)).endswith("antithetic=False")
    print("brownian selftest OK:", noise_id(a), "|", noise_id(b))


if __name__ == "__main__":  # pragma: no cover
    _selftest()
