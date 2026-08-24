"""One call seeds everything; named entropy streams make CRN expressible.

Paper section: §7 (``core/seeding.py``), §8 rule 4 (deterministic given a seed),
§4 F6 and §9 ("CRN leakage") for the Brownian side.

Why this module is load-bearing.  Two different reproducibility questions get conflated in
Neural-SDE code and they need different machinery:

1. *Is the run reproducible?*  Seed torch / numpy / ``random`` once -- :func:`seed_everything`.
2. *Do two compared models see the SAME noise realisation?*  That is common random numbers,
   the mandatory variance reduction of §4 F6 and the only justification under which a
   pathwise metric is admissible at all (§9).  It cannot be expressed with a global seed,
   because the two models consume randomness at different points in the program.  It needs
   a Brownian path addressed by a **name**, not by call order -- :meth:`SeedContext.brownian`.

Entropy is derived as ``sha256(f"{seed}:{stream}")``, so:

* the same ``(seed, stream)`` gives the same Brownian path in any process, in any order,
  regardless of how much other randomness was drawn in between -- that is CRN;
* different stream names give statistically independent paths.  Training uses stream
  ``"train"`` and evaluation ``"eval"`` (see :class:`~mpinde.core.config.SDEConfig` and
  :class:`~mpinde.core.config.EvalConfig`).

3. *Which initial conditions may a number be reported on?*  §8.3: all tuning on a validation
   split of held-out ICs, **one** final evaluation per configuration on the reported set.
   That is a third question again, and it is answered by :data:`IC_SPLITS` /
   :func:`split_context` below: ``train`` is addressed by the run's own seed, ``val`` and
   ``test`` by their own master seeds (:data:`SPLIT_SEEDS`), so no choice of stream name in a
   later experiment can land on an earlier experiment's realisation.  The "once per
   configuration" half cannot be seen from a seed and lives in
   :func:`mpinde.core.ledger.claim_test_eval`.

**What this module does and does not guarantee about §9 CRN leakage.**  It supplies the
mechanism and none of the enforcement.  :meth:`SeedContext.brownian` accepts *any* stream
name, deliberately: test rigs need throwaway streams (``"gate1-2d"``, ``"snr:7"``) that must
never appear in a run config.  The consequence is that ``brownian(stream="train")`` called
from evaluation code returns the training realisation, byte for byte, with no error and no
warning -- the same seed and the same name is not similar noise, it is the same numbers.
The check that forbids it lives one layer up, in
:meth:`~mpinde.core.config.RunConfig.__post_init__`, which rejects a config whose training
and evaluation streams are equal, over the closed vocabulary
:data:`~mpinde.core.protocols.BROWNIAN_STREAMS`.  Code that hard-codes a stream name rather
than reading it from the ``RunConfig`` is outside that check; ``core.protocols``
Convention 4 states the scope exactly.

**Convention note -- ``halfway_tree``.**  ``torchsde.BrownianInterval`` is by default
deterministic given ``(entropy, sequence of query intervals)``, *not* given ``entropy``
alone: its dyadic refinement depends on where and in what order it is queried.  Two solvers
on the same fixed grid therefore agree, but an adaptive solver and a fixed-step solver
**do not** -- which silently invalidates a CRN comparison between them.  Pass
``halfway_tree=True`` (with ``tol > 0``, and slower) whenever the two compared runs do not
share an identical query schedule.  :meth:`SeedContext.brownian` exposes both and refuses
the invalid combinations that torchsde would otherwise accept.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchsde

__all__ = [
    "IC_SPLITS",
    "SPLIT_SEEDS",
    "SeedContext",
    "entropy_for",
    "seed_everything",
    "split_context",
    "split_stream",
]

# torchsde draws its own default entropy from ``np.random.randint(0, 2**31 - 1)``; we stay
# inside the same range so logged entropies are comparable with torchsde's own. 2**31 gives
# a ~1e-4 birthday-collision probability over the ~1e4 streams this project can produce,
# which is irrelevant because collisions would only make two streams share a path, not
# corrupt any single one.
_ENTROPY_MODULUS = 2**31 - 1


def entropy_for(seed: int, stream: str = "default") -> int:
    """Deterministic entropy for a named randomness stream.

    ``sha256`` rather than ``hash()``: the built-in is salted per process
    (``PYTHONHASHSEED``), so a Brownian path addressed through it would differ between the
    training process and the analysis process -- exactly the kind of irreproducibility that
    would make a CRN claim false without any test failing.
    """
    digest = hashlib.sha256(f"{seed}:{stream}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % _ENTROPY_MODULUS


@dataclass(frozen=True, eq=False)
class SeedContext:
    """Handle returned by :func:`seed_everything`; the entry point for all randomness.

    ``eq=False`` because a ``torch.Generator`` is not comparable; this object is a handle,
    not a value.
    """

    seed: int
    generator: torch.Generator

    def entropy(self, stream: str = "default") -> int:
        """Entropy of a named stream under this context's seed."""
        return entropy_for(self.seed, stream)

    def fork(self, stream: str) -> torch.Generator:
        """An independent ``torch.Generator`` for a named stream.

        Use for anything that must be reproducible *independently* of how much randomness
        other parts of the program consumed -- held-out IC sampling is the important case,
        since §8.3 requires the evaluation ICs to be identical across every method and
        every seed of the comparison.

        **Always a CPU generator, whatever device this context lives on.** Every consumer
        of a forked stream draws *indices* or *initial conditions* -- ``torch.randperm`` for
        the physics collocation subsample and the g-norm state set, ``ic_sampler.sample``
        for the IC batches -- and each moves its result with ``.to(device)`` afterwards.
        None of them wants a device tensor out of the generator itself.

        Inheriting the context's device instead made a ``device="cuda"`` run raise
        ``Expected a 'cpu' device type for generator but found 'cuda'`` at the first
        ``randperm`` (``sde/losses/physics.py::_subsample``, ``sde/train.py`` g-norm set),
        so the CUDA path did not run at all.  Pinning to CPU also preserves the property
        ``_subsample`` documents in as many words: the subsample must not depend on where
        the run happens to execute, or a CPU/CUDA pair stops being comparable for reasons
        that have nothing to do with the model.

        The Brownian path is unaffected -- :meth:`brownian` takes its own ``device`` and is
        seeded from ``entropy(stream)``, an integer, not from this generator.
        """
        gen = torch.Generator()
        gen.manual_seed(self.entropy(stream))
        return gen

    def brownian(
        self,
        size: tuple[int, ...],
        t0: float,
        t1: float,
        *,
        stream: str = "default",
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
        dt: float | None = None,
        levy_area_approximation: str = "none",
        halfway_tree: bool = False,
        tol: float = 0.0,
    ) -> torchsde.BrownianInterval:
        """A reproducible ``BrownianInterval`` addressed by ``(seed, stream)``.

        Args:
            size: shape of one Brownian sample, ``(B, M)`` with ``M = system.noise_dim``
                (module ``core.protocols`` Convention 1).
            t0, t1: the interval the path is defined on.  Queries outside it raise.
            stream: name of the entropy stream.  Two calls with the same ``(seed, stream)``
                give the same path -- this is how common random numbers are expressed, and
                it is also how CRN leakage happens (module docstring).  Free-form on
                purpose; a *run config* may only name a stream in
                :data:`~mpinde.core.protocols.BROWNIAN_STREAMS`.
            dt: expected solver step; a hint that makes the internal tree efficient at that
                resolution.  Must be ``None`` when ``halfway_tree=True`` (torchsde's rule).
            levy_area_approximation: required by ``srk`` (which accepts ``"space-time"``,
                ``"davie"`` or ``"foster"``) and by ``log_ode`` (which is stricter and
                needs ``"davie"`` or ``"foster"`` -- ``"space-time"`` is rejected);
                ``"none"`` otherwise.  Requesting Levy areas costs memory, so it is not the
                default.  Measured on torchsde 0.2.6; note the requirement only bites when
                an explicit ``bm`` is passed, since bare ``sdeint`` ignores the kwarg.
            halfway_tree: make the path a function of ``entropy`` **alone**, independent of
                the query schedule.  Required for a valid CRN comparison between runs whose
                solvers query at different times (adaptive vs fixed step); unnecessary and
                slower when both runs share one fixed grid.  See the module docstring.
            tol: Brownian resolution; must be > 0 when ``halfway_tree=True``.
        """
        if t1 <= t0:
            raise ValueError(f"t1={t1} must exceed t0={t0}")
        if halfway_tree:
            # torchsde raises on both of these, but its messages do not say why they are
            # incompatible: the dyadic tree has no notion of a preferred step size.
            if tol <= 0.0:
                raise ValueError("halfway_tree=True requires tol > 0 (Brownian resolution)")
            if dt is not None:
                raise ValueError("halfway_tree=True is incompatible with a dt hint; pass dt=None")
        return torchsde.BrownianInterval(
            t0=t0,
            t1=t1,
            size=size,
            dtype=dtype,
            device=device,
            entropy=self.entropy(stream),
            dt=dt,
            tol=tol,
            levy_area_approximation=levy_area_approximation,
            halfway_tree=halfway_tree,
        )


def seed_everything(
    seed: int = 42,
    *,
    device: str | torch.device = "cpu",
    strict_determinism: bool = False,
) -> SeedContext:
    """Seed torch (all devices), numpy and python ``random``; return the randomness handle.

    Args:
        seed: master seed.  Defaults to 42, matching the published ODE work (§2).
        device: device of the returned ``torch.Generator``.  A generator is device-bound;
            ``torch.randn(..., generator=g)`` requires ``g`` to live on the target device.
        strict_determinism: also request bit-exact CUDA/cuDNN kernels.  Off by default
            because ``torch.use_deterministic_algorithms(True)`` *raises* for operations
            with no deterministic implementation, which would turn a reproducibility
            preference into a crash on unrelated code.  Turn it on for the correctness
            gates, not for exploratory runs.

    Returns:
        A :class:`SeedContext`.  Draw all further randomness through it -- ``fork`` for
        tensors, ``brownian`` for paths -- rather than from the global RNG, so that a
        change in call order cannot change any result.
    """
    random.seed(seed)
    np.random.seed(seed % _ENTROPY_MODULUS)  # numpy's legacy seed must fit in uint32
    torch.manual_seed(seed)  # covers CPU, CUDA and MPS generators

    if strict_determinism:
        torch.use_deterministic_algorithms(True)
        backends: Any = torch.backends
        if torch.cuda.is_available():
            backends.cudnn.deterministic = True
            backends.cudnn.benchmark = False  # autotuning picks different kernels per run

    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    return SeedContext(seed=seed, generator=generator)


# ---------------------------------------------------------------------------
# Held-out initial-condition splits (§8.3)
# ---------------------------------------------------------------------------

#: The three IC splits of §8.3.  ``train`` is what the model fits, ``val`` is where every
#: tuning decision (model selection, lambda choice, the go/no-go pilot) is made, and
#: ``test`` is the **reported** set: one evaluation per configuration, never tuned on.
IC_SPLITS: tuple[str, ...] = ("train", "val", "test")

#: Master seed of each *shared* split.  ``train`` is deliberately absent: §8.4 replicates a
#: configuration across seeds, so training ICs must differ per replicate and the train split
#: is addressed by the run's own ``cfg.core.seed`` instead.
#:
#: **Why a seed per split and not just a stream name.**  Entropy is
#: ``sha256(f"{seed}:{stream}")`` (:func:`entropy_for`), so two callers collide only if they
#: agree on *both*.  Giving each shared split its own master seed makes the splits disjoint
#: whatever stream names anyone later invents -- a copy-pasted ``"eval:truth:3"`` in a new
#: experiment cannot land on the realisation an older one already scored, because the two are
#: reached through different contexts.  A single shared seed with a naming convention would
#: put that guarantee in the hands of every future author's spelling.
#:
#: The ``val`` value is the constant Experiment 2's pilot already ran under, kept so that the
#: pilot's validation set is *the* validation set rather than a fourth thing; the pilot's own
#: stream names (``"pilot_val_ic"``, ``"eval:..."``) are superseded by :func:`split_stream`,
#: which changes the realisation, so pilot scores measured before this change do not compare
#: with ones measured after it.  The ``test`` value has never been drawn from.
SPLIT_SEEDS: dict[str, int] = {"val": 20_260_727, "test": 20_270_101}


def split_stream(split: str, tag: str) -> str:
    """``"<split>:<tag>"`` -- a stream name that carries its split in it.

    Use for every Brownian path and every forked generator drawn inside a split, so that a
    stream name read in a log or a config says which data split produced it.  The split is
    already enforced by :data:`SPLIT_SEEDS` (see there); this is the human-readable half.

    Args:
        split: one of :data:`IC_SPLITS`.
        tag: what the stream is for, e.g. ``"ic"``, ``"truth:3"``, ``"model:both-0:3"``.
    """
    if split not in IC_SPLITS:
        raise ValueError(f"split={split!r} must be one of {IC_SPLITS}")
    if not tag:
        raise ValueError("tag must be non-empty: an unnamed stream is not greppable")
    return f"{split}:{tag}"


def split_context(
    split: str,
    *,
    run_seed: int | None = None,
    device: str | torch.device = "cpu",
    claim: str | Path | None = None,
) -> SeedContext:
    """The randomness handle for one IC split (§8.3).  Draw split data only through this.

    ``train`` is addressed by the run's own seed (``run_seed=cfg.core.seed``) because §8.4
    replicates a configuration across seeds and each replicate must see different training
    ICs.  ``val`` and ``test`` are addressed by :data:`SPLIT_SEEDS` and therefore refuse
    ``run_seed``: a per-run validation set would score each method on different inputs, and a
    per-run *test* set would not be a held-out set at all.

    **The test split needs a claim.**  §8.3 allows exactly one final evaluation per
    configuration on the reported set, which is a fact about the whole project's history and
    cannot be checked from a seed.  :func:`mpinde.core.ledger.claim_test_eval` records the
    claim atomically and returns its receipt; pass that receipt here.  This function only
    verifies that the receipt exists -- it is a guard against the accident (a copy-pasted
    ``split="test"``, a second evaluation after a tweak), not against an author who is
    determined to construct a :class:`SeedContext` by hand.  The same honest scoping applies
    as in the module docstring: the mechanism is here, the enforcement is one layer up.

    Args:
        split: one of :data:`IC_SPLITS`.
        run_seed: required for ``train``, rejected for ``val`` / ``test``.
        device: device of the returned generator (a ``torch.Generator`` is device-bound).
        claim: path returned by :func:`mpinde.core.ledger.claim_test_eval`; required for
            ``test``, ignored otherwise.

    Returns:
        A :class:`SeedContext`.  Name its streams with :func:`split_stream`.
    """
    if split not in IC_SPLITS:
        raise ValueError(f"split={split!r} must be one of {IC_SPLITS}")
    if split == "train":
        if run_seed is None:
            raise ValueError(
                "the train split is addressed by the run's own seed (§8.4 replicates a "
                "configuration across seeds): pass run_seed=cfg.core.seed"
            )
        seed = run_seed
    else:
        if run_seed is not None:
            raise ValueError(
                f"the {split!r} split is shared by every run and every seed (§8.3): "
                f"run_seed={run_seed} would make it per-run, so the methods would no longer "
                "be scored on identical inputs"
            )
        seed = SPLIT_SEEDS[split]
    if split == "test" and (claim is None or not Path(claim).exists()):
        raise ValueError(
            "the test split is the reported set and may be evaluated once per configuration "
            "(§8.3). Claim it first: `claim = mpinde.core.ledger.claim_test_eval(cfg)`, then "
            f"`split_context('test', claim=claim)`. Got claim={claim!r}."
        )
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    return SeedContext(seed=seed, generator=generator)
