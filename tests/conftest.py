"""Global RNG control for the suite: reproducible by default, sweepable on demand.

Spec section: §8 recording rule 9 -- *a green-suite claim requires a stated
seed/order-independence check*.  A suite that passes once is not green; it is one draw.

WHY THIS FILE EXISTS.  Most tests here seed their own generator explicitly
(``torch.Generator().manual_seed(...)``), which is the right pattern and is untouched by
anything below.  But a handful legitimately draw from the *global* RNG -- ``test_cle.py``'s
randomised stoichiometry sweep, ``test_core.py``'s occupation sampler, ``test_systems_
symbolic.py``'s Euler-Maruyama increments.  Those draws were previously ambient: their values
depended on whatever the interpreter's default entropy happened to be, so a passing run said
nothing about the next one.  This fixture pins them.

``pytest-randomly`` is the usual way to do this and is **not installed** in this environment
(``-p randomly`` -> ``ImportError: No module named 'randomly'``).  Note that ``-p
no:randomly``, which appears throughout this repo's history and its recorded commands, is a
silent no-op when the plugin is absent -- pytest does not complain about disabling a plugin
that was never there.  Any earlier claim that the suite was run "in randomised order" was in
fact a second run in the *same* order.  Ten lines below replace the dependency.

USAGE::

    pytest tests                          # MPINDE_TEST_SEED unset -> 0, fully reproducible
    MPINDE_TEST_SEED=7 pytest tests       # one point of the seed-independence sweep

WHAT THIS DOES NOT CONTROL.  ``torchsde.sdeint`` called without an explicit ``bm=`` builds a
``BrownianInterval`` that draws entropy from the OS and **ignores** ``torch.manual_seed``
entirely (see the reproducibility-hazard note in ``sde/model.py``).  Nothing in this file can
reach those draws, so the fix is always a seeded ``bm``, never a change here.  Measured
2026-07-26, three consecutive runs of the same call *under* ``torch.manual_seed(20260726)``::

    sum(sdeint(Brusselator, ..., dt=5e-3))  ->  32454.9453  32463.5273  32467.0234

Two call sites carried assertions that were **not** noise-invariant and have been given a
seeded ``bm`` (``core.seeding.SeedContext.brownian``):

* ``test_cle.py::test_cle_moments_match_ssa_moments_within_mc_error`` -- a 4-sigma moment
  comparison whose SSA arm was seeded via ``_generator(2)`` while its CLE arm was not.  Now
  reproducible (checksum ``32497.8984375`` twice); headroom is wide, not marginal: worst
  ``n_sigma`` 1.056 (Schlogl) / 1.218 (Brusselator) against the 4.0 limit, worst ``rel_std``
  0.0017 / 0.0140 against 0.05.
* ``test_systems_symbolic.py`` shape contract -- ``assert torch.isfinite(out).all()`` is a
  statement about the realisation drawn, so it needed a reproducible one.

The remaining bare ``sdeint`` (``test_cle.py``, in the protocol smoke test) asserts only
``out.shape`` and ``out[0] == z0``, neither of which any realisation can change.
"""

from __future__ import annotations

import os
import random
from collections.abc import Iterator
from dataclasses import replace

import numpy as np
import pytest
import torch

from mpinde.core.config import CoreConfig, EvalConfig, RunConfig, SDEConfig

#: Default global seed.  Fixed, not time-derived: the point is that an unswept run is
#: byte-reproducible, and that the sweep is the *deliberate* act of varying it.
DEFAULT_TEST_SEED = 0


def _seed() -> int:
    """The session's global seed, from ``MPINDE_TEST_SEED`` (default :data:`DEFAULT_TEST_SEED`)."""
    return int(os.environ.get("MPINDE_TEST_SEED", DEFAULT_TEST_SEED))


@pytest.fixture(autouse=True)
def seed_global_rngs() -> None:
    """Reseed ``random``/``numpy``/``torch`` before **every** test.

    Per-test rather than per-session so that a test's global draws do not depend on which
    tests ran before it -- that dependency is what makes a suite pass in one order and fail
    in another, and it is the order-independence half of recording rule 9.  Tests that seed
    their own generator are unaffected: they overwrite this immediately, by construction.
    """
    seed = _seed()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Permute the run order deterministically from the same seed.

    WHY THIS EXISTS.  Before this hook ``MPINDE_TEST_SEED`` reseeded the RNGs and *nothing
    else*: collection order was byte-identical under every seed, so every "ordering sweep"
    recorded against it was a repeat of one order.  Measured before this hook, on
    ``pytest tests --collect-only -m 'slow or not slow'``, sha256 of the 254 node ids::

        seed 0      d53fe42a286dfa65
        seed 7      d53fe42a286dfa65
        seed 13     d53fe42a286dfa65
        seed 12345  d53fe42a286dfa65

    That is the ``-p no:randomly`` bug one level up -- a knob nobody checked, doing nothing.
    ``test_conftest_ordering.py`` is the check, and it is a subprocess collection precisely
    so that it fails if this hook is deleted, renamed, or stops being called.

    WHY MODULES STAY CONTIGUOUS.  Four modules carry expensive ``scope="module"`` fixtures
    (``test_gate1_ou`` 4, ``test_metrics`` 3, ``test_no_collapse`` 2, ``test_thermo`` 1).
    pytest finalises a module-scoped fixture as soon as the run leaves that module, so a flat
    shuffle of 254 items would rebuild each of them up to O(n) times.  Shuffling *within*
    each module and then shuffling the module blocks keeps setup counts at exactly one while
    still varying both axes an order-dependent test could hide behind.  The module-scoped
    ``torch.set_default_dtype`` fixture (:func:`float64_module`, used by ``test_gate1_ou``,
    ``test_thermo`` and ``test_langevin_pendulum``) restores on teardown, so block order is
    safe by construction rather than by luck.
    """
    rng = random.Random(_seed())
    blocks: dict[str, list[pytest.Item]] = {}
    for item in items:
        blocks.setdefault(item.nodeid.partition("::")[0], []).append(item)
    for block in blocks.values():
        rng.shuffle(block)
    module_order = list(blocks)
    rng.shuffle(module_order)
    items[:] = [item for name in module_order for item in blocks[name]]


def pytest_report_header() -> str:
    """Put the seed in the run header, so a pasted log records which draw it was."""
    return f"mpinde global test seed: {_seed()} (override with MPINDE_TEST_SEED)"


# ---------------------------------------------------------------------------
# Shared fixtures and helpers
# ---------------------------------------------------------------------------


@pytest.fixture
def float64_default() -> Iterator[None]:
    """Run one test under ``torch.float64`` and restore the previous default afterwards.

    Systems register their scalar parameters as buffers at ``torch.get_default_dtype()``
    (precision note in :mod:`mpinde.systems.sde.ou`), so constructing at float32 and widening
    afterwards stores the *rounded* value (``sigma=0.4`` becomes ``0.4000000059604645``);
    against the exact zeros and closed forms of the modules that use this, that is visible.
    Opt a module in with ``pytestmark = pytest.mark.usefixtures("float64_default")``.
    """
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


@pytest.fixture(scope="module")
def float64_module() -> Iterator[None]:
    """Module-scoped twin of :func:`float64_default`, for modules whose expensive
    module-scoped rigs must be built under float64.

    Torn down when the run leaves the module, never a bare module-level
    ``torch.set_default_dtype``: that leaks into every module pytest collects afterwards and
    silently changes their arithmetic (it did -- it broke ``test_integration.py``, which
    builds a float32 system and feeds it to torchsde).  Module-scoped rigs that need it must
    request it explicitly so pytest orders them after it.
    """
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def smoke_train_cfg(
    name: str, *, notes: str, epochs: int, mic_batch: int = 16, n_ics: int = 8, **sde: object
) -> RunConfig:
    """The smallest config that exercises every branch of ``sde.train.train``.

    ``t1 = 0.8`` with ``dt_obs = 0.1`` gives ``n_obs = 9``, i.e. 8 observation intervals,
    divisible by ``K = 4`` (``CoreConfig.n_segments_ok``).  ``dt = 0.02`` and the ``[-0.6,
    0.6]^2`` IC box are both stability constraints, not taste: the double well's drift is
    cubic, so from ``|x1 + x2| ~ 4`` a single Euler-Maruyama step of 0.02 moves ~20 state
    units and the *reference* diverges before the model is involved at all (§4 F12).
    ``sde`` overrides fields of :class:`SDEConfig` (``g_hidden=16, g_layers=2`` unless given).
    """
    return RunConfig(
        name=name,
        method="MPINeuralSDE",
        system="double_well_2d",
        notes=notes,
        core=replace(
            CoreConfig(),
            seed=0,
            epochs=epochs,
            t1=0.8,
            dt=0.02,
            dt_obs=0.1,
            mic_batch=mic_batch,
            hidden=16,
            layers=2,
            lr=3e-3,
            ic_low=(-0.6, -0.6),
            ic_high=(0.6, 0.6),
        ),
        sde=replace(SDEConfig(), **{"g_hidden": 16, "g_layers": 2, **sde}),
        eval=replace(EvalConfig(), n_ics=n_ics),
    )
