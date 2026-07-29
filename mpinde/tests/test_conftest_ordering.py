"""The ordering knob must actually move the order.

WHY THIS FILE EXISTS.  ``MPINDE_TEST_SEED`` was introduced to replace ``pytest-randomly``
after that plugin was found to be uninstalled, making the ``-p no:randomly`` in this repo's
recorded commands a silent no-op.  The replacement then reseeded ``random``/``numpy``/
``torch`` and **did not touch collection order at all**, so every "ordering sweep" recorded
against it was one order run repeatedly -- the same defect, one level up.  Measured
2026-07-26 before ``conftest.pytest_collection_modifyitems`` existed, sha256 of the 254
collected node ids under ``pytest tests --collect-only -m 'slow or not slow'``::

    seed 0  d53fe42a286dfa65     seed 13     d53fe42a286dfa65
    seed 7  d53fe42a286dfa65     seed 12345  d53fe42a286dfa65

Four seeds, one hash.  This file is the check that the knob is never again a decoration: it
is a *subprocess* collection rather than a direct call of the hook function, because the
failure being guarded against is "the hook is not wired in", which calling it directly
cannot see.

The assertions are deliberately split across both axes the hook shuffles (module blocks, and
items within a module) and its contiguity invariant, so that a hook which shuffles only one
axis, or which shuffles flat and thereby rebuilds the ten ``scope="module"`` fixtures O(n)
times, fails here rather than passing as "well, the order changed".
"""

from __future__ import annotations

import os
import subprocess
import sys
from itertools import groupby

#: The suite was 238 tests when Wave 0.6 opened and may only grow (brief 8, rule 2).  This is
#: the non-vacuity floor for every comparison below: it is what stops an empty or broken
#: collection -- two empty lists are equal, and two identical empty lists are also "the same
#: set" -- from being read as a passing ordering check.
#:
#: RATCHETED 238 -> 392 on 2026-07-28.  Left at 238 it tolerated the loss of 154 of the 392
#: tests it is the non-vacuity guard for, and the mechanism it guards -- a hook that drops
#: items uniformly from every selection -- is invisible to the equality checks below by
#: construction, so this number is the *only* thing standing behind them.  Measured, not
#: counted: ``pytest tests --collect-only -m 'slow or not slow'`` = 392 tests collected, the
#: same 392 as the bare ``pytest`` and ``pytest tests`` selections.  A floor and not an
#: equality, so adding tests never breaks it; raise it whenever the suite grows.
#:
#: RATCHETED 392 -> 430 on 2026-07-29 (round 3), together with
#: ``tests/test_selfchecks.py::_SUITE_FLOOR``.  Both had been left at 392 across two rounds
#: that grew the suite, i.e. 32 tests of dead headroom in the two guards whose own docstrings
#: say they are the only thing standing behind the equalities below.  Measured on the tree it
#: ships in: ``pytest tests --collect-only -m 'slow or not slow'`` = 430, the same 430 as the
#: bare ``pytest`` and ``pytest tests`` selections.
#:
#: RATCHETED 430 -> 432 on 2026-07-29 (the Tier-3 Brusselator swap), again together with
#: ``_SUITE_FLOOR``, in the same change that added the two tests.  Keep the two constants
#: equal and ratchet both, or the pair stops being a cross-check on each other.
#: Ratcheted again 432 -> 433 in the same change, for the axis-5 calibration test.
_MIN_COLLECTED = 433


def _collect(seed: int) -> list[str]:
    """Node ids in run order, from a real pytest collection at ``MPINDE_TEST_SEED=seed``."""
    env = {**os.environ, "MPINDE_TEST_SEED": str(seed)}
    proc = subprocess.run(
        [
            sys.executable, "-m", "pytest", "tests",
            "--collect-only", "--color=no", "-p", "no:cacheprovider",
            "-m", "slow or not slow",
        ],
        capture_output=True,
        text=True,
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"collection failed at seed {seed}:\n{proc.stdout}\n{proc.stderr}"
    return [ln.strip() for ln in proc.stdout.splitlines() if "::" in ln]


#: Memo across the two tests below, so a seed collected twice costs one subprocess.  Only
#: safe because a collection is a pure function of the seed -- which is exactly what
#: :func:`test_the_permutation_is_reproducible_for_a_fixed_seed` establishes, and that test
#: deliberately takes its second reading from :func:`_collect`, bypassing this memo.
_MEMO: dict[int, list[str]] = {}


def _cached(seed: int) -> list[str]:
    if seed not in _MEMO:
        _MEMO[seed] = _collect(seed)
    return _MEMO[seed]


def _modules(nodeids: list[str]) -> list[str]:
    """Module of each node id, run-order preserving."""
    return [n.partition("::")[0] for n in nodeids]


def _blocks(nodeids: list[str]) -> list[str]:
    """The sequence of module blocks, collapsing runs of the same module."""
    return [m for m, _ in groupby(_modules(nodeids))]


def test_the_test_seed_actually_permutes_the_run_order() -> None:
    """Two seeds must give the same tests in a different order, on both shuffled axes."""
    a, b = _cached(0), _cached(7)

    # --- non-vacuity: there is a real, complete collection on both sides -------------------
    # Without these, every assertion below is satisfiable by two empty lists.
    assert len(a) >= _MIN_COLLECTED, f"collected only {len(a)} at seed 0"
    assert len(b) >= _MIN_COLLECTED, f"collected only {len(b)} at seed 7"
    assert len(set(a)) == len(a), "duplicate node ids: the permutation is not a permutation"

    # --- the knob moved the order, and moved *only* the order -----------------------------
    assert sorted(a) == sorted(b), "the seed changed which tests run, not just their order"
    assert a != b, (
        "MPINDE_TEST_SEED did not change the run order: seeds 0 and 7 collected identically. "
        "conftest.pytest_collection_modifyitems is missing, unwired, or seed-independent -- "
        "and every ordering claim made against this knob is therefore vacuous."
    )

    # --- both axes, separately: a hook shuffling only one of them is a weaker knob ---------
    assert _blocks(a) != _blocks(b), "module block order is identical; only within-module moved"
    # Exact module equality, not startswith: "tests/test_core.py" is a string prefix of
    # nothing here today, but a future "tests/test_core_extra.py" would silently merge.
    def _in(order: list[str], mod: str) -> list[str]:
        return [n for n in order if n.partition("::")[0] == mod]

    moved = [m for m in set(_modules(a)) if _in(a, m) != _in(b, m)]
    assert moved, "within-module order is identical for every module; only block order moved"

    # --- the contiguity invariant that keeps module-scoped fixtures at one setup each ------
    for order in (a, b):
        blocks = _blocks(order)
        assert len(blocks) == len(set(blocks)), (
            f"module blocks are interleaved ({len(blocks)} runs over {len(set(blocks))} "
            "modules); every scope='module' fixture is now rebuilt once per run"
        )


def test_the_permutation_is_reproducible_for_a_fixed_seed() -> None:
    """The sweep is only evidence if each of its points can be re-run exactly.

    Paired with the test above: that one requires two seeds to differ, this one requires one
    seed to repeat.  A hook seeded from entropy passes the first and fails this one; a hook
    that ignores the seed passes this one and fails the first.
    """
    first, second = _cached(0), _collect(0)
    assert len(first) >= _MIN_COLLECTED, f"collected only {len(first)}"
    assert first == second, "same seed, different order: the permutation is not reproducible"
