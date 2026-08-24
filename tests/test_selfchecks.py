"""Runs the package's module-level ``_selfcheck`` / ``_selftest`` blocks under pytest.

Paper section: §8 recording rule 9 -- *a green-suite claim requires a stated
seed/order-independence check*.  This file adds a second thing that must be stated: **which
selection**.

WHY THIS FILE EXISTS.  Eleven modules carry a runnable self-check
(``def _selfcheck()`` / ``def _selftest()``, most behind ``if __name__ == "__main__"``).
``[tool.pytest.ini_options] testpaths = ["tests"]`` means pytest never imports those modules
as ``__main__``, so **none of that code ran in the gate**.  Three waves of agents cited
those blocks as closure evidence for mutations the pytest suite does not catch; they were
real guarantees in production code and invisible to CI.  Measured, the gap is not
hypothetical -- injecting a sign flip into ``metrics.rare_events`` or a detector-threshold
change into ``sde.train`` leaves ``pytest tests`` fully green while
``python -m mpinde.<module>`` exits 1.  Each check is therefore executed here as a
subprocess, exactly as a human would run it, and its exit status is the assertion.

===========================================================================
THERE IS NOW ONE SELECTION, AND `pytest tests` IS IT
===========================================================================

Until v0.7 ``pyproject.toml`` set ``addopts = "... -m 'not slow'"``, so the default
invocation was a proper **subset** of the gate and every "the suite is green" this repo ever
recorded was a claim about 257 of its 258 tests.  It was not a missing test -- the test
existed, passed, and was never selected.  Proof it mattered, measured 2026-07-27 by lowering
``_w2_exact``'s ``numItermax`` from ``1_000_000`` to POT's default ``100_000`` (the anchor's
own comment says the simplex "silently returns a suboptimal plan with a warning at
n >= ~2000", and the null-floor table goes to n=2048)::

    default selection : 257 passed, 1 deselected   -- GREEN, defect invisible
    full selection    : 1 failed  test_selfcheck_exits_zero[mpinde.metrics.distributional]

**The ``-m`` filter is gone from ``addopts``.**  Measured cost of closing it, 2026-07-27,
this machine: 66.93 s (257 passed, 1 deselected) -> 101.87 s (258 passed).  34.9 s buys a
gate with no hidden half, and one selection nobody has to remember to name is worth more than
34.9 s -- a second selection is exactly the ``-p no:randomly`` / ``MPINDE_TEST_SEED`` failure
mode (a mechanism nobody verified) with a stopwatch as its excuse.  The ``slow`` marker is
kept and still applied, because "this check costs 34 s" is true and useful, but it is now an
opt-*out* a developer types deliberately::

    pytest tests                        # THE GATE. everything. the only run that may be
                                        #   called green.
    pytest tests -m 'not slow'          # explicit dev shortcut, 34.9 s cheaper, NOT the gate

Per-module self-check cost, measured 2026-07-26: ``metrics.distributional`` 32.9 s,
``metrics.deterministic`` 5.2 s, ``metrics.rare_events`` 3.5 s, ``sde.train`` 1.7 s,
``metrics`` (registry) 1.0 s, ``sde.brownian`` 0.6 s; and 2026-07-27,
``experiments.exp2_pilot`` 13.1 s, ``experiments.exp3_full`` 1.45 s,
``experiments.exp1_sanity`` 1.23 s, ``experiments.grid`` 0.76 s, ``experiments.power``
0.56 s.  All five ``experiments`` blocks landed *during* v0.7
and were unregistered when they did -- which is exactly what
:func:`test_every_selfcheck_module_is_registered` is for, and it caught all five, one at a
time, as they appeared.

:func:`test_the_default_selection_is_the_whole_suite` is what stops this recurring: it
collects both selections in subprocesses and requires them to be the same set, so a
*differential* filter -- one that shrinks the default but not ``-m 'slow or not slow'``,
which is what ``addopts`` and a stray ``-k`` both are -- fails the gate rather than shrinking
it.  Verified by injection, not by assertion: restoring ``-m 'not slow'`` to ``addopts``
fails it in 4.4 s naming the exact missing node id.

A deselection that hits *both* selections equally is invisible to the **diff** half of this
test, because two equally-shrunken collections are still equal.  That was reported OPEN
earlier in v0.7: a ``conftest.pytest_collection_modifyitems`` hook dropping all of
``tests/test_solver_order.py`` left the two collections identical and the test **passed**
(measured 2026-07-27: 1 passed in 4.38 s), because 287 still cleared a floor of 258.

It is now **closed by the other half**: :data:`_SUITE_FLOOR` was ratcheted to the measured
suite size at the close of the wave, so the same injection now fails on the floor.  Re-measured
2026-07-27 against a shipped floor of 344, dropping the same 18-test module: ``full selection
collected only 326``, ``assert 326 >= 344``.

Uniform shrinkage is therefore in scope after all -- the earlier "out of scope, see §8
rule 2" note was true of the *stale floor*, not of the mechanism.  What genuinely remains out
of scope is a hook that removes tests and adds at least as many, which no count-plus-diff
check can see.

===========================================================================
NON-VACUITY
===========================================================================

``returncode == 0`` is a *vacuous* assertion on its own: ``python -m pkg.mod`` on a module
with no ``__main__`` block imports it and exits 0, and a self-check gutted to ``pass`` also
exits 0.  Each run is therefore paired with two checks that the exit status means something:

1. :func:`test_every_selfcheck_module_is_registered` discovers the self-check functions from
   the *source tree* by AST and requires the discovered set to equal the registered one, so
   a deleted block fails here rather than passing silently as an empty subprocess.
2. The same discovery counts ``assert`` statements inside each self-check body and requires
   the count not to fall below the per-module floor recorded in :data:`_RUNNABLE`, and each
   subprocess must write something to stdout.  Together: the block exists, it still carries
   every assertion it was credited with, it ran to completion, and it reported.

   The floor is per-module and not a bare ``>= 1`` because ``>= 1`` was **measured to be
   vacuous**: deleting one of ``sde.brownian._selftest``'s five assertions left this file
   fully green.  An aggregate check that survives the deletion of the thing it is checking
   is the same class of defect as the ``-p no:randomly`` no-op above.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import subprocess
import sys
import warnings
from pathlib import Path

import pytest
import torch

from mpinde.core.seeding import seed_everything
from mpinde.sde.brownian import AntitheticBrownian, BrownianSpec
from mpinde.sde.solvers import SDESolver
from mpinde.systems.sde.double_well_2d import DoubleWell2D

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src" / "mpinde"

#: Names pytest's own collection would never reach; the spellings used in the package.
#:
#: ``_rule_selftest`` added 2026-08-14.  It was **outside** this tuple, and therefore outside
#: the assert-count floor below, while being the block that tests the entire P1-P6 decision
#: rule -- the one piece of ``exp2_pilot`` a reader would most expect to be pinned.  Measured:
#: deleting its whole body left this file green, which is the same vacuity the floor exists to
#: prevent and which this file's own docstring cites as the reason the floor is per-module
#: rather than ``>= 1``.  It is reached from ``_selftest``, so the entrypoint check at
#: :func:`test_selfcheck_entrypoint_calls_the_check` is unaffected.
_CHECK_NAMES = ("_selfcheck", "_selftest", "_rule_selftest")

#: ``module -> (assert-count floor, interpreter arguments that run its self-check)``.
#:
#: ``mpinde.metrics`` is the odd one out: the registry check lives in the package
#: ``__init__``, and ``python -m`` on a package needs a ``__main__.py`` that this package
#: has no other reason to own, so it is invoked with ``-c`` exactly as its docstring says.
#:
#: The number is the ``assert`` count each block carries **today**, measured by
#: :func:`_discover`.  Two tests read it, in opposite directions, and BOTH must be satisfied
#: -- so in practice this table must be kept EXACT:
#:
#: * :func:`test_every_selfcheck_module_is_registered` fails if a block drops **below** its
#:   number.  That is the decay this table was built for: a self-check rots by having its
#:   assertions quietly removed, and a bare ``>= 1`` guard tolerates gutting all but the last
#:   one.  (Measured: dropping a single assertion from ``sde.brownian``'s ``_selftest`` left
#:   the whole suite green before this existed.)
#: * :func:`test_no_assert_count_floor_has_drifted_below_its_block` fails if a block rises
#:   **above** it.  Added at the close of v0.7, because a pure floor is silently
#:   permissive upward: ``experiments.costing`` was thickened 13 -> 18 and the number was not
#:   re-recorded, so for ~20 minutes the gate guarded 13 assertions out of 18 and was green.
#:   ``experiments.exp3_full`` had already done the same thing (21 -> 24 -> 27) a wave earlier.
#:
#: So: adding a check DOES now break the gate until you bump the number here, deliberately.
#: If a block legitimately loses an assertion, lower the number in the same commit, so the
#: loss is reviewed rather than absorbed.  Re-measure the whole table whenever
#: ``src/mpinde/experiments/`` is touched.
_RUNNABLE: dict[str, tuple[int, list[str]]] = {
    # Measured 2026-07-27 as a subprocess: 0.04 s, so not ``slow``.  Landed 33 min after
    # this registry's last snapshot, which is the case the equality below exists to catch.
    # 13 -> 18, re-measured 2026-07-27 at 13:11 after the module was thickened at 12:52.
    # Caught by re-running `_discover()` against these floors at the close of the wave, not
    # by the gate: a floor BELOW the true count is silently permissive, so this had gone from
    # "13 assertions, all guarded" to "5 of them deletable without failing anything". The
    # previous wave flagged exactly this for `exp3_full` (21 -> 24 -> 27 while it was being
    # measured). Re-measure every floor in this table whenever `experiments/` is touched.
    "mpinde.experiments.costing": (18, ["-m", "mpinde.experiments.costing"]),
    # exp1_sanity has no ``__main__`` guard, so it takes the ``-c`` route like the registry
    # check does.  Its floor was 1 -- the value this file's own comment calls vacuous, and
    # flagged to its author rather than papered over.  Its author has since restructured the
    # block into plain ``assert`` statements; the floor is the measured count, now 9.
    # 9 -> 12 on 2026-08-14: §8.3's "one evaluation IC set, shared by every method and every
    # seed" became an assertion. It had been prose only, and `six_axis_report` violated it --
    # the ICs were forked from `cfg.core.seed`, so seed replicates of one cell were scored on
    # different inputs. Pinned here because a per-seed evaluation set makes the row
    # inadmissible, which is what this block exists to catch.
    # 12 -> 23 on 2026-08-14: axis 1's extrapolation strata. Every IC must land in the band it
    # is labelled with; the exterior band must exist and actually reach outside the training
    # support (non-vacuity -- with no measured ceiling the feature degrades silently back to
    # "unseen ICs inside the box"); one diverged path must cost one path, not the whole
    # six-axis row; and `cross_basin` must be ABSENT at the registered `ic_region="full"` and
    # the exact complement of the training region otherwise. That last pair is the one to
    # keep: with a symmetric box the basin clause is vacuous (measured P(u>0) = 0.4972
    # unrestricted against 1.0000 restricted), so an empty-but-present cross-basin column
    # would report a measurement of a region that does not exist.
    "mpinde.experiments.exp1_sanity": (
        23,
        ["-c", "from mpinde.experiments.exp1_sanity import _selfcheck; _selfcheck()"],
    ),
    # 20 -> 24, re-measured 2026-07-29: four asserts added pinning P3's registered
    # conjunction, which a mutation reverting it to the axis-1-only form SURVIVED the whole
    # suite before they existed -- and survived a FIRST attempt at pinning it too, because
    # asserting the conjunction on a live run is vacuous when one input is constant.  The
    # assert that actually catches it is the truth table over `p3_distinguishable`.
    # 24 -> 65 on 2026-08-14. Two causes, and they are different in kind. **41 of the 41 new
    # assertions were already running**: 26 of them are the pre-existing `_rule_selftest`
    # body, now counted for the first time because `_rule_selftest` joined `_CHECK_NAMES`
    # above -- the floor had never protected the decision rule at all. The other 15 are new,
    # pinning P6: that P2 and P6 DISAGREE on exactly-additive data (P2 sees a clean resolvable
    # gap, P6 refuses to call it closure), that all four P6 verdicts are reachable, that an
    # absent `baseline` leaves P6 `unavailable` rather than passing, that P6 sits last in
    # `_RULE_PRIORITY` so a fired P4 still reports first, and that the verdict never reads a
    # p-value that cannot clear alpha at these seed counts.
    "mpinde.experiments.exp2_pilot": (65, ["-m", "mpinde.experiments.exp2_pilot"]),
    # 27 -> 28, re-measured 2026-07-28 by `_discover()` after the block's "the whole grid is
    # blocked" literals were replaced by a derivation over `Cell.impl()` (the counts moved
    # when `em_nll`/`lna` landed, which is exactly the change a literal cannot survive).
    # 28 -> 30, re-measured 2026-07-29 by `_discover()`: that derivation was an identity in
    # `Cell.impl()` and could not see the registry move wrongly, so section 4 of the block
    # gained an independent side reproduced from `sde.train._IMPLEMENTED`.
    # 30 -> 31 on 2026-07-29: the independent grid-queue count became per-testbed, and the
    # non-vacuity assert that both branches of `drift_diffusion` admissibility occur is new.
    # 31 -> 38 on 2026-08-14: band 1 is the extrapolation arm and the later bands shifted down
    # by one. Pinned: the arm is exactly 20 cells on Tier 1 at the registered region, it comes
    # second in execution order, band 0 stays UNRESTRICTED (the arm must not preempt the
    # headline closure result), and every arm cell has a full-support twin in band 0 -- an
    # extrapolation number with nothing to compare against supports nothing.
    "mpinde.experiments.exp3_full": (38, ["-m", "mpinde.experiments.exp3_full"]),
    # 11 -> 18, re-measured 2026-07-29 by `_discover()`. `_selfcheck` asserted
    # `all(not c.impl().implemented for c in grid)` -- a statement about the *world*, true
    # only while nothing was implemented, and falsified by two CORRECT changes (`em_nll` +
    # `lna` on 07-28, `drift_diffusion` on 07-29). It was the sole red test in the suite.
    # Replaced by four pins that each survive the deletion of the literal they replace; see
    # the block's own comment for which mutation each was measured against.
    # 18 -> 24, re-measured 2026-07-29 by `_discover()`. Those four pins all read the
    # trainer's registry AS IT STANDS, so two mutations survived them (measured in a
    # PYTHONPATH-shadowed copy of src/): `impl()` dropping the continuity check entirely
    # (invisible while `lna` is implemented) and the baseline branch short-circuited to
    # `Impl(True, ())` (which marks the six unwritten baselines runnable -- coverage 200 ->
    # 320 -- while every B1-B4 twin still agrees). Pins (c2) and (e) close both: (c2) answers
    # from `find_spec`, (e) empties the registry one field at a time and requires the flag to
    # move. Both branches of the flag are therefore observable today rather than "when a twin
    # is blocked".
    # 24 -> 30 on 2026-07-29: pin (b) became per-testbed (drift_diffusion is admissible or
    # not according to each tier's ground truth, not globally), `n_implemented` is asserted
    # against `Cell.impl()`, and the testbed-geometry block now pins `state_dim`/`noise_dim`
    # and the model `from_config` builds against the instantiated system.
    # 30 -> 35 on 2026-08-14 with the extrapolation arm: it is counted separately from the
    # swept grid (it is `kind="grid"` but is Tier 1 / headline-loss / EXTRAP_ANCHORS only, so
    # folding it into the 1200 pin would turn that pin into a total that absorbs anything),
    # its size and testbed are pinned, and -- the one that matters -- a restricted cell must
    # NOT share a config hash with its unrestricted twin, or the arm and the thing it is
    # compared against would be one training run.
    "mpinde.experiments.grid": (35, ["-m", "mpinde.experiments.grid"]),
    # 12 -> 25, re-measured 2026-07-27 13:41. The block was thickened at 13:37 by the agent
    # that owns experiments/; caught within minutes by
    # test_no_assert_count_floor_has_drifted_below_its_block, which is the third instance
    # of this drift (after exp3_full 21->27 and costing 13->18) and the first the gate
    # found on its own rather than a human re-running the count.
    # 25 -> 49 on 2026-08-14 with the interaction contrast (blocks 15-24). The superseded
    # closure rule fires on exactly-additive data -- `gap` equals the weaker main effect, so
    # no threshold on it could have separated closure from additivity -- and block 15 is the
    # assertion a mutation reverting to that rule must fail. The other new blocks pin what
    # the maths says and the code must not drift from: the S == -mean(I) identity that lets
    # this reuse `paired_gap` unchanged, the lower-is-better sign convention, the two-scale
    # conjunction against both one-scale false verdicts, SD(S)/SD(gap) = sqrt(2), the
    # 2^(1-n) = 0.0625 > alpha floor at n=5 that keeps `p_signflip` out of every gate, and
    # the `seed_band(None) == "infeasible"` trap that would otherwise print "under-powered"
    # for a cleanly resolved additive result.
    # 48 -> 55 on 2026-08-14 (second amendment): the FLOOR GUARD, block 25. Pinned on the
    # Experiment-2 pilot's own four cells, which is the data that exposed the hole: the rule
    # returned ANTAGONISTIC with a tight interval on a contrast whose additive prediction was
    # 33x BELOW the score's null floor, i.e. unattainable. The block asserts the SAME numbers
    # now return FLOOR_LIMITED, that the reason names the 33x ratio, and -- both directions --
    # that a resolved quartet still returns SYNERGY and that null_floor=0 restores the old
    # behaviour exactly, so the guard is neither dead nor a blanket refusal.
    "mpinde.experiments.power": (55, ["-m", "mpinde.experiments.power"]),
    "mpinde.metrics": (4, ["-c", "from mpinde.metrics import _selfcheck; _selfcheck()"]),
    "mpinde.metrics.deterministic": (10, ["-m", "mpinde.metrics.deterministic"]),
    # 8 -> 9 in v0.7: the entropic-estimator section of the block was replaced by an
    # assertion that the removal now refuses by name. Re-measured rather than left at 8,
    # which would have let that new assertion be deleted again without the gate noticing.
    "mpinde.metrics.distributional": (9, ["-m", "mpinde.metrics.distributional"]),
    "mpinde.metrics.rare_events": (11, ["-m", "mpinde.metrics.rare_events"]),
    "mpinde.sde.brownian": (5, ["-m", "mpinde.sde.brownian"]),
    "mpinde.sde.train": (16, ["-m", "mpinde.sde.train"]),
}

#: Non-vacuity floor for :func:`_discover`: an AST walk that has gone blind returns ``{}``,
#: and ``{} == {}`` would satisfy the registry equality below.  A floor rather than an
#: equality so that a module gaining a self-check is registered (which the equality forces)
#: without the count itself being a second thing to edit.  Six when this file was written;
#: v0.7 added ``experiments.{grid,power,exp1_sanity,exp2_pilot,exp3_full,costing}`` and
#: took it to **twelve** (measured 2026-07-27 by :func:`_discover`, not counted by hand).
#: Ratcheted to the measured value rather than left at six: this is the only guard that a
#: whole self-check module can be *deleted* rather than merely thinned, and a floor half the
#: true population cannot see six of them go.
_MIN_SELFCHECK_MODULES = 12

#: Measured > 5 s as a subprocess and therefore marked ``slow`` -- which since v0.7
#: deselects nothing by default and only takes effect under an explicit ``-m 'not slow'``
#: (module docstring).  Measured 2026-07-27: ``metrics.distributional`` 39.5 s,
#: ``experiments.exp2_pilot`` 12.9 s, ``metrics.deterministic`` 7.0 s; everything else in
#: :data:`_RUNNABLE` is under 5 s.  The threshold is the rule, the membership is measured
#: from it -- do not add a module here to make a run faster.
#:
#: RE-MEASURED 2026-07-29: ``experiments.exp2_pilot`` **12.9 s -> 140 s**.  The membership is
#: unchanged but the number is worth carrying, because of what moved it.  That 12.9 s was the
#: cost of the *blocked* branch: the pilot cannot run until the grid's registered objective
#: exists, so its self-check trained nothing.  The objective landed, the branch flipped, and
#: the self-check became a real 8-run pilot -- which is what the module intends, and which no
#: test asked for or bounded.  It surfaced here as this file **timing out at 600 s**, because
#: the same spec left ``coupling_epochs`` at its default 200 while reducing ``epochs`` to 12
#: (fixed in ``exp2_pilot._selftest``).  A self-check whose cost is set by a branch on what is
#: implemented will do this again the next time a level lands.
_SLOW = frozenset(
    {
        "mpinde.experiments.exp2_pilot",
        "mpinde.metrics.deterministic",
        "mpinde.metrics.distributional",
    }
)


def _module_name(path: Path) -> str:
    """``src/mpinde/sde/train.py -> 'mpinde.sde.train'``; a package ``__init__`` -> the package."""
    rel = path.relative_to(_SRC.parent).with_suffix("")
    parts = rel.parts[:-1] if rel.name == "__init__" else rel.parts
    return ".".join(parts)


def _discover() -> dict[str, int]:
    """``{module: number of ``assert`` statements in its self-check}`` from the source tree.

    An AST walk, not a regex: a ``_selfcheck`` mentioned in a docstring or a comment does
    not count, and the assert count is the thing that makes ``exit 0`` mean something.
    """
    found: dict[str, int] = {}
    for path in sorted(_SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        fns = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef) and n.name in _CHECK_NAMES
        ]
        if fns:
            found[_module_name(path)] = sum(
                isinstance(node, ast.Assert) for fn in fns for node in ast.walk(fn)
            )
    return found


def test_every_selfcheck_module_is_registered() -> None:
    """The registry above must match the source tree, and every block must assert something.

    This is the non-vacuity half of :func:`test_selfcheck_exits_zero`.  Without it, deleting
    a ``_selftest`` body would turn its subprocess into a no-op that still exits 0 and still
    reports green; with it, the deletion fails here.
    """
    found = _discover()
    assert len(found) >= _MIN_SELFCHECK_MODULES, (
        f"discovered only {sorted(found)}; the AST walk has gone blind and the equality "
        f"below would then be satisfied by two empty sets"
    )
    assert set(found) == set(_RUNNABLE), (
        f"unregistered: {sorted(set(found) - set(_RUNNABLE))}; "
        f"registered but gone from the source: {sorted(set(_RUNNABLE) - set(found))}"
    )
    thinned = {
        m: (n, _RUNNABLE[m][0]) for m, n in found.items() if n < _RUNNABLE[m][0]
    }
    assert not thinned, (
        f"self-check lost assertions -- {{module: (now, floor)}} {thinned}. Exit 0 from a "
        f"thinned block proves less than it did; see the _RUNNABLE comment."
    )


def test_no_assert_count_floor_has_drifted_below_its_block() -> None:
    """Each floor must EQUAL its block's current assert count, not merely bound it.

    WHY THIS EXISTS -- it is the class behind two instances, both real, both found by hand.
    ``>=`` is the right predicate for the *gate* (it is what makes a deleted assertion fail),
    but it is silently permissive in the other direction: when a block is thickened and the
    number here is not re-recorded, the margin between them becomes deletable-without-failing.
    A floor of 13 on an 18-assertion block does not guard 18 assertions, it guards 13 and
    quietly licenses the removal of five.

    Measured, twice, and neither time by the gate:

    * ``experiments.exp3_full`` 21 -> 24 -> 27 while a previous wave was mid-measurement; it
      was recorded only because that agent happened to re-run the count.
    * ``experiments.costing`` 13 -> 18 (module thickened 2026-07-27 12:52, floor re-measured
      13:11).  Between those two times the gate was fully green with five unguarded
      assertions, which is precisely the state this test now makes impossible.

    The cost is that thickening a self-check fails this test until the number is bumped --
    deliberately.  That is a one-integer edit, and it is the *only* moment at which anyone
    is forced to notice the ledger moved.  ``_RUNNABLE`` is documentation of what each block
    guarantees; documentation that is allowed to drift is the ``-p no:randomly`` failure in
    another costume.
    """
    found = _discover()
    # Non-vacuity: an empty walk makes the comparison below trivially true.
    assert len(found) >= _MIN_SELFCHECK_MODULES, f"the AST walk has gone blind: {sorted(found)}"

    stale = {m: {"block_has": n, "floor_says": _RUNNABLE[m][0]} for m, n in found.items()
             if n != _RUNNABLE[m][0]}
    assert not stale, (
        f"_RUNNABLE is out of date: {stale}. A floor BELOW the block's true count leaves the "
        "difference unguarded -- the block can lose that many assertions and the gate stays "
        "green. Set each floor to the measured count in the same commit that changes the "
        "block. (A floor ABOVE it means assertions were deleted; fix the block, not this "
        "number.)"
    )


def _calls_in(nodes: list[ast.stmt]) -> set[str]:
    """Plain-name function calls anywhere under ``nodes`` (``_selftest()`` -> ``{'_selftest'}``)."""
    return {
        c.func.id
        for n in nodes
        for c in ast.walk(n)
        if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)
    }


def _entrypoint(module: str) -> list[ast.stmt]:
    """The statements the registered invocation of ``module`` actually executes.

    ``["-m", "pkg.mod"]`` -> the ``if __name__ == "__main__"`` guards in that module's
    source.  ``["-c", code]`` -> the code string, which is how ``mpinde.metrics`` is run
    (a package; ``python -m`` on one needs a ``__main__.py`` it has no reason to own).
    """
    flag, payload = _RUNNABLE[module][1]
    if flag == "-c":
        return ast.parse(payload).body
    path = _SRC.parent.joinpath(*payload.split(".")).with_suffix(".py")
    guards = [
        n
        for n in ast.parse(path.read_text(encoding="utf-8")).body
        if isinstance(n, ast.If)
        and "__name__" in ast.unparse(n.test)
        and "__main__" in ast.unparse(n.test)
    ]
    assert guards, f"{module} has no `if __name__ == '__main__'` block; `-m {payload}` runs nothing"
    return guards  # type: ignore[return-value]


def test_every_selfcheck_entrypoint_still_calls_its_check() -> None:
    """The ``__main__`` block must still *call* the self-check, not merely exist.

    WHY.  :func:`test_selfcheck_exits_zero` gates the exit status, and
    :func:`test_every_selfcheck_module_is_registered` gates the block's *contents* (the
    assert-count floor).  Nothing gated that the block is still **reached**.  ``exit 0`` plus
    non-empty stdout is satisfiable by a bare ``print``, so both of these left the whole
    suite green while disconnecting every assertion in the module (measured 2026-07-27, in a
    PYTHONPATH-shadowed copy of ``src/``)::

        sde/brownian.py  __main__: _selftest() -> print("brownian selftest OK")  ->  258 passed
        sde/train.py     __main__: _selftest() -> print("train selftest OK")     ->  258 passed
                                                  (16 assertions disconnected, gate green)

    Same AST technique the rest of this file already uses, so it costs nothing to run.
    """
    entrypoints = {m: _calls_in(_entrypoint(m)) for m in _RUNNABLE}
    assert len(entrypoints) >= _MIN_SELFCHECK_MODULES, sorted(entrypoints)
    for module, called in entrypoints.items():
        assert called & set(_CHECK_NAMES), (
            f"{module}'s entrypoint calls {sorted(called)} -- none of {_CHECK_NAMES}. The "
            f"block still exists and still exits 0, but the self-check no longer runs."
        )

    # Non-vacuity, both branches.  A detector that returned a constant non-empty set would
    # pass every assertion above, so it is shown refusing the actual H3/H4 mutation...
    mutated = _calls_in(ast.parse('if __name__ == "__main__":\n    print("selftest OK")\n').body)
    assert mutated == {"print"}, mutated
    assert not mutated & set(_CHECK_NAMES), mutated
    # ...and both entrypoint *kinds* must be exercised, or the `-m` branch could be dead
    # while the one `-c` module carried the whole test.
    kinds = {_RUNNABLE[m][1][0] for m in _RUNNABLE}
    assert kinds == {"-m", "-c"}, kinds


def _seeds_globally(fn: ast.FunctionDef) -> bool:
    """Does this self-check pin the global RNG itself (``torch.manual_seed``/``seed_everything``)?

    That is the *other* valid way to be reproducible, and ``metrics.deterministic`` uses it.
    Note the deliberate narrowness: ``torch.Generator().manual_seed(0)`` is also spelled
    ``manual_seed`` but seeds a local generator and says nothing about the global RNG, so the
    receiver must be the bare name ``torch``.
    """
    for node in ast.walk(fn):
        if not (isinstance(node, ast.Call)):
            continue
        f = node.func
        if isinstance(f, ast.Name) and f.id == "seed_everything":
            return True
        if (
            isinstance(f, ast.Attribute)
            and f.attr in ("manual_seed", "seed_everything")
            and isinstance(f.value, ast.Name)
            and f.value.id == "torch"
        ):
            return True
    return False


def _scan(fn: ast.FunctionDef, mod: object) -> tuple[list[str], int]:
    """``(calls that omit ``generator=``, count that pass it)`` for one self-check body.

    Resolved against the live signature rather than a hardcoded name list, so a new
    estimator that grows a ``generator`` parameter is covered the day it is written and a
    renamed one cannot go quietly unchecked.
    """
    missing: list[str] = []
    passed = 0
    for node in ast.walk(fn):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
            continue
        try:
            params = inspect.signature(getattr(mod, node.func.id, None)).parameters
        except (TypeError, ValueError):
            continue
        if "generator" not in params:
            continue
        if any(k.arg == "generator" for k in node.keywords):
            passed += 1
        else:
            missing.append(f"{node.func.id} at line {node.lineno}")
    return missing, passed


def _selfcheck_rng_scan() -> tuple[dict[str, list[str]], dict[str, int]]:
    """``({module: unseeded calls}, {module: generator-passing calls})`` over the source tree."""
    offenders: dict[str, list[str]] = {}
    passing: dict[str, int] = {}
    for path in sorted(_SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        fns = [
            n for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef) and n.name in _CHECK_NAMES
        ]
        if not fns:
            continue
        name = _module_name(path)
        mod = importlib.import_module(name)
        bad: list[str] = []
        n_ok = 0
        for fn in fns:
            missing, passed = _scan(fn, mod)
            n_ok += passed
            if not _seeds_globally(fn):
                bad.extend(missing)
        if bad:
            offenders[name] = bad
        if n_ok:
            passing[name] = n_ok
    return offenders, passing


def test_no_selfcheck_draws_from_the_global_rng() -> None:
    """Every self-check call that *can* take a ``generator`` must be given one.

    WHY.  (History -- **that call no longer exists**: the entropic estimator was deleted
    outright in v0.7, so this paragraph describes the defect this gate was built for, not
    a call site you will find in the tree today.  The gate is kept because it is static, free
    and generic over every estimator call, and the *next* one to omit ``generator=`` will be
    a different call in a different module.)

    ``metrics.distributional._selfcheck``'s Sinkhorn call was the one of its nine
    estimator calls that omitted ``generator=g``, so ``_bootstrap_stderr`` resampled from the
    global RNG -- which a ``python -m`` subprocess never seeds.  The Sinkhorn self-term on a
    resampled cloud has a heavy-tailed iteration count (measured 2026-07-26 at reg 0.2457:
    4_300 / 5_510 / 25_820 for three draws), and a draw past POT's 200_000 cap raises.  That
    module exited non-zero in **3 of 8** runs, and was twice written off as a rare flake.

    This is the deterministic gate for it.  :func:`test_selfcheck_exits_zero` does catch the
    same mutation, but only on the 3-in-8 of runs where the draw is unlucky -- a detector
    that reports green most of the time is how this survived two waves.  A static check is
    the right shape here because the defect is static: a keyword missing at a literal call
    site.  It is also free, where a runtime tripwire costs a second self-check run (7.3 s).
    """
    offenders, _ = _selfcheck_rng_scan()
    assert not offenders, (
        f"self-check calls that fall back to the global RNG: {offenders}. A `python -m` "
        "self-check never seeds the global RNG, so these are irreproducible run to run. "
        "Fix by passing the local generator, or by seeding the global RNG at the top of "
        "the block (which is what metrics.deterministic does)."
    )


#: Generator-passing self-check calls in the tree, measured 2026-07-26: all 8 are in
#: ``metrics.distributional`` (``w2`` x3, ``mmd2`` x2, ``energy_distance`` x2, ``null_floor``
#: x1) -- the only module that takes the local-generator route rather than seeding globally.
#: A floor, not an equality, so adding an estimator call never breaks the gate.
_GENERATOR_CALLS_FLOOR = 8


def test_the_global_rng_check_is_looking_at_something() -> None:
    """Non-vacuity for the test above: it must actually be inspecting real call sites.

    An empty ``offenders`` dict is the passing state -- and an empty dict is also what a
    broken AST walk, a failed import, or a signature probe that never matches would return.
    So the population is pinned separately: the walk must still find the eight calls that do
    pass a generator, and must still see the module that seeds globally instead.  Between
    them, both branches of ``_selfcheck_rng_scan`` are known to be live.
    """
    offenders, passing = _selfcheck_rng_scan()
    assert offenders == {}, offenders  # restated so this test is standalone-meaningful
    assert sum(passing.values()) >= _GENERATOR_CALLS_FLOOR, (
        f"walk found only {sum(passing.values())} generator-passing calls ({passing}); "
        f"expected at least {_GENERATOR_CALLS_FLOOR}. The scan has gone blind."
    )
    # The global-seeding branch must also be exercised, or `_seeds_globally` could return a
    # constant True and this file would still be green.
    seeded = [
        _module_name(p)
        for p in sorted(_SRC.rglob("*.py"))
        for fn in ast.walk(ast.parse(p.read_text(encoding="utf-8")))
        if isinstance(fn, ast.FunctionDef) and fn.name in _CHECK_NAMES and _seeds_globally(fn)
    ]
    assert "mpinde.metrics.deterministic" in seeded, (
        f"the global-seeding branch is never taken ({seeded}); _seeds_globally may be dead"
    )
    # ...and so must the negative branch.  Without this, `_seeds_globally` could return a
    # constant True -- every module would look reproducible-by-seeding, every `missing` list
    # would be discarded, and the check above would pass on an empty scan.  distributional
    # takes the local-generator route and must never be seen as globally seeded; its
    # `torch.Generator().manual_seed(0)` is exactly the spelling `_seeds_globally` excludes.
    assert "mpinde.metrics.distributional" not in seeded, (
        "metrics.distributional is being read as globally seeded, but it seeds only a local "
        "torch.Generator; _seeds_globally is over-matching and the scan is now toothless"
    )


@pytest.mark.parametrize(
    "module",
    [
        pytest.param(m, marks=pytest.mark.slow) if m in _SLOW else m
        for m in sorted(_RUNNABLE)
    ],
)
def test_selfcheck_exits_zero(module: str) -> None:
    """Run the module's self-check as a subprocess; exit 0 and non-empty stdout.

    ``-W error::UserWarning`` matches the suite's own ``filterwarnings``, so a self-check
    cannot pass while emitting the class of warning that hid the Brownian span bug below.
    """
    proc = subprocess.run(
        [sys.executable, "-W", "error::UserWarning", *_RUNNABLE[module][1]],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert proc.returncode == 0, (
        f"{module} self-check failed (exit {proc.returncode}):\n"
        f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
    )
    assert proc.stdout.strip(), (
        f"{module} exited 0 but printed nothing -- indistinguishable from a module that "
        f"was merely imported. stderr:\n{proc.stderr}"
    )


# ===========================================================================
# The selection itself (H10): `pytest tests` must not be a proper subset
# ===========================================================================

#: The suite was 258 tests when v0.7 opened and may only grow (§8 rule 2). This is
#: the non-vacuity floor for the comparison below -- two empty collections are also equal,
#: and a narrowed ``testpaths`` shrinks *both* selections and so is invisible to equality.
#:
#: RATCHETED 258 -> 345 AT THE CLOSE OF v0.7, which is what turns this from a formality
#: into a live guard.  It was left at 258 while three agents were concurrently adding tests,
#: because a floor equal to a moving count fails spuriously.  They have landed; 345 is the
#: measured full collection on 2026-07-27.  The gap mattered: the recorded Wave-0.7
#: mutation "``conftest`` drops every ``test_solver_order.py`` item" was reported **OPEN**
#: precisely because a uniform deselection hits *both* selections equally, leaving the
#: equality below blind, and 287 still cleared a floor of 258.  At 345 that same mutation
#: fails here.  Still a floor and not an equality, so adding tests never breaks the gate --
#: only removing them does.  Raise it, in the same commit, whenever the suite grows.
#:
#: RATCHETED 345 -> 359 on 2026-07-28, in the same change that added
#: ``tests/test_stage1_pipeline.py`` (12) and the ``git_provenance`` dirty/clean pair in
#: ``tests/test_core.py`` (2).  Measured: ``pytest --collect-only -q`` summed per file = 359.
#:
#: RATCHETED 359 -> 392 at the close of round 1 (2026-07-28), after the round's two writers
#: had landed: the ``em_nll``/``lna`` objectives with their loss tests, and the sigma /
#: stage / table pins in ``tests/test_stage1_pipeline.py``.  Measured with the same command
#: on the same tree the floor ships in: ``pytest --collect-only`` = 392 tests collected, and
#: ``pytest --collect-only -m 'slow or not slow'`` = 392, which is the equality below.
#:
#: RATCHETED 392 -> 430 at the close of round 3 (2026-07-29).  **Rounds 2 and 3 each grew the
#: suite and neither ratcheted this**, so it shipped 32 below the tree it guards -- which is
#: the same defect it exists to catch, in the guard itself: a floor 32 low cannot see a
#: uniform deselection of up to 32 items, and the docstring above calls this constant "the
#: *only* thing standing behind" the equality below.  Measured on the tree it ships in:
#: ``pytest --collect-only`` = 430 and ``-m 'slow or not slow'`` = 430.  Ratchet it in the
#: same change that grows the suite; that is the step both prior rounds skipped.
#:
#: RATCHETED 430 -> 432 (2026-07-29, the Tier-3 Brusselator swap), in the same change that
#: added the two tests: ``test_the_cle_cone_has_no_shape_channel_at_d1`` (the training-free
#: instrument that replaces the retired coupling share) and
#: ``test_the_pilot_scores_each_tier_on_its_own_ic_box`` (the regression for the pilot's
#: silent IC-box misdispatch), then 432 -> 433 for
#: ``test_the_pilot_axis5_residual_is_zero_at_truth_and_positive_off_it``, the
#: calibration for P3's newly-implemented axis-5 arm.  Measured on the tree it ships
#: in: ``pytest tests`` = 433.
_SUITE_FLOOR = 433


def _collect(extra: list[str]) -> set[str]:
    """Node ids from a real pytest collection, run exactly as a user would run it.

    No path argument, so ``testpaths`` applies and this is the honest default invocation.
    A subprocess and not an in-process call: the thing being guarded against is a filter
    living in ``addopts`` / ``conftest``, which only a real startup applies.
    """
    proc = subprocess.run(
        [
            sys.executable, "-m", "pytest",
            "--collect-only", "--color=no", "-p", "no:cacheprovider", *extra,
        ],
        capture_output=True, text=True, cwd=_ROOT, timeout=600, check=False,
    )
    assert proc.returncode == 0, f"collection failed ({extra}):\n{proc.stdout}\n{proc.stderr}"
    return {ln.strip() for ln in proc.stdout.splitlines() if "::" in ln}


def test_the_default_selection_is_the_whole_suite() -> None:
    """``pytest tests`` must select everything ``-m 'slow or not slow'`` selects.

    WHY (H10, v0.7).  ``addopts`` carried ``-m 'not slow'``, so the default invocation
    ran 257 of 258 tests and the deselected one was the only gate coverage
    ``metrics.distributional`` had.  Demonstrated rather than argued: lowering
    ``_w2_exact``'s ``numItermax`` to POT's default left the default selection fully green
    and failed the full one.  Three waves of "the suite is green" were claims about a subset,
    and nobody noticed -- the same shape as ``-p no:randomly`` (plugin absent) and the
    pre-0.6 ``MPINDE_TEST_SEED`` (reseeded, never reordered): a mechanism nobody verified.

    The filter is gone from ``addopts``; this is the guard that it stays gone. It compares
    *collections*, not the ``addopts`` string, so a stray ``-k`` or a second marker filter is
    caught the same way. A deselection hitting both selections equally is invisible to the
    diff but is caught by :data:`_SUITE_FLOOR` since that was ratcheted to the measured suite
    size -- see this module's docstring for the injection both ways. Cost: two collections,
    ~1.6 s each.
    """
    default = _collect([])
    full = _collect(["-m", "slow or not slow"])

    # Non-vacuity: a real, complete collection on both sides. Without this the equality
    # below is satisfiable by two empty sets, and a narrowed testpaths would pass.
    assert len(full) >= _SUITE_FLOOR, f"full selection collected only {len(full)}"
    assert len(default) >= _SUITE_FLOOR, f"default selection collected only {len(default)}"

    missing = full - default
    assert not missing, (
        f"`pytest tests` is a PROPER SUBSET of the gate -- it does not select {sorted(missing)}. "
        "Every 'the suite is green' made with the default invocation is now a claim about "
        "fewer tests than the gate has. Remove the filter from addopts rather than "
        "remembering to name the selection; see this module's docstring."
    )
    assert default == full, f"default selects tests the full selection does not: {default - full}"


# ===========================================================================
# The float32 Brownian-span bug (regression guard for the UserWarning)
# ===========================================================================

_T1 = 0.8  # not representable in float32: float32(0.8) == 0.800000011920929


def _rig(t1: float = _T1) -> tuple[DoubleWell2D, torch.Tensor, torch.Tensor, object]:
    """``(system, z0, float32 grid on [0, t1], bm built for [0, t1])``."""
    system = DoubleWell2D(0.5)
    ts = torch.linspace(0.0, t1, 9, dtype=torch.float32)
    spec = BrownianSpec(size=(4, system.noise_dim), t0=0.0, t1=t1, stream="train", dt=0.02)
    bm = spec.build(seed_everything(1), dtype=torch.float32)
    return system, 0.2 * torch.ones(4, system.state_dim), ts, bm


def test_brownian_span_survives_the_float32_endpoint_round_trip() -> None:
    """No ``UserWarning`` when a float32 observation grid is integrated on a spec-built path.

    The hazard: ``BrownianSpec(t1=0.8)`` declares an exact 0.8, the solver queries
    ``float(ts[-1])`` which for a float32 ``ts`` is ``0.800000011920929``, and torchsde
    *warns and clamps* rather than raising.  ``BrownianSpec.build`` now widens the
    constructed span to the dtype round-trip, so the query is inside it.
    """
    system, z0, ts, bm = _rig()

    # Non-vacuity: the grid really does overshoot the requested endpoint, i.e. this test is
    # standing on the hazard and not next to it.
    overshoot = float(ts[-1]) - _T1
    assert overshoot > 0.0, "float32 round-trip did not overshoot; the test rig is inert"
    assert float(ts[-1]) == 0.800000011920929, float(ts[-1])
    assert bm._end >= float(ts[-1]) > bm._end - 1e-6, (bm._end, float(ts[-1]))

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any warning at all becomes an exception
        out = SDESolver(method="euler", dt=0.02).integrate(system, z0, ts, bm=bm)

    # ...and the integration it performed is a real stochastic one, not a degenerate zero.
    assert out.shape == (9, 4, 2)
    assert torch.isfinite(out).all()
    assert float(out[-1].std()) > 0.0, "paths are identical; no noise was applied"


def test_integrating_past_the_brownian_span_is_rejected() -> None:
    """A grid outside the path's span raises instead of silently losing the noise.

    This is the ``t1 > bm._end`` half of ``SDESolver._check_bm_span``.  The other half,
    ``t0 < bm._start``, is ``test_a_grid_starting_before_the_brownian_span_is_rejected`` in
    ``tests/test_metrics.py`` -- the pair is split across files for ownership reasons recorded
    in the ``NOTE:`` note there.  Neither half shadows the other: each was shown to fail
    on a mutation that deletes only its own side of the ``or``.
    """
    system, z0, _, bm = _rig()
    past = torch.linspace(0.0, 2.0, 9, dtype=torch.float32)  # bm only covers [0, 0.8]

    with pytest.raises(ValueError, match="Brownian path is defined on"):
        SDESolver(method="euler", dt=0.02).integrate(system, z0, past, bm=bm)

    # Same rejection through the antithetic wrapper, which delegates the span.
    with pytest.raises(ValueError, match="Brownian path is defined on"):
        SDESolver(method="euler", dt=0.02).integrate(
            system, z0, past, bm=AntitheticBrownian(bm)
        )

    # Non-vacuity: what the guard prevents is not a warning, it is a *zero* increment.
    # torchsde clamps both query ends to t1, so ta == tb and W is exactly 0 -- the SDE
    # would have integrated as a noiseless ODE past 0.8 with nothing to detect it.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        beyond = bm(1.5, 2.0)
        inside = bm(0.1, 0.3)
    assert torch.count_nonzero(beyond) == 0, beyond
    assert torch.count_nonzero(inside) == inside.numel(), inside  # the query is not dead
