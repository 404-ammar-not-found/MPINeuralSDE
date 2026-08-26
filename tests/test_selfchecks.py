"""Runs the package's module-level ``_selfcheck`` / ``_selftest`` blocks under pytest.

Spec section: §8 recording rule 9 -- a green-suite claim requires a stated seed/order
check; this file adds a second thing that must be stated: which selection.

WHY THIS FILE EXISTS.  Twelve modules carry a runnable self-check (``def _selfcheck()`` /
``def _selftest()``, most behind ``if __name__ == "__main__"``).  ``testpaths = ["tests"]``
means pytest never imports those modules as ``__main__``, so none of that code ran in the
gate: injecting a sign flip into ``metrics.rare_events`` or a detector-threshold change into
``sde.train`` leaves ``pytest tests`` green while ``python -m mpinde.<module>`` exits 1.
Each check is therefore executed here as a subprocess and its exit status is the assertion.

ONE SELECTION.  ``pyproject.toml`` once set ``addopts = "... -m 'not slow'"``, so the default
invocation was a proper subset of the gate (measured: lowering ``_w2_exact``'s ``numItermax``
to POT's default left the default selection green and failed the full one).  The filter is
gone; the ``slow`` marker is kept as an explicit opt-out::

    pytest tests                        # THE GATE; the only run that may be called green
    pytest tests -m 'not slow'          # dev shortcut, NOT the gate

:func:`test_the_default_selection_is_the_whole_suite` collects both selections in
subprocesses and requires them to be the same set, so a differential filter (``addopts``, a
stray ``-k``) fails the gate rather than shrinking it.  A deselection that hits both
selections equally is invisible to that diff and is caught by :data:`_SUITE_FLOOR` instead.
A hook that removes tests and adds at least as many is out of scope for both.

NON-VACUITY.  ``returncode == 0`` on its own is vacuous: a module with no ``__main__`` block
imports and exits 0, and a self-check gutted to ``pass`` also exits 0.  So each run is paired
with: (1) :func:`test_every_selfcheck_module_is_registered`, which discovers the self-check
functions from the source tree by AST and requires the discovered set to equal the registered
one; (2) an ``assert`` count per block that must EQUAL the number in :data:`_RUNNABLE` (a bare
``>= 1`` was measured vacuous: deleting one of ``sde.brownian._selftest``'s five assertions
left this file green); and (3) non-empty stdout from each subprocess.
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
#: ``_rule_selftest`` is reached from ``exp2_pilot._selftest`` and is listed so that its
#: assertions count toward the number below.
_CHECK_NAMES = ("_selfcheck", "_selftest", "_rule_selftest")

#: ``module -> (assert count, interpreter arguments that run its self-check)``.
#:
#: ``mpinde.metrics`` and ``experiments.exp1_sanity`` are invoked with ``-c``: the first is a
#: package (``python -m`` on one needs a ``__main__.py`` it has no other reason to own), the
#: second has no ``__main__`` guard.
#:
#: The number is the ``assert`` count each block carries today, measured by :func:`_discover`,
#: and two tests read it in opposite directions, so it must be kept EXACT:
#: :func:`test_every_selfcheck_module_is_registered` fails if a block drops below it (a
#: self-check rots by having assertions quietly removed) and
#: :func:`test_no_assert_count_floor_has_drifted_below_its_block` fails if a block rises above
#: it (a floor below the true count leaves the difference deletable without failing anything).
#: Change the number in the same commit that changes the block, so the change is reviewed.
_RUNNABLE: dict[str, tuple[int, list[str]]] = {
    "mpinde.experiments.costing": (18, ["-m", "mpinde.experiments.costing"]),
    "mpinde.experiments.exp1_sanity": (
        23,
        ["-c", "from mpinde.experiments.exp1_sanity import _selfcheck; _selfcheck()"],
    ),
    "mpinde.experiments.exp2_pilot": (65, ["-m", "mpinde.experiments.exp2_pilot"]),
    "mpinde.experiments.exp3_full": (38, ["-m", "mpinde.experiments.exp3_full"]),
    "mpinde.experiments.grid": (35, ["-m", "mpinde.experiments.grid"]),
    "mpinde.experiments.power": (55, ["-m", "mpinde.experiments.power"]),
    "mpinde.metrics": (4, ["-c", "from mpinde.metrics import _selfcheck; _selfcheck()"]),
    "mpinde.metrics.deterministic": (10, ["-m", "mpinde.metrics.deterministic"]),
    "mpinde.metrics.distributional": (9, ["-m", "mpinde.metrics.distributional"]),
    "mpinde.metrics.rare_events": (11, ["-m", "mpinde.metrics.rare_events"]),
    "mpinde.sde.brownian": (5, ["-m", "mpinde.sde.brownian"]),
    "mpinde.sde.train": (16, ["-m", "mpinde.sde.train"]),
}

#: Non-vacuity floor for :func:`_discover`: an AST walk that has gone blind returns ``{}``,
#: and ``{} == {}`` would satisfy the registry equality below.  A floor rather than an
#: equality so that a new self-check module is registered (which the equality forces)
#: without this count being a second thing to edit.  Twelve modules carry one today.
_MIN_SELFCHECK_MODULES = 12

#: Self-checks measured above 5 s as a subprocess, marked ``slow`` (which deselects nothing
#: by default; see the module docstring).  The threshold is the rule and the membership is
#: measured from it; do not add a module here to make a run faster.  ``exp2_pilot`` is the
#: expensive one (~140 s): its self-check trains a real 8-run pilot.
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

    ``>=`` is the right predicate for the gate (a deleted assertion fails), but it is silently
    permissive upward: when a block is thickened and the number here is not re-recorded, the
    margin between them becomes deletable without failing anything.  A floor of 13 on an
    18-assertion block guards 13 assertions and licenses the removal of five.  The cost is
    that thickening a self-check fails this test until the number is bumped, deliberately:
    ``_RUNNABLE`` documents what each block guarantees, and documentation allowed to drift
    guarantees nothing.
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

    :func:`test_selfcheck_exits_zero` gates the exit status and
    :func:`test_every_selfcheck_module_is_registered` gates the block's contents (the assert
    count).  Nothing gated that the block is still reached: ``exit 0`` plus non-empty stdout
    is satisfiable by a bare ``print``, so replacing ``_selftest()`` in the ``__main__`` guard
    with ``print("selftest OK")`` disconnects every assertion in the module and leaves the
    suite green.  Same AST technique as the rest of this file.
    """
    entrypoints = {m: _calls_in(_entrypoint(m)) for m in _RUNNABLE}
    assert len(entrypoints) >= _MIN_SELFCHECK_MODULES, sorted(entrypoints)
    for module, called in entrypoints.items():
        assert called & set(_CHECK_NAMES), (
            f"{module}'s entrypoint calls {sorted(called)} -- none of {_CHECK_NAMES}. The "
            f"block still exists and still exits 0, but the self-check no longer runs."
        )

    # Non-vacuity, both branches.  A detector that returned a constant non-empty set would
    # pass every assertion above, so it is shown refusing the print-only mutation...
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

    A ``python -m`` subprocess never seeds the global RNG, so a self-check call that omits
    ``generator=`` is irreproducible run to run.  The case this was built for (an entropic W2
    estimator whose bootstrap resampled from the global RNG and whose iteration count was
    heavy-tailed, so the module exited non-zero in 3 of 8 runs) has since been deleted; the
    gate is kept because it is static, free and generic over every estimator call.
    :func:`test_selfcheck_exits_zero` catches the same mutation only on the unlucky draws.
    """
    offenders, _ = _selfcheck_rng_scan()
    assert not offenders, (
        f"self-check calls that fall back to the global RNG: {offenders}. A `python -m` "
        "self-check never seeds the global RNG, so these are irreproducible run to run. "
        "Fix by passing the local generator, or by seeding the global RNG at the top of "
        "the block (which is what metrics.deterministic does)."
    )


#: Generator-passing self-check calls in the tree: all 8 are in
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
# The selection itself: `pytest tests` must not be a proper subset
# ===========================================================================

#: Non-vacuity floor for the comparison below (§8 rule 2: the suite may only grow).  Two
#: empty collections are also equal, and a narrowed ``testpaths`` or a hook that drops items
#: from every selection shrinks *both* sides and so is invisible to the equality; this floor
#: is the only thing standing behind it.  A floor and not an equality, so adding tests never
#: breaks the gate; raise it, in the same commit, whenever the suite grows, and keep it equal
#: to ``tests/test_conftest_ordering.py::_MIN_COLLECTED``.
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

    ``addopts`` once carried ``-m 'not slow'``, so the default invocation ran 257 of 258
    tests and the deselected one was the only gate coverage ``metrics.distributional`` had.
    The filter is gone; this is the guard that it stays gone.  It compares *collections*, not
    the ``addopts`` string, so a stray ``-k`` or a second marker filter is caught the same
    way.  A deselection hitting both selections equally is invisible to the diff and is
    caught by :data:`_SUITE_FLOOR`.  Cost: two collections, ~1.6 s each.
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
