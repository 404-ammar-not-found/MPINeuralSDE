"""Cross-module seams.  Everything here spans files that had different authors.

Spec section: §7 (repository architecture) and §2 "Core gates" -- this file guards the
*contract*, not any single module's mathematics.  The per-module maths lives in
``test_systems_symbolic.py`` / ``test_derivations.py`` / ``test_cle.py``, the solver orders
in ``test_solver_order.py``, and the two headline gates in ``test_gate1_ou.py`` /
``test_gate2_limit.py``.

Why a separate file: the modules were written concurrently against ``core/protocols.py``,
and the failure mode that survives a fully green per-module suite is *drift between* them
-- a shape convention obeyed on one side of a seam and not the other, a config field the
model ignores, a protocol that no implementation actually satisfies.  Each test below
failed, or would have gone unnoticed, at integration time.
"""

from __future__ import annotations

import dataclasses
import functools
import importlib
import pkgutil
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from unittest import mock

import pytest
import torch

import mpinde
import mpinde.ode.train as ode_train
import mpinde.sde.train as sde_train
from mpinde.core.config import CoreConfig, EvalConfig, ODEConfig, RunConfig, SDEConfig
from mpinde.core.ledger import open_run
from mpinde.core.protocols import Solver
from mpinde.core.seeding import seed_everything
from mpinde.ode.losses import l1_penalty
from mpinde.ode.model import MPINeuralODE, structured_oracle
from mpinde.ode.solvers import ODESolver
from mpinde.ode.train import METHODS, _mic_rollout, train
from mpinde.sde.brownian import BrownianSpec
from mpinde.sde.model import MPINeuralSDE
from mpinde.sde.solvers import SDESolver
from mpinde.systems.ode.fitzhugh_nagumo import FitzHughNagumo
from mpinde.systems.ode.lorenz63 import Lorenz63
from mpinde.systems.ode.pendulum import Pendulum, StochasticPendulum
from mpinde.systems.sde.double_well_2d import DoubleWell2D

# ---------------------------------------------------------------------------
# The package as a whole
# ---------------------------------------------------------------------------


def test_every_module_imports() -> None:
    """A module no test imports can still break the package for everyone.

    ``core/nets.py``, ``ode/model.py`` and ``systems/ode/lorenz63.py`` had no importer in
    the per-module suite; a syntax or circular-import error in any of them would have been
    invisible until the first experiment script.
    """
    failures = []
    for mod in pkgutil.walk_packages(mpinde.__path__, "mpinde."):
        try:
            importlib.import_module(mod.name)
        except Exception as exc:  # the failure *is* the result
            failures.append(f"{mod.name}: {exc!r}")
    assert not failures, "modules failed to import:\n" + "\n".join(failures)


# ---------------------------------------------------------------------------
# The DynamicalSystem contract, statically
# ---------------------------------------------------------------------------

# ``mypy`` on a probe module, not an ``isinstance`` check.  ``DynamicalSystem`` is
# ``runtime_checkable``, which verifies attribute *presence* and nothing else, so the
# variance bug this guards against is invisible to every runtime assertion in the repo:
# declaring ``state_dim: int`` (a *settable* protocol variable) while ``BaseSystem``
# implements it as a read-only ``@property`` made mypy reject every system in the repo as
# a ``DynamicalSystem`` while ``isinstance`` kept returning True.  Three modules
# independently grew a local workaround before anyone noticed.  Measured: 8 mypy errors
# with the mutable declaration, 0 with the read-only one.
_PROBE = """
from mpinde.core.protocols import DynamicalSystem
from mpinde.metrics.deterministic import ConservativeSystem
from mpinde.ode.model import MPINeuralODE
from mpinde.sde.model import MPINeuralSDE
from mpinde.systems.ode.pendulum import Pendulum, StochasticPendulum
from mpinde.systems.sde.chemical_langevin import Schlogl
from mpinde.systems.sde.double_well_2d import DoubleWell2D


def takes(s: DynamicalSystem) -> int:
    return s.state_dim


def takes_conservative(s: ConservativeSystem) -> int:
    return s.state_dim


takes(Pendulum())
takes(StochasticPendulum(0.1))
takes(DoubleWell2D())
takes(Schlogl())
takes(MPINeuralSDE())
takes(MPINeuralODE(2))
takes_conservative(Pendulum())
takes_conservative(StochasticPendulum(0.1))
"""


def test_every_system_statically_satisfies_the_dynamicalsystem_protocol(tmp_path) -> None:
    """``BaseSystem`` subclasses must type-check as ``DynamicalSystem``, not merely pass
    ``isinstance``.

    Also pins PEP 561: without ``src/mpinde/py.typed`` mypy skips an installed ``mpinde``
    as untyped, and this probe would pass by checking nothing.
    """
    probe = tmp_path / "probe.py"
    probe.write_text(textwrap.dedent(_PROBE))
    out = subprocess.run(
        [sys.executable, "-m", "mypy", "--python-version", "3.12", "--follow-imports=silent",
         str(probe)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert "missing library stubs or py.typed" not in out.stdout, (
        "mpinde is being treated as untyped -- src/mpinde/py.typed is missing or not "
        f"installed, so this test checks nothing:\n{out.stdout}"
    )
    assert out.returncode == 0, out.stdout + out.stderr


# ---------------------------------------------------------------------------
# Convention 1 across both stacks
# ---------------------------------------------------------------------------


def test_both_solvers_satisfy_the_solver_protocol_and_convention_1() -> None:
    """One system, both stacks, same ``(T, B, D)`` and same bit-exact ``out[0] == z0``.

    The ODE and SDE solvers were written by different authors against the same prose.  A
    transpose on one side only is exactly the asymmetry ``core/protocols.py`` Convention 1
    exists to forbid, and it would not show up in either module's own tests.
    """
    assert isinstance(ODESolver(), Solver)
    assert isinstance(SDESolver(), Solver)

    ctx = seed_everything(0)
    system = StochasticPendulum(0.1)  # one object, integrated by both stacks
    z0 = torch.tensor([[1.0, 0.0], [0.5, -0.2], [0.0, 1.0]])
    ts = torch.linspace(0.0, 0.5, 6)

    ode_path = ODESolver("rk4", step_size=0.01).integrate(system, z0, ts, drift_only=True)
    bm = ctx.brownian((z0.shape[0], system.noise_dim), float(ts[0]), float(ts[-1]))
    sde_path = SDESolver(dt=0.01).integrate(system, z0, ts, bm=bm)

    for name, path in (("ode", ode_path), ("sde", sde_path)):
        assert path.shape == (ts.numel(), z0.shape[0], system.state_dim), name
        assert torch.equal(path[0], z0), f"{name}: out[0] must be z0 bit-exactly"


def test_ode_solver_refuses_to_silently_drop_the_diffusion() -> None:
    """Integrating an SDE as an ODE must be opt-in, across the module boundary."""
    with pytest.raises(TypeError, match="stochastic"):
        ODESolver().integrate(StochasticPendulum(0.1), torch.zeros(2, 2), torch.linspace(0, 1, 3))


# ---------------------------------------------------------------------------
# Config <-> model: a field that the model ignores is a §8.1 traceability break
# ---------------------------------------------------------------------------


def test_zero_diffusion_travels_through_the_config_hash() -> None:
    """The sigma -> 0 gate model and its stochastic twin must not share a run directory.

    ``zero_diffusion`` used to be a ``from_config`` keyword only, so both runs hashed
    identically and ``core.ledger.run_dir_for`` put them in the same directory -- the two
    would be indistinguishable in the ledger afterwards.
    """
    cfg = RunConfig(core=CoreConfig(state_dim=2))
    gate = dataclasses.replace(cfg, sde=dataclasses.replace(cfg.sde, zero_diffusion=True))

    assert cfg.config_hash() != gate.config_hash()
    assert cfg.run_dir() != gate.run_dir()

    z = torch.randn(4, 2, generator=seed_everything(0).fork("probe"))  # §8 rule 4
    assert MPINeuralSDE.from_config(cfg).diffusion(torch.tensor(0.0), z).abs().sum() > 0
    assert torch.equal(
        MPINeuralSDE.from_config(gate).diffusion(torch.tensor(0.0), z), torch.zeros(4, 2)
    )


def test_config_rejects_an_ic_sampler_name_nothing_implements() -> None:
    """``ic_sampler`` names the §4 F10 curriculum in the ledger; a typo must not be a run."""
    with pytest.raises(ValueError, match="ic_sampler"):
        CoreConfig(ic_sampler="unifrom")  # type: ignore[arg-type]


def test_config_round_trips_through_json_with_the_same_hash() -> None:
    """§8.1: the config reloaded from a run directory must name that same run directory."""
    import json

    cfg = RunConfig(name="probe", sde=SDEConfig(zero_diffusion=True), ode=ODEConfig(adjoint=True))
    assert RunConfig.from_dict(json.loads(cfg.to_json())).config_hash() == cfg.config_hash()


# ---------------------------------------------------------------------------
# The ODE training seam: config -> ic_samplers -> model -> solver -> losses
# ---------------------------------------------------------------------------


def _tiny(**core: object) -> RunConfig:
    """A budget small enough to run all five methods in seconds on one CPU core.

    ``t1``/``dt_obs`` give ``n_obs = 5``, i.e. 4 observation intervals, which is the
    smallest grid that divides into ``mic_num_segments = 4`` (``CoreConfig.n_segments_ok``).
    """
    return RunConfig(
        core=CoreConfig(
            epochs=2, mic_batch=4, t1=1.0, dt_obs=0.25, hidden=8, layers=2,
            ic_low=(-1.0, -1.0), ic_high=(1.0, 1.0), **core,  # type: ignore[arg-type]
        ),
        ode=ODEConfig(solver="rk4", rtol=1e-6, atol=1e-6),
        eval=dataclasses.replace(RunConfig().eval, n_ics=4),
    )


def test_mic_rollout_targets_the_true_state_at_the_next_segment_boundary() -> None:
    """``_mic_rollout`` is the ONLY production site choosing the ``L_cont`` target.

    §2 is explicit that segment ``k``'s end is penalised against the true state **at the
    next segment start**, not against the detached MIC initial condition and not against
    the state one grid point earlier.  That index has three independent transcriptions in
    this repo (``ode/train.py``, ``ode/losses.py``'s docstring, the specification) and until this
    test none of them was checked against what ``train()`` actually builds:
    ``grep -rn "_mic_rollout\\|true_starts" tests/`` returned nothing.

    Measured cost of the undetected off-by-one on this fixture (pendulum, 41-point grid,
    ``K = 4``, ``dt_obs = 0.1``): the boundary states move by ``0.1633`` in max-norm and
    ``L_cont`` reads ``1.2092`` instead of ``1.1306`` -- a 6.5% error in a loss term, with
    every test still green.  Mutating ``gt[(k + 1) * seg_len]`` to
    ``gt[(k + 1) * seg_len - 1]`` left the 209-test suite 209/209 passing.

    **The grid matters.**  ``_tiny()`` gives ``n_obs = 5`` and hence ``seg_len = 1``, where
    ``(k+1)*seg_len - 1 == k*seg_len`` is the segment's own launch state and the two loss
    terms are numerically close -- the bug is invisible by construction.  This test uses
    ``seg_len = 10`` and asserts that below, so a future edit to the grid cannot quietly
    make it degenerate again.
    """
    system = Pendulum()
    solver = ODESolver("rk4", step_size=0.05)
    ts = torch.linspace(0.0, 4.0, 41)  # 40 intervals / K=4 -> seg_len = 10
    n_segments = 4
    seg_len = (ts.numel() - 1) // n_segments
    assert seg_len >= 4, "degenerate segment length: the off-by-one would be invisible"

    torch.manual_seed(0)
    model = MPINeuralODE(2, hidden=8, layers=2)
    z0 = torch.tensor([[1.0, 0.0], [0.5, -0.3], [-1.2, 0.4], [2.0, 0.1]])
    gt = solver.integrate(system, z0, ts)

    pred, seg_ends, true_starts = _mic_rollout(model, solver, z0, ts, gt, n_segments)

    # 1. The continuity target is the true state at the NEXT segment start, exactly.
    assert torch.equal(
        true_starts, torch.stack([gt[(k + 1) * seg_len] for k in range(n_segments - 1)])
    )
    # 2. The prediction is reassembled onto the observation grid, starting at z0.
    assert pred.shape == gt.shape
    assert torch.equal(pred[0], z0)
    # 3. ...and the stacked segment ends sit at those same grid indices, so `seg_ends` and
    #    `true_starts` are compared at matching times rather than merely matching shapes.
    assert torch.equal(seg_ends, pred[[(k + 1) * seg_len for k in range(n_segments - 1)]])

    # Non-vacuity: every assertion above would also hold for a target that is degenerate.
    # Both wrong choices §2 names must be measurably different from the right one here.
    off_by_one = torch.stack([gt[(k + 1) * seg_len - 1] for k in range(n_segments - 1)])
    launch = torch.stack([gt[k * seg_len] for k in range(n_segments - 1)])
    assert float((true_starts - off_by_one).abs().max()) > 1e-2  # measured 0.1633
    assert float((true_starts - launch).abs().max()) > 1e-2  # measured 1.5557


class _LaunchRecorder:
    """Duck-typed solver wrapper recording the state each MIC segment is launched from.

    ``_mic_rollout`` touches its solver only through ``integrate``, on both stacks, so this
    needs no base class and no mock: it is the seam itself.  ``**kwargs`` carries the SDE
    stack's ``bm=`` through untouched -- dropping it would silently give every segment a
    fresh Brownian path and break the CRN the pathwise loss rests on (§4 F6).
    """

    def __init__(self, inner: object) -> None:
        self.inner = inner
        self.launches: list[torch.Tensor] = []

    def integrate(self, model, z0, ts, **kwargs):
        self.launches.append(z0.detach().clone())
        return self.inner.integrate(model, z0, ts, **kwargs)  # type: ignore[attr-defined]


def test_the_two_stacks_launch_mic_segments_from_different_states_by_design() -> None:
    """The ODE and SDE MIC arms are **not the same estimator**, and nothing said so.

    ``ode.train._mic_rollout`` launches segment ``k`` from ``seg[-1].detach()`` -- the model's
    own previous endpoint, i.e. genuine multiple shooting.  ``sde.train._mic_rollout`` launches
    it from ``gt[lo].detach()`` -- the *true* boundary state, i.e. teacher forcing.  Both are
    argued in their own docstrings (under noise the model's endpoint is one draw from a
    distribution, so launching from it compounds sampling error), so this test does not
    dispute either.  It pins the divergence, because nothing did:

    * ``tests/test_integration.py::test_mic_rollout_targets_the_true_state_at_the_next_
      segment_boundary`` and its SDE twin both check the ``L_cont`` *target*, which the two
      stacks agree on; neither reads a launch state.
    * Gate 2's ``test_mic_continuity_terms_of_the_two_stacks_coincide`` re-derives boundaries
      in the test body and compares two loss *functions* on tensors the test built, so it
      never calls either rollout.

    Consequence, and why this is not bookkeeping: a §6 ablation row that reads "MIC on" on
    one stack and "MIC on" on the other is comparing multiple shooting against teacher
    forcing.  §8.9 equal treatment is a claim about what the rows mean, and the two MIC arms
    mean different things.  Whichever way that is resolved, it must be resolved deliberately
    -- this assertion is what makes a silent change of either rule fail rather than quietly
    re-converge the two.

    No tolerance is used anywhere: both rules are asserted **bitwise**, and the non-vacuity
    legs assert only that the two candidate launch states are not the same tensor.  Measured
    2026-07-28 for scale, max-norm over the batch at each interface -- ODE, distance from the
    launch it uses to the true boundary it does not: ``0.9182 / 1.6503 / 2.5957``; SDE,
    distance from the true boundary it uses to its own previous endpoint: ``0.3572 / 0.3673 /
    0.0991``.  Neither stack is anywhere near the other's rule.
    """
    # -- ODE arm: the rig of the boundary test above, so the two cannot drift apart.
    system = Pendulum()
    solver = ODESolver("rk4", step_size=0.05)
    ts = torch.linspace(0.0, 4.0, 41)
    n_segments = 4
    seg_len = (ts.numel() - 1) // n_segments
    torch.manual_seed(0)
    model = MPINeuralODE(2, hidden=8, layers=2)
    z0 = torch.tensor([[1.0, 0.0], [0.5, -0.3], [-1.2, 0.4], [2.0, 0.1]])
    gt = solver.integrate(system, z0, ts)

    rec = _LaunchRecorder(solver)
    _, seg_ends, _ = _mic_rollout(model, rec, z0, ts, gt, n_segments)

    assert len(rec.launches) == n_segments
    assert torch.equal(rec.launches[0], z0)
    for k in range(1, n_segments):
        assert torch.equal(rec.launches[k], seg_ends[k - 1].detach()), (
            f"ODE segment {k} no longer launches from the model's own previous endpoint; "
            "ode.train._mic_rollout is what makes this multiple shooting rather than teacher "
            "forcing, and L_cont is the only thing tying the segments together"
        )
        assert not torch.equal(rec.launches[k], gt[k * seg_len]), (
            f"ODE segment {k} launches from the TRUE boundary state -- the ODE stack has "
            "silently become the SDE stack's rule; the two arms are now the same estimator "
            "and nothing else in the suite would notice"
        )
        assert not rec.launches[k].requires_grad  # the detach is the point of the method

    # -- SDE arm: the rig of tests/test_sde_train.py::_rollout_rig, same reason.
    ctx = seed_everything(0, device="cpu")
    sde_system = DoubleWell2D(0.2)
    sde_solver = SDESolver(method="euler", dt=0.02)
    sde_ts = torch.linspace(0.0, 0.8, 9)
    sde_seg_len = (sde_ts.numel() - 1) // n_segments
    net = MPINeuralSDE(2, hidden=16, layers=2, g_hidden=16, g_layers=2)
    sde_z0 = torch.tensor([[0.3, 0.2], [-0.4, 0.1], [0.5, -0.5], [-0.2, -0.3]])
    bm = BrownianSpec(
        size=(sde_z0.shape[0], sde_system.noise_dim), t0=0.0, t1=0.8, dt=0.02
    ).build(ctx)
    with torch.no_grad():
        sde_gt = sde_solver.integrate(sde_system, sde_z0, sde_ts, bm=bm)

    sde_rec = _LaunchRecorder(sde_solver)
    _, sde_seg_ends, _ = sde_train._mic_rollout(
        net, sde_rec, sde_z0, sde_ts, sde_gt, n_segments, bm
    )

    assert len(sde_rec.launches) == n_segments
    assert torch.equal(sde_rec.launches[0], sde_z0)
    for k in range(1, n_segments):
        assert torch.equal(sde_rec.launches[k], sde_gt[k * sde_seg_len]), (
            f"SDE segment {k} no longer launches from the true boundary state "
            "(sde.train._mic_rollout). If this is now `seg[-1].detach()`, the two stacks have "
            "converged on the ODE rule and the SDE arm's stated reason for differing -- the "
            "model's endpoint is one draw, so launching from it compounds sampling error -- "
            "has been discarded without a decision"
        )
        assert not torch.equal(sde_rec.launches[k], sde_seg_ends[k - 1].detach()), (
            f"SDE segment {k} launches from the model's own previous endpoint"
        )
        assert not sde_rec.launches[k].requires_grad


@pytest.mark.parametrize("method", METHODS)
def test_ode_train_runs_end_to_end_for_every_method(method: str) -> None:
    """``ode/train.py`` is the only module that touches every other ODE module at once.

    It had no test: each of ``core.ic_samplers``, ``ode.losses``, ``ode.solvers`` and
    ``ode.model`` was covered alone.  This asserts the wiring, not the learning -- two
    epochs cannot and should not be asked to reduce a loss.
    """
    cfg = _tiny()
    system = FitzHughNagumo()
    model = structured_oracle(system, ["a", "b"]) if method == "Structured" else None
    result = train(method, system, cfg, model=model)

    assert len(result.history) == cfg.core.epochs
    assert result.n_nonfinite_skipped == 0
    assert torch.isfinite(torch.tensor(result.best_val_mse))
    assert set(result.best_state) == set(result.model.state_dict())
    result.load_best()  # the checkpoint must fit the model it came from


def test_ode_train_is_deterministic_given_a_seed() -> None:
    """§8 rule 4, across the whole training stack rather than one RNG call."""
    a = train("MPINODE", FitzHughNagumo(), _tiny(), )
    b = train("MPINODE", FitzHughNagumo(), _tiny())
    c = train("MPINODE", FitzHughNagumo(), _tiny(seed=43))
    assert a.best_val_mse == b.best_val_mse
    assert a.best_val_mse != c.best_val_mse


def test_ode_train_rejects_a_stochastic_ground_truth() -> None:
    """Targets integrated from an SDE with ``g dW`` dropped would look valid and not be."""
    with pytest.raises(TypeError, match="stochastic"):
        train("NN", StochasticPendulum(0.1), _tiny())


def test_physics_and_continuity_terms_switch_on_exactly_with_the_method() -> None:
    """The two booleans of §2 must be visible in the loss decomposition, not just the name.

    A method whose physics term is silently zero is the §9 "ablation that ablates nothing"
    failure: the run completes, the table has a number, and the row means nothing.

    STRENGTHENED (recorded because §8 rule 2 forbids the opposite move).  This
    read ``terms[m]["phys"] == 0.0`` for the off methods, which is satisfied *both* by "NN
    never formed a physics term" and by "PINN formed one and it died" -- the exact ambiguity
    the §6 grid cannot tolerate, since the grid is read back out of this history.  ``"phys"
    not in`` is strictly stronger: a dead-but-present term passes ``== 0.0`` and fails this.
    ``ode/losses.py::MPINeuralODELoss.__call__`` was changed to omit an unsupplied key,
    matching what the SDE stack already did.
    """
    system, cfg = FitzHughNagumo(), _tiny()
    terms = {
        m: train(m, system, cfg).history[0]
        for m in ("NN", "PINN", "MIC", "MPINODE")
    }
    # Non-vacuity: the ledger is not empty for anyone, and the always-on terms are always on.
    for m, row in terms.items():
        assert row["data"] > 0.0, m
        assert row["reg"] > 0.0, m
    for m in ("NN", "MIC"):
        assert "phys" not in terms[m], (m, terms[m])
    for m in ("PINN", "MPINODE"):
        assert terms[m]["phys"] > 0.0, m
    for m in ("NN", "PINN"):
        assert "cont" not in terms[m], (m, terms[m])
    for m in ("MIC", "MPINODE"):
        assert terms[m]["cont"] > 0.0, m


def test_the_truth_initialised_structured_oracle_stays_at_truth_with_l1_exempted() -> None:
    """FIXED DEFECT, inverted rather than deleted -- docs/design-decisions.md **D15** (was **O9**).

    Was ``test_the_truth_initialised_structured_oracle_is_walked_away_from_truth_by_l1``;
    same fixture, same 40-epoch budget, opposite assertion.

    THE DEFECT, AND THE NUMBERS IT WAS FIXED AGAINST.  This is the blind cell the
    loss-term class guard cannot see, and it is worth a test of its own precisely *because*
    the guard is blind there.  ``structured_oracle`` initialises its free scalars **at the
    system's own buffer values**, so at epoch 0 the oracle *is* the true system: ``pred ==
    gt`` bit-exactly, ``L_data`` is exactly ``0.0`` with a gradient of exactly ``0.0``.  With
    ``L_data`` flat, the **only** force on the oracle was ``lambda_reg * d||theta||_1``, and
    L1 pulls a physical constant toward **zero** -- away from the truth it started on, so
    §9's "ceiling for reference" degraded monotonically with the epoch budget.  Measured
    2026-07-27 and re-measured 2026-07-28 before the fix (FitzHughNagumo, ``a = 0.7``,
    ``b = 0.8``, 40 epochs, seed 42): ``|a - truth| 0 -> 2.384e-3``, ``|b - truth| 0 ->
    1.220e-2``, ``val_mse 2.212e-9 -> 5.593e-8`` (25.3x worse), ``L_reg 1.5 -> 1.4854`` --
    the run was minimising the penalty and nothing else.

    THE FIX (D15, option (a)).  ``ode/train.py`` passes ``reg=None`` for ``"Structured"``:
    L1 is a sparsity prior sized for the 33k-parameter network, and on four physical
    constants it is a shrink-to-zero bias.  Measured after, same fixture: both distances to
    truth are **identically 0.0** and ``val_mse`` is identically ``0.0`` at every one of the
    40 epochs.

    NO TOLERANCE IS FITTED HERE.  Every anchor is exact rather than approximate: the
    distance to truth is compared with ``torch.equal`` against the system's own buffers, and
    ``val_mse`` is compared with ``== 0.0``.  A single ULP of drift in any parameter fails
    this test; nothing is rounded away.

    THIS TEST IS THE RE-INTRODUCTION DETECTOR.  Deleting the ``method == "Structured"`` guard
    in ``ode/train.py`` fails legs 2, 3 and 4 below.  Its mirror -- that L1 is still ON for
    the four neural methods, at value ``12.2503`` and ``||grad|| = 5.65685`` -- is pinned by
    ``test_every_active_loss_term_is_nonzero_and_carries_gradient``.
    """
    system = FitzHughNagumo()
    truth = {n: b.clone() for n, b in system.named_buffers(recurse=False) if n in ("a", "b")}
    assert set(truth) == {"a", "b"}, truth  # non-vacuity: the buffers we compare against exist

    cfg = dataclasses.replace(_tiny(), core=dataclasses.replace(_tiny().core, epochs=40))
    oracle = structured_oracle(system, ["a", "b"])
    params = dict(oracle.named_parameters())
    assert set(params) == {"a", "b"}, params           # non-vacuity: there is something to move
    for n, p in params.items():
        assert torch.equal(p.detach(), truth[n]), n    # the premise: initialised AT the truth
    # Non-vacuity for the whole test: there IS a penalty to have exempted.  If ||theta||_1
    # were 0 the oracle would sit at an L1 minimum and stay put for the wrong reason.
    assert float(l1_penalty(oracle).detach()) == pytest.approx(1.5), l1_penalty(oracle)

    # The epoch-0 forces, read at the real objective boundary.
    captured: dict[str, object] = {}

    class _Spy(ode_train.MPINeuralODELoss):
        def __call__(self, data, phys=None, cont=None, reg=None):
            if not captured:
                captured["data"] = float(data.detach())
                captured["reg"] = reg
                # Non-vacuity: the weight is still on, so it is the TERM that is exempted
                # and not a lambda someone zeroed -- those two have different blast radii.
                assert self.lambda_reg > 0.0, "lambda_reg is off; this test would be vacuous"
            return super().__call__(data, phys, cont, reg)

    with mock.patch.object(ode_train, "MPINeuralODELoss", _Spy):
        result = ode_train.train("Structured", system, cfg, model=oracle)

    # 1. L_data is still dead at truth-init: no value and, therefore, no force.  Unchanged
    #    by the fix, and the premise that makes L1 the *only* force if it is present.
    assert captured["data"] == 0.0, captured
    # 2. L1 never reaches the objective for this method -- ABSENT, not present-and-zero.
    assert captured["reg"] is None, captured

    # 3. So the oracle does not move: bit-exact equality with the system's own buffers.
    for n, p in result.model.named_parameters():
        assert torch.equal(p.detach(), truth[n]), (n, float(p.detach()), float(truth[n]))

    # 4. ...and the §9 ceiling no longer decays with the epoch budget: exactly zero
    #    validation error at every epoch, not merely a non-increasing one.
    assert {h["val_mse"] for h in result.history} == {0.0}, result.history[-1]
    assert all("reg" not in h for h in result.history), result.history[0]
    # Non-vacuity for 3 and 4: the run must have actually run.
    assert len(result.history) == cfg.core.epochs == 40


def test_structured_oracle_promotes_buffers_without_retranscribing_the_drift() -> None:
    """The oracle must be built *from* the system, so the two cannot disagree."""
    system = Lorenz63()
    oracle = structured_oracle(system, ["sigma", "rho", "beta"], init={"rho": 24.0})

    assert {n for n, _ in oracle.named_parameters()} == {"sigma", "rho", "beta"}
    assert float(oracle.rho.detach()) == 24.0
    gen = seed_everything(0).fork("probe")  # §8 rule 4: no unseeded input in the suite
    t, z = torch.tensor(0.0), torch.randn(5, 3, generator=gen)
    with torch.no_grad():  # at the true scalars the oracle *is* the system
        truth = structured_oracle(system, ["sigma"])
        assert torch.allclose(truth.drift(t, z), system.drift(t, z))
    assert oracle is not system and not torch.allclose(oracle.drift(t, z), system.drift(t, z))


def test_published_ode_architecture_is_the_four_layer_net() -> None:
    """§2 quotes "~67k params" for 3 hidden layers x 128; the net that shape gives is 33,666.

    Measured here rather than asserted from the specification: 66,690 is the *six*-Linear-layer
    net.  Pinned so the architecture cannot drift to match the prose.
    """
    counts = {
        n: sum(p.numel() for p in MPINeuralODE(2, hidden=128, layers=n).parameters())
        for n in (4, 5, 6)
    }
    assert counts == {4: 33_666, 5: 50_178, 6: 66_690}


def test_ode_and_sde_stacks_agree_on_the_shared_drift_network() -> None:
    """``MPINeuralODE`` and ``MPINeuralSDE``'s drift are the same ``core.nets.MLPField``.

    If they ever diverge, every ODE<->SDE comparison in the paper compares two
    architectures while claiming to compare two methods.
    """
    torch.manual_seed(0)
    ode = MPINeuralODE(2, hidden=16, layers=3)
    torch.manual_seed(0)
    sde = MPINeuralSDE(2, hidden=16, layers=3)

    # Through the repo helper rather than the ambient global RNG: the two manual_seed
    # calls above are consumed by the constructors, so `torch.randn` here would depend on
    # how much randomness those happened to draw (§8 rule 4).
    t, z = torch.tensor(0.0), torch.randn(7, 2, generator=seed_everything(0).fork("probe"))
    assert torch.equal(ode.drift(t, z), sde.drift(t, z))


def test_pendulum_cannot_build_a_structured_oracle() -> None:
    """Documented limitation, pinned: ``Pendulum`` registers no buffers, so ``Structured``
    is not available on the Gate-2 fixture.  A future ``omega_sq`` buffer should flip this
    test, not surprise the caller mid-run."""
    with pytest.raises(ValueError, match="param_names is empty"):
        structured_oracle(Pendulum(), [])
    with pytest.raises(KeyError):
        structured_oracle(Pendulum(), ["omega_sq"])


# ---------------------------------------------------------------------------
# The loss-term class guard: every ACTIVE term is live, every INACTIVE term is absent
# ---------------------------------------------------------------------------
#
# WHY THIS IS PARAMETRISED RATHER THAN N HAND-WRITTEN TESTS.  One defect has now shipped
# three times -- M4a in ``ode/train.py``, N2 in ``sde/_mic_rollout``, H1 in ``sde/_terms`` --
# and each fix closed the *instance* it was handed while the next site stayed open.  The
# shape of it is always the same: a loss term is formed against a target that is detached,
# degenerate or off-by-one, the term collapses to a number with **no gradient**, the method
# silently degrades and every loss curve still looks plausible.  A per-site test cannot close
# a class; this enumerates the sites instead.
#
# EVERY SITE IN ``src/mpinde/{ode,sde}/train.py`` AND ``src/mpinde/{ode,sde}/losses/`` WHERE
# A LOSS TERM IS FORMED FROM A TARGET (the §2 "against the true state at the next segment
# start, **not** the detached MIC initial condition" rule and its siblings):
#
#   ode.train.train              trajectory_mse(pred, gt)                 -> data  [detach]
#   ode.train.train              physics_residual(net.drift, phys.drift)  -> phys  [degenerate]
#   ode.train.train              continuity_residual(seg_ends, ...)       -> cont  [detach]
#   ode.train.train              l1_penalty(net)                          -> reg   [detach]
#   ode.train._mic_rollout       true_starts = gt[(k + 1) * seg_len]      -> cont  [off-by-one]
#   ode.train._mic_rollout       next_ic = seg[-1].detach()               -> (detach is CORRECT:
#                                                                            it cuts the backward
#                                                                            pass; §2)
#   ode.losses.trajectory_mse    F.mse_loss(pred, true)                   -> data  [detach]
#   ode.losses.physics_residual  with no_grad: target = f_phys(...)       -> phys  [degenerate]
#   ode.losses.continuity_residual F.mse_loss(seg_ends, true_starts)      -> cont  [detach]
#   ode.losses.MPINeuralODELoss  __call__: None -> key absent             -> OFF vs SILENTLY ZERO
#                                (was `None -> zero` once; the ledger it feeds could not tell
#                                 "physics off" from "physics dead".  Now omits, as the SDE
#                                 stack does.)
#   sde.train._terms             data_loss(pred, gt)                      -> data  [detach]
#   sde.train._terms             phys_loss(net.drift, pred, gt)           -> phys  [degenerate]
#   sde.train._terms             cont_loss(seg_ends, true_starts)         -> cont  [detach]  <- H1
#   sde.train._terms             l1_penalty(net)                          -> reg   [detach]
#   sde.train._mic_rollout       true_starts = gt[(k + 1) * seg_len]      -> cont  [off-by-one]
#   sde.train._terms             `if cont is not None` -> key absent      -> OFF vs SILENTLY ZERO
#   sde.train._mic_rollout       start = gt[lo].detach()                  -> (detach is CORRECT:
#                                                                            segments launch from
#                                                                            TRUTH, not from the
#                                                                            model's own endpoint)
#   sde.losses.PathwiseMSE       F.mse_loss(pred, true)                   -> data  [detach]
#   sde.losses.DriftResidual     no_grad target; mse(drift, target)       -> phys  [degenerate]
#   sde.losses.PointwiseContinuity F.mse_loss(seg_end, z_true)            -> cont  [detach]
#
# ``sde.train._measure_snr.loss_fn`` forms no target of its own -- it routes through
# ``_terms`` -- and ``val_mse`` in ``sde.train.train`` is a metric, not a term.
#
# The two OFF-vs-SILENTLY-ZERO rows are why the second half of this guard exists.  §6's
# ablation grid is only meaningful if "physics off" and "physics on but silently zero" are
# distinguishable; if they are not, every ablation cell in the paper is unfalsifiable.
#
# The two off-by-one rows are NOT closed here: an off-by-one moves the value without zeroing
# it, so no non-zero/gradient predicate can see it.  They are closed by the two index tests
# (``test_mic_rollout_targets_...`` above and its SDE twin in ``tests/test_sde_train.py``).

#: A term whose value or gradient falls below one float32 epsilon has stopped contributing to
#: a float32 objective: adding it to a term of order 1 changes no bit.  Derived from the
#: working dtype (``CoreConfig.dtype = "float32"``), not fitted to any observation.  The
#: separation it has to resolve is not marginal in either direction: every mutation in this
#: class lands at *exactly* 0.0, and the smallest live number in the table below is 1.1e-2 --
#: five orders of magnitude above the threshold.
_TERM_EPS = float(torch.finfo(torch.float32).eps)

#: The four terms of the §2 composite ``L = L_data + λ_phys L_phys + λ_cont L_cont + λ_reg |θ|_1``.
_ALL_TERMS = ("data", "phys", "cont", "reg")

#: Which terms each method switches ON, transcribed from §2 (ODE) and §3 (SDE) rather than
#: read back out of ``ode.train._USE_PHYS`` / ``sde.train._USE_MIC``.  Importing the
#: production frozensets would make the test agree with the code by construction, which is
#: the one thing a gate may not do.
_ACTIVE = {
    "ode": {
        "NN": {"data", "reg"},
        "PINN": {"data", "phys", "reg"},
        "MIC": {"data", "cont", "reg"},
        "MPINODE": {"data", "phys", "cont", "reg"},
        # `reg` is OFF for the oracle by DECISIONS **D15** (was O9): L1 on four physical
        # constants is a shrink-to-zero bias, so §2's penalty is not applied to it.  This
        # row is the second, independent detector of an accidental re-introduction -- the
        # first is test_..._structured_oracle_stays_at_truth_with_l1_exempted.
        "Structured": {"data"},
    },
    "sde": {
        "NeuralSDE": {"data", "reg"},
        "NeuralSDE+phys": {"data", "phys", "reg"},
        "NeuralSDE+MIC": {"data", "cont", "reg"},
        "MPINeuralSDE": {"data", "phys", "cont", "reg"},
    },
}

_STACK_METHODS = [(s, m) for s, methods in _ACTIVE.items() for m in methods]


def _term_report(terms, params):
    """``{name: (value, ||grad||_2)}``, with an inactive term reported as ``None``.

    ``None`` means the production code never put the term in front of the objective at all;
    ``(0.0, 0.0)`` means it did and the term is dead.  Keeping those two outcomes distinct is
    the whole point -- see the OFF-vs-SILENTLY-ZERO rows in the site table above.

    A term that does not ``requires_grad`` reports ``||grad|| = 0.0`` rather than raising, so
    the assertion that fires names the defect instead of erroring out inside autograd.
    """
    out = {}
    for name in _ALL_TERMS:
        term = terms.get(name)
        if term is None:
            out[name] = None
            continue
        value = float(term.detach())
        if not term.requires_grad:
            out[name] = (value, 0.0)
            continue
        grads = [
            g
            for g in torch.autograd.grad(term, params, retain_graph=True, allow_unused=True)
            if g is not None
        ]
        norm = float(torch.sqrt(torch.stack([(g**2).sum() for g in grads]).sum())) if grads else 0.0
        out[name] = (value, norm)
    return out


def _ode_probe(method):
    """Capture the ODE stack's terms at the objective boundary, from a real ``train()`` call.

    The spy subclasses the production ``MPINeuralODELoss`` and reads its arguments, so what
    is measured is what ``ode/train.py`` actually assembled.  A retyped training loop would
    not do: ``test_no_collapse.py`` has one, and being a local loop rather than a call to
    ``train`` is exactly why it could not see H1.  ``phys``/``cont`` arrive as ``None`` when
    the method does not use them, which is what makes "absent" checkable on this stack.

    Grid: ``t1 = 4.0``, ``dt_obs = 0.5`` -> ``n_obs = 9``, ``seg_len = 2``.  ``_tiny()``'s
    ``seg_len = 1`` would make ``L_cont`` a single-step residual; two steps is the smallest
    grid on which the continuity term is a genuine multi-step quantity.
    """
    captured = {}
    weights = {}
    base = _tiny()
    cfg = dataclasses.replace(
        base, core=dataclasses.replace(base.core, t1=4.0, dt_obs=0.5)
    )
    system = FitzHughNagumo()
    seed_everything(cfg.core.seed)  # the model is built here, so it must be seeded here
    model = (
        structured_oracle(system, ["a", "b"])
        if method == "Structured"
        else MPINeuralODE.from_config(cfg.core)
    )
    params = [p for p in model.parameters() if p.requires_grad]

    class _Spy(ode_train.MPINeuralODELoss):
        def __call__(self, data, phys=None, cont=None, reg=None):
            if not captured:  # epoch 0 only; later epochs would just re-measure
                supplied = {"data": data, "phys": phys, "cont": cont, "reg": reg}
                captured.update(_term_report(supplied, params))
                # The effective lambda, restricted to the terms actually supplied: a weight
                # on a term the method never forms says nothing about that method.
                weights.update(
                    {k: v for k, v in self.weights().items() if supplied.get(k) is not None}
                )
            return super().__call__(data, phys, cont, reg)

    with mock.patch.object(ode_train, "MPINeuralODELoss", _Spy):
        ode_train.train(method, system, cfg, model=model)
    return captured, weights


def _sde_probe(method):
    """Capture the SDE stack's terms as ``sde.train._terms`` returns them.

    ``_terms`` is the H1 site itself (the ``cont_loss`` call is inside it) *and* the single place
    both the optimiser step and the §4 F6 SNR probe get their objective from, so spying on
    its return value measures exactly the dict the run descends.  Inactive terms are simply
    not keys, which is what makes "absent" checkable on this stack.

    ``epochs = 6`` is the floor: ``train`` ends by calling ``collapse_verdict``, which needs
    ``n >= 2w`` with ``w = max(3, n // 10)``.  ``qv_init=False`` only skips one extra
    reference batch -- the §4 F3 quadratic-variation baseline sets ``g_phi``'s starting
    scale and forms no loss target.
    """
    captured = {}
    cfg = RunConfig(
        name="loss-term-class-guard",
        method=method,
        system="double_well_2d",
        notes="loss-term class guard; not a result.",
        core=dataclasses.replace(
            CoreConfig(), seed=0, epochs=6, t1=0.8, dt=0.02, dt_obs=0.1, mic_batch=16,
            hidden=16, layers=2, lr=3e-3, ic_low=(-0.6, -0.6), ic_high=(0.6, 0.6),
        ),
        sde=dataclasses.replace(
            SDEConfig(), data_loss="pathwise_mse", continuity_loss="pointwise",
            g_hidden=16, g_layers=2,
        ),
        eval=dataclasses.replace(EvalConfig(), n_ics=8),
    )
    system = DoubleWell2D(0.5)
    seed_everything(cfg.core.seed)
    model = MPINeuralSDE.from_config(cfg)
    params = [p for p in model.parameters() if p.requires_grad]
    real_terms = sde_train._terms

    def _spy(*args, **kwargs):
        terms = real_terms(*args, **kwargs)
        if not captured:
            captured.update(_term_report(terms, params))
        return terms

    with mock.patch.object(sde_train, "_terms", _spy), tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        with open_run(cfg, root=root / "runs", ledger=root / "ledger.md") as run:
            result = sde_train.train(
                method, system, cfg, run=run, model=model, snr_every=0, qv_init=False
            )
    # `train` logs `Weighting.effective()` per epoch as `lambda_<term>` (§4 F7). Read epoch 0
    # to match the term measurement above, and strip the prefix back to the term name.
    weights = {
        k.removeprefix("lambda_"): v
        for k, v in result.history[0].items()
        if k.startswith("lambda_")
    }
    return captured, weights


@functools.cache
def _probe(stack, method):
    """One training run per ``(stack, method)``, shared across the parametrised terms.

    Cached because the parametrisation is 9 methods x 4 terms and each probe is a real
    ``train()`` call; the cache turns 36 trainings into 9 (~3.5 s total on one CPU core).
    Safe to cache: both probes seed themselves from ``cfg.core.seed``, so the captured
    numbers do not depend on ``MPINDE_TEST_SEED`` or on which test ran first.

    Returns ``(term_report, effective_weights)`` -- the two independent ways an active term
    can exert no force, measured from the same run so they cannot disagree about which
    terms that run had switched on.
    """
    return (_ode_probe if stack == "ode" else _sde_probe)(method)


def test_the_loss_term_guard_covers_every_method_both_stacks_ship():
    """The enumeration must be exhaustive, or the guard below reopens as the tables grow.

    ``_ACTIVE`` is a hand-transcribed spec, so it cannot be derived from the production
    ``METHODS`` tuples without becoming circular -- but it *can* be checked for coverage
    against them, and that is a different question.  Adding a sixth ODE method or a fifth
    SDE method without a row here would leave it silently unparametrised, which is the
    method-level version of the same "each fix closed the instance it was handed" failure.
    """
    assert set(_ACTIVE["ode"]) == set(ode_train.METHODS)
    assert set(_ACTIVE["sde"]) == set(sde_train.METHODS)
    # Non-vacuity: the guard is actually parametrised over the whole enumeration, and the
    # enumeration is not empty.
    assert len(_STACK_METHODS) == len(ode_train.METHODS) + len(sde_train.METHODS) == 9


@pytest.mark.parametrize("term", _ALL_TERMS)
@pytest.mark.parametrize(
    ("stack", "method"), _STACK_METHODS, ids=[f"{s}-{m}" for s, m in _STACK_METHODS]
)
def test_every_active_loss_term_is_nonzero_and_carries_gradient(stack, method, term):
    """ON => value and ``||grad||`` both above float32 eps.  OFF => absent, not zero.

    THE GRADIENT LEG IS THE LOAD-BEARING ONE.  ``mse(x, x.detach())`` is identically zero
    *with identically zero gradient*, so a value-only assertion that tolerates zero is
    worthless against this bug class; and ``l1_penalty(net).detach()`` is the mirror image --
    a value of 28.4 with a gradient of exactly zero, which no value check can see at all.

    Measured on this rig as ``value / ||grad L_i / d theta||_2``; ``--`` = ABSENT, i.e. the
    production code never handed the term to the objective at all::

      stack method            data              phys                cont               reg
      ODE   NN          1.38831/4.657          --                  --           12.2503/5.65685
      ODE   PINN        1.38831/4.657     1.32645/1.44343          --           12.2503/5.65685
      ODE   MIC         1.38831/1.43922        --           1.29359/1.67702     12.2503/5.65685
      ODE   MPINODE     1.38831/1.43922   1.32645/1.71792   1.29359/1.67702     12.2503/5.65685
      ODE   Structured      0.0/0.0            --                  --                  --
      SDE   NeuralSDE      0.0805401/0.11435       --              --           28.3884/9.8995
      SDE   NeuralSDE+phys 0.0805401/0.11435  11.6625/2.72897      --           28.3884/9.8995
      SDE   NeuralSDE+MIC  0.0229324/0.0110676     --      0.033624/0.0184362   28.3884/9.8995
      SDE   MPINeuralSDE   0.0229324/0.0110676 2.67886/0.894744 0.033624/0.0184362 28.3884/9.8995

    The smallest live number anywhere in that table is 1.1e-2, against a threshold of
    1.19e-7; every mutation in the class lands at exactly 0.0.

    THE PROBE CANNOT PASS VACUOUSLY.  If either ``mock.patch.object`` failed to take, the
    spy never runs, ``captured`` stays empty and ``report[term]`` raises ``KeyError`` -- the
    guard fails loudly rather than reporting green on a measurement it never made.

    ``Structured`` / ``data`` is the one documented exception and is asserted rather than
    skipped: ``structured_oracle`` initialises its free scalars **at the system's own buffer
    values**, so at epoch 0 the oracle *is* the system, ``pred`` equals ``gt`` bit-exactly,
    and ``L_data`` is exactly zero with exactly zero gradient.  That is the ceiling starting
    at its own optimum, not a broken target -- but it does mean the §2 oracle is the one
    method whose data term is indistinguishable from a detached one, so it is pinned here
    and a future oracle initialised away from truth must flip this test, not surprise a run.

    ``Structured`` / ``reg`` reads ``--`` (ABSENT) since **D15** (was O9); it read
    ``1.5/1.41421`` before.  L1 on the oracle's four physical constants is a shrink-to-zero
    bias rather than a sparsity prior, so ``ode/train.py`` does not form the term for this
    method -- and because "off" here means *absent*, this cell now fails if L1 is ever
    re-introduced, whether live or silently zero.
    """
    report, _ = _probe(stack, method)
    cell = report[term]

    if term not in _ACTIVE[stack][method]:
        assert cell is None, (
            f"{stack}/{method}: {term!r} is switched OFF for this method but reached the "
            f"objective as {cell} -- 'off' and 'on but silently zero' are then the same "
            "observation, and every §6 ablation cell built on it is unfalsifiable"
        )
        return

    assert cell is not None, (
        f"{stack}/{method}: {term!r} is switched ON but never reached the objective"
    )
    value, grad_norm = cell

    if (stack, method, term) == ("ode", "Structured", "data"):
        assert (value, grad_norm) == (0.0, 0.0), (
            "the structured oracle no longer starts at the system's own parameters; "
            f"L_data = {value}, ||grad|| = {grad_norm}. Remove this branch -- the general "
            "assertion below now applies."
        )
        return

    assert value > _TERM_EPS, f"{stack}/{method}: L_{term} = {value} is not a live loss term"
    assert grad_norm > _TERM_EPS, (
        f"{stack}/{method}: L_{term} = {value} but ||dL_{term}/dtheta|| = {grad_norm}. "
        "The term is in the objective and exerts no force on the model -- a detached or "
        "degenerate target (§2: 'against the true state at the next segment start, not the "
        "detached MIC initial condition')."
    )


@pytest.mark.parametrize("term", _ALL_TERMS)
@pytest.mark.parametrize(
    ("stack", "method"), _STACK_METHODS, ids=[f"{s}-{m}" for s, m in _STACK_METHODS]
)
def test_every_active_loss_term_has_a_nonzero_effective_weight(stack, method, term):
    """The THIRD way an active term can exert no force: a live term multiplied by ``lambda = 0``.

    The guard above closes two of the three mechanisms -- a dead *value* and a dead
    *gradient*.  It cannot see the third.  A term with ``value > 0`` and ``||grad|| > 0``
    still contributes exactly nothing to the objective if its weight is zero, and every
    assertion above passes.  ``core/weighting.py``'s own module docstring names this
    outcome: "an adaptive scheme that silently drives ``lambda_phys -> 0`` has turned
    MPINeuralSDE back into a plain Neural SDE while still reporting a physics term."

    Nothing tested it on a real run.  ``tests/test_core.py`` unit-tests ``effective()``
    thoroughly, but a unit test of the weighting object cannot see a *training* run that
    builds it with a zero lambda, or a config whose ``lambda_phys`` is 0.0 -- and it is the
    run, not the object, that produces the §6 table.  This reads the weights back out of the
    same probe run the term measurements come from, so the two cannot disagree about which
    terms that run had switched on.

    Both stacks route through their production reporting path, which is the point -- these
    are the numbers §4 F7 says to publish:

    * ODE -- ``MPINeuralODELoss.weights()``, the fixed lambdas actually held by the objective.
    * SDE -- ``lambda_<term>`` in ``result.history[0]``, i.e. ``Weighting.effective()`` as
      ``train`` logs it every epoch.  For an adaptive strategy this is a *measured* quantity,
      not a config echo, so this assertion has real content there.

    Measured 2026-07-27 on this rig -- ODE ``data 1.0``, ``phys 10.0``, ``cont 1.0``,
    ``reg 1e-05``; SDE ``data 1.0``, ``phys 1.0``, ``cont 1.0``, ``reg 1e-05``.  Note
    ``phys``: 10.0 on the ODE stack and 1.0 on the SDE stack, which is F7's units argument
    (``core/weighting.py``) already visible in the numbers -- the published constant did not
    transfer, and was not transferred.

    The threshold is ``> 0``, not a tolerance: a weight is either in the sum or it is not.
    Nothing here is fitted -- the smallest live weight is 1e-05 and every way of switching a
    term off lands at exactly 0.0.
    """
    _, weights = _probe(stack, method)

    # Non-vacuity: the probe must have reported *some* weights, or every assertion below is
    # satisfied by an empty dict -- the same failure mode `_term_report` guards with KeyError.
    assert weights, f"{stack}/{method}: no effective weights captured; the probe went blind"
    assert set(weights) == _ACTIVE[stack][method], (
        f"{stack}/{method}: weighting covers {sorted(weights)} but §2/§3 say the active "
        f"terms are {sorted(_ACTIVE[stack][method])} -- the objective and the weighting "
        "disagree about which terms this method has"
    )

    if term not in _ACTIVE[stack][method]:
        assert term not in weights, (
            f"{stack}/{method}: {term!r} is OFF but carries weight {weights[term]}"
        )
        return

    assert weights[term] > 0.0, (
        f"{stack}/{method}: L_{term} reaches the objective but its effective lambda is "
        f"{weights[term]}. The term is live, differentiable, and multiplied by zero -- it "
        "exerts no force at all, and the §6 ablation row for this method is vacuous while "
        f"still reporting a {term!r} column. See core/weighting.py, §4 F7."
    )
