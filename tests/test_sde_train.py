r"""Gate coverage for ``sde/train.py``: the §4 F2 instrument and the MIC continuity target.

Paper section: §4 F2 (*"Mandatory diagnostic in every run: log ``E||g_phi||`` per epoch.
Monotone decay toward zero is F2."*), §2 (``L_cont`` is scored against the true state at the
**next** segment start, never the detached MIC initial condition), §8.1 (every number traces
to a run directory).

WHY THIS MODULE EXISTS.  ``src/mpinde/sde/train.py`` is 1080 lines and had **zero** pytest
coverage: its only import anywhere under ``tests/`` was ``collapse_verdict``, and its
guarantees lived in a module-level ``_selftest()`` that ``testpaths = ["tests"]`` never runs.
Every one of them was therefore a construction guarantee and none was a gate guarantee.
Measured before this file, on a suite that reported ``238 passed`` after each mutation:

* delete the ``result.g_norm_trajectory.append(...)`` that opens the epoch body
  (``train.py:787``) together with its ``"g_norm": result.g_norm_trajectory[-1]`` history
  reference (``:858``) -- the mandatory F2 curve disappears entirely;
* delete the ``RuntimeError("F2 diagnostic incomplete: ...")`` guard (``:894``);
* move that append below the non-finite ``continue`` (``:833``) -- the curve then silently
  loses one entry per rejected epoch, so a run whose epochs were all rejected reports a
  *complete-looking* short trace;
* mutate ``gt[(k + 1) * seg_len]`` to ``gt[(k + 1) * seg_len - 1]`` in :func:`_mic_rollout`
  -- the same off-by-one that was closed in ``ode/train.py`` and then re-shipped here.

The three F2 mutations are one invariant stated three ways ("one entry per **attempted**
epoch, or the run is not a run"), so they are closed by one test with two arms plus one
raises-test, rather than by three tests that would each pass on the other two mutants.

v0.7 -- H1.  Closing ``_mic_rollout`` did **not** close the term it feeds.  Nothing
tested ``_terms``, the function that hands ``true_starts`` to ``L_cont`` (``train.py:537``),
and mutating that call to ``cont_loss(seg_ends, seg_ends.detach())`` left everything green.
Measured 2026-07-27 against a ``PYTHONPATH``-shadowed copy of ``src/`` carrying that one
edit: of the four test files outside this one and ``test_integration.py`` that can reach
``sde/train.py`` at all (``test_gate2_limit``, ``test_metrics``, ``test_no_collapse``,
``test_selfchecks`` -- the rest import only ``sde.model`` / ``sde.solvers`` /
``sde.brownian``), **0 failed**.  That was the third shipment of one bug class, and the last
test in this module closes it *on the gradient*, which is the only leg a detached target
cannot satisfy.  The generic, all-sites version of the same guard is in
``tests/test_integration.py``.

Budget: two 12-epoch trainings, one 12-epoch training that raises, and two rollouts; ~6 s on
one CPU core.  Nothing here is a training result -- 12 epochs establishes wiring, recording
and index arithmetic, not convergence.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace

import pytest
import torch

from mpinde.core.config import CoreConfig, EvalConfig, RunConfig, SDEConfig
from mpinde.core.ledger import open_run
from mpinde.core.seeding import seed_everything
from mpinde.sde.brownian import BrownianSpec
from mpinde.sde.losses.continuity import PointwiseContinuity
from mpinde.sde.losses.data_ import PathwiseMSE
from mpinde.sde.model import MPINeuralSDE
from mpinde.sde.solvers import SDESolver
from mpinde.sde.train import SDETrainResult, _mic_rollout, _terms, train
from mpinde.systems.sde.double_well_2d import DoubleWell2D

# -- rig constants.  Tiny on purpose; see the module docstring's budget note. -------------
TRUE_SIGMA = 0.5  # the Tier-1 primary testbed's noise level, as in ``train._selftest``
EPOCHS = 12  # >= 6, which is ``collapse_verdict``'s minimum (w >= 3 at each end)
N_SEGMENTS = 4  # K = 4, the published MIC setting (§2)
DT = 0.02  # < 0.04, the measured EM divergence threshold for this cubic drift


def _cfg(name: str) -> RunConfig:
    """The smallest config that exercises every branch of :func:`train` (from ``_selftest``).

    ``t1 = 0.8`` with ``dt_obs = 0.1`` gives ``n_obs = 9``, i.e. 8 observation intervals,
    divisible by ``K = 4`` (``CoreConfig.n_segments_ok``).  ``dt = 0.02`` and the ``[-0.6,
    0.6]^2`` IC box are both stability constraints, not taste: the double well's drift is
    cubic, so from ``|x1 + x2| ~ 4`` a single Euler-Maruyama step of 0.02 moves ~20 state
    units and the *reference* diverges before the model is involved at all (§4 F12).
    """
    return RunConfig(
        name=name,
        method="MPINeuralSDE",
        system="double_well_2d",
        notes="v0.6 sde/train.py gate coverage; not a result.",
        core=replace(
            CoreConfig(),
            seed=0,
            epochs=EPOCHS,
            t1=0.8,
            dt=DT,
            dt_obs=0.1,
            mic_batch=16,
            hidden=16,
            layers=2,
            lr=3e-3,
            ic_low=(-0.6, -0.6),
            ic_high=(0.6, 0.6),
        ),
        sde=replace(
            SDEConfig(),
            data_loss="pathwise_mse",
            continuity_loss="pointwise",
            g_hidden=16,
            g_layers=2,
        ),
        eval=replace(EvalConfig(), n_ics=8),
    )


# ===========================================================================================
# 1.  The §4 F2 curve exists, is complete, and is complete *per attempted epoch*
# ===========================================================================================


def test_sde_train_records_e_norm_g_phi_once_per_epoch_even_when_epochs_are_rejected(tmp_path):
    """``train`` emits exactly one ``E||g_phi||`` entry per **attempted** epoch, to disk.

    F2's diagnostic is mandatory *in every run*, and ``sde/train.py``'s module docstring
    makes three structural promises about it: the field has no default, the append is the
    first statement of the epoch body "ahead of every ``continue``", and the trace is written
    to the run directory in a ``finally``.  None of the three was reachable from the suite.

    ARM A -- a healthy run.  Measured (seed 0, 12 epochs, ``snr_every=0``)::

        len(trace) = 12,  g_norm 0.711867 -> 0.703154,  floor sqrt(D) g_min = 1.4142e-03
        min(trace) = 0.703154   max - min = 0.008713

    ARM B -- the ordering invariant, which arm A cannot see.  The model's first drift layer
    is filled with ``nan``, so every epoch's loss is non-finite, every epoch takes the
    rollback ``continue``, and no epoch reaches ``history``.  The trace must still be
    complete.  Measured: ``n_nonfinite_skipped = 12``, ``history = []``, and a 12-entry
    trace constant at ``0.711867`` -- the parameters never move, which is exactly why the
    entry count is the only thing this arm is testing.  With the append moved below the
    ``continue`` the same run yields *0* entries for 12 epochs.

    NON-VACUITY.  Each arm asserts the property that makes it the arm it claims to be: arm A
    that nothing was rejected and the curve actually moves (a frozen curve would satisfy the
    length check while measuring nothing), arm B that *everything* was rejected (against a
    healthy run the length check would pass under the mutation too).
    """
    # -- arm A: a healthy run ---------------------------------------------------------------
    healthy = _cfg("f2-trace-healthy")
    with open_run(healthy, root=tmp_path / "runs", ledger=tmp_path / "ledger.md") as run:
        res = train("MPINeuralSDE", DoubleWell2D(TRUE_SIGMA), healthy, run=run, snr_every=0)
    trace = json.loads((run.dir / "g_norm_trajectory.json").read_text(encoding="utf-8"))

    assert trace == res.g_norm_trajectory
    assert len(trace) == healthy.core.epochs
    # The per-epoch history column and the trace are two records of one quantity; pinning
    # them together is what stops a mutation deleting one and leaving the other plausible.
    assert [h["g_norm"] for h in res.history] == trace

    # Non-vacuity of arm A: this is the healthy branch (nothing rejected), the curve sits
    # far above the floor a collapsed head would rest on, and it is not a constant.
    assert res.n_nonfinite_skipped == 0
    assert len(res.history) == healthy.core.epochs
    assert min(trace) > res.g_norm_floor  # 0.703154 vs 1.4142e-03
    assert max(trace) - min(trace) > 1e-4  # measured 0.008713

    # -- arm B: every epoch rejected, so the append must precede the `continue` --------------
    blown = _cfg("f2-trace-all-epochs-rejected")
    net = MPINeuralSDE.from_config(blown)
    with torch.no_grad():
        # The DRIFT only: `g_phi_norm` must stay finite, or "the trace is complete" would be
        # satisfied by twelve `nan`s and the assertions below would measure nothing.
        net.drift_net.net[0].weight.fill_(float("nan"))

    # torch warns because `sched.step()` in the rollback branch then precedes any
    # `opt.step()`.  That is documented at the branch itself and is the *signature* of the
    # arm: no epoch survived to step the optimiser.  Asserted rather than filtered -- under
    # `filterwarnings = error::UserWarning` a silent filter would also hide a real one.
    with (
        pytest.warns(UserWarning, match=r"lr_scheduler\.step"),
        open_run(blown, root=tmp_path / "runs", ledger=tmp_path / "ledger.md") as run2,
    ):
        res2 = train(
            "MPINeuralSDE", DoubleWell2D(TRUE_SIGMA), blown, run=run2, model=net, snr_every=0
        )
    trace2 = json.loads((run2.dir / "g_norm_trajectory.json").read_text(encoding="utf-8"))

    # Non-vacuity of arm B: every epoch really was rejected, so every entry below had to be
    # appended ahead of a `continue` -- there is no surviving epoch that could have added one.
    assert res2.n_nonfinite_skipped == blown.core.epochs
    assert res2.history == []

    assert trace2 == res2.g_norm_trajectory
    assert len(trace2) == blown.core.epochs
    assert all(math.isfinite(v) and v > res2.g_norm_floor for v in trace2)


def test_sde_train_refuses_to_return_a_run_with_a_short_f2_trace(monkeypatch, tmp_path):
    """A run whose F2 curve is short is a hard failure, not a returned result (§4 F2, §8.1).

    The guard is the last line of defence behind the ordering invariant above: any future
    edit that drops an entry -- a new ``continue``, an early ``break``, a resumed run -- must
    stop the run rather than hand back a result whose collapse verdict is computed on a
    partial curve.

    The shortfall is injected by giving the result object a list that silently ignores its
    final append, i.e. **exactly one** missing entry.  One, not zero, deliberately: a guard
    written as ``if not result.g_norm_trajectory`` would pass an emptiness test and still let
    every partial curve through, so the test pins the *count*.

    NON-VACUITY.  The same config returns normally in the test above, so the raise is caused
    by the missing entry and not by the fixture; and the message is required to name both
    counts, which a guard that merely checked for emptiness could not produce.  The trace is
    additionally asserted to be on disk at its short length -- the ``finally`` that §8.1 asks
    for must have run *before* the guard fired.
    """
    cfg = _cfg("f2-trace-short")
    n_kept = cfg.core.epochs - 1

    class _Capped(list):
        """A list that stops accepting appends after ``n_kept`` of them."""

        def append(self, item: object) -> None:
            if len(self) < n_kept:
                super().append(item)

    def _lossy_result(**kwargs: object) -> SDETrainResult:
        kwargs["g_norm_trajectory"] = _Capped()
        return SDETrainResult(**kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr("mpinde.sde.train.SDETrainResult", _lossy_result)

    with (
        pytest.raises(RuntimeError, match="F2 diagnostic incomplete") as excinfo,
        open_run(cfg, root=tmp_path / "runs", ledger=tmp_path / "ledger.md") as run,
    ):
        train("MPINeuralSDE", DoubleWell2D(TRUE_SIGMA), cfg, run=run, snr_every=0)

    assert f"{n_kept} entries for {cfg.core.epochs} epochs" in str(excinfo.value)
    on_disk = json.loads((run.dir / "g_norm_trajectory.json").read_text(encoding="utf-8"))
    assert len(on_disk) == n_kept  # the `finally` ran; the guard fired on the count, not on 0


# ===========================================================================================
# 2.  The MIC continuity target -- the ODE stack's HOLE 1, re-shipped in the SDE stack
# ===========================================================================================


def _rollout_rig():
    """The shared MIC fixture: ``(net, system, solver, ts, z0, bm)``, seed 0, CPU.

    ``ts = linspace(0, 0.8, 9)`` gives 8 observation intervals, so ``K = 4`` yields
    ``seg_len = 2`` -- deliberately ``>= 2``, because at ``seg_len == 1`` the off-by-one
    target ``(k+1)*seg_len - 1`` collides with the segment's own launch state and the two
    candidates stop being distinguishable.

    One :class:`BrownianSpec` builds one interval and it drives the reference *and* every
    segment: that is what makes the pathwise comparison a strong-error criterion (§4 F1 CRN)
    and it is what :func:`mpinde.sde.train.train` does.
    """
    ctx = seed_everything(0, device="cpu")
    system = DoubleWell2D(TRUE_SIGMA)
    solver = SDESolver(method="euler", dt=DT)
    ts = torch.linspace(0.0, 0.8, 9)  # 8 intervals / K = 4 -> seg_len = 2
    net = MPINeuralSDE(2, hidden=16, layers=2, g_hidden=16, g_layers=2)
    z0 = torch.tensor([[0.3, 0.2], [-0.4, 0.1], [0.5, -0.5], [-0.2, -0.3]])
    bm = BrownianSpec(
        size=(z0.shape[0], system.noise_dim), t0=float(ts[0]), t1=float(ts[-1]), dt=DT
    ).build(ctx)
    return net, system, solver, ts, z0, bm


def _grad_norm(term, params):
    """``||d term / d params||_2``, with a detached term reported as exactly ``0.0``.

    A term that does not require grad is not an error here -- it is the *symptom* being
    tested for, and it must arrive at the assertion as a number rather than as a
    ``RuntimeError`` from ``autograd.grad``, so that the failure message names the defect.
    """
    if not term.requires_grad:
        return 0.0
    grads = [
        g
        for g in torch.autograd.grad(term, list(params), retain_graph=True, allow_unused=True)
        if g is not None
    ]
    if not grads:
        return 0.0
    return float(torch.sqrt(torch.stack([(g**2).sum() for g in grads]).sum()))


def test_sde_mic_rollout_targets_the_true_state_at_the_next_segment_boundary():
    """``sde.train._mic_rollout`` is the ONLY production site choosing the SDE ``L_cont`` target.

    ``tests/test_integration.py`` closed this exact off-by-one for ``ode/train.py``.  The SDE
    twin was written during the same wave and shipped without the analogous test, so the fix
    did not generalise: mutating ``gt[(k + 1) * seg_len]`` to ``gt[(k + 1) * seg_len - 1]``
    here left the suite fully green.

    Measured on this fixture (``DoubleWell2D``, ``ts = linspace(0, 0.8, 9)``, ``K = 4``,
    ``seg_len = 2``, seed 0, ``euler`` at ``dt = 0.02``), max-norm distance from the correct
    target and the resulting ``PointwiseContinuity`` value::

        target                                  ||delta||_inf     L_cont
        gt[(k+1)*seg_len]   (correct, §2)            --          0.045629
        gt[(k+1)*seg_len-1] (off by one grid pt)   0.319521      0.030609   -32.9%
        gt[k*seg_len]       (the segment's own IC) 0.640126      0.003015   -93.4%
        seg_ends.detach()   (the detached pred)    0.609361      0.000000   term vanishes

    So the index is live in the loss, not cosmetic in the docstring.

    THE GRID MATTERS.  At ``seg_len == 1`` the off-by-one target ``(k+1)*seg_len - 1``
    coincides with ``k*seg_len``, the segment's own launch state, and the two candidates stop
    being distinguishable -- that degeneracy is asserted against below so a future edit to
    the time grid cannot quietly re-hide the bug.
    """
    net, system, solver, ts, z0, bm = _rollout_rig()
    seg_len = (ts.numel() - 1) // N_SEGMENTS
    assert seg_len >= 2, "degenerate segment length: the off-by-one would be invisible"
    with torch.no_grad():
        gt = solver.integrate(system, z0, ts, bm=bm)

    pred, seg_ends, true_starts = _mic_rollout(net, solver, z0, ts, gt, N_SEGMENTS, bm)

    # 1. The continuity target is the true state at the NEXT segment start, exactly.
    assert torch.equal(
        true_starts, torch.stack([gt[(k + 1) * seg_len] for k in range(N_SEGMENTS - 1)])
    )
    # 2. `pred` is reassembled onto the observation grid and starts at z0, so L_data is the
    #    same expression as in the single-shot branch (§8.9 equal treatment).
    assert pred.shape == gt.shape
    assert torch.equal(pred[0], z0)
    # 3. ...and the segment ends sit at those same grid indices, so `seg_ends` and
    #    `true_starts` are compared at matching TIMES rather than merely matching shapes.
    assert torch.equal(
        seg_ends, pred[[(k + 1) * seg_len for k in range(N_SEGMENTS - 1)]]
    )

    # -- Non-vacuity: every wrong candidate §2 names must be measurably different here, and
    # -- must move the loss term the choice actually feeds.
    off_by_one = torch.stack([gt[(k + 1) * seg_len - 1] for k in range(N_SEGMENTS - 1)])
    launch = torch.stack([gt[k * seg_len] for k in range(N_SEGMENTS - 1)])
    detached = seg_ends.detach()
    assert float((true_starts - off_by_one).abs().max()) > 1e-2  # measured 0.319521
    assert float((true_starts - launch).abs().max()) > 1e-2  # measured 0.640126
    assert float((true_starts - detached).abs().max()) > 1e-2  # measured 0.609361
    # The three candidates are mutually distinct, so `seg_len` has not gone degenerate.
    assert float((off_by_one - launch).abs().max()) > 1e-2  # measured 0.609742

    cont = PointwiseContinuity()
    correct = float(cont(seg_ends, true_starts).detach())
    assert correct > 1e-3, correct  # a loss of ~0 could not register any of the changes below
    for name, wrong in (("off_by_one", off_by_one), ("launch", launch), ("detached", detached)):
        got = float(cont(seg_ends, wrong).detach())
        assert abs(got - correct) / correct > 0.1, (name, got, correct)
    # The detached choice is the silent one: it is identically zero with identically zero
    # gradient, which is why it never shows up as a failing loss (ode/losses.py warning).
    assert float(cont(seg_ends, detached).detach()) == 0.0


def test_sde_terms_hands_the_true_boundary_state_to_l_cont_with_a_live_gradient():
    """``_terms`` is the WIRING between :func:`_mic_rollout` and ``L_cont``, and it had no gate.

    v0.6 closed the *helper*: the test above pins that ``_mic_rollout`` computes
    ``true_starts`` from ``gt[(k + 1) * seg_len]``.  It never touched what feeds that tensor
    to the loss.  Mutating ``sde/train.py:537``::

        cont_loss(seg_ends, true_starts)  ->  cont_loss(seg_ends, seg_ends.detach())

    left every other test file green (see the module docstring for the measurement).  That
    is the third shipment of one bug class (M4a in ``ode/train.py``, N2 in
    ``sde/_mic_rollout``, now H1 in ``_terms``); the production source warns about exactly
    it three lines above the defect (``train.py:505-506``) and the gate did not.

    Measured here (real package, seed 0)::

        L_cont correct  = 0.045629   ||grad||_2 = 2.933970e-02
        L_cont detached = 0.000000   ||grad||_2 = 0.000000e+00

    THE GRADIENT LEG IS THE LOAD-BEARING ONE.  ``mse(x, x.detach())`` is identically zero
    *with identically zero gradient*, so any value-only assertion that tolerates zero passes
    under the mutation.  The value assertions below are the non-vacuity half (§8 rule 3):
    they establish that the quantity the gradient is taken of is not itself trivial.
    """
    net, system, solver, ts, z0, bm = _rollout_rig()

    terms = _terms(
        net,
        system,
        solver,
        z0,
        ts,
        bm,
        use_mic=True,
        n_segments=N_SEGMENTS,
        data_loss=PathwiseMSE(crn=True),
        cont_loss=PointwiseContinuity(),
        phys_loss=None,
    )

    # The same rollout `_terms` performed internally: one BrownianInterval answers a given
    # query identically however often it is asked, so these are the very tensors above.
    with torch.no_grad():
        gt = solver.integrate(system, z0, ts, bm=bm)
    _, seg_ends, true_starts = _mic_rollout(net, solver, z0, ts, gt, N_SEGMENTS, bm)

    assert torch.equal(terms["cont"], PointwiseContinuity()(seg_ends, true_starts))
    assert float(terms["cont"].detach()) > 1e-3  # non-vacuity: measured 0.045629
    assert _grad_norm(terms["cont"], net.parameters()) > 1e-4  # measured 2.933970e-02

    # NON-VACUITY OF THE GRADIENT LEG.  Both assertions above must be ones the mutation
    # actually breaks, so the mutant is constructed here and shown to fail both -- otherwise
    # "it passes clean" would be a statement about nothing.
    mutant = PointwiseContinuity()(seg_ends, seg_ends.detach())
    assert float(mutant.detach()) == 0.0
    assert _grad_norm(mutant, net.parameters()) == 0.0


# ===========================================================================================
# 5.  Route A2 is refused in the two configurations where it would not be route A2
# ===========================================================================================


def test_ozaki_refuses_the_default_lna_continuity_because_the_two_terms_are_one_term(tmp_path):
    """`data_loss="ozaki"` + `continuity_loss="lna"` is `(1 + lambda_cont) * L_data`.

    Both terms propagate :func:`lna_moments` across one ``dt_obs`` interval from the observed
    left endpoint and score the observed right endpoint with the same ``gaussian_nll``, so
    ``L_cont`` is ``L_data`` bitwise (known issue G20).  The composite then double-counts the
    transition score, and because ``cont`` is built only under ``use_mic`` the MIC axis of the
    §6 grid degenerates to a scalar multiplier -- an arm differing from another in nothing but
    its run directory, which ``_build_weighting`` already establishes is a raise, not a warn.

    ``continuity_loss="lna"`` is ``SDEConfig``'s *default*, so this is the path a reader falls
    into by setting one field.
    """
    cfg = _cfg("a2-lna-collision")
    cfg = replace(cfg, sde=replace(cfg.sde, data_loss="ozaki", continuity_loss="lna"))
    with (
        open_run(cfg, root=tmp_path) as run,
        pytest.raises(ValueError, match="L_cont == L_data"),
    ):
        train("MPINeuralSDE", DoubleWell2D(TRUE_SIGMA), cfg, run=run, snr_every=0)

    # The registered escape hatches are genuinely open: lna_boundary is a different objective
    # (it reads mic_num_segments), so it must NOT raise.
    ok = replace(cfg, sde=replace(cfg.sde, continuity_loss="lna_boundary"))
    with open_run(ok, root=tmp_path) as run:
        train("MPINeuralSDE", DoubleWell2D(TRUE_SIGMA), ok, run=run, snr_every=0)


def test_ozaki_refuses_a_substep_that_does_not_subdivide_the_observation_interval(tmp_path):
    """``core.dt >= dt_obs`` makes A2 exactly A1, under an A2 config hash.

    ``lna_moments`` takes ``n = ceil(span/dt)`` steps, so ``core.dt == dt_obs`` gives ``n = 1``
    and the propagation collapses to the single frozen-drift Euler step that *is*
    :class:`EulerMaruyamaNLL` -- asserted bit-for-bit in ``test_sde_losses.py``.  ``CoreConfig``
    permits ``dt == dt_obs``, so nothing upstream rejects it; the §8.1 consequence is a ledger
    row naming route A2 over a run that trained route A1.
    """
    cfg = _cfg("a2-substep-degenerate")
    cfg = replace(
        cfg,
        core=replace(cfg.core, dt=0.1, dt_obs=0.1),
        sde=replace(cfg.sde, data_loss="ozaki", continuity_loss="lna_boundary"),
    )
    with (
        open_run(cfg, root=tmp_path) as run,
        pytest.raises(ValueError, match=r"sub-step would not subdivide"),
    ):
        train("MPINeuralSDE", DoubleWell2D(TRUE_SIGMA), cfg, run=run, snr_every=0)
