r"""The §4 F2 variance-collapse detector, and proof that it fires.

Paper section: brief §4 F2 -- *"the most likely single point of failure, because ``L_cont``
is the ingredient the method is named after"*, and its mandatory diagnostic:

    **Mandatory diagnostic in every run: log ``E||g_phi||`` per epoch.  Monotone decay
    toward zero is F2.**

Wave 0's job here is **not** to fix the failure -- the fixed continuity terms (LNA transition
density, distributional W2/MMD between segment-end ensembles, diffusion bridges) are Wave 1.
Wave 0's job is to prove the *instrument* works.  A collapse detector that has never fired is
not a detector, it is an unexercised branch, so this module builds a case where collapse
demonstrably happens and shows :func:`is_collapsing` firing on it -- and a paired case where
collapse must **not** happen and shows the same predicate staying silent.  Without the second
half, "our diagnostic reported no collapse" would be an untestable claim.

WHY THE NAIVE TERM COLLAPSES ``g_phi`` (the algebra the test measures).
:class:`~mpinde.sde.losses.continuity.PointwiseContinuity` penalises
``E||zhat_{k-1}(t_k) - z_true(t_k)||^2``.  For a *stochastic* segment the prediction is a
random variable, so the bias-variance split is

    E||zhat - z_true||^2 = ||E zhat - E z_true||^2 + tr Cov(zhat) + tr Cov(z_true),

and only the last term is beyond the model's reach.  Under Euler-Maruyama over a segment of
length ``L dt``, ``tr Cov(zhat) = sum_i E[g_phi,i^2] L dt + O(dt^2)``, which is minimised at
``g_phi = 0``.  The optimiser is not misbehaving: zero diffusion is the correct minimiser of
this objective, which is exactly why the objective is wrong.  The loss falls the entire time
and the model silently becomes a Neural ODE.

WHY THE CRN ARM DOES NOT COLLAPSE.  §4 F1/F2 name "fixed per-segment Brownian paths via a
seeded ``BrownianInterval``" as an admissible repair: if the *same* increments ``dW`` drive
the reference and the model, the map ``W -> z`` is deterministic, ``tr Cov(zhat)`` above is
not a free variance term at all, and the objective is a strong-error criterion minimised at
the true coefficients (``Kloeden & Platen 1992``, strong convergence).  So under CRN the same
loss, the same optimiser and the same model must drive ``g_phi`` **toward the true sigma**,
not toward zero.  That arm is what makes this a differential test of the *loss* rather than a
test that Adam can shrink a parameter.

NUMERICAL CONVENTIONS.  Explicit Euler-Maruyama, Ito (``g`` evaluated at the left endpoint,
``dW`` independent of it -- Convention 2 in ``core.protocols``).  The increments are drawn
once as a tensor and *reused* rather than sampled inside the solver, because the CRN arm
needs the identical realisation on both sides and because ``torchsde.sdeint`` called without
an explicit ``bm`` ignores ``torch.manual_seed`` entirely (measured; ``sde/model.py`` module
docstring).  ``dt = 0.02`` is inside the measured EM stability limit for this cubic drift
(divergence above ``dt ~ 0.04``; table in ``systems/sde/double_well_2d.py``).

Budget: both arms together run in ~1.5 s on one CPU core.  This is a diagnostic test, not a
training result -- 60 epochs is enough to establish the *direction* of ``E||g_phi||`` and
nothing here should be read as a converged model.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from itertools import pairwise

import pytest
import torch
from torch import Tensor

from mpinde.core.config import CoreConfig, RunConfig, SDEConfig
from mpinde.core.ledger import open_run
from mpinde.sde.losses.continuity import PointwiseContinuity
from mpinde.sde.model import MPINeuralSDE
from mpinde.sde.train import collapse_verdict
from mpinde.systems.sde.double_well_2d import DoubleWell2D

# -- rig constants.  Tiny on purpose; see the module docstring's budget note. -------------
TRUE_SIGMA = 0.5  # Tier-1 primary testbed noise level; 5x the model's init g0, so the
#                   CRN arm has unambiguous headroom to move *up* rather than down.
DT = 0.02  # < 0.04, the measured EM divergence threshold for this cubic drift
SEG_STEPS = 25  # L: 0.5 time units per shooting segment
N_SEGMENTS = 4  # K = 4, the published MIC setting (§2)
BATCH = 64
EPOCHS = 60
LR = 1e-2  # 60 Adam steps at 1e-2 is ~0.6 of parameter travel: enough for either
#            direction to resolve, which is what makes the two arms comparable.
G0 = 0.1  # SDEConfig default: g_phi == g0 identically at initialisation
G_MIN = 1e-3  # the collapse *floor*: g_phi = g_min + softplus(.) can never reach 0
STATE_DIM = 2

#: ``g_phi_norm`` reports ``E||g_phi||_F``, so a constant diagonal ``g = c I`` reads as
#: ``sqrt(D) c``.  Collapse means decay toward this floor, **not** toward zero.
COLLAPSE_FLOOR = math.sqrt(STATE_DIM) * G_MIN

_T0 = torch.tensor(0.0)

#: The traces below are float32 numbers and are quoted to 5 significant figures, so the dtype
#: is pinned rather than inherited.  Several modules here run under float64 (exact closed-form
#: targets), and the global default is what an Adam trajectory rounds against: measured, the
#: two arms of this test separate by 66x in float32 and 47x in float64, which straddles the
#: 50x threshold.  Every such module now restores the default in a fixture, so this pin is a
#: belt-and-braces hermeticity guard, not a workaround for a known leak.


@contextmanager
def _float32() -> Iterator[None]:
    """Run in float32 regardless of what an earlier module left as the global default."""
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        yield
    finally:
        torch.set_default_dtype(old)


# ===========================================================================================
# The detector itself
# ===========================================================================================


def is_collapsing(trace: list[float], *, ratio: float = 0.7, tail: int = 5) -> bool:
    """§4 F2 predicate: has ``E||g_phi||`` decayed monotonically over training?

    Compares the mean of the last ``tail`` epochs against the mean of the first ``tail``.
    Averaging both ends rather than comparing single epochs is not cosmetic: ``g_phi_norm``
    is evaluated on a freshly sampled IC batch every epoch, so a single-epoch comparison
    measures the IC draw as much as the model.

    ``ratio = 0.7`` is a *detection* threshold, not a tuned one: F2 is about direction, and
    a 30% fall over a run is far outside the epoch-to-epoch scatter of either arm here
    (measured: naive falls 20.8x, CRN *rises* 3.1x -- see the two tests below).  A tighter
    threshold would start flagging noise; a looser one would miss a slow bleed.

    This is now the **reference** implementation, deliberately kept.  Wave 0.5 added the
    production detector ``sde.train.collapse_verdict``, which applies a stricter three-part
    criterion (Welch test on the fall, Spearman monotonicity, one half-life of the excess
    over the floor).  Keeping this coarse ratio predicate beside it is what stops the two
    from drifting apart silently: ``test_the_production_detector_agrees_with_the_reference``
    pins them to the same verdict on both measured arms.  Do not delete it in favour of the
    import -- the swap would weaken the CRN arm, where a *stricter* detector makes the
    required ``not collapsed`` easier to satisfy rather than harder.
    """
    if len(trace) < 2 * tail:
        raise ValueError(f"trace of {len(trace)} epochs is too short for tail={tail}")
    return sum(trace[-tail:]) < ratio * sum(trace[:tail])


# ===========================================================================================
# Training rig
# ===========================================================================================


def _em(drift: object, diffusion: object, z: Tensor, dws: Tensor) -> Tensor:
    """Euler-Maruyama over pre-drawn increments ``dws`` ``(n_steps, B, D)``; returns ``(B, D)``.

    ``dws`` already carries the ``sqrt(dt)`` scaling.  Only the segment *endpoint* is
    returned -- the continuity term is the only consumer and keeping the interior states
    would triple the graph for nothing.
    """
    for dw in dws:
        z = z + drift(_T0, z) * DT + diffusion(_T0, z) * dw  # type: ignore[operator]
    return z


def _train_trace(*, crn: bool, seed: int) -> list[float]:
    """Train ``MPINeuralSDE`` under :class:`PointwiseContinuity` alone; return the F2 trace.

    Multiple shooting exactly as §2 defines it: every segment starts from the **true** state
    at its left boundary (detached, hence ``no_grad`` on the reference roll-out) and its
    predicted endpoint is penalised against the **true** state at the next boundary -- not
    against the next segment's initial condition, which would supply no gradient toward the
    data at all.

    The K segments are rolled in one batched EM call of ``(K*B, D)`` rather than a python
    loop over segments: identical arithmetic, one graph, ~4x faster.

    Args:
        crn: reuse the reference's Brownian increments for the model roll-out (common random
            numbers).  ``False`` is the naive setting F2 warns about.
        seed: seeds the model init and every draw; the whole function is deterministic in it.
    """
    with _float32():
        return _train_trace_inner(crn=crn, seed=seed)


def _train_trace_inner(*, crn: bool, seed: int) -> list[float]:
    """Body of :func:`_train_trace`; always called with the dtype already pinned."""
    torch.manual_seed(seed)
    true = DoubleWell2D(TRUE_SIGMA)
    model = MPINeuralSDE(
        STATE_DIM,
        hidden=32,
        layers=2,
        g_hidden=32,
        g_layers=2,
        g_min=G_MIN,
        g0=G0,
        wrapper="softclamp",  # §4 F9: a saturating clamp has exactly zero gradient at the
        #                       boundary, which stochastic excursions reach far more often
        #                       than deterministic orbits.
    )
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    continuity = PointwiseContinuity()
    gen = torch.Generator().manual_seed(seed + 1000)
    n_steps = N_SEGMENTS * SEG_STEPS
    trace: list[float] = []

    for _ in range(EPOCHS):
        z0 = true.sample_stationary(BATCH, generator=gen)  # exact i.i.d. rho_inf draws
        dws = torch.randn(n_steps, BATCH, STATE_DIM, generator=gen) * math.sqrt(DT)

        # Reference: one realisation of the true process, the data the method is given.
        with torch.no_grad():
            z, boundaries = z0, [z0]
            for k in range(N_SEGMENTS):
                z = _em(true.drift, true.diffusion, z, dws[k * SEG_STEPS : (k + 1) * SEG_STEPS])
                boundaries.append(z)
            bounds = torch.stack(boundaries)  # (K+1, B, D)

        # Drawn only in the naive arm: an unconditional draw would consume `gen` in the CRN
        # arm too and silently decorrelate the two arms' IC batches.
        model_dws = (
            dws
            if crn
            else torch.randn(n_steps, BATCH, STATE_DIM, generator=gen) * math.sqrt(DT)
        )
        # (K*L, B, D) -> (L, K*B, D): step index must be the leading axis for the batched
        # roll, with the K segments folded into the batch.
        model_dws = model_dws.reshape(N_SEGMENTS, SEG_STEPS, BATCH, STATE_DIM)
        model_dws = model_dws.permute(1, 0, 2, 3).reshape(SEG_STEPS, N_SEGMENTS * BATCH, STATE_DIM)

        starts = bounds[:N_SEGMENTS].reshape(N_SEGMENTS * BATCH, STATE_DIM)
        ends = _em(model.drift, model.diffusion, starts, model_dws)
        ends = ends.reshape(N_SEGMENTS, BATCH, STATE_DIM)

        # Interfaces only: the last segment's endpoint has no successor to be stitched to.
        loss = continuity(ends[: N_SEGMENTS - 1], bounds[1:N_SEGMENTS])
        opt.zero_grad()
        loss.backward()
        opt.step()

        trace.append(model.g_phi_norm(z0))  # THE §4 F2 DIAGNOSTIC, once per epoch
    return trace


@pytest.fixture(scope="module")
def naive_trace() -> list[float]:
    """The collapsing arm.  Module-scoped: three tests read it, one 1 s run produces it."""
    return _train_trace(crn=False, seed=0)


@pytest.fixture(scope="module")
def crn_trace() -> list[float]:
    """The control arm: same loss, same model, same optimiser, shared Brownian increments."""
    return _train_trace(crn=True, seed=0)


# ===========================================================================================
# 1.  The detector fires
# ===========================================================================================


def test_pointwise_continuity_collapses_g_phi(naive_trace: list[float]) -> None:
    """``E||g_phi||`` decays monotonically under the naive continuity term (§4 F2).

    Measured (60 epochs, ``sigma_true = 0.5``, seed 0)::

        epoch   0   6  12  18  24  30  36  42  48  54
        E|g|  .140 .127 .102 .066 .038 .022 .014 .010 .009 .007

        start 0.14016  ->  end 0.00674     (20.8x decay)
        collapse floor sqrt(D) g_min = 0.00141

    The start is ``sqrt(D) * g0 = 0.1414`` up to the IC batch: the diffusion head's final
    layer is zero-initialised, so ``g_phi == g0`` identically at epoch 0.  The end is 4.8x
    the floor and still falling, i.e. the run is on its way to the floor, not resting at a
    finite noise level.
    """
    assert is_collapsing(naive_trace), naive_trace

    # Start pinned to the analytic init value: if this drifts, the trace below is measuring
    # a different model and the decay ratio quoted above is meaningless.
    assert naive_trace[0] == pytest.approx(math.sqrt(STATE_DIM) * G0, rel=0.05)
    assert naive_trace[-1] < 0.1 * naive_trace[0]
    # Decayed toward the floor but not through it -- g_min is a hard lower bound, so a
    # value below it would be an arithmetic bug in the head, not a worse collapse.
    assert COLLAPSE_FLOOR <= naive_trace[-1] < 10.0 * COLLAPSE_FLOOR


def test_the_collapse_is_monotone_not_a_single_step(naive_trace: list[float]) -> None:
    """Decay is sustained across the whole run, which is what F2 says to look for.

    F2's wording is *monotone decay toward zero*, not "ends lower than it started".  A model
    that dipped once and recovered would satisfy a start-vs-end test and is a different
    (benign) phenomenon.  Measured: every one of the 6 consecutive 10-epoch block means
    falls, i.e. 5/5 strictly decreasing steps.
    """
    block = EPOCHS // 6
    means = [sum(naive_trace[i : i + block]) / block for i in range(0, EPOCHS, block)]
    assert all(b < a for a, b in pairwise(means)), means


# ===========================================================================================
# 2.  The detector stays silent when it should  (the half that makes it a detector)
# ===========================================================================================


def test_common_random_numbers_do_not_collapse_g_phi(crn_trace: list[float]) -> None:
    """Same loss, shared Brownian path: ``g_phi`` **rises** toward the true sigma (§4 F1/F2).

    Measured (60 epochs, seed 0)::

        epoch   0   6  12  18  24  30  36  42  48  54
        E|g|  .143 .157 .205 .333 .502 .395 .371 .447 .456 .425

        start 0.14317  ->  end 0.44463      truth sqrt(D) sigma = 0.70711

    Direction, not convergence: 60 epochs gets 63% of the way to the true noise level and
    nothing here should be read as a fitted sigma.  What the arm establishes is that the
    naive arm's decay is caused by the *mismatched noise realisation* and not by the
    continuity term touching ``g_phi`` at all -- so :func:`is_collapsing` is measuring F2
    rather than measuring Adam.
    """
    assert not is_collapsing(crn_trace), crn_trace
    assert crn_trace[-1] > 2.0 * crn_trace[0]
    # Moving toward the truth from below, and not overshooting it wildly: sqrt(D)*sigma.
    truth = math.sqrt(STATE_DIM) * TRUE_SIGMA
    assert crn_trace[0] < crn_trace[-1] < 1.5 * truth


# ===========================================================================================
# 3.  The production detector and the reference predicate cannot drift apart
# ===========================================================================================


def test_the_production_detector_agrees_with_the_reference(
    naive_trace: list[float], crn_trace: list[float]
) -> None:
    """``sde.train.collapse_verdict`` reproduces :func:`is_collapsing` on both measured arms.

    Wave 0.5 moved the F2 diagnostic into ``src`` as :func:`~mpinde.sde.train.collapse_verdict`
    while this file kept its own coarse ratio predicate.  Two implementations of one criterion
    is exactly the drift that makes a diagnostic untrustworthy, so this test pins them
    together on the only two curves whose correct verdict is independently established (by
    the algebra in the module docstring, not by either detector).

    The two are *not* redundant, which is why both survive: :func:`is_collapsing` asks only
    whether the tail fell by 30%, while ``collapse_verdict`` additionally requires the fall to
    clear its own Monte-Carlo error, the curve to be monotone by a Spearman test, and the
    excess over the floor ``sqrt(D) g_min`` to have halved at least once.  Agreement here is
    therefore a real constraint on the production detector and not a tautology.

    NON-VACUITY.  A three-part AND can return ``False`` for a boring reason, so the negative
    arm is required to be negative *on the substance*: the CRN curve must actually rise
    (``fall < 0``) and must have moved away from the floor (``half_lives < 0``), which is
    the opposite sign of collapse rather than an inconclusive verdict.
    """
    naive = collapse_verdict(naive_trace, floor=COLLAPSE_FLOOR)
    crn = collapse_verdict(crn_trace, floor=COLLAPSE_FLOOR)

    assert naive.collapsed is is_collapsing(naive_trace) is True, naive.as_metrics()
    assert crn.collapsed is is_collapsing(crn_trace) is False, crn.as_metrics()

    # Non-vacuity, positive arm: every one of the three conditions cleared on its own margin.
    assert naive.fall > naive.fall_stderr > 0.0, naive.as_metrics()
    assert naive.rho < -0.5, naive.as_metrics()
    assert naive.half_lives >= 1.0, naive.as_metrics()

    # Non-vacuity, negative arm: rejected because the curve rose, not because it was flat.
    assert crn.fall < 0.0, crn.as_metrics()
    assert crn.half_lives < 0.0, crn.as_metrics()
    assert crn.tail_over_floor > 10.0 * naive.tail_over_floor, (
        crn.as_metrics(),
        naive.as_metrics(),
    )


def test_the_collapse_criterion_uses_all_three_of_its_conditions(
    naive_trace: list[float],
) -> None:
    """Each of ``collapse_verdict``'s three conditions is load-bearing, shown one at a time.

    The two training arms above are a real but *blunt* instrument for this: measured by
    mutation, deleting the Spearman condition (ii) entirely, or measuring the half-life from
    zero instead of from the floor (iii), leaves both arms' verdicts unchanged -- they are
    simply not curves that discriminate. So the conditions are isolated here on constructed
    curves, each built so that exactly one condition can move.

    NO TUNED CONSTANTS.  Both fixtures are derived from the *definition* of the condition
    they probe, and each asserts the discriminating property it relies on, so it cannot
    silently stop discriminating.
    """
    floor = COLLAPSE_FLOOR
    base = collapse_verdict(naive_trace, floor=floor)
    w = base.window
    assert base.collapsed is True

    # -- (ii) monotonicity, isolated exactly ------------------------------------------------
    # Permuting only the MIDDLE leaves the first w and last w entries untouched, so head,
    # tail, fall, fall_stderr and half_lives are *identical by construction* and rho is the
    # only quantity that can move.  Sorting the middle ascending makes the curve climb back
    # through the run while still starting high and ending low: a fall, but not the "monotone
    # decay toward zero" F2 names, and F2's wording is the thing under test.
    wandering = naive_trace[:w] + sorted(naive_trace[w:-w]) + naive_trace[-w:]
    v_wander = collapse_verdict(wandering, floor=floor)
    assert v_wander.head == base.head, (v_wander.head, base.head)
    assert v_wander.tail == base.tail, (v_wander.tail, base.tail)
    assert v_wander.half_lives == base.half_lives  # isolation really held
    assert v_wander.rho > 0.0 > base.rho  # non-vacuity: rho moved, and across the threshold
    assert v_wander.collapsed is False, v_wander.as_metrics()

    # -- (iii) the half-life is of the excess over the FLOOR, not of the raw value ----------
    # Geometric decay from 3*phi to 1.7*phi.  The excess over the floor falls 2*phi -> 0.7*phi,
    # i.e. more than one half-life; the raw value falls 3*phi -> 1.7*phi, i.e. less than one.
    # Those two disagree only near the floor, which is exactly where the distinction matters:
    # a head resting just above g_min has collapsed even though its raw value never halved.
    n = 24
    near_floor = [floor + 2.0 * floor * (0.35 ** (k / (n - 1))) for k in range(n)]
    v_floor = collapse_verdict(near_floor, floor=floor)
    # The fixture must actually discriminate, or this test is asserting nothing.
    assert v_floor.tail - floor < 0.5 * (v_floor.head - floor)  # halved over the floor
    assert not v_floor.tail < 0.5 * v_floor.head  # NOT halved in absolute terms
    assert v_floor.collapsed is True, v_floor.as_metrics()
    assert v_floor.half_lives > 1.0, v_floor.half_lives

    # -- (iii) again, from the other side: the arm where (i) and (ii) HOLD and (iii) FAILS ---
    # The `near_floor` fixture above has `collapsed is True`, so DELETING condition (iii)
    # leaves it passing -- measured: the whole suite stayed green with (iii) removed from the
    # conjunction.  A condition is only load-bearing if some curve is rejected BY IT, so this
    # is the missing arm: a slow linear drift that is significant (i), perfectly monotone
    # (ii), and nowhere near the floor (iii).  Same curve as `sde/train.py::_selftest`.
    #
    #   drift[e] = 0.2 - 2e-4 e over 60 epochs.  Measured verdict:
    #       fall 0.010800, fall_stderr 2.1602e-04  ->  z = 49.99   (i)  holds
    #       rho -1.000000, threshold -0.255166                     (ii) holds
    #       half_lives 0.080884 < 1.0                              (iii) FAILS
    #       tail_over_floor 133.43                                 (not near the floor)
    #       collapsed False        <- flips to True if (iii) is dropped
    drift = [0.2 - 0.0002 * e for e in range(60)]
    v_drift = collapse_verdict(drift, floor=floor)
    # 1.96 rather than the production `_Z95 = 1.95996...`: a marginally TIGHTER quantile, so
    # (i) and (ii) are asserted to hold with more margin than the detector itself requires.
    assert v_drift.fall > 1.96 * v_drift.fall_stderr > 0.0, v_drift.as_metrics()
    assert v_drift.rho < -1.96 * v_drift.rho_stderr, v_drift.as_metrics()
    assert v_drift.half_lives < 1.0, v_drift.as_metrics()
    assert v_drift.collapsed is False, v_drift.as_metrics()
    # Non-vacuity of the *silence*: it is (iii) alone that rejects this curve.  Both other
    # conditions are shown holding above, and the tail is still ~140x its floor, so "not
    # collapsed" here is a statement about magnitude and not an inconclusive verdict.
    assert v_drift.tail_over_floor > 100.0, v_drift.as_metrics()


def test_the_two_arms_separate_by_orders_of_magnitude(
    naive_trace: list[float], crn_trace: list[float]
) -> None:
    """The diagnostic's signal is 66x, not a few percent -- so the threshold is not delicate.

    Measured final values: naive ``0.00674`` vs CRN ``0.44463``.  Any threshold between them
    classifies both arms correctly, which is the honest way to state that ``ratio = 0.7`` in
    :func:`is_collapsing` is not a tuned number.
    """
    assert crn_trace[-1] > 50.0 * naive_trace[-1]


# ===========================================================================================
# 3.  The diagnostic is actually *recorded*, every epoch, by the real ledger
# ===========================================================================================


def test_g_phi_trace_is_logged_every_epoch_through_the_ledger(tmp_path) -> None:
    """F2 requires the diagnostic **logged per epoch**; assert that against ``core.ledger``.

    A trace that only lives in a local list satisfies no audit: §8.1 requires every number to
    trace to a run directory.  ``Run.log`` takes scalars (repeated keys overwrite), so a
    per-epoch series belongs in an artefact via ``Run.save_json``, with the F2 verdict itself
    logged as a scalar so it lands in the ledger row.

    Run under ``tmp_path`` roots, never the repo's ``runs/`` and ``RESULTS_LEDGER.md``: a
    test that appends to the committed ledger would forge audit rows.
    """
    cfg = RunConfig(
        name="f2-collapse-probe",
        method="NeuralSDE",
        system="double_well_2d",
        notes="Wave 0 F2 detector exercise; not a result.",
        core=replace(CoreConfig(), seed=0, dt=DT, epochs=EPOCHS),
        sde=replace(SDEConfig(), continuity_loss="pointwise", g0=G0, g_min=G_MIN),
    )
    trace = _train_trace(crn=False, seed=0)

    with open_run(cfg, root=tmp_path / "runs", ledger=tmp_path / "ledger.md") as run:
        path = run.save_json("g_phi_trace.json", trace)
        run.log(
            g_phi_start=trace[0],
            g_phi_end=trace[-1],
            g_phi_floor=COLLAPSE_FLOOR,
            f2_collapsed=int(is_collapsing(trace)),
        )

    logged = json.loads(path.read_text(encoding="utf-8"))
    assert len(logged) == EPOCHS, f"F2 diagnostic must be one value per epoch, got {len(logged)}"
    assert logged == trace
    assert json.loads((run.dir / "metrics.json").read_text(encoding="utf-8"))["f2_collapsed"] == 1
