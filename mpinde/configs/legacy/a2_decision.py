r"""approach route A2 go/no-go -- the *trained-run* diffusion-recovery configuration.

Paper section: §5 Tier 1 (2D coupled double well), §4 F2 (the ``E||g_phi||`` collapse
diagnostic), §8.2 (pre-register before comparing).  approach route A2 is
``sde.data_loss = "ozaki"`` (:class:`~mpinde.sde.losses.data_.LocalLinearizationNLL`); route
A1 is ``"em_nll"`` (:class:`~mpinde.sde.losses.data_.EulerMaruyamaNLL`).

WHAT THIS CONFIGURATION IS FOR, AND WHAT IT IS NOT
==================================================
A2 has so far been measured **only with the drift held at truth**.  Under that condition, on
Tier 1 with true ``sigma = 0.5``, the recovered diffusion scale (target 1.0 in units of the
truth) was ``A1 = 0.718`` (-28%) and ``A2 = 1.120`` (+12%) at ``Delta = 0.1``; at
``Delta = 0.2`` A2 was 2.7-3.8x *worse* than A1.  ``Delta = dt_obs = 0.1`` here, i.e. inside
A2's favourable window, deliberately: a route that cannot win where it is favoured is dead,
and one that wins only there is a narrow route rather than a replacement for A1.

The open question -- the only one this configuration answers -- is whether that advantage
**survives when the drift is learned rather than given**.  It is not a six-axis evaluation,
it is not a Table-3 aggregate, and at 3 seeds it is below the §8.4 minimum of 5, so every
row it writes is ``stage = "pilot"`` on a scratch ledger and may not be quoted as a result.

THE METRIC, AND WHY IT IS FREE
==============================
The Tier-1 truth is ``g == sigma * I`` with ``sigma = 0.5`` and ``D = 2``.  The model's
diffusion head is ``diagonal``, and
:meth:`~mpinde.core.nets.DiffusionHead.magnitude` is ``||g(z)||_F`` (``g.flatten(1).norm(-1)``),
which :meth:`~mpinde.sde.model.MPINeuralSDE.g_phi_norm` averages over a fixed state set.  For
an isotropic ``g`` that is ``sigma * sqrt(D)``, so

.. math::  \hat\sigma = \texttt{g\_norm\_final} / \sqrt{D}.

``g_norm_trajectory`` is logged every epoch by :func:`~mpinde.sde.train.train` regardless, so
the whole measurement costs nothing beyond the training itself.  The relation above is
**verified empirically** in ``scripts/legacy/run_a2_decision.py::_selftest`` against both the true
system's own ``diffusion`` and a head with its baseline installed -- it is not assumed.

WHY EACH NON-DEFAULT VALUE IS WHAT IT IS
========================================
The Tier-1 cell is exp 1's (``configs/exp1_sanity.py``), value for value, so that anything
measured here is comparable with the exp-1 cost and wiring numbers.  Only the objective
differs.  The exp-1 rationale is not repeated; what follows is what this file *changes*.

``sde.data_loss in ("em_nll", "ozaki")`` -- **the swept axis, and the only one**
    A1 vs A2.  Everything else is byte-identical between the arms, so the two run
    directories differ in exactly the quantity under test.

``sde.continuity_loss = "lna_boundary"`` in **both** arms
    Forced, not chosen.  ``data_loss="ozaki"`` with the ``SDEConfig`` default
    ``continuity_loss="lna"`` is **refused** by ``sde/train.py``: both terms are
    ``lna_moments`` over one ``dt_obs`` interval scored by the same ``gaussian_nll``, so
    ``L_cont == L_data`` bitwise (known issue G20).  That leaves ``"lna_boundary"`` or
    ``"pointwise"``, and the arms **must share** whichever is picked -- giving A1 ``"lna"``
    and A2 ``"lna_boundary"`` would confound the data term with the continuity term and
    measure neither.

    ``"lna_boundary"`` is not neutral and this file does not pretend otherwise: ``sde/train.py``
    records that it *inflates* ``g_phi`` by +201%/+218% at ``mic_num_segments = 4``.  That
    inflation is **common to both arms**, so it cancels from any ordering statement
    (``sigma_hat(A2)`` above or below ``sigma_hat(A1)``) but **not** from either arm's
    absolute ``|sigma_hat/sigma - 1|``.  The decision rule in ``scripts/legacy/run_a2_decision.py``
    is written around that fact -- it requires the absolute and the ordering test to agree
    and returns INCONCLUSIVE when the inflation dominates, rather than reading a number the
    continuity term produced as a property of the data term.  The ``"pointwise"`` variant
    (which biases ``g_phi`` the other way, toward collapse, §4 F2) is the registered
    robustness control and is a one-line edit to :data:`CONTINUITY_LOSS`.

``core.dt = 0.02 < core.dt_obs = 0.1``
    Required by A2, not preferred: ``sde/train.py`` refuses ``data_loss="ozaki"`` with
    ``core.dt >= core.dt_obs``, because the sub-step would then not subdivide the observation
    interval and ``LocalLinearizationNLL`` would degenerate to exactly ``EulerMaruyamaNLL``
    under an A2 config hash.  The exp-1 value already satisfies it with a 5x ratio.

``method = "MPINeuralSDE"`` -- **and the drift it is anchored to**
    Both flags on, which is the proposed method and the cell any A2 decision has to hold
    for.  It carries ``physics_anchor="drift"``, and ``train(..., f_phys=None)`` defaults
    ``f_phys`` to the *system itself*, i.e. the exact generating drift at
    ``lambda_phys = 1.0``.  So "the drift is learned" here means "learned under an oracle
    drift residual", which is weaker than a free drift and closer to the drift-held-at-truth
    condition A2 was already measured under (§9 circularity).  Stated, not hidden: the free
    control is ``METHOD = "MPINeuralSDE"`` (MIC, no physics term), a one-line edit, and a
    GO verdict that does not reproduce there is a GO for the anchored cell only.

``core.epochs = 300``
    Read off the measured ``g_norm_trajectory``, not guessed.  ``qv_init`` starts the head at
    the realised quadratic variation, so the curve is a relaxation from near-truth rather
    than a climb from zero; on a 300-epoch seed-0 probe (25-epoch block means of
    ``sigma_hat``) A1 is inside [0.467, 0.476] from epoch 0 and A2 settles into
    [0.500, 0.530] by epoch ~25, both flat to <1% over the last third.  8 epochs is *not*
    enough -- the smoke budget reports A1 0.459 / A2 0.460, i.e. A2 has not yet separated.

    **Caveat, stated because it would otherwise read as convergence.**  ``lr_schedule`` is
    cosine, so ``E||g_phi||`` freezes at the end of *any* budget: the last-25-epoch standard
    deviation is 0.0000 at 300 epochs because the learning rate is 0, not because the run
    converged.  What licenses 300 is that the *level* is budget-stable, not the flatness of
    the tail: measured seed-0, 150 vs 300 epochs, A1 0.4726 -> 0.4727 and A2 0.5266 ->
    0.5179, i.e. a budget sensitivity of <= 1.7% against an arm separation of ~10%.  The
    whole 2 x 3 x 300 grid costs ~5 minutes on one laptop core, so there is nothing to buy
    by cutting to 150.

``eval.n_ics = 16``
    The validation IC count :func:`~mpinde.sde.train.train` uses for checkpoint selection.
    Nothing else in ``EvalConfig`` is read -- there is **no six-axis evaluation here**; it
    was measured at ~1137 s per run, which is 20x this experiment's entire training cost.

``SEEDS = (0, 1, 2)``
    Three.  Below the §8.4 minimum of 5, deliberately and visibly: this is a go/no-go probe
    whose output is a decision about whether to *spend* the budget for 5, not a comparison.

THE DELTA SWEEP (G11): OVER WHICH ``Delta`` DOES A2 ACTUALLY BEAT A1?
====================================================================
The single-``Delta`` decision above is run at ``Delta = 0.1``, A2's favourable point.  The
registered G11 question is the *range*: drift-held-at-truth, A2 won at ``Delta = 0.1``
(+12% vs A1's -28%) and **lost** at ``Delta = 0.2`` (2.7-3.8x worse).  :data:`DT_OBS_LADDER`
locates that crossover in a trained run.  ``build`` takes ``dt_obs``; everything else is
held, so the two arms remain byte-identical at every rung.

``DT_OBS_LADDER = (0.05, 0.1, 0.125, 0.25, 0.5)`` -- **and why 0.2 is not in it**
    ``CoreConfig.n_obs = round((t1 - t0)/dt_obs) + 1`` and MIC requires
    ``(n_obs - 1) % mic_num_segments == 0``.  At ``t1 = 2.0``, ``K = 4``, that admits only
    ``Delta`` dividing the window into a multiple of 4 intervals, i.e. the ladder above.
    ``Delta = 0.2`` gives 10 intervals, which is **not** divisible by 4, and it is left out
    rather than rescued: lengthening ``t1`` would confound ``Delta`` with the horizon and
    dropping to ``K = 2`` would confound it with the segmentation, and the whole point of
    the sweep is that ``Delta`` is the only thing moving.  The drift-held ``Delta = 0.2``
    result is therefore bracketed by the 0.125 and 0.25 rungs, not reproduced at its own
    value.

**Confound 1, stated because the sweep cannot remove it: ``Delta`` moves ``n`` too.**
    ``sde/train.py`` wires A2's propagation step to ``core.dt`` (``LocalLinearizationNLL(
    dt=dt_grid, sub_dt=core.dt)``), and ``lna_moments`` takes ``n = ceil(Delta/sub_dt)``
    steps.  ``core.dt = 0.02`` is an Euler-Maruyama stability constraint for this cubic
    drift and is **not** raised, so ``n`` rises with ``Delta``: 3, 5, 7, 13, 25 up the
    ladder.  A2's residual ``O(h)`` truncation is ``~1/n``, so **A2 is at its least accurate
    at the fine end**, in the opposite direction to A1's ``O(Delta)`` bias.  The sweep
    measures the *shipped* estimator, ``n`` and all -- which is the quantity a run of this
    repository would actually get -- but ``n`` must be quoted per rung, and the runner
    prints it.

**Confound 2: the transition count falls as ``Delta`` grows.**
    ``n_transitions = (n_obs - 1) * mic_batch`` at fixed ``mic_batch = 64``: 2560, 1280,
    1024, 512, 256 up the ladder.  ``sigma_hat`` is an estimate from those transitions, so
    its sampling noise *grows* toward the coarse end.  ``mic_batch`` is deliberately **not**
    rescaled to compensate -- that would move a second axis -- so the seed spread is the
    thing that carries this, and the table prints both.
"""

from __future__ import annotations

from dataclasses import replace

from mpinde.core.config import CoreConfig, EvalConfig, RunConfig, SDEConfig

__all__ = [
    "ARMS",
    "CONTINUITY_LOSS",
    "DT_OBS",
    "DT_OBS_LADDER",
    "EPOCHS",
    "METHOD",
    "SEEDS",
    "SYSTEM_CIRCULATION",
    "SYSTEM_SIGMA",
    "build",
]

#: Tier-1 noise amplitude -- the number ``sigma_hat`` is scored against.  Same as exp 1.
SYSTEM_SIGMA = 0.5

#: 0.0 == the gradient case (exp 1's).  Irrelevant to diffusion recovery, held fixed anyway.
SYSTEM_CIRCULATION = 0.0

#: The swept axis: approach route A1 vs route A2.  Nothing else differs between the arms.
ARMS: tuple[str, ...] = ("em_nll", "ozaki")

#: Three seeds; §8.4 wants >= 5.  See the module docstring: this is a decision, not a result.
SEEDS: tuple[int, ...] = (0, 1, 2)

#: Shared by both arms.  See the docstring: A2 refuses "lna", so this is forced, and giving
#: the arms different levels would confound the comparison outright.
CONTINUITY_LOSS = "lna_boundary"

#: Both flags on -- the proposed method.  "NeuralSDE+MIC" is the free-drift control.
METHOD = "MPINeuralSDE"

#: Default budget; picked from the measured plateau of ``E||g_phi||``, see the docstring.
EPOCHS = 300

#: The registered single-Delta point: A2's favourable window (drift-held +12% vs A1's -28%).
DT_OBS = 0.1

#: The G11 sweep ladder.  Every value divides [t0, t1] = [0, 2] into a multiple of
#: ``mic_num_segments = 4`` intervals, which is what ``CoreConfig.n_segments_ok`` demands.
#: ``Delta = 0.2`` is absent because 10 intervals is not divisible by 4 -- see the docstring.
DT_OBS_LADDER: tuple[float, ...] = (0.05, 0.1, 0.125, 0.25, 0.5)


def build(data_loss: str, seed: int, *, device: str = "cpu", epochs: int = EPOCHS,
          method: str = METHOD, dt_obs: float = DT_OBS) -> RunConfig:
    """The A2-decision :class:`~mpinde.core.config.RunConfig` for one ``(arm, seed)`` cell.

    Args:
        data_loss: one of :data:`ARMS` -- ``"em_nll"`` (A1) or ``"ozaki"`` (A2).
        seed: model-training seed; also names the run directory (``ledger.run_dir_for``).
        device: ``"cpu"`` or ``"mps"``.  ``"mps"`` currently raises inside ``sde/train.py``.
        epochs: training budget.
        method: :data:`METHOD` (oracle drift anchor) or ``"NeuralSDE+MIC"`` (free drift).
        dt_obs: the observation interval ``Delta``; the G11 sweep axis.  Defaults to
            :data:`DT_OBS`, so the single-Delta decision run is unchanged.

    Returns:
        A frozen config whose hash names the run directory.  Two cells differ only in
        ``sde.data_loss``, ``core.seed`` and ``core.dt_obs``, so they cannot collide.

    Raises:
        ValueError: if ``dt_obs`` is off the legal ladder (MIC segmentation), or if it does
            not leave room for A2's sub-step.  Both are checked *here* rather than left to
            ``sde/train.py`` so a sweep dies at build time, before any run directory or
            ledger row exists for a cell that cannot train.
    """
    if data_loss not in ARMS:
        raise ValueError(f"data_loss={data_loss!r} must be one of {ARMS}")
    core = replace(
        CoreConfig(),
        seed=seed,
        device=device,
        epochs=epochs,
        t0=0.0,
        t1=2.0,
        dt=0.02,
        dt_obs=dt_obs,
        mic_batch=64,
        mic=True,
        mic_num_segments=4,
        hidden=128,
        layers=4,
        lr=3e-3,
        out_wrapper="softclamp",
        ic_low=(-0.6, -0.6),
        ic_high=(0.6, 0.6),
    )
    if not core.n_segments_ok:
        raise ValueError(
            f"dt_obs={dt_obs} splits [0, 2] into {core.n_obs - 1} intervals, which is not "
            f"divisible by mic_num_segments=4 (CoreConfig.n_segments_ok). The legal ladder "
            f"at this horizon is {DT_OBS_LADDER}; Delta=0.2 is not on it, and t1 or K may "
            "not be moved to admit it -- that would confound the horizon or the "
            "segmentation with Delta. See configs/legacy/a2_decision.py."
        )
    if not core.dt < core.dt_obs:
        raise ValueError(
            f"dt_obs={dt_obs} <= core.dt={core.dt}: data_loss='ozaki' is refused by "
            "sde/train.py "
            "unless the sub-step strictly subdivides the observation interval (it would "
            "otherwise degenerate to em_nll under an A2 config hash). core.dt=0.02 is an "
            "Euler-Maruyama stability constraint for this cubic drift and is not raised, so "
            f"the fine end of the ladder is {DT_OBS_LADDER[0]}."
        )
    return RunConfig(
        name=f"a2-decision-{data_loss}",
        method=method,
        system="double_well_2d",
        notes=(
            "approach route A2 go/no-go: sigma recovery with the drift learned. NOT a result: "
            f"3 seeds (< the 5 of §8.4), no six-axis eval, continuity={CONTINUITY_LOSS} "
            "inflates g_phi in both arms. See configs/legacy/a2_decision.py."
        ),
        core=core,
        sde=replace(
            SDEConfig(),
            data_loss=data_loss,
            continuity_loss=CONTINUITY_LOSS,
            physics_anchor="drift",
            solver="euler",
            sde_type="ito",
            noise_type="diagonal",
            diffusion_head="diagonal",
            n_paths=1,
            crn=True,
            brownian_stream="train",
        ),
        # Only ``n_ics`` is read (validation ICs for checkpoint selection). There is no
        # six-axis evaluation in this experiment, so the rest is exp 1's, held fixed purely
        # so the config hash stays a function of the axis under test.
        eval=replace(
            EvalConfig(),
            n_paths=256,
            n_ics=16,
            t_long=20.0,
            dt_eval=5e-3,
            solver="euler",
            seeds=SEEDS,
            brownian_stream="eval",
        ),
    )
