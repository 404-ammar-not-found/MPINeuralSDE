r"""Experiment 1 -- the sanity configuration.  Pre-registered here, nothing hardcoded in code.

Spec section: §5 Tier 1 (2D coupled double well, the primary testbed), §6 (the six axes),
§8.1 (every number traces to a committed run directory), §8.2 (pre-register before comparing).

WHAT THIS CONFIGURATION IS FOR, AND WHAT IT IS NOT
==================================================
Exp 1 answers two questions and **no others**:

A. does the pipeline produce an admissible ledger row end to end -- config -> seeding -> IC
   sampling -> SDE training with the composite loss -> checkpoint -> the six-axis §6
   evaluation -> ``MetricResult``s carrying Monte-Carlo error -> a committed run directory
   -> a row in ``RESULTS_LEDGER.md``;
B. what does one run cost, per stage, so experiments 2 and 3 can be sized from a measurement
   instead of a guess.

It is **not a result**.  ``SEEDS`` has two entries and §8.4 requires >= 5, so
``experiments.exp1_sanity`` refuses to emit a Table-3 aggregate and every row it writes
carries ``split = "val"``.  A number produced by this configuration may not be quoted as a
comparison between methods; the comparison machinery is exercised here only to prove it runs.

WHY EACH NON-DEFAULT VALUE IS WHAT IT IS
========================================
Every deviation from the :mod:`mpinde.core.config` defaults is a constraint, not taste.

``core.t1 = 2.0`` with ``core.dt_obs = 0.1``
    ``n_obs = 21``, i.e. 20 observation intervals, divisible by ``mic_num_segments = 4``
    (``CoreConfig.n_segments_ok``, required by MIC).  Short window: exp 1 measures wiring and
    cost, and a long window buys neither.

``core.dt = 0.02``
    Euler--Maruyama stability, not preference.  The Tier-1 drift is cubic
    (:math:`16(x_1+x_2)^3`), so from :math:`|x_1+x_2| \sim 4` one EM step of 0.04 moves the
    state further than the well separation and the **reference** diverges before the model is
    involved (§4 F12).  ``tests/test_sde_train.py`` measured 0.04 as the divergence threshold
    for this drift; 0.02 is one halving inside it.

``core.ic_low/ic_high = (-0.6, 0.6)^2``
    The same stability constraint from the other end: the IC box must not start a path where
    the cubic drift is already stiff.  Contains both wells :math:`(\pm 1/4, \pm 1/4)` and the
    saddle, so MIC has both basins to cover.

``core.out_wrapper = "softclamp"``
    §4 F9: a hard ``clamp`` has exactly zero gradient at the boundary, and stochastic
    excursions reach the boundary far more often than deterministic orbits do.  The published
    ODE net uses ``clamp``; the SDE stack should not inherit it.

``core.lr = 3e-3``, ``core.epochs = 60``
    ``lr`` is the published ODE value, which transfers because the exp-1 data loss is
    pathwise MSE (the §4 F7 warning is about likelihood-scale objectives).  60 epochs is a
    **cost probe**, chosen so that ``collapse_verdict`` has its minimum 6 epochs many times
    over and so a run finishes in seconds.  It is not a converged budget and no claim here
    depends on convergence.

``sde.data_loss = "pathwise_mse"``, ``continuity_loss = "pointwise"``, ``physics_anchor = "drift"``
    The cheapest implemented objectives, chosen for a cost probe; the paper trains under
    ``em_nll`` / ``lna`` (``configs/extrapolation.py``).  ``sde/train.py`` raises
    ``NotImplementedError`` rather than substituting for an unimplemented level, so the
    objective named here is the one optimised.  Pathwise MSE is admissible only under
    declared common random numbers (§4 F1), which ``sde.crn = True`` supplies and
    ``PathwiseMSE`` enforces.

``sde.n_paths = 1``
    One Brownian path per IC per step.  The IC batch (``mic_batch = 64``) is where the Monte
    Carlo lives during training; evaluation carries its own, much larger, ensemble.

``eval.t_long = 20.0``, ``eval.dt_eval = 5e-3``
    ``dt_eval`` is 4x finer than the training ``dt`` -- the §9 discretisation-artefact rule
    requires strictly finer, and 4x is the cheapest ratio that is unambiguous.  ``t_long``
    is set by axis 3a, not axis 2: at :math:`\sigma = 0.5` the barrier is
    :math:`2V^\ddagger/\sigma^2 = 2`, so the Kramers escape time is O(1)-to-O(10) and a
    20-unit window yields many uncensored crossings.  This is the single most expensive
    number in the file and ``timings.json`` reports what it actually cost.

``eval.n_paths = 256``, ``eval.n_ics = 16``
    Monte-Carlo budget for axes 1, 2 and 4.  §8.5 makes the resulting ``mc_stderr`` a real
    error bar, so these are *reported* alongside every value rather than being a free knob.

``system: sigma = 0.5, circulation = 0.0``
    The **gradient** case.  Detailed balance holds, so the axis-3b entropy production rate
    has the exact known target ``0`` -- a two-sided check that costs nothing.  The
    circulating perturbation (a known non-zero target) is a registered-programme axis,
    not a sanity check.
"""

from __future__ import annotations

from dataclasses import replace

from mpinde.core.config import CoreConfig, EvalConfig, RunConfig, SDEConfig
from mpinde.sde.train import METHODS

__all__ = ["METHODS_EXP1", "SEEDS", "SYSTEM_CIRCULATION", "SYSTEM_SIGMA", "build"]

#: Tier-1 noise amplitude.  Barrier height 2V/sigma^2 = 2 -- metastable but not glassy, so
#: axis 3a sees crossings inside ``eval.t_long`` without a rare-event sampler.
SYSTEM_SIGMA = 0.5

#: 0.0 == the gradient case, whose exact stationary entropy production rate is 0 (§6 axis 3b).
SYSTEM_CIRCULATION = 0.0

#: Two seeds.  **Below the §8.4 minimum of 5, deliberately and visibly**: exp 1 is a cost and
#: wiring probe.  ``experiments.exp1_sanity`` reads this length and refuses to aggregate.
SEEDS: tuple[int, ...] = (0, 1)

#: All four neural methods.  The task floor is ``NeuralSDE`` (no physics, no MIC) and
#: ``MPINeuralSDE`` (both); the two single-ingredient cells cost ~10 s each and exercise the
#: exact branches the §6 ablation grid depends on, so they are not worth omitting.
METHODS_EXP1: tuple[str, ...] = METHODS


def build(method: str, seed: int, *, device: str = "cpu", epochs: int = 60) -> RunConfig:
    """The exp-1 :class:`~mpinde.core.config.RunConfig` for one ``(method, seed)`` cell.

    Args:
        method: one of :data:`METHODS_EXP1`.
        seed: model-training seed; also names the run directory (``ledger.run_dir_for``).
        device: ``"cpu"`` or ``"mps"``; mps is untested here.
        epochs: training budget.  Exposed because it is the one knob exp 1 sweeps to turn a
            wall-clock measurement into a per-epoch rate (Job B).

    Returns:
        A frozen config whose hash names the run directory.  Two cells differ only in
        ``method`` and ``core.seed``, so they cannot collide.
    """
    if method not in METHODS_EXP1:
        raise ValueError(f"method={method!r} must be one of {METHODS_EXP1}")
    return RunConfig(
        name=f"exp1-sanity-{method}",
        method=method,
        system="double_well_2d",
        notes=(
            "Exp 1 sanity / cost probe. NOT a result: 2 seeds (< the 5 of §8.4), "
            "60-epoch budget, split=val. See configs/exp1_sanity.py."
        ),
        core=replace(
            CoreConfig(),
            seed=seed,
            device=device,
            epochs=epochs,
            t0=0.0,
            t1=2.0,
            dt=0.02,
            dt_obs=0.1,
            mic_batch=64,
            mic=method in ("NeuralSDE+MIC", "MPINeuralSDE"),
            mic_num_segments=4,
            hidden=128,
            layers=4,
            lr=3e-3,
            out_wrapper="softclamp",
            ic_low=(-0.6, -0.6),
            ic_high=(0.6, 0.6),
        ),
        sde=replace(
            SDEConfig(),
            data_loss="pathwise_mse",
            continuity_loss="pointwise",
            physics_anchor="drift",
            solver="euler",
            sde_type="ito",
            noise_type="diagonal",
            diffusion_head="diagonal",
            n_paths=1,
            crn=True,
            brownian_stream="train",
        ),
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
