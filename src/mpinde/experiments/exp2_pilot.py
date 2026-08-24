r"""Experiment 2 -- the go/no-go pilot.  Its job is to say *don't spend the money*.

Paper sections: §4 F2 (variance collapse), §6 (the ablation grid is the paper), §8.3
(test-set hygiene), §8.4 (>= 5 seeds), §8.5 (Monte-Carlo error), §8.7 (losing runs stay in
the ledger).  The statistics live in :mod:`mpinde.experiments.power`; this module runs the
training and assembles the verdict.

What it decides, cheapest and most decisive first
=================================================

**(a) Does ``g_phi`` collapse?** (§4 F2.)  If the diffusion decays monotonically toward the
``sqrt(D) * g_min`` floor, the model is a Neural ODE wearing a hat and every downstream
number is about a deterministic model.  This is binary, it costs one run, and it
short-circuits the rest: :func:`run_pilot` trains the combined cell at the first seed
first, reads :meth:`mpinde.sde.train.SDETrainResult.collapse`, and returns ``NO-GO``
without training the other eleven cells if it fires.  The detector is
:func:`mpinde.sde.train.collapse_verdict` -- three derived tests, no tuned thresholds --
and is used unmodified.

**(b) Is the closure effect resolvable at all?**  The four cells that *are* the §6 claim
(``{physics, MIC} x {off, on}``) at reduced epochs, on validation ICs, three seeds, Tier-1
only.  :func:`mpinde.experiments.power.compare_cells` then reports the gap, the seed
spread, the Monte-Carlo error (separately -- §8.5), the exact permutation p-value and the
seed count the full run would need.  If that count is far above five, the §6 design cannot
succeed as written and the honest move is to change the design, not to run it.

**(c) Does the drift-diffusion coupling head do anything?** (§3 -- the actual novelty.)
Needs Tier 3, where the CLE gives the coupling a hard analytic target.  See
:func:`coupling_probe`: as of this writing the probe **cannot run**, for two independent
structural reasons it reports rather than works around, and the pilot downgrades any
``GO`` to ``CONDITIONAL`` because the headline claim is untested.

The decision rule is docs/preregistration.md P1-P6, and nothing else
==================================================================

Every branch of :func:`_decide` is one of the five registered rules, named by its ``P``
number, and all five are evaluated and reported on **every** run -- not just the first one
that fires -- so a reader can check the pilot against its own registration line by line.
:func:`_evaluate_rules` produces one :class:`RuleOutcome` per rule; :func:`_decide` only
chooses which fired outcome to report first.

Until 2026-07-27 that was not true, and the 2026-07-27 amendment records the four defects:
P1 tested *any* cell instead of the MPINeuralSDE cell on >= 2 seeds; P2 used a different
statistic and a different threshold (25 here, 15 registered) from the one registered; P4 and
P5 were absent from the code entirely, so the pilot could not evaluate its own rule.  The
statistics all now live in :mod:`mpinde.experiments.power`, which is the single source of
truth for P2's effect size, its seed requirement and its bands, and which
docs/preregistration.md now cites by function name so the two cannot drift apart again.

Test-set hygiene (§8.3), stated precisely
=========================================

Every score here is computed on the **validation** split
(:func:`mpinde.core.seeding.split_context` with ``split="val"``) -- one fixed set, shared by
every cell, every seed and every experiment, and structurally not the set any reported number
may use.  §8.3 allows one final evaluation per configuration on the reported set; a pilot is
by definition tuning, so it must never touch it.

That is now a property of the code rather than of this paragraph.  The ``test`` split has its
own master seed (:data:`mpinde.core.seeding.SPLIT_SEEDS`), so no choice of stream name here
can reach it -- entropy is ``sha256(seed, stream)`` and the seeds differ -- and
:func:`mpinde.core.seeding.split_context` refuses ``split="test"`` without a claim receipt
from :func:`mpinde.core.ledger.claim_test_eval`, which records, once per configuration, that
a configuration has spent its single test evaluation.  Nothing in this module claims one.
Before 2026-07-27 there was no test split at all: "the pilot never touches the reported ICs"
was true only because the reported ICs did not exist.
The model and truth ensembles are driven by **independent** Brownian streams
(``"eval:model:<i>"`` / ``"eval:truth:<i>"``), because a two-sample distributional distance
under common random numbers measures the pathwise error, not the distance between laws.

The score
=========

Per validation IC, the **unbiased energy distance** (:func:`mpinde.metrics.distributional.
energy_distance`) between the model's terminal-state ensemble and the truth's, averaged
over ICs; lower is better.  Chosen because it is bandwidth-free, is exactly zero in
expectation when the two laws agree, and is a *distributional* score -- the §6 axis-1
quantity -- rather than the pathwise MSE the model was trained on.  Its Monte-Carlo error
is the standard error of that mean across ICs, which already contains each IC's own
sampling noise; the per-IC bootstrap is therefore not used (``n_bootstrap=2``, its minimum,
is passed and its output discarded).

Measured null floor, Tier 1, 16 ICs x 64 paths, ``t = 10``, ``dt = 0.01`` (2026-07-27):
truth-vs-truth scores ``-0.0022 +/- 0.0022``, i.e. statistically zero, while an untrained
model scores ``1.31 +/- 0.25``.  :func:`run_pilot` re-measures that floor at the spec's own
sample sizes and reports it, so a gap can be read against the resolution of the score
itself.

Epistemics: a reliable kill-switch, a weak green light
======================================================

**This output is not a prediction of success.**  A reduced-epoch pilot compares methods at
a point on the optimisation trajectory that is not the point the paper reports, and
methods can and do separate differently at full length.  Concretely:

* A ``NO-GO`` from collapse is close to decisive.  ``g_phi`` collapsing at 200 epochs is
  not something 3,000 epochs of the same objective repairs; the mechanism (§4 F2) is a bias
  in the loss, not a transient.
* A ``NO-GO`` from "the gap is far below the noise floor" is strong but not proof: an
  inductive bias that needs longer to pay off would look like this.
* A ``GO`` is **weak**.  It says the effect was visible early; it does not say it survives
  to convergence, on the reported ICs, on the other three testbeds, or against the nine
  required baselines.  Nothing here licenses the sentence "the full experiment will work".

The required-seed count is a **lower bound** on the seeds the full run needs *if* the
epoch reduction under-separates the methods, which is the expected direction (physics and
continuity anchors are inductive biases whose benefit accumulates with optimisation, so the
cells sit closer together early, the effect size is smaller, and the seed requirement comes
out larger).  It can bias the other way if a cell converges faster but plateaus in the same
place.  Which happened is not knowable from a reduced-epoch run -- see
:mod:`mpinde.experiments.power` for the full statement.

Cost model
==========

:attr:`PilotVerdict.cost` reports **measured** wall-clock: seconds per run and seconds per
epoch, from ``time.perf_counter`` around each :func:`mpinde.sde.train.train` call.  The
projection to a full-length run is a single stated multiplication by
``full_epochs / pilot_epochs`` and is labelled as such; it assumes per-epoch cost is
constant in epoch index, which it is here because the epoch loop does identical work every
epoch (fixed batch, fixed grid, fixed solver step).  It does **not** cover evaluation, the
other three testbeds, or any device other than the one it ran on.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from mpinde.core.config import CoreConfig, RunConfig
from mpinde.core.ic_samplers import ICSampler, MICSampler, UniformSampler
from mpinde.core.ledger import LEDGER_PATH, RUNS_ROOT, open_run
from mpinde.core.protocols import BaseSystem, DynamicalSystem
from mpinde.core.seeding import SPLIT_SEEDS, SeedContext, split_context, split_stream
from mpinde.experiments import costing
from mpinde.experiments.evaluation import six_axis_report
from mpinde.experiments.exp3_full import run_config
from mpinde.experiments.grid import HEADLINE_DATA_LOSS, Cell, Testbed, testbed
from mpinde.experiments.power import (
    PRIMARY_INTERACTION_SCALE,
    SEEDS_INFEASIBLE,
    SEEDS_REGISTERED,
    GapStat,
    PowerResult,
    compare_cells,
    paired_gap,
)
from mpinde.metrics.distributional import energy_distance
from mpinde.sde.solvers import SDESolver
from mpinde.sde.train import train
from mpinde.systems.sde.chemical_langevin import Brusselator, cle_residual
from mpinde.systems.sde.double_well_2d import DoubleWell2D

__all__ = [
    "ALLOWED_DIVERGENCES",
    "CELLS",
    "HEADLINE_CELL",
    "P1_MIN_COLLAPSED_SEEDS",
    "STAGE",
    "CellRun",
    "PilotSpec",
    "PilotVerdict",
    "RuleOutcome",
    "coupling_probe",
    "p3_distinguishable",
    "pilot_cell",
    "run_pilot",
]

#: The four cells that are the §6 closure claim, label -> ``mpinde.sde.train.METHODS`` name.
#: ``"both"`` is trained first (§4 F2 short-circuit), which is why the mapping is ordered.
CELLS: dict[str, str] = {
    "both": "MPINeuralSDE",
    "phys": "NeuralSDE+phys",
    "mic": "NeuralSDE+MIC",
    "base": "NeuralSDE",
}

#: Cell label -> the two §6 grid axes the cell *is*: ``(physics anchor, MIC on)``.  The
#: trainer's method string is then :attr:`mpinde.experiments.grid.Cell.method`, derived from
#: these two, so this table and :data:`CELLS` cannot disagree about what a cell is -- checked
#: in :func:`_selftest`.
_CELL_AXES: dict[str, tuple[str, bool]] = {
    "both": ("drift", True),
    "phys": ("drift", False),
    "mic": ("none", True),
    "base": ("none", False),
}
_CELL_BY_METHOD: dict[str, str] = {method: cell for cell, method in CELLS.items()}

#: Ledger stage of every row this module writes (§8.2, ``core.ledger.LEDGER_STAGES``).  A
#: pilot row is never a result: it is reduced-epoch, it is scored on validation ICs, and it
#: exists to decide whether to spend money.  All three experiments append to the same
#: ``RESULTS_LEDGER.md``, so without this tag a pilot row is indistinguishable from a graded
#: one.
STAGE = "pilot"

#: The §5 tiers this pilot runs on, resolved from the Experiment-3 grid.
TIER1 = testbed("double_well_2d")
TIER3 = testbed("brusselator_cle")

#: Config fields on which a pilot cell may differ from the Experiment-3 grid cell it is a
#: reduced copy of, ``"<sub-config>.<field>"``.  Anything else and :func:`_tier1_cfg` refuses
#: to build the config.
#:
#: **Why this list is the whole point of the module.**  A pilot that trains a different
#: treatment from the run it gates answers a different question, and its verdict then says
#: nothing about the money it is deciding.  Until 2026-07-27 this pilot built its own
#: ``SDEConfig`` and diverged from the grid in four ways at once -- ``weighting`` fixed vs
#: gradnorm, ``continuity_loss`` pointwise vs LNA, ``data_loss`` pathwise-MSE vs em_nll,
#: ``mic_batch`` 32 vs 64 -- and called ``train`` with no ``ic_sampler``, so its "MIC" cells
#: ran multiple-shooting continuity with the MIC IC curriculum switched off.  Its headline
#: finding ("the physics anchor hurts; lambda_phys = 1.0 against a pathwise MSE is
#: dimensionally meaningless") was a finding about ``weighting="fixed"``, which is exactly
#: what the grid's ``weighting="gradnorm"`` exists to fix (§4 F7).
#:
#: * ``name`` / ``notes`` -- cosmetic, and *deliberately* different: both enter the config
#:   hash, so a pilot run can never land in, or be counted as, a graded run's directory.
#: * ``core.epochs`` -- the pilot reduction.  The reason the module exists and the source of
#:   every epistemic caveat in it.
#: * ``core.device`` -- a property of the machine, not of the treatment.
#: * ``eval.*`` -- the *scoring* budget.  These change the precision of the comparison, which
#:   :mod:`mpinde.experiments.power` reports as an error bar; they change nothing that is
#:   trained.  The consequence is that a pilot score is not numerically comparable with an
#:   Experiment-3 score, only with another pilot score -- which is already true of a
#:   reduced-epoch run and is why no pilot number may be reported (§8.3).
ALLOWED_DIVERGENCES: frozenset[str] = frozenset(
    {
        "name",
        "notes",
        "core.epochs",
        "core.device",
        "eval.n_ics",
        "eval.n_paths",
        "eval.seeds",
        "eval.t_long",
        "eval.dt_eval",
        "eval.n_bootstrap",
    }
)

#: :class:`PilotSpec` fields that name a *training* setting and are therefore not the
#: pilot's to choose: each must equal the identically-named
#: :class:`~mpinde.core.config.CoreConfig` default, which is what the grid runs
#: (:meth:`mpinde.experiments.grid.Cell.config` overrides none of them).  They stay as spec
#: fields because ``scripts/run_exp2.py`` exposes them as flags; passing a different value
#: now fails loudly at :class:`PilotSpec` construction rather than silently piloting a
#: treatment nothing else will run.  ``full_epochs`` is checked against ``CoreConfig.epochs``
#: alongside them: it is the denominator of every cost projection in this module, so a wrong
#: value misprices the run it is gating.
_GRID_LOCKED: tuple[str, ...] = ("mic_batch", "t1", "dt", "dt_obs", "lr")

#: Seed and IC stream of the pilot's validation set (§8.3), now owned by
#: :mod:`mpinde.core.seeding`: the pilot draws the *project's* validation split rather than a
#: private one, and the reported test split is a different master seed that nothing can reach
#: without a claim (``core.ledger.claim_test_eval``).  Kept under the old names because the
#: ledger prose refers to them.  The stream names changed with the move, so pilot scores
#: measured before 2026-07-27 are not comparable with ones measured after it.
VAL_IC_SEED = SPLIT_SEEDS["val"]
VAL_IC_STREAM = split_stream("val", "ic")

#: Tier-1 initial-condition box half-width, **read from the grid** rather than restated.  The
#: measurement behind it -- the cubic drift diverges the *reference* simulation from a large
#: ``|x_1 + x_2|``, §4 F12 -- lives in :class:`mpinde.experiments.grid.Testbed`; a second copy
#: here would be a second thing to get wrong, and a pilot whose ICs are not the grid's ICs is
#: scoring a different problem.
IC_BOX = float(TIER1.ic_high[0])

#: The cell rule P1 is about.  P1 names ``collapse_verdict(...).collapsed`` **on the
#: MPINeuralSDE cell**, not on any cell: a plain ``NeuralSDE`` losing its diffusion is a
#: fact about the baseline, and Experiment 1 has already recorded exactly that (F2 fired on
#: ``NeuralSDE+phys``, seed 1 only).  Treating it as a hard stop -- which ``any_collapsed``
#: did until 2026-07-27 -- would kill the run on a result about a baseline.
HEADLINE_CELL = "both"

#: P1's registered threshold: ``collapsed`` on **>= 2** seeds of :data:`HEADLINE_CELL`.  One
#: seed is a run, two is a pattern; the prereg picked 2 before any pilot number existed and
#: it is not revisited here.
P1_MIN_COLLAPSED_SEEDS = 2

#: The money budget P5 gates on (docs/preregistration.md 2026-07-27, §1).
BUDGET_GBP = 50.0

#: Rates P5 prices against, in ``costing.RATES``.  **CPU only**: the concurrency measurement
#: behind ``costing.MEASURED_CPU`` was taken on a CPU, and ``costing.compare``'s own docstring
#: says every GPU row is the CPU throughput priced at a GPU's rate -- a statement about
#: relative prices, not a quote.  The gate is the **on-demand** row; the spot row is reported
#: beside it but does not decide, because gating a spending decision on a discount that may
#: not be available when the instance is launched is how a budget is exceeded.
P5_RATE = "aws_c7g_4xl"
P5_RATE_SPOT = "aws_c7g_4xl_spot"


@dataclass(frozen=True)
class PilotSpec:
    """Everything the pilot is allowed to vary.  One spec -> one verdict.

    Attributes:
        epochs: reduced training length.  The whole epistemic caveat of this module is
            about this number being smaller than :attr:`full_epochs`.
        full_epochs: the length the real run would use; used only to state the reduction
            factor and to project cost.  Never trained.
        seeds: training seeds, shared by every cell (this is what makes the analysis
            paired -- see :mod:`mpinde.experiments.power`).
        sigma: Tier-1 noise amplitude.
        mic_batch: ICs resampled per training epoch.
        n_ics: validation ICs the score is averaged over.
        n_paths: Monte-Carlo paths per validation IC, per ensemble.
        t1, dt, dt_obs: time grid.  ``dt`` is the Euler-Maruyama step; see :data:`IC_BOX`
            for why it is not free.
        lr: Adam learning rate.  §4 F7: the published ODE ``3e-3`` does not transfer.
        device: torch device string.  Note ``float64`` is unavailable on MPS, so a run
            there is float32 only.
        coupling_epochs: epochs for the Tier-3 coupling probe, when it becomes runnable.
        eval_t_long: long-horizon window for the P4 axes.  Axis 3a needs barrier crossings
            inside it or the MFPT is not identified, and axis 3b needs the *stationary*
            tail, so this cannot be shrunk to nothing to save time -- shrinking it turns P4
            from "passed" into "unavailable", which is a reported outcome, not a free pass.
        eval_dt: solver step for the P4 rollouts.  Kept **finer than** :attr:`dt` so §9's
            discretisation-artefact separation survives the pilot's cost reduction;
            ``EvalConfig``'s own ``1e-3`` default is 5x finer again and 5x the cost, which is
            a full-run budget, not a pilot's.
        budget_gbp: the money budget P5 gates on.
    """

    epochs: int = 200
    full_epochs: int = 3000
    seeds: tuple[int, ...] = (0, 1, 2)
    sigma: float = 0.5
    mic_batch: int = 64  # locked to CoreConfig's default; see _GRID_LOCKED
    n_ics: int = 16
    n_paths: int = 64
    t1: float = 10.0
    dt: float = 1e-2
    dt_obs: float = 1e-1
    lr: float = 1e-3
    device: str = "cpu"
    coupling_epochs: int = 200
    eval_t_long: float = 20.0
    eval_dt: float = 5e-3
    budget_gbp: float = BUDGET_GBP

    def __post_init__(self) -> None:
        if len(self.seeds) < 2:
            raise ValueError(f"a pilot needs >= 2 seeds to have any spread, got {self.seeds}")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError(f"duplicate seeds would fake independence: {self.seeds}")
        if self.epochs < 12:
            # collapse_verdict needs >= 6 entries and a window of >= 3 at each end.
            raise ValueError(f"epochs must be >= 12 for the §4 F2 verdict, got {self.epochs}")
        if len(self.seeds) < P1_MIN_COLLAPSED_SEEDS:
            raise ValueError(
                f"P1 fires on {P1_MIN_COLLAPSED_SEEDS} collapsed seeds of the "
                f"{HEADLINE_CELL!r} cell, so a pilot with {len(self.seeds)} seeds cannot "
                "evaluate it"
            )
        if self.eval_dt > self.dt:
            raise ValueError(
                f"eval_dt ({self.eval_dt}) must be <= the training dt ({self.dt}): §9's "
                "discretisation-artefact check requires evaluation at least as fine as "
                "training, and a coarser evaluation would flatter every cell equally and "
                "silently"
            )
        # Every remaining spec field that also names a *training* setting must equal the
        # grid's.  Checked here rather than only in _tier1_cfg so that the failure names the
        # flag the operator typed (`--mic-batch 32`) instead of a config field they did not.
        ref = CoreConfig()
        locked = {name: getattr(ref, name) for name in _GRID_LOCKED}
        locked["full_epochs"] = ref.epochs
        wrong = {
            name: (getattr(self, name), want)
            for name, want in locked.items()
            if getattr(self, name) != want
        }
        if wrong:
            raise ValueError(
                f"these pilot settings differ from the Experiment-3 grid {{field: (pilot, "
                f"grid)}}: {wrong}. They are training settings, so a pilot that changes one "
                "is piloting a treatment the grid will not run and its verdict does not "
                "transfer (§8.2). Change the grid (CoreConfig) if the value is wrong, not "
                "the pilot."
            )
        grid_sigma = float(DoubleWell2D().sigma)
        if self.sigma != grid_sigma:
            raise ValueError(
                f"sigma={self.sigma} but the grid runs Tier 1 at its published default "
                f"{grid_sigma} (grid.build_system overrides no system parameter). A noise "
                "sweep is a separate registered experiment, not this pilot."
            )

    @property
    def reduction_factor(self) -> float:
        """``full_epochs / epochs`` -- the extrapolation factor, stated wherever used."""
        return self.full_epochs / self.epochs


@dataclass(frozen=True)
class CellRun:
    """One trained cell at one seed.  Losing rows are kept (§8.7).

    Attributes:
        cell: key of :data:`CELLS`.
        method: the ``mpinde.sde.train.METHODS`` name actually trained.
        seed: training seed.
        run_dir: the run directory holding config, metrics and the F2 curve (§8.1).
        score: mean per-IC energy distance to the truth ensemble; lower is better.
        score_mc_stderr: standard error of that mean across validation ICs (§8.5).
        best_val_mse: the training loop's own model-selection number, for cross-reference.
        collapsed: §4 F2 verdict on this run's ``E||g_phi||`` curve.
        half_lives, tail_over_floor, g_norm_tail: the numbers behind ``collapsed``.
        seconds: measured wall-clock of the ``train`` call alone.
        n_nonfinite_paths: model paths that blew up during scoring (dropped from the score).
        axis3a, axis3a_mc: §6 axis 3a, ``|MFPT_model / MFPT_true - 1|`` and its Monte-Carlo
            standard error.  ``nan`` when :attr:`axes3_status` is not ``"ok"``.
        axis3b, axis3b_mc: §6 axis 3b, ``|e_p(model) - e_p_exact|`` and its MC error.  The
            Tier-1 target is exactly 0 (gradient system, ``circulation = 0``).
        axes3_status: ``"ok"``, or the reason the two axes could not be computed -- a
            diverged long rollout, or zero barrier crossings inside the horizon.  Both are
            real outcomes of a 200-epoch model and neither may be silently scored as a pass.
    """

    cell: str
    method: str
    seed: int
    run_dir: str
    score: float
    score_mc_stderr: float
    best_val_mse: float
    collapsed: bool
    half_lives: float
    tail_over_floor: float
    g_norm_tail: float
    seconds: float
    n_nonfinite_paths: int
    axis3a: float = math.nan
    axis3a_mc: float = math.nan
    axis3b: float = math.nan
    axis3b_mc: float = math.nan
    axes3_status: str = "not computed"


@dataclass(frozen=True)
class RuleOutcome:
    """One registered rule (docs/preregistration.md P1-P6), evaluated.

    Exists so that every rule is answered on every run.  A pilot that reports only the rule
    that fired cannot be checked against its registration, and a rule that is never printed
    is a rule that can quietly stop being evaluated.

    Attributes:
        rule: ``"P1"`` ... ``"P6"``.
        status: ``"pass"`` (the threshold was not met), ``"fire"`` (it was, and the
            registered consequence applies), or ``"unavailable"`` (the rule could not be
            evaluated -- which is never a pass and blocks a bare ``GO``).
        verdict_if_fired: the verdict this rule forces when it fires, per the registration.
        measured: what was measured, as reportable scalars.
        threshold: the registered threshold, in words.
        detail: one sentence naming the finding.
    """

    rule: str
    status: str
    verdict_if_fired: str
    measured: dict[str, Any]
    threshold: str
    detail: str


@dataclass
class PilotVerdict:
    """The single object the pilot returns.  ``GO`` / ``NO-GO`` / ``CONDITIONAL``.

    Attributes:
        verdict: one of ``"GO"``, ``"NO-GO"``, ``"CONDITIONAL"``.
        reason: the specific finding the verdict rests on, in one sentence.
        spec: the :class:`PilotSpec` that produced it.
        runs: every cell run, winners and losers (§8.7).
        collapse: the §4 F2 summary, including which cells collapsed.
        power: the §6 closure statistics, or ``None`` when stage (b) was short-circuited.
        coupling: the §3 drift-diffusion probe's report.
        null_floor: measured truth-vs-truth score and its error -- the score's own
            resolution limit.
        cost: measured wall-clock and the single stated extrapolation.
        rules: every registered rule's :class:`RuleOutcome`, keyed ``"P1"``..``"P6"``.
        axes3: the P4 gaps on axes 3a and 3b, keyed by axis, or absent when unavailable.
        caveats: the epistemic limits, carried in the object so they cannot be dropped by a
            reader who only looks at :attr:`verdict`.
    """

    verdict: str
    reason: str
    spec: PilotSpec
    runs: list[CellRun]
    collapse: dict[str, Any]
    power: PowerResult | None
    coupling: dict[str, Any]
    null_floor: dict[str, float]
    cost: dict[str, float]
    rules: dict[str, RuleOutcome] = field(default_factory=dict)
    axes3: dict[str, GapStat] = field(default_factory=dict)
    caveats: tuple[str, ...] = field(default_factory=tuple)

    def as_dict(self) -> dict[str, Any]:
        """JSON-ready form for ``runs/<id>/verdict.json`` (§8.1)."""
        return {
            "verdict": self.verdict,
            "reason": self.reason,
            "spec": asdict(self.spec),
            "runs": [asdict(r) for r in self.runs],
            "collapse": self.collapse,
            "power": None if self.power is None else self.power.as_dict(),
            "coupling": self.coupling,
            "null_floor": self.null_floor,
            "cost": self.cost,
            "rules": {k: asdict(v) for k, v in self.rules.items()},
            "axes3": {k: asdict(v) | {"s_eff": v.s_eff, "noise_floor": v.noise_floor}
                      for k, v in self.axes3.items()},
            "caveats": list(self.caveats),
        }

    def as_metrics(self) -> dict[str, float | int | str]:
        """Flat scalars for the ledger row (``Run.log(**verdict.as_metrics())``)."""
        out: dict[str, float | int | str] = {
            "verdict": self.verdict,
            "reason": self.reason,
            "n_runs": len(self.runs),
            "any_collapsed": int(bool(self.collapse.get("any_collapsed"))),
            "headline_collapsed_seeds": int(self.collapse.get("headline_collapsed_seeds", 0)),
            "null_floor": self.null_floor["value"],
            "null_floor_stderr": self.null_floor["mc_stderr"],
            "seconds_per_epoch": self.cost["seconds_per_epoch"],
            "coupling_status": str(self.coupling["status"]),
        }
        # Every registered rule gets a ledger column, fired or not (§8.7): a rule that only
        # appears when it fires cannot be audited for having stopped being evaluated.
        out |= {f"{k}_status": v.status for k, v in self.rules.items()}
        if self.power is not None:
            out |= {
                "gap": self.power.gap,
                "gap_rival": self.power.rival,
                "seed_sd": self.power.seed_sd,
                "gap_mc_stderr": self.power.mc_stderr,
                "s_eff": self.power.s_eff,
                "d_eff": self.power.d_eff,
                "d_paired_seed_only": self.power.d_paired,
                "p_perm_paired": self.power.p_paired,
                "min_attainable_p": self.power.min_attainable_p_paired,
                "seed_band": self.power.band,
                "seeds_required": -1
                if self.power.seeds_required is None
                else self.power.seeds_required,
                "seeds_required_conservative": -1
                if self.power.seeds_required_conservative is None
                else self.power.seeds_required_conservative,
                "seeds_required_superseded_ci_rule": -1
                if self.power.seeds_required_ci_width is None
                else self.power.seeds_required_ci_width,
            }
        for axis, g in self.axes3.items():
            out |= {f"axis{axis}_gap": g.gap, f"axis{axis}_noise_floor": g.noise_floor}
        if "P5" in self.rules:
            out |= {
                f"p5_{k}": v
                for k, v in self.rules["P5"].measured.items()
                if isinstance(v, (int, float, str))
            }
        return out

    def summary(self) -> str:
        """Human-readable report.  Every number in it came from a run in :attr:`runs`."""
        s = self.spec
        lines = [
            f"EXPERIMENT 2 -- PILOT VERDICT: {self.verdict}",
            f"  {self.reason}",
            "",
            f"Spec: {s.epochs} epochs (full run: {s.full_epochs}, reduction "
            f"{s.reduction_factor:.0f}x), seeds {s.seeds}, Tier-1 double well "
            f"sigma={s.sigma}, device={s.device}",
            f"Score: mean per-IC energy distance on {s.n_ics} validation ICs x "
            f"{s.n_paths} paths (lower is better)",
            f"  measured null floor (truth vs truth): {self.null_floor['value']:+.5f} "
            f"+/- {self.null_floor['mc_stderr']:.5f}",
            "",
            "(a) VARIANCE COLLAPSE (§4 F2 / rule P1)",
            f"  P1 measures the {HEADLINE_CELL!r} cell only, threshold >= "
            f"{P1_MIN_COLLAPSED_SEEDS} seeds: "
            f"{self.collapse.get('headline_collapsed_seeds')} collapsed",
            f"  any cell collapsed (reported, NOT a gate): "
            f"{bool(self.collapse.get('any_collapsed'))}",
        ]
        for cell, info in sorted(self.collapse.get("per_cell", {}).items()):
            lines.append(
                f"    {cell:<5} collapsed={info['collapsed']}  half_lives="
                f"{info['half_lives']:+.2f}  tail/floor={info['tail_over_floor']:.1f}"
            )
        lines += ["", "(b) CLOSURE EFFECT (§6)"]
        if self.power is None:
            lines.append("  not run -- short-circuited by (a).")
        else:
            p = self.power
            for key in ("base", "phys", "mic", "both"):
                if key in p.cells:
                    c = p.cells[key]
                    lines.append(
                        f"    {c.name:<5} n={c.n}  mean={c.mean:.5f}  seed_sd={c.sd:.5f}  "
                        f"mc_stderr={c.mc_stderr:.5f}"
                    )
            lines += [
                f"  gap (better single '{p.rival}' minus combined) = {p.gap:+.5f}",
                f"    95% bootstrap CI      {p.gap_ci[0]:+.5f} .. {p.gap_ci[1]:+.5f}"
                f"{'' if p.bootstrap_reliable else '   (UNRELIABLE at this n)'}",
                f"    seed spread (§8.4)    {p.seed_sd:.5f}   gap clears it: "
                f"{p.beats_seed_spread}",
                f"    MC error   (§8.5)     {p.mc_stderr:.5f}   gap clears it: "
                f"{p.beats_mc_error}",
                f"    s_eff (§8.4+§8.5)     {p.s_eff:.5f}   = sqrt(seed_sd^2 + mc^2)",
                f"    paired effect d_eff   {p.d_eff:+.3f}  (seed-spread-only "
                f"{p.d_paired:+.3f}, unpaired {p.d_unpaired:+.3f})",
                f"    exact permutation p   {p.p_paired:.4f} paired / {p.p_unpaired:.4f} "
                f"unpaired",
                f"    normality tested      {p.normality_tested}"
                + ("" if not p.normality_tested else f" (Shapiro-Wilk p={p.normality_p:.3g})"),
                f"    SEEDS REQUIRED        {p.seeds_required} (paired, 95%/80%, band "
                f"'{p.band}'); conservative {p.seeds_required_conservative}; "
                f"unpaired {p.seeds_required_unpaired}",
                f"    [audit] the superseded CI-width rule would have said "
                f"{p.seeds_required_ci_width} on this same data",
            ]
            lines += [f"    note: {n}" for n in p.notes]
        lines += ["", "(b2) METRIC GAMING -- axes 3a/3b (§9, rule P4)"]
        if not self.axes3:
            lines.append("  not computed -- see rules['P4'].detail.")
        for axis, g in sorted(self.axes3.items()):
            lines.append(
                f"    axis {axis}: gap (rival minus combined) = {g.gap:+.5f}  "
                f"seed_sd={g.seed_sd:.5f}  mc={g.mc_stderr:.5f}  "
                f"-> {'combined wins' if g.wins else 'combined LOSES' if g.loses else 'tie'}"
            )
        lines += [
            "",
            "(c) DRIFT-DIFFUSION COUPLING (§3, Tier 3, rule P3)",
            f"  status: {self.coupling['status']}",
        ]
        lines += [f"    - {b}" for b in self.coupling.get("blockers", ())]
        # Both halves of P3, printed separately.  P3 is a conjunction, so a reader who sees
        # only "FIRE" cannot tell which axis refused -- and the two mean different things:
        # axis 5 is won by construction, so axis 1 is where the verdict is actually decided.
        if "cle_residual_mean" in self.coupling:
            resid = self.coupling["cle_residual_mean"]
            lines += [
                f"  axis 1 (energy distance)  distinguishable: "
                f"{self.coupling['axis1_distinguishable']}",
                f"  axis 5 (CLE residual)     drift {resid['drift']:.6e} -> "
                f"drift_diffusion {resid['drift_diffusion']:.6e}   better: "
                f"{self.coupling['axis5_better']} (won by construction; see "
                f"_cle_residual_score)",
            ]
        lines += ["", "REGISTERED DECISION RULES (docs/preregistration.md P1-P6)"]
        for key in sorted(self.rules):
            r = self.rules[key]
            lines.append(f"  {r.rule} [{r.status.upper():<11}] {r.detail}")
            lines.append(f"       threshold: {r.threshold}")
        lines += [
            "",
            "COST (measured)",
            f"  {self.cost['seconds_per_epoch']:.3f} s/epoch, "
            f"{self.cost['seconds_per_run']:.1f} s/run at {s.epochs} epochs, "
            f"{self.cost['total_seconds']:.0f} s total for {len(self.runs)} runs",
            f"  projection to {s.full_epochs} epochs: "
            f"{self.cost['projected_full_run_seconds']:.0f} s/run "
            f"(= measured s/epoch x {s.full_epochs}; assumes constant per-epoch cost, "
            f"excludes evaluation and any other device, and inherits whatever else was "
            f"running on this machine at the time -- it is an upper bound on a quiet one)",
            "",
            "CAVEATS",
        ]
        lines += [f"  - {c}" for c in self.caveats]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Configs
# ---------------------------------------------------------------------------


def pilot_cell(cell: str, seed: int, *, tier: int = 1, anchor: str | None = None) -> Cell:
    """The Experiment-3 grid cell this pilot cell is a reduced-epoch copy of.

    The pilot does not define a treatment; it *borrows* one.  Everything about what is
    optimised -- data loss, continuity form, physics anchor, lambda strategy, IC curriculum,
    batch size, architecture -- comes from :meth:`mpinde.experiments.grid.Cell.config`, so
    when another agent implements ``em_nll`` or changes ``weighting``, the pilot follows with
    no edit here and cannot fall out of step.

    Args:
        cell: a key of :data:`CELLS` (Tier 1), or ``"both"`` for the Tier-3 coupling probe.
        seed: training seed.
        tier: 1 for the closure quartet, 3 for the coupling probe's testbed.
        anchor: physics anchor override, used by :func:`coupling_probe` to build its two
            arms (``"drift"`` vs ``"drift_diffusion"``).
    """
    physics, mic = _CELL_AXES[cell]
    testbed_name = TIER1.name if tier == 1 else TIER3.name
    return Cell(
        "grid",
        testbed_name,
        seed,
        physics if anchor is None else anchor,
        mic,
        HEADLINE_DATA_LOSS,
    )


def _config_diff(pilot: RunConfig, grid: RunConfig) -> dict[str, tuple[Any, Any]]:
    """``{"core.epochs": (pilot value, grid value), ...}`` -- every field where they differ.

    Two levels deep because :class:`~mpinde.core.config.RunConfig` is two levels deep; a
    generic recursion would be a general answer to a question this repo only asks in one
    shape.
    """
    out: dict[str, tuple[Any, Any]] = {}
    a, b = pilot.to_dict(), grid.to_dict()
    for key in sorted(set(a) | set(b)):
        va, vb = a.get(key), b.get(key)
        if isinstance(va, dict) and isinstance(vb, dict):
            for sub in sorted(set(va) | set(vb)):
                if va.get(sub) != vb.get(sub):
                    out[f"{key}.{sub}"] = (va.get(sub), vb.get(sub))
        elif va != vb:
            out[key] = (va, vb)
    return out


def _assert_matches_grid(cfg: RunConfig, cell: Cell) -> None:
    """Raise unless ``cfg`` is ``cell``'s grid config up to :data:`ALLOWED_DIVERGENCES`.

    Also cross-checks the one field the trainer does *not* read: ``sde.train`` derives MIC
    from the method string, so a config whose ``core.mic`` disagrees with its ``method``
    records a run that did not happen (§8.1).
    """
    unexpected = {
        field_name: values
        for field_name, values in _config_diff(cfg, cell.config()).items()
        if field_name not in ALLOWED_DIVERGENCES
    }
    if unexpected:
        raise ValueError(
            f"pilot cell {cell.label} would train a different treatment from the grid cell "
            f"it is meant to gate {{field: (pilot, grid)}}: {unexpected}. Only "
            f"{sorted(ALLOWED_DIVERGENCES)} may differ (§8.2); anything else makes the "
            "pilot's verdict a statement about a configuration the money will not buy."
        )
    if cfg.core.mic != (cfg.method in ("NeuralSDE+MIC", "MPINeuralSDE")):
        raise ValueError(
            f"cfg.core.mic={cfg.core.mic} contradicts method={cfg.method!r}: sde.train "
            "derives MIC from the method string, so the recorded config would describe a "
            "run that did not happen (§8.1)."
        )


def _from_grid(cell: Cell, spec: PilotSpec, *, epochs: int, name: str, notes: str) -> RunConfig:
    """``cell``'s Experiment-3 config, reduced to pilot length, and *checked* against it.

    Built through :func:`mpinde.experiments.exp3_full.run_config` -- the same function the
    real runner uses -- so device and epoch handling cannot differ between the two.  The
    difference is then recomputed field by field and every entry must be in
    :data:`ALLOWED_DIVERGENCES`; an unlisted one raises rather than being noted, because a
    noted divergence is one nobody reads and the resulting verdict is uninterpretable in a
    way that looks fine.
    """
    cfg = run_config(cell, device=spec.device, smoke_epochs=epochs)
    cfg = replace(
        cfg,
        name=name,
        notes=notes,
        # t_long / dt_eval are the P4 axes' budget (see PilotSpec); n_bootstrap is the
        # seed-level CI count and is unused by `six_axis_report`, which carries its own
        # N_BOOTSTRAP_MC -- set to its minimum so nothing reads a pilot-sized seed CI.
        eval=replace(
            cfg.eval,
            n_ics=spec.n_ics,
            n_paths=spec.n_paths,
            seeds=spec.seeds,
            t_long=spec.eval_t_long,
            dt_eval=spec.eval_dt,
            n_bootstrap=1,
        ),
    )
    _assert_matches_grid(cfg, cell)
    return cfg


def _tier1_cfg(spec: PilotSpec, method: str, seed: int) -> RunConfig:
    """Tier-1 run config for one cell at one seed: the grid's, at pilot length.

    Nothing about the objective is chosen here.  ``out_wrapper="softclamp"`` (§4 F9),
    ``weighting="gradnorm"`` (§4 F7), ``continuity_loss="lna"`` (§4 F2), the ``em_nll`` data
    loss and the ``mic`` IC curriculum all arrive from
    :meth:`mpinde.experiments.grid.Cell.config`; :func:`_from_grid` then refuses the config
    if anything outside :data:`ALLOWED_DIVERGENCES` moved.
    """
    cell = pilot_cell(_CELL_BY_METHOD[method], seed)
    return _from_grid(
        cell,
        spec,
        epochs=spec.epochs,
        name=f"exp2-{method}",
        notes=(
            f"exp2 pilot ({STAGE}) of grid cell {cell.label}: {spec.epochs}/"
            f"{spec.full_epochs} epochs, validation ICs only -- NOT a result (§8.3)"
        ),
    )


def _tier3_cfg(spec: PilotSpec, method: str, seed: int, anchor: str) -> RunConfig:
    """Tier-3 (Brusselator CLE) config for the §3 coupling probe.  See :func:`coupling_probe`.

    Also the grid's, at pilot length: same ``general`` noise, same head, same IC box.  That
    head is ``"rectangular"`` with ``M = 4`` since 2026-07-29, not ``"cholesky"`` -- the CLE
    is driven by one Brownian motion per *reaction* and the Brusselator is ``D = 2, R = 4``,
    so the square head this line used to name could not be paired with the system at all.
    Note the grid leaves ``lambda_diff_coupling`` at its ``0.0`` default on *every* cell,
    including ``physics="drift_diffusion"``; the pilot used to override it to 1.0, which is
    precisely the kind of pilot-only setting that makes a verdict untransferable, so it no
    longer does.  Whether a zero coupling weight is what the grid means to run is a question
    for :mod:`mpinde.experiments.grid`, not something to paper over here.
    """
    cell = pilot_cell(_CELL_BY_METHOD[method], seed, tier=3, anchor=anchor)
    return _from_grid(
        cell,
        spec,
        epochs=spec.coupling_epochs,
        name=f"exp2-coupling-{anchor}",
        notes=(
            f"exp2 pilot ({STAGE}) stage (c) of grid cell {cell.label}: does the "
            "drift-diffusion head beat the drift residual? NOT a result (§8.3)"
        ),
    )


def _ic_sampler(cell: Cell) -> ICSampler | None:
    """The IC curriculum ``cell.config().core.ic_sampler`` *names*, as an object.

    ``core.ic_samplers`` exposes no name -> object factory by design, so the config can only
    record which curriculum a run used; the object has to be built by the caller.  A caller
    that forgets builds nothing and ``sde.train`` falls back to uniform ICs -- which is what
    happened to this pilot's MIC cells before 2026-07-27: they ran multiple-shooting
    continuity with the MIC curriculum switched off, i.e. they did not test MIC.

    The construction below must stay identical to the one in
    :func:`mpinde.experiments.exp3_full.train_cell`; it is duplicated rather than shared
    because that block is inline in the runner, and the extraction is a change to a file this
    pilot does not own.  The two are checked against each other in :func:`_selftest`.
    """
    if not cell.mic:
        return None
    tb = testbed(cell.testbed)
    # The log-uniform half spans four decades down from the box edge, so the IC batch
    # constrains the field near the origin (Tier 1's saddle, Tier 3's extinction edge) as
    # densely as in the bulk -- the §2 construction, with §5's sign fix for boxes that
    # straddle zero.
    edge = max(abs(v) for v in (*tb.ic_low, *tb.ic_high))
    return MICSampler(
        low=tb.ic_low,
        high=tb.ic_high,
        log_low=(1e-3,) * tb.state_dim,
        log_high=(edge,) * tb.state_dim,
        signed=tb.signed_log_ics,
    )


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def _eval_ctx(spec: PilotSpec) -> SeedContext:
    """The **validation** split's randomness handle (§8.3): shared, fixed, never the test set.

    :func:`mpinde.core.seeding.split_context` owns the seed, so the pilot scores on the
    project's validation ICs rather than on a private set of its own, and cannot reach the
    reported test split at all: that one has a different master seed and is handed out only
    against a claim from :func:`mpinde.core.ledger.claim_test_eval`.  Nothing in this module
    claims one, which is what makes "the pilot never touches the reported ICs" a property of
    the code rather than of the reader's goodwill.
    """
    return split_context("val", device=torch.device(spec.device))


def _ensemble_score(
    model: DynamicalSystem,
    reference: BaseSystem,
    spec: PilotSpec,
    *,
    box: Testbed,
    model_tag: str,
) -> tuple[float, float, int]:
    """Mean per-IC energy distance between ``model``'s and ``reference``'s terminal ensembles.

    Returns ``(score, mc_stderr, n_nonfinite_paths)``.  ``mc_stderr`` is the standard error
    of the mean across validation ICs, which already contains each IC's own Monte-Carlo
    noise, so the per-IC bootstrap of :func:`~mpinde.metrics.distributional.energy_distance`
    is not used (``n_bootstrap=2``, its documented minimum, is passed and discarded).

    Non-finite model paths are **dropped, counted and reported** rather than propagated as
    ``nan``: a blown-up model must still receive a finite, bad score so it appears in the
    comparison, but the count has to survive into the ledger, since a score computed on a
    surviving subset of paths flatters the model that produced it.  A non-finite *reference*
    path is a different thing entirely -- §4 F12, the testbed itself failing -- and raises.
    """
    device = torch.device(spec.device)
    dtype = torch.float32
    ctx = _eval_ctx(spec)
    # `box` is the grid's own `Testbed`, passed in by the caller, so the pilot scores on the
    # region the graded run trains on.
    #
    # It is a REQUIRED argument and not inferred, because inferring it is what went wrong.
    # This line used to read `box = TIER1 if reference.state_dim == 2 else TIER3`, which was
    # correct only for as long as Schlögl's `D = 1` made Tier 3 the unique non-2-D testbed.
    # Tier 3 is now the Brusselator at `D = 2`, so that expression would have scored a
    # chemical system on Tier 1's box `(-1,-1)-(1,1)` -- i.e. on negative concentrations --
    # and it would have done so **silently**, returning a finite, meaningless score rather
    # than raising.  Regression test:
    # tests/test_physics_anchors.py::test_the_pilot_scores_each_tier_on_its_own_ic_box.
    if len(box.ic_low) != reference.state_dim:
        raise ValueError(
            f"IC box {box.name!r} is {len(box.ic_low)}-D but the reference system is "
            f"{reference.state_dim}-D: the pilot would score on the wrong region"
        )
    ics = UniformSampler(box.ic_low, box.ic_high).sample(
        spec.n_ics, generator=ctx.fork(split_stream("val", "ic"))
    )
    ics = ics.to(device=device, dtype=dtype)

    n_obs = round(spec.t1 / spec.dt_obs) + 1
    ts = torch.linspace(0.0, spec.t1, n_obs, device=device, dtype=dtype)
    solver = SDESolver(method="euler", dt=spec.dt)
    noise_dim = reference.noise_dim
    scores: list[float] = []
    n_bad = 0

    for i, z in enumerate(ics):
        z0 = z.unsqueeze(0).repeat(spec.n_paths, 1)
        # Independent streams: a two-sample distance under CRN measures the pathwise error,
        # not the distance between laws.  Both are disjoint from every training stream.
        bm_model = ctx.brownian(
            (spec.n_paths, noise_dim), 0.0, spec.t1,
            stream=split_stream("val", f"{model_tag}:model:{i}"),
            device=device, dtype=dtype, dt=spec.dt,
        )
        bm_true = ctx.brownian(
            (spec.n_paths, noise_dim), 0.0, spec.t1,
            stream=split_stream("val", f"truth:{i}"),
            device=device, dtype=dtype, dt=spec.dt,
        )
        with torch.no_grad():
            x_model = solver.integrate(model, z0, ts, bm=bm_model)[-1]
            x_true = solver.integrate(reference, z0, ts, bm=bm_true)[-1]
        if not bool(torch.isfinite(x_true).all()):
            raise ValueError(
                f"reference terminal states are non-finite at validation IC {i} "
                f"({z.tolist()}): the testbed itself diverged (§4 F12), so no score "
                "computed from it means anything. Reduce dt or shrink the IC box."
            )
        keep = torch.isfinite(x_model).all(dim=-1)
        n_bad += int((~keep).sum())
        if int(keep.sum()) < 8:
            # Fewer than 8 surviving paths cannot support a two-sample U-statistic; the
            # model has effectively no predictive ensemble at this IC.
            continue
        scores.append(energy_distance(x_model[keep], x_true, n_bootstrap=2).value)

    if not scores:
        return math.inf, math.inf, n_bad
    v = torch.tensor(scores, dtype=torch.float64)
    stderr = float(v.std(unbiased=True) / math.sqrt(v.numel())) if v.numel() > 1 else math.inf
    return float(v.mean()), stderr, n_bad


def _null_floor(spec: PilotSpec, system: BaseSystem, *, box: Testbed = TIER1) -> dict[str, float]:
    """The score of the truth against itself: the resolution limit of the comparison.

    The energy distance is a U-statistic and is unbiased, so this is zero in expectation;
    measuring it anyway is what turns "the gap is 0.004" into a statement, because a gap
    below this cannot be distinguished from two samples of the same law.
    """
    value, stderr, _ = _ensemble_score(system, system, spec, box=box, model_tag="null")
    return {"value": value, "mc_stderr": stderr}


# ---------------------------------------------------------------------------
# Axes 3a / 3b -- the P4 metric-gaming falsifier
# ---------------------------------------------------------------------------


def _axes_3ab(
    model: Any,
    system: DoubleWell2D,
    cfg: RunConfig,
    result: Any,
    seconds: float,
) -> tuple[float, float, float, float, str]:
    """Axis 3a (MFPT relative error) and axis 3b (entropy-production error) for one run.

    Rule P4 needs metrics **no training loss sees** (§9 metric gaming), and 3a/3b are the two
    the prereg names.  Both are taken from :func:`mpinde.experiments.exp1_sanity.
    six_axis_report` rather than reimplemented: it already carries the ``level_target``
    continuity correction that is worth up to 24% on the MFPT estimator, the exact
    ``system.entropy_production_rate()`` target, and the delta-method error propagation for
    the ratio.  A second implementation of any of those is a second thing to get wrong.

    The cost is that axes 1, 2, 4, 5 and 6 are recomputed here.  That is close to free: axis
    3a needs a long rollout and axis 3b reads the stationary tail of axis 2's, so the two
    axes P4 wants already dominate the report's cost.

    Returns:
        ``(axis3a, axis3a_mc, axis3b, axis3b_mc, status)``.  ``status`` is ``"ok"`` or the
        reason the axes are ``nan``.  A 200-epoch model that diverges over the long horizon,
        or that never crosses the barrier, is a **real outcome**, so it is named and reported
        rather than raised -- but it is never scored as a pass (see :func:`_evaluate_rules`).
    """
    try:
        report = six_axis_report(model, system, cfg, result, train_wall_clock_s=seconds)
        a3a = report.results["mfpt_rel_err"]
        a3b = report.results["entropy_production_abs_err"]
    except Exception as exc:
        # Deliberately blind. The failure modes are open-ended (AdmissibilityError on a
        # diverged long rollout, ValueError on zero barrier crossings, KeyError if
        # `evaluation` renames a metric, whatever a NaN model does inside a solver) and the
        # cost of missing one is losing eleven completed training runs to an exception at
        # the twelfth. Nothing is swallowed: the exception's text becomes `axes3_status`, is
        # written to the run directory and the ledger, and drives P4 to `unavailable` --
        # which blocks a GO. The conservative outcome is the one that cannot be reached by
        # accident here.
        return (math.nan, math.nan, math.nan, math.nan, f"{type(exc).__name__}: {exc}")
    return (a3a.value, a3a.mc_stderr, a3b.value, a3b.mc_stderr, "ok")


# ---------------------------------------------------------------------------
# One cell
# ---------------------------------------------------------------------------


def _train_cell(
    spec: PilotSpec,
    cell: str,
    seed: int,
    *,
    root: str | Path,
    ledger: str | Path,
    f_phys: DynamicalSystem | None,
) -> tuple[CellRun, Any]:
    """Train one cell at one seed, score it, and record it.  Returns ``(CellRun, result)``.

    ``snr_every=0`` disables the §4 F6 gradient-SNR probe: it costs ``snr_samples`` extra
    rollouts per measurement and diagnoses gradient variance, which is a full-run question.
    The choice is recorded in the run's ``history.json`` by ``train`` itself.

    ``ic_sampler`` is passed explicitly (:func:`_ic_sampler`).  Omitting it -- which this
    function did until 2026-07-27 -- silently falls back to uniform ICs, so the MIC cells ran
    multiple-shooting continuity *without* the MIC curriculum and the pilot did not test the
    ingredient it was comparing.

    A cell whose registered objective is not implemented yet raises **inside** the ``open_run``
    block, so the refusal is recorded as a row (§8.7) with the missing pieces named, rather
    than being quietly substituted with something that does exist (§9 baseline sandbagging).
    """
    method = CELLS[cell]
    grid_cell = pilot_cell(cell, seed)
    cfg = _tier1_cfg(spec, method, seed)
    system = DoubleWell2D(sigma=spec.sigma)
    with open_run(cfg, stage=STAGE, root=root, ledger=ledger) as run:
        status = grid_cell.impl()
        if not status.implemented:
            raise NotImplementedError(
                f"{grid_cell.label}: {'; '.join(status.reasons)}. The pilot trains the grid's "
                "treatment or nothing: substituting an implemented objective would make this "
                "a pilot of a configuration the money will not buy (§8.2)."
            )
        started = time.perf_counter()
        result = train(
            method,
            system,
            cfg,
            run=run,
            f_phys=f_phys,
            ic_sampler=_ic_sampler(grid_cell),
            snr_every=0,
        )
        seconds = time.perf_counter() - started
        model = result.load_best()
        score, stderr, n_bad = _ensemble_score(
            model, system, spec, box=TIER1, model_tag=f"{cell}-{seed}"
        )
        verdict = result.collapse()
        a3a, a3a_mc, a3b, a3b_mc, axes3_status = _axes_3ab(
            model, system, cfg, result, seconds
        )
        run.log(
            pilot_cell=cell,
            pilot_score=score,
            pilot_score_mc_stderr=stderr,
            pilot_nonfinite_paths=n_bad,
            train_seconds=seconds,
            axis3a_mfpt_rel_err=a3a,
            axis3b_entropy_abs_err=a3b,
            axes3_status=axes3_status,
        )
        cell_run = CellRun(
            cell=cell,
            method=method,
            seed=seed,
            run_dir=str(run.dir),
            score=score,
            score_mc_stderr=stderr,
            best_val_mse=result.best_val_mse,
            collapsed=verdict.collapsed,
            half_lives=verdict.half_lives,
            tail_over_floor=verdict.tail_over_floor,
            g_norm_tail=verdict.tail,
            seconds=seconds,
            n_nonfinite_paths=n_bad,
            axis3a=a3a,
            axis3a_mc=a3a_mc,
            axis3b=a3b,
            axis3b_mc=a3b_mc,
            axes3_status=axes3_status,
        )
    return cell_run, result


# ---------------------------------------------------------------------------
# Stage (c)
# ---------------------------------------------------------------------------


def p3_distinguishable(*, axis1: bool, axis5: bool) -> bool:
    """P3's registered combination rule: the coupling cell must win **both** axes.

    docs/preregistration.md registers P3 on "the axis-5 CLE consistency residual **and** on the
    axis-1 distributional metric", firing unless the coupling cell is better "on either".
    This is that conjunction, and it exists as a named function only so it has a seam a test
    can reach with both axes varying.

    **That seam is not decoration.**  Asserting the conjunction on a live pilot's own output
    is vacuous: the coupling arm wins axis 5 by construction (see :func:`_cle_residual_score`),
    so ``axis5`` is ``True`` in every run this repository can currently produce, and
    ``axis1 and True == axis1``.  A mutation narrowing the rule back to axis-1-only therefore
    survives any check written against a real run -- measured twice, 2026-07-29.  The truth
    table is what distinguishes them, and a truth table needs a function to call.
    """
    return axis1 and axis5


def _cle_residual_score(
    model: DynamicalSystem, reference: BaseSystem, spec: PilotSpec
) -> float:
    r"""P3's **axis-5** arm: the mean CLE feasibility residual of the learned pair, on
    validation ICs.

    ``P3`` is registered (docs/preregistration.md, "P3") on *both* "the axis-5 CLE consistency
    residual **and** the axis-1 distributional metric", firing unless the coupling cell beats
    the drift-only cell on either.  Until 2026-07-29 :func:`coupling_probe` compared only
    axis 1, so the code was evaluating a rule the pre-registration does not contain.  This
    closes that gap.

    .. math::

        \text{axis-5} = \big\langle \rho^2\big(f_\theta(z),\, g_\phi g_\phi^\top(z)\big)
        \big\rangle_{z \sim \text{val ICs}} ,

    the same :func:`~mpinde.systems.sde.chemical_langevin.cle_residual` the anchor trains on,
    evaluated at ``t = 0`` on the tier's own registered IC box under the validation stream --
    **not** read out of ``history["coupling"]``, which is a training-set quantity averaged
    over the anchor's own sample points.

    **Say the obvious thing out loud, because §9 calls it metric gaming: the
    ``drift_diffusion`` arm minimises this residual directly and the ``drift`` arm does not,
    so the coupling arm wins this axis by construction.**  Adding it can therefore only make
    P3 *harder* to pass, never easier -- P3's verdict stays decided by axis 1.  It is
    implemented because the registered rule says to compute it, not because it discriminates.
    A near-zero value is a **feasibility** statement about ``(f, C)`` and is never to be
    reported as recovered noise: the residual is blind to inflation of ``C`` (measured
    ``1.9e-10`` relative at ``C x 1e6``) and, at the true ``C``, blind to a wrong drift.

    Returns ``inf`` if ``reference`` is not a reaction network, so a caller that wires this
    to a non-CLE tier gets a value that can never win rather than a silent zero.
    """
    stoich = getattr(reference, "stoichiometry", None)
    omega = getattr(reference, "omega", None)
    if not isinstance(stoich, Tensor) or omega is None:
        return math.inf

    device = torch.device(spec.device)
    ctx = _eval_ctx(spec)
    ics = UniformSampler(TIER3.ic_low, TIER3.ic_high).sample(
        spec.n_ics, generator=ctx.fork(split_stream("val", "ic"))
    )
    ics = ics.to(device=device, dtype=torch.float32)
    t = torch.zeros(ics.shape[0], device=device, dtype=torch.float32)
    with torch.no_grad():
        f = model.drift(t, ics)
        g = model.diffusion(t, ics)
        if g is None:  # a drift-only model has no covariance, hence no feasibility distance
            return math.inf
        cov = g @ g.transpose(-1, -2)
        rho2 = cle_residual(stoich.to(device), f, cov, float(omega))
    return float(rho2.mean())


def coupling_probe(
    spec: PilotSpec,
    *,
    root: str | Path = RUNS_ROOT,
    ledger: str | Path = LEDGER_PATH,
) -> dict[str, Any]:
    """§3: is the drift-diffusion coupling head distinguishable from the drift residual?

    Tier 3 (Brusselator CLE) is the tier where the coupling has a hard *structural* target:
    the CLE's drift and diffusion are two images of the same propensity vector ``h >= 0``, so
    the learned pair ``(f_theta, g_phi g_phi^T)`` is constrained to the image of the
    propensity cone (:func:`mpinde.systems.sde.chemical_langevin.diffusion_from_drift`).

    **What that constraint is, stated at the strength it actually has.**  ``S`` is
    rank-deficient for both registered CLE presets (Brusselator ``2 x 4``), so "the diffusion
    is determined by the drift" is false as a description of this residual and is not the
    claim tested here.  What is pinned is the noise *geometry*; the *magnitude* is bounded
    from below only, and inflation is not bounded at all.
    :class:`~mpinde.sde.losses.physics.CLEConsistency` carries the measurements.

    **Why the Brusselator and not Schlögl.**  Both are CLE presets and §5 of the
    specification offers either.  Schlögl is ``D = 1``, so its covariance is a scalar and
    the cone has no shape to constrain -- measured over its own registered IC box with the
    true drift held fixed, halving ``C`` leaves the relative residual at zero on 100% of a
    225-point lattice.  The
    same perturbation fires on 59% of the Brusselator's, and the shape channel that fires on
    100% of it cannot even be posed at ``D = 1``.  Registered 2026-07-29; Schlögl is retained
    as the ``D = 1`` negative control in ``tests/test_physics_anchors.py``.

    **This probe does not fabricate an answer when it cannot run.**  It attempts both arms
    through :func:`mpinde.sde.train.train` and reports whatever stops it; the two structural
    blockers it used to report (``drift_diffusion`` unimplemented, and no diffusion head
    pairable with a ``D != M`` system) were both closed on 2026-07-29.

    **P3 is registered on two axes and both are computed here**: the axis-1 distributional
    metric (:func:`_ensemble_score`, paired across seeds under CRN) **and** the axis-5 CLE
    consistency residual (:func:`_cle_residual_score`).  ``distinguishable`` is their
    conjunction, which is what docs/preregistration.md registers.  The coupling arm wins axis 5
    by construction, so the verdict is decided by axis 1; see :func:`_cle_residual_score`.

    Returns:
        ``{"status", "blockers", "runs"}``.  ``status`` is ``"blocked"``, ``"ran"`` or
        ``"failed"``.
    """
    blockers: list[str] = []
    runs: list[dict[str, Any]] = []
    system = Brusselator()

    for anchor in ("drift", "drift_diffusion"):
        for seed in spec.seeds:
            cfg = _tier3_cfg(spec, "MPINeuralSDE", seed, anchor)
            try:
                with open_run(cfg, stage=STAGE, root=root, ledger=ledger) as run:
                    started = time.perf_counter()
                    result = train(
                        "MPINeuralSDE",
                        system,
                        cfg,
                        run=run,
                        ic_sampler=_ic_sampler(pilot_cell("both", seed, tier=3, anchor=anchor)),
                        snr_every=0,
                    )
                    seconds = time.perf_counter() - started
                    model = result.load_best()
                    score, stderr, n_bad = _ensemble_score(
                        model, system, spec, box=TIER3, model_tag=f"cle-{anchor}-{seed}"
                    )
                    residual = _cle_residual_score(model, system, spec)
                    run.log(pilot_cell=f"coupling:{anchor}", pilot_score=score)
                    runs.append(
                        {
                            "anchor": anchor,
                            "seed": seed,
                            "run_dir": str(run.dir),
                            "score": score,
                            "score_mc_stderr": stderr,
                            "cle_residual": residual,
                            "n_nonfinite_paths": n_bad,
                            "seconds": seconds,
                        }
                    )
            except (NotImplementedError, ValueError) as exc:
                blockers.append(f"physics_anchor={anchor!r}, seed={seed}: {exc}")
                break  # the blocker is structural; other seeds would report it identically

    if blockers and not runs:
        return {"status": "blocked", "blockers": tuple(blockers), "runs": ()}
    if blockers:
        return {"status": "failed", "blockers": tuple(blockers), "runs": tuple(runs)}

    by_anchor = {
        anchor: [r["score"] for r in runs if r["anchor"] == anchor]
        for anchor in ("drift", "drift_diffusion")
    }
    mc = {
        anchor: [r["score_mc_stderr"] for r in runs if r["anchor"] == anchor]
        for anchor in ("drift", "drift_diffusion")
    }
    # Same paired machinery as stage (b): two cells, same seeds, CRN.
    comparison = compare_cells(
        both=by_anchor["drift_diffusion"],
        phys_only=by_anchor["drift"],
        mic_only=by_anchor["drift"],
        mc_stderrs={
            "both": mc["drift_diffusion"],
            "phys": mc["drift"],
            "mic": mc["drift"],
        },
    )
    # Axis 5, the other half of the registered rule.  Lower residual is better, so the
    # coupling arm "wins" this axis iff its mean is strictly below the drift arm's.  No CI is
    # attached: the arm that trains on this quantity wins it by construction (see
    # `_cle_residual_score`), so a confidence interval here would dress up a tautology.
    resid = {
        anchor: [r["cle_residual"] for r in runs if r["anchor"] == anchor]
        for anchor in ("drift", "drift_diffusion")
    }
    mean_resid = {
        a: (sum(v) / len(v) if v else math.inf) for a, v in resid.items()
    }
    axis5_better = mean_resid["drift_diffusion"] < mean_resid["drift"]
    axis1_better = bool(comparison.beats_seed_spread and comparison.beats_mc_error)
    return {
        "status": "ran",
        "blockers": (),
        "runs": tuple(runs),
        "comparison": comparison.as_dict(),
        "cle_residual_mean": mean_resid,
        "axis5_better": axis5_better,
        "axis1_distinguishable": axis1_better,
        # P3 is registered on axis 5 AND axis 1; it fires unless the coupling cell is better
        # on BOTH.  `distinguishable` is kept as the key name every existing caller reads.
        "distinguishable": p3_distinguishable(axis1=axis1_better, axis5=axis5_better),
    }


# ---------------------------------------------------------------------------
# The pilot
# ---------------------------------------------------------------------------

_CAVEATS = (
    "A reduced-epoch pilot is a reliable kill-switch and a weak green light: a GO says the "
    "effect was visible early, not that it survives to convergence, on the reported ICs, "
    "on the other three testbeds, or against the nine required baselines (§6).",
    "The required-seed count is a LOWER bound on the seeds the full run needs if the epoch "
    "reduction under-separates the methods, which is the expected direction; it can bias "
    "the other way if a cell converges faster but plateaus in the same place. A "
    "reduced-epoch run cannot tell which happened.",
    "f_phys defaults to the exact generating drift, which is the most favourable possible "
    "physics anchor (§9 circularity). A GO under exact physics is therefore weaker evidence "
    "than it looks, while a NO-GO under exact physics is stronger: an anchor that does not "
    "help when it is perfect will not help when it is approximate.",
    "Every cell is instantiated from its Experiment-3 grid.Cell, so the treatment piloted "
    "is the treatment the money buys; the only permitted differences are epochs, device, "
    "the scoring budget and the seed count (ALLOWED_DIVERGENCES, enforced at config build). "
    "The consequence is that the pilot cannot run at all until the grid's registered "
    "objective is implemented -- refusing is the honest outcome, since a pilot of a "
    "substituted loss answers a question nobody asked (§8.2).",
    "The pilot exercises exactly one point of the §6 grid's data-loss and anchor axes (the "
    "headline em_nll cell at the drift anchor). The other five data losses and four anchors "
    "are untested by this pilot and by anything else.",
    "Scores are on the project's validation split (§8.3). The reported test split has its "
    "own master seed and is handed out only against a ledger claim, which nothing here "
    "makes, so no number from this pilot may be reported as a result.",
)


#: Priority in which fired rules are reported.  NO-GOs before CONDITIONALs, and within the
#: NO-GOs the ones that invalidate the later measurements first: a collapsed ``g_phi`` makes
#: the closure comparison a comparison between Neural ODEs (P1), an unmeasurable or
#: wrong-signed gap makes the seed arithmetic meaningless (P2), and P4 asks whether the
#: axis-1 *win* is real, so it can only be read once there is one.
#:
#: **P6 is last, deliberately.**  :func:`_decide` reports the *first* rule here whose status
#: is ``fire`` or ``unavailable``, and P6 fires on three of its four verdicts -- everything
#: except a clean synergy.  Placed any earlier it would become the pilot's standing answer
#: and permanently mask P4 (metric gaming, the §9 falsifier) and P3 (the untested §3
#: headline), which are findings about whether the numbers mean anything at all.  P6 refines
#: what a real effect *is*; the rules above it ask whether there is anything to refine.
_RULE_PRIORITY = ("P1", "P2", "P4", "P3", "P5", "P6")


def _p5_cost(spec: PilotSpec, seeds_required: int | None) -> RuleOutcome:
    """P5: project the full grid's cost and compare it with the budget.

    Every figure comes from :mod:`mpinde.experiments.costing` and nothing is re-derived here,
    so the quote traces to the commands recorded on ``costing.MEASURED_CPU`` -- the one
    measured basis -- rather than to this module.  ``costing`` owns the throughput,
    the uncertainty band and the unpriced-term list; P5 owns only the comparison to the
    budget and the run count.

    Seeds enter the run count: a P2 band of ``"raise"`` re-prices the grid at ``n_req`` seeds
    instead of five, which is exactly the re-pricing P2's registered consequence demands.

    Three ways this returns ``unavailable`` rather than a number, all of them §8.1:

    * the basis has not been measured yet (``s_per_epoch <= 0``, the ``__FILL__`` state);
    * the rate key has been renamed out from under it;
    * ``Quote.verdict`` says ``UNRESOLVED`` -- the priced band fits but ``costing`` is
      carrying one-sided unpriced terms, so "it fits" is not yet an answer.

    The quote excludes the §2 ``dt`` and noise-amplitude sweeps, whose run count the prereg
    records as [NOT FIXED]: it is a **lower bound** on the total, and says so.
    """
    seeds = SEEDS_REGISTERED if seeds_required is None else max(SEEDS_REGISTERED, seeds_required)
    n_runs = math.ceil(costing.FULL_GRID * seeds / SEEDS_REGISTERED)
    basis = costing.MEASURED_CPU
    thr = f"projected cost > GBP {spec.budget_gbp:.0f} (budget against gbp_high)"
    try:
        if basis.s_per_epoch <= 0.0 or basis.rel_uncertainty <= 0.0:
            raise ValueError(
                f"costing.MEASURED_CPU is not measured yet (s_per_epoch="
                f"{basis.s_per_epoch}, rel_uncertainty={basis.rel_uncertainty})"
            )
        per_hour = costing.runs_per_hour(basis, epochs=spec.full_epochs)
        q = costing.quote(
            n_runs, per_hour, P5_RATE,
            rel_uncertainty=basis.rel_uncertainty, unpriced=basis.unpriced,
        )
        spot = costing.quote(
            n_runs, per_hour, P5_RATE_SPOT,
            rel_uncertainty=basis.rel_uncertainty, unpriced=basis.unpriced,
        )
    except (KeyError, ValueError, ZeroDivisionError) as exc:
        return RuleOutcome(
            "P5", "unavailable", "CONDITIONAL",
            {"n_runs": n_runs, "seeds_priced": seeds, "budget_gbp": spec.budget_gbp},
            thr,
            f"the grid cannot be priced: {type(exc).__name__}: {exc}. No cost, throughput or "
            "projection may appear until it traces to a command that was run (§8.1), so the "
            "full run is not authorised by this pilot either way.",
        )
    call = q.verdict(spec.budget_gbp)
    return RuleOutcome(
        rule="P5",
        status={"OVER": "fire", "FITS": "pass", "UNRESOLVED": "unavailable"}[call],
        verdict_if_fired="CONDITIONAL",
        measured={
            "n_runs": n_runs,
            "seeds_priced": seeds,
            "runs_per_hour": q.runs_per_hour,
            "rel_uncertainty": q.rel_uncertainty,
            "rate": q.rate.name,
            "gbp": q.gbp,
            "gbp_high": q.gbp_high,
            "gbp_high_spot": spot.gbp_high,
            "budget_gbp": spec.budget_gbp,
            "quote_verdict": call,
            "unpriced": ", ".join(q.unpriced),
            "excludes": "the §2 dt and noise-amplitude sweeps (count NOT FIXED)",
        },
        threshold=thr,
        detail=(
            f"{n_runs} runs at {seeds} seeds: {q} -> {call} against GBP "
            f"{spec.budget_gbp:.0f} (spot, if that discount is available at launch: GBP "
            f"{spot.gbp_high:.2f})."
            # The unpriced terms are listed in full in `measured`, not inlined: there are
            # five of them and each is a paragraph, which would bury the verdict.
            + (f" {len(q.unpriced)} one-sided upward term(s) are unpriced (see"
               " measured['unpriced'])." if q.unpriced else "")
            + " Excludes the §2 sweeps, so it is a lower bound."
        ),
    )


def _axis3_gaps(by_cell: dict[str, list[CellRun]], rival: str) -> dict[str, GapStat]:
    """Paired combined-vs-``rival`` gaps on axes 3a and 3b, for rule P4.

    The rival is the one axis 1 picked, not a fresh per-axis choice: P4 asks whether *the
    axis-1 winner* is gaming the metric, so re-selecting the comparator per axis would answer
    a different question and would do it after seeing the numbers.

    A seed contributes only when **both** cells produced a finite value for that axis --
    dropping it from one cell alone would break the pairing that makes the comparison
    powerful.  Fewer than two usable seeds leaves the axis out, and :func:`_p4` reports the
    rule as ``unavailable`` rather than as a pass.
    """
    out: dict[str, GapStat] = {}
    for axis, attr, mc_attr in (("3a", "axis3a", "axis3a_mc"), ("3b", "axis3b", "axis3b_mc")):
        pairs = [
            quad
            for r, b in zip(by_cell[rival], by_cell["both"], strict=True)
            for quad in [
                (getattr(r, attr), getattr(b, attr), getattr(r, mc_attr), getattr(b, mc_attr))
            ]
            # The MC error must be finite too: `_mc_ratio` returns inf when the model's own
            # MFPT is exactly 0, and a seed whose §8.5 error bar is unbounded cannot enter a
            # comparison that is decided against that bar.
            if all(math.isfinite(v) for v in quad)
        ]
        if len(pairs) < 2:
            continue
        # RMS, not mean: per-run MC errors combine as variances when the cell mean is formed.
        rms = [math.sqrt(sum(p[i] ** 2 for p in pairs) / len(pairs)) for i in (2, 3)]
        out[axis] = paired_gap(
            [p[0] for p in pairs], [p[1] for p in pairs], *rms
        )
    return out


def _evaluate_rules(
    spec: PilotSpec,
    collapse: dict[str, Any],
    power: PowerResult | None,
    coupling: dict[str, Any],
    null_floor: dict[str, float],
    axes3: dict[str, GapStat],
) -> dict[str, RuleOutcome]:
    """Evaluate **all six** registered rules, whatever any of them says.

    Pure: it reads measurements and returns outcomes.  Every branch here is a line of
    docs/preregistration.md §5's table and is named by its ``P`` number, which is what makes
    the pilot checkable against its own registration.
    """
    rules: dict[str, RuleOutcome] = {}

    # -- P1: variance collapse in the MPINeuralSDE cell, >= 2 seeds (§4 F2). --
    n_col = int(collapse.get("headline_collapsed_seeds", 0))
    n_meas = int(collapse.get("headline_seeds_measured", 0))
    rules["P1"] = RuleOutcome(
        rule="P1",
        status="fire" if n_col >= P1_MIN_COLLAPSED_SEEDS else "pass",
        verdict_if_fired="NO-GO",
        measured={
            "cell": HEADLINE_CELL,
            "collapsed_seeds": n_col,
            "seeds_measured": n_meas,
            "other_cells_collapsed": [
                c for c in collapse.get("collapsed_cells", ()) if c != HEADLINE_CELL
            ],
        },
        threshold=f"collapsed on >= {P1_MIN_COLLAPSED_SEEDS} seeds of the {HEADLINE_CELL!r} cell",
        detail=(
            f"E||g_phi|| collapsed toward its sqrt(D)*g_min floor on {n_col}/{n_meas} "
            f"{HEADLINE_CELL!r} seeds. The trained object is a Neural ODE and every "
            "stochastic axis of §6 would be measuring a degenerate model."
            if n_col >= P1_MIN_COLLAPSED_SEEDS
            else f"no collapse pattern in the {HEADLINE_CELL!r} cell "
            f"({n_col}/{n_meas} seeds; threshold {P1_MIN_COLLAPSED_SEEDS})."
        ),
    )

    # -- P2: seeds required for the combined-vs-best-single gap. --
    rules["P2"] = _p2(power, null_floor)

    # -- P3: does the drift-diffusion coupling head beat the drift residual? --
    ran = coupling.get("status") == "ran"
    distinguishable = bool(coupling.get("distinguishable"))
    rules["P3"] = RuleOutcome(
        rule="P3",
        status="pass" if (ran and distinguishable) else "fire" if ran else "unavailable",
        verdict_if_fired="CONDITIONAL",
        measured={"status": coupling.get("status"), "distinguishable": distinguishable},
        threshold=(
            "the coupling cell is NOT better than the drift-only cell by more than "
            "max(seed CI, MC error) on either the CLE consistency residual or axis 1"
        ),
        detail=(
            "the drift-diffusion coupling head is statistically indistinguishable from the "
            "plain drift residual at pilot scale: the §3 headline is not supported and the "
            "contribution must be renamed."
            if ran and not distinguishable
            else "the coupling head is distinguishable from the drift residual."
            if ran
            else "the §3 headline could not be tested at all: "
            + "; ".join(coupling.get("blockers", ("no reason recorded",)))
        ),
    )

    # -- P4: metric gaming -- does the winner win only on its own loss's metric? --
    rules["P4"] = _p4(power, axes3)

    # -- P5: does the projected cost fit the money budget? --
    rules["P5"] = _p5_cost(spec, None if power is None else power.seeds_required)

    # -- P6: is the effect a closure, or additive? (2026-08-14 amendment.) --
    rules["P6"] = _p6(power)
    return rules


def _p2(power: PowerResult | None, null_floor: dict[str, float]) -> RuleOutcome:
    """P2, including its two preconditions: the gap must be measurable and correctly signed.

    A seed count computed from a gap smaller than the score's own resolution is arithmetic on
    noise, and no seed count detects an effect of the wrong sign -- so both are checked
    before the band, and both carry P2's own ``NO-GO``.  The statistics are entirely
    :mod:`mpinde.experiments.power`'s: this function chooses no threshold of its own.
    """
    if power is None:
        return RuleOutcome(
            "P2", "unavailable", "NO-GO", {}, f"n_req > {SEEDS_INFEASIBLE}",
            "stage (b) did not run; no closure evidence exists.",
        )
    floor = abs(null_floor["value"]) + 2.0 * null_floor["mc_stderr"]
    measured: dict[str, Any] = {
        "gap": power.gap,
        "rival": power.rival,
        "seed_sd": power.seed_sd,
        "mc_stderr": power.mc_stderr,
        "s_eff": power.s_eff,
        "d_eff": power.d_eff,
        "d_seed_only_superseded": power.d_paired,
        "seeds_required": power.seeds_required,
        "seeds_required_conservative": power.seeds_required_conservative,
        "seeds_required_superseded_ci_rule": power.seeds_required_ci_width,
        "band": power.band,
        "null_floor": floor,
    }
    thr = (
        f"n_req <= {SEEDS_REGISTERED} stand; {SEEDS_REGISTERED} < n_req <= "
        f"{SEEDS_INFEASIBLE} raise seeds and amend; n_req > {SEEDS_INFEASIBLE} the design "
        "cannot succeed as written"
    )
    # Order: "indistinguishable" before "wrong sign", because a gap of -1e-6 is the former
    # and calling it the latter would dress up noise as a finding.
    if abs(power.gap) < floor:
        return RuleOutcome(
            "P2", "fire", "NO-GO", measured, thr,
            f"the gap ({power.gap:+.5f}) is inside the score's own measured null floor "
            f"({floor:.5f} = |truth-vs-truth| + 2 MC stderr): the combined cell is not "
            f"distinguishable from {power.rival!r} by a score that cannot tell two samples "
            "of the same law apart at this separation.",
        )
    if power.gap <= 0.0:
        return RuleOutcome(
            "P2", "fire", "NO-GO", measured, thr,
            f"the combined cell was WORSE than {power.rival!r} at pilot length (gap "
            f"{power.gap:+.5f}, beyond the {floor:.5f} null floor); §6's closure claim needs "
            "it to beat BOTH single ingredients, and no seed count detects an effect of the "
            "wrong sign. Reduced epochs could reverse this, so the defensible reading is "
            "'not demonstrated', not 'disproved'.",
        )
    n, band = power.seeds_required, power.band
    if band == "infeasible":
        needed = str(n) if n is not None else f">{SEEDS_INFEASIBLE}"
        return RuleOutcome(
            "P2", "fire", "NO-GO", measured, thr,
            f"resolving the gap at 95%/80% needs {needed} seeds per cell against §6's "
            f"{SEEDS_REGISTERED} and the registered ceiling of {SEEDS_INFEASIBLE}: the "
            "design cannot support the claim as written. Restate the claim -- as an "
            "effect-size-with-CI report or as a null result -- rather than buying seeds.",
        )
    if band == "raise":
        return RuleOutcome(
            "P2", "fire", "CONDITIONAL", measured, thr,
            f"the effect is real at pilot length but under-powered at {SEEDS_REGISTERED} "
            f"seeds: it needs {n} (conservatively "
            f"{power.seeds_required_conservative}). Raising the seed count to {n} is itself "
            "a dated amendment, and the budget is re-priced at the new count (see P5).",
        )
    return RuleOutcome(
        "P2", "pass", "CONDITIONAL", measured, thr,
        f"{n} seeds resolve the gap at 95%/80%, within §6's {SEEDS_REGISTERED}.",
    )


def _p4(power: PowerResult | None, axes3: dict[str, GapStat]) -> RuleOutcome:
    """P4: the metric-gaming falsifier (§9).

    Fires when the combined cell **wins axis 1** and **loses both** axis 3a (MFPT / Kramers
    rate) and axis 3b (entropy production) -- the two axes no training objective sees.  Wins
    and losses are :class:`~mpinde.experiments.power.GapStat` decisions against the same
    ``max(seed spread, MC error)`` bar §8.4 and §8.5 register, so a gap inside the bar is a
    tie and cannot fire the rule.

    ``unavailable`` when either axis is missing -- which is a real and likely outcome at
    pilot length (a diverged long rollout, or zero barrier crossings inside the horizon).
    An unavailable P4 never passes: it blocks a bare ``GO``, exactly as a blocked P3 does.
    """
    missing = [a for a in ("3a", "3b") if a not in axes3]
    if power is None or missing:
        return RuleOutcome(
            "P4", "unavailable", "CONDITIONAL",
            {"missing_axes": missing},
            "combined cell loses BOTH 3a and 3b while winning axis 1",
            "no closure comparison exists" if power is None else
            f"axes {missing} could not be computed for enough seeds, so the §9 "
            "metric-gaming check did not run. Spending buys the axis-1 number and no "
            "evidence that the winner learned the law rather than the metric.",
        )
    wins_axis1 = power.gap > max(power.seed_sd, power.mc_stderr)
    a, b = axes3["3a"], axes3["3b"]
    fired = bool(wins_axis1 and a.loses and b.loses)
    return RuleOutcome(
        "P4", "fire" if fired else "pass", "NO-GO",
        {
            "wins_axis1": wins_axis1,
            "axis3a_gap": a.gap, "axis3a_noise_floor": a.noise_floor, "axis3a_loses": a.loses,
            "axis3b_gap": b.gap, "axis3b_noise_floor": b.noise_floor, "axis3b_loses": b.loses,
        },
        "combined cell loses BOTH 3a and 3b while winning axis 1",
        (
            f"metric gaming: the combined cell wins axis 1 by {power.gap:+.5f} but loses "
            f"both axis 3a ({a.gap:+.5f}) and axis 3b ({b.gap:+.5f}) -- the two axes no "
            "training loss sees. The headline as written is not supported; the claim must "
            "be restated to what 3a/3b support."
            if fired
            else f"no metric gaming: axis1 win={wins_axis1}, 3a lost={a.loses}, "
            f"3b lost={b.loses} (the rule needs all three)."
        ),
    )


def _p6(power: PowerResult | None) -> RuleOutcome:
    """P6: is the closure effect a **closure**, or merely additive? (2026-08-14 amendment.)

    P2 asks whether the combined cell beats the better single ingredient.  It cannot answer
    §6's actual claim, because under pure additivity that gap equals
    ``min(|a|, |b|)`` -- the *weaker main effect* -- and is strictly positive by
    construction.  P2 would therefore report a resolvable, correctly-signed, comfortably
    powered gap on data containing no interaction at all.  P6 reads the 2x2
    difference-in-differences instead (:func:`mpinde.experiments.power.closure_interaction`).

    **The gate is the noise floor, never a p-value.**  The exact test for this statistic is
    the sign-flip permutation on the per-seed contrasts, whose smallest attainable two-sided
    p-value is ``2^(1-n)``.  At the registered five seeds that is **0.0625 > alpha = 0.05**,
    so significance is unreachable however large the effect; six seeds is the minimum at
    which alpha is attainable at all.  Registering a rule that cannot fire would be a rule
    in name only, so ``p_signflip`` is reported and never read here -- the same treatment
    :func:`~mpinde.experiments.power.n_req_ci_width` gets.

    **The verdict is read from the interaction, never from the band.**  ``required_seeds``
    returns ``None`` for a non-positive effect and ``seed_band(None)`` is ``"infeasible"``,
    so a cleanly resolved *additive* result carries the infeasible band.  Reading the band
    here would print "the design is under-powered" for a result that is in fact a clean
    measurement of H0-closure being true.

    ``ADDITIVE`` fires as ``CONDITIONAL``, not ``NO-GO``: the grid is still worth running --
    two main effects that do not interact are a publishable result, and the preregistration
    registers H0-closure in advance as exactly that.  What it forbids is the *closure*
    wording, which is why the rule fires rather than passes.
    """
    thr = (
        "S = (phys + mic) - (both + base) exceeds max(seed spread, MC error) on the "
        f"{PRIMARY_INTERACTION_SCALE} scale, with the raw scale agreeing in sign"
    )
    if power is None or power.interaction is None:
        return RuleOutcome(
            "P6", "unavailable", "CONDITIONAL", {}, thr,
            "stage (b) did not run, or ran without the both-off baseline cell, so the 2x2 is "
            "incomplete and no interaction could be formed. P2's gap is not a substitute: it "
            "is positive under pure additivity.",
        )
    ci = power.interaction
    p = ci.primary
    measured: dict[str, Any] = {
        "verdict": ci.verdict,
        "primary_scale": p.scale,
        "S": p.s,
        "score_null_floor": p.null_floor,
        "additive_prediction": p.additive_prediction,
        "best_cell": p.worst_cell,
        "floor_limited": p.floor_limited,
        "S_by_scale": {k: v.s for k, v in ci.by_scale.items()},
        "noise_floor": p.stat.noise_floor,
        "seed_sd": p.stat.seed_sd,
        "mc_stderr": p.stat.mc_stderr,
        "ci_student_t": list(p.ci),
        "ci_percentile_bootstrap": list(p.ci_bootstrap),
        "p_signflip_NOT_A_GATE": p.p_signflip,
        "min_attainable_p": p.min_attainable_p,
        "seeds_required": p.seeds_required,
        "seeds_required_conservative": p.seeds_required_conservative,
        "n_seeds": p.n,
    }
    if ci.verdict == "FLOOR_LIMITED":
        return RuleOutcome(
            "P6", "fire", "NO-GO", measured, thr,
            f"the interaction cannot be read at all: {ci.verdict_reason} This is a NO-GO and "
            "not a CONDITIONAL, because unlike ADDITIVE it is not a statement about the "
            "method: it says the measurement could not resolve the cells being compared, so "
            "spending the grid budget would buy the same unreadable contrast at more seeds. "
            "Seeds do not fix it -- resolution does.",
        )
    if ci.verdict == "SYNERGY":
        return RuleOutcome(
            "P6", "pass", "CONDITIONAL", measured, thr,
            f"closure supported: {ci.verdict_reason}. The combination beats what the two "
            "ingredients separately predict, which is the §6 claim -- not merely beating "
            "each ingredient, which additivity alone would produce.",
        )
    if ci.verdict == "ANTAGONISTIC":
        return RuleOutcome(
            "P6", "fire", "CONDITIONAL", measured, thr,
            f"the ingredients INTERFERE: {ci.verdict_reason}. The combination is worse than "
            "the additive prediction, so §6's closure wording is not merely unsupported but "
            "contradicted; report the interference and rename the contribution.",
        )
    if ci.verdict == "NULL":
        return RuleOutcome(
            "P6", "fire", "CONDITIONAL", measured, thr,
            f"no closure claim is admissible: {ci.verdict_reason}. Report the interaction "
            "with its interval on both scales and make no synergy statement.",
        )
    return RuleOutcome(
        "P6", "fire", "CONDITIONAL", measured, thr,
        f"ADDITIVE, which is registered null hypothesis H0-closure and is a result, not a "
        f"failure: {ci.verdict_reason}. Physics and MIC each help and do not interact, so "
        "the grid is still worth running -- but the paper may not use the word closure, and "
        "the contribution is renamed to the two main effects it actually has.",
    )


def _decide(rules: dict[str, RuleOutcome]) -> tuple[str, str]:
    """Choose which fired rule to report.  All six were already evaluated.

    Returns ``("GO", ...)`` only when every rule passed: an ``unavailable`` rule is never a
    pass, because "we could not check" and "we checked and it was fine" are different
    statements and only one of them licenses spending.
    """
    for key in _RULE_PRIORITY:
        r = rules.get(key)
        if r is not None and r.status in ("fire", "unavailable"):
            prefix = "" if r.status == "fire" else "NOT EVALUATED -- "
            return (r.verdict_if_fired, f"{r.rule}: {prefix}{r.detail}")
    p2 = rules["P2"].measured
    p6 = rules["P6"].measured
    return (
        "GO",
        f"P1-P6 all pass. No variance collapse; the combined cell beats "
        f"{p2.get('rival')!r} by {p2.get('gap', float('nan')):+.5f}, above both the seed "
        f"spread and the Monte-Carlo error; {p2.get('seeds_required')} seeds resolve it at "
        f"95%/80%, within §6's {SEEDS_REGISTERED}; the interaction contrast is "
        f"S={p6.get('S', float('nan')):+.5f} on the {p6.get('primary_scale')} scale, so the "
        "effect is a closure and not two additive main effects; the winner does not lose the "
        "two axes no loss sees; the projected cost fits the budget. This is a weak green "
        "light -- see caveats.",
    )


def run_pilot(
    spec: PilotSpec | None = None,
    *,
    root: str | Path = RUNS_ROOT,
    ledger: str | Path = LEDGER_PATH,
    f_phys: DynamicalSystem | None = None,
    skip_coupling: bool = False,
) -> PilotVerdict:
    """Run the whole pilot and return the verdict.  Records itself in the ledger (§8.7).

    Stage (a) trains **every seed of the** :data:`HEADLINE_CELL` first and stops there if P1
    fires -- the other three cells (nine runs at three seeds) are saved on the one failure
    that makes them meaningless.  It is all the headline seeds and not just the first
    because P1's registered threshold is ``>= 2`` collapsed seeds, and a short-circuit after
    one seed can only evaluate a different, unregistered rule -- which is precisely the
    defect the 2026-07-27 amendment records.  The extra cost of obeying the registration is
    at most ``len(seeds) - 1`` runs, and only in the case that stops the project.

    Args:
        spec: the pilot's settings; defaults to :class:`PilotSpec`.
        root: runs root (point at a tmp dir in tests).
        ledger: markdown ledger to append to.
        f_phys: physics prior for ``L_phys``.  ``None`` means the exact generating drift,
            which is the most favourable case -- see :data:`_CAVEATS`.
        skip_coupling: skip stage (c).  Only for tests; a skipped stage (c) is reported as
            ``"skipped"`` and can never produce a ``GO``.

    Returns:
        :class:`PilotVerdict`.  A ``NO-GO`` is a result, not a failed attempt.
    """
    spec = PilotSpec() if spec is None else spec
    system = DoubleWell2D(sigma=spec.sigma)

    # -- stage (a): P1, on every seed of the headline cell (see this function's docstring).
    runs: list[CellRun] = [
        _train_cell(spec, HEADLINE_CELL, s, root=root, ledger=ledger, f_phys=f_phys)[0]
        for s in spec.seeds
    ]
    n_headline_collapsed = sum(r.collapsed for r in runs)
    p1_fired = n_headline_collapsed >= P1_MIN_COLLAPSED_SEEDS

    power: PowerResult | None = None
    if not p1_fired:
        for cell in CELLS:
            if cell == HEADLINE_CELL:
                continue  # trained as stage (a)
            for seed in spec.seeds:
                run_row, _ = _train_cell(
                    spec, cell, seed, root=root, ledger=ledger, f_phys=f_phys
                )
                runs.append(run_row)

    by_cell = {cell: [r for r in runs if r.cell == cell] for cell in CELLS}
    for rows in by_cell.values():
        rows.sort(key=lambda r: spec.seeds.index(r.seed))

    collapse = {
        # P1's own numbers, kept apart from the reported-but-not-gating ones below.
        "headline_cell": HEADLINE_CELL,
        "headline_collapsed_seeds": n_headline_collapsed,
        "headline_seeds_measured": len(by_cell[HEADLINE_CELL]),
        "p1_threshold": P1_MIN_COLLAPSED_SEEDS,
        # Reported, NOT a gate: a baseline cell losing its diffusion is a fact about the
        # baseline. Experiment 1 already recorded F2 firing on `NeuralSDE+phys` at one seed,
        # and treating that as a hard stop would kill the project on a baseline's result.
        "any_collapsed": any(r.collapsed for r in runs),
        "collapsed_cells": tuple(sorted({r.cell for r in runs if r.collapsed})),
        "short_circuited": p1_fired,
        "per_cell": {
            cell: {
                "collapsed": any(r.collapsed for r in rows),
                "collapsed_seeds": sum(r.collapsed for r in rows),
                "half_lives": max((r.half_lives for r in rows), default=float("nan")),
                "tail_over_floor": min(
                    (r.tail_over_floor for r in rows), default=float("nan")
                ),
            }
            for cell, rows in by_cell.items()
            if rows
        },
    }

    # Measured BEFORE the comparison, not after: `compare_cells` now needs the score's own
    # resolution to guard the interaction (a contrast between values the score never resolved
    # is not a finding). It depends only on (spec, system) -- no trained cell -- so moving it
    # earlier changes nothing it measures.
    null_floor = _null_floor(spec, system)

    axes3: dict[str, GapStat] = {}
    if not p1_fired:
        power = compare_cells(
            null_floor=abs(null_floor["value"]) + 2.0 * null_floor["mc_stderr"],
            both=[r.score for r in by_cell["both"]],
            phys_only=[r.score for r in by_cell["phys"]],
            mic_only=[r.score for r in by_cell["mic"]],
            baseline=[r.score for r in by_cell["base"]],
            mc_stderrs={
                cell: [r.score_mc_stderr for r in rows] for cell, rows in by_cell.items()
            },
        )
        axes3 = _axis3_gaps(by_cell, power.rival)

    if skip_coupling or p1_fired:
        coupling: dict[str, Any] = {
            "status": "skipped",
            "blockers": ("stage (c) was not run",),
            "runs": (),
        }
    else:
        coupling = coupling_probe(spec, root=root, ledger=ledger)

    total = sum(r.seconds for r in runs)
    per_epoch = total / (len(runs) * spec.epochs)
    cost = {
        "total_seconds": total,
        "seconds_per_run": total / len(runs),
        "seconds_per_epoch": per_epoch,
        "n_runs": float(len(runs)),
        "projected_full_run_seconds": per_epoch * spec.full_epochs,
        "extrapolation_factor": spec.reduction_factor,
    }

    rules = _evaluate_rules(spec, collapse, power, coupling, null_floor, axes3)
    verdict, reason = _decide(rules)
    out = PilotVerdict(
        verdict=verdict,
        reason=reason,
        spec=spec,
        runs=runs,
        collapse=collapse,
        power=power,
        coupling=coupling,
        null_floor=null_floor,
        cost=cost,
        rules=rules,
        axes3=axes3,
        caveats=_CAVEATS,
    )

    # The pilot itself is a run: §8.7 keeps it in the ledger whatever it decided.
    pilot_cfg = replace(
        _tier1_cfg(spec, "MPINeuralSDE", spec.seeds[0]),
        name="exp2-pilot",
        method="pilot",
        notes=f"exp2 go/no-go pilot over {len(runs)} training runs",
    )
    with open_run(pilot_cfg, stage=STAGE, root=root, ledger=ledger) as run:
        run.save_json("verdict.json", out.as_dict())
        run.path("summary.txt").write_text(out.summary(), encoding="utf-8")
        run.log(**out.as_metrics())
    return out


def _fake_power(
    gap: float, seed_sd: float, mc: float, n: int = 3, interaction: float | None = None
) -> PowerResult:
    """A :class:`PowerResult` with a prescribed gap, for exercising the rules as a function.

    Built through :func:`~mpinde.experiments.power.compare_cells` rather than by hand so the
    fields stay consistent with the real thing: the ``both`` cell is offset from ``phys`` by
    ``gap`` and jittered by ``seed_sd``.

    ``interaction`` prescribes the **raw-scale** contrast
    ``S = (phys + mic) - (both + base)``, which P6 reads and P2 cannot see.  With
    ``base = b`` the three other cells are ``phys = b``, ``mic = b + 1``, ``both = b - gap``,
    so ``S = 1 + gap - offset`` where ``offset`` is how much worse the baseline is; the
    offset is solved for the requested ``S``.  Default ``gap`` -- a synergistic quartet, so
    the all-pass fixture stays a GO.  Pass ``0.0`` for the exactly-additive case, which is
    the one the superseded rule could not distinguish from closure.
    """
    s_target = gap if interaction is None else interaction
    offset = 1.0 + gap - s_target
    base = [1.0 + seed_sd * k for k in range(n)]
    return compare_cells(
        both=[v - gap for v in base],
        phys_only=base,
        mic_only=[v + 1.0 for v in base],
        baseline=[v + offset for v in base],
        mc_stderrs={
            "both": [mc] * n, "phys": [mc] * n, "mic": [mc] * n, "base": [mc] * n,
        },
    )


def _rule_selftest() -> None:
    """Exercise every branch of the P1-P6 rules on constructed inputs -- no training.

    The decision rule is a pure function of measurements, so it is tested as one.  A pilot
    whose rule is only ever exercised by whatever the training happened to produce is a
    rule with untested branches, which is how P4 and P5 came to be absent for a whole wave.
    """
    spec = PilotSpec(epochs=12, seeds=(0, 1, 2))
    clean = {"value": 0.0, "mc_stderr": 1e-9}
    ok_coupling = {"status": "ran", "distinguishable": True, "blockers": ()}
    blocked = {"status": "blocked", "distinguishable": False, "blockers": ("no head",)}
    # A comfortable axis-1 win: gap 0.20 against seed_sd 0.001 and MC 0.001.
    win = _fake_power(0.20, 0.001, 0.001)
    good3 = {
        "3a": paired_gap([1.0, 1.0, 1.0], [0.1, 0.1, 0.1], 0.001, 0.001),
        "3b": paired_gap([1.0, 1.0, 1.0], [0.1, 0.1, 0.1], 0.001, 0.001),
    }
    bad3 = {  # combined loses both by far more than the noise floor
        "3a": paired_gap([0.1, 0.1, 0.1], [1.0, 1.0, 1.0], 0.001, 0.001),
        "3b": paired_gap([0.1, 0.1, 0.1], [1.0, 1.0, 1.0], 0.001, 0.001),
    }

    def decide(**kw: Any) -> tuple[str, dict[str, RuleOutcome]]:
        args: dict[str, Any] = {
            "collapse": {"headline_collapsed_seeds": 0, "headline_seeds_measured": 3},
            "power": win, "coupling": ok_coupling, "null_floor": clean, "axes3": good3,
        }
        args.update(kw)
        rules = _evaluate_rules(spec, **args)
        return _decide(rules)[0], rules

    # 1. All six pass -> GO, and every rule was actually evaluated (none missing).
    verdict, rules = decide()
    assert set(rules) == {"P1", "P2", "P3", "P4", "P5", "P6"}, sorted(rules)
    # P5 is the only rule that can be non-passing here: `costing.MEASURED_CPU` may not be
    # measured yet, in which case P5 is `unavailable` and the GO is correctly withheld.
    assert verdict == "GO" or rules["P5"].status != "pass", (verdict, rules["P5"].detail)
    # 2. P1 fires on >= 2 collapsed HEADLINE seeds, and NOT on one, and NOT on other cells --
    #    the B4 defect: `any_collapsed` would have stopped the project on the second of these.
    assert decide(collapse={"headline_collapsed_seeds": 2, "headline_seeds_measured": 3})[
        0] == "NO-GO"
    v1, r1 = decide(collapse={
        "headline_collapsed_seeds": 1, "headline_seeds_measured": 3,
        "any_collapsed": True, "collapsed_cells": ("phys",)})
    assert r1["P1"].status == "pass" and v1 != "NO-GO", (v1, r1["P1"].detail)
    # 3. P2's three bands map onto their registered consequences, and the ceiling is 15.
    bands = {}
    for gap, sd in ((0.20, 0.001), (0.02, 0.01), (0.004, 0.01)):
        p = _fake_power(gap, sd, sd)
        bands[p.band] = _evaluate_rules(spec, {"headline_collapsed_seeds": 0,
                                               "headline_seeds_measured": 3},
                                        p, ok_coupling, clean, good3)["P2"]
    assert set(bands) == {"ok", "raise", "infeasible"}, sorted(bands)
    assert bands["ok"].status == "pass"
    assert (bands["raise"].status, bands["raise"].verdict_if_fired) == ("fire", "CONDITIONAL")
    assert (bands["infeasible"].status, bands["infeasible"].verdict_if_fired) == (
        "fire", "NO-GO")
    # 4. P2's preconditions: an unmeasurable gap and a wrong-signed gap are both NO-GO.
    assert decide(null_floor={"value": 0.5, "mc_stderr": 0.1})[0] == "NO-GO"
    assert decide(power=_fake_power(-0.20, 0.001, 0.001))[0] == "NO-GO"
    # 5. P4 -- the falsifier that did not exist before 2026-07-27. Fires only on the full
    #    conjunction, is `unavailable` (never `pass`) when an axis is missing, and treats a
    #    gap inside the noise floor as a TIE rather than a loss.
    v4, r4 = decide(axes3=bad3)
    assert (r4["P4"].status, v4) == ("fire", "NO-GO"), (r4["P4"].detail, v4)
    assert decide(axes3={"3a": bad3["3a"]})[1]["P4"].status == "unavailable"
    tie = paired_gap([1.0, 1.0, 1.0], [1.0001, 1.0, 0.9999], 0.01, 0.01)
    assert not tie.loses and decide(axes3={"3a": tie, "3b": bad3["3b"]})[1][
        "P4"].status == "pass"
    # 6. P3 blocked is `unavailable`, which downgrades a GO but is not a NO-GO.
    v3, r3 = decide(coupling=blocked)
    assert (r3["P3"].status, v3) == ("unavailable", "CONDITIONAL"), (r3["P3"].status, v3)
    # 7. P5 prices the grid from `costing` alone and re-prices it when P2 says raise seeds.
    #    Run count and budget are asserted unconditionally; the money is asserted only when
    #    `costing.MEASURED_CPU` has been measured -- an unmeasured basis must give
    #    `unavailable` and NOT a number, which is §8.1 and is asserted as the else branch.
    p5_five = _p5_cost(spec, 5)
    p5_ten = _p5_cost(spec, 10)
    assert p5_ten.measured["n_runs"] == 2 * p5_five.measured["n_runs"] == 2 * costing.FULL_GRID
    assert p5_five.measured["budget_gbp"] == BUDGET_GBP
    if costing.MEASURED_CPU.s_per_epoch > 0.0:
        assert p5_ten.measured["gbp_high"] > p5_five.measured["gbp_high"] > 0.0
        assert _p5_cost(replace(spec, budget_gbp=1e-6), 5).status == "fire"
        assert _p5_cost(replace(spec, budget_gbp=1e9), 5).status in ("pass", "unavailable")
    else:
        assert p5_five.status == "unavailable" and "gbp" not in p5_five.measured, p5_five
        assert "not measured yet" in p5_five.detail, p5_five.detail
    # 8. An `unavailable` rule is never a pass: no combination of unavailables gives a GO.
    assert decide(coupling=blocked, axes3={})[0] != "GO"
    # 9. `_axis3_gaps`: pairing, seed-dropping, and the non-finite guards -- the plumbing P4
    #    reads. A seed missing from EITHER cell must drop from BOTH, or the pairing is a lie.
    def _cr(cell: str, seed: int, a: float, amc: float = 0.01) -> CellRun:
        return CellRun(cell, CELLS[cell], seed, "", 0.0, 0.0, 0.0, False, 0.0, 0.0, 0.0,
                       0.0, 0, axis3a=a, axis3a_mc=amc, axis3b=a, axis3b_mc=amc)

    ok = {"phys": [_cr("phys", s, 1.0) for s in range(3)],
          "both": [_cr("both", s, 0.4) for s in range(3)]}
    g = _axis3_gaps(ok, "phys")
    assert set(g) == {"3a", "3b"} and abs(g["3a"].gap - 0.6) < 1e-12 and g["3a"].n == 3
    holed = {"phys": ok["phys"], "both": [_cr("both", 0, math.nan), *ok["both"][1:]]}
    assert _axis3_gaps(holed, "phys")["3a"].n == 2, "a hole in one cell must drop the pair"
    inf_mc = {"phys": [_cr("phys", s, 1.0, math.inf) for s in range(3)], "both": ok["both"]}
    assert "3a" not in _axis3_gaps(inf_mc, "phys"), "an unbounded MC error is not a datum"
    # 10. `_axes_3ab` never raises into the pilot: a model that cannot be evaluated returns a
    #     named `nan` row, because a crash twelve runs into a pilot loses the eleven before it.
    bad = _axes_3ab(None, DoubleWell2D(), _tier1_cfg(PilotSpec(epochs=12), CELLS["both"], 0),
                    None, 1.0)
    assert math.isnan(bad[0]) and bad[4] != "ok" and bad[4], bad
    # 11. P6 -- closure vs additivity (2026-08-14 amendment). THE POINT OF THE RULE: P2 and
    #     P6 must DISAGREE on exactly-additive data. P2 sees a large, clean, correctly-signed,
    #     comfortably-powered gap, because under additivity that gap is the weaker main
    #     effect; P6 must refuse to call it closure. A mutation reverting P6 to any function
    #     of `power.gap` fails here.
    additive = _fake_power(0.20, 0.001, 0.001, interaction=0.0)
    r_add = _evaluate_rules(spec, {"headline_collapsed_seeds": 0, "headline_seeds_measured": 3},
                            additive, ok_coupling, clean, good3)
    assert r_add["P2"].status == "pass", r_add["P2"].detail  # P2: a clean, resolvable gap
    assert r_add["P2"].measured["gap"] > 0.1 and r_add["P2"].measured["band"] == "ok"
    assert r_add["P6"].status == "fire", r_add["P6"].detail  # P6: but NOT a closure
    # Non-vacuity: P6 must not be firing merely because S is always zero. The synergy
    # fixture's S is bounded away from its own floor, on the same code path.
    assert rules["P6"].measured["S"] > 10.0 * rules["P6"].measured["noise_floor"] > 0.0
    # 12. P6's four verdicts are reachable and distinct, and only SYNERGY passes.
    assert rules["P6"].status == "pass" and rules["P6"].measured["verdict"] == "SYNERGY"
    seen = {r_add["P6"].measured["verdict"], rules["P6"].measured["verdict"]}
    mult = compare_cells(  # multiplicative truth: log-additive, raw reads as antagonism
        both=[0.30, 0.30, 0.30], phys_only=[0.5, 0.5, 0.5],
        mic_only=[0.6, 0.6, 0.6], baseline=[1.0, 1.0, 1.0],
        mc_stderrs={k: [1e-4] * 3 for k in ("both", "phys", "mic", "base")})
    r_mult = _evaluate_rules(spec, {"headline_collapsed_seeds": 0, "headline_seeds_measured": 3},
                             mult, ok_coupling, clean, good3)
    assert r_mult["P6"].measured["verdict"] == "ADDITIVE", r_mult["P6"].measured
    assert r_mult["P6"].status == "fire" and r_mult["P6"].verdict_if_fired == "CONDITIONAL"
    seen.add(r_mult["P6"].measured["verdict"])
    assert {"SYNERGY", "ADDITIVE", "NULL"} <= seen, seen  # three distinct branches exercised
    # 13. P6 is UNAVAILABLE, never a pass, when the 2x2 is incomplete -- which is what an
    #     omitted `baseline` produces, and is the state the whole repo was in before today.
    no_base = compare_cells(both=[0.8, 0.8, 0.8], phys_only=[1.0, 1.0, 1.0],
                            mic_only=[1.0, 1.0, 1.0])
    assert _p6(no_base).status == "unavailable" and _p6(None).status == "unavailable"
    assert decide(power=no_base)[0] != "GO", "an unevaluated closure test cannot license spend"
    # 14. P6 is LAST: a fired P4 (metric gaming) must still be the reported verdict even when
    #     P6 has also fired. Placed earlier, P6 would mask P4 and P3 on almost every real run.
    v_both, r_both = decide(power=additive, axes3=bad3)
    assert r_both["P4"].status == "fire" and r_both["P6"].status == "fire"
    assert (v_both, _decide(r_both)[1][:3]) == ("NO-GO", "P4:"), (v_both, _decide(r_both)[1])
    assert _RULE_PRIORITY[-1] == "P6", _RULE_PRIORITY
    # 15. P6 reads the NOISE FLOOR, never `seed_band` and never the p-value. At n=3 the
    #     sign-flip floor is 0.25, so no p-value could ever clear alpha here -- and the rule
    #     still returns a verdict, which is only possible if it never consulted one.
    assert r_add["P6"].measured["min_attainable_p"] > 0.05, r_add["P6"].measured
    assert r_mult["P6"].measured["p_signflip_NOT_A_GATE"] >= 0.0
    print("OK -- exp2_pilot rule self-test passed")


def _selftest(root: str | Path | None = None) -> None:  # pragma: no cover - runnable check
    """Rule branches, config fidelity to the grid, the IC splits, then a 12-epoch smoke run.

    Run with ``python -m mpinde.experiments.exp2_pilot``.  Three parts:

    * the rule half (:func:`_rule_selftest`) asserts the decision rule without training;
    * the fidelity half asserts that every pilot cell **is** its Experiment-3 grid cell up to
      :data:`ALLOWED_DIVERGENCES`, that the MIC curriculum is actually wired, and that the
      guard fires when a treatment field is changed by hand -- these are the checks that make
      the verdict transferable, and they cost nothing;
    * the smoke half trains one 12-epoch cell **if** the grid's registered objective is
      implemented, and otherwise asserts that the pilot *refused* and named what is missing.
      Both outcomes must leave a ledger row tagged ``pilot``, which is the §8.2 property.
      Note the first branch costs real time once ``em_nll`` lands: the pilot now runs the
      grid's ``mic_batch`` and time grid, not a pilot-sized one.
    """
    import tempfile

    from mpinde.core.ledger import TestSetReuseError, claim_test_eval, read_ledger

    _rule_selftest()
    # Only fields outside `_GRID_LOCKED` are shrunk. `eval_t_long` is cut hard, which
    # normally leaves axis 3a with no barrier crossings inside the horizon -- so this run
    # also exercises P4's `unavailable` branch, which is the branch that must never pass.
    # `coupling_epochs` is reduced with everything else, and that is not cosmetic.  It
    # defaults to 200 and this spec had reduced only `epochs`, which was harmless for as long
    # as stage (c) could not run at all -- Tier 3 raised `noise_dim 1 != 4` and the stage
    # reported `blocked` without training.  It became runnable on 2026-07-29, at which point
    # this self-check silently started training a 200-epoch Tier-3 probe: measured 12.9 s on
    # 2026-07-27 (`tests/test_selfchecks.py::_SLOW`), it then exceeded that file's 600 s
    # subprocess timeout.  A reduced-length knob that only some stages read is a reduction
    # nobody made -- the same shape as the MIC sampler this module's `_ic_sampler` docstring
    # records, where a switch nobody set meant a cell tested nothing.
    spec = PilotSpec(
        epochs=12, coupling_epochs=12, seeds=(0, 1), n_ics=4, n_paths=16, eval_t_long=2.0
    )

    # -- B5: the pilot trains the treatment the grid will run, or it does not run.
    for key, method in CELLS.items():
        cell = pilot_cell(key, 0)
        cfg = _tier1_cfg(spec, method, 0)
        moved = set(_config_diff(cfg, cell.config()))
        assert moved <= ALLOWED_DIVERGENCES, (key, sorted(moved - ALLOWED_DIVERGENCES))
        assert (cell.method, cfg.core.mic, cfg.core.ic_sampler) == (
            method,
            cell.mic,
            "mic" if cell.mic else "uniform",
        ), (key, cfg.core.mic, cfg.core.ic_sampler)
        assert (_ic_sampler(cell) is None) is not cell.mic, f"{key}: MIC curriculum not wired"

    base_cell, base_cfg = pilot_cell("base", 0), _tier1_cfg(spec, CELLS["base"], 0)
    tampered = replace(base_cfg, sde=replace(base_cfg.sde, weighting="fixed"))
    try:
        _assert_matches_grid(tampered, base_cell)
    except ValueError as exc:
        guard_fired = "sde.weighting" in str(exc)
    else:
        guard_fired = False
    assert guard_fired, "the divergence guard did not fire on a hand-changed lambda strategy"

    # -- B7: the reported test split exists, is unreachable from here, and is claimed once.
    val, train_ = split_context("val"), split_context("train", run_seed=0)
    assert val.entropy(split_stream("val", "ic")) not in {
        train_.entropy(split_stream("train", "ic")),
        train_.entropy(split_stream("val", "ic")),  # even the same name cannot alias
    }, "the val and train splits are not disjoint"
    try:
        split_context("test")
    except ValueError as exc:
        refused = "claim_test_eval" in str(exc)
    else:
        refused = False
    assert refused, "the test split was handed out with no claim (§8.3)"

    with tempfile.TemporaryDirectory() as td:
        base = Path(td) if root is None else Path(root)
        claim = claim_test_eval(base_cfg, registry=base / "claims", note="exp2 selftest")
        assert split_context("test", claim=claim).seed == SPLIT_SEEDS["test"]
        try:
            claim_test_eval(base_cfg, registry=base / "claims")
        except TestSetReuseError:
            reused = True
        else:
            reused = False
        assert reused, "a configuration spent its one test evaluation twice (§8.3)"

        # -- the smoke half.
        ledger = base / "L.md"
        blocked = ""
        if pilot_cell(HEADLINE_CELL, 0).impl().implemented:
            out = run_pilot(spec, root=base / "runs", ledger=ledger)
            assert out.verdict in ("GO", "NO-GO", "CONDITIONAL"), out.verdict
            assert out.reason, "a verdict with no reason is not a verdict"
            assert out.coupling["status"] in ("blocked", "ran", "failed"), out.coupling
            # P3's registered conjunction, over the truth table rather than over this run's
            # own values.  Asserting it against the live output is VACUOUS -- the coupling arm
            # wins axis 5 by construction, so `axis1 and True == axis1` and a mutation
            # narrowing the rule to axis-1-only is invisible.  Measured: that mutation
            # survived the whole suite twice before this table existed.
            assert [
                p3_distinguishable(axis1=a, axis5=b)
                for a in (False, True)
                for b in (False, True)
            ] == [False, False, False, True]
            if out.coupling["status"] == "ran":
                c = out.coupling
                assert c["distinguishable"] == p3_distinguishable(
                    axis1=c["axis1_distinguishable"], axis5=c["axis5_better"]
                )
                # Both halves must be real numbers, or the conjunction is satisfied by a
                # missing key defaulting to something falsey.
                resid = c["cle_residual_mean"]
                assert all(math.isfinite(v) for v in resid.values()), resid
                assert c["axis5_better"] == (resid["drift_diffusion"] < resid["drift"])
            assert set(out.rules) == {"P1", "P2", "P3", "P4", "P5", "P6"}, sorted(out.rules)
            assert out.reason.startswith(tuple(out.rules)) or out.verdict == "GO", out.reason
            if not out.collapse["short_circuited"]:
                assert out.power is not None and out.power.n_seeds == 2
                assert len(out.runs) == 8, len(out.runs)
            else:
                assert len(out.runs) == 2, len(out.runs)
            # Axes 3a/3b either produced a comparison or said why not; never silently absent.
            assert all(r.axes3_status for r in out.runs)
            assert out.cost["seconds_per_epoch"] > 0.0
            print(out.summary())
        else:
            try:
                _train_cell(
                    spec, "base", 0, root=base / "runs", ledger=ledger, f_phys=None
                )
            except NotImplementedError as exc:
                blocked = str(exc)
            assert HEADLINE_DATA_LOSS in blocked, (
                "the pilot did not refuse the grid's unimplemented objective by name; it "
                f"raised {blocked!r} instead"
            )
            print(f"pilot BLOCKED, as it must be until the grid's objective exists: {blocked}")

        rows = read_ledger(ledger)
        assert rows and {r["stage"] for r in rows} == {STAGE}, (
            f"pilot rows are not tagged {STAGE!r} and are indistinguishable from results "
            f"(§8.2): {[r['stage'] for r in rows]}"
        )


if __name__ == "__main__":  # pragma: no cover
    _selftest()
