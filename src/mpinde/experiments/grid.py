r"""The pre-registered ablation grid of §6, enumerated honestly.

Spec section: §6 (*"the ablation grid **is** the paper"*), §8.2 (pre-register before
comparing), §9 (*"baseline sandbagging -- the most common fake result in this literature"*).

What this module is
===================

One function, :func:`enumerate_cells`, turns the registered grid

.. code-block:: text

    { physics in (none, drift, drift+diffusion coupling, Fokker-Planck, martingale) }   5
        x { MIC in (off, on) }                                                          2
        x { data loss in the F1 admissible set }                                        6
        x { seed in (0,1,2,3,4) }                                                       5
        = 300 runs per testbed
    + { 10 registered baselines B1-B10 } x { 5 seeds }                                 50
                                                                                  --------
    enumerated per testbed                                                            350
    x 4 testbeds (Tiers 1, 3, 2, 4)                                                 1,400
    + Tier-1 extrapolation arm (closure quartet x 5 seeds, restricted IC support)      20
                                                                                  --------
    enumerated                                                                      1,420

into a list of :class:`Cell` objects, each carrying the :class:`~mpinde.core.config.RunConfig`
that would produce it and an :class:`Impl` verdict saying whether the code to run it exists
**today**.

Enumerated cells are not training runs -- reconcile before budgeting
====================================================================

The 1,420 above is the number of *rows in the paper's tables*.  The number of *trainings*
that cost money is **1,340**, and the difference is not rounding:

.. code-block:: text

    1,420 enumerated
    -   80 B1-B4 duplicates (4 baselines x 5 seeds x 4 testbeds)
    = 1,340 distinct configs == distinct training runs

Baselines B1-B4 (plain Neural SDE / +physics / +MIC / MPINeuralSDE) **are** four grid cells:
``physics in (none, drift) x MIC in (off, on)`` at :data:`HEADLINE_DATA_LOSS`.  Their
:meth:`Cell.config` returns the grid twin's config unchanged, so the two rows share a config
hash, the runner trains them once, and both rows are populated from that one run.

For the same reason the "1,380 runs" figure in the experiment plan does not reproduce here.
That figure is ``(300 grid + 45 baselines) x 4`` with 45 = 9 baselines x 5 seeds; it counts
B1-B4 as separate from the grid (they are not: -80) and omits the B10 structured oracle
(+20).  ``1,380 - 80 + 20 = 1,320``, plus the 20-cell extrapolation arm
(:data:`EXTRAP_REGION`) gives 1,340.  The corrected number is the one :func:`coverage`
returns and the one the cost model must be applied to; :func:`_selfcheck` pins both.


Why the ``IMPLEMENTED`` / ``NOT YET IMPLEMENTED`` flag exists
============================================================

Not every registered level is implemented; the classification below is derived from
``sde.train._IMPLEMENTED``, never transcribed (run ``python -m mpinde.experiments.grid``
for today's count).  ``mpinde.baselines`` does not exist.

The dangerous alternative is a runner that silently substitutes what it has for what was
asked: the ledger row then names an objective that was never optimised (§8.1) and the missing
baselines score whatever an unrun model scores, which is §9's "baseline sandbagging" verbatim.
So every cell is classified, and the classification is **derived from the trainer's own
registry**, never from a second hand-written list here:

* data loss / physics anchor / continuity form -> :func:`_trainer_accepts` calls
  ``sde.train``'s own ``_check_implemented``.  When a level lands in the trainer, the cells
  carrying it flip to ``IMPLEMENTED`` with no edit to this file, and this file can never
  disagree with the trainer about what exists.  How many cells that is, is a product of
  three axes with a mic factor conditional on the continuity form, so it is **derived** in
  :func:`_selfcheck` (pin (b)) and never written down -- the number that used to stand here
  was wrong.
* baselines -> :func:`importlib.util.find_spec` on the module each baseline is registered to
  live in.  The module path is therefore a contract with whoever implements it.

A cell that is not implemented is **not** dropped from the enumeration.  §8.7 and the
PREREGISTRATION amendment rule both require a missing cell to be visible as *not run* rather
than absent.

Pre-registration status of the level sets below
==============================================

the preregistration record §5 registers the physics and MIC axes as final, and registers the data
loss axis as *"the exact enumerated level set is fixed by a dated amendment below **before**
the first comparison run in that family"*.  **That amendment has not been written.**
:data:`DATA_LOSSES` here is the literal six-item list of PREREGISTRATION §5 ("transition-density
pseudo-likelihood, signature-kernel scoring rule, MMD, Sinkhorn on marginals, latent-SDE ELBO,
SDE-GAN"), transcribed rather than chosen, so that transcribing it is not a smuggled decision.
Two consequences a reader must not have to discover for themselves:

1. ``pathwise_mse`` is **absent** from the grid: §4 F1 rules it inadmissible except under
   declared CRN.  It was for a while the only implemented data loss, and the implemented
   fraction of the grid was then exactly zero; ``em_nll`` landed on 2026-07-28 and it is no
   longer.  **No count of implemented cells is written down anywhere in this module**, in this
   docstring or in :func:`_selfcheck`: it moves whenever a loss or an anchor lands in the
   trainer, and a transcribed number goes stale the same day.  Run
   ``python -m mpinde.experiments.grid`` to print the measured one from :func:`coverage`.
2. ``elbo`` and ``gan`` name *architectures* (latent SDE, SDE-GAN) as much as objectives, and
   they also appear as baselines B6 and B7.  A grid cell trains the MPINeuralSDE architecture
   under that objective; the baseline trains the published architecture.  They are different
   runs with different config hashes and are enumerated separately.

Both points, and the ``weighting="gradnorm"`` choice recorded in :func:`Cell.config`, are
pre-registration items: they must appear in a dated amendment of the preregistration record before
the first comparison run, not after seeing a result.
"""

from __future__ import annotations

import importlib
import importlib.util
from dataclasses import dataclass, replace
from typing import Any

from mpinde.core.config import CoreConfig, EvalConfig, RunConfig, SDEConfig
from mpinde.core.protocols import BaseSystem, DiffusionHeadName, ICRegionName, NoiseType

__all__ = [
    "BASELINES",
    "DATA_LOSSES",
    "HEADLINE_DATA_LOSS",
    "MIC_LEVELS",
    "PHYSICS_ANCHORS",
    "SEEDS",
    "TESTBEDS",
    "Baseline",
    "Cell",
    "Impl",
    "Testbed",
    "build_system",
    "coverage",
    "enumerate_cells",
    "testbed",
]


# ---------------------------------------------------------------------------
# The registered axes (the preregistration record §5)
# ---------------------------------------------------------------------------

#: §4 F11 (i)-(v) as five *levels of one axis*: "none" is the absence of the anchor, and the
#: other four are the four anchor forms the specification names.  F11 (v) ("stationary-measure
#: matching") is the fifth *form* but the specification's own five-level list for the grid is
#: none/drift/drift+diffusion/Fokker-Planck/martingale, so that is what is registered here.
#: These are different methods with different blind spots and are deliberately not collapsed
#: into one on/off flag.
PHYSICS_ANCHORS: tuple[str, ...] = (
    "none",
    "drift",
    "drift_diffusion",
    "fokker_planck",
    "martingale",
)

MIC_LEVELS: tuple[bool, ...] = (False, True)

#: PREREGISTRATION §5, transcribed.  See the module docstring for what is *not* in it and why.
DATA_LOSSES: tuple[str, ...] = (
    "em_nll",  # transition-density pseudo-likelihood (Euler); F1's first named family
    "sig_kernel",  # signature-kernel scoring rule (Issa et al. 2023)
    "mmd",  # MMD on marginals
    "sinkhorn",  # entropic OT on marginals
    "elbo",  # latent-SDE ELBO
    "gan",  # SDE-GAN adversarial objective
)

#: The data loss the *decisive* cells are run at (see ``exp3_full`` for the ordering rule).
#: ``em_nll``, because it is the one F1 family that is a drop-in replacement for L_data with
#: no architectural change, it is ``SDEConfig``'s own default, and it is the objective the
#: closure claim will be stated at.  Registered here so the priority ordering is a committed
#: decision rather than a runtime argument.
HEADLINE_DATA_LOSS = "em_nll"

#: The §6 extrapolation arm: the closure quartet retrained on a restricted IC support.
#:
#: WHY IT IS AN ARM AND NOT A GRID AXIS.  It is not a fifth thing to sweep -- it is the *same*
#: closure comparison asked of a training distribution that has been narrowed so the question
#: has an answer.  Under the registered ``"full"`` support every run already sees both basins
#: (measured ``P(u > 0) = 0.4972`` on the shipped samplers), so "an IC in a basin no training
#: IC came from" names a region that does not exist and the ``cross_basin`` evaluation stratum
#: is empty by construction.  Restricting the support is what makes the word *extrapolation*
#: measurable, and it is a change to **training**, so these cells carry their own config hash
#: and are different experiments from their unrestricted twins -- which is the point: the arm
#: is run *beside* the full grid, never instead of it, or there is nothing to compare against.
#:
#: Tier 1 only, at :data:`HEADLINE_DATA_LOSS`, over the closure quartet -- 2 anchors x 2 MIC
#: levels x ``len(SEEDS)``.  Registered in ``PREREGISTRATION.md`` (amendment 2026-08-14 §B) and
#: ``DECISIONS.md`` D21.
EXTRAP_REGION: ICRegionName = "upper_basin"
EXTRAP_TESTBED = "double_well_2d"
EXTRAP_ANCHORS: tuple[str, ...] = ("none", "drift")

#: §8.4.  Five is the floor, not a target.
SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)

#: The physics anchors whose closure quartet runs first.  ``drift`` because B1-B4 (the
#: published method's own ablation arms) use it; ``drift_diffusion`` because it is the §3
#: novelty.  Running both quartets first costs 10 extra runs per testbed and removes any
#: dependence on guessing which one the paper's headline turns out to be.
CLOSURE_ANCHORS: tuple[str, ...] = ("none", "drift", "drift_diffusion")


# ---------------------------------------------------------------------------
# Testbeds (§5 Tiers 1-4)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Testbed:
    """One §5 tier: the ground-truth system plus the config fields it forces.

    Only fields the *geometry of the system* determines are carried here.  Everything else
    (epochs, lr, dt, dt_obs, t1, n_paths, architecture) is taken from
    :class:`~mpinde.core.config.CoreConfig` / :class:`~mpinde.core.config.SDEConfig`
    defaults and is therefore identical on all four testbeds -- which is what makes a
    per-testbed cost measurement transferable and a cross-testbed comparison exact by
    construction rather than by convention.

    Attributes:
        tier: §5 tier number.
        name: ``RunConfig.system``; also the greppable stem of the run directory.
        target: ``"module:ClassName"`` of the ground-truth system, resolved by
            :func:`build_system`.  A string, not the class, so a :class:`Cell` stays a
            plain frozen dataclass that pickles into a worker process without importing
            torch in the parent.
        state_dim: ``D``; all four registered tiers are 2-D.
        noise_type / diffusion_head: the *model's* diffusion parameterisation, matched to
            the truth's noise structure.  ``general`` truth (Tier 2's non-diagonal
            ``sigma(x)``, Tier 3's ``g gᵀ = S diag(h) Sᵀ``) needs a matrix head; a diagonal
            head there is §4 F8's "diagonal parameterisations quietly fail".
        noise_dim: ``M``, the driving Brownian channel count, for the ``"rectangular"`` head
            only; ``None`` on the three square heads, which are ``M = D``.  **Tier 3 is the
            reason this field exists.**  The CLE is driven by one Brownian motion per
            *reaction*, and the Brusselator is ``D = 2, R = 4``, so a square head cannot be
            paired with it: ``sde.train`` rejects ``net.noise_dim != system.noise_dim``
            outright, because model and reference share one Brownian path under CRN (§4 F6)
            and a mismatched channel count is a different process, not a reshape.  Measured
            2026-07-29, before this landed: **all 30 Tier-3 grid cells raised ``1 != 4`` at
            every physics anchor** while :meth:`Cell.impl` called them IMPLEMENTED.
            Transcribed here rather than read from the system at config time so that the
            config hash describes the head that was trained (§8.1) -- and pinned against
            ``build_system(tb).noise_dim`` in :func:`_selfcheck`, so the transcription cannot
            drift from the system it transcribes.
        ic_low / ic_high: the IC box.  Chosen from the system's own fixed points -- Tier 1
            wells at ``(±¼, ±¼)``, Tier 2 wells at ``x₁ = ±1``, Tier 4 limit-cycle amplitude
            ≈ 2, Tier 3 box measured for §4 F12 viability (see the Testbed entry) -- and
            then **measured for §4 F12 viability**, which is not the same thing and which
            cut the Tier-1 box by half.

            Measured 2026-07-27 on this machine, integrating each *true* system with the
            trainer's own settings (``euler``, ``dt = 0.01``, ``t ∈ [0, 10]``) from an 11x11
            lattice of ICs, over five independent Brownian realisations:

            =========================  =========================================
            Tier 1 half-width          reference paths finite
            =========================  =========================================
            2.00, 1.50                 0 / 5   -- the reference itself explodes
            1.25                       5 / 5
            1.00, 0.75                 5 / 5
            =========================  =========================================

            Tiers 2, 3 and 4 are finite over their full registered boxes.  Tier 1's drift
            carries ``-16(x1+x2)^3``, so an explicit Euler step at ``dt = 0.01`` is unstable
            once ``|x1+x2|`` is large, and at half-width 2 the *ground truth* diverges before
            any model is involved.  The registered box is **±1.0**: one notch inside the
            measured boundary, still containing both wells (±¼) and the saddle at the origin
            with 4x margin.  §4 F12 -- a testbed that explodes scores every method on
            garbage, and it would have done so silently in the ``L_data`` target.
            Re-measure if ``dt``, ``t1`` or ``sigma`` changes; the ``dt`` sweep of
            PREREGISTRATION §6 changes exactly the quantity this bound depends on.
        signed_log_ics: whether the MIC sampler's log-uniform half draws signed magnitudes.
            False only for Tier 3, whose state is a molecule count and cannot be negative.
        priority: tie-break among testbeds, low first.  Tier 1 is the §5 primary testbed;
            Tier 3 is "required if the drift-diffusion coupling head is a headline claim",
            which it is (§3), so it outranks the two "strengthens the paper" tiers.
    """

    tier: int
    name: str
    target: str
    state_dim: int
    noise_type: NoiseType
    diffusion_head: DiffusionHeadName
    ic_low: tuple[float, ...]
    ic_high: tuple[float, ...]
    signed_log_ics: bool
    priority: int
    noise_dim: int | None = None


TESTBEDS: tuple[Testbed, ...] = (
    Testbed(
        tier=1,
        name="double_well_2d",
        target="mpinde.systems.sde.double_well_2d:DoubleWell2D",
        state_dim=2,
        noise_type="diagonal",
        diffusion_head="diagonal",
        ic_low=(-1.0, -1.0),  # §4 F12: measured; ±1.5 diverges the reference. See Testbed.
        ic_high=(1.0, 1.0),
        signed_log_ics=True,
        priority=0,
    ),
    # Tier 3's Chemical-Langevin preset is the **Brusselator**, not Schlögl.  The §5
    # registers the tier as "Schlögl (bistable) or Brusselator (noise-induced oscillation)"
    # and leaves the choice open; it is taken here, and the measurement that takes it is in
    # the preregistration record (2026-07-29, "Tier 3's Chemical-Langevin preset").
    #
    # Why: the §3 coupling anchor is the reason this tier exists, and at Schlögl's `D = 1` the
    # covariance is a *scalar*, so the propensity cone has no shape to constrain and the whole
    # residual degenerates to one slack inequality.  Measured with this repo's own
    # `cle_residual` in float64 over a 225-point lattice of each box, true drift held fixed,
    # as the relative residual `sqrt(rho^2) / ||Omega C||_F`: perturbing C to isotropic at
    # equal trace fires on 100% of Brusselator points (median 0.443) and **cannot even be
    # posed** on Schlögl; halving C fires on 59% of Brusselator points against 0% of Schlögl's.
    # Schlögl is kept as the registered `D = 1` negative control (tests/test_physics_anchors.py)
    # -- it is reported, not deleted.
    Testbed(
        tier=3,
        name="brusselator_cle",
        target="mpinde.systems.sde.chemical_langevin:Brusselator",
        state_dim=2,
        noise_type="general",
        diffusion_head="rectangular",
        noise_dim=4,  # R, the Brusselator's four reaction channels; pinned in _selfcheck
        # §4 F12, measured under the trainer's own settings (euler, dt=0.01, t∈[0,10], 11x11
        # IC lattice x 5 Brownian realisations of the *true* system): 5/5 finite, negative
        # path mass exactly 0.00e+00, 0% of ICs going negative, min 0.0912, max 7.446.  The
        # box Schlögl had registered fails the same protocol -- 15-21% of its ICs go negative.
        ic_low=(0.1, 0.1),
        ic_high=(4.0, 4.0),
        signed_log_ics=False,
        priority=1,
    ),
    Testbed(
        tier=2,
        name="double_well_multiplicative",
        target="mpinde.systems.sde.double_well_multiplicative:DoubleWellMultiplicative",
        state_dim=2,
        noise_type="general",
        diffusion_head="cholesky",
        ic_low=(-2.0, -2.0),
        ic_high=(2.0, 2.0),
        signed_log_ics=True,
        priority=2,
    ),
    Testbed(
        tier=4,
        name="stochastic_van_der_pol",
        target="mpinde.systems.sde.stochastic_van_der_pol:StochasticVanDerPol",
        state_dim=2,
        noise_type="diagonal",
        diffusion_head="diagonal",
        ic_low=(-3.0, -3.0),
        ic_high=(3.0, 3.0),
        signed_log_ics=True,
        priority=3,
    ),
)


def testbed(name: str) -> Testbed:
    """Look one up by :attr:`Testbed.name`."""
    for tb in TESTBEDS:
        if tb.name == name:
            return tb
    raise KeyError(f"unknown testbed {name!r}; known: {[t.name for t in TESTBEDS]}")


def build_system(tb: Testbed) -> BaseSystem:
    """Instantiate the ground-truth system at its **published default parameters**.

    No parameter is overridden here.  Every constant of every testbed (``DoubleWell2D``'s
    ``sigma = 0.5``, the Brusselator's rate constants and ``Ω``, Van der Pol's ``μ = 1``) lives in
    the system class next to the derivation that verifies it; re-specifying one here would
    create a second place for it to be wrong.  A noise-amplitude sweep (PREREGISTRATION §6)
    varies ``sigma`` deliberately and is a separate experiment, not this grid.
    """
    module_name, _, class_name = tb.target.partition(":")
    cls = getattr(importlib.import_module(module_name), class_name)
    system: BaseSystem = cls()
    return system


# ---------------------------------------------------------------------------
# Baselines (the preregistration record §4, §6)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Baseline:
    """One registered baseline.

    Attributes:
        tag: ``B1``..``B10``, the PREREGISTRATION §4 identifier.
        name: ledger ``method`` string.
        role: why it is in the table (floor / ablation arm / proposed / ceiling / ...).
        module: the module that must exist for this baseline to be runnable.  For B1-B4 it
            is ``mpinde.sde.train`` (they are the trainer's own methods); for the rest it is
            the ``baselines/`` module §7 assigns it, and the path is a **contract** with
            whoever implements it -- change it here and the coverage report changes with it.
        grid_equivalent: ``(physics, mic)`` when this baseline *is* a grid cell at
            :data:`HEADLINE_DATA_LOSS`, else ``None``.  B1-B4 are exactly the physics x MIC
            quartet at the drift anchor, so enumerating them separately would double-count
            20 runs; the runner de-duplicates on config hash and reports the row twice.
        ceiling: never counted as a competitor (§9 "oracle confusion").  A ceiling that
            loses to the method is evidence of a bug, not a win.
    """

    tag: str
    name: str
    role: str
    module: str
    grid_equivalent: tuple[str, bool] | None = None
    ceiling: bool = False


BASELINES: tuple[Baseline, ...] = (
    Baseline("B1", "NeuralSDE", "floor", "mpinde.sde.train", ("none", False)),
    Baseline(
        "B2", "NeuralSDE+phys", "ablation arm (closure)", "mpinde.sde.train", ("drift", False)
    ),
    Baseline("B3", "NeuralSDE+MIC", "ablation arm (closure)", "mpinde.sde.train", ("none", True)),
    Baseline("B4", "MPINeuralSDE", "proposed method", "mpinde.sde.train", ("drift", True)),
    Baseline("B5", "SPINODE", "nearest related work", "mpinde.baselines.spinode"),
    Baseline("B6", "LatentSDE", "required", "mpinde.baselines.latent_sde"),
    Baseline("B7", "SDE-GAN", "required (or documented omission)", "mpinde.baselines.sde_gan"),
    Baseline("B8", "SigKernelSDE", "required", "mpinde.baselines.sig_kernel_sde"),
    Baseline(
        "B9",
        "MPINeuralODE-on-SDE-data",
        "most important possible negative result",
        "mpinde.baselines.ode_on_sde",
    ),
    Baseline(
        "B10",
        "StructuredSDEOracle",
        "CEILING for reference, never a defeated competitor (§9)",
        "mpinde.baselines.structured_oracle",
        ceiling=True,
    ),
)

#: Extra dependency a baseline needs beyond its own module.  Checked separately so the
#: coverage report can distinguish "nobody wrote it" from "written, but ``pip install``
#: missing" -- two different blockers with two different fixes.
_EXTRA_REQUIREMENTS: dict[str, tuple[str, ...]] = {
    "B8": ("sigkernel",),
}


# ---------------------------------------------------------------------------
# Implementation status
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Impl:
    """Whether a cell can be run **today**, and if not, exactly what is missing.

    ``reasons`` is a tuple because a single cell can be blocked by several things at once
    (e.g. an unimplemented data loss *and* an unimplemented continuity form); reporting only
    the first would understate the work and let a coverage number drift upward while nothing
    became runnable.
    """

    implemented: bool
    reasons: tuple[str, ...] = ()

    @property
    def label(self) -> str:
        return "IMPLEMENTED" if self.implemented else "NOT YET IMPLEMENTED"


def _trainer_accepts(field_name: str, value: str) -> str:
    """``""`` if ``sde.train`` implements ``cfg.sde.<field_name> = value``, else why not.

    Asks the trainer, by calling the very function it uses to reject an unimplemented
    setting.  A second list in this module would be a second source of truth about what
    exists, and the failure mode of a stale copy here is precisely the one §9 calls baseline
    sandbagging: a cell reported as run, scoring whatever a substituted objective scores.
    """
    from mpinde.sde.train import _check_implemented

    try:
        _check_implemented(field_name, value)
    except NotImplementedError as exc:
        return str(exc).split(". v0")[0]
    except KeyError:  # not a field the trainer knows at all
        return f"cfg.sde.{field_name} is not a field sde.train validates"
    return ""


def _module_exists(dotted: str) -> bool:
    try:
        return importlib.util.find_spec(dotted) is not None
    except (ImportError, ValueError):
        return False


# ---------------------------------------------------------------------------
# A cell
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Cell:
    """One enumerated run: a point of the grid, or a baseline, at one seed.

    Frozen and picklable with no torch objects inside, so a cell crosses a
    ``ProcessPoolExecutor`` boundary unchanged and the worker rebuilds the system itself.
    """

    kind: str  # "grid" | "baseline"
    testbed: str
    seed: int
    physics: str
    mic: bool
    data_loss: str
    baseline: str = ""  # Baseline.tag, "" for grid cells
    ic_region: ICRegionName = "full"
    # The §6 extrapolation arm.  ``"full"`` is the registered default and every pre-2026-08-14
    # call site keeps it, so no existing cell's label or config hash moves.  A non-default
    # value restricts the TRAINING IC support (`core.ic_samplers.IC_REGIONS`), which is what
    # makes the evaluation's `cross_basin` stratum non-empty -- with a box symmetric about the
    # separatrix, every unrestricted run already sees both basins (measured P(u>0) = 0.4972),
    # so cross-basin extrapolation cannot be measured without an arm that holds one out.

    # -- identity ----------------------------------------------------------

    @property
    def label(self) -> str:
        """Human-readable name; also ``RunConfig.name``, so run dirs are greppable."""
        if self.kind == "baseline":
            return f"{self.testbed}.{self.baseline}"
        mic = "MIC" if self.mic else "noMIC"
        stem = f"{self.testbed}.{self.physics}.{mic}.{self.data_loss}"
        return stem if self.ic_region == "full" else f"{stem}.{self.ic_region}"

    @property
    def method(self) -> str:
        """The ``sde.train`` method string this cell corresponds to.

        The two boolean flags of the published method (§2) are recovered from the two grid
        axes: an anchor other than ``none`` turns ``L_phys`` on, ``mic`` turns the shooting
        curriculum on.  Baselines B5-B10 are not ``sde.train`` methods and return their own
        name, which is what lands in the ledger's ``method`` column.
        """
        if self.kind == "baseline" and self.baseline not in ("B1", "B2", "B3", "B4"):
            return _baseline(self.baseline).name
        phys = self.physics != "none"
        if phys and self.mic:
            return "MPINeuralSDE"
        if phys:
            return "NeuralSDE+phys"
        if self.mic:
            return "NeuralSDE+MIC"
        return "NeuralSDE"

    # -- config ------------------------------------------------------------

    def config(self) -> RunConfig:
        r"""The frozen :class:`~mpinde.core.config.RunConfig` this cell runs under.

        Everything not forced by the cell or the testbed is left at its dataclass default,
        so a diff between two cells' ``config.json`` shows exactly the axes that differ.
        The four deliberate departures from the defaults, each traceable to the specification:

        * ``out_wrapper="softclamp"`` -- §4 F9.  A saturating ``clamp`` has exactly zero
          gradient at the boundary, and stochastic excursions reach the boundary far more
          often than deterministic orbits, so the guard that was provably inert in the ODE
          setting is an active training killer here.
        * ``weighting="gradnorm"`` -- §4 F7.  The data-loss axis puts a log-likelihood, a
          kernel score, an MMD and an OT cost in the same table; a **fixed** ``λ_phys``
          cannot be dimensionally meaningful across all six, so the physics-anchor
          comparison would be confounded by units alone.  Gradient-norm balancing is one of
          the three remedies F7 names, and ``Weighting.effective()`` is logged every epoch,
          so what gets reported is the measured weight, not a config field.  **This is a
          pre-registration item** (see module docstring).
        * ``ic_sampler="mic"`` on MIC cells -- the sampler object itself is built by the
          runner (``core.ic_samplers`` exposes no name→object factory by design); this field
          records *which* curriculum the run used.
        * ``lambda_phys=0`` on ``physics="none"`` cells -- the term is absent from the
          objective anyway (``sde.train`` builds the weighting over active terms only), so
          this changes nothing that runs; it makes ``config.json`` unambiguous to a reader
          who did not also open ``train.py`` to learn that ``physics_anchor`` is inert when
          the method carries no physics term.

        ``physics_anchor`` is still written as ``"drift"`` on a ``physics="none"`` cell,
        because ``sde.train`` validates that field unconditionally and rejects ``"none"``.
        With ``lambda_phys=0`` and a method that carries no ``phys`` term, it is inert.

        **B1-B4 return their grid twin's config byte for byte**, including ``name`` and
        ``notes``, so the two enumerated cells share a config hash and the runner trains
        them once.  The alternative -- a distinguishing ``name`` -- would make the hash
        differ and quietly buy 80 duplicate trainings of an identical configuration across
        the four testbeds.  Nothing is lost: ``Baseline.name`` for B1-B4 is exactly the
        ``method`` string the twin already records in the ledger.
        """
        base = _baseline(self.baseline) if self.kind == "baseline" else None
        if base is not None and base.grid_equivalent is not None:
            physics, mic = base.grid_equivalent
            return Cell("grid", self.testbed, self.seed, physics, mic, self.data_loss,
                        ic_region=self.ic_region).config()
        tb = testbed(self.testbed)
        core = CoreConfig(
            seed=self.seed,
            state_dim=tb.state_dim,
            out_wrapper="softclamp",
            mic=self.mic,
            ic_sampler="mic" if self.mic else "uniform",
            ic_low=tb.ic_low,
            ic_high=tb.ic_high,
            ic_region=self.ic_region,
        )
        sde = SDEConfig(
            noise_type=tb.noise_type,
            diffusion_head=tb.diffusion_head,
            g_noise_dim=tb.noise_dim,
            data_loss=self.data_loss,
            continuity_loss="lna",  # §4 F2: pointwise segment-end matching biases g_φ → 0
            physics_anchor="drift" if self.physics == "none" else self.physics,
            weighting="gradnorm",
            lambda_phys=0.0 if self.physics == "none" else SDEConfig().lambda_phys,
        )
        return RunConfig(
            name=self.label,
            method=self.method,
            system=self.testbed,
            notes=f"exp3 {self.kind} cell; tier {tb.tier}",
            core=core,
            sde=sde,
            eval=replace(EvalConfig(), seeds=SEEDS),
        )

    # -- status ------------------------------------------------------------

    def impl(self) -> Impl:
        """Can this cell be run today?  Derived, never hand-maintained -- see module docs."""
        if self.kind == "baseline":
            base = _baseline(self.baseline)
            if base.grid_equivalent is None:
                reasons = []
                if not _module_exists(base.module):
                    reasons.append(f"{base.tag} needs {base.module}, which does not exist")
                for dep in _EXTRA_REQUIREMENTS.get(base.tag, ()):
                    if not _module_exists(dep):
                        reasons.append(f"{base.tag} needs the {dep!r} package, not installed")
                return Impl(not reasons, tuple(reasons))
        reasons = []
        for field_name, value, active in (
            ("data_loss", self.data_loss, True),
            ("physics_anchor", self.physics, self.physics != "none"),
            ("continuity_loss", "lna", self.mic),
        ):
            if not active:
                continue
            why = _trainer_accepts(field_name, value)
            if why:
                reasons.append(why)
        # A level being implemented is not the same as this *system* admitting it.  The F11
        # (ii) coupling is chosen from the structure of the ground truth (a reaction network
        # gets the CLE cone, a constant-`g` system gets FDT, anything else is refused), so
        # `physics_anchor="drift_diffusion"` is a property of the (level, testbed) pair and
        # the three checks above cannot see it.  See `sde.train.coupling_refusal` for the
        # measured table: two of the four tiers refuse, and both refusals are correct.
        if self.physics == "drift_diffusion":
            from mpinde.sde.train import coupling_refusal

            why = coupling_refusal(build_system(testbed(self.testbed)))
            if why:
                reasons.append(why)
        return Impl(not reasons, tuple(reasons))


def _baseline(tag: str) -> Baseline:
    for base in BASELINES:
        if base.tag == tag:
            return base
    raise KeyError(f"unknown baseline {tag!r}")


# ---------------------------------------------------------------------------
# Enumeration
# ---------------------------------------------------------------------------


def enumerate_cells(
    testbeds: tuple[Testbed, ...] = TESTBEDS,
    seeds: tuple[int, ...] = SEEDS,
) -> list[Cell]:
    """Every cell of the pre-registered grid, on every testbed, at every seed.

    Order here is enumeration order (testbed, then grid, then baselines); the *execution*
    order is a separate, deliberate decision and lives in
    :func:`mpinde.experiments.exp3_full.plan`.

    Args:
        testbeds: which §5 tiers to enumerate.  Defaults to all four.
        seeds: §8.4 requires ≥ 5 for anything reported.  A shorter tuple is legal here
            (a pilot is not a reported result) and the runner labels it as such.
    """
    cells: list[Cell] = []
    for tb in testbeds:
        for physics in PHYSICS_ANCHORS:
            for mic in MIC_LEVELS:
                for data_loss in DATA_LOSSES:
                    cells += [
                        Cell("grid", tb.name, seed, physics, mic, data_loss) for seed in seeds
                    ]
        for base in BASELINES:
            physics, mic = base.grid_equivalent or ("none", False)
            cells += [
                Cell("baseline", tb.name, seed, physics, mic, HEADLINE_DATA_LOSS, base.tag)
                for seed in seeds
            ]
        # The extrapolation arm, Tier 1 only.  Appended per testbed so enumeration stays
        # testbed-major, and guarded on the name so the arm does not silently appear on a
        # tier whose geometry `IC_REGIONS` was never derived for (`upper_basin`'s half-space
        # is Tier 1's separatrix and is wrong at `circulation != 0`).
        if tb.name == EXTRAP_TESTBED:
            cells += [
                Cell("grid", tb.name, seed, physics, mic, HEADLINE_DATA_LOSS,
                     ic_region=EXTRAP_REGION)
                for physics in EXTRAP_ANCHORS
                for mic in MIC_LEVELS
                for seed in seeds
            ]
    return cells


def coverage(cells: list[Cell]) -> dict[str, Any]:
    """Summarise what is runnable today, and count distinct configs, not enumerated rows.

    ``n_distinct`` is the number that costs money: two enumerated cells with the same config
    hash (a baseline and its grid twin -- see :attr:`Baseline.grid_equivalent`) are one
    training run reported under two names.  ``n_cells`` is the number the paper's grid table
    has rows for.  Reporting only one of the two is how a grid quietly shrinks.
    """
    hashes: dict[str, str] = {}
    blocked: dict[str, int] = {}
    n_impl = 0
    for cell in cells:
        status = cell.impl()
        n_impl += status.implemented
        for reason in status.reasons:
            blocked[reason] = blocked.get(reason, 0) + 1
        hashes.setdefault(cell.config().config_hash(), cell.label)
    return {
        "n_cells": len(cells),
        "n_distinct": len(hashes),
        "n_duplicated": len(cells) - len(hashes),
        "n_implemented": n_impl,
        "n_not_implemented": len(cells) - n_impl,
        "blocked_by": dict(sorted(blocked.items(), key=lambda kv: -kv[1])),
    }


# ---------------------------------------------------------------------------
# Runnable check (`python -m mpinde.experiments.grid`)
# ---------------------------------------------------------------------------


def _selfcheck() -> None:
    """Assert the enumeration is the registered one and that the status flag is live."""
    cells = enumerate_cells()
    grid = [c for c in cells if c.kind == "grid"]
    base = [c for c in cells if c.kind == "baseline"]

    # The extrapolation arm (2026-08-14) is `kind="grid"` but is NOT part of the swept grid:
    # it is the closure quartet re-asked of a restricted training support, so it is counted
    # separately here and every pin below stays a pin on the registered sweep.
    extrap = [c for c in grid if c.ic_region != "full"]
    grid = [c for c in grid if c.ic_region == "full"]

    expected_grid = len(PHYSICS_ANCHORS) * len(MIC_LEVELS) * len(DATA_LOSSES) * len(SEEDS)
    assert expected_grid == 300, expected_grid
    assert len(grid) == expected_grid * len(TESTBEDS) == 1200, len(grid)
    assert len(base) == len(BASELINES) * len(SEEDS) * len(TESTBEDS) == 200, len(base)
    # Tier 1 only, closure quartet, headline data loss: 2 anchors x 2 MIC x 5 seeds.
    assert len(extrap) == len(EXTRAP_ANCHORS) * len(MIC_LEVELS) * len(SEEDS) == 20, len(extrap)
    assert {c.testbed for c in extrap} == {EXTRAP_TESTBED}, {c.testbed for c in extrap}
    assert {c.ic_region for c in extrap} == {EXTRAP_REGION}
    # Non-vacuity, and the whole reason the arm exists: a restricted cell must NOT collide
    # with its unrestricted twin, or the two would be one training run and there would be
    # nothing to compare. Restricting training changes the run, so it must change the hash.
    twin = Cell("grid", EXTRAP_TESTBED, 0, "drift", True, HEADLINE_DATA_LOSS)
    arm = replace(twin, ic_region=EXTRAP_REGION)
    assert arm.config().config_hash() != twin.config().config_hash()
    assert arm.label.endswith(EXTRAP_REGION) and not twin.label.endswith(EXTRAP_REGION)

    cov = coverage(cells)
    # B1-B4 are grid cells at the headline data loss: 4 baselines x 5 seeds x 4 testbeds
    # share a config hash with their twin and are trained once.
    assert cov["n_cells"] == 1400 + len(extrap) == 1420, cov
    assert cov["n_duplicated"] == 80, cov
    assert cov["n_distinct"] == 1320 + len(extrap) == 1340, cov
    # `n_implemented` is the number this module PRINTS and `exp3_full.dry_run_report` renders
    # as "implemented today", and it was the one number below reached by a separate
    # accumulator inside `coverage`.  Measured 2026-07-29 in a shadowed copy: two one-line
    # mutations of that accumulator (`n_impl += status.implemented or cell.kind ==
    # 'baseline'`) report 320 with every pin below still green, because each of them is
    # anchored on `Cell.impl()` and none of them reads `cov`.  Tying the report to the flag
    # costs one line and is what makes pins (b)/(c2)/(e) constrain the printed number too.
    assert cov["n_implemented"] == sum(c.impl().implemented for c in cells), cov
    assert cov["n_not_implemented"] == len(cells) - cov["n_implemented"], cov
    # Asserted, not commented, so a silent change to any axis cannot leave the budget
    # arithmetic in the module docstring unchallenged.

    # The status flag must be *derived*.  This replaces `assert all(not implemented)`, which
    # was a statement about the *world* ("nothing is runnable") and which two CORRECT changes
    # falsified: `em_nll` + `lna` landing on 2026-07-28 and `drift_diffusion` on 2026-07-29.
    # It is deliberately NOT replaced by a count of implemented cells re-derived from
    # `Cell.impl()` -- that is an identity, it moves with the registry and therefore cannot
    # see the registry move wrongly.  Each pin below is anchored on something `impl()` does
    # not read.

    # (a) The enumerated level sets are still the transcribed PREREGISTRATION §5 ones.
    #     Deleting an unimplemented level raises the implemented *fraction* without a line of
    #     trainer code being written -- §9 baseline sandbagging arrived at by subtraction, and
    #     invisible to any check phrased as a ratio or a count.
    assert DATA_LOSSES == ("em_nll", "sig_kernel", "mmd", "sinkhorn", "elbo", "gan"), DATA_LOSSES
    assert PHYSICS_ANCHORS == (
        "none", "drift", "drift_diffusion", "fokker_planck", "martingale",
    ), PHYSICS_ANCHORS
    assert HEADLINE_DATA_LOSS in DATA_LOSSES, HEADLINE_DATA_LOSS

    # (b) The implemented count of the grid, reproduced from `sde.train._IMPLEMENTED` -- the
    #     *data* one level below `_check_implemented`, which is the function `_trainer_accepts`
    #     calls.  So the two sides share no code path: an `impl()` hardcoded to True, a
    #     `_trainer_accepts` that swallows the NotImplementedError, or a `Cell.config()` that
    #     stops asking for `lna` moves one side and not the other.  Nothing here is a literal:
    #     when a level lands both sides move together, which is exactly what the deleted
    #     literal could not do.
    #
    #     The product is taken **per testbed**, not once: `physics_anchor="drift_diffusion"`
    #     is admissible or not according to the structure of each tier's ground truth (see
    #     `Cell.impl` and `sde.train.coupling_refusal`), so a single global product would be
    #     a claim that the anchor axis is separable from the testbed axis -- which is exactly
    #     the false claim that let 20 refusing cells report IMPLEMENTED.  `coupling_refusal`
    #     is the trainer's own function, so this side still shares no code path with the
    #     level registry it is checking.
    from mpinde.sde.train import _IMPLEMENTED, coupling_refusal

    mic_probe = Cell("grid", TESTBEDS[0].name, 0, "none", True, HEADLINE_DATA_LOSS)
    assert mic_probe.config().sde.continuity_loss == "lna", mic_probe.config().sde.continuity_loss
    ok_loss = [d for d in DATA_LOSSES if d in _IMPLEMENTED["data_loss"]]
    ok_phys = [p for p in PHYSICS_ANCHORS if p == "none" or p in _IMPLEMENTED["physics_anchor"]]
    ok_mic = MIC_LEVELS if "lna" in _IMPLEMENTED["continuity_loss"] else (False,)
    couples = [tb for tb in TESTBEDS if not coupling_refusal(build_system(tb))]
    assert 0 < len(couples) < len(TESTBEDS), [tb.name for tb in couples]  # both branches live
    per_tb = {
        tb.name: len(ok_loss) * len(ok_mic) * len(SEEDS) * sum(
            p == "none" or p != "drift_diffusion" or tb in couples for p in ok_phys
        )
        for tb in TESTBEDS
    }
    expect = sum(per_tb.values())
    assert 0 < expect < len(grid), (expect, len(grid))  # both branches of the flag are live
    assert sum(c.impl().implemented for c in grid) == expect, (
        f"{sum(c.impl().implemented for c in grid)} grid cells report IMPLEMENTED; "
        f"sde.train._IMPLEMENTED supports {ok_loss} x {ok_phys} x mic {list(ok_mic)}, and "
        f"drift_diffusion is admissible only on {[tb.name for tb in couples]} -> {per_tb} "
        f"= {expect}"
    )

    # (c) B1-B4 must be classified exactly as the twin whose config they return byte for byte.
    #     `coverage`'s de-duplication and `exp3_full.plan`'s work list are only sound if the
    #     two rows agree; a baseline branch that answered on its own would queue a training
    #     the twin refuses, or refuse one the twin queues.  One-sided on its own -- see (c2)
    #     for the half it cannot see and (e) for the half neither of them can.
    for b in BASELINES:
        if b.grid_equivalent is None:
            continue
        physics, mic = b.grid_equivalent
        twin = Cell("grid", TESTBEDS[0].name, 0, physics, mic, HEADLINE_DATA_LOSS)
        as_base = Cell("baseline", TESTBEDS[0].name, 0, physics, mic, HEADLINE_DATA_LOSS, b.tag)
        assert as_base.impl() == twin.impl(), (b.tag, as_base.impl(), twin.impl())

    # (c2) A baseline with no module must be REFUSED, and the refusal must name the module.
    #      This side is `importlib.util.find_spec` and shares no code path with
    #      `_check_implemented`, so it holds whatever the trainer's registry says.
    #      Measured 2026-07-29 in a PYTHONPATH-shadowed copy of src/: a baseline branch
    #      short-circuited to `Impl(True, ())` -- which (c) alone does NOT catch, because all
    #      four B1-B4 twins are implemented today, so the wrong branch returns the right
    #      answer for them -- reports the six unwritten baselines (B5-B10: 6 x 5 seeds x 4
    #      testbeds = 120 cells) as runnable, and `coverage` went 200 -> 320 implemented with
    #      `_selfcheck` still exiting 0.  That is §9 baseline sandbagging in the coverage
    #      report itself.  It fails here.
    unwritten = [b for b in BASELINES
                 if b.grid_equivalent is None and not _module_exists(b.module)]
    assert unwritten, "every registered baseline has a module now; this pin is spent, drop it"
    for b in unwritten:
        status = Cell("baseline", TESTBEDS[0].name, 0, "none", False, HEADLINE_DATA_LOSS,
                      b.tag).impl()
        assert not status.implemented, f"{b.tag} has no {b.module} but reports IMPLEMENTED"
        assert any(b.module in r for r in status.reasons), (b.tag, status.reasons)

    # (e) COUNTERFACTUAL -- both branches of the flag, made observable TODAY.  Every pin
    #     above reads the registry as it stands, so a level `impl()` has stopped asking about
    #     is invisible for as long as that level happens to be implemented.  Measured
    #     2026-07-29 in a PYTHONPATH-shadowed copy of src/: deleting the continuity check
    #     from `impl()` (`("continuity_loss", "lna", self.mic)` -> `..., False)`) left BOTH
    #     `python -m mpinde.experiments.grid` and `python -m mpinde.experiments.exp3_full`
    #     green, because `lna` landed on 2026-07-28 -- and it silently queues every MIC cell
    #     the day a continuity form is renamed or retracted.  So the trainer's registry is
    #     emptied one field at a time and the flag is required to move with it.  Nothing here
    #     depends on which levels are implemented, which is what makes it survive the next
    #     one landing.
    import mpinde.sde.train as _train

    tb0 = TESTBEDS[0].name
    real = _train._IMPLEMENTED
    try:
        _train._IMPLEMENTED = {**real, "continuity_loss": ()}
        assert not Cell("grid", tb0, 0, "none", True, HEADLINE_DATA_LOSS).impl().implemented, (
            "MIC cells stayed IMPLEMENTED with no continuity form registered at all"
        )
        # ...and only the MIC half moves: a counterfactual that blocks everything proves
        # nothing about which axis `impl()` read.
        assert Cell("grid", tb0, 0, "none", False, HEADLINE_DATA_LOSS).impl().implemented
        _train._IMPLEMENTED = {**real, "data_loss": ()}
        for b in BASELINES:
            if b.grid_equivalent is None:
                continue
            physics, mic = b.grid_equivalent
            assert not Cell("baseline", tb0, 0, physics, mic, HEADLINE_DATA_LOSS,
                            b.tag).impl().implemented, (
                f"{b.tag} stayed IMPLEMENTED while its grid twin's data loss was unregistered"
            )
    finally:
        _train._IMPLEMENTED = real

    # (d) The refusal still names what is missing.  (b) fails if `_trainer_accepts` goes
    #     permissive; this fails if it goes silent -- a blocked cell whose `reasons` do not
    #     name the field and the value is a coverage report nobody can act on.
    for field, blocked_cell in (
        ("data_loss", Cell("grid", TESTBEDS[0].name, 0, "drift", False, "gan")),
        ("physics_anchor", Cell("grid", TESTBEDS[0].name, 0, "martingale", False, "em_nll")),
    ):
        status = blocked_cell.impl()
        value = blocked_cell.data_loss if field == "data_loss" else blocked_cell.physics
        assert not status.implemented, (field, value)
        assert any(field in r and value in r for r in status.reasons), status.reasons

    probe = Cell("grid", "double_well_2d", 0, "drift", False, "pathwise_mse")
    assert probe.impl().implemented, probe.impl().reasons

    # Every enumerated cell must produce a valid, constructible config.
    for cell in (cells[0], cells[-1], probe):
        cfg = cell.config()
        assert cfg.config_hash() == RunConfig.from_dict(cfg.to_dict()).config_hash()

    # Testbed geometry: every IC box must have one bound per state component, and every
    # transcribed shape must equal the shape of the system it transcribes.  `state_dim`,
    # `noise_dim` and `noise_type` are copies of facts that live in the system class, and a
    # copy that nothing compares is a copy that is eventually wrong: a stale `noise_dim`
    # buys `sde.train`'s `net.noise_dim != system.noise_dim` refusal on the first epoch of
    # every cell of that tier -- which is precisely how Tier 3 was dark for weeks while
    # `Cell.impl()` reported it runnable.
    for tb in TESTBEDS:
        assert len(tb.ic_low) == len(tb.ic_high) == tb.state_dim, tb
        system = build_system(tb)
        assert system.state_dim == tb.state_dim, (tb.name, system.state_dim, tb.state_dim)
        assert system.noise_dim == (tb.noise_dim or tb.state_dim), (
            f"{tb.name}: Testbed says M = {tb.noise_dim or tb.state_dim} but "
            f"{type(system).__name__}.noise_dim = {system.noise_dim}"
        )
        # ...and the model the cell builds must actually reach that M.  Asserted through
        # `MPINeuralSDE.from_config` rather than on the config field, because the field is
        # only worth anything if `from_config` forwards it -- which it did not until
        # 2026-07-29, and the symptom of that was identical to the symptom of a stale field.
        from mpinde.sde.model import MPINeuralSDE

        net = MPINeuralSDE.from_config(Cell("grid", tb.name, 0, "none", False,
                                            HEADLINE_DATA_LOSS).config())
        assert net.noise_dim == system.noise_dim, (tb.name, net.noise_dim, system.noise_dim)

    print(
        f"grid: {cov['n_cells']} cells, {cov['n_distinct']} distinct configs, "
        f"{cov['n_implemented']} implemented, {cov['n_not_implemented']} NOT YET IMPLEMENTED"
    )
    for reason, count in list(cov["blocked_by"].items())[:5]:
        print(f"  {count:5d}  {reason}")


if __name__ == "__main__":  # pragma: no cover - runnable check, not part of the suite
    _selfcheck()
