r"""Statistical resolution of the Experiment-2 pilot: can the §6 grid see the effect?

Paper sections: §6 (the ablation grid *is* the paper), §8.4 (>= 5 seeds; a gap below the
seed spread is a null result), §8.5 (Monte-Carlo error is a separate, real error bar).

This module contains **no training and no simulation**.  It takes per-seed scalars from
:mod:`mpinde.experiments.exp2_pilot` and answers one question: *how many seeds would the
full run need to resolve the closure gap?*  It is deliberately separate so the statistics
can be unit-tested against known inputs without a GPU-hour.

The comparison
==============

Four cells, ``{physics off/on} x {MIC off/on}``.  §6's closure claim is supported only if
the combined cell beats **both** single-ingredient cells by more than the seed CI, so the
quantity of interest is the *worst-case* gap

.. math::  \Delta \;=\; \min(\bar m_{\text{phys}},\, \bar m_{\text{MIC}}) \;-\; \bar m_{\text{both}}

with ``m`` a lower-is-better score.  ``Delta > 0`` means the combination wins.  The
comparison is against the *better* of the two single-ingredient cells because beating only
the weaker one is consistent with "one ingredient does all the work" (§6).

The pairing is real, and it doubles the power
=============================================

Every cell at seed ``s`` is trained through :func:`mpinde.sde.train.train`, which calls
``seed_everything(s)`` and then draws every stream by *name* -- ``"val_ic"``, ``"mic_ic"``,
``"train:<epoch>"``.  Stream identity is ``sha256(seed, name)``
(:func:`mpinde.core.seeding.entropy_for`) and does not depend on the method, so two cells
at the same seed get the same weight initialisation, the same IC sequence and the same
Brownian realisations.  This is the common-random-numbers variance reduction §4 F6 asks
for, and it is *measured*: two cells differing only in ``method`` report an identical
``g_norm_trajectory[0]`` (0.6348 for both ``NeuralSDE`` and ``MPINeuralSDE`` at seed 0,
Tier-1, on 2026-07-27).

CRN makes the per-seed differences paired, so the primary calculation is the **paired**
one.  The unpaired calculation is reported alongside as the conservative fallback -- it is
what a reader who does not believe the pairing claim would compute, and if the two
disagree about feasibility that disagreement is itself the finding.

ONE RULE.  Which one, and why (docs/preregistration.md, 2026-07-27 amendment)
=======================================================================

Until 2026-07-27 this repository contained **two contradictory** P2 rules, and nothing said
which bound:

* docs/preregistration.md P2: ``n_req = ceil((1.96 * s_eff / Delta)^2)`` with
  ``s_eff^2 = s_seed^2 + s_MC^2`` -- a **CI-width** criterion;
* this module: an **80%-power** noncentral-t inversion on ``d = Delta / s_seed``.

They disagree by 2.1-2.2x at every effect size, in *opposite* directions on their two
defects, and they cross at ``Delta ~ 0.007`` -- just above the pilot's own gap, so in the
regime that actually matters the code authorised spending the prereg forbade.

**The rule implemented here is neither as written.  It takes the correct half of each.**

1. **80% power, not CI-width.**  ``1.96 s/sqrt(n) <= Delta`` is the requirement that the
   confidence interval excludes zero *when the observed gap equals its own expectation*,
   i.e. a design with ~50% power: a coin flip.  "The design can succeed" must not mean
   "half the time".  The noncentral-t inversion is the textbook quantity and reproduces
   Cohen (1988) Table 2.4.1 exactly (:func:`_selftest` asserts it).

2. **Monte-Carlo error belongs in the effect size** (§8.5 makes it a real error bar), so
   the denominator is ``s_eff = sqrt(s_seed^2 + s_MC^2)`` as the prereg registered, not
   ``s_seed`` as the code had it.  On the pilot's own data ``s_seed = 0.00278`` while
   ``s_MC = 0.00556``: MC error is **2.0x the seed spread**, so the old code's ``d`` was
   2.24x too large and its ``n_req`` correspondingly too small -- the one bias of the two
   that argued for spending money.

3. **The quadrature is knowingly conservative, and the direction is stated.**  ``s_seed`` is
   the sample sd of the *observed* per-seed differences, which already contain each run's
   evaluation noise; adding ``s_MC`` in quadrature therefore double-counts whatever part of
   the MC error is independent across cells.  It is kept because the double-count can only
   *raise* ``n_req``, and a seed budget that errs high never authorises an unaffordable run.
   The size of the double-count is bounded and reported: if ``s_MC`` were an independent
   contribution to the paired difference then ``s_seed >= s_MC`` would have to hold, and on
   this pilot it does not (0.00278 vs 0.00556) -- so most of ``mc_stderr`` is common-mode
   (the four cells share one validation-IC set and one ground-truth Brownian stream, both of
   which cancel in the difference) and the true ``s_eff`` lies between ``s_seed`` and the
   quadrature value.  :attr:`PowerResult.d_paired` is the un-floored reading, reported beside
   :attr:`PowerResult.d_eff` so the sensitivity is visible rather than argued.

4. **The null bars stay separate from the effect-size denominator.**  §8.4 ("a gap below the
   seed spread is null") and §8.5 ("a difference below MC error is null") are two bars, not
   one combined bar: :attr:`GapStat.noise_floor` is ``max(s_seed, s_MC)`` and decides
   *win / tie / lose*, while ``s_eff`` decides *how many seeds*.  Different questions.

**The chosen rule is uniformly stricter than both rules it replaces.**  Against the old code
it has the same power target and a denominator that is never smaller, so ``n_req`` never
falls; against the prereg it has the same denominator and a higher power target, worth a
fixed ~2.04x in ``n`` (``((1.96+0.842)/1.96)^2``) plus the t-correction.  Both inequalities
are asserted in :func:`_selftest` over a grid of effect sizes.  This matters for §8.2: a
mid-project change to a decision rule is only defensible if it cannot have been chosen to
make the answer easier, and this one cannot.

**Thresholds.**  :data:`SEEDS_REGISTERED` (5) and :data:`SEEDS_INFEASIBLE` (15) are the
prereg's, unchanged -- ``exp2_pilot``'s competing ``25`` is deleted.  Applying the registered
threshold to a strictly harder statistic makes the gate harder than registered, which is the
safe direction; raising it to 25 after the two rules were found to disagree would have been
the rationalisation §9 exists to catch.

What "required seeds" means, exactly
====================================

:func:`required_seeds` inverts the power function of Student's t-test:

* **paired**: :math:`d_z = \bar d / s_{\text{eff}}` over the per-seed differences, with
  :math:`s_{\text{eff}}^2 = s_d^2 + s_{\text{MC}}^2` (point 2 above); under the
  alternative the statistic is noncentral-t with ``df = n - 1`` and
  ``ncp = d_z\sqrt{n}``.
* **unpaired**: Cohen's :math:`d = \Delta / s_{\text{pooled}}`; ``df = 2n - 2`` and
  ``ncp = d\sqrt{n/2}``.

Power is :math:`P(|T'| > t_{1-\alpha/2,\,df})` evaluated with ``scipy.stats.nct``, and the
returned ``n`` is the smallest one reaching the target.  **Assumptions**: the per-seed
scores (paired: their differences) are i.i.d. normal, and for the unpaired form the two
cells have equal variance.  Independence across seeds holds by construction.  Normality
does **not** hold by construction and at ``n = 3`` it cannot be tested -- Shapiro-Wilk on
three points has essentially no power, so running it would only manufacture a reassuring
p-value.  This module therefore does three things instead of pretending:

1. reports :attr:`PowerResult.normality_tested` as ``False`` whenever ``n < 8``;
2. runs an **exact permutation test**, which assumes only exchangeability (paired:
   sign-flip over :math:`2^n` patterns; unpaired: all :math:`\binom{2n}{n}` splits);
3. reports :attr:`PowerResult.min_attainable_p` -- the smallest two-sided p-value the
   pilot's own seed count *can produce*.  At ``n = 3`` that is ``0.25`` paired and ``0.10``
   unpaired: **a 3-seed pilot cannot reach p < 0.05 by any rank or permutation argument,
   whatever the data look like.**  Anyone reading a permutation p-value from this pilot as
   evidence of significance is reading a number that could not have been smaller.

The seed count is an estimate, and its own error bar is large
=============================================================

``d`` is estimated from three points; the resulting ``n`` inherits that noise and is
**not** a confident number.  :attr:`PowerResult.seeds_required_conservative` re-evaluates
the requirement at the lower end of a bootstrap interval for the effect size, which is the
honest quantity to plan a budget against.  With ``n = 3`` the bootstrap has at most
:math:`3^3 = 27` distinct resamples (enumerated exhaustively here rather than sampled), so
that interval is coarse; :attr:`PowerResult.bootstrap_reliable` is ``False`` below five
seeds and the interval should be read as an order of magnitude, not a percentile.

Direction of the reduced-epoch bias
===================================

The pilot trains for a fraction of the full epoch budget, and the required-seed count is
a **lower bound on the required seeds** *if* the reduction under-separates the methods --
which is the expected direction: physics and continuity anchors mostly act as inductive
biases whose benefit accumulates with optimisation, so early in training the cells are
closer together than they will end up, ``d`` is smaller, and ``n`` is larger.  In that
regime a pilot that says "5 seeds suffice" is conservative and trustworthy, while one that
says "40 seeds needed" may be pessimistic.  The bias can also run the other way -- if a
cell converges faster but plateaus at the same place, the gap *shrinks* with training and
the pilot overstates the effect.  Which of the two happened is not knowable from a
reduced-epoch run, which is precisely why this output is a kill-switch and not a forecast.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats

__all__ = [
    "SEEDS_INFEASIBLE",
    "SEEDS_REGISTERED",
    "CellStats",
    "GapStat",
    "PowerResult",
    "cell_stats",
    "compare_cells",
    "exact_permutation_p",
    "n_req_ci_width",
    "paired_gap",
    "required_seeds",
    "seed_band",
]

#: Two-sided significance and target power of every calculation here.  Fixed by the task
#: ("resolve that gap at 95% with 80% power"), not tunable per call: a power analysis whose
#: alpha moves with the answer is not a power analysis.
ALPHA = 0.05
POWER = 0.80

#: Largest seed count :func:`required_seeds` will search before declaring the effect
#: unreachable.  200 seeds x ~1,400 runs is far beyond any budget in this project, so
#: hitting the cap is the same practical statement as "impossible".
N_MAX = 200

#: Below this many seeds a bootstrap interval is reported but flagged unreliable, and
#: normality is reported as untested.  Eight is where Shapiro-Wilk starts to have any power
#: at all against the alternatives that matter here; it is a disclosure threshold, not a
#: test threshold.
_MIN_N_FOR_NORMALITY_TEST = 8
_MIN_N_FOR_BOOTSTRAP = 5

#: Exhaustive-enumeration ceilings.  Beyond these the permutation set and the bootstrap
#: resample set are sampled instead; both limits are chosen so the exhaustive branch stays
#: under a second (2^16 sign patterns, C(32,16) ~ 6e8 -> sampled, 8^8 = 1.7e7 -> sampled).
_MAX_N_EXHAUSTIVE_SIGNS = 16
_MAX_N_EXHAUSTIVE_SPLITS = 10
_MAX_N_EXHAUSTIVE_BOOTSTRAP = 6
_N_RANDOM_RESAMPLES = 20_000

#: The §6 seed count and the P2 infeasibility threshold, **both from the prereg**, and both
#: here rather than in ``exp2_pilot`` because a threshold that lives in two files is two
#: thresholds -- which is exactly the defect the 2026-07-27 amendment records (the prereg
#: said 15, ``exp2_pilot.SEEDS_INFEASIBLE`` said 25, and nothing in the repo said which bound).
#: docs/preregistration.md now cites :func:`seed_band` by name so they cannot drift again.
SEEDS_REGISTERED = 5
SEEDS_INFEASIBLE = 15

#: Two-sided normal quantile of :data:`ALPHA`, i.e. the ``1.96`` written into the prereg's
#: superseded CI-width formula.  Named so :func:`n_req_ci_width` reproduces that formula
#: literally rather than approximately.
_Z_ALPHA = float(stats.norm.ppf(1.0 - ALPHA / 2.0))


@dataclass(frozen=True)
class CellStats:
    """One ablation cell's per-seed scores, summarised (§8.4 + §8.5 side by side).

    Attributes:
        name: cell label, e.g. ``"both"``.
        values: the per-seed scores, in seed order.  Lower is better.
        mean: arithmetic mean.
        sd: sample standard deviation, ``ddof = 1`` -- the **seed spread** of §8.4.
        sem: ``sd / sqrt(n)``, the standard error of :attr:`mean` over seeds.
        n: number of seeds.
        mc_stderr: root-mean-square of the per-run Monte-Carlo standard errors -- the §8.5
            error bar, kept **separate** from :attr:`sd` because they answer different
            questions ("would another seed move this?" vs "would another set of sample
            paths move this?").  Zero when no per-run MC error was supplied.
    """

    name: str
    values: tuple[float, ...]
    mean: float
    sd: float
    sem: float
    n: int
    mc_stderr: float


def cell_stats(
    name: str,
    values: Sequence[float],
    mc_stderrs: Sequence[float] | None = None,
) -> CellStats:
    """Summarise one cell.  ``mc_stderrs`` are per-run Monte-Carlo errors (§8.5).

    Raises:
        ValueError: fewer than two values (no variance is estimable), or a length mismatch.
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 2:
        raise ValueError(f"cell {name!r} needs >= 2 seed values to have a spread, got {arr.size}")
    if mc_stderrs is None:
        mc = 0.0
    else:
        mcs = np.asarray(mc_stderrs, dtype=np.float64)
        if mcs.shape != arr.shape:
            raise ValueError(f"cell {name!r}: {mcs.size} mc_stderrs for {arr.size} values")
        # RMS, not mean: these combine as variances when the cell mean is formed.
        mc = float(np.sqrt(np.mean(mcs**2)))
    sd = float(arr.std(ddof=1))
    return CellStats(
        name=name,
        values=tuple(float(v) for v in arr),
        mean=float(arr.mean()),
        sd=sd,
        sem=sd / math.sqrt(arr.size),
        n=int(arr.size),
        mc_stderr=mc,
    )


@dataclass(frozen=True)
class GapStat:
    r"""One paired combined-vs-rival gap on one §6 axis, with **both** error bars.

    The primitive every comparison in this module and in ``exp2_pilot`` reduces to: axis 1
    (the closure claim, P2), axis 3a and axis 3b (the metric-gaming falsifier, P4) and the
    Tier-3 coupling probe (P3) all ask the same question of different numbers, so they all
    call :func:`paired_gap` and read the same three predicates.

    Sign convention: ``gap = mean(rival) - mean(combined)`` on a **lower-is-better** score,
    so ``gap > 0`` means the combined cell won.

    Attributes:
        gap: :math:`\bar\Delta`, the mean per-seed difference.
        seed_sd: :math:`s_d`, sample sd of the per-seed differences (§8.4).  Already contains
            each run's Monte-Carlo noise, because it is computed from the observed scores.
        mc_stderr: :math:`s_{\text{MC}}`, the two cells' MC errors in quadrature (§8.5).
        n: seeds.
    """

    gap: float
    seed_sd: float
    mc_stderr: float
    n: int

    @property
    def s_eff(self) -> float:
        r""":math:`\sqrt{s_d^2 + s_{\text{MC}}^2}` -- the effect-size denominator (P2)."""
        return math.hypot(self.seed_sd, self.mc_stderr)

    @property
    def noise_floor(self) -> float:
        r""":math:`\max(s_d, s_{\text{MC}})` -- the null bar of §8.4 **and** §8.5.

        Deliberately not ``s_eff``: §8.4 and §8.5 register two independent bars, each of
        which a gap must clear on its own, and ``max`` is exactly "clears both".  Using the
        quadrature here instead would invent a third, stricter bar that neither rule states.
        """
        return max(self.seed_sd, self.mc_stderr)

    @property
    def d_eff(self) -> float:
        """Effect size the seed requirement is computed from: ``gap / s_eff``."""
        return self._ratio(self.s_eff)

    @property
    def d_seed_only(self) -> float:
        """``gap / seed_sd`` -- the **superseded** effect size, kept for the audit trail."""
        return self._ratio(self.seed_sd)

    @property
    def wins(self) -> bool:
        """Combined cell better than the rival by more than :attr:`noise_floor`."""
        return self.gap > self.noise_floor

    @property
    def loses(self) -> bool:
        """Rival better than the combined cell by more than :attr:`noise_floor`.

        Not ``not wins``: a gap inside the floor is a **tie**, and P4 fires only on a real
        double loss.  Collapsing tie into loss would let noise trigger a NO-GO.
        """
        return self.gap < -self.noise_floor

    def _ratio(self, denom: float) -> float:
        if denom > 0.0:
            return self.gap / denom
        return math.copysign(math.inf, self.gap) if self.gap != 0.0 else 0.0


def paired_gap(
    rival: ArrayLike,
    combined: ArrayLike,
    mc_rival: float = 0.0,
    mc_combined: float = 0.0,
) -> GapStat:
    """Paired gap of ``combined`` against ``rival``, same seed order in both (CRN).

    Raises:
        ValueError: on unequal lengths or fewer than two seeds (no spread is estimable).
    """
    a = np.asarray(rival, dtype=np.float64)
    b = np.asarray(combined, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"paired gap needs equal lengths, got {a.size} and {b.size}")
    if a.size < 2:
        raise ValueError(f"need >= 2 seeds to have a spread, got {a.size}")
    diff = a - b
    return GapStat(
        gap=float(diff.mean()),
        seed_sd=float(diff.std(ddof=1)),
        mc_stderr=math.hypot(mc_rival, mc_combined),
        n=int(diff.size),
    )


def n_req_ci_width(effect: float) -> int | None:
    r"""The **superseded** prereg formula :math:`\lceil (z_{1-\alpha/2}/d)^2 \rceil`.

    Reported beside :func:`required_seeds` so the 2026-07-27 rule change is auditable from
    the run output rather than only from the amendment text: a reader can see both answers
    on the same data.  It is not used by any decision.  ``None`` for a non-positive effect,
    matching :func:`required_seeds`.
    """
    if not math.isfinite(effect) or effect <= 0.0:
        return None
    return math.ceil((_Z_ALPHA / effect) ** 2)


def seed_band(n_req: int | None) -> str:
    """P2's three bands, in one place: ``"ok"`` / ``"raise"`` / ``"infeasible"``.

    * ``"ok"`` -- ``n_req <= SEEDS_REGISTERED``: the registered 5 seeds stand.
    * ``"raise"`` -- ``SEEDS_REGISTERED < n_req <= SEEDS_INFEASIBLE``: raise the seed count
      to ``n_req``, re-price the budget, and register the increase as a dated amendment.
    * ``"infeasible"`` -- above that, or ``None``: the §6 design cannot succeed as written;
      restate the claim rather than buying seeds.
    """
    if n_req is None or n_req > SEEDS_INFEASIBLE:
        return "infeasible"
    return "ok" if n_req <= SEEDS_REGISTERED else "raise"


def _t_power(n: int, effect: float, *, paired: bool, alpha: float) -> float:
    """Power of the two-sided t-test at ``n`` per group, via the noncentral t (module doc)."""
    if effect <= 0.0:
        return 0.0
    if paired:
        df, ncp = n - 1, effect * math.sqrt(n)
    else:
        df, ncp = 2 * n - 2, effect * math.sqrt(n / 2.0)
    if df < 1:
        return 0.0
    crit = float(stats.t.ppf(1.0 - alpha / 2.0, df))
    return float(stats.nct.sf(crit, df, ncp) + stats.nct.cdf(-crit, df, ncp))


def required_seeds(
    effect: float,
    *,
    paired: bool,
    alpha: float = ALPHA,
    power: float = POWER,
    n_max: int = N_MAX,
) -> int | None:
    """Smallest seeds-per-cell reaching ``power`` at ``alpha``; ``None`` if beyond ``n_max``.

    ``effect`` is ``d_z`` when ``paired`` and Cohen's ``d`` otherwise (module docstring).
    A non-positive effect -- the combined cell losing -- returns ``None``: no seed count
    makes a test detect an effect in the direction it does not have.

    The search is a linear scan from ``n = 2``; power is monotone in ``n`` for fixed
    ``effect``, so the first hit is the minimum.
    """
    if not math.isfinite(effect) or effect <= 0.0:
        return None
    for n in range(2, n_max + 1):
        if _t_power(n, effect, paired=paired, alpha=alpha) >= power:
            return n
    return None


def exact_permutation_p(
    a: ArrayLike,
    b: ArrayLike,
    *,
    paired: bool,
    rng: np.random.Generator | None = None,
) -> tuple[float, float]:
    """Two-sided permutation p-value and the **smallest p this design can produce**.

    Assumes exchangeability under the null and nothing else -- no normality, no equal
    variance.  Statistic is the mean difference ``mean(a) - mean(b)``.

    * ``paired``: the null flips the sign of each per-seed difference independently, so the
      reference set has :math:`2^n` members and the smallest attainable two-sided p-value
      is :math:`2^{1-n}`.
    * unpaired: the null relabels which of the ``2n`` scores belong to which cell, giving
      :math:`\\binom{2n}{n}` members and a floor of :math:`2/\\binom{2n}{n}`.

    Both branches enumerate exhaustively at the sizes this project uses and fall back to
    ``_N_RANDOM_RESAMPLES`` random draws above the ceilings, in which case the returned
    floor is ``1 / _N_RANDOM_RESAMPLES`` (Monte-Carlo resolution, not design resolution).

    Returns:
        ``(p_value, min_attainable_p)``.  Read them together: a p-value equal to the floor
        means "as extreme as this design allows", **not** "significant".
    """
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    if paired:
        if x.shape != y.shape:
            raise ValueError(f"paired comparison needs equal lengths, got {x.size} and {y.size}")
        diff = x - y
        n = diff.size
        observed = abs(float(diff.mean()))
        if n <= _MAX_N_EXHAUSTIVE_SIGNS:
            signs = np.array(list(itertools.product((1.0, -1.0), repeat=n)))
            floor = 2.0 ** (1 - n)
        else:
            gen = np.random.default_rng(0) if rng is None else rng
            signs = gen.choice((1.0, -1.0), size=(_N_RANDOM_RESAMPLES, n))
            floor = 1.0 / _N_RANDOM_RESAMPLES
        stats_ = np.abs((signs * diff).mean(axis=1))
        return float((stats_ >= observed - 1e-15).mean()), floor

    n, m = x.size, y.size
    pooled = np.concatenate([x, y])
    observed = abs(float(x.mean() - y.mean()))
    if n == m and n <= _MAX_N_EXHAUSTIVE_SPLITS:
        idx = np.array(list(itertools.combinations(range(n + m), n)))
        floor = 2.0 / math.comb(n + m, n)
    else:
        gen = np.random.default_rng(0) if rng is None else rng
        idx = np.array([gen.permutation(n + m)[:n] for _ in range(_N_RANDOM_RESAMPLES)])
        floor = 1.0 / _N_RANDOM_RESAMPLES
    total = pooled.sum()
    left = pooled[idx].sum(axis=1)
    stats_ = np.abs(left / n - (total - left) / m)
    return float((stats_ >= observed - 1e-15).mean()), floor


def _resample_indices(n: int, rng: np.random.Generator) -> np.ndarray:
    """Bootstrap resample index matrix: exhaustive at small ``n``, sampled above it."""
    if n <= _MAX_N_EXHAUSTIVE_BOOTSTRAP:
        return np.array(list(itertools.product(range(n), repeat=n)))
    return rng.integers(0, n, size=(_N_RANDOM_RESAMPLES, n))


@dataclass(frozen=True)
class PowerResult:
    """Everything the pilot's go/no-go decision reads (module docstring for the maths).

    Attributes:
        cells: every cell keyed by label.
        rival: label of the *better* single-ingredient cell -- the one the combined cell
            must beat for the §6 closure claim.
        gap: ``mean(rival) - mean(both)``; positive means the combination wins.
        gap_ci: percentile bootstrap 95% interval for :attr:`gap`, resampling seeds jointly
            across cells so the CRN pairing is preserved.
        seed_sd: standard deviation of the per-seed *differences* (paired), i.e. the §8.4
            spread the gap has to clear.
        mc_stderr: Monte-Carlo error of the gap, ``sqrt(mc_a^2 + mc_b^2)`` (§8.5).
        s_eff: ``sqrt(seed_sd^2 + mc_stderr^2)`` -- the P2 effect-size denominator.
        d_eff: **the binding effect size**, ``gap / s_eff``.
        d_paired: ``gap / seed_sd``, the superseded (MC-free) effect size, reported so the
            sensitivity of the seed count to the 2026-07-27 rule change is visible.
        d_unpaired: Cohen's ``d`` on the pooled cell sds -- the fallback for a reader who
            does not accept the CRN pairing claim.
        d_eff_lo: lower end of the bootstrap interval for ``d_eff``.
        p_paired, p_unpaired: exact permutation p-values.
        min_attainable_p_paired, min_attainable_p_unpaired: the design's own p-value floor.
        seeds_required: :func:`required_seeds` at ``d_eff`` -- **the number P2 reads**.
        seeds_required_unpaired: the same at ``d_unpaired``.
        seeds_required_conservative: at ``d_eff_lo`` -- the number to budget against.
        seeds_required_ci_width: :func:`n_req_ci_width` at ``d_eff`` -- what the superseded
            prereg formula would have answered on this data.  Audit column, not a decision.
        band: :func:`seed_band` of :attr:`seeds_required` -- P2's consequence, in one word.
        beats_seed_spread: ``gap > seed_sd`` (§8.4's null-result rule).
        beats_mc_error: ``gap > mc_stderr`` (§8.5's).
        normality_tested: whether a normality test was even meaningful at this ``n``.
        normality_p: Shapiro-Wilk p on the per-seed differences, or ``nan`` when untested.
        bootstrap_reliable: whether ``n`` supports a usable bootstrap interval.
        n_seeds: seeds per cell in the pilot.
    """

    cells: dict[str, CellStats]
    rival: str
    gap: float
    gap_ci: tuple[float, float]
    seed_sd: float
    mc_stderr: float
    s_eff: float
    d_eff: float
    d_paired: float
    d_unpaired: float
    d_eff_lo: float
    p_paired: float
    p_unpaired: float
    min_attainable_p_paired: float
    min_attainable_p_unpaired: float
    seeds_required: int | None
    seeds_required_unpaired: int | None
    seeds_required_conservative: int | None
    seeds_required_ci_width: int | None
    band: str
    beats_seed_spread: bool
    beats_mc_error: bool
    normality_tested: bool
    normality_p: float
    bootstrap_reliable: bool
    n_seeds: int
    notes: tuple[str, ...] = field(default_factory=tuple)

    def as_dict(self) -> dict[str, object]:
        """JSON-ready form for ``runs/<id>/verdict.json`` and the ledger (§8.1)."""
        out = asdict(self)
        out["cells"] = {k: asdict(v) for k, v in self.cells.items()}
        return out


def compare_cells(
    *,
    both: Sequence[float],
    phys_only: Sequence[float],
    mic_only: Sequence[float],
    baseline: Sequence[float] | None = None,
    mc_stderrs: dict[str, Sequence[float]] | None = None,
    alpha: float = ALPHA,
    power: float = POWER,
    seed: int = 0,
) -> PowerResult:
    """Run the whole §6 closure comparison on four cells of per-seed scores.

    All sequences must be in the **same seed order**: the paired analysis reads position
    ``i`` of each as "the same seed", which is what CRN makes true (module docstring).

    Args:
        both: combined cell (physics on, MIC on), lower-is-better scores.
        phys_only, mic_only: the two single-ingredient cells.
        baseline: plain cell (both off).  Recorded for the report; the closure test does
            not use it, because §6's claim is about the combination beating each *single
            ingredient*, not about beating the do-nothing baseline.
        mc_stderrs: optional per-cell, per-run Monte-Carlo standard errors, keyed by the
            same labels (``"both"``, ``"phys"``, ``"mic"``, ``"base"``).
        alpha, power: test level and target power.
        seed: RNG seed for the sampled branches (only used above the exhaustive ceilings).

    Returns:
        :class:`PowerResult`.
    """
    mc = mc_stderrs or {}
    cells = {
        "both": cell_stats("both", both, mc.get("both")),
        "phys": cell_stats("phys", phys_only, mc.get("phys")),
        "mic": cell_stats("mic", mic_only, mc.get("mic")),
    }
    if baseline is not None:
        cells["base"] = cell_stats("base", baseline, mc.get("base"))

    n = cells["both"].n
    if any(c.n != n for c in cells.values()):
        raise ValueError(
            "every cell needs the same seeds in the same order for the paired analysis: "
            f"got {[(k, c.n) for k, c in cells.items()]}"
        )

    rival = min(("phys", "mic"), key=lambda k: cells[k].mean)
    a = np.asarray(cells[rival].values, dtype=np.float64)
    b = np.asarray(cells["both"].values, dtype=np.float64)
    stat = paired_gap(a, b, cells[rival].mc_stderr, cells["both"].mc_stderr)
    gap, seed_sd, mc_gap = stat.gap, stat.seed_sd, stat.mc_stderr

    pooled_sd = math.sqrt((cells[rival].sd ** 2 + cells["both"].sd ** 2) / 2.0)
    d_unpaired = gap / pooled_sd if pooled_sd > 0.0 else math.copysign(math.inf, gap)

    rng = np.random.default_rng(seed)
    idx = _resample_indices(n, rng)
    boot_gap = (a[idx] - b[idx]).mean(axis=1)
    boot_sd = (a[idx] - b[idx]).std(axis=1, ddof=1)
    # The MC error is a measured property of the evaluation, not a seed-level quantity, so it
    # is NOT resampled -- only the seed spread is.  Resampling it would treat a fixed number
    # of sample paths as if it too had been drawn from a population of three.
    boot_s_eff = np.hypot(boot_sd, mc_gap)
    with np.errstate(divide="ignore", invalid="ignore"):
        boot_d = np.where(boot_s_eff > 0.0, boot_gap / boot_s_eff, np.nan)
    gap_ci = (float(np.percentile(boot_gap, 2.5)), float(np.percentile(boot_gap, 97.5)))
    finite_d = boot_d[np.isfinite(boot_d)]
    d_lo = float(np.percentile(finite_d, 2.5)) if finite_d.size else float("nan")

    p_paired, floor_paired = exact_permutation_p(a, b, paired=True, rng=rng)
    p_unpaired, floor_unpaired = exact_permutation_p(a, b, paired=False, rng=rng)

    n_req = required_seeds(stat.d_eff, paired=True, alpha=alpha, power=power)

    notes: list[str] = []
    normality_p = float("nan")
    if n < _MIN_N_FOR_NORMALITY_TEST:
        notes.append(
            f"n={n}: normality of the per-seed differences is assumed, not tested -- "
            "Shapiro-Wilk has no useful power here. The permutation p-values below assume "
            "only exchangeability and are the assumption-light reading."
        )
    else:
        # n >= 8: the assumption the noncentral-t inversion rests on is now testable, so it
        # is tested rather than declared.  A small p does not invalidate the permutation
        # p-value, which never assumed normality -- it invalidates `seeds_required`.
        normality_p = float(stats.shapiro(a - b).pvalue)
        if normality_p < 0.05:
            notes.append(
                f"Shapiro-Wilk p={normality_p:.3g} on the per-seed differences: the "
                "normality assumption behind `seeds_required` is rejected at 5%. Read the "
                "permutation p-value and the bootstrap interval instead; the t-based seed "
                "count is not trustworthy on this data."
            )
    if mc_gap > seed_sd > 0.0:
        notes.append(
            f"mc_stderr ({mc_gap:.4g}) exceeds the seed spread ({seed_sd:.4g}). If the MC "
            "error were an independent contribution to the paired difference the reverse "
            "would have to hold, so most of it is common-mode (shared validation ICs and a "
            "shared ground-truth Brownian stream, which cancel in the difference) and the "
            "quadrature s_eff is an over-estimate -- conservative, i.e. it can only ask for "
            "more seeds. The true effect size lies between d_eff and d_paired."
        )
    if n < _MIN_N_FOR_BOOTSTRAP:
        notes.append(
            f"n={n}: the bootstrap interval enumerates all {n**n} resamples but is built "
            f"from only {n} distinct observations; read it as an order of magnitude."
        )
    notes.append(
        f"smallest two-sided permutation p this design can produce: {floor_paired:.3g} "
        f"(paired), {floor_unpaired:.3g} (unpaired). A p-value at that floor is not "
        "significance, it is saturation."
    )
    if gap <= 0.0:
        notes.append(
            f"the combined cell did NOT beat {rival!r} at pilot length "
            f"(gap={gap:.4g}); no seed count detects an effect of the wrong sign."
        )

    return PowerResult(
        cells=cells,
        rival=rival,
        gap=gap,
        gap_ci=gap_ci,
        seed_sd=seed_sd,
        mc_stderr=mc_gap,
        s_eff=stat.s_eff,
        d_eff=stat.d_eff,
        d_paired=stat.d_seed_only,
        d_unpaired=float(d_unpaired),
        d_eff_lo=d_lo,
        p_paired=p_paired,
        p_unpaired=p_unpaired,
        min_attainable_p_paired=floor_paired,
        min_attainable_p_unpaired=floor_unpaired,
        seeds_required=n_req,
        seeds_required_unpaired=required_seeds(
            float(d_unpaired), paired=False, alpha=alpha, power=power
        ),
        seeds_required_conservative=required_seeds(
            d_lo, paired=True, alpha=alpha, power=power
        ),
        seeds_required_ci_width=n_req_ci_width(stat.d_eff),
        band=seed_band(n_req),
        beats_seed_spread=bool(gap > seed_sd),
        beats_mc_error=bool(gap > mc_gap),
        normality_tested=bool(n >= _MIN_N_FOR_NORMALITY_TEST),
        normality_p=normality_p,
        bootstrap_reliable=bool(n >= _MIN_N_FOR_BOOTSTRAP),
        n_seeds=n,
        notes=tuple(notes),
    )


def _selftest() -> None:  # pragma: no cover - runnable check, not part of the suite
    """Assert the power maths against values that can be checked independently.

    Run with ``python -c "from mpinde.experiments.power import _selftest; _selftest()"``.
    """
    # 1. Textbook two-sample t: d = 0.8 ("large") needs 26 per group at 80% power / 5%.
    #    (Cohen 1988 Table 2.4.1 gives n = 26; any correct nct inversion reproduces it.)
    assert required_seeds(0.8, paired=False) == 26, required_seeds(0.8, paired=False)
    # 2. Paired needs fewer for the same effect size, and d_z = 0.8 needs 15.
    assert required_seeds(0.8, paired=True) == 15, required_seeds(0.8, paired=True)
    # 3. Power is monotone in n.
    powers = [_t_power(n, 0.5, paired=True, alpha=ALPHA) for n in range(2, 60)]
    assert all(y >= x - 1e-12 for x, y in itertools.pairwise(powers))
    # 4. A wrong-signed or zero effect is never detectable.
    assert required_seeds(-1.0, paired=True) is None
    assert required_seeds(0.0, paired=False) is None
    # 5. The design floor: 3 paired seeds cannot go below p = 0.25, 3 unpaired below 0.10.
    _, f_p = exact_permutation_p([3.0, 4.0, 5.0], [0.0, 0.0, 0.0], paired=True)
    _, f_u = exact_permutation_p([3.0, 4.0, 5.0], [0.0, 0.0, 0.0], paired=False)
    assert abs(f_p - 0.25) < 1e-12 and abs(f_u - 0.1) < 1e-12, (f_p, f_u)
    # 6. A perfectly separated 3-vs-3 comparison saturates at exactly those floors.
    p_p, _ = exact_permutation_p([3.0, 4.0, 5.0], [0.0, 0.0, 0.0], paired=True)
    p_u, _ = exact_permutation_p([3.0, 4.0, 5.0], [0.0, 0.0, 0.0], paired=False)
    assert abs(p_p - 0.25) < 1e-12 and abs(p_u - 0.1) < 1e-12, (p_p, p_u)
    # 7. Null data: p is large, and the closure test fails both §8.4 and §8.5 bars.
    res = compare_cells(
        both=[1.0, 1.01, 0.99],
        phys_only=[1.0, 1.02, 0.98],
        mic_only=[0.995, 1.005, 0.985],
        mc_stderrs={"both": [0.05] * 3, "phys": [0.05] * 3, "mic": [0.05] * 3},
    )
    assert res.rival == "mic", res.rival
    assert not res.beats_mc_error, res.mc_stderr
    # 8. A clean, large, consistent effect is resolvable at <= 5 seeds.
    res2 = compare_cells(
        both=[0.10, 0.11, 0.09],
        phys_only=[0.50, 0.52, 0.48],
        mic_only=[0.60, 0.61, 0.59],
        mc_stderrs={"both": [0.001] * 3, "phys": [0.001] * 3, "mic": [0.001] * 3},
    )
    assert res2.rival == "phys" and res2.gap > 0
    assert res2.seeds_required is not None and res2.seeds_required <= 5, res2.seeds_required
    assert res2.beats_seed_spread and res2.beats_mc_error

    # ---- the 2026-07-27 one-rule amendment ------------------------------------------
    # 9. THE DEFENCE OF THE RULE CHANGE: the rule now in force is never *easier* than either
    #    of the two contradictory rules it replaced. Against the old code (same 80% power,
    #    denominator s_seed instead of s_eff >= s_seed) and against the prereg (same
    #    denominator, ~50% power) it asks for at least as many seeds at every effect size.
    #    A mid-project rule change that cannot make the answer easier cannot be a
    #    rationalisation for spending -- which is the whole of §8.2's concern.
    for d in (0.2, 0.3, 0.5, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0):
        for s_mc_over_s_seed in (0.0, 0.5, 1.0, 2.0, 5.0):
            s_eff_over_s_seed = math.hypot(1.0, s_mc_over_s_seed)
            new = required_seeds(d / s_eff_over_s_seed, paired=True)
            old_code = required_seeds(d, paired=True)  # MC error dropped
            old_prereg = n_req_ci_width(d / s_eff_over_s_seed)  # 50% power
            assert new is None or (old_code is not None and new >= old_code), (
                d, s_mc_over_s_seed, new, old_code)
            assert new is None or (old_prereg is not None and new >= old_prereg), (
                d, s_mc_over_s_seed, new, old_prereg)
    # 10. The measured divergence the audit reported, reproduced from the two formulae. The
    #     asymptotic ratio is ((z_a + z_b)/z_a)^2 = 2.04; both are integer-ceilinged, so the
    #     realised ratio wobbles above it and is largest where the smaller count is smallest
    #     (d=1.0: 10 vs 4 = 2.5). Pinning the pair rather than the ratio would hide a rule
    #     that quietly re-merged; pinning the band catches it either way.
    pairs = [
        (d, required_seeds(d, paired=True), n_req_ci_width(d)) for d in (0.5, 0.6, 0.8, 1.0)
    ]
    assert [(p[1], p[2]) for p in pairs] == [(34, 16), (24, 11), (15, 7), (10, 4)], pairs
    assert all(2.0 <= p[1] / p[2] <= 2.6 for p in pairs), pairs  # type: ignore[operator]
    # 11. P2's bands, at their exact boundaries. These are the prereg's numbers (5, 15), not
    #     `exp2_pilot`'s deleted 25, and this is the only place they are written.
    assert (SEEDS_REGISTERED, SEEDS_INFEASIBLE) == (5, 15)
    assert [seed_band(k) for k in (2, 5, 6, 15, 16, None)] == [
        "ok", "ok", "raise", "raise", "infeasible", "infeasible"
    ]
    # 12. GapStat: win / TIE / lose are three states, not two. A gap inside the noise floor
    #     is a tie, so P4 cannot be fired by noise.
    tie = GapStat(gap=0.001, seed_sd=0.01, mc_stderr=0.02, n=3)
    assert not tie.wins and not tie.loses and tie.noise_floor == 0.02
    assert abs(tie.s_eff - math.hypot(0.01, 0.02)) < 1e-15
    assert GapStat(0.05, 0.01, 0.02, 3).wins and GapStat(-0.05, 0.01, 0.02, 3).loses
    # 13. MC error must SHRINK the effect size, never grow it -- the B2 bias, as an assertion.
    #     Numbers are the pilot's own: seed_sd 0.00278, mc_stderr 0.00556 (MC is 2.0x the
    #     seed spread), which is where the old code's d was 2.24x too large.
    pilot = GapStat(gap=0.004, seed_sd=0.00278, mc_stderr=0.00556, n=3)
    assert pilot.d_eff < pilot.d_seed_only
    assert abs(pilot.d_seed_only / pilot.d_eff - 2.236) < 0.01, pilot.d_seed_only / pilot.d_eff
    # 14. paired_gap is the one primitive: it must reproduce compare_cells' own numbers.
    again = paired_gap([0.50, 0.52, 0.48], [0.10, 0.11, 0.09], 0.001, 0.001)
    assert abs(again.gap - res2.gap) < 1e-12 and abs(again.s_eff - res2.s_eff) < 1e-12
    assert again.n == 3
    for bad in ([1.0], [1.0, 2.0, 3.0]):
        try:
            paired_gap(bad, [1.0, 2.0])
        except ValueError:
            continue
        raise AssertionError(f"paired_gap accepted {bad!r} against a length-2 partner")
    print("OK -- power.py self-test passed")


if __name__ == "__main__":  # pragma: no cover
    _selftest()
