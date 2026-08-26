r"""Statistical resolution of the Experiment-2 pilot: can the §6 grid see the effect?

Spec sections: §6 (the ablation grid *is* the paper), §8.4 (>= 5 seeds; a gap below the
seed spread is a null result), §8.5 (Monte-Carlo error is a separate, real error bar).

This module contains **no training and no simulation**.  It takes per-seed scalars from
:mod:`mpinde.experiments.exp2_pilot` and answers one question: *how many seeds would the
full run need to resolve the closure gap?*  It is deliberately separate so the statistics
can be unit-tested against known inputs without a GPU-hour.

The comparison
==============

Four cells, ``{physics off/on} x {MIC off/on}``.  Two different questions are asked of them,
and until the 2026-08-14 amendment this module conflated them.

**Question 1 -- does the combination win at all?**  The *worst-case* gap

.. math::  \Delta \;=\; \min(\bar m_{\text{phys}},\, \bar m_{\text{MIC}}) \;-\; \bar m_{\text{both}}

with ``m`` a lower-is-better score.  ``Delta > 0`` means the combination wins.  The
comparison is against the *better* of the two single-ingredient cells because beating only
the weaker one is consistent with "one ingredient does all the work" (§6).
:func:`compare_cells` computes this and it remains a reported number.

**Question 2 -- is the effect a closure, or merely additive?**  This is §6's actual claim,
and :math:`\Delta` **cannot answer it**.  Under pure additivity
:math:`m(p, q) = \mu + a p + b q` with :math:`a, b < 0` (both ingredients help, no
interaction whatsoever),

.. math::  \Delta \;=\; -\max(a, b) \;=\; \min(|a|, |b|) \;>\; 0 \quad\text{strictly,}

so the registered rule fires on data containing no interaction at all: what it reports is
the *weaker main effect*, bounded away from zero by construction rather than by evidence.
Run through this module on exactly-additive synthetic cells the old rule returns
``gap = min(|a|, |b|)`` with a bootstrap interval of zero width and ``band = 'ok'``.

The quantity that is zero under additivity is the 2x2 difference-in-differences interaction

.. math::  S \;=\; (\bar m_{10} + \bar m_{01}) \;-\; (\bar m_{11} + \bar m_{00}),

which is :func:`closure_interaction` and needs the ``base`` cell that :math:`\Delta` ignores.
``S > 0`` is synergy, ``S < 0`` antagonism, ``S = 0`` additive.  It costs :math:`\sqrt2` in
standard deviation and roughly :math:`2/r^2` in seeds; see :class:`InteractionStat`.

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
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats

__all__ = [
    "CLOSURE_VERDICTS",
    "INTERACTION_SCALES",
    "PRIMARY_INTERACTION_SCALE",
    "SEEDS_INFEASIBLE",
    "SEEDS_REGISTERED",
    "CellStats",
    "ClosureInteraction",
    "GapStat",
    "InteractionStat",
    "PowerResult",
    "cell_stats",
    "closure_interaction",
    "compare_cells",
    "exact_permutation_p",
    "holm",
    "interaction_contrast",
    "n_req_ci_width",
    "paired_gap",
    "paired_t_p",
    "required_seeds",
    "seed_band",
    "student_t_ci",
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
    values: ArrayLike,
    mc_stderrs: ArrayLike | None = None,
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


def paired_t_p(d: ArrayLike) -> tuple[float, float]:
    """Paired *t* statistic and two-sided *p* of the per-seed differences ``d``.

    ``(nan, nan)`` when ``d`` has fewer than two values or zero spread.  The registered
    ``wins`` rule (``gap > SD(d)``, i.e. ``d_z > 1``) is a paired *t* of exactly ``sqrt(n)``,
    so this is reported beside it wherever the two can disagree.
    """
    arr = np.asarray(d, dtype=np.float64)
    se = float(arr.std(ddof=1) / np.sqrt(arr.size)) if arr.size > 1 else float("nan")
    if not se > 0:
        return float("nan"), float("nan")
    t = float(arr.mean() / se)
    return t, float(2 * stats.t.sf(abs(t), df=arr.size - 1))


def holm(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, order preserved.

    Step-down: sort ascending, multiply the k-th smallest by (m - k), then enforce
    monotonicity by a running maximum, then clip at 1.  Uniformly more powerful than
    Bonferroni and valid under arbitrary positive dependence -- which is the situation in
    every table here, since every arm is compared against the *same* baseline runs.
    """
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    out = [0.0] * m
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, (m - k) * pvals[i])
        out[i] = min(1.0, running)
    return out


def _resample_indices(n: int, rng: np.random.Generator) -> np.ndarray:
    """Bootstrap resample index matrix: exhaustive at small ``n``, sampled above it."""
    if n <= _MAX_N_EXHAUSTIVE_BOOTSTRAP:
        return np.array(list(itertools.product(range(n), repeat=n)))
    return rng.integers(0, n, size=(_N_RANDOM_RESAMPLES, n))


def student_t_ci(values: ArrayLike, level: float = 1.0 - ALPHA) -> tuple[float, float]:
    r"""Student-\ *t* interval for the mean of ``values``.  **The primary interval at n = 5.**

    :math:`\bar x \pm t_{(1+\text{level})/2,\,n-1}\, s/\sqrt n`.

    Why this and not the percentile bootstrap the rest of the module uses.  Measured coverage
    of a *nominal* 95% interval on the per-seed interaction contrast, 8,000 trials per cell:

    ==========================  ======  ======  ======  ======
    interval                     n = 5  n = 10  n = 20  n = 40
    ==========================  ======  ======  ======  ======
    percentile bootstrap         83.0%   90.1%   92.6%   94.2%
    **Student-t**                94.8%   94.8%   94.8%   95.5%
    BCa                          83.2%   90.0%   92.6%   94.1%
    ==========================  ======  ======  ======  ======

    At the registered five seeds the percentile bootstrap under-covers by **twelve points**,
    and **BCa does not repair it** (83.2% vs 83.0%): with five jackknife points its
    acceleration and bias-correction terms are themselves noise.  BCa is therefore *not*
    offered here -- adding it would look like a fix and buy nothing.

    The normality this interval assumes is far weaker than it looks for *this* statistic. The
    interaction is a signed sum of **four** cells, and the skew of ratio-scale distributional
    scores cancels in that sum: with lognormal(0, 1) cell scores the per-cell skew is 6.28,
    the pairwise gap's is 0.187 and the interaction's is **0.047**.  Measured coverage on that
    deliberately skewed construction is 96.8% (Student-t) against 82.4% (percentile).

    Args:
        values: the per-seed contrasts.  Needs >= 2.
        level: nominal coverage, e.g. ``0.95``.

    Returns:
        ``(lo, hi)``.  Both ``nan`` when every value is identical (zero spread, so the
        t-interval is a point) -- callers read :attr:`GapStat.noise_floor` in that case.

    Raises:
        ValueError: fewer than two values, or ``level`` outside ``(0, 1)``.
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 2:
        raise ValueError(f"student_t_ci needs >= 2 values to have a spread, got {arr.size}")
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in (0,1), got {level}")
    n = arr.size
    sem = float(arr.std(ddof=1)) / math.sqrt(n)
    if sem == 0.0:
        mean = float(arr.mean())
        return (mean, mean)
    half = float(stats.t.ppf(0.5 * (1.0 + level), df=n - 1)) * sem
    mean = float(arr.mean())
    return (mean - half, mean + half)


#: The two scales the interaction null is registered on.  See :func:`closure_interaction`.
INTERACTION_SCALES = ("log", "raw")

#: The registered **primary** scale.  ``"raw"`` is reported beside it and must agree in sign
#: before a synergy claim is made; it is not itself a decision.
PRIMARY_INTERACTION_SCALE = "log"


@dataclass(frozen=True)
class InteractionStat:
    r"""The 2x2 difference-in-differences interaction, on one scale, with both error bars.

    **What this replaces and why.**  The §6 closure rule as registered was
    :math:`\Delta = \min(\bar m_{\text{phys}}, \bar m_{\text{MIC}}) - \bar m_{\text{both}} > 0`
    (:func:`compare_cells`).  That rule fires on data with **no interaction at all**: under
    pure additivity :math:`s(p, m) = \mu + a p + b m` with :math:`a, b < 0`,

    .. math::  \Delta = -\max(a, b) = \min(|a|, |b|) \;>\; 0 \quad\text{strictly},

    so a design in which physics and MIC never interact still produces a confident "the
    combination beats both single ingredients" verdict.  The gap is not evidence of closure;
    it is the *weaker main effect*, bounded away from zero by construction.  The quantity that
    is zero under additivity is the interaction contrast, and that is what is computed here.

    **Sign convention**, matching :attr:`GapStat.gap` (``> 0`` means the combined cell won):

    .. math::

        S \;=\; (s_{10} + s_{01}) \;-\; (s_{11} + s_{00})
          \;=\; -\big[(s_{11} - s_{01}) - (s_{10} - s_{00})\big] .

    Additivity predicts :math:`\hat s_{11} = s_{10} + s_{01} - s_{00}`, so
    :math:`S = \hat s_{11} - s_{11}`: on a **lower-is-better** score, ``S > 0`` means the
    combination scored *below* what the two ingredients separately predict, i.e. **synergy**;
    ``S < 0`` is antagonism; ``S = 0`` is additive.  Both orderings of the 2x2 difference give
    the same number, so there is no convention to get backwards between rows and columns --
    only the lower-is-better flip, which is what the leading minus above absorbs.

    **No new statistics.**  ``S`` is a paired mean difference of the *sums*
    ``phys + mic`` and ``both + base``, so :func:`paired_gap` computes it unchanged -- and
    because that function combines the two Monte-Carlo errors as ``math.hypot``, passing the
    two pairwise quadratures yields
    :math:`\sqrt{s_{00}^2 + s_{01}^2 + s_{10}^2 + s_{11}^2}`, the correct four-cell
    combination.  :func:`exact_permutation_p` with ``paired=True`` is already the sign-flip
    randomisation of the per-seed contrasts, which is the exact test for this statistic, and
    :func:`_resample_indices` is already the paired (cluster) bootstrap.

    **The cost in seeds, exactly.**  With seeds paired across all four cells (CRN, module
    docstring), per-cell variance :math:`\sigma^2` and common pairwise correlation
    :math:`\rho`,

    .. math::
        \operatorname{Var}(S) = 4\sigma^2(1-\rho), \qquad
        \operatorname{Var}(\Delta) = 2\sigma^2(1-\rho), \qquad
        \frac{\operatorname{SD}(S)}{\operatorname{SD}(\Delta)} = \sqrt2 ,

    **independent of** :math:`\rho`.  The seed requirement therefore scales as
    :math:`n_S / n_\Delta \approx 2/r^2` where :math:`r` is the ratio of the interaction to
    the pairwise effect.  This is a real cost and it is why the interaction is *not* free.

    Attributes:
        scale: ``"log"`` or ``"raw"``.
        contrasts: the per-seed :math:`S_i`, in seed order.
        stat: the :class:`GapStat` for ``S``.  ``stat.gap`` is :math:`\bar S`, ``stat.wins``
            is the registered synergy bar (:math:`\bar S >` :attr:`GapStat.noise_floor`) and
            ``stat.loses`` the antagonism bar.
        ci: **Student-t** interval at ``ci_level`` -- the primary interval (:func:`student_t_ci`).
        ci_bootstrap: percentile bootstrap interval, paired across cells.  Reported for
            continuity with the rest of the module and **labelled with its measured 83%
            coverage at n = 5**; it is not the primary reading.
        ci_level: nominal coverage of both intervals.
        p_signflip: two-sided exact sign-flip permutation p-value.
        min_attainable_p: :math:`2^{1-n}`.  **At the registered n = 5 this is 0.0625 > 0.05,
            so significance is unattainable however strong the effect** -- which is why no
            decision in this module or in ``exp2_pilot`` reads ``p_signflip``.  It is an audit
            column, exactly as :func:`n_req_ci_width` is.
        seeds_required: :func:`required_seeds` at the interaction's own effect size.
        seeds_required_conservative: the same at the lower end of ``ci``.
        n: seeds.
    """

    scale: str
    contrasts: tuple[float, ...]
    stat: GapStat
    ci: tuple[float, float]
    ci_bootstrap: tuple[float, float]
    ci_level: float
    p_signflip: float
    min_attainable_p: float
    seeds_required: int | None
    seeds_required_conservative: int | None
    n: int
    null_floor: float = 0.0
    additive_prediction: float = float("nan")
    worst_cell: float = float("nan")
    floor_limited: bool = False

    @property
    def floor_reason(self) -> str:
        """Why the floor guard fired, or ``""``.  See :attr:`floor_limited`."""
        if not self.floor_limited:
            return ""
        parts = []
        if self.additive_prediction <= self.null_floor:
            ratio = self.null_floor / max(self.additive_prediction, 1e-300)
            parts.append(
                f"the {self.scale}-scale additive prediction for the combined cell is "
                f"{self.additive_prediction:.5g}, which is {ratio:.0f}x "
                f"BELOW the score's own null floor {self.null_floor:.5g} -- no method can "
                "attain it, so a negative interaction is guaranteed by the measurement and "
                "not by the model"
            )
        if self.worst_cell <= self.null_floor:
            parts.append(
                f"the best cell scores {self.worst_cell:.5g}, at or under the null floor "
                f"{self.null_floor:.5g}: its value is bounded, not measured"
            )
        return "; ".join(parts)

    @property
    def s(self) -> float:
        r""":math:`\bar S`.  Positive means synergy on a lower-is-better score."""
        return self.stat.gap

    @property
    def synergy(self) -> bool:
        r""":math:`\bar S >` :attr:`GapStat.noise_floor` -- clears both §8.4 and §8.5."""
        return self.stat.wins

    @property
    def antagonism(self) -> bool:
        r""":math:`\bar S < -` :attr:`GapStat.noise_floor`.  Not ``not synergy``: a contrast
        inside the floor is **additive**, which is a registered result (H0-closure), not a
        loss."""
        return self.stat.loses

    @property
    def additive(self) -> bool:
        """Interaction resolved to inside the noise floor -- H0-closure is *supported*."""
        return not self.synergy and not self.antagonism

    def as_dict(self) -> dict[str, object]:
        """Flat JSON-ready form.  The derived predicates are fields here, not properties, so
        the ledger records the verdict rather than the inputs to it (§8.1)."""
        out = asdict(self)
        out["stat"] = {
            **asdict(self.stat),
            "noise_floor": self.stat.noise_floor,
            "s_eff": self.stat.s_eff,
            "d_eff": self.stat.d_eff,
        }
        out["s"] = self.s
        out["synergy"] = self.synergy
        out["antagonism"] = self.antagonism
        out["additive"] = self.additive
        out["floor_reason"] = self.floor_reason
        return out


@dataclass(frozen=True)
class ClosureInteraction:
    """The §6 closure verdict: the interaction on both registered scales, and the ruling.

    **Why two scales, and why the conjunction is not belt-and-braces.**  The distributional
    scores this is computed on (energy distance, W2, MMD^2, KL) are non-negative and
    ratio-like, and additivity is a claim about a *scale*.  Neither scale alone is safe:

    * a purely **multiplicative** truth ``s = mu * A^p * B^m`` has ``S_raw = -mu(1-A)(1-B)``,
      which is **negative for every pair of genuine improvements** -- so a raw-scale rule
      declares every multiplicative model *antagonistic*.  Worked: ``mu=1, A=0.5, B=0.6``
      gives ``S_raw = -0.200`` while ``S_log = 0.000``;
    * a purely **additive** truth ``s = mu + a p + b m`` has
      ``S_log = -log(mu(mu+a+b) / ((mu+a)(mu+b)))``, non-zero whenever ``a, b != 0`` -- so a
      log-scale rule declares every additive model *synergistic*.  Worked:
      ``mu=1, a=-0.5, b=-0.4`` gives ``S_log = +1.099`` while ``S_raw = 0.000``.

    Each scale has a false-positive regime the other resolves, and the verdicts genuinely
    flip on both constructions above.  Requiring **agreement** is a strict subset of either
    rule alone: it refuses both errors, and it can only make a synergy claim harder to
    obtain, never easier.  ``"log"`` is the registered primary because the underlying scores
    are ratio-scale; ``"raw"`` is a sign check on top of it, never a decision by itself.

    Attributes:
        primary: the :class:`InteractionStat` on :data:`PRIMARY_INTERACTION_SCALE`.
        by_scale: every scale's stat, keyed by scale name.
        verdict: one of :data:`CLOSURE_VERDICTS`.
        verdict_reason: one sentence naming the branch that produced ``verdict``.
        supports_closure: ``verdict == "SYNERGY"``.  The §6 claim, and nothing else.
    """

    primary: InteractionStat
    by_scale: dict[str, InteractionStat]
    verdict: str
    verdict_reason: str

    @property
    def supports_closure(self) -> bool:
        """The registered §6 closure claim holds -- and only for ``"SYNERGY"``."""
        return self.verdict == "SYNERGY"

    def as_dict(self) -> dict[str, object]:
        """JSON-ready form for ``verdict.json`` and the ledger (§8.1)."""
        return {
            "verdict": self.verdict,
            "verdict_reason": self.verdict_reason,
            "supports_closure": self.supports_closure,
            "primary_scale": self.primary.scale,
            "by_scale": {k: v.as_dict() for k, v in self.by_scale.items()},
        }


#: The four outcomes of the closure test.  **All four are results**; three of them are not
#: the one the method hoped for, and the preregistration registers ``ADDITIVE`` in advance as
#: a real publishable finding (H0-closure), not a failure state.
CLOSURE_VERDICTS = ("SYNERGY", "ADDITIVE", "ANTAGONISTIC", "NULL", "FLOOR_LIMITED")


def _log_scores(name: str, values: ArrayLike) -> np.ndarray:
    """``log`` of a cell's per-seed scores.  **Refuses** non-positive input, never clamps.

    A clamp would turn an impossible score into a finite, plausible-looking one and let it
    reach a registered verdict.  The scores this runs on are distributional distances and are
    non-negative by construction, so a zero or negative value is a defect upstream -- raising
    is how it stays visible.
    """
    arr = np.asarray(values, dtype=np.float64)
    if not np.all(arr > 0.0):
        bad = arr[~(arr > 0.0)]
        raise ValueError(
            f"cell {name!r}: the log-scale interaction needs strictly positive scores, got "
            f"{bad.tolist()}. This is NOT necessarily an upstream defect -- the energy "
            "distance is an unbiased estimator of a non-negative quantity, so it fluctuates "
            "below zero when the two laws are indistinguishable (this project's measured "
            "truth-vs-truth floor is +0.0011 +/- 0.0019). It is a FLOOR condition, and "
            "`closure_interaction` detects it before reaching here and returns "
            "FLOOR_LIMITED. Reaching this error means the log scale was requested directly "
            "on saturated scores; it is not clamped, because log of a non-positive score has "
            "no value that could honestly stand in for it."
        )
    return np.log(arr)


def interaction_contrast(
    *,
    both: ArrayLike,
    phys_only: ArrayLike,
    mic_only: ArrayLike,
    baseline: ArrayLike,
    mc_stderrs: Mapping[str, ArrayLike] | None = None,
    scale: str = PRIMARY_INTERACTION_SCALE,
    null_floor: float = 0.0,
    ci_level: float = 1.0 - ALPHA,
    alpha: float = ALPHA,
    power: float = POWER,
    seed: int = 0,
) -> InteractionStat:
    r"""The 2x2 interaction :math:`S = (s_{10} + s_{01}) - (s_{11} + s_{00})` on one scale.

    All four sequences must be in the **same seed order**: position ``i`` of each is the same
    seed, which is what CRN makes true (module docstring) and what makes the per-seed
    contrast a paired observation.  Unlike :func:`compare_cells`, ``baseline`` is
    **required** -- it is the cell that makes the difference a *difference-in-differences*,
    and its absence is exactly what let the old rule fire on additive data.

    Args:
        both, phys_only, mic_only, baseline: per-seed lower-is-better scores of the four
            cells of the ``{physics, MIC} x {off, on}`` quartet.
        mc_stderrs: optional per-cell, per-run Monte-Carlo errors keyed ``"both"``,
            ``"phys"``, ``"mic"``, ``"base"``.  On the log scale they are propagated by the
            delta method (``d log s = ds / s``) before being combined.
        scale: ``"log"`` or ``"raw"`` (:data:`INTERACTION_SCALES`).
        ci_level: nominal coverage of both reported intervals.
        alpha, power: level and target power for :func:`required_seeds`.
        seed: RNG seed for the sampled bootstrap branch (unused below the exhaustive ceiling).

    Returns:
        :class:`InteractionStat`.

    Raises:
        ValueError: unknown ``scale``, unequal cell lengths, fewer than two seeds, or -- on
            the log scale -- a non-positive score.
    """
    if scale not in INTERACTION_SCALES:
        raise ValueError(f"scale must be one of {INTERACTION_SCALES}, got {scale!r}")

    raw = {
        "both": np.asarray(both, dtype=np.float64),
        "phys": np.asarray(phys_only, dtype=np.float64),
        "mic": np.asarray(mic_only, dtype=np.float64),
        "base": np.asarray(baseline, dtype=np.float64),
    }
    sizes = {k: v.size for k, v in raw.items()}
    if len(set(sizes.values())) != 1:
        raise ValueError(
            "the interaction is a paired contrast, so every cell needs the same seeds in the "
            f"same order: got {sizes}"
        )
    n = next(iter(sizes.values()))
    if n < 2:
        raise ValueError(f"need >= 2 seeds to have a spread, got {n}")

    mc_in = mc_stderrs or {}

    def _rms(cell: str, scale_by: np.ndarray | None) -> float:
        """RMS of one cell's per-run MC errors -- they combine as variances in the cell mean.

        ``scale_by`` applies the delta method for the log scale: an error bar on ``s`` becomes
        ``ds / s`` on ``log s``, per seed and per cell, **before** the four cells are
        combined.  Rescaling the already-combined error instead would divide four different
        cells' errors by one cell's value.
        """
        if cell not in mc_in:
            return 0.0
        arr = np.asarray(mc_in[cell], dtype=np.float64)
        if arr.shape != raw[cell].shape:
            raise ValueError(f"cell {cell!r}: {arr.size} mc_stderrs for {raw[cell].size} values")
        if scale_by is not None:
            arr = arr / scale_by
        return float(np.sqrt(np.mean(arr**2)))

    if scale == "log":
        vals = {k: _log_scores(k, v) for k, v in raw.items()}
        mc = {k: _rms(k, raw[k]) for k in raw}
    else:
        vals = raw
        mc = {k: _rms(k, None) for k in raw}

    # `rival = phys + mic`, `combined = both + base`.  paired_gap then returns exactly
    # mean((phys + mic) - (both + base)) = S, and its `math.hypot` of the two supplied MC
    # errors is the four-cell quadrature sqrt(mc_00^2 + mc_01^2 + mc_10^2 + mc_11^2).
    rival = vals["phys"] + vals["mic"]
    combined = vals["both"] + vals["base"]
    stat = paired_gap(
        rival,
        combined,
        math.hypot(mc["phys"], mc["mic"]),
        math.hypot(mc["both"], mc["base"]),
    )
    contrasts = rival - combined

    rng = np.random.default_rng(seed)
    idx = _resample_indices(n, rng)
    # Resample seed INDICES once and read all four cells at those indices -- the pairing is
    # the variance reduction, and resampling the cells independently would destroy it.
    # Measured at rho = 0.8, n = 5: cluster SD 0.330 against independent 0.780 (true 0.400),
    # i.e. the unpaired bootstrap overstates the spread by 2.36x (theory 1/sqrt(1-rho) = 2.24).
    boot = contrasts[idx].mean(axis=1)
    lo_q = 100.0 * 0.5 * (1.0 - ci_level)
    ci_boot = (float(np.percentile(boot, lo_q)), float(np.percentile(boot, 100.0 - lo_q)))
    ci = student_t_ci(contrasts, ci_level)

    p_signflip, floor = exact_permutation_p(rival, combined, paired=True, rng=rng)
    n_req = required_seeds(stat.d_eff, paired=True, alpha=alpha, power=power)
    # Conservative reading: the effect size at the pessimistic end of the interval, taking
    # `s_eff` as measured.  `min(abs(...))` of the two ends is the end nearest zero.
    edge = min(ci, key=abs)
    d_lo = edge / stat.s_eff if stat.s_eff > 0.0 else math.copysign(math.inf, edge or 1.0)

    # -- the floor guard (2026-08-14, after the first pilot) --------------------------------
    # Everything above measures the interaction against the *replicate* noise (seed spread and
    # Monte-Carlo error).  That is the wrong bar on its own, because it says nothing about
    # whether the score can resolve the values being combined.  `null_floor` is the score's own
    # resolution -- what it returns comparing truth against truth -- and two things make the
    # interaction unreadable however tight the replicate noise is:
    #
    #   * the additive prediction for the combined cell lies **below** the floor, so no method
    #     could attain it and a negative interaction is arithmetic rather than evidence;
    #   * a cell is already at or under the floor, so its score is a bound, not a measurement,
    #     and every contrast formed from it inherits that.
    #
    # Measured on the Experiment-2 pilot of 2026-08-14, which is why this exists: cells
    # (base, phys, mic, both) = (0.98979, 0.02573, 0.01002, 0.01746) against a floor of
    # 0.00855.  The log-additive prediction is 0.00026 -- **33x below the floor** -- so a
    # *perfect* combined cell landing exactly on the floor would still have scored
    # S_log = -3.49 against a noise-floor threshold of -0.362, i.e. "ANTAGONISTIC".  The rule
    # as first written could not tell real antagonism from floor saturation, and reported the
    # latter as the former with a tight confidence interval.
    prediction = (
        float(raw["phys"].mean() * raw["mic"].mean() / raw["base"].mean())
        if scale == "log"
        else float(raw["phys"].mean() + raw["mic"].mean() - raw["base"].mean())
    )
    worst = min(float(v.mean()) for v in raw.values())
    score_floor = max(float(null_floor), 0.0)
    limited = score_floor > 0.0 and (prediction <= score_floor or worst <= score_floor)

    return InteractionStat(
        scale=scale,
        contrasts=tuple(float(v) for v in contrasts),
        stat=stat,
        ci=ci,
        ci_bootstrap=ci_boot,
        ci_level=ci_level,
        p_signflip=p_signflip,
        min_attainable_p=floor,
        seeds_required=n_req,
        seeds_required_conservative=required_seeds(
            d_lo, paired=True, alpha=alpha, power=power
        ),
        n=n,
        null_floor=score_floor,
        additive_prediction=prediction,
        worst_cell=worst,
        floor_limited=limited,
    )


def closure_interaction(
    *,
    both: ArrayLike,
    phys_only: ArrayLike,
    mic_only: ArrayLike,
    baseline: ArrayLike,
    mc_stderrs: Mapping[str, ArrayLike] | None = None,
    null_floor: float = 0.0,
    ci_level: float = 1.0 - ALPHA,
    alpha: float = ALPHA,
    power: float = POWER,
    seed: int = 0,
) -> ClosureInteraction:
    """The §6 closure test: :func:`interaction_contrast` on both scales, plus the verdict.

    The ruling, in order:

    1. **SYNERGY** -- the primary (log) contrast clears :attr:`GapStat.noise_floor` **and**
       the raw contrast agrees in sign.  This is the only branch that supports §6's claim.
    2. **ANTAGONISTIC** -- the primary contrast clears the floor downward and raw agrees.
    3. **NULL** -- the primary contrast resolved, but the two scales disagree in sign.  No
       claim is made: see :class:`ClosureInteraction` for why each scale alone has a
       false-positive regime the other catches.
    4. **ADDITIVE** -- the interaction is inside the noise floor.  H0-closure is supported;
       physics and MIC contribute, but they do not *close*.  A registered outcome.

    Note the branch order.  The additive reading is decided by :attr:`InteractionStat.additive`
    -- i.e. by the noise floor -- and **never** by :func:`seed_band`.  ``required_seeds``
    returns ``None`` for a non-positive effect and ``seed_band(None)`` is ``"infeasible"``, so
    perfectly additive data reports the *infeasible* band; reading the band here would print
    "under-powered" for a result that is in fact cleanly resolved as additive.  The band
    remains available on each :class:`InteractionStat` for budgeting, which is its job.

    Args as :func:`interaction_contrast`, minus ``scale``.  Returns a :class:`ClosureInteraction`.

    Cell names here are the 2x2 factors; the paper and ``results/`` use the method names:
    ``baseline`` = NeuralSDE, ``phys_only`` = NeuralSDE+phys, ``mic_only`` = NeuralSDE+MIC,
    ``both`` = MPINeuralSDE.  ``scripts/build_workshop_table.py`` produces the paper's
    number (``paper/generated/table1.tex``, the closure column); ``scripts/sweep_report.py``
    is its human-readable stdout twin.
    """
    # A non-positive cell score cannot have a log, and -- more to the point -- a score at or
    # below zero is at or below ANY non-negative resolution floor, so the interaction is
    # unreadable for exactly the reason the floor guard exists. Detected here so the log scale
    # is never requested on it: the alternative is an exception that would take down a pilot
    # whose only fault is that two cells were indistinguishable.
    # The predicate must be EXACTLY the one `_log_scores` applies, or the two disagree and
    # the guard lets through cases that then raise. It tests **every seed**, not the mean:
    # a quartet can have a positive mean with one negative seed, and under this project's own
    # floor law N(0.0011, 0.0019) at n=5 that is the common case -- P(mean <= 0) = 0.097 but
    # P(any seed <= 0) = 0.808, so a mean-based guard misses **71%** of the cases it exists
    # for. `not np.all(x > 0)` rather than `min(x) <= 0` because NaN fails the former and
    # slips silently through the latter.
    cell_values = {"both": both, "phys": phys_only, "mic": mic_only, "base": baseline}
    saturated = {
        k: float(np.nanmin(np.asarray(v, dtype=np.float64)))
        for k, v in cell_values.items()
        if not np.all(np.asarray(v, dtype=np.float64) > 0.0)
    }
    scales = INTERACTION_SCALES if not saturated else ("raw",)

    by_scale = {
        s: interaction_contrast(
            both=both,
            phys_only=phys_only,
            mic_only=mic_only,
            baseline=baseline,
            mc_stderrs=mc_stderrs,
            scale=s,
            null_floor=null_floor,
            ci_level=ci_level,
            alpha=alpha,
            power=power,
            seed=seed,
        )
        for s in scales
    }
    primary = by_scale.get(PRIMARY_INTERACTION_SCALE) or by_scale["raw"]
    other = [v for k, v in by_scale.items() if k != PRIMARY_INTERACTION_SCALE]

    if saturated:
        worst = min(saturated.items(), key=lambda kv: kv[1])
        return ClosureInteraction(
            primary=primary, by_scale=by_scale, verdict="FLOOR_LIMITED",
            verdict_reason=(
                f"no closure verdict is admissible: cell {worst[0]!r} has a seed scoring "
                f"{worst[1]:.5g}, at or below zero (or non-finite). The energy distance "
                "is unbiased, so a "
                "non-positive value means that cell is indistinguishable from the truth at "
                "this sample size -- its score is a bound, not a measurement, and every "
                "contrast formed from it inherits that. The log scale is undefined here and "
                "was not computed. Raise the evaluation resolution."
            ),
        )
    if primary.floor_limited:
        # FIRST, ahead of every other branch.  The floor guard is about whether the numbers
        # being combined were measured at all; the synergy / antagonism / additive branches
        # all presuppose that they were.  Checked before them so a floor-saturated result
        # cannot acquire a direction -- which is exactly what happened on the 2026-08-14
        # pilot, where saturation was reported as ANTAGONISTIC with a tight interval.
        verdict, reason = "FLOOR_LIMITED", (
            f"no closure verdict is admissible: {primary.floor_reason}. The interaction is "
            f"reported (S={primary.s:.4g} on the {primary.scale} scale) but is NOT a finding "
            "about the method. Raise the score's resolution (more evaluation ICs or paths) or "
            "train longer so the cells separate from the floor, then re-read this rule."
        )
    elif primary.synergy:
        if all(v.s > 0.0 for v in other):
            verdict, reason = "SYNERGY", (
                f"{primary.scale}-scale S={primary.s:.4g} exceeds the noise floor "
                f"{primary.stat.noise_floor:.4g}, and every other scale agrees in sign"
            )
        else:
            verdict, reason = "NULL", (
                f"{primary.scale}-scale S={primary.s:.4g} clears the floor but the scales "
                f"disagree in sign ({', '.join(f'{v.scale}={v.s:.4g}' for v in other)}); a "
                "multiplicative effect reads as raw-scale antagonism and an additive one as "
                "log-scale synergy, so a disagreement is not a claim"
            )
    elif primary.antagonism:
        if all(v.s < 0.0 for v in other):
            verdict, reason = "ANTAGONISTIC", (
                f"{primary.scale}-scale S={primary.s:.4g} is below -{primary.stat.noise_floor:.4g} "
                "and every other scale agrees in sign"
            )
        else:
            verdict, reason = "NULL", (
                f"{primary.scale}-scale S={primary.s:.4g} clears the floor downward but the "
                f"scales disagree in sign "
                f"({', '.join(f'{v.scale}={v.s:.4g}' for v in other)})"
            )
    else:
        # The other scales are reported but do NOT override: a resolved primary is the
        # registered reading, and a large raw contrast beside a null log one is the expected
        # signature of a multiplicative effect (S_raw = -mu(1-A)(1-B)), not a contradiction.
        # Stating it is what stops a reader inferring antagonism from the raw column alone.
        verdict, reason = "ADDITIVE", (
            f"|S|={abs(primary.s):.4g} on the {primary.scale} scale is inside the noise floor "
            f"{primary.stat.noise_floor:.4g} (max of seed spread and Monte-Carlo error): the "
            "two ingredients are additive, which is registered null hypothesis H0-closure and "
            f"is a result. Other scales, reported not decisive: "
            f"{', '.join(f'{v.scale}={v.s:.4g}' for v in other)}"
        )

    return ClosureInteraction(
        primary=primary, by_scale=by_scale, verdict=verdict, verdict_reason=reason
    )


@dataclass(frozen=True)
class PowerResult:
    """Everything the pilot's go/no-go decision reads (module docstring for the maths).

    Attributes:
        cells: every cell keyed by label.
        rival: label of the *better* single-ingredient cell -- the one the combined cell
            must beat to win at all.  **Not** the closure test: see :attr:`interaction`.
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
        interaction: **the §6 closure test** -- the 2x2 difference-in-differences on both
            registered scales, with its verdict (:func:`closure_interaction`).  ``None`` only
            when ``baseline`` was not supplied, in which case the quartet is incomplete and
            no closure claim can be made from this result at all.  Every field above it
            concerns whether the combination *wins*; this one concerns whether it *closes*.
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
    interaction: ClosureInteraction | None = None
    notes: tuple[str, ...] = field(default_factory=tuple)

    def as_dict(self) -> dict[str, object]:
        """JSON-ready form for ``runs/<id>/verdict.json`` and the ledger (§8.1)."""
        out = asdict(self)
        out["cells"] = {k: asdict(v) for k, v in self.cells.items()}
        out["interaction"] = None if self.interaction is None else self.interaction.as_dict()
        return out


def compare_cells(
    *,
    both: ArrayLike,
    phys_only: ArrayLike,
    mic_only: ArrayLike,
    baseline: ArrayLike | None = None,
    mc_stderrs: Mapping[str, ArrayLike] | None = None,
    null_floor: float = 0.0,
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
        baseline: plain cell (both off).  **Required for the closure test.**  Until the
            2026-08-14 amendment this argument was recorded and then discarded, on the
            reasoning that §6's claim is about beating each *single ingredient* rather than
            the do-nothing baseline -- which is true of :attr:`PowerResult.gap` and is
            exactly why that quantity cannot distinguish closure from additivity.  The
            interaction contrast needs all four corners of the 2x2, so omitting ``baseline``
            now leaves :attr:`PowerResult.interaction` ``None`` and forfeits the closure
            verdict rather than silently answering a different question.
        mc_stderrs: optional per-cell, per-run Monte-Carlo standard errors, keyed by the
            same labels (``"both"``, ``"phys"``, ``"mic"``, ``"base"``).
        null_floor: the **score's own resolution** -- what it returns comparing truth against
            truth, as ``|value| + 2 * mc_stderr``.  Zero disables the guard.  Distinct from
            :attr:`GapStat.noise_floor`, which is replicate noise: a contrast can be far
            outside the replicate noise and still unreadable because the values it combines
            were never resolved.  See :class:`InteractionStat`'s floor guard.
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

    interaction: ClosureInteraction | None = None
    if baseline is None:
        notes.append(
            "no `baseline` cell was supplied, so the 2x2 is incomplete and NO closure "
            "verdict is reported. `gap` above answers whether the combination wins, not "
            "whether it closes: under pure additivity `gap` equals the weaker main effect "
            "and is strictly positive, so it cannot be read as evidence of an interaction."
        )
    else:
        interaction = closure_interaction(
            both=both,
            phys_only=phys_only,
            mic_only=mic_only,
            baseline=baseline,
            mc_stderrs=mc,
            null_floor=null_floor,
            alpha=alpha,
            power=power,
            seed=seed,
        )
        primary = interaction.primary
        notes.append(
            f"closure verdict {interaction.verdict}: {interaction.verdict_reason}. The "
            f"{primary.scale}-scale interaction is S={primary.s:.4g} with a Student-t "
            f"{primary.ci_level:.0%} interval ({primary.ci[0]:.4g}, {primary.ci[1]:.4g}); "
            f"the percentile bootstrap gives ({primary.ci_bootstrap[0]:.4g}, "
            f"{primary.ci_bootstrap[1]:.4g}) and under-covers at this n (83% measured at "
            "n=5 against a nominal 95%), so the t-interval is the primary reading."
        )
        if primary.min_attainable_p > alpha:
            notes.append(
                f"n={n}: the smallest two-sided sign-flip p the interaction can produce is "
                f"{primary.min_attainable_p:.4g} > alpha={alpha}, so significance is "
                "UNATTAINABLE at this seed count however large the effect. The verdict "
                "above is decided by the noise floor, not by `p_signflip`, which is an "
                f"audit column. Resolving the interaction at alpha needs >= "
                f"{primary.seeds_required if primary.seeds_required else '(effect <= 0)'} "
                "seeds (>= 6 for the p-value floor alone)."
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
        interaction=interaction,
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

    # -- the interaction contrast (2026-08-14 amendment) --------------------------------
    # 15. THE REGRESSION THAT DEFINES THE FIX.  On EXACTLY additive cells the superseded rule
    #     fires and the interaction does not.  The old gap is not "small": it equals the
    #     weaker main effect exactly, so no threshold on it could ever have separated the two
    #     cases.  This is the assertion a mutation reverting the rule must fail.
    mu, ea, eb = 1.0, -0.20, -0.10
    crn = np.array([0.0, 0.01, -0.01, 0.02, -0.02])  # common per-seed shift, i.e. real CRN
    add = {
        "baseline": mu + crn,
        "phys_only": mu + ea + crn,
        "mic_only": mu + eb + crn,
        "both": mu + ea + eb + crn,
    }
    old = compare_cells(
        both=add["both"], phys_only=add["phys_only"],
        mic_only=add["mic_only"], baseline=add["baseline"],
    )
    assert abs(old.gap - min(abs(ea), abs(eb))) < 1e-12, old.gap
    assert old.beats_seed_spread, "the superseded rule fires on zero-interaction data"
    assert old.interaction is not None and not old.interaction.supports_closure, old.interaction
    # 16. The identity that lets this reuse `paired_gap` verbatim: S == -mean(I), exactly.
    inter = (add["both"] - add["mic_only"]) - (add["phys_only"] - add["baseline"])
    assert abs(paired_gap(add["phys_only"] + add["mic_only"],
                          add["both"] + add["baseline"]).gap + float(inter.mean())) < 1e-12
    raw_add = interaction_contrast(
        scale="raw", both=add["both"], phys_only=add["phys_only"],
        mic_only=add["mic_only"], baseline=add["baseline"],
    )
    assert abs(raw_add.s) < 1e-12, raw_add.s  # exactly zero under additivity
    # 17. Sign convention, on a lower-is-better score: S > 0 is SYNERGY.  Non-vacuity: both
    #     branches must actually be reachable from the same fixture by moving `both` alone.
    syn = closure_interaction(
        both=add["both"] - 0.04, phys_only=add["phys_only"],
        mic_only=add["mic_only"], baseline=add["baseline"],
    )
    ant = closure_interaction(
        both=add["both"] + 0.04, phys_only=add["phys_only"],
        mic_only=add["mic_only"], baseline=add["baseline"],
    )
    assert (syn.verdict, ant.verdict) == ("SYNERGY", "ANTAGONISTIC"), (syn.verdict, ant.verdict)
    assert syn.primary.s > 0.0 > ant.primary.s, (syn.primary.s, ant.primary.s)
    assert syn.supports_closure and not ant.supports_closure
    # 18. The two-scale conjunction refuses BOTH one-scale false verdicts.  Fixtures are the
    #     worked examples in `ClosureInteraction`: a multiplicative truth reads as raw-scale
    #     antagonism (S_raw = -mu(1-A)(1-B) = -0.2) and an additive one as log-scale synergy
    #     (S_log = +1.0986).  Neither may produce a closure claim.
    jit = np.array([0.0, 1e-6, -1e-6, 2e-6, -2e-6])
    base_j, phys_j, mic_j = 1.0 + jit, 0.5 + jit, 0.6 + jit
    mult = closure_interaction(  # both = 1.0 * 0.5 * 0.6, purely multiplicative
        both=0.30 + jit, phys_only=phys_j, mic_only=mic_j, baseline=base_j)
    addv = closure_interaction(  # both = 1.0 - 0.5 - 0.4, purely additive
        both=0.10 + jit, phys_only=phys_j, mic_only=mic_j, baseline=base_j)
    assert abs(mult.by_scale["raw"].s + 0.2) < 1e-9, mult.by_scale["raw"].s
    assert abs(mult.by_scale["log"].s) < 1e-9, mult.by_scale["log"].s
    assert abs(addv.by_scale["raw"].s) < 1e-9, addv.by_scale["raw"].s
    assert abs(addv.by_scale["log"].s - 1.0986123) < 1e-6, addv.by_scale["log"].s
    assert not mult.supports_closure and not addv.supports_closure, (mult.verdict, addv.verdict)
    # 19. The seed cost is sqrt(2) in SD, independent of rho -- the reason the interaction is
    #     not free.  Closed form: Var(S) = 4 s^2 (1-rho), Var(gap) = 2 s^2 (1-rho).
    rng_ = np.random.default_rng(0)
    for rho in (0.0, 0.5, 0.9):
        common = rng_.standard_normal((40_000, 1)) * math.sqrt(rho)
        cell = common + rng_.standard_normal((40_000, 4)) * math.sqrt(1.0 - rho)
        sd_s = (cell[:, 1] + cell[:, 2] - cell[:, 0] - cell[:, 3]).std(ddof=1)
        sd_gap = (cell[:, 1] - cell[:, 0]).std(ddof=1)
        assert abs(sd_s / sd_gap - math.sqrt(2.0)) < 0.03, (rho, sd_s / sd_gap)
    # 20. The n=5 significance floor is REAL and is why no decision reads `p_signflip`:
    #     2^(1-5) = 0.0625 > ALPHA. Six seeds is the minimum at which alpha is attainable.
    assert abs(syn.primary.min_attainable_p - 0.0625) < 1e-15, syn.primary.min_attainable_p
    assert syn.primary.min_attainable_p > ALPHA, "n=5 cannot reach alpha; the gate must not use p"
    assert 2.0 ** (1 - 6) < ALPHA <= 2.0 ** (1 - 5)
    # 21. Student-t is the primary interval because the percentile bootstrap under-covers at
    #     n=5 (measured 83.0% against a nominal 95%).  Here: the t-interval must be the wider
    #     of the two on the same data, which is the direction that under-coverage implies.
    t_ci, b_ci = syn.primary.ci, syn.primary.ci_bootstrap
    assert t_ci[0] < b_ci[0] and t_ci[1] > b_ci[1], (t_ci, b_ci)
    lo_t, hi_t = student_t_ci([1.0, 2.0, 3.0, 4.0, 5.0])
    assert abs(0.5 * (lo_t + hi_t) - 3.0) < 1e-12 and hi_t - lo_t > 0.0, (lo_t, hi_t)
    # 22. THE `seed_band` TRAP: required_seeds(<=0) is None and seed_band(None) is
    #     "infeasible", so a cleanly-resolved ADDITIVE result reports the *infeasible* band.
    #     The verdict must come from the noise floor, never from the band.
    fat_mc = {k: [0.05] * 5 for k in ("both", "phys", "mic", "base")}
    flat = closure_interaction(
        both=add["both"], phys_only=add["phys_only"], mic_only=add["mic_only"],
        baseline=add["baseline"], mc_stderrs=fat_mc,
    )
    assert flat.verdict == "ADDITIVE", (flat.verdict, flat.primary.s)
    assert seed_band(flat.primary.seeds_required) == "infeasible", "the trap is still live"
    assert flat.primary.additive and not flat.primary.synergy and not flat.primary.antagonism
    # 23. The log scale REFUSES non-positive scores rather than clamping them.
    try:
        interaction_contrast(scale="log", baseline=[1.0, 1.0], phys_only=[1.0, 1.0],
                             mic_only=[1.0, 1.0], both=[0.0, 1.0])
    except ValueError:
        pass
    else:
        raise AssertionError("the log-scale interaction accepted a non-positive score")
    # 25. THE FLOOR GUARD, pinned on the data that motivated it: the Experiment-2 pilot of
    #     2026-08-14. Its four cells are far outside the replicate noise, so the rule as first
    #     written returned ANTAGONISTIC with a tight interval -- but the log-additive
    #     prediction (0.00026) is 33x BELOW the score's own null floor (0.00855), so the
    #     combined cell could not have attained it and the sign was arithmetic, not evidence.
    #     A *perfect* cell landing exactly on the floor still scores S_log = -3.49 against a
    #     noise-floor threshold of -0.362, which is the proof the old rule could not tell
    #     saturation from antagonism.
    exp2_m = {"base": 0.98979, "phys": 0.02573, "mic": 0.01002, "both": 0.01746}
    exp2_sd = {"base": 0.06247, "phys": 0.00211, "mic": 0.00220, "both": 0.00215}
    jitter = np.array([-1.0, 0.0, 1.0])
    exp2_cells = {k: exp2_m[k] + exp2_sd[k] * jitter for k in exp2_m}
    exp2_floor = abs(0.00265) + 2.0 * 0.00295
    unguarded = closure_interaction(
        both=exp2_cells["both"], phys_only=exp2_cells["phys"], mic_only=exp2_cells["mic"],
        baseline=exp2_cells["base"])
    guarded = closure_interaction(
        both=exp2_cells["both"], phys_only=exp2_cells["phys"], mic_only=exp2_cells["mic"],
        baseline=exp2_cells["base"], null_floor=exp2_floor)
    assert unguarded.verdict == "ANTAGONISTIC", unguarded.verdict
    assert guarded.verdict == "FLOOR_LIMITED", guarded.verdict
    assert not guarded.supports_closure and not unguarded.supports_closure
    # The guard must fire on the PREDICTION, and the reason must say so with the ratio.
    assert guarded.primary.additive_prediction < exp2_floor, guarded.primary
    assert "33x" in guarded.primary.floor_reason, guarded.primary.floor_reason
    # Non-vacuity in both directions: the guard must NOT fire when the cells are resolved,
    # or it would refuse every verdict and the rule would be dead rather than strict.
    assert closure_interaction(
        both=add["both"] - 0.04, phys_only=add["phys_only"], mic_only=add["mic_only"],
        baseline=add["baseline"], null_floor=1e-6).verdict == "SYNERGY"
    # ...and a floor of zero disables it, so every pre-2026-08-14 caller is unchanged.
    assert closure_interaction(
        both=exp2_cells["both"], phys_only=exp2_cells["phys"], mic_only=exp2_cells["mic"],
        baseline=exp2_cells["base"], null_floor=0.0).verdict == "ANTAGONISTIC"
    # 24. An incomplete quartet forfeits the verdict instead of answering a different question.
    assert compare_cells(both=add["both"], phys_only=add["phys_only"],
                         mic_only=add["mic_only"]).interaction is None
    print("OK -- power.py self-test passed")


if __name__ == "__main__":  # pragma: no cover
    _selftest()
