r"""Axis 3a -- rare events: mean first passage time, Kramers escape rate, committor.

Paper section: §6 axis 3a, §5 Tier 1 (the 2D coupled double well), §9 ("metric gaming").

**Why these are the sharpest numbers in the paper.**  Every other axis is at least
adjacent to something a loss function sees: CRPS is close to the data term, the invariant
density is close to the stationary-measure physics anchor (§4 F11 v), W2 on marginals is
close to a Sinkhorn data loss.  MFPT, the escape rate and the committor are not.  They are
functionals of the *exit* behaviour of the learned generator, they are exponentially
sensitive to the drift near the saddle -- ``k ~ exp(-2\Delta V/\sigma^2)`` -- and they are
in **no** training objective in this repository.  A model that has memorised the training
paths can reproduce marginals to three digits and still be an order of magnitude wrong on
MFPT, because getting MFPT right requires the barrier region, which the data almost never
visits.  That exponential sensitivity cuts both ways and must be stated when the numbers
are reported: a 10% error in the effective barrier height at ``2\Delta V/\sigma^2 = 5``
is a factor ``e^{0.5} = 1.65`` in the rate, so *relative* error on a rate is the honest
unit and a factor-of-two agreement is a real result, not a sloppy one.

Shapes follow ``core.protocols`` Convention 1: ``paths`` is ``(T, B, D)`` and ``ts`` is
``(T,)``.  Basins and target sets are supplied as predicates ``(T, B, D) -> (T, B)`` of
dtype ``bool``, so the same code serves the 1-D double well (``x < -1``), the 2-D coupled
double well of §5 Tier 1 (a ball around ``(-1/4, -1/4)``, or a half-space in the reaction
coordinate ``x_1 + x_2``) and anything else, with no special cases.

These are plain functions, and they **do** satisfy :class:`~mpinde.core.protocols.Metric`
(``isinstance(mfpt, Metric)`` is ``True``): the protocol was reduced to the call signature
alone, so the metric's *name* is the key it is registered under in
:data:`mpinde.metrics.METRICS` rather than a second, separately-drifting attribute.  Adding
a public ``-> MetricResult`` function here without registering it fails
``mpinde.metrics._selfcheck``.

===============================================================================
NUMERICAL-CONVENTION NOTES.  All three bite; none is optional reading.
===============================================================================

1. **Censoring is not missing data.**  A path that has not crossed by the end of the
   simulation window is a *right-censored* observation: it tells you "the first passage
   time exceeds ``T_max``", which is information.  Dropping those paths and averaging the
   rest estimates ``E[tau | tau <= T_max]``, which is biased **downward**, arbitrarily so
   -- in the metastable regime that matters (``MFPT >> T_max``) almost every path is
   censored, and the naive mean converges to roughly ``T_max/2`` no matter what the true
   MFPT is.  :func:`mfpt` therefore uses the censored-data MLE, see its docstring.

2. **Two discretisation effects fight, and the net sign is not universal -- measure it.**
   Do not assume a direction; the obvious argument gets it wrong.

   * *Detection* (biases MFPT **up**).  A crossing is seen only if the process is inside
     the target set *at a grid point*; excursions that enter and leave between grid points
     are missed.  This is the classic barrier-shift correction -- sampling at spacing
     ``dt`` behaves like a boundary displaced outward by ``0.5826 * sigma * sqrt(dt)``
     (Broadie, Glasserman & Kou 1997, *Math. Finance* 7:325-349).  It is strong when the
     target boundary sits where the process lingers (at the saddle) and weak when the
     boundary is deep inside the target basin, where the drift pushes inward and a
     sub-step round trip is unlikely -- so this term is entangled with note 3.
     :func:`bgk_shift` is the correction and :func:`level_target` applies it; **build every
     reported target set with** :func:`level_target`, see its docstring for the measured
     size of the bias it removes (tens of per cent at a saddle-adjacent boundary).
   * *Integration* (typically biases MFPT **down**).  Euler-Maruyama has an ``O(dt)`` bias
     in the law itself, in particular in the invariant measure, which acts like a small
     increase in effective temperature.  Because the rate depends on the barrier
     *exponentially*, ``k ~ exp(-2\Delta V/\sigma^2)``, an ``O(dt)`` shift in the effective
     barrier is an ``O(dt)`` shift in an exponent and is amplified into a much larger
     change in the rate.  This is why a rate is a far more brutal test of a solver than a
     trajectory error is.

   Measured on the 1-D rig ``V = (x^2-1)^2/4``, ``sigma = 0.4``, start ``x = +1``, target
   ``x <= -1`` (min-to-min, so the *detection* term is suppressed by note 3), 3000 paths,
   horizon 300, against the exact quadrature value ``120.01``:

   ==========  =====================  =================
   ``dt``      MFPT (censored MLE)    ratio to exact
   ==========  =====================  =================
   8e-3        116.03 +- 2.19         0.967
   2e-3        122.91 +- 2.34         1.024
   5e-4        121.02 +- 2.30         1.008
   ==========  =====================  =================

   The *integration* term dominates here -- the coarsest grid is ~3% **low**, not high --
   because the target sits deep in the far basin, which suppresses the detection term.
   The two finer grids agree with the exact answer within Monte-Carlo error.  Report ``dt``
   with every rate, and converge in ``dt`` rather than trusting one grid: §9's
   "discretisation artefact" attack is exactly a re-run at finer ``dt``, and for this
   family of metrics it is not a formality.

   Re-measured this session with the *monitoring* interval decoupled from the solver step
   (Euler-Maruyama at ``dt_solver = 2e-3``, first passage read off a coarser grid
   ``dt_obs``), so the detection term is isolated from the integration term.  Same well,
   ``sigma = 0.35``, start ``x = +1``, 4096 paths, target at the **saddle** ``x <= 0``,
   exact quadrature ``147.089``:

   ==========  ====================  =============  ====================  =============
   ``dt_obs``  raw ``x <= 0``        rel. error     via ``level_target``  rel. error
   ==========  ====================  =============  ====================  =============
   0.01        158.12 +- 2.57        +7.5%          149.52 +- 2.42        +1.7%
   0.04        166.74 +- 2.73        +13.4%         150.17 +- 2.43        +2.1%
   0.16        182.92 +- 3.03        +24.4%         147.28 +- 2.38        +0.1%
   ==========  ====================  =============  ====================  =============

   The raw column is 4.3, 7.2 and 11.8 standard errors high; the corrected column is inside
   1.3 everywhere.  The bias is ``O(sqrt(dt_obs))``, so halving ``dt_obs`` -- which costs 2x
   the steps -- only removes 29% of it: it has to be corrected, not out-resolved.  The same
   sweep with the target at the far minimum ``x <= -1`` moves the estimate by 0.36% at most
   (raw +1.41/+1.45/+1.68% at the three ``dt_obs``, corrected +1.25/+1.35/+1.32%, every one
   inside 1.0 sigma of the quadrature ``299.702``), which is note 3 in numbers: *where* the
   boundary sits decides whether this term matters at all.

3. **Where the target set is placed changes the answer by a factor of ~2.**  For a
   symmetric 1-D double well, the mean first passage time from one minimum to the *other
   minimum* is ``1/k`` with ``k`` the Kramers rate; the mean first passage time from the
   minimum to the *barrier top* is about ``1/(2k)``, because only half the Gaussian peak
   at the saddle lies inside the integration range.  :func:`kramers_rate_1d` returns the
   min-to-min convention.  A cross-check that puts the target at the saddle and compares
   against the min-to-min formula will be off by 2 and look like a bug in the model.

References
----------
Broadie, Glasserman & Kou (1997), "A continuity correction for discrete barrier options",
    *Math. Finance* 7(4):325-349 -- the ``beta sigma sqrt(dt)`` barrier shift of
    :func:`bgk_shift`, with ``beta = -zeta(1/2)/sqrt(2 pi)``; the constant itself is
    Siegmund (1979), *Adv. Appl. Probab.* 11:701-719 (the expected overshoot of a random
    walk over a level, Chernoff 1965 / Siegmund's corrected diffusion approximation).
Kramers (1940), *Physica* 7:284-304; Hanggi, Talkner & Borkovec (1990),
    "Reaction-rate theory: fifty years after Kramers", *Rev. Mod. Phys.* 62:251-341 --
    the escape-rate asymptotics and their validity range.
Gardiner, *Handbook of Stochastic Methods*, 3rd ed., §5.5.3 -- the exact 1-D MFPT double
    quadrature that :func:`kramers_rate_1d` is the steepest-descent limit of.
Kalbfleisch & Prentice (2002), *The Statistical Analysis of Failure Time Data*, §3.5 --
    the exponential MLE under Type-I right censoring used by :func:`mfpt`.
E & Vanden-Eijnden (2010), "Transition-path theory", *Annu. Rev. Phys. Chem.* 61:391-420 --
    the committor and its role as the reaction coordinate.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
from torch import Tensor

from mpinde.core.protocols import MetricResult

__all__ = [
    "BGK_BETA",
    "SetPredicate",
    "bgk_shift",
    "committor",
    "escape_rate",
    "first_passage_times",
    "kramers_rate_1d",
    "level_target",
    "mfpt",
]

#: Predicate marking membership of a set: ``(T, B, D) -> (T, B)`` bool.
SetPredicate = Callable[[Tensor], Tensor]

#: Siegmund's constant ``beta = -\zeta(1/2)/\sqrt{2\pi} = 0.5825971579...``, the expected
#: overshoot (in units of the per-step standard deviation) of a mean-zero random walk over a
#: level it crosses.  Verified against ``scipy.special.zeta`` in :func:`_selfcheck`.
BGK_BETA = 0.5825971579


def bgk_shift(sigma: float, dt_obs: float) -> float:
    r"""Broadie-Glasserman-Kou continuity correction ``beta * sigma * sqrt(dt_obs)``.

    A boundary monitored on a grid of spacing ``dt_obs`` is crossed **later** than the same
    boundary monitored continuously, because excursions that enter and leave the target set
    between two grid points are never seen.  To first order the discretely monitored process
    behaves like the continuously monitored one with the boundary displaced *outward* (away
    from the source, into the target) by

    .. math::
        \Delta \;=\; \beta\,\sigma\,\sqrt{\Delta t_{\mathrm{obs}}},
        \qquad
        \beta \;=\; -\frac{\zeta(1/2)}{\sqrt{2\pi}} \;=\; 0.5825971579\ldots

    (Broadie, Glasserman & Kou 1997, Theorem 1; ``beta`` is Siegmund's expected-overshoot
    constant, Siegmund 1979).  So to *recover* the continuous-monitoring answer from grid
    data one moves the detection boundary the other way, **toward the source**, by ``Delta``
    -- which is what :func:`level_target` does.

    Two things this is not:

    * It is **not** an Euler-Maruyama correction.  It is a property of *observing* a
      continuous path on a grid and survives exact simulation; it is separate from, and
      typically an order of magnitude larger than, the ``O(dt)`` integration bias
      (convention note 2).  ``dt_obs`` is the interval at which the paths were **stored**,
      which need not equal the solver step.
    * It is **not** ``O(dt_obs)``.  The ``sqrt`` is the point: refining ``dt_obs`` by 2
      doubles the cost and removes only ``1 - 1/\sqrt2 = 29\%`` of the bias.  Out-resolving
      it is not a strategy.

    Args:
        sigma: noise amplitude **of the crossing coordinate**, in ``sigma dW`` (Ito;
            additive noise here, so the Ito/Stratonovich distinction does not arise -- but
            for a state-dependent ``g`` use its value *at the boundary*, since the
            correction is local, and see :func:`level_target` for the projected case).
        dt_obs: monitoring interval, ``>= 0``.  ``0`` means continuous monitoring and
            returns ``0``: an explicit, greppable declaration that no correction is due.

    Returns:
        ``Delta >= 0`` in the units of the crossing coordinate.

    Validity: first order in ``sqrt(dt_obs)``.  It assumes the boundary is locally flat on
    the scale of ``sigma sqrt(dt_obs)`` and that the drift is negligible over one monitoring
    interval; both fail if ``dt_obs`` is a sizeable fraction of the relaxation time
    ``1/|V''|`` at the boundary.  Measured accuracy on the double well is in the
    :func:`level_target` docstring.
    """
    if sigma <= 0.0:
        raise ValueError(f"sigma must be > 0, got {sigma}")
    if dt_obs < 0.0:
        raise ValueError(f"dt_obs must be >= 0, got {dt_obs}")
    return BGK_BETA * sigma * math.sqrt(dt_obs)


def level_target(
    coord: Callable[[Tensor], Tensor],
    level: float,
    *,
    above: bool,
    sigma: float,
    dt_obs: float,
) -> SetPredicate:
    r"""Continuity-corrected target set ``{coord(z) >= level}`` (or ``<=``).

    This is the sanctioned way to build the ``in_target`` argument of
    :func:`first_passage_times` and the two sets of :func:`committor`: it moves the
    *detection* boundary toward the source by :func:`bgk_shift`, so that a first passage
    time read off a grid of spacing ``dt_obs`` estimates the **continuous-monitoring**
    quantity that the theory (Kramers, Gardiner's quadrature, the committor BVP) predicts.
    A hand-written ``lambda z: z[..., 0] <= b`` does not, and the resulting MFPT is biased
    high by tens of per cent whenever the boundary sits where the process lingers.

    .. math::
        \text{detect at } b_{\text{eff}} =
        \begin{cases} b - \Delta & (\texttt{above=True}) \\ b + \Delta & (\texttt{above=False})
        \end{cases},
        \qquad \Delta = \beta\,\sigma\sqrt{\Delta t_{\mathrm{obs}}} .

    Measured, this session, on ``V = (x^2-1)^2/4``, ``sigma = 0.35``, start ``x = +1``,
    target ``x <= 0`` (the saddle -- the worst case, and the §5 Tier-1 geometry), 4096
    paths, Euler-Maruyama at ``dt_solver = 2e-3``, exact quadrature ``147.089``:

    ==========  ==================  ==================
    ``dt_obs``  raw predicate       ``level_target``
    ==========  ==================  ==================
    0.01        +7.5%  (+4.3 s.e.)  +1.7%  (+1.0 s.e.)
    0.04        +13.4% (+7.2 s.e.)  +2.1%  (+1.3 s.e.)
    0.16        +24.4% (+11.8 s.e.) +0.1%  (+0.1 s.e.)
    ==========  ==================  ==================

    Args:
        coord: reaction coordinate, ``(T, B, D) -> (T, B)``.  ``lambda z: z[..., 0]`` for a
            level crossing in one component; ``lambda z: z[..., 0] + z[..., 1]`` for the §5
            Tier-1 half-space; ``lambda z: -(z - c).norm(dim=-1)`` with ``level = -r`` and
            ``above=True`` for a ball of radius ``r`` about ``c`` (the correction then
            shrinks the radius, which is the right leading-order answer for any smooth
            boundary).
        level: the boundary value ``b`` of the *uncorrected*, continuous-monitoring set.
        above: ``True`` for ``{coord >= b}``, ``False`` for ``{coord <= b}``.
        sigma: noise amplitude **of the coordinate process**, not of the state.  For
            ``coord(z) = w . z`` under isotropic ``sigma_z`` this is ``|w| sigma_z``; for a
            general ``g`` it is ``|grad coord^T g|`` evaluated at the boundary.  Getting
            this wrong scales the correction but not its sign, so the residual bias stays
            smaller than doing nothing.
        dt_obs: spacing of the grid the paths are **stored** on -- ``ts[1] - ts[0]``, not the
            solver step.  Pass ``0.0`` to declare continuous monitoring and disable the
            correction.

    Returns:
        A :data:`SetPredicate` ready for :func:`first_passage_times` / :func:`committor`.

    Raises:
        ValueError: from :func:`bgk_shift` on a non-positive ``sigma`` or negative
            ``dt_obs``; and at call time if ``coord`` does not return ``(T, B)``.
    """
    shift = bgk_shift(sigma, dt_obs)
    b_eff = level - shift if above else level + shift

    def predicate(paths: Tensor) -> Tensor:
        c = coord(paths)
        if c.shape != paths.shape[:2]:
            raise ValueError(
                f"coord must return (T, B) = {tuple(paths.shape[:2])}, got {tuple(c.shape)}"
            )
        return c >= b_eff if above else c <= b_eff

    return predicate


def _first_hit_index(hit: Tensor) -> tuple[Tensor, Tensor]:
    """First ``True`` index along time for each path.

    Args:
        hit: ``(T, B)`` bool.

    Returns:
        ``(idx, ever)`` with ``idx`` ``(B,)`` long -- the first hitting index, or ``T``
        (one past the end, a sentinel that orders correctly against any real index) for
        paths that never hit -- and ``ever`` ``(B,)`` bool.
    """
    t_len = hit.shape[0]
    ever = hit.any(dim=0)
    # argmax on a bool tensor returns the first True; it returns 0 when there is no True,
    # which is why `ever` gates the sentinel rather than the index being trusted directly.
    idx = hit.to(torch.uint8).argmax(dim=0)
    return torch.where(ever, idx, torch.full_like(idx, t_len)), ever


def first_passage_times(
    paths: Tensor,
    ts: Tensor,
    in_target: SetPredicate,
) -> tuple[Tensor, Tensor]:
    r"""Right-censored first passage times of each path into ``in_target``.

    .. math::
        \tau_b = \inf\{ t \ge t_0 : z_b(t) \in A \}

    observed on the grid ``ts`` and censored at ``ts[-1]``.

    ``ts`` is the **monitoring** grid: the set membership is only ever tested at these
    points, so first passage is detected late by the ``O(sqrt(ts[1]-ts[0]))`` amount of
    :func:`bgk_shift`.  Build ``in_target`` with :func:`level_target` -- which absorbs that
    shift into the boundary -- for any number that will be reported.  A raw predicate is
    still accepted, because a raw predicate is the right input when the *reference* carries
    the correction instead (the analytic cross-check in ``tests/test_gate1_ou.py`` shifts
    the exact quadrature rather than the estimator); it is the wrong input everywhere else.

    Args:
        paths: ``(T, B, D)``.
        ts: ``(T,)``, strictly increasing; ``ts[0]`` is the time of ``paths[0]``.
        in_target: predicate ``(T, B, D) -> (T, B)`` bool, normally from
            :func:`level_target`.

    Returns:
        ``(times, observed)``:

        * ``times`` ``(B,)`` -- ``tau_b - ts[0]`` for a path that entered the set, and the
          full window ``ts[-1] - ts[0]`` for one that did not.  **Elapsed** time, so the
          value is a duration regardless of ``t0``.
        * ``observed`` ``(B,)`` bool -- ``True`` for an event, ``False`` for a
          right-censored observation.  Both must be passed on to :func:`mfpt`; see
          convention note 1.

    Raises:
        ValueError: if any path starts inside the target set.  A zero first passage time
            is not a rare event, it is a mis-specified initial condition, and a single one
            drags an MFPT estimate down without any other symptom.
    """
    if paths.ndim != 3:
        raise ValueError(f"paths must be (T, B, D), got {tuple(paths.shape)}")
    if ts.ndim != 1 or ts.shape[0] != paths.shape[0]:
        raise ValueError(f"ts must be (T,) matching paths, got {tuple(ts.shape)}")
    if paths.shape[0] < 2:
        raise ValueError("need at least 2 time points")
    if not bool((ts[1:] > ts[:-1]).all()):
        raise ValueError("ts must be strictly increasing")

    hit = in_target(paths)
    if hit.shape != paths.shape[:2] or hit.dtype != torch.bool:
        raise ValueError(
            f"in_target must return a bool tensor of shape {tuple(paths.shape[:2])}, got "
            f"{tuple(hit.shape)} of dtype {hit.dtype}"
        )
    if bool(hit[0].any()):
        n_bad = int(hit[0].sum())
        raise ValueError(
            f"{n_bad} path(s) start inside the target set: first passage time would be 0. "
            "Start the paths in the source basin."
        )

    idx, observed = _first_hit_index(hit)
    horizon = ts[-1] - ts[0]
    elapsed = ts[idx.clamp_max(ts.shape[0] - 1)] - ts[0]
    return torch.where(observed, elapsed, horizon.expand_as(elapsed)), observed


def mfpt(times: Tensor, observed: Tensor) -> MetricResult:
    r"""Mean first passage time from right-censored data (exponential MLE).

    Estimator.  Assume the first passage time is exponential with rate ``lambda`` -- the
    defining property of the metastable / Kramers regime, where the process equilibrates
    inside the well far faster than it escapes, so escape is memoryless.  Under Type-I
    right censoring the log-likelihood is

    .. math::
        \ell(\lambda) = d \log \lambda - \lambda \sum_b t_b ,

    where ``d = \#\{observed\}`` and ``t_b`` is the observed time for **every** path
    (crossing time for an event, horizon for a censored path -- the censored paths enter
    through the exposure sum, which is exactly how their information is used).  Hence

    .. math::
        \hat\lambda = \frac{d}{\sum_b t_b}, \qquad
        \widehat{\mathrm{MFPT}} = \hat\lambda^{-1} = \frac{\sum_b t_b}{d} .

    This is the total time at risk divided by the number of events -- the "occurrence /
    exposure" rate estimator (Kalbfleisch & Prentice 2002, §3.5).

    ``mc_stderr``.  The observed Fisher information is ``d/\lambda^2``, so
    ``Var(\hat\lambda) \approx \lambda^2/d`` and, by the delta method,
    ``se(\mathrm{MFPT}) = \mathrm{MFPT}/\sqrt{d}``.  Note the ``d``: the error bar is set
    by the number of **events**, not the number of paths.  Ten thousand paths with three
    crossings give a 58% standard error.

    Why not Kaplan-Meier.  KM is non-parametric and makes no exponentiality assumption, but
    its restricted mean survival time can only integrate out to the last observed event; in
    the metastable regime the survival curve is still near 1 at the horizon, so KM's mean
    is a severe *lower bound* rather than an estimate.  The exponential fit extrapolates
    past the horizon, which is precisely the thing that has to happen when
    ``MFPT >> T_max``.  The price is the assumption, and its failure mode is stated below.

    Bias.
        * **Model bias, downward, from non-exponentiality.**  Real first passage times have
          a short-time transient (the time to equilibrate inside the well and to commit
          across the saddle) during which the hazard is below its asymptotic value, so the
          true survival function is *above* the fitted exponential at short times.  Fitting
          a pure exponential over a window that is not long compared with that transient
          therefore over-counts early events and **underestimates** the MFPT.  Guard by
          checking that the MFPT comes out large compared with the well relaxation time
          ``1/V''(x_min)``, and by confirming the estimate is stable when the horizon is
          doubled.
        * **Discretisation bias, sign not universal.**  Convention note 2 in the module
          docstring; converge in ``dt`` rather than assuming a direction.  The *detection*
          half of it is removed at source by building the target set with
          :func:`level_target`; measured, that is worth up to 24% on this estimator (see
          that docstring).  The remaining ``O(dt_solver)`` integration half is not corrected
          here and still has to be converged in.
        * **No bias from censoring.**  That is the whole point of the estimator; dropping
          censored paths instead is the downward bias of convention note 1.

    Raises:
        ValueError: if no path ever crossed.  With ``d = 0`` the MFPT is not identified --
          the likelihood is monotone in ``lambda`` and the data support only the one-sided
          bound ``MFPT > sum(times) / 1`` (a 63% one-sided lower confidence bound).
          Reporting anything else would be fabricating a number out of zero events.
    """
    if times.shape != observed.shape:
        raise ValueError(
            f"times {tuple(times.shape)} and observed {tuple(observed.shape)} must match"
        )
    if observed.dtype != torch.bool:
        raise ValueError(f"observed must be bool, got {observed.dtype}")
    if times.numel() == 0:
        raise ValueError("no paths supplied")
    if bool((times < 0).any()):
        raise ValueError("first passage times must be non-negative")

    n_events = int(observed.sum())
    if n_events == 0:
        lower = float(times.to(torch.float64).sum())
        raise ValueError(
            "no path crossed within the horizon: MFPT is not identified. The data support "
            f"only the one-sided bound MFPT > {lower:.4g} (total exposure). Lengthen the "
            "horizon or raise sigma."
        )

    exposure = float(times.to(torch.float64).sum())
    value = exposure / n_events
    return MetricResult(
        value=value,
        mc_stderr=value / math.sqrt(n_events),
        n_samples=int(times.numel()),
    )


def escape_rate(times: Tensor, observed: Tensor) -> MetricResult:
    r"""Escape rate ``k = 1/\mathrm{MFPT}`` from the same right-censored data.

    Reported alongside the MFPT because §6 quotes the Kramers *rate* and because the rate
    is what :func:`kramers_rate_1d` predicts, but it carries no independent information:
    it is the reciprocal of :func:`mfpt`.  The *relative* error bar is identical
    (``se/value = 1/sqrt(d)`` for both), which is the invariant worth quoting -- an
    exponentially-sensitive quantity should always be compared in relative terms.

    ``mc_stderr`` is the delta-method transform ``se(k) = k/\sqrt{d}``, with ``d`` the
    number of events; ``n_samples`` is the number of paths, as for :func:`mfpt`.
    """
    m = mfpt(times, observed)
    n_events = int(observed.sum())
    rate = 1.0 / m.value
    return MetricResult(
        value=rate, mc_stderr=rate / math.sqrt(n_events), n_samples=m.n_samples
    )


def kramers_rate_1d(
    barrier: float,
    curv_well: float,
    curv_saddle: float,
    sigma: float,
) -> float:
    r"""Kramers' asymptotic escape rate for a 1-D overdamped double well.

    For ``dx = -V'(x)\,dt + \sigma\,dW`` (Ito; additive noise, so Ito and Stratonovich
    coincide and the convention does not matter here) the diffusion coefficient is
    ``D = \sigma^2/2``, and steepest descent on Gardiner's exact double quadrature

    .. math::
        \mathrm{MFPT}(a \to b) = \frac{1}{D}\int_a^b\!dy\, e^{V(y)/D}
                                 \int_{-\infty}^{y}\!dz\, e^{-V(z)/D}

    gives, with ``a`` the well minimum, ``b`` the *other* minimum and the barrier at
    ``x_s`` between them,

    .. math::
        k = \frac{\sqrt{V''(x_{\min})\,|V''(x_s)|}}{2\pi}
            \exp\!\Big(\!-\frac{\Delta V}{D}\Big)
          = \frac{\sqrt{V''(x_{\min})\,|V''(x_s)|}}{2\pi}
            \exp\!\Big(\!-\frac{2\,\Delta V}{\sigma^2}\Big),
        \qquad \mathrm{MFPT} = 1/k .

    Note the ``2`` in the exponent: it is the ``D = \sigma^2/2`` conversion, and dropping
    it is the single most common error in applying this formula to an SDE written with
    ``\sigma\,dW`` rather than ``\sqrt{2D}\,dW``.

    Args:
        barrier: ``\Delta V = V(x_s) - V(x_{\min})``, strictly positive.
        curv_well: ``V''(x_{\min}) > 0``.
        curv_saddle: ``V''(x_s)``; the magnitude is used, so either sign is accepted.
        sigma: additive noise amplitude in ``\sigma\,dW``.

    Returns:
        The rate ``k``.  ``1/k`` is the mean first passage time **minimum to minimum**
        (convention note 3); the mean first passage time minimum to *barrier top* is about
        ``1/(2k)``.

    Validity.
        Asymptotic as ``\Delta V/D = 2\Delta V/\sigma^2 \to \infty``.  The correction is
        ``O(D/\Delta V)`` (Hanggi et al. 1990, §IV): expect a few per cent at
        ``2\Delta V/\sigma^2 \gtrsim 10``, tens of per cent around 3-5, and no meaningful
        agreement below ~2, where there is no metastability and the exponential model
        behind :func:`mfpt` also fails.  This is a *cross-check*, not ground truth; the
        ground truth is the exact double quadrature above.

        Quantified, on ``V = (x^2-1)^2/4`` (``\Delta V = 1/4``, ``V''(\pm1) = 2``,
        ``V''(0) = -1``), min-to-min, this formula against that quadrature:

        =========  =====================  ==================  =====================
        ``sigma``  ``2\Delta V/\sigma^2``  ``1/k`` / quadrature  deficit / ``D/\Delta V``
        =========  =====================  ==================  =====================
        0.50       2.000                  0.8000              0.400
        0.40       3.125                  0.8426              0.492
        0.35       4.082                  0.8782              0.497
        0.30       5.556                  0.9153              0.470
        0.25       8.000                  0.9460              0.432
        0.20       12.500                 0.9676              0.405
        =========  =====================  ==================  =====================

        The last column is the whole content of "the correction is ``O(D/\Delta V)``": the
        deficit is ``\approx 0.45\, D/\Delta V`` across a factor of 6 in ``D/\Delta V``, so
        ``|1 - k/k_{\text{exact}}| < D/\Delta V`` is a bound you may rely on and
        ``2\Delta V/\sigma^2`` is the only number that decides how far off you are.  A
        simulation cross-check at ``sigma = 0.30`` (4096 paths, Euler-Maruyama
        ``dt = 2e-3``, ``dt_obs = 0.01``, horizon 500, censored MLE) gave
        ``1278.6 +- 35.1``: 0.65 s.e. from the quadrature ``1255.5``, and ``+11.3%`` /
        3.7 s.e. from this formula's ``1149.2``, against the ``+9.3%`` the table above
        predicts for that ``sigma``.  The asymptotic error is a *bias*, not noise, and at
        ``2\Delta V/\sigma^2 = 5.6`` it is three times the Monte-Carlo error bar.

    Not implemented: the multidimensional generalisation.  Langer's rate replaces the two
    curvatures with ``|\det \mathrm{Hess}\,V(x_{\min})|^{1/2} / |\det \mathrm{Hess}\,V(x_s)|^{1/2}``
    times the unstable eigenvalue at the saddle.  The §5 Tier-1 2-D well needs that form,
    not this one.
    """
    if barrier <= 0:
        raise ValueError(f"barrier must be > 0, got {barrier}")
    if curv_well <= 0:
        raise ValueError(f"curv_well must be > 0 at a minimum, got {curv_well}")
    if curv_saddle == 0:
        raise ValueError("curv_saddle must be non-zero")
    if sigma <= 0:
        raise ValueError(f"sigma must be > 0, got {sigma}")
    prefactor = math.sqrt(curv_well * abs(curv_saddle)) / (2.0 * math.pi)
    return prefactor * math.exp(-2.0 * barrier / sigma**2)


def committor(
    paths: Tensor,
    in_a: SetPredicate,
    in_b: SetPredicate,
) -> MetricResult:
    r"""Committor ``q(x) = P(\tau_B < \tau_A \mid z_0 = x)`` from an ensemble of paths.

    The committor is the solution of the backward Kolmogorov boundary value problem
    ``\mathcal{L}q = 0`` on the complement of ``A \cup B`` with ``q|_A = 0``, ``q|_B = 1``,
    where ``\mathcal{L} = f\cdot\nabla + \tfrac12\mathrm{tr}(gg^\top\nabla^2)`` is the Ito
    generator (E & Vanden-Eijnden 2010).  It is the exact reaction coordinate: the
    ``q = 1/2`` isosurface is the transition state.  Estimating it from paths needs no
    density estimate and no solve -- just which set each path hits first -- which makes it
    a direct, assumption-free probe of the learned generator near the saddle, the region
    the data does not cover.

    Estimator: ``\hat q = n_B / (n_A + n_B)``, over the paths that committed to one set or
    the other within the window.  Binomial standard error ``\sqrt{q(1-q)/n}``.

    Args:
        paths: ``(T, B, D)``.  All paths are assumed to start at the same ``x`` -- the
            point the returned committor is *for*.  This is not checked, so that a caller
            can deliberately estimate an occupation-weighted average.
        in_a, in_b: predicates ``(T, B, D) -> (T, B)`` bool for the two metastable sets.

    Returns:
        ``value`` = ``\hat q``, ``n_samples`` = the number of **committed** paths.

    Bias -- the undecided paths.
        Paths that reach neither set within the window are dropped.  ``n_samples`` is the
        number kept, so the drop rate is visible in the result: compare it against
        ``paths.shape[1]``.  Dropping is *not* missing-at-random -- an undecided path is
        one that lingered near the saddle, where ``q \approx 1/2`` -- so a short window
        biases ``\hat q`` **away from 1/2**, toward whichever set is nearer to ``x``.  The
        window must be long compared with the commitment time (short, ``O(1/|V''(x_s)|)``)
        but may be far shorter than the MFPT, which is why committor estimation is cheap
        where MFPT estimation is not.  Paths that enter both sets at the same grid index
        are also counted as undecided; that only happens if the sets overlap or the grid is
        too coarse to resolve the crossing, and either is a caller error worth seeing as a
        drop in ``n_samples``.

    Raises:
        ValueError: if no path committed, or if ``A`` and ``B`` overlap at ``t = 0``.
    """
    if paths.ndim != 3:
        raise ValueError(f"paths must be (T, B, D), got {tuple(paths.shape)}")
    hit_a, hit_b = in_a(paths), in_b(paths)
    for name, hit in (("in_a", hit_a), ("in_b", hit_b)):
        if hit.shape != paths.shape[:2] or hit.dtype != torch.bool:
            raise ValueError(
                f"{name} must return a bool tensor of shape {tuple(paths.shape[:2])}, got "
                f"{tuple(hit.shape)} of dtype {hit.dtype}"
            )
    if bool((hit_a[0] | hit_b[0]).any()):
        raise ValueError(
            "path(s) start inside A or B: the committor is defined on the complement of "
            "A u B (it is 0 on A and 1 on B by construction)."
        )

    idx_a, _ = _first_hit_index(hit_a)
    idx_b, _ = _first_hit_index(hit_b)
    # Equal indices mean either both never hit (sentinel T on both) or a simultaneous hit;
    # both are exactly the undecided cases, so one comparison covers them.
    decided = idx_a != idx_b
    n = int(decided.sum())
    if n == 0:
        raise ValueError(
            f"no path committed to A or B within the window ({paths.shape[1]} paths): "
            "lengthen the window."
        )

    q = float((idx_b < idx_a)[decided].to(torch.float64).mean())
    return MetricResult(value=q, mc_stderr=math.sqrt(q * (1.0 - q) / n), n_samples=n)


# ---------------------------------------------------------------------------
# Self-check: the BGK correction, against the exact 1-D quadrature (§8.8).
# ---------------------------------------------------------------------------

#: Pre-registered tolerance policy for :func:`_selfcheck`, matching ``tests/test_gate1_ou.py``.
#: A Monte-Carlo comparison passes at 4 standard errors; the *non-vacuity* counterpart is
#: that the uncorrected estimator must fail the same test by a stated margin.
_K_SIGMA = 4.0
#: The uncorrected estimator must be at least this far off for the check to mean anything.
#: Chosen from the bias model, not from the observed value: at ``sigma = 0.5``,
#: ``dt_obs = 0.1``, ``Delta = 0.0921``, and ``dT/db`` at the saddle of this well predicts a
#: bias of order 20%.  10% is half of that -- a margin, not a fit.
_MIN_RAW_BIAS = 0.10


def _selfcheck() -> None:
    r"""Assert :func:`bgk_shift` against ``-zeta(1/2)/sqrt(2 pi)`` and against Monte Carlo.

    Run with ``python -m mpinde.metrics.rare_events``.  ~4 s on CPU, deterministic.

    Rig: ``dx = (x - x^3) dt + sigma dW``, i.e. ``V = (x^2-1)^2/4``, start at the well
    minimum ``x = +1``, target the **saddle** ``x <= 0`` -- the placement where the
    detection bias is largest (convention notes 2 and 3), and the §5 Tier-1 geometry.
    Reference is the exact Gardiner double quadrature, mirrored for a downward exit with a
    natural boundary at ``+inf``:

    .. math::
        T(x_0 \to b) = \frac1D \int_b^{x_0}\! dy\, e^{V(y)/D}
                       \int_y^{\infty}\! dz\, e^{-V(z)/D}, \qquad D = \sigma^2/2 .

    Euler-Maruyama at ``dt_solver = 2e-3`` with the paths **stored** every 50 steps, so
    ``dt_obs = 0.1`` is 50x the solver step: the detection bias is thereby isolated from the
    ``O(dt_solver)`` integration bias rather than confounded with it.

    Uses a hand-rolled integrator on purpose -- this file must be checkable without
    depending on ``sde/solvers.py`` or ``systems/``, which other agents own.
    """
    import numpy as np
    from scipy.integrate import quad
    from scipy.special import zeta

    # (1) The constant is an identity, so it is asserted as one (float64, no MC involved).
    beta_exact = float(-zeta(0.5) / math.sqrt(2.0 * math.pi))
    assert abs(BGK_BETA - beta_exact) < 1e-9, (BGK_BETA, beta_exact)
    # Scaling: the shift is sqrt in dt_obs and linear in sigma.  Halving dt_obs removes
    # only 1 - 1/sqrt(2) = 29.3% of it -- the reason this cannot be out-resolved.
    assert abs(bgk_shift(2.0, 0.5) - 2.0 * bgk_shift(1.0, 0.5)) < 1e-12
    ratio = bgk_shift(1.0, 0.05) / bgk_shift(1.0, 0.1)
    assert abs(ratio - 2.0**-0.5) < 1e-12, ratio
    assert bgk_shift(1.0, 0.0) == 0.0  # continuous monitoring, declared

    sigma, x0, barrier = 0.5, 1.0, 0.0
    dt_solver, stride, horizon, n_paths = 2e-3, 50, 100.0, 4096
    dt_obs = dt_solver * stride

    def v_pot(x: float) -> float:
        return (x * x - 1.0) ** 2 / 4.0

    def mfpt_exact(b: float, s: float = sigma) -> float:
        """Exact continuous-monitoring MFPT ``x0 -> b`` (downward exit) at noise ``s``."""
        d = s**2 / 2.0
        inner = lambda y: quad(lambda z: math.exp(-v_pot(z) / d), y, np.inf, limit=400)[0]  # noqa: E731
        value, _ = quad(lambda y: math.exp(v_pot(y) / d) * inner(y), b, x0, limit=400)
        return value / d

    # (2) Simulate once, store on the coarse observation grid.
    gen = torch.Generator().manual_seed(0)
    z = torch.full((n_paths, 1), x0, dtype=torch.float64)
    root_dt = math.sqrt(dt_solver)
    stored = [z]
    for step in range(1, round(horizon / dt_solver) + 1):
        noise = torch.randn(n_paths, 1, generator=gen, dtype=torch.float64)
        z = z + (z - z**3) * dt_solver + sigma * root_dt * noise
        if step % stride == 0:
            stored.append(z)
    paths = torch.stack(stored)  # (T, B, 1)
    ts = torch.arange(paths.shape[0], dtype=torch.float64) * dt_obs

    coord: Callable[[Tensor], Tensor] = lambda z_: z_[..., 0]  # noqa: E731
    raw = mfpt(*first_passage_times(paths, ts, lambda z_: z_[..., 0] <= barrier))
    corrected = mfpt(
        *first_passage_times(
            paths,
            ts,
            level_target(coord, barrier, above=False, sigma=sigma, dt_obs=dt_obs),
        )
    )
    exact = mfpt_exact(barrier)

    # Non-vacuity first: without the correction the estimator is *wrong*, by a margin set by
    # the bias model above and by many standard errors.  If this ever fails, the check below
    # has stopped testing anything.
    raw_rel = raw.value / exact - 1.0
    assert raw_rel > _MIN_RAW_BIAS, (raw, exact, raw_rel)
    assert raw.value - exact > _K_SIGMA * raw.mc_stderr, (raw, exact)
    # ... and with it, the public API reproduces the quadrature inside the MC error bar.
    assert abs(corrected.value - exact) <= _K_SIGMA * corrected.mc_stderr, (corrected, exact)
    # The bias model itself: raw ~ the exact MFPT to a boundary displaced by the shift.
    shift = bgk_shift(sigma, dt_obs)
    assert abs(raw.value - mfpt_exact(barrier - shift)) <= _K_SIGMA * raw.mc_stderr

    # (3) escape_rate is the reciprocal, with the same *relative* error bar.
    times, observed = first_passage_times(
        paths, ts, level_target(coord, barrier, above=False, sigma=sigma, dt_obs=dt_obs)
    )
    rate = escape_rate(times, observed)
    assert abs(rate.value - 1.0 / corrected.value) < 1e-12
    assert abs(rate.mc_stderr / rate.value - corrected.mc_stderr / corrected.value) < 1e-12

    # (4) kramers_rate_1d against the same quadrature: the deficit is bounded by D/dV, the
    # order of the Hanggi correction -- a derived bound, not a fitted one.
    # The sign is not free: steepest descent drops a positive ``O(D/dV)`` term, so Kramers
    # always *over*-estimates the rate here, i.e. under-estimates the MFPT.
    kramers_rows = []
    for s in (0.5, 0.4, 0.3, 0.25):
        mfpt_asym = 1.0 / kramers_rate_1d(barrier=0.25, curv_well=2.0, curv_saddle=-1.0, sigma=s)
        mfpt_ex = mfpt_exact(-1.0, s)  # min-to-min, convention note 3
        deficit = 1.0 - mfpt_asym / mfpt_ex
        assert 0.0 < deficit < s**2 / 2.0 / 0.25, (s, deficit)
        kramers_rows.append((s, mfpt_asym / mfpt_ex, deficit / (s**2 / 2.0 / 0.25)))

    print(f"beta                        = {BGK_BETA}  (-zeta(1/2)/sqrt(2pi) = {beta_exact:.10f})")
    print(f"exact quadrature T(1 -> 0)  = {exact:.4f}   [sigma={sigma}, dt_obs={dt_obs}]")
    print(f"MFPT, raw predicate         = {raw.value:.4f} +/- {raw.mc_stderr:.4f} "
          f"({100*raw_rel:+.2f}%, {(raw.value-exact)/raw.mc_stderr:+.2f} s.e.)")
    print(f"MFPT, level_target (BGK)    = {corrected.value:.4f} +/- {corrected.mc_stderr:.4f} "
          f"({100*(corrected.value/exact-1):+.2f}%, "
          f"{(corrected.value-exact)/corrected.mc_stderr:+.2f} s.e.)")
    print(f"bias model T(1 -> {barrier-shift:.4f})   = {mfpt_exact(barrier - shift):.4f}")
    for s, ratio_, frac in kramers_rows:
        print(f"kramers/quadrature sigma={s:.2f} = {ratio_:.4f}   deficit = {frac:.3f} D/dV")
    print("OK")


if __name__ == "__main__":
    _selfcheck()
