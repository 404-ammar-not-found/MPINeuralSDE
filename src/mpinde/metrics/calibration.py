"""Axis 4 -- calibration: CRPS, PIT / rank histograms, nominal-band coverage.

Paper section: §6 axis 4 ("calibrated, not merely accurate"), §8.5 (Monte-Carlo error is a
real error bar).

**Why calibration is its own axis.**  Accuracy and calibration are logically independent.
A model whose diffusion has collapsed (§4 F2) can have an excellent mean path and therefore
a good MSE, while its predictive ensemble is far too narrow: every observation then falls
outside the nominal 90% band, the rank histogram is U-shaped, and CRPS is bad.  The
converse also occurs -- an over-dispersed model is perfectly calibrated in the coverage
sense while being useless as a point predictor (a dome-shaped rank histogram).  Neither
failure is visible in a single error number, which is exactly the argument §6 makes for
splitting the evaluation into axes.  CRPS is the *proper* score that trades the two off
(it is minimised uniquely by the true predictive law), the rank histogram is the shape
diagnostic that says *which* way a badly-calibrated model is wrong, and coverage is the
number a practitioner actually quotes.

Shapes follow ``core.protocols`` Convention 1, ``(T, B, D)``, so the Monte-Carlo /
ensemble axis is ``dim=1`` -- which is the default of every function here.  ``obs`` is the
ensemble shape with that axis removed.

**Independence caveat -- read before quoting an error bar.**  Every ``mc_stderr`` below
treats the supplied evaluation points as independent draws.  Consecutive time points of a
single trajectory are *not* independent, so feeding a whole ``(T, B, D)`` rollout and its
truth path understates the standard error by roughly ``sqrt(tau / dt_obs)`` for
correlation time ``tau``.  Pass one point per independent unit (one time slice across
held-out ICs, or per-path block averages) when the error bar has to be defensible; §8.5
compares gaps against these bars.

These are plain functions that return :class:`~mpinde.core.protocols.MetricResult`, which
is the part §8.5 depends on, and they **do** satisfy
:class:`~mpinde.core.protocols.Metric` (``isinstance(crps, Metric)`` is ``True``).  The
protocol declares the call signature and nothing else -- in particular no ``.name``, which
would be a second copy of the key these are registered under in
:data:`mpinde.metrics.METRICS` and free to disagree with it.  So conformance costs no
wrapper classes and no per-function boilerplate.

References
----------
Gneiting & Raftery (2007), "Strictly proper scoring rules, prediction, and estimation",
    *JASA* 102(477):359-378 -- CRPS, the empirical-ensemble form, the Gaussian closed form.
Ferro (2014), "Fair scores for ensemble forecasts", *QJRMS* 140:1917-1923;
    Zamo & Naveau (2018), *Math. Geosci.* 50:209-234 -- the ``fair`` (unbiased) variant and
    the exact bias of the plug-in form.
Hamill (2001), "Interpretation of rank histograms for verifying ensemble forecasts",
    *Mon. Wea. Rev.* 129:550-560 -- rank histograms and their failure shapes.
Gneiting & Ranjan (2013), "Combining predictive distributions", *EJS* 7:1747-1782 --
    randomised PIT for discrete / ensemble predictive distributions.
Delle Monache et al. (2006), *Atmos. Environ.* 40:4109-4123 -- the reliability index.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from mpinde.core.protocols import MetricResult

__all__ = [
    "coverage",
    "coverage_null",
    "crps",
    "crps_ensemble",
    "crps_gaussian",
    "pit_values",
    "rank_histogram",
    "rank_uniformity",
    "reliability_index_null",
]

# Default number of bootstrap resamples for the reliability index.  200 pins the standard
# error of the standard error to ~1/sqrt(2*200) ~ 5% relative, which is far finer than a
# Monte-Carlo error bar ever needs, and keeps the resampling loop at CPU-seconds.
_N_BOOTSTRAP_DEFAULT = 200


def _move_sample_axis(ensemble: Tensor, obs: Tensor, dim: int) -> Tensor:
    """Bring the ensemble axis to the front and validate it against ``obs``.

    Returns ``ensemble`` with shape ``(n, *obs.shape)``.
    """
    if ensemble.ndim < 1:
        raise ValueError("ensemble must have at least one dimension")
    ens = torch.movedim(ensemble, dim, 0)
    if ens.shape[1:] != obs.shape:
        raise ValueError(
            f"obs shape {tuple(obs.shape)} must equal the ensemble shape with the sample "
            f"axis (dim={dim}) removed, which is {tuple(ens.shape[1:])}"
        )
    return ens


# ---------------------------------------------------------------------------
# CRPS
# ---------------------------------------------------------------------------


def crps_ensemble(
    ensemble: Tensor,
    obs: Tensor,
    *,
    dim: int = 1,
    fair: bool = True,
) -> Tensor:
    r"""Continuous ranked probability score of an ensemble against an observation.

    CRPS of a predictive CDF ``F`` at observation ``y`` is

    .. math::
        \mathrm{CRPS}(F, y) = \int_{\mathbb{R}} \big(F(x) - \mathbb{1}\{x \ge y\}\big)^2 dx
                            = \mathbb{E}|X - y| - \tfrac{1}{2}\mathbb{E}|X - X'|,

    with ``X, X' ~ F`` independent (Gneiting & Raftery 2007, eq. 20-21).  Substituting the
    empirical CDF of the ensemble ``x_1..x_n`` gives the **exact** CRPS of that empirical
    distribution -- the "NRG" / energy form -- which is what this function computes:

    .. math::
        \mathrm{CRPS}_{\mathrm{nrg}} = \frac{1}{n}\sum_i |x_i - y|
            - \frac{1}{2n^2}\sum_i\sum_j |x_i - x_j| .

    Units are those of the state, and CRPS reduces to the absolute error for a
    deterministic (zero-spread) forecast -- so it is directly comparable with an MAE.

    Args:
        ensemble: predictive samples; the ensemble axis is ``dim``.
        obs: the verifying observation; shape = ``ensemble`` shape minus axis ``dim``.
        dim: ensemble / Monte-Carlo axis.  Default ``1`` per Convention 1's ``(T, B, D)``.
        fair: use Ferro's (2014) unbiased estimator, ``1/(2n(n-1))`` in place of
            ``1/(2n^2)``.  **Default ``True``** -- see the bias note below.

    Returns:
        Elementwise CRPS, shape ``obs.shape``.

    Bias note -- and why ``fair`` defaults to ``True`` here.
        ``CRPS_nrg`` is the exact score of the *empirical* CDF, but a **biased** estimator
        of the score of the underlying predictive law.  Since the double sum has ``n``
        zero diagonal terms, ``E[\sum_i\sum_j |x_i - x_j|] = n(n-1)\,E|X - X'|``, giving

        .. math::
            \mathbb{E}[\mathrm{CRPS}_{\mathrm{nrg}}] = \mathrm{CRPS}(F, y)
                + \frac{1}{2n}\mathbb{E}|X - X'| ,

        i.e. biased **upward** (pessimistic), by an amount proportional to the ensemble
        *spread* and shrinking like ``1/n``.  Two consequences, both material to this paper:

        1. The penalty grows with spread, so a forecaster minimising ``CRPS_nrg`` prefers a
           **narrower** predictive law than the truth.  The plug-in score therefore mildly
           *rewards* under-dispersion -- which is precisely the §4 F2 variance-collapse
           failure this axis exists to detect.  Reporting the headline calibration number
           with an estimator that pays for collapse would be an own goal.
        2. The bias depends on ``n`` and on the spread, so it does not cancel between two
           methods with different spreads even at identical ``n``, and never cancels across
           an ensemble-size sweep.

        ``fair=True`` removes the bias exactly (verified: at ``n = 4, 16, 64`` against the
        closed-form Gaussian CRPS, the fair mean sits within Monte-Carlo error of the truth
        while the plug-in mean sits within Monte-Carlo error of ``truth + \sigma/(n\sqrt\pi)``,
        which is the law above with ``E|X-X'| = 2\sigma/\sqrt\pi``).  Set ``fair=False`` to
        reproduce the plug-in number most of the literature quotes, but say which one you
        used: the two differ by ~4% at ``n = 16`` for a unit-spread ensemble.

    Implementation note.
        The double sum is evaluated in ``O(n log n)`` via the sorted-order identity
        ``sum_{i<j} (x_{(j)} - x_{(i)}) = sum_i (2i - n - 1) x_{(i)}`` (1-indexed, ascending),
        so ``ensemble`` of 512 paths costs a sort rather than a 262144-term outer product.
    """
    ens = _move_sample_axis(ensemble, obs, dim)
    n = ens.shape[0]
    if n < 2:
        # n >= 2 also keeps the fair variant's 1/(n-1) finite.
        raise ValueError(f"CRPS needs at least 2 ensemble members, got {n}")

    mae = (ens - obs).abs().mean(dim=0)

    x = torch.sort(ens, dim=0).values
    weights = torch.arange(1, n + 1, device=x.device, dtype=x.dtype) * 2 - (n + 1)
    # Broadcast the 1-D weight vector along the leading (sorted-sample) axis only.
    weights = weights.reshape(-1, *([1] * (x.ndim - 1)))
    pairwise_half = (weights * x).sum(dim=0)  # == sum_{i<j} (x_(j) - x_(i))

    scale = 1.0 / (n * (n - 1)) if fair else 1.0 / (n * n)
    return mae - scale * pairwise_half


def crps(
    ensemble: Tensor,
    obs: Tensor,
    *,
    dim: int = 1,
    fair: bool = True,
) -> MetricResult:
    """Mean CRPS over all evaluation points, with its Monte-Carlo standard error.

    ``mc_stderr`` is the standard error of the mean over the flattened evaluation points
    -- see the module-level independence caveat before quoting it on a whole trajectory.
    ``n_samples`` is the number of evaluation points, not the ensemble size; the ensemble
    size enters through the ``1/n`` bias documented on :func:`crps_ensemble`, which is why
    ``fair`` defaults to ``True`` here too.
    """
    values = crps_ensemble(ensemble, obs, dim=dim, fair=fair).reshape(-1)
    n = values.numel()
    stderr = 0.0 if n < 2 else float(values.std(unbiased=True) / math.sqrt(n))
    return MetricResult(value=float(values.mean()), mc_stderr=stderr, n_samples=n)


def crps_gaussian(mean: Tensor, std: Tensor, obs: Tensor) -> Tensor:
    r"""Closed-form CRPS of ``N(mean, std^2)`` -- the reference the ensemble form converges to.

    .. math::
        \mathrm{CRPS}(N(\mu,\sigma^2), y) = \sigma\Big[
            \omega\big(2\Phi(\omega) - 1\big) + 2\varphi(\omega) - \tfrac{1}{\sqrt{\pi}}
        \Big], \qquad \omega = \frac{y - \mu}{\sigma}

    (Gneiting & Raftery 2007, eq. 21).  Exact, no sampling.  Present because it is the only
    way to unit-test :func:`crps_ensemble` against ground truth rather than against itself.
    """
    if torch.any(std <= 0):
        raise ValueError("std must be strictly positive")
    omega = (obs - mean) / std
    cdf = 0.5 * (1.0 + torch.erf(omega / math.sqrt(2.0)))
    pdf = torch.exp(-0.5 * omega**2) / math.sqrt(2.0 * math.pi)
    return std * (omega * (2.0 * cdf - 1.0) + 2.0 * pdf - 1.0 / math.sqrt(math.pi))


# ---------------------------------------------------------------------------
# PIT and rank histograms
# ---------------------------------------------------------------------------


def pit_values(
    ensemble: Tensor,
    obs: Tensor,
    *,
    dim: int = 1,
    generator: torch.Generator | None = None,
) -> Tensor:
    r"""Randomised probability integral transform of ``obs`` under the ensemble.

    For a *continuous* predictive CDF ``F``, ``F(y)`` is exactly ``U(0,1)`` when ``y ~ F``.
    A finite ensemble has a step CDF, so the raw plug-in ``\hat F(y)`` is discrete on
    ``{0, 1/n, ..., 1}`` and can never be uniform.  The fix used here is the randomised
    rank (Gneiting & Ranjan 2013): with

    .. math::
        r^- = \#\{i : x_i < y\}, \qquad r^+ = \#\{i : x_i \le y\}, \qquad U \sim \mathcal{U}(0,1),

    .. math::
        \mathrm{PIT} = \frac{r^- + U\,(r^+ - r^- + 1)}{n + 1} .

    With no ties (``r^- = r^+``) this is ``(r^- + U)/(n+1)``, which is **exactly** uniform
    on ``(0,1)`` whenever ``y`` and the ``n`` ensemble members are exchangeable -- i.e. the
    model is calibrated.  The ``r^+ - r^-`` term spreads ties uniformly over the ranks they
    are tied across; ties have probability zero for a genuine diffusion but occur in
    float32 and are guaranteed under a collapsed ``g_phi``, so they are handled rather than
    assumed away.

    Randomisation means this function is stochastic: pass ``generator`` (a seeded
    ``torch.Generator``, e.g. ``SeedContext.fork("pit")``) or the value changes run to run.

    Returns:
        PIT values in ``[0, 1)``, shape ``obs.shape``.
    """
    ens = _move_sample_axis(ensemble, obs, dim)
    n = ens.shape[0]
    below = (ens < obs).sum(dim=0)
    at_or_below = (ens <= obs).sum(dim=0)
    u = torch.rand(obs.shape, generator=generator, device=obs.device, dtype=obs.dtype)
    span = (at_or_below - below + 1).to(obs.dtype)
    return (below.to(obs.dtype) + u * span) / (n + 1)


def rank_histogram(
    ensemble: Tensor,
    obs: Tensor,
    *,
    dim: int = 1,
    n_bins: int | None = None,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Talagrand rank histogram: counts of the randomised PIT in ``n_bins`` equal bins.

    Under calibration the counts are ``Multinomial(N, uniform)``.  The classic diagnostic
    shapes (Hamill 2001) are:

    * **U-shaped** -- the observation falls outside the ensemble too often: under-dispersed.
      This is what variance collapse (§4 F2) looks like, and it is the failure this axis
      exists to catch.
    * **dome-shaped** -- observation too often in the middle: over-dispersed.
    * **sloped** -- a bias in the mean.

    Args:
        n_bins: defaults to ``n + 1``, the classic choice (``n`` members cut the line into
            ``n + 1`` intervals).  At ``EvalConfig.n_paths = 512`` that is 513 bins, which
            needs ~5000 observations before the counts mean anything; pool into fewer bins
            instead.  The normal approximations behind :func:`rank_uniformity` want at
            least ~10 expected counts per bin.

    Returns:
        Integer counts, shape ``(n_bins,)``.
    """
    ens = _move_sample_axis(ensemble, obs, dim)
    n = ens.shape[0]
    bins = n + 1 if n_bins is None else n_bins
    if bins < 2:
        raise ValueError(f"n_bins must be >= 2, got {bins}")
    pit = pit_values(ensemble, obs, dim=dim, generator=generator).reshape(-1)
    # PIT is in [0, 1); clamp guards only the float32 edge case pit == 1 - eps rounding up.
    idx = (pit * bins).floor().long().clamp_(0, bins - 1)
    return torch.bincount(idx, minlength=bins)


def reliability_index_null(n_bins: int, n_obs: int) -> float:
    r"""Expected reliability index of a *perfectly calibrated* model -- the null floor.

    .. math::
        \mathbb{E}[\mathrm{RI}] \approx \sqrt{\frac{2(K-1)}{\pi N}}

    for ``K = n_bins`` bins and ``N = n_obs`` observations.  Derivation: under the uniform
    null each count is ``O_k \sim \mathrm{Bin}(N, 1/K)``, so
    ``E|O_k - N/K| \approx \sigma_k\sqrt{2/\pi}`` with ``\sigma_k = \sqrt{N(K-1)}/K``;
    summing over ``K`` bins and dividing by ``N`` gives the result.

    **RI is not zero for a perfect model.**  It is ``O(1/sqrt(N))``.  Reporting a raw RI
    without this floor makes a well-calibrated model with few observations look worse than
    a badly-calibrated one with many, which is a reviewer-visible error.  Compare
    ``ri.value`` against this number (and against ``ri.ci95``), never against 0.

    The normal approximation to the binomial degrades below ~10 expected counts per bin;
    at ``N/K < 10`` treat this as indicative only.
    """
    if n_bins < 2 or n_obs < 1:
        raise ValueError(f"need n_bins >= 2 and n_obs >= 1, got {n_bins}, {n_obs}")
    return math.sqrt(2.0 * (n_bins - 1) / (math.pi * n_obs))


def rank_uniformity(
    ensemble: Tensor,
    obs: Tensor,
    *,
    dim: int = 1,
    n_bins: int | None = None,
    generator: torch.Generator | None = None,
    n_bootstrap: int = _N_BOOTSTRAP_DEFAULT,
) -> MetricResult:
    r"""Reliability index of the rank histogram: total-variation-style deviation from uniform.

    .. math::
        \mathrm{RI} = \sum_{k=1}^{K} \left| \frac{O_k}{N} - \frac{1}{K} \right|

    (Delle Monache et al. 2006).  Zero for an exactly flat histogram; 2(1 - 1/K) at the
    degenerate maximum.  Lower is better, **but only down to the null floor** given by
    :func:`reliability_index_null` -- an RI *below* the floor is not a better model, it is
    a fluctuation.

    ``mc_stderr`` is a non-parametric bootstrap over the ``N`` PIT values (resampling
    observations, not ensemble members), so it captures the sampling error of RI at the
    observed histogram shape rather than under the null.  A closed form would need the
    folded-normal variance of each ``|O_k - N/K|`` plus the multinomial cross-covariances;
    the bootstrap is a few lines, makes no normality assumption, and costs milliseconds.

    ``n_samples`` is ``N``, the number of observations -- so a reader can compute the null
    floor from the result alone.
    """
    counts = rank_histogram(ensemble, obs, dim=dim, n_bins=n_bins, generator=generator)
    bins = counts.numel()
    n_obs = int(counts.sum())
    if n_obs < 1:
        raise ValueError("no observations to score")

    def _ri(c: Tensor) -> float:
        return float((c.to(torch.float64) / n_obs - 1.0 / bins).abs().sum())

    value = _ri(counts)

    stderr = 0.0
    if n_bootstrap > 0 and n_obs > 1:
        # Resample the *bin labels* rather than re-running the PIT: the empirical
        # distribution of the labels is exactly ``counts``, so expanding the counts back to
        # labels and resampling them with replacement is the same bootstrap at 1/K the cost.
        labels = torch.repeat_interleave(torch.arange(bins, device=counts.device), counts)
        boot = torch.empty(n_bootstrap, dtype=torch.float64)
        for b in range(n_bootstrap):
            idx = torch.randint(
                0, n_obs, (n_obs,), generator=generator, device=counts.device
            )
            boot[b] = _ri(torch.bincount(labels[idx], minlength=bins))
        stderr = float(boot.std(unbiased=True))

    return MetricResult(value=value, mc_stderr=stderr, n_samples=n_obs)


# ---------------------------------------------------------------------------
# Coverage of nominal bands
# ---------------------------------------------------------------------------


def coverage_null(level: float, n_members: int) -> float:
    r"""Expected coverage of a *perfectly calibrated* model's band -- the null, not ``level``.

    .. math::
        \mathbb{E}[\widehat{\mathrm{cov}}] \approx \mathrm{level}\cdot\frac{n-1}{n+1}

    Derivation: with ``torch.quantile``'s Hyndman-Fan type-7 rule the sample quantile at
    level ``q`` sits at position ``q(n-1)`` in 0-indexed order-statistic space, and the
    ``k``-th order statistic of ``n`` iid draws has ``E[F(x_{(k)})] = k/(n+1)``.  Linear
    interpolation gives ``E[F(\hat q)] = (q(n-1)+1)/(n+1)``, and differencing the two band
    edges leaves ``level\,(n-1)/(n+1)``.

    **A calibrated model under-covers, by construction.**  The band is built from a finite
    ensemble, so it is systematically narrower in probability content than the nominal
    level.  Measured against 400k Monte-Carlo replicates (Gaussian, exact calibration):

    ==========  ============  ==============  ============
    ``n``       ``level``     measured        this formula
    ==========  ============  ==============  ============
    11          0.5 / 0.9     0.4220 / 0.7695  0.4167 / 0.7500
    31          0.5 / 0.9     0.4707 / 0.8487  0.4688 / 0.8438
    127         0.5 / 0.9     0.4914 / 0.8862  0.4922 / 0.8859
    512         0.5 / 0.9     0.4984 / 0.8962  0.4980 / 0.8965
    ==========  ============  ==============  ============

    The residual is the ``O(1/n^2)`` term and is within Monte-Carlo error for ``n >= 127``.
    At ``EvalConfig.n_paths = 512`` the deficit is 0.35 percentage points on a 90% band --
    small, but the same order as the Monte-Carlo error bar, so quote it.

    The bias is identical for every method at fixed ``n``, so it cancels in the §6
    method-to-method comparison; it does **not** cancel against the nominal level, and it
    does not cancel across an ensemble-size sweep.  De-bias with this function rather than
    by switching quantile conventions -- type 7 is torch's default and consistency with the
    rest of the repository is worth more than 0.35 points.
    """
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in (0,1), got {level}")
    if n_members < 2:
        raise ValueError(f"n_members must be >= 2, got {n_members}")
    return level * (n_members - 1) / (n_members + 1)


def coverage(
    ensemble: Tensor,
    obs: Tensor,
    level: float = 0.9,
    *,
    dim: int = 1,
) -> MetricResult:
    r"""Empirical coverage of the central ``level`` predictive band.

    The band is the ensemble interval
    ``[q_{(1-level)/2}, q_{(1+level)/2}]``; the metric is the fraction of observations
    inside it (endpoints inclusive).  §6 quotes the nominal 50% and 90% bands, so call this
    twice.

    Reading the two levels together is the point: a model that is at 90% nominal but far
    below 50% nominal has the right tails and the wrong core, which a single band hides.

    **Compare against :func:`coverage_null`, not against ``level``.**  A perfectly
    calibrated model returns ``level*(n-1)/(n+1)``, not ``level`` -- see that function for
    the derivation and the measured table.

    ``mc_stderr`` is the binomial standard error ``sqrt(p(1-p)/N)`` of the coverage
    fraction.  It assumes independent evaluation points -- see the module-level caveat;
    on a correlated trajectory it is an under-estimate.

    Quantile convention: ``torch.quantile`` linear interpolation (Hyndman & Fan type 7).
    With ``n`` members the extreme band edges are pinned to the ensemble min/max, so a
    nominal 90% band needs ``n`` of order tens before it means anything at all.
    """
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in (0,1), got {level}")
    ens = _move_sample_axis(ensemble, obs, dim)
    if ens.shape[0] < 2:
        raise ValueError("coverage needs at least 2 ensemble members")

    probs = torch.tensor(
        [(1.0 - level) / 2.0, (1.0 + level) / 2.0], device=ens.device, dtype=ens.dtype
    )
    lo, hi = torch.quantile(ens, probs, dim=0)
    inside = ((obs >= lo) & (obs <= hi)).reshape(-1)

    n = inside.numel()
    p = float(inside.to(torch.float64).mean())
    stderr = math.sqrt(max(p * (1.0 - p), 0.0) / n)
    return MetricResult(value=p, mc_stderr=stderr, n_samples=n)
