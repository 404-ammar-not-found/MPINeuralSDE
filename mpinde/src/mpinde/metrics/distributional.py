"""Distributional metrics: W2, MMD, energy distance, KL to a known density.

Paper section: §6 axis 1 (out-of-sample path/marginal distribution) and §6 axis 2
(long-horizon convergence to the invariant measure, where the Tier-1 double well supplies
an exact ``rho_inf``).  Together with ``metrics.deterministic`` these are the two axes a
Neural SDE can be scored on without a rare-event or thermodynamic simulation.

===============================================================================
WARNING -- EVERY ESTIMATOR HERE IS BIASED AT FINITE SAMPLE SIZE.
===============================================================================

Two samples drawn from the **same** distribution do not give zero.  W2 between two
``n``-point empirical measures converges to ``0`` only as ``n -> inf``, at rate
``O(n^{-1/2} log n)`` in ``d = 2`` and ``O(n^{-1/d})`` for ``d > 4`` (Fournier & Guillin,
*PTRF* 2015) -- the curse of dimensionality of empirical OT.  The U-statistic MMD^2 and
energy distance are unbiased in expectation but have a *null distribution of nonzero
width*, and both are degenerate U-statistics under ``P = Q`` (Gretton et al., JMLR 2012,
Thm 12): their null law is a weighted sum of chi-squares, **not** normal, so
``MetricResult.ci95`` is not a valid interval there and the bootstrap standard error is
not consistent.

Consequence for the paper: **a reported gap must clear the null floor at the sample size
used**, not merely be positive.  Measure the floor with :func:`null_floor` at the exact
``n`` of the reported table and put it in the ledger next to the gap; the ``n``-scaling is
real and steep, so a floor measured at a different ``n`` is not transferable.

Measured 2026-07-27 (``python -m mpinde.metrics.distributional``; ``N(0, I_2)`` against
itself, mean +/- sd over 20 independent pairs, RBF bandwidth fixed at ``h = 1.639``):

===== ==================== ======================= =======================
``n`` ``W2``               ``MMD^2_u``             energy
===== ==================== ======================= =======================
64    0.54893 +/- 0.06537  -0.000666 +/- 0.007946  -0.001793 +/- 0.024578
128   0.44908 +/- 0.05661  +0.000747 +/- 0.006573  +0.003312 +/- 0.021748
256   0.33409 +/- 0.03422  -0.000069 +/- 0.002373  -0.000503 +/- 0.007509
512   0.25293 +/- 0.02527  +0.000167 +/- 0.001647  +0.000368 +/- 0.005072
1024  0.19524 +/- 0.01533  +0.000038 +/- 0.000508  +0.000283 +/- 0.001791
2048  0.14873 +/- 0.00963  +0.000064 +/- 0.000226  +0.000164 +/- 0.000770
===== ==================== ======================= =======================

Read this before quoting a W2: **at ``EvalConfig.n_paths = 512`` the W2 floor is 0.253 in
state units** -- two copies of the ground truth score 0.253 apart -- while a full unit
mean shift scores 0.99 (measured 0.9889 at ``n = 4096``).  Any reported W2 gap below ~0.26
at that ``n`` is nothing.  The measured decay is ``n^{-0.38}`` (fitted over the table),
consistent with the ``n^{-1/2} log n`` rate, i.e. quadrupling ``n`` buys only ~1.8x
(``128 -> 512``: 0.449 -> 0.253).  The centred U-statistics
have no such offset -- their floor is a *width*, not a value -- which is why MMD and energy
detect small differences that W2 at these sample sizes cannot.

===============================================================================
MONTE-CARLO ERROR (§8.5) -- what each estimator here reports.
===============================================================================

All four sample-vs-sample metrics report a **nonparametric bootstrap** standard error
(:func:`_bootstrap_stderr`): resample both point clouds with replacement, recompute,
take the standard deviation of the replicates.  No closed form is used, because all of
them are non-linear functionals of the empirical measures.  Kernel bandwidth is held
*fixed* at its original value across replicates -- bootstrapping the bandwidth as well
would conflate estimator error with bandwidth error.

:func:`kl_to_log_density` is the exception: it is a sample mean of per-point terms, so its
standard error is closed form.  See its docstring for the dependence caveat.

===============================================================================
CONVENTIONS
===============================================================================

Point clouds are ``(N, D)``: a *marginal* sample, not a path.  To score the time-``t``
marginal of an ensemble ``(T, B, D)`` pass ``paths[t]``; to score an invariant measure
pass the pooled tail ``paths[t >= t_burn].reshape(-1, D)`` and remember those points are
autocorrelated, so the effective sample size is far below ``N`` and the bootstrap standard
error is optimistic (thin the sample by the integrated autocorrelation time first).

These metrics compare *marginals*.  Two processes with identical marginals at every ``t``
can still have different path laws; only the signature-kernel score
(:func:`signature_kernel_score`, Wave 1) discriminates path measures.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any, NoReturn

import numpy as np
import ot
import torch
from scipy.spatial import cKDTree
from scipy.special import digamma
from torch import Tensor

from mpinde.core.protocols import MetricResult

__all__ = [
    "energy_distance",
    "kl_to_log_density",
    "log_partition_grid",
    "median_bandwidth",
    "mmd2",
    "null_floor",
    "signature_kernel_score",
    "w2",
]

# Exact OT is a network-simplex solve: O(n^3 log n) worst case and an n x n float64 cost
# matrix (4096^2 = 134 MB).  Above this :func:`w2` refuses rather than substituting another
# estimator -- §8.6 forbids a *silent* metric substitution, so there is no auto-switch and,
# since Wave 0.7, no entropic fallback to switch *to* either (see :func:`w2`).
W2_EXACT_MAX_N = 4096

# Bootstrap resamples.  100 gives ~7% relative accuracy on the standard error
# (1/sqrt(2*100)) at O(n^2) cost per replicate; pass ``EvalConfig.n_bootstrap`` for a
# reported table.
_DEFAULT_N_BOOTSTRAP = 100


def _check_cloud(x: Tensor, name: str) -> Tensor:
    if x.ndim != 2:
        raise ValueError(f"{name} must be (N, D); got {tuple(x.shape)}")
    if x.shape[0] < 2:
        raise ValueError(f"{name} needs N >= 2 samples; got {x.shape[0]}")
    if not bool(torch.isfinite(x).all()):
        raise ValueError(f"{name} contains non-finite values (exploded trajectories?)")
    return x.detach().to(torch.float64)


def _check_pair(x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
    x, y = _check_cloud(x, "x"), _check_cloud(y, "y")
    if x.shape[1] != y.shape[1]:
        raise ValueError(f"dimension mismatch: x is D={x.shape[1]}, y is D={y.shape[1]}")
    return x, y


def _bootstrap_stderr(
    stat: Callable[[Tensor, Tensor], float],
    x: Tensor,
    y: Tensor,
    n_bootstrap: int,
    generator: torch.Generator | None,
) -> float:
    """Standard error of ``stat`` by resampling both clouds with replacement.

    Both clouds are resampled independently and at their own sizes, which is the correct
    two-sample bootstrap for a functional of the pair.  Note the U-statistic estimators
    below exclude only the ``i == j`` diagonal, not repeated *values*, so a bootstrap
    replicate contains exact duplicates that a fresh draw would not -- one reason the
    bootstrap is only approximate here, and inconsistent outright under ``P = Q`` (see
    module docstring).
    """
    if n_bootstrap < 2:
        raise ValueError(f"n_bootstrap must be >= 2, got {n_bootstrap}")
    n, m = x.shape[0], y.shape[0]
    reps = torch.empty(n_bootstrap, dtype=torch.float64)
    for b in range(n_bootstrap):
        i = torch.randint(n, (n,), generator=generator)
        j = torch.randint(m, (m,), generator=generator)
        reps[b] = stat(x[i], y[j])
    return float(reps.std(unbiased=True))


# ---------------------------------------------------------------------------
# Wasserstein-2
# ---------------------------------------------------------------------------


def _w2_exact(x: Tensor, y: Tensor) -> float:
    cost = ot.dist(x.numpy(), y.numpy(), metric="sqeuclidean")
    a = np.full(x.shape[0], 1.0 / x.shape[0])
    b = np.full(y.shape[0], 1.0 / y.shape[0])
    # numItermax raised from POT's default 100_000: the simplex needs O(n log n) pivots and
    # the default silently returns a *suboptimal* plan with a warning at n >= ~2000.
    return math.sqrt(max(float(ot.emd2(a, b, cost, numItermax=1_000_000)), 0.0))


#: Why ``method="sinkhorn"`` no longer exists.  Quoted verbatim into the refusal below so the
#: evidence travels with the error a future caller actually sees.
_SINKHORN_REMOVED = (
    'the entropic ("sinkhorn") estimator was removed in Wave 0.7. Measured on N(0, I_2) '
    "against a unit shift with reg = 0.05 * mean cost: POT's Sinkhorn hit its 200_000-"
    "iteration cap and raised in 5 of 15 (n, seed) configurations at n <= 384, so it was "
    "unusable below n ~ 512 -- while the debiasing that makes it zero at P = Q also makes "
    "its *value* insensitive to reg (0.982 -> 0.970 over a 20x sweep, n = 1024), so no "
    "translation rig could ever validate the regularisation that produced a number. It had "
    "no caller and no test. Exact OT covers every size in EvalConfig (n_paths = 512)"
)


def w2(
    x: Tensor,
    y: Tensor,
    *,
    method: str = "exact",
    n_bootstrap: int = _DEFAULT_N_BOOTSTRAP,
    generator: torch.Generator | None = None,
) -> MetricResult:
    r"""2-Wasserstein distance between two empirical measures (POT).

    .. math::
        W_2(\hat P, \hat Q) = \Big( \min_{\gamma \in \Pi(\hat P, \hat Q)}
            \sum_{ij} \gamma_{ij} \|x_i - y_j\|_2^2 \Big)^{1/2}

    with uniform marginals.  Returned in *state units* (the square root is taken), so it is
    directly comparable to an RMS error.

    ``"exact"`` is the only estimator: exact discrete OT by network simplex (``ot.emd2``),
    which is what every reported table uses at the sample sizes in ``EvalConfig``
    (``n_paths = 512``).  ``method`` survives as a mandatory *declaration* rather than a
    choice -- which estimator produced a number is part of the number (§8.6, no silent
    metric substitution) -- and every other value raises, quoting ``_SINKHORN_REMOVED``.

    Above ``W2_EXACT_MAX_N`` this **refuses** instead of falling back: subsample to a size
    exact OT can serve and quote :func:`null_floor` at the subsampled ``n``, which is the
    number the comparison is actually resolved against anyway.  Re-adding an entropic
    estimator is fine, but it needs a convergence test and a rig that can identify its
    regularisation *before* it produces a reported number -- neither existed.

    BIAS.  ``E[W_2(\hat P_n, \hat Q_n)] > 0`` even for ``P = Q``; the floor decays like
    ``n^{-1/2}\log n`` in ``d = 2``.  Measure it with :func:`null_floor` at your ``n``.

    MC error: bootstrap (module docstring).  ``n_samples = min(n, m)``, the binding sample
    size for a two-sample statistic.
    """
    x, y = _check_pair(x, y)
    if method != "exact":
        raise ValueError(f'method must be "exact", got {method!r}: {_SINKHORN_REMOVED}.')
    if max(x.shape[0], y.shape[0]) > W2_EXACT_MAX_N:
        raise ValueError(
            f"exact OT refused above n={W2_EXACT_MAX_N} (got {max(x.shape[0], y.shape[0])}); "
            "subsample to <= that and quote null_floor() at the subsampled n. There is no "
            f"entropic fallback: {_SINKHORN_REMOVED}."
        )
    return MetricResult(
        value=_w2_exact(x, y),
        mc_stderr=_bootstrap_stderr(_w2_exact, x, y, n_bootstrap, generator),
        n_samples=min(x.shape[0], y.shape[0]),
    )


# ---------------------------------------------------------------------------
# Kernel two-sample metrics
# ---------------------------------------------------------------------------


def median_bandwidth(x: Tensor, y: Tensor) -> float:
    r"""Median heuristic: ``h = median{ \|u - v\| : u, v \in pooled sample }``.

    The standard bandwidth rule for kernel two-sample testing (Gretton et al., JMLR 2012,
    §8); it is a heuristic with no optimality claim, and it is stated here because an
    unreported bandwidth makes an MMD number meaningless.

    **The bandwidth must be identical across every method being compared.** MMD with a
    per-method bandwidth is not a common yardstick: a method whose samples are more spread
    out gets a larger ``h``, a flatter kernel and a smaller MMD for free.  Compute ``h``
    once from the *reference* ensemble and pass it explicitly to every :func:`mmd2` call in
    a table.
    """
    pooled = torch.cat([_check_cloud(x, "x"), _check_cloud(y, "y")], dim=0)
    d = torch.cdist(pooled, pooled)
    n = d.shape[0]
    iu = torch.triu_indices(n, n, offset=1)
    h = float(d[iu[0], iu[1]].median())
    if h <= 0.0:
        raise ValueError("median pairwise distance is 0 (degenerate sample); cannot set bandwidth")
    return h


def _mmd2_u(x: Tensor, y: Tensor, bandwidth: float) -> float:
    # ponytail: O(n^2) memory in the kernel matrices; fine to n ~ 4096 on CPU. Swap in the
    # linear-time / random-Fourier-feature MMD if the eval sample ever grows past that.
    n, m = x.shape[0], y.shape[0]
    gamma = 1.0 / (2.0 * bandwidth * bandwidth)
    kxx = torch.exp(-gamma * torch.cdist(x, x).pow(2))
    kyy = torch.exp(-gamma * torch.cdist(y, y).pow(2))
    kxy = torch.exp(-gamma * torch.cdist(x, y).pow(2))
    sxx = (kxx.sum() - kxx.diagonal().sum()) / (n * (n - 1))
    syy = (kyy.sum() - kyy.diagonal().sum()) / (m * (m - 1))
    return float(sxx + syy - 2.0 * kxy.mean())


def mmd2(
    x: Tensor,
    y: Tensor,
    *,
    bandwidth: float | None = None,
    n_bootstrap: int = _DEFAULT_N_BOOTSTRAP,
    generator: torch.Generator | None = None,
) -> MetricResult:
    r"""Unbiased squared MMD with a Gaussian RBF kernel.

    .. math::
        \widehat{\mathrm{MMD}}^2_u =
          \frac{1}{n(n-1)}\sum_{i \ne j} k(x_i,x_j)
        + \frac{1}{m(m-1)}\sum_{i \ne j} k(y_i,y_j)
        - \frac{2}{nm}\sum_{i,j} k(x_i,y_j),
        \qquad k(u,v) = \exp\!\big(-\|u-v\|^2 / 2h^2\big)

    (Gretton, Borgwardt, Rasch, Scholkopf & Smola, JMLR 13:723-773, 2012, eq. 3.)  The
    Gaussian kernel is characteristic on ``R^d``, so ``MMD = 0`` iff the two distributions
    coincide -- for the *marginal*, not the path law.

    Returns ``MMD^2``, not ``MMD``: the unbiased estimator **can be negative** (that is what
    unbiasedness costs when the true value is near zero) and ``sqrt`` of it is undefined
    there, while ``sqrt`` of the biased V-statistic is biased upward.  A negative value is
    a legitimate reading of "no detectable difference", not a bug.

    ``bandwidth`` defaults to the pooled median heuristic (:func:`median_bandwidth`); read
    that docstring before using the default in a *comparison* table.

    MC error: bootstrap at fixed bandwidth.  **Caveat (module docstring):** under
    ``P = Q`` this is a degenerate U-statistic, the bootstrap standard error is not
    consistent, and the null law is not normal -- use :func:`null_floor`, or a permutation
    test, as the reference for "is this gap real", not ``value / mc_stderr``.
    """
    x, y = _check_pair(x, y)
    h = median_bandwidth(x, y) if bandwidth is None else bandwidth
    if h <= 0.0:
        raise ValueError(f"bandwidth must be > 0, got {h}")
    stat: Callable[[Tensor, Tensor], float] = lambda a, b: _mmd2_u(a, b, h)  # noqa: E731
    return MetricResult(
        value=stat(x, y),
        mc_stderr=_bootstrap_stderr(stat, x, y, n_bootstrap, generator),
        n_samples=min(x.shape[0], y.shape[0]),
    )


def _energy_u(x: Tensor, y: Tensor) -> float:
    n, m = x.shape[0], y.shape[0]
    dxy = torch.cdist(x, y).mean()
    dxx = torch.cdist(x, x).sum() / (n * (n - 1))
    dyy = torch.cdist(y, y).sum() / (m * (m - 1))
    return float(2.0 * dxy - dxx - dyy)


def energy_distance(
    x: Tensor,
    y: Tensor,
    *,
    n_bootstrap: int = _DEFAULT_N_BOOTSTRAP,
    generator: torch.Generator | None = None,
) -> MetricResult:
    r"""Unbiased energy distance (Szekely & Rizzo, *J. Stat. Plann. Inference* 2013).

    .. math::
        \mathcal{E}(P,Q) = 2\,E\|X-Y\| - E\|X-X'\| - E\|Y-Y'\| \;\ge\; 0,
        \quad = 0 \iff P = Q

    estimated with U-statistics (``i != j`` excluded from the within-sample terms), so it
    is unbiased and, like MMD, can come out slightly negative near the null.

    Included alongside :func:`mmd2` because it is **bandwidth-free**: it is exactly the MMD
    induced by the kernel ``k(u,v) = (\|u\| + \|v\| - \|u-v\|)/2`` (Sejdinovic, Sriperumbudur,
    Gretton & Fukumizu, *Ann. Statist.* 41(5):2263-2291, 2013), so a disagreement between
    the two is a disagreement about the *bandwidth*, not about the distributions -- which
    makes it the cheap cross-check §9 ("metric gaming") asks for on a kernel-trained model.
    Unlike a fixed-bandwidth Gaussian MMD it has no scale to tune, but it is also less
    sensitive to fine-scale structure.

    MC error: bootstrap; same degeneracy caveat as :func:`mmd2`.
    """
    x, y = _check_pair(x, y)
    return MetricResult(
        value=_energy_u(x, y),
        mc_stderr=_bootstrap_stderr(_energy_u, x, y, n_bootstrap, generator),
        n_samples=min(x.shape[0], y.shape[0]),
    )


# ---------------------------------------------------------------------------
# KL to a known (unnormalised) density -- §6 axis 2, Tier-1 double well
# ---------------------------------------------------------------------------


def log_partition_grid(
    log_density: Callable[[Tensor], Tensor],
    low: Sequence[float],
    high: Sequence[float],
    n: int = 401,
    *,
    boundary_log_tol: float = -20.0,
    max_points: int = 4_000_000,
) -> float:
    r"""``log Z = log \int \tilde\rho`` by tensor-product midpoint quadrature.

    Needed because :class:`~mpinde.core.protocols.HasStationaryLogDensity` returns
    ``log rho_inf`` only up to an additive constant, while KL needs the normalised density.
    For the Tier-1 double well ``\tilde\rho = \exp(-2V/\sigma^2)`` in ``d = 2``, so a grid
    is exact to quadrature error and costs milliseconds -- far better than any sampling
    estimate of ``Z``.  Deterministic: no Monte-Carlo error at all.

    Only viable in low dimension (the grid is ``n^d`` points); ``max_points`` enforces that
    rather than letting the caller OOM at ``d = 4``.

    TRUNCATION.  The box must contain essentially all the mass.  Guarded: the maximum
    log-density on the box *boundary* must be at least ``boundary_log_tol`` nats below the
    interior maximum (default ``-20``, i.e. ``2e-9`` of the peak).  A silent truncation here
    would bias every KL number downward with nothing visibly failing.
    """
    lo = torch.as_tensor(low, dtype=torch.float64)
    hi = torch.as_tensor(high, dtype=torch.float64)
    if lo.ndim != 1 or lo.shape != hi.shape:
        raise ValueError(f"low/high must be 1-D and equal length; got {lo.shape}, {hi.shape}")
    if bool((hi <= lo).any()):
        raise ValueError(f"need low < high componentwise; got {low} / {high}")
    d = int(lo.shape[0])
    if n**d > max_points:
        raise ValueError(f"grid of {n}^{d} points exceeds max_points={max_points}")

    widths = (hi - lo) / n
    axes = [lo[i] + widths[i] * (torch.arange(n, dtype=torch.float64) + 0.5) for i in range(d)]
    grid = torch.cartesian_prod(*axes) if d > 1 else axes[0].unsqueeze(-1)
    logp = log_density(grid).to(torch.float64).reshape((n,) * d)

    peak = float(logp.max())
    edge = max(
        max(float(logp.select(i, 0).max()), float(logp.select(i, n - 1).max())) for i in range(d)
    )
    if edge - peak > boundary_log_tol:
        raise ValueError(
            f"integration box truncates the density: boundary peak is only {edge - peak:.2f} "
            f"nats below the interior peak (need <= {boundary_log_tol}). Widen low/high."
        )
    return float(torch.logsumexp(logp.reshape(-1), dim=0)) + float(torch.log(widths).sum())


def kl_to_log_density(
    x: Tensor,
    log_density: Callable[[Tensor], Tensor],
    *,
    k: int = 1,
    log_z: float = 0.0,
) -> MetricResult:
    r"""``KL(\hat p \,\|\, \rho)`` from samples of ``p`` against a *known* ``\rho``.

    .. math::
        \mathrm{KL}(p\|\rho) = -H(p) - E_p[\log \tilde\rho] + \log Z

    The cross-entropy term is a plain sample mean because ``\rho`` is known in closed form
    -- §6 axis 2 exists precisely because the Tier-1 double well has an exact
    ``\rho_\infty \propto \exp(-2V/\sigma^2)``.  **Estimating both sides from samples would
    be strictly worse**: a two-sample KL estimator has the error of two density estimates
    where this has the error of one.

    The differential entropy uses the Kozachenko-Leonenko ``k``-nearest-neighbour estimator
    (Kozachenko & Leonenko 1987; Kraskov, Stogbauer & Grassberger, *Phys. Rev. E* 69:066138,
    2004):

    .. math::
        \hat H = \psi(N) - \psi(k) + \log V_d + \frac{d}{N}\sum_i \log \varepsilon_i

    with ``\varepsilon_i`` the distance to the ``k``-th neighbour of ``x_i`` and
    ``V_d = \pi^{d/2}/\Gamma(d/2+1)`` the unit-ball volume.  It is consistent but biased at
    finite ``N``, and the bias grows in ``d``.  Measured on ``N(0, I_2)`` at ``N = 8192``
    against its own exact density (self-check), where the truth is ``0``::

        k = 1 : -0.03391 +/- 0.01396     k = 3 : -0.01639 +/- 0.00667
        k = 8 : +0.00443 +/- 0.00401

    so at this ``N`` and ``d`` larger ``k`` is both less biased and lower variance; the
    textbook "``k = 1`` minimises bias" describes the asymptotic leading term, not this
    regime.  On the Tier-1 double well (``sigma = 0.5``, 20 000 independent equilibrated
    Langevin walkers, ``log_z`` from :func:`log_partition_grid`, ``k = 8``) it returned
    ``+0.00956 +/- 0.00265`` against the exact ``rho_inf``: that is the end-to-end floor for
    §6 axis 2, and a model KL at or below it is indistinguishable from the truth.

    ``log_z`` is ``log \int \tilde\rho``; leave it ``0`` only if ``log_density`` is already
    normalised.  Get it from :func:`log_partition_grid`.  **An omitted ``log_z`` shifts every
    KL by a constant** -- harmless for ranking models against each other, fatal for the
    "KL = 0 at truth" claim, so it is a required decision rather than a silent default.

    MC error: **closed form**, ``sd(t_i)/sqrt(N)`` over the per-sample terms
    ``t_i = -d\log\varepsilon_i - \log\tilde\rho(x_i)`` (everything else in the formula is a
    constant).  Caveat: the ``\varepsilon_i`` share the same point cloud and are weakly
    dependent, so this slightly *understates* the true variability; it is not bootstrapped
    because resampling with replacement creates duplicate points, ``\varepsilon_i = 0`` and
    ``\log 0``.  Treat it as a lower bound on the MC error.

    Args:
        x: samples from ``p``, ``(N, D)``.
        log_density: ``log \tilde\rho``, ``(N, D) -> (N,)``.  Unnormalised is fine.
        k: neighbour order for the entropy estimator.
        log_z: log normalising constant of ``\tilde\rho``.
    """
    x = _check_cloud(x, "x")
    n, d = x.shape
    if not 1 <= k < n:
        raise ValueError(f"need 1 <= k < N={n}, got k={k}")

    tree = cKDTree(x.numpy())
    # query k+1: the first neighbour of a point is itself, at distance 0.
    eps = tree.query(x.numpy(), k=k + 1)[0][:, k]
    if not np.all(eps > 0):
        raise ValueError(
            f"{int((eps <= 0).sum())} duplicate points: the k-NN entropy estimator diverges. "
            "Deduplicate, or thin an autocorrelated chain."
        )

    log_rho = log_density(x).to(torch.float64)
    if log_rho.shape != (n,):
        raise ValueError(f"log_density must return ({n},); got {tuple(log_rho.shape)}")

    per_sample = torch.from_numpy(-d * np.log(eps)) - log_rho
    const = -float(digamma(n)) + float(digamma(k)) - _log_unit_ball(d) + log_z
    return MetricResult(
        value=float(per_sample.mean()) + const,
        mc_stderr=float(per_sample.std(unbiased=True) / math.sqrt(n)),
        n_samples=n,
    )


def _log_unit_ball(d: int) -> float:
    """``log`` volume of the unit ``d``-ball, ``(d/2)log pi - log Gamma(d/2 + 1)``."""
    return 0.5 * d * math.log(math.pi) - math.lgamma(0.5 * d + 1.0)


# ---------------------------------------------------------------------------
# Null floor -- the number every reported gap must clear
# ---------------------------------------------------------------------------


def null_floor(
    sampler: Callable[[int], Tensor],
    n: int,
    *,
    n_repeats: int = 20,
    bandwidth: float | None = None,
    generator: torch.Generator | None = None,
) -> dict[str, tuple[float, float]]:
    """Value each metric returns for two independent samples of the **same** law.

    This is the floor of §6: a model-vs-truth number at or below it is a null result no
    matter what the seed CI says, because two copies of the *truth* score the same.  It is
    a property of ``(metric, n, distribution)`` and must be re-measured at the ``n`` of the
    table it is quoted next to -- the ``n``-scaling is steep for W2 (module docstring).

    Args:
        sampler: ``n -> (n, D)`` draw from the reference law.
        n: sample size, equal for both sides.
        n_repeats: independent pairs; the returned spread is over these.

    Returns:
        ``{metric_name: (mean, sd)}`` over ``n_repeats`` independent pairs.  ``sd`` is the
        spread of the floor itself, i.e. how far above the mean floor a single comparison
        can land by chance.
    """
    acc: dict[str, list[float]] = {"w2": [], "mmd2": [], "energy": []}
    for _ in range(n_repeats):
        a, b = sampler(n), sampler(n)
        acc["w2"].append(w2(a, b, n_bootstrap=2, generator=generator).value)
        acc["mmd2"].append(
            mmd2(a, b, bandwidth=bandwidth, n_bootstrap=2, generator=generator).value
        )
        acc["energy"].append(energy_distance(a, b, n_bootstrap=2, generator=generator).value)
    return {
        key: (float(np.mean(v)), float(np.std(v, ddof=1))) for key, v in acc.items()
    }


# ---------------------------------------------------------------------------
# Wave 1 -- deliberately not implemented
# ---------------------------------------------------------------------------


def signature_kernel_score(*args: Any, **kwargs: Any) -> NoReturn:
    r"""STUB (Wave 1).  Signature-kernel scoring rule on path space.

    .. math::
        S(\mu, y) = E_{X \sim \mu}\, k_{\mathrm{sig}}(X, X)
                  - 2\, E_{X \sim \mu}\, k_{\mathrm{sig}}(X, y)

    the kernel score of the signature kernel ``k_sig``, which is *strictly proper* on path
    measures with a suitable signature kernel: its expectation is minimised uniquely at
    ``\mu = `` the law of ``y`` (Issa, Horvath, Lemercier & Salvi, "Non-adversarial training
    of neural SDEs with signature kernel scores", NeurIPS 2023).

    This is the one metric in this module that scores the **path law** rather than a
    marginal: everything above compares ``(N, D)`` point clouds at a fixed time, and two
    processes with identical marginals at every ``t`` can have entirely different path
    measures (different autocorrelation, different transition rates).  Axis 1 of §6 names
    it first for that reason.

    Not implemented in Wave 0 by decision, not by oversight: ``sigkernel`` is not installed
    (``pyproject.toml`` extra ``sig``), and ``signatory`` is unmaintained and does not build
    against modern torch -- do not substitute it.  Implement against ``sigkernel``'s PDE
    solver, on paths normalised to a common time parametrisation and lead-lag or
    time-augmented so the kernel sees increments.
    """
    raise NotImplementedError(
        "signature_kernel_score is Wave 1: install the 'sig' extra (sigkernel) first. "
        "Do not substitute signatory (unmaintained, will not build)."
    )


# ---------------------------------------------------------------------------
# Self-check (§8.8): zero-at-truth, and the null floor vs n.
# ---------------------------------------------------------------------------


def _selfcheck(max_null_n: int = 2048) -> None:
    """Assert the estimators and print the measured null floors.

    ``max_null_n`` caps the null-floor table: exact OT is the cost here, so the default
    full table takes ~33 s while ``_selfcheck(512)`` takes ~9 s.  A pytest wrapper should
    pass 512 to stay inside the CPU smoke budget; the committed table in the module
    docstring is the full run.
    """
    g = torch.Generator().manual_seed(0)

    def gauss(n: int) -> Tensor:
        return torch.randn(n, 2, generator=g)

    # (1) Zero at truth.  W2 of a cloud with itself is exactly 0 (the identity coupling).
    #     The U-statistics are NOT: they are unbiased for two *independent* samples, and
    #     E[MMD^2_u] = 0 under P = Q means "0 on average over independent pairs", so they
    #     are checked against independent draws and against a genuine shift.
    a, a2 = gauss(512), gauss(512)
    assert w2(a, a, n_bootstrap=2, generator=g).value < 1e-9
    assert abs(mmd2(a, a2, bandwidth=1.5, n_bootstrap=2, generator=g).value) < 0.01
    assert abs(energy_distance(a, a2, n_bootstrap=2, generator=g).value) < 0.05
    shift = torch.tensor([1.0, 0.0])
    assert mmd2(a, a2 + shift, bandwidth=1.5, n_bootstrap=2, generator=g).value > 0.05
    assert energy_distance(a, a2 + shift, n_bootstrap=2, generator=g).value > 0.3

    # (2) A real shift is detected and W2 matches the analytic value for a pure
    #     translation, W2(N(0,I), N(m,I)) = ||m||.
    b = gauss(4096) + torch.tensor([1.0, 0.0])
    shifted = w2(gauss(4096), b, n_bootstrap=2, generator=g)
    assert abs(shifted.value - 1.0) < 0.05, shifted

    # (3) The entropic estimator is gone (Wave 0.7, ``_SINKHORN_REMOVED``) and the refusal is
    #     asserted here rather than left to a docstring: a fallback that silently reappears is
    #     exactly the §8.6 metric substitution this module forbids.  ``generator=g`` on every
    #     call above is load-bearing, not decoration -- without it ``_bootstrap_stderr`` draws
    #     its resample indices from the *global* RNG, which a ``python -m`` run never seeds.
    #     That is what made this self-check exit non-zero in 3 of 8 runs while the entropic
    #     path was still here (FINDINGS.md item 2): its ``OT_e(P,P)`` self-term on a resampled
    #     cloud had a heavy-tailed iteration count and occasionally blew the 200_000 cap.
    for bad in ("sinkhorn", "auto", "EXACT"):
        try:
            w2(gauss(64), gauss(64), method=bad, n_bootstrap=2, generator=g)
        except ValueError as exc:
            assert "removed in Wave 0.7" in str(exc), exc
        else:
            raise AssertionError(f"w2 accepted method={bad!r}")
    print(f"W2 exact (shift 1, n=4096)  = {shifted.value:.4f}  [analytic 1.0]")

    # (4) KL against the exact standard normal must be ~0 and log Z must be recovered.
    def log_gauss(z: Tensor) -> Tensor:
        return -0.5 * (z**2).sum(-1)  # unnormalised: log Z = log(2 pi)

    log_z = log_partition_grid(log_gauss, [-8.0, -8.0], [8.0, 8.0], n=601)
    assert abs(log_z - math.log(2 * math.pi)) < 1e-6, log_z
    print(f"log Z grid vs log(2pi)      = {log_z - math.log(2 * math.pi):.3e}")
    sample = gauss(8192)
    for k in (1, 3, 8):
        kl = kl_to_log_density(sample, log_gauss, k=k, log_z=log_z)
        assert abs(kl.value) < 5.0 * kl.mc_stderr + 0.05, (k, kl)
        print(f"KL(N(0,I)||N(0,I)) n=8192 k={k} = {kl.value:+.5f} +/- {kl.mc_stderr:.5f}")

    # (5) THE NULL FLOOR.  Two samples from the SAME law, at several n.  Every reported gap
    #     must exceed the floor at the n of that table.  Bandwidth is FIXED across n so the
    #     MMD column is comparable down the column.
    band = median_bandwidth(gauss(512), gauss(512))
    print(f"\nnull floor, N(0,I_2) vs itself, mean +/- sd over 20 pairs (h={band:.3f} fixed):")
    print(f"{'n':>6} {'W2':>22} {'MMD^2_u':>24} {'energy':>22}")
    for n in (nn for nn in (64, 128, 256, 512, 1024, 2048) if nn <= max_null_n):
        f = null_floor(gauss, n, n_repeats=20, bandwidth=band, generator=g)
        print(
            f"{n:>6} {f['w2'][0]:>10.5f}+/-{f['w2'][1]:<10.5f}"
            f" {f['mmd2'][0]:>+11.6f}+/-{f['mmd2'][1]:<10.6f}"
            f" {f['energy'][0]:>+10.6f}+/-{f['energy'][1]:<10.6f}"
        )
    print("OK")


if __name__ == "__main__":
    _selfcheck()
