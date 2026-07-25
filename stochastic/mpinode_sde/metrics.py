"""Distributional metrics for comparing two Monte-Carlo path ensembles.

``mpinode_sde.evaluation`` scores a model by the MSE of its ensemble *mean*
against the reference mean, plus a diffusion-recovery ratio.  Both are
first-moment statements: a model with the right mean and half the variance
scores perfectly.  This module compares the two ensembles as *distributions*
at every (time, initial-condition) marginal, then aggregates.

Input convention throughout: ``(P, T, B, d)`` = (paths, times, initial
conditions, state dim) -- exactly what ``evaluation._sde_ensemble`` returns.
The two ensembles must agree on ``(T, B, d)``; ``P`` may differ (a one-sample
reference is legal for CRPS / ranks / coverage, and is rejected by the
U-statistics, which need ``P >= 2``).

Estimators, and their bias:

===============  ==============================================================
energy_distance  unbiased U-statistic (Szekely-Rizzo); == MMD^2 with the
                 negative-distance kernel k(x,y) = -||x-y||
mmd_rbf          unbiased U-statistic MMD^2_u (Gretton et al.); may be < 0
crps             unbiased ("fair") kernel CRPS, E|X-y| - 0.5*U[|X-X'|]
sliced_w2/w2_1d  exact W2 between the two EMPIRICAL measures -- consistent but
                 biased UPWARD by O(sqrt(log P / P)); no cheap unbiased
                 estimator of W2 exists, so the bias is documented, not fixed
coverage         empirical frequency; interval endpoints are type-7
                 (linear-interpolation) sample quantiles, biased O(1/P)
rank_histogram   exact counts; the chi-square null (chi^2 with P dof) assumes
                 independent verification samples, which the paths of one SDE
                 across times are NOT -- hence the bootstrap stderr
===============  ==============================================================

Uncertainty: every scalar ships a ``*_stderr`` -- the standard deviation of
``n_boot`` nonparametric bootstrap replicates that resample the PATH axis of
both ensembles with replacement.  Paths are the independent replicates; times
and ICs are not.  **A difference between two methods smaller than these
stderrs is a null result and must be reported as one.**

Two gotchas specific to SDE ensembles, both real and both silent:

* **t=0 is a degenerate marginal.**  Every path starts on the shared initial
  condition, so at ``t = ts[0]`` the sample cloud is a single point: the rank
  histogram gets a hard spike at rank 0, coverage counts a zero-width
  interval, and the median-heuristic bandwidth is 0 (handled -- MMD^2 is
  exactly 0 there, not NaN).  Slice ``paths[:, 1:]`` if that marginal should
  not be in the average.
* **Do not pass the same tensor as both arguments.**  These estimators assume
  two *independent* draws.  ``energy_distance(x, x)`` returns
  ``-2 E||X-X'|| / P``, not 0, because the cross term then includes the zero
  diagonal.  Compare two independent ensembles (different Brownian seeds).

Performance: every pairwise computation is a batched tensor op over the
flattened ``N = T*B`` marginal axis -- no Python loop over P, T, B or over
pairs -- and everything stays on the device of the inputs.  Random draws
(bootstrap indices, slice projections) happen on CPU via the passed
``torch.Generator`` and are then moved to that device, matching the pattern in
``mpinode_sde.evaluation``.
"""
from __future__ import annotations

import math
from typing import Any

import torch

__all__ = [
    "coverage",
    "crps",
    "energy_distance",
    "ensemble_report",
    "mc_stderr",
    "mmd_rbf",
    "pit_ranks",
    "rank_histogram",
    "sliced_w2",
    "w2_1d",
]

# ---------------------------------------------------------------------------
# Memory.  A pairwise block holds one P_x x P_y matrix per marginal, i.e.
#
#     bytes = 4 * n_marginals * P_x * P_y            (float32)
#
# and the metrics hold two or three such blocks live at once:
#   energy_distance   n*(Px^2 + Py^2 + Px*Py)          (three distance blocks)
#   mmd_rbf           n*(Px+Py)^2 * ~3                 (pooled dist + kernel)
#   crps              n*d*(Px^2 + Px*Py) * 2           (per state component!)
#   bootstrap         + n_boot * n * (leading dims)    (the reduced replicates)
#
# At T=301, B=8, P=512 a single float32 energy block is 301*8*512^2*4 = 2.5 GB,
# so the flattened (t, IC) axis is CHUNKED: each block is capped at
# ``_BLOCK_BUDGET`` elements (~64 MB in float32).  Pass ``chunk=<n_marginals>``
# to override.  Chunking is exact -- the aggregate is a sum over marginals and
# the bootstrap resample is shared across chunks, so results are chunk-
# independent (bit-identical up to float summation order).
# ---------------------------------------------------------------------------
_BLOCK_BUDGET = 1 << 24


# --------------------------------------------------------------------------- #
# plumbing                                                                     #
# --------------------------------------------------------------------------- #
def _flat(paths: torch.Tensor) -> torch.Tensor:
    """``(P, T, B, d)`` -> ``(N, P, d)`` with ``N = T*B``: one d-dim marginal
    sample cloud per (time, initial condition)."""
    if paths.ndim != 4:
        raise ValueError(
            f"expected an ensemble shaped (P, T, B, d), got {tuple(paths.shape)}")
    p, t, b, d = paths.shape
    return paths.permute(1, 2, 0, 3).reshape(t * b, p, d)


def _prep(model_paths: torch.Tensor,
          ref_paths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate, promote to a common float dtype, flatten both ensembles."""
    if model_paths.ndim != 4 or ref_paths.ndim != 4:
        raise ValueError("both ensembles must be shaped (P, T, B, d)")
    if model_paths.shape[1:] != ref_paths.shape[1:]:
        raise ValueError(
            "model and reference ensembles must agree on (T, B, d); got "
            f"{tuple(model_paths.shape)} vs {tuple(ref_paths.shape)}")
    if model_paths.device != ref_paths.device:
        raise ValueError(
            f"both ensembles must be on one device; got {model_paths.device} "
            f"and {ref_paths.device}")
    dtype = torch.promote_types(model_paths.dtype, ref_paths.dtype)
    if not dtype.is_floating_point or dtype in (torch.float16, torch.bfloat16):
        dtype = torch.float32          # half-precision pairwise sums are junk
    return _flat(model_paths.to(dtype)), _flat(ref_paths.to(dtype))


def _boot_rows(n_paths: int, n_boot: int, *,
               generator: torch.Generator | None,
               device: torch.device) -> torch.Tensor:
    """``(1 + n_boot, n_paths)`` resample rows over the path axis.

    Row 0 is ``arange(n_paths)`` -- the identity, i.e. the point estimate -- so
    every metric computes its estimate and its bootstrap replicates through
    exactly the same code path.  Rows 1.. are drawn with replacement.

    Indices are drawn on CPU via ``generator`` and then moved to ``device``
    (reproducible across cpu/cuda/mps; see ``mpinode_sde.evaluation._gen``).
    """
    if generator is not None and generator.device.type != "cpu":
        raise ValueError(
            "pass a CPU torch.Generator: draws happen on CPU and are then "
            f"moved to the tensors' device, got {generator.device}")
    rows = torch.arange(n_paths).unsqueeze(0)
    if n_boot > 0:
        rows = torch.cat([rows, torch.randint(0, n_paths, (n_boot, n_paths),
                                              generator=generator)], dim=0)
    return rows.to(device)


def _counts(rows: torch.Tensor, n_paths: int,
            dtype: torch.dtype) -> torch.Tensor:
    """``(R, n_paths)`` multiplicity of each original path in each resample."""
    c = torch.zeros(rows.shape[0], n_paths, device=rows.device, dtype=dtype)
    return c.scatter_add_(1, rows, torch.ones_like(c))


def _quad(m: torch.Tensor, cx: torch.Tensor, cy: torch.Tensor) -> torch.Tensor:
    """``out[r, ...] = cx[r] @ M[...] @ cy[r]``, batched over the leading dims.

    ``m``: (..., P, Q); ``cx``: (R, P); ``cy``: (R, Q)  ->  (R, ...).
    Written as one BLAS ``matmul`` plus a reduction rather than an einsum so
    the R bootstrap replicates cost one GEMM on CUDA, not R passes.
    """
    lead = m.shape[:-2]
    p, q = m.shape[-2], m.shape[-1]
    mc = torch.matmul(m.reshape(-1, p, q), cy.transpose(0, 1))    # (n, P, R)
    out = (mc * cx.transpose(0, 1).unsqueeze(0)).sum(dim=1)       # (n, R)
    return out.transpose(0, 1).reshape((cx.shape[0],) + lead)


def _lin(v: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """``out[r, ...] = sum_i c[r, i] * v[..., i]``.  v: (..., P); c: (R, P)."""
    lead = v.shape[:-1]
    out = v.reshape(-1, v.shape[-1]) @ c.transpose(0, 1)          # (n, R)
    return out.transpose(0, 1).reshape((c.shape[0],) + lead)


def _cross_mean(m: torch.Tensor, cx: torch.Tensor,
                cy: torch.Tensor) -> torch.Tensor:
    """Mean over all P*Q ordered cross pairs (unbiased for E[M(X, Y)])."""
    return _quad(m, cx, cy) / (m.shape[-2] * m.shape[-1])


def _self_ustat(m: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Unbiased within-sample U-statistic ``1/(P(P-1)) sum_{i != j} M_ij``.

    Under a bootstrap resample the sum runs over ordered pairs of *positions*
    p != q, so the weighted diagonal ``sum_i c_i M_ii`` (which the quadratic
    form ``c^T M c`` includes once per position) is subtracted.  For a distance
    matrix ``M_ii == 0`` and the correction vanishes; for the RBF kernel it is
    exactly the ``k(x, x) = 1`` term that makes MMD^2_u biased if forgotten.
    """
    p = m.shape[-1]
    if p < 2:
        raise ValueError("a within-sample U-statistic needs at least 2 paths")
    diag = torch.diagonal(m, dim1=-2, dim2=-1)                    # (..., P)
    return (_quad(m, c, c) - _lin(diag, c)) / (p * (p - 1))


def _chunks(n: int, per_marginal: int, chunk: int | None):
    """Slices over the flattened (t, IC) axis, each block <= _BLOCK_BUDGET."""
    step = int(chunk) if chunk else max(
        1, min(n, _BLOCK_BUDGET // max(1, per_marginal)))
    for i in range(0, n, step):
        yield slice(i, min(i + step, n))


def _quantile_sorted(xs: torch.Tensor, p: float, dim: int) -> torch.Tensor:
    """Type-7 (linear-interpolation) quantile of values already sorted on
    ``dim``; identical convention to ``torch.quantile``'s default, but
    sort-based so it works on every backend and has no input-size ceiling."""
    n = xs.shape[dim]
    h = p * (n - 1)
    lo = math.floor(h)
    hi = min(lo + 1, n - 1)
    a, b = xs.select(dim, lo), xs.select(dim, hi)
    return a + (b - a) * (h - lo)


def mc_stderr(replicates: torch.Tensor) -> float:
    """Monte-Carlo standard error of a statistic: the sample standard
    deviation (ddof=1) of its bootstrap replicates.  NaN with < 2 replicates.
    """
    if replicates.numel() < 2:
        return float("nan")
    return float(replicates.detach().std(unbiased=True).cpu())


def _pair(vals: torch.Tensor, name: str) -> dict[str, float]:
    """``vals[0]`` is the point estimate, ``vals[1:]`` the bootstrap replicates."""
    return {name: float(vals[0].detach().cpu()),
            f"{name}_stderr": mc_stderr(vals[1:])}


# --------------------------------------------------------------------------- #
# 1. energy distance                                                           #
# --------------------------------------------------------------------------- #
def energy_distance(model_paths: torch.Tensor, ref_paths: torch.Tensor, *,
                    n_boot: int = 64,
                    generator: torch.Generator | None = None,
                    chunk: int | None = None) -> dict[str, float]:
    """Energy distance between the two ensembles, averaged over marginals.

    Estimator -- **unbiased U-statistic** of

        E(X, Y) = 2 E||X - Y|| - E||X - X'|| - E||Y - Y'||   (>= 0, == 0 iff
                                                              X and Y agree
                                                              in distribution)

    i.e. per (time, IC) marginal

        Ehat = 2/(Px Py) sum_ij ||x_i - y_j||
             - 1/(Px(Px-1)) sum_{i!=j} ||x_i - x_j||
             - 1/(Py(Py-1)) sum_{i!=j} ||y_i - y_j||

    aggregated as the plain mean over the ``N = T*B`` marginals.  This is
    exactly MMD^2 with the negative-distance kernel ``k(x,y) = -||x-y||``, so
    it has no bandwidth to tune -- the reason it is the workhorse here.
    Distances are full d-dimensional Euclidean norms (not per-component).
    """
    x, y = _prep(model_paths, ref_paths)
    n, px, _ = x.shape
    py = y.shape[1]
    if px < 2 or py < 2:
        raise ValueError(
            f"energy_distance needs >= 2 paths in both ensembles, got "
            f"P_model={px}, P_ref={py}")
    rows_x = _boot_rows(px, n_boot, generator=generator, device=x.device)
    rows_y = _boot_rows(py, n_boot, generator=generator, device=x.device)
    cx = _counts(rows_x, px, x.dtype)
    cy = _counts(rows_y, py, x.dtype)

    total = torch.zeros(rows_x.shape[0], device=x.device, dtype=x.dtype)
    for sl in _chunks(n, px * px + py * py + px * py, chunk):
        xs, ys = x[sl], y[sl]
        val = (2.0 * _cross_mean(torch.cdist(xs, ys), cx, cy)
               - _self_ustat(torch.cdist(xs, xs), cx)
               - _self_ustat(torch.cdist(ys, ys), cy))            # (R, n_chunk)
        total += val.sum(dim=-1)
    return _pair(total / n, "energy_distance")


# --------------------------------------------------------------------------- #
# 2. sliced / 1-D Wasserstein-2                                                #
# --------------------------------------------------------------------------- #
def _w2sq_sorted(x: torch.Tensor, y: torch.Tensor,
                 rows_x: torch.Tensor, rows_y: torch.Tensor,
                 proj: torch.Tensor | None,
                 chunk: int | None) -> torch.Tensor:
    """``(R, K)`` mean-over-marginals squared 1-D W2 along K directions.

    ``proj`` is (K, d) unit directions, or ``None`` for the d state components.
    Equal sample sizes let the exact empirical 1-D W2 be read off the sorted
    samples: ``W2^2 = (1/P) sum_k (x_(k) - y_(k))^2``.
    """
    n, p, d = x.shape
    r = rows_x.shape[0]
    k = d if proj is None else proj.shape[0]
    total = torch.zeros(r, k, device=x.device, dtype=x.dtype)
    for sl in _chunks(n, 2 * r * p * k, chunk):
        xs, ys = x[sl], y[sl]
        if proj is not None:
            xs, ys = xs @ proj.transpose(0, 1), ys @ proj.transpose(0, 1)
        xg = xs[:, rows_x, :].permute(1, 0, 2, 3)        # (R, n_chunk, P, K)
        yg = ys[:, rows_y, :].permute(1, 0, 2, 3)
        xg, _ = torch.sort(xg, dim=2)
        yg, _ = torch.sort(yg, dim=2)
        total += ((xg - yg) ** 2).mean(dim=2).sum(dim=1)
    return total / n


def w2_1d(model_paths: torch.Tensor, ref_paths: torch.Tensor, *,
          n_boot: int = 64, generator: torch.Generator | None = None,
          chunk: int | None = None) -> dict:
    """Exact 1-D Wasserstein-2 per state component, via sorting.

    Estimator -- the **exact W2 between the two empirical measures**: with
    equal sample sizes the optimal coupling is the sorted one, so per marginal
    and component ``W2^2 = (1/P) sum_k (x_(k) - y_(k))^2``.  It is consistent
    but **biased upward** (each empirical measure differs from its population
    law by O(P^-1/2); at P paths against a point-identical law the estimator
    still reports ~sqrt(log P / P), not 0).  There is no cheap unbiased
    estimator of W2 -- use ``energy_distance`` when unbiasedness matters.

    Reported per component c: ``sqrt(mean over marginals of W2^2)``; the
    headline ``w2_1d`` is the mean of those over components.
    """
    x, y = _prep(model_paths, ref_paths)
    if x.shape[1] != y.shape[1]:
        raise ValueError(
            "w2_1d needs equal path counts (the sorted coupling is only exact "
            f"for equal sample sizes); got {x.shape[1]} and {y.shape[1]}")
    rows_x = _boot_rows(x.shape[1], n_boot, generator=generator,
                        device=x.device)
    rows_y = _boot_rows(y.shape[1], n_boot, generator=generator,
                        device=x.device)
    per_dim = _w2sq_sorted(x, y, rows_x, rows_y, None, chunk).sqrt()  # (R, d)
    out: dict[str, Any] = _pair(per_dim.mean(dim=1), "w2_1d")
    out["w2_1d_per_dim"] = [float(v) for v in per_dim[0].detach().cpu()]
    return out


def sliced_w2(model_paths: torch.Tensor, ref_paths: torch.Tensor, *,
              n_proj: int = 64, n_boot: int = 64,
              generator: torch.Generator | None = None,
              chunk: int | None = None) -> dict:
    """Sliced Wasserstein-2 over random projections of each d-dim marginal.

    Estimator -- ``SW2^2 = E_theta [ W2^2(theta#mu, theta#nu) ]`` with theta
    uniform on the unit sphere S^(d-1), Monte-Carlo'd over ``n_proj`` seeded
    directions and each 1-D W2 taken **exactly** by sorting (same estimator,
    and same upward bias, as :func:`w2_1d`).

    Reported ``sliced_w2 = sqrt(mean over marginals and projections of W2^2)``.
    Sanity check: for isotropic Gaussians ``N(m1, s^2 I)`` vs ``N(m2, s^2 I)``
    the exact value is ``||m1 - m2|| / sqrt(d)``.

    Directions are drawn on CPU via ``generator`` then moved to the input
    device, so the value is reproducible from the generator's seed (unlike the
    other metrics, the *point* estimate here depends on the generator).
    """
    x, y = _prep(model_paths, ref_paths)
    if x.shape[1] != y.shape[1]:
        raise ValueError(
            "sliced_w2 needs equal path counts (the sorted coupling is only "
            f"exact for equal sample sizes); got {x.shape[1]} and {y.shape[1]}")
    d = x.shape[2]
    proj = torch.randn((n_proj, d), generator=generator, dtype=x.dtype)
    proj = (proj / proj.norm(dim=1, keepdim=True)).to(x.device)
    rows_x = _boot_rows(x.shape[1], n_boot, generator=generator,
                        device=x.device)
    rows_y = _boot_rows(y.shape[1], n_boot, generator=generator,
                        device=x.device)
    w2sq = _w2sq_sorted(x, y, rows_x, rows_y, proj, chunk)          # (R, K)
    out = _pair(w2sq.mean(dim=1).sqrt(), "sliced_w2")
    out["sliced_w2_n_proj"] = int(n_proj)
    return out


# --------------------------------------------------------------------------- #
# 3. Gaussian-kernel MMD                                                       #
# --------------------------------------------------------------------------- #
def mmd_rbf(model_paths: torch.Tensor, ref_paths: torch.Tensor, *,
            n_boot: int = 64, generator: torch.Generator | None = None,
            chunk: int | None = None) -> dict[str, float]:
    """Unbiased MMD^2 with a Gaussian kernel at the median-heuristic bandwidth.

    Estimator -- **unbiased U-statistic** ``MMD^2_u`` (Gretton et al. 2012):

        MMD^2_u = 1/(Px(Px-1)) sum_{i!=j} k(x_i, x_j)
                + 1/(Py(Py-1)) sum_{i!=j} k(y_i, y_j)
                - 2/(Px Py)    sum_ij    k(x_i, y_j),
        k(u, v) = exp(-||u - v||^2 / (2 sigma^2)).

    Being unbiased it can come out slightly **negative** when the two laws
    agree -- that is correct behaviour, not a bug, and is exactly what makes a
    null result readable against ``mmd_rbf_stderr``.

    Bandwidth -- the median heuristic *per marginal*: sigma is the median of
    the off-diagonal pairwise distances of the pooled (model + reference)
    sample at that (time, IC).  Per-marginal is the right call here because a
    single global bandwidth would be set by the spread of the orbit across
    time and would flatten every marginal kernel to 1.  The aggregate
    therefore mixes kernels; ``mmd_rbf_bandwidth`` reports the mean sigma.
    """
    x, y = _prep(model_paths, ref_paths)
    n, px, _ = x.shape
    py = y.shape[1]
    if px < 2 or py < 2:
        raise ValueError(
            f"mmd_rbf needs >= 2 paths in both ensembles, got P_model={px}, "
            f"P_ref={py}")
    rows_x = _boot_rows(px, n_boot, generator=generator, device=x.device)
    rows_y = _boot_rows(py, n_boot, generator=generator, device=x.device)
    cx = _counts(rows_x, px, x.dtype)
    cy = _counts(rows_y, py, x.dtype)

    m = px + py
    iu = torch.triu_indices(m, m, offset=1, device=x.device)
    total = torch.zeros(rows_x.shape[0], device=x.device, dtype=x.dtype)
    band = torch.zeros((), device=x.device, dtype=x.dtype)
    for sl in _chunks(n, 3 * m * m, chunk):
        z = torch.cat([x[sl], y[sl]], dim=1)                  # (n_chunk, M, d)
        dzz = torch.cdist(z, z)
        sigma = dzz[:, iu[0], iu[1]].median(dim=1).values     # (n_chunk,)
        # A DEGENERATE marginal (every pooled point coincident) has median 0 --
        # and every SDE ensemble here has one: at t=0 all paths sit on the
        # shared IC.  Flooring at `eps` rather than `tiny` keeps sigma**2 a
        # normal number, so 0/(2 sigma^2) = 0, k == 1 everywhere and MMD^2_u
        # collapses to exactly 0 -- the right answer.  Flooring at `tiny`
        # underflows the square to 0 and poisons the whole report with NaN.
        sigma = sigma.clamp_min(torch.finfo(x.dtype).eps)
        band = band + sigma.sum()
        kzz = torch.exp(-(dzz ** 2) / (2.0 * sigma[:, None, None] ** 2))
        val = (_self_ustat(kzz[:, :px, :px], cx)
               + _self_ustat(kzz[:, px:, px:], cy)
               - 2.0 * _cross_mean(kzz[:, :px, px:], cx, cy))
        total += val.sum(dim=-1)
    out = _pair(total / n, "mmd_rbf")
    out["mmd_rbf_bandwidth"] = float((band / n).cpu())
    return out


# --------------------------------------------------------------------------- #
# 4. CRPS                                                                      #
# --------------------------------------------------------------------------- #
def crps(model_paths: torch.Tensor, ref_paths: torch.Tensor, *,
         n_boot: int = 64, generator: torch.Generator | None = None,
         chunk: int | None = None) -> dict:
    """Continuous ranked probability score of the model ensemble against every
    reference sample, per state component.

    Estimator -- the **unbiased ("fair") kernel form**

        CRPS(F, y) = E|X - y| - 0.5 E|X - X'|,   X, X' ~ F iid,

    with ``E|X - y|`` the plain mean over the Px model paths and ``E|X - X'||``
    the *U-statistic* ``1/(Px(Px-1)) sum_{i!=j}`` -- using the V-statistic
    (``1/Px^2``, i.e. keeping the zero diagonal) instead would inflate the
    score by ``0.5 E|X-X'| / Px``, which at Px = 32 is a ~1.6% penalty on a
    perfect model.  Averaged over reference samples, marginals and components.

    Lower is better; a point-mass forecast reduces to MAE.  For a Gaussian
    ``F = N(mu, sigma^2)`` the closed form is
    ``sigma[w(2 Phi(w) - 1) + 2 phi(w) - 1/sqrt(pi)]``, ``w = (y - mu)/sigma``.
    """
    x, y = _prep(model_paths, ref_paths)
    n, px, d = x.shape
    py = y.shape[1]
    if px < 2:
        raise ValueError(f"crps needs >= 2 model paths, got {px}")
    rows_x = _boot_rows(px, n_boot, generator=generator, device=x.device)
    rows_y = _boot_rows(py, n_boot, generator=generator, device=x.device)
    cx = _counts(rows_x, px, x.dtype)
    cy = _counts(rows_y, py, x.dtype)

    xc, yc = x.transpose(1, 2), y.transpose(1, 2)             # (N, d, P)
    total = torch.zeros(rows_x.shape[0], d, device=x.device, dtype=x.dtype)
    for sl in _chunks(n, 2 * d * (px * py + px * px), chunk):
        xs, ys = xc[sl], yc[sl]
        dxy = (xs.unsqueeze(-1) - ys.unsqueeze(-2)).abs()     # (n_c, d, Px, Py)
        dxx = (xs.unsqueeze(-1) - xs.unsqueeze(-2)).abs()     # (n_c, d, Px, Px)
        val = _cross_mean(dxy, cx, cy) - 0.5 * _self_ustat(dxx, cx)
        total += val.sum(dim=1)                               # (R, d)
    per_dim = total / n
    out: dict[str, Any] = _pair(per_dim.mean(dim=1), "crps")
    out["crps_per_dim"] = [float(v) for v in per_dim[0].detach().cpu()]
    return out


# --------------------------------------------------------------------------- #
# 5. PIT ranks / rank histogram                                                #
# --------------------------------------------------------------------------- #
def pit_ranks(model_paths: torch.Tensor, ref_paths: torch.Tensor, *,
              chunk: int | None = None) -> torch.Tensor:
    """Rank of every reference sample inside the model ensemble.

    Returns an int64 tensor shaped ``(T, B, P_ref, d)`` with values in
    ``[0, P_model]``: ``rank = #{i : x_i < y}``, the discrete PIT.  Divide by
    ``P_model`` for a PIT value in [0, 1]; bin for a rank (Talagrand)
    histogram.  Ties -- measure zero for a continuous law, but not for a
    duplicated sample -- count as strictly-below only, so an exactly repeated
    value lands in the lower bin.

    This is the raw diagnostic; :func:`rank_histogram` carries the uniformity
    statistic and its bootstrap standard error.
    """
    x, y = _prep(model_paths, ref_paths)
    n, px, d = x.shape
    py = y.shape[1]
    xc, yc = x.transpose(1, 2), y.transpose(1, 2)             # (N, d, P)
    out = torch.empty(n, py, d, dtype=torch.long, device=x.device)
    for sl in _chunks(n, d * px * py, chunk):
        below = (xc[sl].unsqueeze(-1) < yc[sl].unsqueeze(-2))  # (n_c,d,Px,Py)
        out[sl] = below.sum(dim=-2).transpose(1, 2)            # (n_c, Py, d)
    _, t, b, _ = model_paths.shape
    return out.reshape(t, b, py, d)


def rank_histogram(model_paths: torch.Tensor, ref_paths: torch.Tensor, *,
                   n_boot: int = 64,
                   generator: torch.Generator | None = None,
                   chunk: int | None = None) -> dict:
    """Rank (Talagrand) histogram of the reference samples in the model
    ensemble, plus two uniformity statistics.

    A calibrated ensemble puts each reference sample uniformly among the
    ``P_model + 1`` rank bins.  Under-dispersion gives a U shape (reference
    falls outside the ensemble), over-dispersion a dome, bias a slope.

    Returned keys:
      ``rank_hist``                 relative frequencies, length ``P_model+1``
      ``rank_hist_n``               total number of ranked reference samples
      ``rank_chisq_reduced``        chi^2 / dof with ``dof = P_model``:
                                    ``sum_k (n_k - e)^2 / e``, ``e = n/(P+1)``.
                                    == 1 in expectation for a calibrated
                                    ensemble of *independent* samples.
      ``rank_reliability_index``    ``sum_k |f_k - 1/(P+1)|`` in [0, 2P/(P+1)];
                                    0 == perfectly flat.

    The chi^2 null (chi^2 with P dof) assumes independent verification
    samples.  Paths of one SDE observed at many times are strongly dependent,
    so read the reduced chi^2 against ``rank_chisq_reduced_stderr`` (bootstrap
    over paths), not against a textbook p-value.
    """
    x, y = _prep(model_paths, ref_paths)
    n, px, d = x.shape
    py = y.shape[1]
    rows_x = _boot_rows(px, n_boot, generator=generator, device=x.device)
    rows_y = _boot_rows(py, n_boot, generator=generator, device=x.device)
    cx = _counts(rows_x, px, x.dtype)
    cy = _counts(rows_y, py, x.dtype)
    r = rows_x.shape[0]

    xc, yc = x.transpose(1, 2), y.transpose(1, 2)             # (N, d, P)
    hist = torch.zeros(r, px + 1, device=x.device, dtype=x.dtype)
    for sl in _chunks(n, d * px * py + r * d * py, chunk):
        below = (xc[sl].unsqueeze(-1) < yc[sl].unsqueeze(-2)).to(x.dtype)
        # ranks of the RESAMPLED model ensemble: sum_i c_i * 1[x_i < y]
        ranks = _lin(below.transpose(-1, -2), cx)             # (R, n_c, d, Py)
        ranks = ranks.round().clamp_(0, px).to(torch.long).reshape(r, -1)
        w = cy.view(r, 1, 1, py).expand(r, sl.stop - sl.start, d, py)
        hist.scatter_add_(1, ranks, w.reshape(r, -1))

    total = hist.sum(dim=1, keepdim=True)
    freq = hist / total
    expect = total / (px + 1)
    chisq_red = (((hist - expect) ** 2) / expect).sum(dim=1) / px
    reliability = (freq - 1.0 / (px + 1)).abs().sum(dim=1)

    out: dict[str, Any] = _pair(chisq_red, "rank_chisq_reduced")
    out.update(_pair(reliability, "rank_reliability_index"))
    out["rank_hist"] = [float(v) for v in freq[0].detach().cpu()]
    out["rank_hist_n"] = int(total[0, 0].detach().cpu())
    return out


# --------------------------------------------------------------------------- #
# 6. interval coverage                                                         #
# --------------------------------------------------------------------------- #
def coverage(model_paths: torch.Tensor, ref_paths: torch.Tensor, *,
             levels: tuple[float, ...] = (0.5, 0.9), n_boot: int = 64,
             generator: torch.Generator | None = None,
             chunk: int | None = None) -> dict[str, float]:
    """Empirical coverage of the model ensemble's central intervals.

    For each nominal level L, each marginal and each state component the
    interval is ``[q_{(1-L)/2}, q_{(1+L)/2}]`` of the model paths, with
    type-7 (linear-interpolation) sample quantiles -- the ``torch.quantile``
    default, biased O(1/P) at finite path counts.  The score is the fraction
    of reference samples falling inside (endpoints inclusive), pooled over
    marginals, reference samples and components.

    Keys are ``coverage_50`` / ``coverage_90`` for the default levels (the
    level rendered as a percentage), each with a ``_stderr``.  A calibrated
    model returns the nominal level; below-nominal means under-dispersed.
    """
    x, y = _prep(model_paths, ref_paths)
    n, px, d = x.shape
    py = y.shape[1]
    rows_x = _boot_rows(px, n_boot, generator=generator, device=x.device)
    rows_y = _boot_rows(py, n_boot, generator=generator, device=x.device)
    cy = _counts(rows_y, py, x.dtype)
    r = rows_x.shape[0]

    hits = torch.zeros(len(levels), r, device=x.device, dtype=x.dtype)
    for sl in _chunks(n, r * px * d + r * py * d, chunk):
        xg = x[sl][:, rows_x, :].permute(1, 0, 2, 3)          # (R, n_c, Px, d)
        xg, _ = torch.sort(xg, dim=2)
        ys = y[sl].unsqueeze(0)                               # (1, n_c, Py, d)
        for li, level in enumerate(levels):
            lo = _quantile_sorted(xg, (1.0 - level) / 2.0, 2).unsqueeze(2)
            hi = _quantile_sorted(xg, (1.0 + level) / 2.0, 2).unsqueeze(2)
            inside = ((ys >= lo) & (ys <= hi)).to(x.dtype)    # (R, n_c, Py, d)
            hits[li] += (inside * cy.view(r, 1, py, 1)).sum(dim=(1, 2, 3))

    out: dict[str, float] = {}
    for li, level in enumerate(levels):
        out.update(_pair(hits[li] / (n * py * d),
                         f"coverage_{round(level * 100)}"))
    return out


# --------------------------------------------------------------------------- #
# report                                                                       #
# --------------------------------------------------------------------------- #
def ensemble_report(model_paths: torch.Tensor, ref_paths: torch.Tensor, *,
                    generator: torch.Generator | None = None,
                    n_boot: int = 64, n_proj: int = 64,
                    levels: tuple[float, ...] = (0.5, 0.9),
                    chunk: int | None = None) -> dict:
    """Every distributional metric plus its stderr, in one JSON-ready dict.

    Keys (floats unless noted)::

        energy_distance          energy_distance_stderr
        mmd_rbf                  mmd_rbf_stderr          mmd_rbf_bandwidth
        sliced_w2                sliced_w2_stderr        sliced_w2_n_proj (int)
        w2_1d                    w2_1d_stderr            w2_1d_per_dim (list)
        crps                     crps_stderr             crps_per_dim  (list)
        rank_chisq_reduced       rank_chisq_reduced_stderr
        rank_reliability_index   rank_reliability_index_stderr
        rank_hist (list)         rank_hist_n (int)
        coverage_50              coverage_50_stderr
        coverage_90              coverage_90_stderr
        n_paths_model n_paths_ref n_times n_ics state_dim   (ints)

    The single ``generator`` is consumed in sequence by the metrics, so the
    whole report is reproducible from its seed.  Metrics needing equal path
    counts (``sliced_w2``, ``w2_1d``) or ``P >= 2`` (the U-statistics) are
    skipped -- their keys omitted -- when the input cannot support them, so a
    one-sample reference still yields a report.
    """
    if generator is None:
        generator = torch.Generator().manual_seed(0)
    p_model, t, b, d = model_paths.shape
    p_ref = ref_paths.shape[0]
    kw: dict[str, Any] = {"n_boot": n_boot, "generator": generator,
                          "chunk": chunk}

    out: dict = {}
    if p_model >= 2 and p_ref >= 2:
        out.update(energy_distance(model_paths, ref_paths, **kw))
        out.update(mmd_rbf(model_paths, ref_paths, **kw))
    if p_model == p_ref:
        out.update(sliced_w2(model_paths, ref_paths, n_proj=n_proj, **kw))
        out.update(w2_1d(model_paths, ref_paths, **kw))
    if p_model >= 2:
        out.update(crps(model_paths, ref_paths, **kw))
    out.update(rank_histogram(model_paths, ref_paths, **kw))
    out.update(coverage(model_paths, ref_paths, levels=levels, **kw))
    out.update(n_paths_model=int(p_model), n_paths_ref=int(p_ref),
               n_times=int(t), n_ics=int(b), state_dim=int(d))
    return out
