"""Multiple-shooting continuity penalties for the Neural SDE.

The MIC curriculum splits a trajectory into K segments, rolls each out from its
own initial condition, and penalises the gap between a segment's predicted
endpoint and the observed state at the next boundary.  For an ODE that gap is a
difference of two *points*.  For an SDE the segment endpoint is a *distribution*,
and the pointwise squared error stops being a fitting term:

    X = model endpoint,  Y = observed boundary state,  X independent of Y
    E||X - Y||^2 = ||E X - E Y||^2 + tr Var(X) + tr Var(Y)

The last term is a constant the model cannot touch (an irreducible floor), and
``tr Var(X)`` is a *penalty on the model's own diffusion*.  At the true model the
penalty equals ``2 tr Var(Y)``, not zero, and its minimiser over the diffusion
magnitude is g == 0.  ``mpinode_sde.losses.continuity_loss`` is that penalty, and
``training.train_sde`` feeds it independent noise streams (``_ROLE_NOISE`` for
the model rollout, ``_ROLE_DATA`` for the targets), so this is the case the repo
currently implements.  See ``docs/wave1_shooting.md``.

Two sound replacements, both drop-in for ``continuity_loss``:

``crn``     Common random numbers.  Drive the model rollout and the target
            rollout with the SAME Brownian increments.  Then Cov(X, Y) != 0,
            E||X - Y||^2 becomes a *strong* (pathwise) error, and it is zero
            exactly when the model reproduces the truth.  The penalty function
            is unchanged -- validity comes entirely from the caller coupling the
            noise via ``crn_noise`` + ``crn_segment_noise``.  Requires access to
            the data-generating Brownian path, so it is a SYNTHETIC-DATA-ONLY
            technique and must be flagged as such in any write-up.

``energy``  Distributional continuity.  Replace the pointwise gap by the energy
            distance between the model's segment-end ensemble and the observed
            boundary sample.  With a single observed state per IC (the realistic
            case) the estimator is twice the energy score, a strictly proper
            scoring rule, so it is still minimised at the true law.

``CONTINUITY_LOSSES`` maps the config string to the callable; all three share the
call convention ``fn(seg_endpoints, seg_true_starts, *, device=None)``.

Everything here is batched (no Python loop over paths or batch elements),
device-agnostic, and seeded through CPU ``torch.Generator``s in the style of
``evaluation._sde_ensemble``.
"""
from __future__ import annotations

from collections.abc import Sequence

import torch

from mpinode_sde.integrate import sde_n_steps
from mpinode_sde.losses import continuity_loss

__all__ = [
    "crn_noise",
    "crn_segment_noise",
    "crn_continuity_loss",
    "energy_distance",
    "energy_continuity_loss",
    "CONTINUITY_LOSSES",
]


# --------------------------------------------------------------------------
# (a) common random numbers
# --------------------------------------------------------------------------

def crn_noise(ts: torch.Tensor, batch: int, dim: int, *, dt: float,
              generator: torch.Generator | None = None,
              dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Raw standard-normal increments for one full rollout over ``ts``.

    Shape ``(sde_n_steps(ts, dt), batch, dim)`` -- exactly what ``integrate_sde``
    accepts as ``noise=``.  Drawn on CPU (``integrate_sde`` moves it), so cpu /
    cuda / mps agree bit-for-bit.

    Pass the SAME block to the target rollout and (sliced by
    ``crn_segment_noise``) to every model segment rollout; that coupling is what
    makes ``crn_continuity_loss`` a legitimate objective.
    """
    return torch.randn((sde_n_steps(ts, dt), batch, dim),
                       generator=generator, dtype=dtype)


def crn_segment_noise(noise: torch.Tensor, ts: torch.Tensor,
                      seg_ts: torch.Tensor, *, dt: float) -> torch.Tensor:
    """The rows of a full-rollout ``noise`` block belonging to sub-grid ``seg_ts``.

    Segment step j uses global fine step ``offset + j`` with
    ``offset = (seg_ts[0] - ts[0]) / dt``, so the model segment sees the very
    increments that drove the target over the same wall-clock interval.
    Requires ``seg_ts[0]`` to land on the fine grid (guaranteed when the
    observation grid does, which ``integrate_sde`` already enforces).
    """
    rel = (float(seg_ts[0]) - float(ts[0])) / dt
    offset = round(rel)
    if abs(rel - offset) > 0.25:      # same index tolerance integrate_sde uses
        raise ValueError(
            f"segment start {float(seg_ts[0])} is not on the dt={dt} fine grid "
            f"of ts[0]={float(ts[0])}")
    n = sde_n_steps(seg_ts, dt)
    if offset + n > noise.shape[0]:
        raise ValueError(
            f"segment needs fine steps [{offset}, {offset + n}) but the noise "
            f"block only has {noise.shape[0]}; it must come from crn_noise on "
            "the FULL grid")
    return noise[offset:offset + n]


def crn_continuity_loss(seg_endpoints: Sequence[torch.Tensor],
                        seg_true_starts: Sequence[torch.Tensor], *,
                        device: torch.device | str | None = None
                        ) -> torch.Tensor:
    """Pathwise shooting gap under common random numbers.

    Numerically identical to ``losses.continuity_loss`` -- the fix is upstream,
    not here.  It is only sound when the caller drove the model segments and the
    target trajectory with the same increments (``crn_noise`` /
    ``crn_segment_noise``); called on independently-driven rollouts it silently
    degrades back to the variance-penalising term this module exists to replace.

    Caveat for the write-up: the strong error also pins the Brownian *frame*.
    With the diagonal, softplus-positive ``DiffusionHead`` that is harmless
    (g is identified), but for a general matrix diffusion ``g`` and ``gQ``
    (Q orthogonal) induce the same law while only one has zero strong error.
    """
    return continuity_loss(seg_endpoints, seg_true_starts, device=device)


# --------------------------------------------------------------------------
# (b) distributional continuity
# --------------------------------------------------------------------------

def energy_distance(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Unbiased energy distance between the sample sets ``x`` and ``y``.

    ``x``: (..., m, d), ``y``: (..., n, d); returns (...) -- leading dims are
    independent problems evaluated in one batched ``cdist``.

        E^2 = 2 E||X - Y|| - E||X - X'|| - E||Y - Y'||

    estimated by the U-statistic (within-sample sums exclude the diagonal, which
    is what makes it unbiased -- and lets a single estimate go slightly
    negative; that is expected, not a bug).  E^2 >= 0 with equality iff the two
    laws agree, so it constrains the whole distribution, not just the mean.

    ``n == 1`` (one observed boundary state, the realistic case) drops the
    undefined within-``y`` term and leaves exactly twice the energy score
    ``E||X - y|| - 0.5 E||X - X'||`` -- a strictly proper scoring rule, hence
    still minimised in expectation at the true law.  ``m == 1`` is refused: with
    one model path there is no ensemble and the estimator collapses to
    ``2||x - y||``, a pointwise penalty with the same bias as the original.

    Units are LENGTH, not length^2 -- ``mic_continuity_weight`` needs retuning.

    ``metrics.energy_distance`` (a sibling wave-1 route) is the same estimator
    on the EVALUATION side: (n_paths, T, B, d) in, ``dict[str, float]`` with a
    bootstrap CI out, and it requires >= 2 paths in BOTH ensembles. That
    contract cannot serve a training loss (not a differentiable tensor, and it
    rejects the n == 1 single-observation case). The shared part is the four
    lines below; deduplicate later if it is worth the coupling.
    """
    m, n = x.shape[-2], y.shape[-2]
    if m < 2:
        raise ValueError(
            "energy_distance needs m >= 2 model samples; got 1. Roll the "
            "segment for cfg.sde_n_paths paths (batch them into the batch dim, "
            "see evaluation._sde_ensemble) and stack them on a leading dim.")
    # cdist is the tuned kernel (and has a finite subgradient at coincident
    # points on torch >= 2); the zero diagonal of the within-terms contributes
    # nothing to the sums, so no masking is needed.
    out = 2.0 * torch.cdist(x, y).mean((-2, -1))
    out = out - torch.cdist(x, x).sum((-2, -1)) / (m * (m - 1))
    if n > 1:
        out = out - torch.cdist(y, y).sum((-2, -1)) / (n * (n - 1))
    return out


def _as_ensemble(t: torch.Tensor, what: str) -> torch.Tensor:
    """(P, B, d) or (B, d) -> (B, P, d), the layout ``cdist`` batches over."""
    if t.ndim == 2:
        t = t.unsqueeze(0)
    elif t.ndim != 3:
        raise ValueError(
            f"{what} must be (n_paths, B, d) or (B, d), got {tuple(t.shape)}")
    return t.permute(1, 0, 2)


def energy_continuity_loss(seg_endpoints: Sequence[torch.Tensor],
                           seg_true_starts: Sequence[torch.Tensor], *,
                           device: torch.device | str | None = None
                           ) -> torch.Tensor:
    """Distributional continuity: energy distance at each segment boundary.

    Same call convention as ``losses.continuity_loss``, but ``seg_endpoints[k]``
    must carry a model ENSEMBLE: ``(n_paths, B, d)`` with ``n_paths >= 2``
    (produce it the way ``evaluation._sde_ensemble`` does -- tile the ICs into
    the batch dim and run ONE rollout).  ``seg_true_starts[k]`` may be a single
    observation ``(B, d)`` -> energy score, or an ensemble ``(n_ref, B, d)`` ->
    full energy distance.  Reduction over boundaries and batch matches
    ``continuity_loss``: mean of means.
    """
    if not seg_endpoints:
        return torch.zeros((), device=device)
    terms = [energy_distance(_as_ensemble(e, "seg_endpoints"),
                             _as_ensemble(s, "seg_true_starts")).mean()
             for e, s in zip(seg_endpoints, seg_true_starts)]
    return sum(terms) / len(terms)


CONTINUITY_LOSSES = {
    "pointwise": continuity_loss,        # current behaviour (biased, see above)
    "crn": crn_continuity_loss,          # synthetic data only
    "energy": energy_continuity_loss,    # needs an ensemble -> ~n_paths x cost
}
