"""Drift-free diffusion estimation from observed data, and the ``DiffusionHead``
initialiser that uses it.

Motivation. ``DiffusionHead`` starts at the hard-coded ``g_theta == g_min + g0
== 1e-3`` regardless of the data. Against LV's true ``g = 0.05|z| ~ 0.11`` that
is 100x too small, and the EM pseudo-NLL has to climb out of it during training
— the "dead head" failure mode in ``RESULTS_2026-07-25.md`` (NN never left its
init: ``g_pred/g_true = 0.05``). Setting the init from the data removes that
starting handicap for every method at once.

Estimator. Realised quadratic variation of the **second** difference:

    D_k = x_{k+1} - 2 x_k + x_{k-1},      sigma_hat^2 = <D^2> / (2 dt)

with ``x = z`` (additive, ``g = sigma``) or ``x = log z`` (multiplicative,
``g = sigma|z|``, for which Ito gives ``d log z = (f/z - sigma^2/2) dt +
sigma dW`` — constant diffusion in log coordinates).

Why the second difference and not plain ``<(dz)^2>/dt``: plain QV is the EM
estimator with drift error ``delta_f = -f``, so by the leakage identity
``E[ghat^2] = g^2 + delta_f^2 dt + ...`` it inherits the **full drift magnitude**
as an O(dt) bias. On LV at obs dt=0.1 that is +634%. Differencing twice
annihilates the locally-linear part of the drift and leaves only its curvature,
whose contribution is O(dt^3):

    E[sigma_hat^2] = sigma^2 + xddot^2 dt^3 / 2 + O(dt) Ito terms

i.e. the same order as an oracle estimator that knows the true drift exactly
(measured on LV: +243/+56/+9.0/+1.1 % at obs dt 0.2/0.1/0.05/0.025, vs the
oracle's +233/+49/+7.3/+0.8 %). Derivations and evidence in
``docs/wave1_identifiability.md``.

Sampling error: ``SE(sigma_hat)/sigma = 0.866/sqrt(n)`` for ``n`` second
differences (the overlap between consecutive D_k costs 22% over the ideal
``1/sqrt(2n)``; verified empirically to 2%).
"""
from __future__ import annotations

import torch

from mpinode_sde.fields import DiffusionHead

_MODES = ("additive", "multiplicative")


def _softplus_inv(x: torch.Tensor) -> torch.Tensor:
    """Elementwise log(exp(x) - 1), stable for large x. Requires x > 0."""
    return x + torch.log(-torch.expm1(-x))


def estimate_sigma(traj: torch.Tensor, dt: float, *,
                   mode: str = "additive",
                   eps: float = 1e-8) -> torch.Tensor:
    """Per-coordinate diffusion scale from observed trajectories, drift-free.

    ``traj``: observed states shaped ``(T, ..., d)`` (the repo convention —
    time first, any number of batch dims), on any device; ``dt``: the
    observation spacing (uniform). Returns a ``(d,)`` tensor on ``traj``'s
    device/dtype: ``sigma`` in ``g = sigma`` (additive) or in ``g = sigma|z|``
    (multiplicative).

    Fully batched: three elementwise ops and one reduction, no Python loop over
    paths or time, so it is a single fused pass on CUDA. Deterministic given
    the data — no RNG.

    Bias, honestly: the estimate is high by ``xddot^2 dt^3 / (2 sigma^2)``
    relative in ``sigma^2`` (drift curvature, see the module docstring), plus a
    smaller O(dt) Ito term. On LV at the default obs ``dt=0.1`` that is roughly
    +50%; at ``dt<=0.05`` it is under 10%. It is an *upper*-biased estimate:
    prefer it for initialisation (where being in the right decade is the point)
    over reporting it as a measurement of sigma at coarse dt.
    """
    if mode not in _MODES:
        raise ValueError(f"mode must be one of {_MODES}, got {mode!r}")
    if traj.shape[0] < 3:
        raise ValueError(
            f"need >= 3 time points for a second difference, got {traj.shape[0]}")
    if dt <= 0:
        raise ValueError(f"dt must be positive, got {dt}")

    x = torch.log(traj.clamp_min(eps)) if mode == "multiplicative" else traj
    d2 = x[2:] - 2.0 * x[1:-1] + x[:-2]
    var = d2.reshape(-1, d2.shape[-1]).pow(2).mean(dim=0) / (2.0 * dt)
    return var.clamp_min(0.0).sqrt()


def init_diffusion_head(head: DiffusionHead, traj: torch.Tensor, dt: float, *,
                        mode: str = "additive") -> torch.Tensor:
    """Set ``head``'s output level at init to the data-implied noise level.

    Returns the ``(d,)`` level actually installed, so callers can log it.
    Mutates ``head.raw_bias`` in place under ``no_grad``; nothing else changes,
    so the head stays exactly as trainable as before.

    ``DiffusionHead`` zero-initialises its final layer, so at init
    ``g_theta(z) == g_min + softplus(raw_bias)`` — a **constant** in ``z``.
    Therefore:

    - ``additive``: the constant is exactly the right functional form, and the
      init is ``g_theta == sigma_hat``.
    - ``multiplicative``: the truth is ``sigma_hat*|z|``, which a constant
      cannot represent. We install the L2-best constant over the observed
      states, ``sigma_hat * mean|z|``, so the *scale* starts right and the
      network only has to learn the *shape*. It does not and cannot encode the
      ``|z|`` dependence at init — that is the head's job during training.

    The installed level inherits ``estimate_sigma``'s upward O(dt^3) curvature
    bias (~1.5x on LV at obs dt=0.1). For an init that is the right trade: the
    failure this fixes is starting 100x too small, and starting 1.5x high is
    recoverable by a gradient step in a way that starting 100x low empirically
    is not.
    """
    sigma = estimate_sigma(traj, dt, mode=mode)
    if sigma.shape[0] != head.raw_bias.shape[0]:
        raise ValueError(
            f"trajectory has {sigma.shape[0]} coordinates but the head expects "
            f"{head.raw_bias.shape[0]}")

    if mode == "multiplicative":
        flat = traj.reshape(-1, traj.shape[-1])
        level = sigma * flat.abs().mean(dim=0)
    else:
        level = sigma

    with torch.no_grad():
        # forward() is g_min + softplus(raw); invert for the requested level.
        # Floor keeps softplus_inv finite when the data look noiseless.
        target = (level - head.g_min).clamp_min(1e-8)
        head.raw_bias.copy_(_softplus_inv(target).to(head.raw_bias))
    return level


__all__ = ["estimate_sigma", "init_diffusion_head"]
