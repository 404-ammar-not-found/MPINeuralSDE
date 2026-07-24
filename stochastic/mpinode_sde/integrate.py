"""Integration wrappers: torchdiffeq for the ODE truth, a hand-written
fixed-step Euler / Heun scheme for the SDE.

Both return trajectories shaped (T, batch, d) -- time first, matching the torch
pipeline's ``torchdiffeq.odeint`` convention, and both INCLUDE the initial state
at ``ts[0]``.
"""
from __future__ import annotations

import math

import torch
from torchdiffeq import odeint


def integrate_ode(f, z0, ts, *, rtol: float = 1e-8, atol: float = 1e-8,
                  rk4_step: float = 0.05):
    """Batched ODE rollout of dz = f(t, z) dt.  z0: (B, d), ts: (T,).

    ``f`` is any callable ``(t, z) -> drift``.  Mirrors the base pipeline's
    device quirk (see mpinode.evaluation._integrate): dopri5 (adaptive)
    everywhere except MPS, which lacks the ops for the adaptive controller and
    falls back to fixed-step rk4; any dopri5 failure also falls back to rk4.
    ``odeint`` already returns (T, B, d).
    """
    if z0.device.type == "mps":
        return odeint(f, z0, ts, method="rk4",
                      options={"step_size": rk4_step})
    try:
        return odeint(f, z0, ts, method="dopri5", rtol=rtol, atol=atol)
    except (AssertionError, RuntimeError):
        return odeint(f, z0, ts, method="rk4",
                      options={"step_size": rk4_step})


_SDE_SOLVERS = ("euler", "heun")


def sde_n_steps(ts, dt: float) -> int:
    """Number of fine steps ``integrate_sde`` takes for grid ``ts`` at step ``dt``.

    Exposed so a Monte-Carlo caller can pre-draw the whole ``(n_steps, B, d)``
    Brownian block per path (and batch the paths) using the SAME value the
    integrator itself computes.
    """
    t0 = float(ts[0].item())
    t1 = float(ts[-1].item())
    return max(1, int(round((t1 - t0) / dt)))


def integrate_sde(field, z0, ts, *, dt: float, solver: str = "heun",
                  generator: torch.Generator | None = None,
                  noise: torch.Tensor | None = None,
                  span: tuple[float, float] | None = None):
    """Batched SDE rollout of dz = f dt + g dW (diagonal noise).

    ``field`` exposes ``.f(t, y)`` and ``.g(t, y)`` where ``g`` returns the
    diffusion diagonal, shape (..., d).  One independent Brownian path per batch
    element.  ``span`` is accepted only for call-site compatibility with the
    former diffrax signature and is IGNORED (the fixed grid is built from ``ts``
    and ``dt`` directly).

    ``noise`` optionally supplies the raw standard-normal increments, shape
    ``(n_steps, B, d)`` (unscaled — scaled by ``sqrt(dt)`` internally). This lets
    a Monte-Carlo caller batch ``n_paths`` independent paths into the batch dim
    ``B`` (drawing each path with its own CPU generator) and run ONE rollout
    instead of ``n_paths`` sequential ones — a large CUDA win with identical
    numerics. When ``None``, increments are drawn on CPU via ``generator`` (the
    cross-device-reproducible path) and moved to ``z0``'s device.

    "heun" reads the noise as Stratonovich -- for the near-zero / weakly
    state-dependent diffusions used here the Ito correction 0.5*g*dg/dy is
    negligible, and its order-2 drift accuracy is what lets the g->0 limit
    reproduce the dopri5 ODE numbers.

    Differentiable w.r.t. the field parameters (the trainer's mse/data path
    backprops through this rollout), so NOT wrapped in no_grad.
    """
    if solver not in _SDE_SOLVERS:
        raise ValueError(f"solver must be one of {_SDE_SOLVERS}, got {solver!r}")

    device = z0.device
    B, d = z0.shape

    t0 = float(ts[0].item())
    t1 = float(ts[-1].item())

    # Uniform fine grid from ts[0] to ts[-1] with step `dt`.
    n_steps = int(round((t1 - t0) / dt))
    if n_steps < 1:
        n_steps = 1

    # The observation grid must be uniform and each obs point must land on a
    # fine sub-step (obs_dt / sde_dt is an integer >= 5 by contract).
    ts_cpu = ts.detach().to("cpu")
    rel = (ts_cpu - ts_cpu[0]) / dt          # fine-step index of each obs point
    save_idx = torch.round(rel).to(torch.long)
    # Tolerance is in fine-step *index* units. float32 `ts` (e.g. arange to
    # t=30) accumulates ~1e-3 absolute time error which /dt amplifies to ~0.1
    # index units, so a tight tol here spuriously fails; 0.25 stays rounding-
    # safe (nearest integer is unambiguous) yet still rejects a genuinely
    # misaligned grid (obs_dt/sde_dt non-integer => residuals >= ~0.33).
    idx_tol = 0.25
    if torch.any(torch.abs(rel - save_idx.to(rel.dtype)) > idx_tol):
        raise ValueError(
            "observation grid ts must land on the sde fine grid: every "
            "(ts - ts[0]) must be an integer multiple of dt")
    if ts_cpu.numel() > 2:
        spacing = ts_cpu[1:] - ts_cpu[:-1]
        # uniform spacing check in *time* units (robust to float32 arange)
        if torch.any(torch.abs(spacing - spacing[0]) > 1e-3 * max(1.0, abs(float(spacing[0])))):
            raise ValueError("observation grid ts must be uniform")

    save_idx_list = save_idx.tolist()          # length T; save_idx[0] == 0
    save_at = {}                               # fine-step index -> save position
    for pos, fi in enumerate(save_idx_list):
        save_at[int(fi)] = pos
    T = len(save_idx_list)

    # Draw ALL Brownian increments up front on CPU via the passed generator,
    # then move to the input device (MPS/CUDA-safe + reproducible) -- unless the
    # caller pre-supplied them (batched-MC path).
    if noise is None:
        if generator is not None:
            noise = torch.randn((n_steps, B, d), generator=generator,
                                dtype=z0.dtype)
        else:
            noise = torch.randn((n_steps, B, d), dtype=z0.dtype)
        noise = noise.to(device)
    else:
        if tuple(noise.shape) != (n_steps, B, d):
            raise ValueError(
                f"noise must be shaped {(n_steps, B, d)}, got {tuple(noise.shape)}")
        noise = noise.to(device=device, dtype=z0.dtype)
    # Scale by sqrt(dt) once for the whole block instead of per step (one kernel
    # vs n_steps tiny ones on CUDA); values are identical.
    noise = noise * math.sqrt(dt)

    outputs: list = [None] * T
    z = z0
    if 0 in save_at:
        outputs[save_at[0]] = z

    for n in range(n_steps):
        t_n = t0 + n * dt
        dW = noise[n]                      # already scaled by sqrt(dt) above
        fz = field.f(t_n, z)
        gz = field.g(t_n, z)
        if solver == "euler":
            # Ito, order-1 deterministic.
            z = z + fz * dt + gz * dW
        else:
            # heun: Stratonovich, order-2 deterministic; SAME dW in predictor
            # and corrector.
            zp = z + fz * dt + gz * dW
            t_np1 = t0 + (n + 1) * dt
            z = z + 0.5 * (fz + field.f(t_np1, zp)) * dt \
                  + 0.5 * (gz + field.g(t_np1, zp)) * dW
        fi = n + 1
        if fi in save_at:
            outputs[save_at[fi]] = z

    # Every save position must have been filled by the loop.
    stacked = torch.stack(outputs, dim=0)
    return stacked
