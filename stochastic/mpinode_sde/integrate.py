"""Integration wrappers: torchdiffeq for the ODE truth, a hand-written
fixed-step Euler / Heun scheme for the SDE.

Both return trajectories shaped (T, batch, d) -- time first, matching the torch
pipeline's ``torchdiffeq.odeint`` convention, and both INCLUDE the initial state
at ``ts[0]``.
"""
from __future__ import annotations

import math
import os
import warnings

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

# Cache slots stamped straight onto the caller's objects: no global registry to
# invalidate, and each entry dies with the tensor / field it belongs to.
_GRID_ATTR = "_mpinode_sde_grid"
_STEP_ATTR = "_mpinode_sde_step"

# torch.compile mode for the fixed-step SDE step (CUDA only). "reduce-overhead"
# adds CUDA graphs, which is what a 3000-step launch-bound loop wants, but the
# saved trajectory keeps outputs of earlier replays alive -- exactly the case
# cudagraph-trees may bail on. Default stays inductor-only (fusion, no graph
# pool games); flip the env var to A/B it on a real GPU.
_COMPILE_MODE = os.environ.get("MPINODE_SDE_COMPILE_MODE", "default")


def _grid(ts, dt: float):
    """Analyse the observation grid once: ``(t0, n_steps, save_at, T)``.

    Every read of ``ts`` (``.item()``, ``.to("cpu")``) is a device->host
    synchronisation that drains the CUDA queue, and ``integrate_sde`` is called
    ~6x per training epoch on the *same* grid tensors. The result is a pure
    function of ``(ts, dt)``, so it is memoised as an attribute of ``ts``
    itself -- the whole per-epoch sync cost collapses to one transfer per
    distinct grid, for the life of the process.

    ponytail: assumes a time grid is never mutated in place (they are all built
    by ``arange`` and read-only here); build a fresh tensor if you need to
    change one.
    """
    cached = getattr(ts, _GRID_ATTR, None)
    if cached is not None and cached[0] == dt:
        return cached[1]

    ts_cpu = ts.detach().to("cpu")          # the single D2H sync, once per grid
    t0 = float(ts_cpu[0])
    t1 = float(ts_cpu[-1])
    n_steps = max(1, int(round((t1 - t0) / dt)))

    # The observation grid must be uniform and each obs point must land on a
    # fine sub-step (obs_dt / sde_dt is an integer >= 5 by contract).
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
        if torch.any(torch.abs(spacing - spacing[0])
                     > 1e-3 * max(1.0, abs(float(spacing[0])))):
            raise ValueError("observation grid ts must be uniform")

    save_idx_list = save_idx.tolist()          # length T; save_idx[0] == 0
    save_at = {int(fi): pos for pos, fi in enumerate(save_idx_list)}
    out = (t0, n_steps, save_at, len(save_idx_list))
    try:
        setattr(ts, _GRID_ATTR, (dt, out))
    except (AttributeError, RuntimeError):     # exotic tensor subclass
        pass
    return out


def sde_n_steps(ts, dt: float) -> int:
    """Number of fine steps ``integrate_sde`` takes for grid ``ts`` at step ``dt``.

    Exposed so a Monte-Carlo caller can pre-draw the whole ``(n_steps, B, d)``
    Brownian block per path (and batch the paths) using the SAME value the
    integrator itself computes.
    """
    return _grid(ts, dt)[1]


def _make_step(field, solver: str, dt: float):
    """One fixed-step update as a single callable.

    Kept as *one* function so ``torch.compile`` sees the drift, the diffusion
    and the update arithmetic together: eager, a Heun step is ~40 tiny kernel
    launches on a width-128 MLP, which is what makes the 3000-step loop
    launch-bound on CUDA rather than FLOP-bound.  The arithmetic is character
    for character the eager one, so results are bit-identical.
    """
    def step(t_n, t_np1, z, dW):
        fz = field.f(t_n, z)
        gz = field.g(t_n, z)
        if solver == "euler":
            # Ito, order-1 deterministic.
            return z + fz * dt + gz * dW
        # heun: Stratonovich, order-2 deterministic; SAME dW in predictor and
        # corrector.
        zp = z + fz * dt + gz * dW
        return (z + 0.5 * (fz + field.f(t_np1, zp)) * dt
                  + 0.5 * (gz + field.g(t_np1, zp)) * dW)
    return step


def _step_entry(field, solver: str, dt: float, device, compile_step: bool):
    """Per-field cache of the (possibly compiled) step. Mutable so a compiled
    step that blows up at first call can be demoted to eager in place."""
    key = (solver, float(dt), device.type,
           _COMPILE_MODE if compile_step else None)
    entry = getattr(field, _STEP_ATTR, None)
    if entry is not None and entry["key"] == key:
        return entry
    eager = _make_step(field, solver, dt)
    step = eager
    if compile_step and device.type == "cuda":
        try:
            step = torch.compile(eager, mode=_COMPILE_MODE)
        except Exception as exc:   # no inductor / no cc / unsupported python
            warnings.warn(f"torch.compile unavailable, SDE step runs eager: {exc}")
    entry = {"key": key, "step": step, "eager": eager}
    try:
        setattr(field, _STEP_ATTR, entry)
    except (AttributeError, RuntimeError):
        pass
    return entry


def _rollout(step, z0, noise, t0: float, dt: float, n_steps: int,
             save_at: dict, T: int):
    outputs: list = [None] * T
    z = z0
    if 0 in save_at:
        outputs[save_at[0]] = z
    for n in range(n_steps):
        # noise[n] is a view (no allocation); t is a python float, which dynamo
        # does not specialise on (torch >= 2.6), so the compiled step is reused.
        z = step(t0 + n * dt, t0 + (n + 1) * dt, z, noise[n])
        pos = save_at.get(n + 1)
        if pos is not None:
            outputs[pos] = z
    # Every save position must have been filled by the loop.
    return torch.stack(outputs, dim=0)


def integrate_sde(field, z0, ts, *, dt: float, solver: str = "heun",
                  generator: torch.Generator | None = None,
                  noise: torch.Tensor | None = None,
                  compile_step: bool | None = None,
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

    ``compile_step`` (default: on) ``torch.compile``s the whole step -- drift,
    diffusion and update arithmetic in one graph -- on CUDA only, with an
    automatic eager fallback if compilation or the compiled call fails. It is a
    no-op off CUDA, so cpu/mps numerics stay bit-identical.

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

    # Uniform fine grid from ts[0] to ts[-1] with step `dt` (memoised on `ts`,
    # so the device->host read happens once per grid, not once per call).
    t0, n_steps, save_at, T = _grid(ts, dt)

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

    entry = _step_entry(field, solver, dt, device,
                        True if compile_step is None else bool(compile_step))
    try:
        return _rollout(entry["step"], z0, noise, t0, dt, n_steps, save_at, T)
    except Exception as exc:
        if entry["step"] is entry["eager"]:
            raise
        # A compiled step can only fail on CUDA and only at first call (lazy
        # inductor). Demote permanently and redo the rollout -- it is a pure
        # function of (z0, noise), so the retry is exact.
        warnings.warn(f"compiled SDE step failed, falling back to eager: {exc}")
        entry["step"] = entry["eager"]
        return _rollout(entry["eager"], z0, noise, t0, dt, n_steps, save_at, T)
