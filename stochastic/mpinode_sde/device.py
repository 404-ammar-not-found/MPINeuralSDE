"""Stochastic-pipeline device helpers.

``resolve_device`` and ``enable_tf32`` now live in ``mpinode_core.device`` (shared
by both pipelines) and are re-exported here so the ``mpinode_sde`` API is
unchanged. ``maybe_compile`` stays local: only the stochastic *fixed-step* solver
can be safely CUDA-graphed by ``torch.compile(mode="reduce-overhead")``.
"""
from __future__ import annotations

import warnings

import torch

from mpinode_core.device import enable_tf32, resolve_device

__all__ = ["resolve_device", "enable_tf32", "maybe_compile"]


def maybe_compile(module, *, enabled: bool, device: torch.device,
                  state_dim: int | None = None):
    """``torch.compile`` the module on CUDA when enabled; graceful no-op else.

    Returns the module unchanged off CUDA, when disabled, or if compile is
    unavailable (e.g. Python 3.14 / no Inductor) — so it can never break a run,
    only speed one up. ``torch.compile`` shares parameters with the original, so
    ``state_dict`` keys are unaffected on modern torch (a defensive prefix strip
    at save time guards older versions).

    ``torch.compile`` is *lazy*: it returns a wrapper and only invokes Inductor
    on the first forward call, so a broken toolchain (no C compiler, no
    linkable ``libcuda.so.1`` — both common in slim CUDA containers) raises
    long after this function returned and kills the run mid-training. Pass
    ``state_dim`` to force compilation here, inside the guard, where the
    fallback can actually fire. Call sites are the drift/diffusion modules,
    whose signature is ``(t, z)`` with ``z`` of shape ``(B, state_dim)``.
    """
    if not enabled or device.type != "cuda":
        return module
    try:
        compiled = torch.compile(module, mode="reduce-overhead")
        if state_dim is not None:
            with torch.no_grad():
                compiled(torch.zeros((), device=device),
                         torch.zeros(1, state_dim, device=device))
        return compiled
    except Exception as exc:  # unsupported python / missing inductor / no cc
        warnings.warn(f"torch.compile unavailable, running eager: {exc}")
        return module
