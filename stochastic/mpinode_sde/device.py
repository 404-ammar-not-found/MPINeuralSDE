"""Device selection + optional CUDA perf toggles, shared by training/eval/scripts.

``resolve_device("auto")`` is the stack default: **CUDA if present, else MPS,
else CPU**. The ``MPINODE_DEVICE`` env var overrides ``"auto"`` (the test suite
pins it to ``cpu`` so the deterministic float64/parity checks never land on an
accelerator). Explicit ``"cuda"``/``"mps"``/``"cpu"`` pass straight through.
"""
from __future__ import annotations

import os
import warnings

import torch


def _mps_available() -> bool:
    return (getattr(torch.backends, "mps", None) is not None
            and torch.backends.mps.is_available())


def resolve_device(choice: torch.device | str = "auto") -> torch.device:
    if isinstance(choice, torch.device):
        return choice
    if choice == "auto":
        env = os.environ.get("MPINODE_DEVICE", "").strip()
        if env:
            return torch.device(env)
        if torch.cuda.is_available():
            return torch.device("cuda")
        if _mps_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(choice)


def enable_tf32(device: torch.device, enabled: bool) -> None:
    """Allow TF32 matmuls on Ampere+ (CUDA only; lowers fp32 parity, opt-in)."""
    if enabled and device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def maybe_compile(module, *, enabled: bool, device: torch.device):
    """``torch.compile`` the module on CUDA when enabled; graceful no-op else.

    Returns the module unchanged off CUDA, when disabled, or if compile is
    unavailable (e.g. Python 3.14 / no Inductor) — so it can never break a run,
    only speed one up. ``torch.compile`` shares parameters with the original, so
    ``state_dict`` keys are unaffected on modern torch (a defensive prefix strip
    at save time guards older versions).
    """
    if not enabled or device.type != "cuda":
        return module
    try:
        return torch.compile(module, mode="reduce-overhead")
    except Exception as exc:  # unsupported python / missing inductor / ...
        warnings.warn(f"torch.compile unavailable, running eager: {exc}")
        return module
