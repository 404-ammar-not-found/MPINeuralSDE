"""Device selection + optional CUDA/H100 perf toggles, shared by both pipelines.

``resolve_device("auto")`` is the stack default: **CUDA if present, else MPS,
else CPU**. The ``MPINODE_DEVICE`` env var overrides ``"auto"`` (the test suites
pin it to ``cpu`` so the deterministic float64/parity checks never land on an
accelerator). Explicit ``"cuda"``/``"mps"``/``"cpu"`` pass straight through.

``enable_tf32`` is the single H100 lever: TF32 matmuls are ~an order of
magnitude faster than fp32 on Ampere+/Hopper and the precision loss is
irrelevant for a 128-wide LV field. It is a **no-op off CUDA**, so cpu/mps
numerics (and the CPU-pinned test suites) stay bit-identical.
"""
from __future__ import annotations

import os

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
    """Allow TF32 matmuls on Ampere+/Hopper (CUDA only; lowers fp32 parity)."""
    if enabled and device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
