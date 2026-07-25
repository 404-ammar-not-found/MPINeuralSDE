"""mpinode — deterministic Neural ODE pipeline (NN/PINN/MIC/MPINODE/Structured).

Shared primitives (``Config``, systems, ``NeuralODEField``) live in
``mpinode_core``; import them from there.
"""
from __future__ import annotations

__version__ = "0.1.0"

from mpinode_core.device import enable_tf32, resolve_device
from mpinode.evaluation import evaluate, three_axis_report
from mpinode.losses import (
    data_loss,
    mic_continuity_loss,
    physics_residual_loss,
)
from mpinode.models import StructuredField
from mpinode.training import METHODS, train, train_method

__all__ = [
    "__version__", "METHODS",
    "resolve_device", "enable_tf32",
    "StructuredField",
    "data_loss", "physics_residual_loss", "mic_continuity_loss",
    "train", "train_method",
    "evaluate", "three_axis_report",
]
