"""mpinode_core — shared core for the deterministic and stochastic pipelines.

Holds the single ``Config`` (with ``sde_*`` fields — the shared contract), the
dynamical systems, and the base neural field ``NeuralODEField`` (which the
stochastic ``DriftMLP`` subclasses).
"""
from __future__ import annotations

__version__ = "0.1.0"

from mpinode_core.config import Config
from mpinode_core.device import enable_tf32, resolve_device
from mpinode_core.fields import NeuralODEField, PositivityWrapper
from mpinode_core.systems import (
    DynamicalSystem,
    FitzHughNagumo,
    Lorenz63,
    LotkaVolterra,
)

__all__ = [
    "__version__",
    "Config",
    "resolve_device", "enable_tf32",
    "NeuralODEField", "PositivityWrapper",
    "DynamicalSystem", "LotkaVolterra", "Lorenz63", "FitzHughNagumo",
]
