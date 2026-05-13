"""MPINeuralODE package."""
from __future__ import annotations

__version__ = "0.1.0"

from mpineuralode.config import Config
from mpineuralode.evaluation import evaluate, three_axis_report
from mpineuralode.losses import (
    data_loss,
    mic_continuity_loss,
    physics_residual_loss,
)
from mpineuralode.models import (
    NeuralODEField,
    PositivityWrapper,
    StructuredField,
)
from mpineuralode.systems import (
    DynamicalSystem,
    FitzHughNagumo,
    LotkaVolterra,
    Lorenz63,
)
from mpineuralode.training import METHODS, train, train_method

__all__ = [
    "__version__", "METHODS",
    "Config",
    "NeuralODEField", "StructuredField", "PositivityWrapper",
    "data_loss", "physics_residual_loss", "mic_continuity_loss",
    "train", "train_method",
    "evaluate", "three_axis_report",
    "DynamicalSystem", "LotkaVolterra", "Lorenz63", "FitzHughNagumo",
]
