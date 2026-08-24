"""Shared core: the contract, configs, seeding and the neural building blocks (§7).

Re-exported here: the contract (``protocols``), the configs, the nets and seeding -- the
things every other package imports.  ``ledger.py``, ``ic_samplers.py`` and ``weighting.py``
are deliberately **not** re-exported; import them directly
(``from mpinde.core.ledger import ...``) rather than growing a re-export list that goes
stale against what the package actually contains.
"""

from mpinde.core.config import (
    Config,
    CoreConfig,
    EvalConfig,
    ODEConfig,
    RunConfig,
    SDEConfig,
)
from mpinde.core.nets import (
    DIFFUSION_HEAD_CLASSES,
    CholeskyDiffusion,
    DiagonalDiffusion,
    DiffusionHead,
    MLPField,
    OutputWrapper,
    ScalarDiffusion,
    quadratic_variation_init,
    wrap_output,
)
from mpinde.core.protocols import (
    BaseSystem,
    DynamicalSystem,
    HasHamiltonian,
    HasPotential,
    HasStationaryLogDensity,
    Loss,
    Metric,
    MetricResult,
    Solver,
)
from mpinde.core.seeding import SeedContext, entropy_for, seed_everything

__all__ = [
    "DIFFUSION_HEAD_CLASSES",
    "BaseSystem",
    "CholeskyDiffusion",
    "Config",
    "CoreConfig",
    "DiagonalDiffusion",
    "DiffusionHead",
    "DynamicalSystem",
    "EvalConfig",
    "HasHamiltonian",
    "HasPotential",
    "HasStationaryLogDensity",
    "Loss",
    "MLPField",
    "Metric",
    "MetricResult",
    "ODEConfig",
    "OutputWrapper",
    "RunConfig",
    "SDEConfig",
    "ScalarDiffusion",
    "SeedContext",
    "Solver",
    "entropy_for",
    "quadratic_variation_init",
    "seed_everything",
    "wrap_output",
]
