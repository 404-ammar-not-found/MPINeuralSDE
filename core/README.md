# mpinode_core — shared core

The primitives both pipelines depend on. No pipeline logic lives here.

- `config.py` — `Config`, the single dataclass holding every hyperparameter
  (deterministic **and** `sde_*`). Phase-1 ablation winners are the defaults.
- `fields.py` — `NeuralODEField` (MLP drift) + `PositivityWrapper`. The
  stochastic `DriftMLP` subclasses `NeuralODEField`, so torch checkpoints
  transfer between pipelines.
- `systems/` — `DynamicalSystem` base + `LotkaVolterra`, `Lorenz63`,
  `FitzHughNagumo`. Add a system by subclassing `DynamicalSystem`.

```python
from mpinode_core import Config, LotkaVolterra, NeuralODEField
```

Installed as part of the workspace: `pip install -e .` from the repo root.
