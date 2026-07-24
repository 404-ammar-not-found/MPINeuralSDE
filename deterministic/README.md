# mpinode — deterministic MPINODE (Neural ODE)

The original MPINODE: a Neural ODE trained with a physics-informed residual plus
a Multiple-Initial-Condition (MIC) multiple-shooting curriculum, so the learned
vector field stays faithful on out-of-sample ICs, over long horizons, and w.r.t.
conserved quantities.

## Five methods

`train(method, ...)` for `method ∈ {NN, PINN, MIC, MPINODE, Structured}`. Two
flags define the neural methods: physics residual (`PINN`, `MPINODE`) and MIC
multiple-shooting (`MIC`, `MPINODE`). `MPINODE` is both on. `Structured` is the
known-form LV oracle (UDE).

## Reproduce the deterministic paper table

```bash
pip install -e .                                  # from repo root (workspace)
python deterministic/scripts/run_benchmark.py --logs-dir runs/v1   # → metrics.json
mpinode --logs-dir runs/v1                          # identical (console entry)
```

Three-axis report per method: `oos_mse`, `long_mse`, `ham_drift`. Full 5-method
run ≈ 2 h on one CPU core, < 20 min on CUDA.

```bash
python -m pytest deterministic/tests/test_smoke.py -q
```

```python
from mpinode_core import Config, LotkaVolterra
from mpinode import train, evaluate
```
