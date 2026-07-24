# mpinode_sde — stochastic MPINODE (Neural SDE)

MPINODE as a Neural SDE, `dz = f_θ(z) dt + g_θ(z) dW`, that learns the **noise**
`g_θ` as well as the dynamics. Same composite loss / MIC curriculum / mixed-IC
sampling as the deterministic pipeline; the EM transition pseudo-NLL identifies
drift and diffusion from transition statistics.

**Research direction:** does the deterministic MPINODE advantage survive
stochasticity and beat *other* stochastic methods where MPINODE excels
(out-of-sample ICs, long horizons, conserved quantities)? See
[`RESEARCH_DIRECTION.md`](RESEARCH_DIRECTION.md) — includes the compute budget
and Jetson Orin Nano projection.

## Run

```bash
pip install -e .                                   # from repo root (workspace)

# quick 4-method SDE table (multiplicative true noise, recovers sigma)
python stochastic/scripts/run_benchmark.py --logs-dir runs/sde_v1

# MPINODE-SDE vs external stochastic baselines, per-axis winner
python stochastic/scripts/run_baseline_comparison.py --epochs 400 --members 5

python -m pytest stochastic/tests -q -m "not slow"
```

## Methods & baselines

- Ours + ablations: `NN` (vanilla Neural SDE), `PINN`, `MIC`, `MPINODE` (`METHODS_SDE`).
- External baselines (`mpinode_sde.baselines.BASELINES`): `DeepEnsemble` (shipped),
  `MCDropout`, `LatentSDE` (scoped, not built). Any path predictor is scored on
  the same axes via `score_predictor`.

## Metrics

`oos_mse`, `long_mse`, `ham_drift` (MC-expected), `sigma_rel`/`sigma_mae` (noise
recovery vs the true `g`; NaN when `sde_true_noise="none"`), `path_std`. Compares
Monte-Carlo **mean paths**, never one noisy sample vs the ODE.

```python
from mpinode_core import Config, LotkaVolterra
from mpinode_sde import train_sde, evaluate_sde, DeepEnsemble
```
