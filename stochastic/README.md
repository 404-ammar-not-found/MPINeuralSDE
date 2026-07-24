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

## Running on CUDA

The stack **defaults to CUDA when available, then MPS, then CPU** — `train_sde`,
`evaluate_sde`, `score_predictor` and every script take `device="auto"` by
default. Force one with `device="cpu"|"cuda"|"mps"`, or set `MPINODE_DEVICE=cpu`
(the test suite pins this so the float64/parity checks stay on CPU).

CUDA fast path (all **no-ops off CUDA**, so cpu/mps numerics are unchanged):

- **Vectorized Monte-Carlo** (always on): the eval ensemble folds all
  `sde_n_paths` into the batch dim → one rollout instead of `n_paths` sequential
  launch-bound ones. Bit-identical (per-path generators preserved).
- **Fused Adam** on CUDA (the non-finite-epoch rollback guard is preserved).
- `cfg.sde_compile` (default **True**): `torch.compile` the drift/diffusion to
  cut the fixed-step integrator's per-step launch overhead — the dominant CUDA
  cost. Gracefully falls back to eager if unavailable (e.g. Python 3.14), so it
  can only speed a run up, never break it. Verify numerics on your CUDA box.
- `cfg.sde_tf32` (default **False**): allow TF32 matmuls (Ampere+). Marginal at
  width 128 and lowers fp32 parity — opt-in.
- `cfg.sde_val_every` (default **1** = validate every epoch, bit-identical): set
  higher to skip validation rollouts and cut per-epoch cost (changes which epoch
  is picked as "best").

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
