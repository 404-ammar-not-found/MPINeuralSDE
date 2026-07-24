# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Research codebase for **MPINeuralODE** — a Neural ODE trained with a physics-informed residual plus a Multiple-Initial-Condition (MIC) multiple-shooting curriculum, so the learned vector field stays faithful on out-of-sample ICs, over long horizons, and w.r.t. conserved quantities. The package is `mpineuralode/`; the paper table is reproduced by `scripts/run_deterministic_benchmark.py`. Reference system is Lotka–Volterra; Lorenz-63 and FitzHugh–Nagumo also ship.

There are **two parallel pipelines** sharing one `Config` and the same five methods: the deterministic base (`mpineuralode/`, Neural ODE, torchdiffeq) and the stochastic extension (`mpineuralode/sde/`, Neural SDE, hand-written EM/Heun). `sde/` mirrors the base **file-for-file** (two `losses.py`, two `training.py`, …). `ARCHITECTURE.md` is the per-file map — read it first if the layout is unfamiliar. `paper/` holds the write-up (`research_direction.md`, `stochastic_mpinode_icml.tex`).

## Commands

```bash
pip install -e .                              # or: pip install -e ".[dev,plotting]"
python -m pytest tests/test_smoke.py -q       # full suite (~30s CPU, 19 tests, deterministic)
python -m pytest tests/test_smoke.py::<name>  # single test
ruff check mpineuralode                        # lint (dev extra)
mypy mpineuralode                              # types (dev extra)

python scripts/run_deterministic_benchmark.py --logs-dir runs/v1                        # train all 5 methods → metrics.json
python scripts/run_deterministic_benchmark.py --methods NN MPINODE --device cpu         # subset / force device
python scripts/run_deterministic_benchmark.py --replot-only --logs-dir runs/v1          # recompute metrics from cached best.pth
mpineuralode                                                              # console script == run_deterministic_benchmark.py

python -m pytest tests/test_sde.py tests/test_sde_math.py tests/test_sde_stochastic.py -q -m "not slow"  # SDE suites, fast subset (slow marker gates long MC checks)
python experiments/lotka_volterra/run_full_experiment_grid.py --budget reduced --logs-dir runs/sde_suite_reduced  # SDE+torch experiment suite (axes A–D, resumable manifest)
python experiments/lotka_volterra/run_full_experiment_grid.py --budget smoke --dry-run                            # print the run grid + estimated wall time, write nothing
python experiments/lotka_volterra/run_full_experiment_grid.py --budget full --full-logging --ckpt-every 25        # log everything: per-epoch stats, full MC ensembles, ckpts every 25 ep, per-run train.log
python experiments/lotka_volterra/plot_experiment_figures.py runs/sde_suite_reduced                             # render the figure set → plots/sde/<budget>/ (--synthetic = fake data for dev)
```

`--device` is `auto|cpu|cuda|mps`; auto prefers cuda, then mps, then cpu. Full 5-method run is ~2h on one CPU core, <20min on CUDA.

## The five methods

`train(method, ...)` dispatches on `method ∈ {"NN","PINN","MIC","MPINODE","Structured"}` (`training.METHODS`). Two boolean flags derived in `train_method` fully define the neural methods:
- `use_pinn = method in ("PINN","MPINODE")` → enables the physics residual (`physics_weight`, else 0).
- `use_mic = method in ("MIC","MPINODE")` → enables MIC multiple-shooting (bigger IC batch, mixed IC distribution, segmented rollout).

`MPINODE` is both flags on — the proposed method. `Structured` is a separate branch: a 4-scalar `StructuredField` (UDE oracle assuming known LV form), trained on collocation not trajectory MSE.

## Architecture / control flow

Everything routes through **`training.train` → `train_method`** (`mpineuralode/training.py`, the one large file). Key non-obvious points:

- **Composite loss** (not a weighted-sum you can tune casually): `L = L_data + λ_phys·L_phys + λ_cont·L_cont + λ_reg·‖θ‖₁`. The three loss terms live in `mpineuralode/losses.py`; `physics_residual_loss` is *symmetric* — evaluated over both predicted and ground-truth collocation states.
- **Per-epoch IC sampling** (`_sample_ics`): when `mic_mixed_dist`, half the batch is uniform on `[0.1,10]²` and half is log-uniform on `[1e-3,10]²`, resampled fresh every epoch. This is the "MIC curriculum," not fixed training data.
- **Ground truth is generated on the fly**: each epoch integrates the *true* `system` under `no_grad` to produce targets. There is no stored dataset.
- **Multiple-shooting** (`_mic_forward`): trajectory split into `mic_num_segments` (K=4) segments; continuity loss ties each segment endpoint to the *true* trajectory state at the next boundary (not the detached IC).
- **Integrator device quirk** (`_integrate`): `dopri5` (adaptive) with eval-tight tolerances, but on **MPS** it falls back to fixed-step `rk4` (`rk4_step`), and any `dopri5` failure also falls back to rk4. Eval uses tighter tolerances (`rtol_eval/atol_eval`) than training.
- **Time curriculum** `time_split ∈ {full, expanding, sliding}` (default `full`); `Structured` always uses `full`.
- Training saves `best.pth` (best validation MSE) into `log_dir`; `warm_start` reloads it.

## Systems and evaluation

- Add a system by subclassing `DynamicalSystem` (`mpineuralode/systems/__init__.py`): implement `state_dim` and `forward(t, z)`; store parameters via `register_buffer` so `.to(device)` moves them. `hamiltonian(z)` is optional — omit it and the conservation axis returns NaN while the other two axes still work.
- **Three-axis evaluation** (`evaluation.three_axis_report`, headline scalars via `evaluate`): `oos_mse`, `long_mse`, `ham_drift` — reported together because a model can win one and silently fail the geometry of another.

## Config

`Config` (`mpineuralode/config.py`) is a single dataclass holding every hyperparameter with **Phase-1 ablation winners baked in as defaults** (`hidden=128, layers=4, time_split="full", neg_handling="clamp"`). `Config()` is LV-tuned; instantiate and mutate fields rather than threading many arguments. `neg_handling` (`none|sigmoid|squared|clamp`) is the `PositivityWrapper` mode on the raw vector-field output — `clamp(-20,20)` acts as identity at width 128, kept only as a blow-up safety net.

## Reproducibility & conventions

- Seeding: `train_method` sets `torch.manual_seed(cfg.seed)` / `np.random.seed(cfg.seed)` (default 42) at the start of every run; validation ICs are drawn from a seeded generator. Keep new randomness seeded through `cfg.seed`.
- `runs/` (checkpoints, logs) is git-ignored — don't commit training outputs. `plots/` holds committed paper figures.
- Public API is re-exported in `mpineuralode/__init__.py`; keep `__all__` in sync when adding public symbols.

## Neural SDE extension (`mpineuralode/sde/`)

Pure-**PyTorch** pipeline (no jax) — runs on cpu, cuda and mps via the `device` argument of `train_sde`/`evaluate_sde`. Needs only the base deps (torch + torchdiffeq); the `[sde]` extra is now empty and kept only so `pip install -e ".[sde]"` still works. Import explicitly: `from mpineuralode.sde import train_sde, ...`. (This subpackage was ported from an earlier JAX/diffrax/equinox implementation — the JAX version is in git history.)

- **Model**: `SDEField = DriftMLP + DiffusionHead` (`sde/fields.py`). `DriftMLP` mirrors `NeuralODEField` layer-for-layer (same dims/tanh/clamp), so torch checkpoints transfer via `drift_from_torch(state_dict)` — the bridge used to verify parity. `DiffusionHead` is softplus-positive diagonal noise, zero-init final layer → `g_θ ≡ g_min + sde_g0` at init (low-noise limit).
- **Solver** (`sde/integrate.py`): `integrate_sde` is a hand-written fixed-step integrator with `cfg.sde_solver ∈ {heun, euler}`. Default is `heun` — Euler–Maruyama's O(dt) drift error is too large to reproduce dopri5-quality numbers on LV's spikes; Heun is order-2 deterministic (reads noise as Stratonovich; negligible vs Itô at the small `g` used here). It integrates on a uniform fine grid of step `dt` from `ts[0]` to `ts[-1]`, saving at the observation grid `ts` (which must be a uniform multiple of `dt`). Reproducible Brownian increments are drawn on CPU via a `torch.Generator` then moved to the input device (mps/cuda-safe); the old `span=` argument is accepted-and-ignored for call-site compatibility. `integrate_ode` uses torchdiffeq dopri5 (rk4 fallback on mps / on dopri5 failure), mirroring the base pipeline.
- **Loss**: `cfg.sde_loss="em_nll"` (default) replaces pathwise trajectory MSE with the Euler–Maruyama transition pseudo-NLL (`sde/losses.py::em_nll_loss`) — it identifies drift *and* diffusion from transition statistics and needs no model rollout for L_data. `"mse"` keeps pathwise MSE (stage-0 sanity mode). Physics residual (drift-only, symmetric), MIC continuity, and L1 mirror the torch losses; `SDEField.__call__` returns the drift precisely so the physics residual applies unchanged.
- **Training** (`sde/training.py::train_sde`): neural methods only (`METHODS_SDE`; `Structured` is torch-only), `full` time-split, same composite loss / MIC segmentation / mixed-IC sampling / Adam+cosine as torch; takes a `device` arg (cpu/cuda/mps). Checkpoints save as `best.pth` (torch `state_dict`; `DriftMLP` subclasses `NeuralODEField` so its keys match and `drift_from_torch` loads a base checkpoint verbatim). EM pseudo-likelihood has a known discretisation bias in σ (the drift is unaffected): at obs `dt=0.1` σ̂ comes out ~+52% high on a medium LV orbit (dominant term is deterministic Euler drift-curvature, not the O(dt) Itô term) — use obs `dt ≤ 0.05` when σ recovery matters (+8% at 0.05, +1% at 0.025). A non-finite epoch is **rejected** (roll back to the last good params), so a rare blown true-SDE path can't corrupt the model.
- **Stochastic modelling** (true noise → recover it): set `cfg.sde_true_noise ∈ {none, additive, multiplicative}` (default `none` = old ODE-target behaviour). When set, targets are drawn each epoch from a *true* SDE with known diffusion (`sde/systems.py::TrueDiagonalSDE`, `make_true_sde`) so there is a σ to recover. **`multiplicative`** (`g=σ|z|`) is positivity-safe over `t_train=30` and is the benchmark default; **`additive`** (`g=σ` const) keeps drift identifiable exactly (Itô=Stratonovich) but blows up on long horizons, so it is for short-horizon clean-σ demos only. `cfg.sde_true_sigma` (0.05) and `cfg.sde_n_paths` (32 MC paths for eval) control it.
- **Evaluation** (`sde/evaluation.py::evaluate_sde`): compares **Monte-Carlo mean paths** (never one noisy sample vs the ODE). Returns `in_mse/oos_mse/long_mse` (mean-path), `ham_drift` (expected, over the ensemble), `sigma_rel`/`sigma_mae` (diffusion recovery vs true `g`; NaN when `sde_true_noise="none"`), and `path_std`. `drift_only=True` integrates `f_θ` as an ODE for apples-to-apples comparison with the torch baselines.
- **LV experiment folder**: the neural-SDE Lotka–Volterra experiment (suite + benchmark + plotting) now lives under `experiments/lotka_volterra/`, with its own `README.md`. The deterministic paper table (`scripts/run_deterministic_benchmark.py`) stays at the repo root as the base-package console entry point.
- **Benchmark**: `experiments/lotka_volterra/run_sde_quick_benchmark.py` trains the four methods and writes `sde_metrics.json`. Flags: `--noise`, `--sigma`, `--loss`, `--n-paths`, `--device`.
- **Det→stoch mirror**: `experiments/lotka_volterra/run_det_vs_stoch_mirror.py` is the faithful stochastic mirror of `scripts/run_deterministic_benchmark.py` — the same LV table but every neural method is a Neural SDE trained against a true noisy process, metrics on the MC mean path. It answers "does the deterministic MPINODE advantage survive stochasticity?" and prints a verdict. `--mode positive` (3000 ep × 3 seeds, reproduce the ordering) or `--mode reframed` (fixed 400-ep budget × 3 seeds, honest result-at-budget).
- **Suite**: `experiments/lotka_volterra/run_full_experiment_grid.py` runs the full SDE+torch experiment grid (axes headline/noise/loss/solver_dt; budgets `smoke|reduced|full`) into `runs/sde_suite_<budget>/` with an up-front `manifest.json`, per-run `metrics.json`/`eval_arrays.npz`, and `--skip-existing` resumability; `experiments/lotka_volterra/plot_experiment_figures.py` renders the paper figure set from those files into `plots/sde/<budget>/`. The `full` budget is 78 runs. `--device auto|cpu|cuda|mps` is now honoured on **both** the torch baselines and the (now torch) SDE runs — the whole suite moves to CUDA/MPS together, no separate jax backend to install.
- **Full logging** (`--full-logging`, off by default): opt-in exhaustive capture for a run. Adds, per run: `checkpoints/epoch_NNNNN.{eqx,pth}` (full parameter-space trajectory; stride set by `--ckpt-every N`, default 1 under `--full-logging`, so pass `--ckpt-every 25` to cut checkpoint disk ~25× and stay under ~1 GB), per-epoch grad/weight stats in `history.json` (`grad_norm`, `weight_norm`, per-leaf `grad_leaf_norms`/`weight_leaf_{norms,mean,std,min,max}`, torch also `param_names`), the **complete** MC ensemble in `eval_arrays.npz` (`icK_model_paths` = all `sde_n_paths`, plus `icK_true_paths`) instead of the 8-path plotting sample, and `train.log` mirroring the trainer's full stdout/stderr. Both trainers move tensors to CPU before any stat/serialise, so it is device-agnostic. Per-layer histograms are not stored raw; recompute them offline from the checkpoints. The suite prints a checkpoint-count/disk estimate at start (only on a real run, not `--dry-run`).
- **Maths**: planned in `docs/sde_stochastic_math.md`, independently verified (SymPy + Monte-Carlo) in `docs/sde_stochastic_math_verification.md`; usage guide in `docs/sde_stochastic_modelling.md`.
- Tests: `tests/test_sde.py` (pure-torch pipeline checks), plus `tests/test_sde_math.py` (math-facts regressions from the verification doc) and `tests/test_sde_stochastic.py` (stochastic-pipeline checks) — all now torch, no jax skip guard. Long Monte-Carlo tests carry the `slow` marker — run the fast subset with `python -m pytest -m "not slow"`.

## Cloud

`cloud/` runs training on AWS EC2. Driver is `bash cloud/run_all.sh`; step scripts under `cloud/laptop/` are numbered `1_setup_aws.sh` … `6_teardown.sh`. Configure via `cloud/config.env` (copy from `config.env.example`); `RUN_MODE` and `SYNC_REPO`/`SYNC_LOGS` control what runs and what is uploaded. See `cloud/README.md`.
