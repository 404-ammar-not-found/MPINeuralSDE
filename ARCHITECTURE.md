# Architecture map

A "what is every file and how do they relate" guide. Read this first if the
layout is unfamiliar.

## The one big idea

Three packages across three source folders: a shared **core** and two parallel
pipelines that both build on it and share the same `Config` and five-method design.

| Concern | Deterministic (Lake's original) | Stochastic (SDE extension) |
|---|---|---|
| package | `deterministic/mpinode/` | `stochastic/mpinode_sde/` |
| model | Neural **ODE** (`f_θ` drift) | Neural **SDE** (`f_θ` drift + `g_θ` diffusion) |
| solver | `torchdiffeq` dopri5 | hand-written Euler–Maruyama / Heun |
| what it learns | dynamics | dynamics **+** the noise level σ |

Both depend only on `core/mpinode_core/` (shared `Config`, systems, and the base
`NeuralODEField` that the stochastic `DriftMLP` subclasses). Neither pipeline
imports the other — the dependency DAG is acyclic:

```
mpinode_core  ←  mpinode
mpinode_core  ←  mpinode_sde
mpinode_core, mpinode, mpinode_sde  ←  experiments/ (cross-pipeline)
```

`stochastic/mpinode_sde/` deliberately **mirrors** `deterministic/mpinode/`
file-for-file (two `losses.py`, two `training.py`, …) — same role, one ODE, one
SDE. Everything is pure **PyTorch**, cpu / cuda / mps.

## Shared core — `core/mpinode_core/`

| File | What it is |
|---|---|
| `config.py` | `Config` dataclass — **every** hyperparameter (incl. `sde_*`). Start here. |
| `fields.py` | `NeuralODEField` (the MLP drift) + `PositivityWrapper`. Shared base field; `DriftMLP` subclasses it. |
| `systems/__init__.py` | Ground-truth systems: `LotkaVolterra`, `Lorenz63`, `FitzHughNagumo`. |

## Deterministic pipeline — `deterministic/mpinode/`

| File | What it is |
|---|---|
| `models.py` | `StructuredField` (known-form LV oracle) — deterministic-only. |
| `losses.py` | Trajectory MSE, physics residual, MIC continuity. |
| `training.py` | `train(method, ...)` → loop for all 5 methods. **The heart of the repo.** |
| `evaluation.py` | `three_axis_report` / `evaluate` — OOS / long-horizon / Hamiltonian-drift. |
| `cli.py` | Console entry (`mpinode` command) → runs `scripts/run_benchmark.py`. |
| `scripts/run_benchmark.py` | Trains the 5 methods on LV → the deterministic paper table (`metrics.json`). |
| `examples/run_three_systems.py` | Minimal demo across the three systems. |
| `tests/test_smoke.py` | Base pipeline (imports, shapes, short training, 3 systems). |

## Stochastic pipeline — `stochastic/mpinode_sde/`

| File | What it is | Base sibling |
|---|---|---|
| `fields.py` | `DriftMLP` (subclasses `NeuralODEField`) + `DiffusionHead` (`g_θ`) + `SDEField`. | `core/fields.py` + `models.py` |
| `integrate.py` | `integrate_sde` (Euler–Maruyama/Heun) + `integrate_ode` (dopri5 truth). | — |
| `losses.py` | `em_nll_loss` (identifies drift **and** σ) + physics/continuity/L1. | `losses.py` |
| `training.py` | `train_sde(method, ..., device=)` — SDE training loop. | `training.py` |
| `evaluation.py` | `evaluate_sde` — Monte-Carlo mean-path metrics + σ-recovery. | `evaluation.py` |
| `systems.py` | `TrueDiagonalSDE` (system + *known* noise) + re-exports base systems. | `systems/__init__.py` |
| `baselines.py` | `score_predictor` seam + `DeepEnsemble` baseline + registry — compare vs **other** stochastic methods. | — |
| `scripts/run_benchmark.py` | Quick 4-method SDE table (`sde_metrics.json`). | — |
| `scripts/run_baseline_comparison.py` | MPINODE-SDE vs external baselines, per-axis winner. | — |
| `tests/test_sde*.py`, `test_baselines.py` | SDE pipeline + math facts + stochastic behaviour + baseline seam. | — |
| `RESEARCH_DIRECTION.md` | Scope: make MPINODE stochastic and beat other stochastic methods where it excels. | — |

## Cross-pipeline experiments — `experiments/lotka_volterra/`

| Script | What it does | Output |
|---|---|---|
| `run_full_experiment_grid.py` | The **big** stochastic experiment: all axes × budgets × seeds. Resumable. Imports torch baselines **and** SDE. | `runs/sde_suite_<budget>/` |
| `run_det_vs_stoch_mirror.py` | "Does the deterministic advantage survive noise?" — multi-seed, auto verdict. | `runs/mirror_<mode>/` |
| `plot_experiment_figures.py` | Renders the figure set from a grid output dir. | `plots/sde/<budget>/` |

## Control flow (both pipelines)

```
Config  ──►  train / train_sde   ──►  best.pth (checkpoint)
  │              │                          │
  │              ▼                          ▼
systems ──►  ground-truth targets     evaluate / evaluate_sde  ──►  metrics.json
```

## Docs

- `docs/sde_stochastic_math.md` — the maths plan.
- `docs/sde_stochastic_math_verification.md` — the same maths, independently verified.
- `docs/sde_stochastic_modelling.md` — usage guide for the stochastic modelling.
- `stochastic/RESEARCH_DIRECTION.md` — the "beat other stochastic methods" scope + compute budget.
- `experiments/lotka_volterra/README.md` — how to run the experiments.
- `CLAUDE.md` — dense reference for contributors (and AI assistants).
