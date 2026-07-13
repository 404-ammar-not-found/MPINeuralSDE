# Architecture map

A "what is every file and how do they relate" guide. Read this first if the
layout is unfamiliar.

## The one big idea

There are **two parallel pipelines** that share the same `Config` and the same
five-method design:

| Concern | Deterministic (base, Lake's original) | Stochastic (SDE extension) |
|---|---|---|
| package | `mpineuralode/` | `mpineuralode/sde/` |
| model | Neural **ODE** (`f_θ` drift) | Neural **SDE** (`f_θ` drift + `g_θ` diffusion) |
| solver | `torchdiffeq` dopri5 | hand-written Euler–Maruyama / Heun |
| what it learns | dynamics | dynamics **+** the noise level σ |

`mpineuralode/sde/` deliberately **mirrors** the base package **file-for-file**
(same names, one folder down) so each stochastic piece sits next to its
deterministic sibling. That mirroring is why you see two `losses.py`, two
`training.py`, etc. — same role, one is ODE, one is SDE.

Both pipelines are pure **PyTorch** and run on cpu / cuda / mps.

## The base package — `mpineuralode/` (deterministic)

| File | What it is |
|---|---|
| `config.py` | `Config` dataclass — **every** hyperparameter in one place. Start here. |
| `models.py` | `NeuralODEField` (the MLP drift), `PositivityWrapper`, `StructuredField` (known-form LV oracle). |
| `losses.py` | Trajectory MSE, physics residual, MIC continuity — the three loss terms. |
| `training.py` | `train(method, ...)` → the training loop for all 5 methods. **The heart of the repo.** |
| `evaluation.py` | `three_axis_report` / `evaluate` — the OOS / long-horizon / Hamiltonian-drift metrics. |
| `systems/__init__.py` | Ground-truth systems: `LotkaVolterra`, `Lorenz63`, `FitzHughNagumo`. |
| `cli.py` | Console entry (`mpineuralode` command) → runs the deterministic benchmark script. |

## The SDE extension — `mpineuralode/sde/` (stochastic)

Each file is the stochastic counterpart of the base file with the same name.

| File | What it is | Base sibling |
|---|---|---|
| `fields.py` | `DriftMLP` (subclasses `NeuralODEField`) + `DiffusionHead` (`g_θ`) + `SDEField`. | `models.py` |
| `integrate.py` | `integrate_sde` (Euler–Maruyama/Heun) + `integrate_ode` (dopri5 truth). | — |
| `losses.py` | `em_nll_loss` (the key one — identifies drift **and** σ) + physics/continuity/L1. | `losses.py` |
| `training.py` | `train_sde(method, ..., device=)` — SDE training loop. | `training.py` |
| `evaluation.py` | `evaluate_sde` — Monte-Carlo mean-path metrics + σ-recovery. | `evaluation.py` |
| `systems.py` | `TrueDiagonalSDE` (a system + a *known* noise, for σ-recovery) + re-exports the base systems. | `systems/__init__.py` |

## Scripts — how to actually run things

| Script | What it does | Output |
|---|---|---|
| `scripts/run_deterministic_benchmark.py` | Lake's original: trains the 5 methods on LV, prints the deterministic paper table. (= the `mpineuralode` console command.) | `metrics.json` |
| `experiments/lotka_volterra/run_full_experiment_grid.py` | The **big** stochastic experiment: all four axes (headline/noise/loss/solver_dt) × budgets × seeds. Resumable. | `runs/sde_suite_<budget>/` |
| `experiments/lotka_volterra/run_sde_quick_benchmark.py` | A **quick** one-setting SDE table (4 methods, no axes). Use for a fast check. | `sde_metrics.json` |
| `experiments/lotka_volterra/run_det_vs_stoch_mirror.py` | The "does the deterministic advantage survive noise?" study — same table as the deterministic benchmark but stochastic, multi-seed, with an automatic verdict. | `runs/mirror_<mode>/` |
| `experiments/lotka_volterra/plot_experiment_figures.py` | Renders the figure set from a `run_full_experiment_grid.py` output directory. | `plots/sde/<budget>/` |

Rule of thumb: **quick check** → `run_sde_quick_benchmark.py`; **the paper grid**
→ `run_full_experiment_grid.py` then `plot_experiment_figures.py`; **the
det-vs-stoch question** → `run_det_vs_stoch_mirror.py`.

## Control flow (both pipelines)

```
Config  ──►  train / train_sde   ──►  best.pth (checkpoint)
  │              │                          │
  │              ▼                          ▼
systems ──►  ground-truth targets     evaluate / evaluate_sde  ──►  metrics.json
                                             │
                                             ▼
                                 plot_experiment_figures.py  ──►  figures
```

## Tests

| File | Covers |
|---|---|
| `tests/test_smoke.py` | Base deterministic pipeline (imports, shapes, short training, 3 systems). |
| `tests/test_sde.py` | SDE pipeline behaviour (fields, solver, training, eval). |
| `tests/test_sde_math.py` | The verified math facts (SymPy + Monte-Carlo regressions). |
| `tests/test_sde_stochastic.py` | Stochastic-specific behaviour (σ-recovery, checkpoints, noise). |

Run everything: `python -m pytest -q`. Fast subset: `python -m pytest -m "not slow"`.

## Docs

- `docs/sde_stochastic_math.md` — the maths plan.
- `docs/sde_stochastic_math_verification.md` — the same maths, independently verified.
- `docs/sde_stochastic_modelling.md` — usage guide for the stochastic modelling.
- `experiments/lotka_volterra/README.md` — how to run the experiments + what they show.
- `CLAUDE.md` — dense reference for contributors (and AI assistants).
