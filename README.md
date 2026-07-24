# MPINeuralODE

**Neural ODE + Physics-Informed Residual + Multiple-Initial-Condition Multiple-Shooting**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue?logo=python&logoColor=white)](https://python.org)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-19_passed-brightgreen)](deterministic/tests/test_smoke.py)
[![Paper](https://img.shields.io/badge/paper-AI4Physics_ICML_2026-b31b1b)](#citation)

[Quick Start](#quick-start) · [How It Works](#how-it-works) · [API](#api) · [Reproducing the Paper](#reproducing-the-paper) · [Custom Systems](#custom-systems)

---

*Learn dynamical systems whose vector fields stay accurate (i) on out-of-sample initial conditions, (ii) over long prediction horizons, and (iii) with respect to conserved quantities — without requiring the exact governing equations.*

## Highlights

* **Three-axis evaluation** — out-of-sample MSE, long-horizon stability, Hamiltonian drift. A learned model that wins on one is not necessarily faithful on the others; reporting all three exposes silent geometric failure.
* **Closure-relation training** — the physics residual is local; the MIC curriculum is unanchored. Combined, each one constrains the regime the other cannot. Not a weighted sum.
* **No oracle required** — `MPINODE` approaches the Universal Differential Equation oracle (which assumes the exact equations) on every axis, without itself consulting them.
* **System-agnostic** — subclass `DynamicalSystem`, supply state dimension and an approximate `f_phys`, plug into the same training loop. Lotka–Volterra ships; Lorenz-63, FitzHugh–Nagumo, glycolytic are 30-line subclasses.
* **Reproducible** — a single `pip install -e .` plus `python deterministic/scripts/run_benchmark.py` reproduces every number and figure in the paper.

## How It Works

```
                          ┌────────────────────────────────────────────────────────────┐
                          │                       MPINeuralODE                         │
                          │                                                            │
   ground-truth f_phys    │   ┌─────────┐   ┌──────────┐   ┌──────────┐   ┌─────────┐ │
   ────────────────────►  │   │  MIC    ├──►│  Neural  ├──►│ dopri5   ├──►│  Three  │ │
   trajectory data        │   │ sampler │   │  field   │   │ integrate│   │  losses │ │
                          │   └─────────┘   └──────────┘   └──────────┘   └─────────┘ │
                          │        ▼              ▼               ▼            ▼       │
                          │  z(0) ~ D_IC    f_θ(z) ∈ R^n     ẑ(t)         L_data    │
                          │                                                  L_phys   │
                          │                                                  L_cont   │
                          └────────────────────────────────────────────────────────────┘
```

| Stage | Input | Output | What Happens |
| --- | --- | --- | --- |
| **MIC sampler** | per-epoch IC distribution `D_IC` | batch of `m` initial conditions | half uniform `[0.1, 10]²`, half log-uniform `[1e-3, 10]²`; fresh per epoch |
| **Neural field** | state `z ∈ R^n` | derivative `dz/dt ∈ R^n` | 3 hidden × 128 tanh MLP (Phase-1 winner); Xavier init |
| **Integrator** | `f_θ`, IC, time grid | predicted trajectory `ẑ(t)` | adaptive Dormand–Prince, split into K=4 multiple-shooting segments |
| **`L_data`** | `ẑ`, ground truth | scalar | trajectory MSE on the integrated rollout |
| **`L_phys`** | `f_θ`, `f_phys`, visited states | scalar | symmetric residual `‖f_θ − f_phys‖²` over predicted ∪ true collocation sets |
| **`L_cont`** | segment endpoints vs true boundaries | scalar | `‖ẑ_{k-1}(end) − z^{true}(t_k)‖²` averaged over interfaces (`z^{true}` at the next segment start, not the detached MIC IC) |

The composite objective is `L = L_data + λ_phys · L_phys + λ_cont · L_cont + λ_reg · ‖θ‖₁` with `λ_phys = 10`, `λ_cont = 1`, `λ_reg = 1e-5`.

## Five Methods

`train(method, ...)` accepts one of:

| Method | Physics residual | MIC multi-shoot | Use case |
| --- | :---: | :---: | --- |
| `NN` | ✗ | ✗ | Baseline Neural ODE |
| `PINN` | ✓ | ✗ | NN + soft physics constraint |
| `MIC` | ✗ | ✓ | NN + multiple-IC multi-shooting curriculum |
| **`MPINODE`** | ✓ | ✓ | **The full proposed method** |
| `Structured` | — | — | UDE oracle: known functional form, 4 scalars only |

## Quick Start

### Install

```bash
git clone https://github.com/LakeYang0818/MPINeuralODE.git && cd MPINeuralODE
pip install -e .
```

Or with `uv`:

```bash
uv pip install -e .
```

### Train and evaluate

```python
import torch
from mpinode_core import Config, LotkaVolterra
from mpinode import train, three_axis_report

cfg     = Config()                                     # LV-tuned defaults
system  = LotkaVolterra(alpha=1.5, beta=1.0, gamma=3.0, delta=1.0)

model, history = train(
    method="MPINODE",
    system=system,
    cfg=cfg,
    log_dir="./runs/mpinode",
    device="cuda" if torch.cuda.is_available() else "cpu",
)

report = three_axis_report(model, system, cfg)
print(f"OOS MSE        : {report['oos_mse']:.3e}")
print(f"Long-horizon   : {report['long_mse']:.3e}")
print(f"Hamiltonian    : {report['ham_drift']:.3e}")
```

### Reproduce the paper

```bash
python deterministic/scripts/run_benchmark.py --logs-dir runs/v1
python deterministic/scripts/run_benchmark.py --replot-only --logs-dir runs/v1     # cached
```

Trains all five methods, computes the three-axis evaluation, writes `runs/v1/metrics.json`.

## API

| Public symbol | Module | Purpose |
| --- | --- | --- |
| `Config` | `mpinode_core` | Dataclass holding every training hyperparameter; Phase-1 winners baked in as defaults |
| `train` | `mpinode` | `train(method, system, cfg, log_dir, device) → (model, history)` |
| `evaluate` | `mpinode` | Returns the four headline scalars: `in_mse`, `oos_mse`, `long_mse`, `ham_drift` |
| `three_axis_report` | `mpinode` | Same scalars plus arrays needed for plotting (long-horizon curve, Hamiltonian trajectory) |
| `NeuralODEField` | `mpinode_core` | The MLP vector-field model used by NN, PINN, MIC, MPINODE |
| `StructuredField` | `mpinode` | The 4-parameter Lotka–Volterra UDE used by `Structured` |
| `PositivityWrapper` | `mpinode_core` | One of `none / sigmoid / squared / clamp` applied to the raw vector-field output |
| `data_loss` | `mpinode` | Trajectory MSE |
| `physics_residual_loss` | `mpinode` | Symmetric `‖f_θ − f_phys‖²` over two collocation sets |
| `mic_continuity_loss` | `mpinode` | Segment-interface MSE vs true trajectory state at each boundary |
| `DynamicalSystem` | `mpinode_core` | Abstract base for ground-truth systems |
| `LotkaVolterra` | `mpinode_core` | Reference implementation with closed-form Hamiltonian |

## Custom Systems

Any continuous, (weakly) autonomous, sufficiently smooth dynamical system for which partial mechanistic knowledge is available is in scope. Implement two methods on a subclass of `DynamicalSystem`; the third is optional but unlocks the conservation axis:

```python
import torch
from mpinode_core import DynamicalSystem

class Lorenz63(DynamicalSystem):
    """The Lorenz 1963 system. Chaotic, no closed-form Hamiltonian."""

    def __init__(self, sigma=10.0, rho=28.0, beta=8/3):
        super().__init__()
        self.register_buffer("sigma", torch.tensor(sigma))
        self.register_buffer("rho",   torch.tensor(rho))
        self.register_buffer("beta",  torch.tensor(beta))

    @property
    def state_dim(self) -> int:
        return 3

    def forward(self, t, z):
        x, y, zc = z[..., 0], z[..., 1], z[..., 2]
        return torch.stack([
            self.sigma * (y - x),
            x * (self.rho - zc) - y,
            x * y - self.beta * zc,
        ], dim=-1)

    # hamiltonian(z) omitted → conservation axis returns NaN, others still work
```

Then plug into the same training call: `train("MPINODE", Lorenz63(), cfg)`.

**Restrictions.** The framework targets systems satisfying:

| Required | Why |
| --- | --- |
| Autonomous or weakly time-driven | Strongly forced systems → use Neural Controlled DEs instead |
| Continuous in state | Switching / hybrid systems break the adjoint method |
| Smooth enough for adaptive Runge–Kutta | Stiff systems work but demand tighter tolerances |
| Partial knowledge of `f_phys(z)` | Needed for the physics residual; if absent, set `physics_weight=0` and run MIC-only |

## Project Structure

> New to the codebase? Read **[`ARCHITECTURE.md`](ARCHITECTURE.md)** — a map of
> every file and how the deterministic and stochastic pipelines relate.

```
MPINeuralODE/                    # one workspace, `pip install -e .` installs all 3 packages
├── core/mpinode_core/           # SHARED: Config, systems, base NeuralODEField
│   ├── config.py                # Config dataclass with Phase-1 winners baked in
│   ├── fields.py                # NeuralODEField, PositivityWrapper (SDE subclasses these)
│   └── systems/__init__.py      # DynamicalSystem ABC + LotkaVolterra/Lorenz63/FitzHughNagumo
│
├── deterministic/               # DETERMINISTIC pipeline — package `mpinode`
│   ├── mpinode/
│   │   ├── models.py            # StructuredField (deterministic-only UDE oracle)
│   │   ├── losses.py            # data_loss, physics_residual_loss, mic_continuity_loss
│   │   ├── training.py          # train(method, system, cfg, ...) entry point
│   │   ├── evaluation.py        # three_axis_report, evaluate
│   │   └── cli.py               # `mpinode` console entry point
│   ├── scripts/run_benchmark.py # reproduce the paper's five-method table
│   ├── examples/                # run_three_systems.py demo
│   └── deterministic/tests/test_smoke.py
│
├── stochastic/                  # STOCHASTIC pipeline — package `mpinode_sde` (mirrors deterministic)
│   ├── mpinode_sde/
│   │   ├── fields.py            # DriftMLP + DiffusionHead + SDEField     (↔ core/fields.py)
│   │   ├── integrate.py         # integrate_sde (EM/Heun) + integrate_ode
│   │   ├── losses.py            # em_nll_loss + physics/continuity/L1      (↔ losses.py)
│   │   ├── training.py          # train_sde(method, ..., device=)         (↔ training.py)
│   │   ├── evaluation.py        # evaluate_sde (MC mean-path + σ recovery) (↔ evaluation.py)
│   │   ├── systems.py           # TrueDiagonalSDE + re-exported systems    (↔ systems/)
│   │   └── baselines.py         # score_predictor seam + DeepEnsemble + registry
│   ├── scripts/                 # run_benchmark.py, run_baseline_comparison.py
│   ├── tests/                   # test_sde*, test_baselines
│   └── RESEARCH_DIRECTION.md    # beat other stochastic methods — scope + compute budget
│
├── experiments/lotka_volterra/  # CROSS-PIPELINE studies (import both; see its README.md)
│   ├── run_full_experiment_grid.py   run_det_vs_stoch_mirror.py   plot_experiment_figures.py
│
├── docs/                        # SDE maths: plan, verification, usage
├── ARCHITECTURE.md              # ← file-by-file map
├── pyproject.toml
└── README.md
```

## Reproducing the Paper

The paper's headline numbers (`metrics.json`) and every figure can be reproduced from a fresh clone:

```bash
git clone https://github.com/LakeYang0818/MPINeuralODE.git && cd MPINeuralODE
pip install -e .
python deterministic/scripts/run_benchmark.py --logs-dir runs/repro --device cpu
```

On a single CPU core this completes in roughly two hours. With CUDA, under twenty minutes.

The five-method headline table:

| Method | OOS MSE ↓ | Long-horizon MSE ↓ | Hamiltonian drift ↓ |
| --- | --- | --- | --- |
| LV_NN | 20.46 | 20.46 | 1.082 |
| LV_PINN | 16.56 | 16.56 | 0.940 |
| LV_MIC | 15.97 | 15.97 | 0.943 |
| **MPINeuralODE** | **15.12** | **15.12** | **0.943** |
| LV_Structured *(oracle)* | 3.2e-6 | 3.2e-6 | 3.5e-3 |

`MPINeuralODE` is the best purely data-driven method on every axis simultaneously (26% OOS-MSE reduction over the baseline), closing most of the gap to the structured oracle.

## Phase-1 Ablation Winners

The architecture, temporal sampling, and positivity-handling choices are selected by a sequential ablation against a composite metric (log-space mean of in/oos/long MSE) using only the baseline NN, so the choice is decoupled from any PINN or MIC effect:

| Choice | Winner | Variants compared | Composite |
| --- | --- | --- | --- |
| Architecture | `128 × 4` | widths `{32, 64, 128, 256}`, depths `{2..6}` | 0.15 (lowest in grid) |
| Temporal sampling | `full` window | `full` / `expanding` / `sliding` | 2.095 |
| Positivity wrap | `clamp` ≡ `none` | `none` / `sigmoid` / `squared` / `clamp` | 2.095 (tied) |

`clamp(r, -20, 20)` ties `none` because at width 128 the raw vector-field output never approaches the bound, so the clamp acts as the identity on every forward pass that matters. We adopt clamp as a deterministic safety net against the rare blow-up that the unwrapped network cannot prevent.

## Testing

```bash
python -m pytest deterministic/tests/test_smoke.py -q
```

Nineteen tests covering imports, API contracts, loss properties (zero at truth), and a tiny end-to-end training round. Runs in ~30 seconds on CPU.

## Citation

If you use this code or the three-axis evaluation methodology in your research, please cite:

```bibtex
@inproceedings{Yang2026MPINeuralODE,
  author    = {Yang, Lake and Malpica-Morales, Antonio and
               Papadakis Wood, Frank Ioannis and Kalliadasis, Serafim},
  title     = {{MPINeuralODE}: Multiple-Initial-Condition Physics-Informed
               Neural {ODE}s for Globally Consistent Dynamical System Learning},
  booktitle = {AI for Physics Workshop at ICML 2026},
  year      = {2026},
}
```

## License

MIT — see [LICENSE](LICENSE).

Department of Chemical Engineering, Imperial College London.
