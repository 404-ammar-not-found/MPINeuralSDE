# Lotka–Volterra experiment (Neural SDE identifiability)

This folder holds the **complete Lotka–Volterra experiment** for the stochastic
MPINODE work: the neural-SDE methods (pure PyTorch) benchmarked side by side with
the deterministic torch baselines. The whole pipeline is torch and runs on
cpu/cuda/mps via `--device`.

> **Scope note.** Every run here is on Lotka–Volterra, a predator–prey
> population-dynamics model — *not* a physical system. The methods
> (diffusion-coefficient identification, inverse problems, uncertainty-aware
> inference) are in scope for a physics-ML venue, but the test system is not.
> A genuinely physical system (e.g. overdamped double-well Langevin, or a
> Van der Pol / Duffing oscillator) belongs in a sibling folder and is **not**
> covered by anything in here.

## The claim these experiments support

The headline is **not** "MPINODE has the lowest out-of-sample MSE" — at reachable
epoch budgets the deterministic ordering is not robust. The robust, novel result
is about **diffusion (σ) recovery**:

> A drift prior (the physics residual) improves diffusion recovery as a
> byproduct. Methods with the residual (PINN, MPINODE) recover σ near the
> Euler–Maruyama discretisation floor (σ_rel ≈ 0.73–0.78); drift-only methods
> (NN, MIC) sit at σ_rel ≈ 0.96–0.97. And the residual σ bias is a **Δt³
> discretisation artefact** (the EM variance estimate absorbs drift-curvature
> error), not a real diffusion error — provable by sweeping the observation Δt.

Axis A establishes the split; axis D proves it is a Δt artefact. Those two carry
the paper.

## The four experiment axes

All defined in `run_full_experiment_grid.py::build_grid`.

| Axis | What varies | What it shows |
|------|-------------|---------------|
| **A — headline** | 4 SDE methods (multiplicative σ=0.05, `em_nll`, Heun, obs dt=0.1, t=30) + 5 torch methods on the clean benchmark | Main results table: drift metrics **and** the σ-recovery split by physics residual. |
| **B — noise** | `sde_true_noise ∈ {none, multiplicative, additive}` (+ a σ-magnitude sweep on `full`) | There *is* a σ to recover (`none` is the control); additive is the clean-identifiability regime (Itô=Stratonovich); recovery is stable across σ. Additive uses t_train=5 (it blows up LV positivity at 30). |
| **C — loss** | `em_nll` vs pathwise `mse` | σ recovery *requires* the EM transition-NLL loss — pathwise MSE fits the mean path but identifies no diffusion. Isolates the mechanism. |
| **D — solver_dt** | Heun vs Euler; **obs-dt sweep** 0.2 / 0.1 / 0.05 / 0.025 | **The critical ablation.** σ bias (+250/+52/+8/+1%) tracks Δt³ (exponent ≈ 2.9). If σ_rel → 0 along a Δt³ slope, the bias is drift-curvature absorption, not a diffusion failure. Without this a reviewer dismisses the headline. |

## The three budgets

Set with `--budget`. Epochs, seeds, eval Monte-Carlo paths, and grid extent all
scale together (see `_BUDGETS` in the driver).

| Budget | Epochs (SDE/torch) | Seeds | Eval MC paths | Runs | Rough wall time |
|--------|--------------------|-------|---------------|------|-----------------|
| `smoke` | 3 / 3 | 42 | 8 | 5 | < 3 min — plumbing only, tiny nets, t=3 |
| `reduced` | 300 / 500 | 42 | 64 | 15 | ~45 min laptop (dry-run estimates ~3.6 h; the built-in estimate runs ~4.5× pessimistic vs measured) |
| `full` | library default | 42, 43, 44 | 256 | 78 | hours-to-days on CPU; use `--device cuda`/`mps` to accelerate the SDE runs (they dominate wall time) |

## How to run each version of the full experiment

All commands are run **from the repo root**. The whole pipeline is pure torch —
a plain `pip install -e .` is enough (the `[sde]` extra is now empty).

```bash
# 0. Always preview the grid + estimated wall time first (writes nothing):
python experiments/lotka_volterra/run_full_experiment_grid.py --budget full --dry-run

# 1. SMOKE — verify the plumbing end to end (< 3 min):
python experiments/lotka_volterra/run_full_experiment_grid.py --budget smoke

# 2. REDUCED — the laptop-scale run (1 seed, ~15 runs):
python experiments/lotka_volterra/run_full_experiment_grid.py --budget reduced --device auto

# 3. FULL — the paper grid (78 runs, 3 seeds), resumable:
python experiments/lotka_volterra/run_full_experiment_grid.py --budget full --device auto --skip-existing

# 4. PAPER-CRITICAL SUBSET — the two axes that carry the claim, if you can't run all 78:
python experiments/lotka_volterra/run_full_experiment_grid.py --budget full \
    --axes headline solver_dt --device auto --skip-existing
```

Outputs land in `runs/sde_suite_<budget>/` (git-ignored): per-run
`config.json` / `metrics.json` / `history.csv` / checkpoint (`best.pth`) /
`eval_arrays.npz`, plus root-level `manifest.json`, `aggregate.json`,
`env.json`, `suite.log`.

### Rendering the figures

```bash
# From real suite output:
python experiments/lotka_volterra/plot_experiment_figures.py runs/sde_suite_full

# Or fold plotting into the run:
python experiments/lotka_volterra/run_full_experiment_grid.py --budget full --plot

# Dev mode — fake data, no run needed (checks the figure code):
python experiments/lotka_volterra/plot_experiment_figures.py --synthetic
```

Figures are written to `plots/sde/<budget>/`.

## Useful flags

- `--device auto|cpu|cuda|mps` — moves **both** the torch baselines and the
  (now torch) SDE runs to the chosen device. The SDE runs dominate wall time,
  so this is the main lever; no separate jax/GPU backend to install.
- `--axes headline noise loss solver_dt` — restrict to specific axes.
- `--methods NN PINN MIC MPINODE Structured` — restrict to specific methods.
- `--seeds 42 43 44` — override the budget's seed list.
- `--skip-existing` / `--no-skip-existing` — resumability (default on): skips
  runs whose `metrics.json` already exists.
- `--full-logging` (+ `--ckpt-every N`) — exhaustive per-run capture
  (per-epoch checkpoints, grad/weight stats, the complete MC ensemble,
  `train.log`). Large on disk; use `--ckpt-every 25` to subsample checkpoints.
- `--quiet` — suppress per-decile trainer progress.

## Faithful mirror experiments (deterministic → stochastic)

`run_det_vs_stoch_mirror.py` is the "literally just change deterministic → stochastic" study:
the **same table as the original `scripts/run_deterministic_benchmark.py`** (methods ×
`in_mse` / `oos_mse` / `long_mse` / `ham_drift`), except every neural method is
now a Neural SDE trained against a *true* stochastic process, and every
trajectory metric is the Monte-Carlo **mean-path** version. `Structured` is
included as the deterministic known-form oracle reference row (evaluated
deterministically, σ_rel = NaN), exactly as in the original 5-method table. It
runs multiple seeds and prints an **automatic ordering verdict** — the scientific
payload — stating whether MPINODE's lead is separated beyond seed spread.

It answers one question: *does the deterministic MPINODE advantage survive the
transition to a stochastic model?* Two run modes, identical machinery, differing
only in budget and framing:

### Experiment 1 — Positive mirror
> *"The deterministic advantage survives stochasticity."* Library-default epochs
> (3000) × 3 seeds — the compute-heavy run whose purpose is to reproduce the
> ordering under noise. If MPINODE still leads with separation, that is the
> headline and the most faithful possible extension.

```bash
python experiments/lotka_volterra/run_det_vs_stoch_mirror.py --mode positive --device cpu
# → runs/mirror_positive/mirror_metrics.json  (verdict printed at the end)
```

Cost: 5 methods × 3 seeds at library-default epochs. This is a **multi-hour to
multi-day** run on CPU; pass `--device cuda`/`mps` to accelerate it.

### Experiment 2 — Reframed mirror
> *"Does the advantage survive at a reachable budget?"* A fixed budget (default
> 400 epochs) × 3 seeds. Reports whatever ordering emerges, with error bars, and
> states plainly whether it is separated. An honest result with the same
> skeleton — and the question a deterministic→stochastic change is *meant* to ask.

```bash
python experiments/lotka_volterra/run_det_vs_stoch_mirror.py --mode reframed --device cpu
# → runs/mirror_reframed/mirror_metrics.json  (verdict printed at the end)
```

Cost: 5 methods × 3 seeds at 400 epochs — order of an hour or two on CPU.

**The verdict line is the deliverable.** It is one of:
- `... advantage SURVIVES stochasticity at this budget.` (MPINODE leads, gap > seed spread)
- `... lead NOT separated at this budget ...` (MPINODE leads, but within seed spread)
- `... does NOT survive at this budget; the ordering is budget-limited noise.` (MPINODE not rank 1)

Per your own reduced-run notes, the reframed mirror is expected to land on one of
the latter two at reachable budgets; the positive mirror is the bet that enough
compute recovers the ordering. Run both — the pair *is* the honest story.

Useful flags: `--epochs N` (override budget), `--seeds ...`, `--methods ...`,
`--noise none|additive|multiplicative` (default multiplicative), `--sigma`,
`--n-paths`, `--no-structured`, `--device`, `--logs-dir`, `--quiet`.

> Same scope caveat as the rest of this folder: the mirror is on Lotka–Volterra.
> For AI4Physics the *same table* would need to sit on a physical system.

## Also in this folder

- **`run_sde_quick_benchmark.py`** — a lighter standalone driver that trains the four
  neural SDE methods on LV and writes `sde_metrics.json` (no torch baselines, no
  axes). Flags: `--noise`, `--sigma`, `--loss`, `--n-paths`. Use it for a quick
  single-setting check rather than the full grid.

The deterministic paper table (5 torch methods, no SDE) is reproduced by
`scripts/run_deterministic_benchmark.py` at the repo root — it is the base-package console
entry point and stays there, not in this folder.
