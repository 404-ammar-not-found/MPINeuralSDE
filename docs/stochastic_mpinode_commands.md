# Stochastic MPINODE — Commands & What They Produce

Everything for the Neural-SDE (stochastic MPINODE) pipeline lives under
`stochastic/mpinode_sde/` and `experiments/lotka_volterra/`. Pure PyTorch — runs on
`cpu`, `cuda`, or `mps` via `--device` (default `auto`: cuda → mps → cpu).

The four neural methods carry over: `NN`, `PINN`, `MIC`, `MPINODE`.
`Structured` is torch-only and does **not** run in the SDE pipeline.

---

## 1. Sanity check — is the pipeline sound?

```bash
python -m pytest tests/test_sde.py tests/test_sde_math.py tests/test_sde_stochastic.py -q -m "not slow"
```

- `test_sde.py` — pure-torch pipeline checks (fields, solver, training loop).
- `test_sde_math.py` — regressions on the verified math facts (noise floors, σ bias).
- `test_sde_stochastic.py` — stochastic-pipeline checks (true noise → recovery).
- `-m "not slow"` skips the long Monte-Carlo checks. Drop it for the full run.

Run this first. If it's green, the pipeline is intact.

---

## 2. The headline result — det → stoch mirror

This is the one that answers the whole point of the project: **does the
deterministic MPINODE advantage survive stochasticity?** It's the faithful
stochastic twin of the deterministic paper table — same LV table, but every
neural method is a Neural SDE trained against a true noisy process, with metrics
on the Monte-Carlo mean path. It prints a verdict at the end.

```bash
# Reproduce the ordering: 3000 epochs × 3 seeds
python experiments/lotka_volterra/run_det_vs_stoch_mirror.py --mode positive
w
# Honest result-at-fixed-budget: 400 epochs × 3 seeds
python experiments/lotka_volterra/run_det_vs_stoch_mirror.py --mode reframed
```

- `--mode positive` — long budget, meant to reproduce the method ordering.
- `--mode reframed` — fixed 400-ep budget, the "what do you actually get for a
  set compute budget" version.

---

## 3. Quick single-table benchmark

Trains the four methods and writes `sde_metrics.json`. Faster than the mirror,
good for iterating.

```bash
python experiments/lotka_volterra/run_sde_quick_benchmark.py \
    --noise multiplicative --sigma 0.05 --loss em_nll --n-paths 32
```

Flags:

| Flag         | Meaning                                                                 |
|--------------|-------------------------------------------------------------------------|
| `--noise`    | `none` \| `additive` \| `multiplicative`. Sets the *true* process.      |
| `--sigma`    | True diffusion magnitude (default `0.05`).                               |
| `--loss`     | `em_nll` (identifies drift **and** diffusion) \| `mse` (drift only).    |
| `--n-paths`  | MC paths for evaluation (default `32`).                                  |
| `--device`   | `auto` \| `cpu` \| `cuda` \| `mps`.                                      |

---

## 4. The diffusion (σ) recovery — the actually-stochastic part

Recovering the diffusion coefficient σ is what makes this a Neural **SDE** and
not just a noisy ODE. It's reported as `sigma_rel` / `sigma_mae` by
`evaluate_sde`.

**Two conditions to get real numbers:**

1. Train against a true noisy process: `--noise additive` or `--noise multiplicative`.
   With `--noise none` there is no σ to recover → `sigma_rel`/`sigma_mae` are NaN.
2. Use `--loss em_nll`. The EM transition pseudo-NLL identifies σ from transition
   statistics; `--loss mse` recovers drift only.

```bash
python experiments/lotka_volterra/run_sde_quick_benchmark.py \
    --noise multiplicative --sigma 0.05 --loss em_nll --n-paths 32
```

### Known σ bias — read before trusting the number

The EM pseudo-likelihood has a discretisation bias in σ (the **drift is
unaffected**). At observation step `dt=0.1`, σ̂ comes out **~+52% high**. Shrink
the obs step if you want a clean σ:

| obs `dt` | σ̂ error |
|----------|---------|
| `0.10`   | **+52%** |
| `0.05`   | +8%      |
| `0.025`  | +1%      |

The dominant term is deterministic Euler drift-curvature, not the O(dt) Itô term.

### Noise-type tradeoff

- `multiplicative` (`g = σ|z|`) — positivity-safe over the training horizon.
  **Benchmark default.**
- `additive` (`g = σ` const) — drift stays exactly identifiable (Itô = Stratonovich)
  but blows up on long horizons. Short-horizon clean-σ demos only.

---

## 5. Full experiment grid + figures

The complete suite across axes (headline / noise / loss / solver_dt).
Budgets: `smoke` \| `reduced` \| `full` (full = 78 runs). Resumable via
`--skip-existing`.

```bash
# See the grid + estimated wall time without writing anything
python experiments/lotka_volterra/run_full_experiment_grid.py --budget smoke --dry-run

# Run the reduced suite
python experiments/lotka_volterra/run_full_experiment_grid.py --budget reduced --logs-dir runs/sde_suite_reduced

# Render the paper figure set → plots/sde/<budget>/
python experiments/lotka_volterra/plot_experiment_figures.py runs/sde_suite_reduced
```

Each run writes `metrics.json` + `eval_arrays.npz`. Resume an interrupted suite
by re-running the same command with `--skip-existing`.

### Full logging (opt-in, off by default)

```bash
python experiments/lotka_volterra/run_full_experiment_grid.py \
    --budget full --full-logging --ckpt-every 25
```

Adds per run: full parameter-trajectory checkpoints (`--ckpt-every N` stride —
pass `25` to keep disk under ~1 GB), per-epoch grad/weight stats, the complete
MC ensemble in `eval_arrays.npz`, and a `train.log`.

---

## Metrics glossary (`evaluate_sde`)

| Metric                | Meaning                                                        |
|-----------------------|----------------------------------------------------------------|
| `in_mse`              | MC mean-path MSE, in-distribution ICs.                         |
| `oos_mse`             | MC mean-path MSE, out-of-sample ICs.                           |
| `long_mse`            | MC mean-path MSE, long horizon.                                |
| `ham_drift`           | Expected Hamiltonian drift over the ensemble.                  |
| `sigma_rel`/`sigma_mae` | Diffusion recovery vs true `g`. **NaN when `--noise none`.** |
| `path_std`            | Spread of the MC ensemble.                                     |

Comparison is always **MC mean path vs truth** — never one noisy sample vs the
ODE. `drift_only=True` integrates `f_θ` as a plain ODE for apples-to-apples
comparison against the deterministic baselines.

---

## Reference docs

- `docs/sde_stochastic_math.md` — the planned math.
- `docs/sde_stochastic_math_verification.md` — SymPy + Monte-Carlo verification.
- `docs/sde_stochastic_modelling.md` — usage guide.
- `experiments/lotka_volterra/README.md` — the LV experiment folder.



Written to docs/stochastic_mpinode_commands.md. Covers: pytest sanity → det/stoch mirror (the headline result) → quick benchmark → the diffusion σ-recovery section (with the +52% bias table and the two conditions to get non-NaN numbers) → full grid + figures, plus a metrics glossary.

All commands and numbers are pulled straight from CLAUDE.md — I didn't run anything, so if you want me to verify a flag actually exists (e.g. --n-paths on the quick benchmark), say so and I'll grep the scripts.

✻ Sautéed for 42s

※ recap: You wanted the commands for testing the stochastic MPINODE and its diffusion recovery. I wrote them all to docs/stochastic_mpinode_commands.md with explanations. Next: run one of those commands, or have me verify txist. (disable recaps in /config)

❯ So what do i run to get results for a workshop paper

Let me verify the flags actually exist before handing you a run pl

  Listed 1 directory

Flags confirmed. For a workshop paper you need exactly two figuresim and the diffusion claim. Here's the minimal path:

1. Headline table — "does the MPINODE advantage survive noise?"

python experiments/lotka_volterra/run_det_vs_stoch_mirror.py \
    --mode positive --device auto --logs-dir runs/paper_mirror
This is your main table: 4 methods × 3 seeds, Neural SDEs vs a trun the MC mean path, and it prints a verdict. positive mode (3000ep) is the one that reproduces the ordering — use that for the paper, not reframed.

2. Diffusion recovery — the "it's genuinely stochastic" result

The mirror uses em_nll at the default obs dt, where σ̂ is ~+52% biased. For a trustworthy σ number, run the quick benchmark at low dt:
python experiments/lotka_volterra/run_sde_quick_benchmark.py \
    --noise multiplicative --sigma 0.05 --loss em_nll --n-paths 32 \
    --device auto --logs-dir runs/paper_sigma
→ runs/paper_sigma/sde_metrics.json has sigma_rel/sigma_mae. Note: to actually hit the +1–8% σ error you need obs dt ≤ 0.05 — that's a Config field, not a CLI
flag. Check whether the quick benchmark exposes it before quoting  if you want the low-dt number).

Run order

1. pytest ... -m "not slow" — 30s, confirms nothing's broken.
2. Both commands above — background them, they're the real cost.
3. run_full_experiment_grid.py --budget reduced + plot_experiment_t the ablation figures (noise/loss/solver axes). For a workshoppaper the two tables above are usually enough — skip the grid unless a reviewer would ask for ablations.

Two decisions I need from you before I kick anything off:

⏺ User answered Claude's questions:
· How much do you want for the workshop paper? → Tables + ablat
· Want me to launch the runs now, or just hand you the commands? → Just the commands

For the σ number let me check whether obs-dt is reachable, since it matters for the paper.

  Searched for 1 pattern

Confirmed: the observation grid is cfg.dt = 0.1, and the quick benchmark does not expose it as a flag. So as written it runs at dt=0.1 → σ̂ +52% biased. To publish a clean σ you need dt ≤ 0.05, which currently means a one-et cfg.dt = 0.05 after Config is built, or add a --dt flag).Flagging that now so you don't quote a biased number in the paper.

Here's the full runbook, in order:

# ── 0. Sanity (30s) ────────────────────────────────────────────
python -m pytest tests/test_sde.py tests/test_sde_math.py tests/te "not slow"

# ── 1. Headline table: does MPINODE advantage survive noise? ───
python experiments/lotka_volterra/run_det_vs_stoch_mirror.py \
    --mode positive --device auto --logs-dir runs/paper_mirror
#    → prints the LV table + verdict; 4 methods × 3 seeds, MC mean-path metrics

# ── 2. Diffusion σ recovery ────────────────────────────────────
python experiments/lotka_volterra/run_sde_quick_benchmark.py \
    --noise multiplicative --sigma 0.05 --loss em_nll --n-paths 32 \
    --device auto --logs-dir runs/paper_sigma
#    → runs/paper_sigma/sde_metrics.json has sigma_rel / sigma_mae
#    ⚠ dt=0.1 → σ ~+52% high. For a clean number, run at dt≤0.05 (

# ── 3. Ablation figures (noise / loss / solver axes) ───────────
python experiments/lotka_volterra/run_full_experiment_grid.py \
    --budget reduced --device auto --logs-dir runs/sde_suite_reduc
python experiments/lotka_volterra/plot_experiment_figures.py runs/sde_suite_reduced
#    → figures land in plots/sde/reduced/
#    Note: your memory says this suite was stopped at 4/15 — --skip-existing resumes it

Costs: step 1 (3000 ep × 3 seeds) and step 3 (reduced grid) are the expensive ones — background them or run on cuda/mps. Steps 0 and 2 are quick.

Want me to add a --dt flag to the quick benchmark? It's a genuine two-line change and it's the difference between a +52%-biased σ and a +8% one in your table — worth doing before you generate the paper number.

✻ Churned for 1m 0s