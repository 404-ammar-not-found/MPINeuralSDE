# Stochastic MPINODE — research direction & scope

**One folder, one question.** Take LakeYang's deterministic **MPINODE**
architecture (Neural ODE + physics-informed residual + Multiple-Initial-Condition
multiple-shooting curriculum), make it **stochastic** (Neural SDE that also learns
the diffusion), and test whether the *deterministic MPINODE advantage survives and
wins against other stochastic methods* — specifically in the regimes where MPINODE
is known to excel.

This doc is the scope. It defines the hypothesis, the baselines to beat, the
environments, the evaluation protocol, the codebase amendments required to run
it, and a measured compute budget (including Jetson Orin Nano).

---

## 1. Where MPINODE excels (the home turf)

The deterministic paper shows MPINODE wins on a **three-axis** report — a model can
win one axis and silently fail another, so they are reported together:

| axis | metric | why MPINODE wins it |
|------|--------|---------------------|
| Out-of-sample ICs | `oos_mse` | mixed-IC curriculum (`_sample_ics`) trains the field off-trajectory |
| Long horizons | `long_mse` | multiple-shooting continuity keeps the field faithful past the training window |
| Conserved quantities | `ham_drift` | physics residual pins the geometry (LV Hamiltonian) |

**Claim under test:** under a *true stochastic process*, MPINODE-SDE keeps these
three advantages **and** recovers the noise level (`sigma_rel`) with well-calibrated
spread (`path_std`), beating external stochastic baselines that lack the physics +
MIC inductive bias — most decisively on the conservation and long-horizon axes.

## 2. The methods

- **MPINODE-SDE (ours):** `SDEField = DriftMLP + DiffusionHead`, trained with the
  EM transition pseudo-NLL (`em_nll`) + symmetric physics residual + MIC continuity
  + L1. Already implemented (`mpinode_sde`, method `"MPINODE"`).
- **Within-family ablations (already implemented):** `NN` (vanilla Neural SDE, no
  physics/MIC), `PINN` (physics only), `MIC` (shooting only). These isolate *which*
  ingredient carries the advantage.

## 3. External stochastic baselines to beat (the gap to fill)

The current pipeline only compares its own four methods. To answer "beats **other**
stochastic methods" we add external UQ/SDE baselines that produce a path ensemble
scored on the *same* axes:

| baseline | family | cost | learns noise? | why include |
|----------|--------|------|---------------|-------------|
| **Deep Ensemble of Neural ODEs** | ensemble UQ | cheap (reuse `train`) | via ensemble spread | gold-standard UQ baseline; strongest cheap competitor |
| **MC-Dropout Neural ODE** | approx-Bayesian | cheap | via dropout spread | canonical cheap UQ; weak but standard |
| **Latent SDE** (Li et al. 2020, `torchsde`) | Neural SDE | heavy (new dep) | yes, explicitly | the canonical learned-SDE competitor |
| *(optional)* Bayesian Neural ODE (SGLD) | Bayesian | medium | posterior spread | stretch baseline if time allows |

Deep Ensemble + MC-Dropout give diffusion *implicitly* (ensemble spread), so they
score `path_std`/calibration but **cannot** report `sigma_rel` — that asymmetry is
itself a result: only the SDE family (ours, Latent SDE) recovers the true `g`.

## 4. Environments

| system | why | MPINODE edge expected |
|--------|-----|-----------------------|
| Lotka–Volterra | reference; has a Hamiltonian | strongest — conservation axis is live |
| Lorenz-63 | chaotic, long-horizon stress | long-horizon axis; conservation NaN (no `hamiltonian`) |
| FitzHugh–Nagumo | relaxation oscillator | OOS + long-horizon |

Noise model: `sde_true_noise="multiplicative"` (`g=σ|z|`, positivity-safe over
`t_train=30`), the benchmark default. `additive` only for short-horizon clean-σ demos.

## 5. Evaluation protocol

Reuse the existing three-axis + stochastic report (`evaluate_sde`), extended so
external baselines plug into the **same** scoring:

- Metrics: `oos_mse`, `long_mse`, `ham_drift` (MC-expected), `sigma_rel`,
  `sigma_mae`, `path_std`, over `sde_n_paths` (32) MC paths, comparing **ensemble
  means** (never one noisy sample vs the ODE).
- Seeds: 3 (report mean ± sd). Winner declared **per axis**, not by a single scalar.
- σ recovery needs a fine obs grid — use obs `dt ≤ 0.05` when `sigma_rel` matters
  (EM discretisation bias is ~+52% at dt=0.1; see `docs/sde_stochastic_math_verification.md`).

## 6. Codebase amendments to "fit this" (minimal, in `stochastic/`)

1. **`mpinode_sde/baselines.py`** — a `BaselineMethod` protocol
   (`predict_paths(ics, ts, n_paths) -> paths`, optional `sigma(states)`) + a
   registry, with a working **Deep Ensemble** reference implementation that reuses
   `train_sde`/`train`. *(Shipped in this scope as the proof the seam works.)*
2. **`metrics_from_paths(...)`** — factor the path→scalars scoring out of
   `evaluate_sde` so ours and every baseline are scored by identical code.
3. **`scripts/run_baseline_comparison.py`** — MPINODE-SDE vs registered baselines
   → comparison table + per-axis winner + verdict.
4. **MC-Dropout + Latent SDE** — registered stubs; Latent SDE gated behind an
   optional `torchsde` extra. *(Scoped, not built — see "build-out" below.)*

Nothing here touches `mpinode_core` or `deterministic/`; the DAG stays acyclic.

## 7. Compute budget — measured, then projected to Jetson Orin Nano

**Measured** (this dev machine, Apple Silicon, `torch.set_num_threads(1)`, CPU):

| method | ms/epoch | driver |
|--------|---------:|--------|
| NN (vanilla Neural SDE) | 730 | one drift eval + EM-NLL |
| MPINODE (physics + MIC×4) | 3620 | symmetric residual + segmented shooting |

Interpolating PINN≈1.8 s, MIC≈2.9 s → **~2.3 s/epoch averaged over the 4 methods**.

**Positive-mode mirror** (4 methods × 3 seeds × 3000 ep), single CPU thread on this
machine: ≈ 4×3000×2.3 = **7.7 h/seed → ~23 h for 3 seeds**.
**Reframed/reduced budget** (400 ep × 3 seeds): × (400/3000) → **~3 h total**.

### Jetson Orin Nano projection

Orin Nano 8GB: 6× Cortex-A78AE @ ~1.5 GHz + 1024-core Ampere GPU (~1.28 TFLOPS
FP32, 7–15 W). This workload is **tiny sequential-integration, latency-bound** (3000
fine SDE steps of width-128 4-layer MLPs) — the GPU is under-fed, so kernel-launch
latency caps the speedup and the CPU is competitive.

Projection factor vs this machine's single CPU thread (assumptions stated, **must be
calibrated** — see below):
- Jetson **CUDA** on the batched IC/MC dimension: ~1–1.5× faster than our 1-thread CPU.
- Jetson **6-core CPU**: per-core ~3× slower (Arm A78 vs M-series P-core), ~2–3 cores
  effective → roughly on par to ~2× slower.
- Sustained-run **thermal throttling** (15 W mode): add ~20–40 %.

Net practical estimate on Orin Nano (GPU, with throttle margin):

| run | this machine (1 CPU thr) | Orin Nano (projected) |
|-----|--------------------------:|----------------------:|
| 1× MPINODE seed, 3000 ep | ~3.0 h | **~2–4.5 h** |
| Positive mirror, 4 methods × 3 seeds | ~23 h | **~18–45 h (≈1–2 days)** |
| Reduced budget, 400 ep × 3 seeds | ~3 h | **~3–6 h (overnight)** |

**Recommendation:** run the **reduced/400-ep budget** on the Orin Nano (feasible
overnight); reserve the 3000-ep positive mode for a CUDA workstation. Before
committing a multi-day run, do a **20-epoch calibration** on the actual Jetson
(`--budget smoke` / `n_epochs=20`) and rescale these numbers — the CPU/GPU/throttle
factor is the one thing a paper estimate can't see. `# calibration knob, not a guess`

## 8. Build-out (if you want the full comparison, not just the seam)

Implementing MC-Dropout + Latent SDE + running the full 3-system × N-baseline ×
3-seed grid is a multi-day effort. It parallelizes cleanly (independent baselines
in worktrees, independent seeds) — a good fit for a `Workflow` (ultracode) run if
you want it fanned out. Say the word and I'll author that workflow.

---

*Status: scoped. Deep-Ensemble seam shipped alongside this doc; remaining baselines
scoped-not-built.*
