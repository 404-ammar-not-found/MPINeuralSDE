# PREREGISTRATION — MPINeuralSDE

**Append-only.** Amendments go at the bottom with a date and a justification.
Nothing above an amendment line is ever edited. Any comparison run whose
configuration is not covered by a block below is exploratory and must be
labelled as such in `RESULTS_LEDGER.md`.

---

## Block 1 — 2026-07-25 (initial registration)

Registered *before* the first MPINeuralSDE comparison run. Prior runs in
`runs/poster`, `runs/poster1k`, `runs/extra` (see `RESULTS_2026-07-25.md`)
predate this document and are **exploratory**: they may motivate hypotheses,
they may not be reported as confirmatory evidence.

### 1.1 The claim under test

> Under a genuinely stochastic data-generating process, a Neural SDE trained
> with **both** a physics anchor and a multiple-initial-condition (MIC)
> multiple-shooting curriculum recovers the drift **and** the diffusion better
> than the same model with either ingredient alone, and better than
> data-driven stochastic baselines.

The *closure* sub-claim, inherited from the deterministic predecessor: MIC
supplies state-space support that the physics anchor needs; the physics anchor
pins what MIC leaves loose. This is supported **only** if the physics-only and
MIC-only cells are each worse than the combined cell by more than the seed CI.
An additive (non-synergistic) interaction is a legitimate finding and will be
reported as such.

### 1.2 Metric set

Every metric is computed from Monte-Carlo path **ensembles** — model and
reference — of shape `(P, T, B, d)`. `P = 256` paths for reporting (32 is the
development default and is not sufficient for a confirmatory number).

| # | Axis | Metric | Primary? | Direction |
|---|---|---|---|---|
| M1 | Distributional accuracy, OOS ICs | **Energy distance** (unbiased U-statistic) model vs reference ensemble, `t ≤ t_train` | **primary** | ↓ |
| M2 | Distributional accuracy, long horizon | Energy distance at `t = 30` (≈6 LV cycles) | **primary** | ↓ |
| M3 | Distributional accuracy, cross-family check | Sliced-W2 and RBF-MMD (median-heuristic bandwidth) on the same ensembles | secondary | ↓ |
| M4 | Physical consistency | **Deviation from the exact `E[H](t)` law** for the noise model in use (see §1.6) | **primary** | ↓ |
| M5 | Physical consistency, sharp rig | Pathwise `H` conservation error on the conservative-noise testbed | **primary** | ↓ |
| M6 | Calibration | CRPS; PIT/rank-histogram uniformity statistic; empirical coverage of nominal 50% and 90% central bands | **primary** | CRPS ↓; coverage → nominal |
| M7 | Noise recovery | `|log(ĝ/g_true)|` (symmetric in over/under-estimation), reported **with** the legacy `sigma_rel` and its stated defect | **primary** | ↓ |
| M8 | Variance-collapse diagnostic | `E‖g_θ‖` trace over training; final `E‖g_θ‖ / E‖g_true‖` | **primary (gate)** | must not → 0 |
| M9 | Efficiency | trainable parameter count; wall-clock s/epoch on the reporting device | secondary | — |

**M7 rationale, recorded before any run** (required by rule 6, "no silent metric
substitution"): the legacy `sigma_rel = E[Σ|ĝ−g|/Σ|g|]` saturates at exactly
`1.0` as `ĝ → 0` while being unbounded above for overshoot. It therefore ranks a
dead diffusion head above any honest over-estimate. This is provable *a priori*
from the definition and does not depend on any result. Both are reported; M7 is
the one used for adjudication.

**M8 is a gate, not a score.** A configuration whose diffusion head has
collapsed (`E‖g_θ‖ / E‖g_true‖ < 0.1`) is reported as *degenerate* and is not
eligible to win any distributional axis, regardless of its M1–M3 values.

### 1.3 Success criteria for a claim of "(A) it works"

All of the following, on held-out ICs, over ≥5 seeds:

1. MPINeuralSDE is best among **data-driven** methods on M1, M2, and M4, with
   the gap exceeding **both** the seed bootstrap 95% CI **and** the MC standard
   error of the metric.
2. M6 calibration: coverage within binomial CI of nominal at both 50% and 90%;
   rank histogram not rejected at α = 0.05.
3. M7 noise recovery non-degenerate and better than every data-driven baseline.
4. M8 gate passed.
5. M9 comparable — within 2× of the cheapest baseline on parameters, within 5×
   on wall-clock.
6. Every §7-audit attack in `RESEARCH_BRIEF` answered (tracked in `FINDINGS.md`).

A gap smaller than the seed spread is **null** and will be reported as null.

### 1.4 Baseline set (all required for the headline table)

| Baseline | Role |
|---|---|
| `NN` — plain Neural SDE | within-family ablation |
| `PINN` — physics anchor only | within-family ablation |
| `MIC` — shooting only | within-family ablation |
| `MPINODE-SDE` — both | **the proposed method** |
| Latent SDE (Li et al. 2020) | canonical learned-SDE competitor |
| Deep Ensemble of Neural ODEs | strongest cheap UQ baseline |
| MC-Dropout Neural ODE | standard weak UQ baseline |
| MPINeuralODE (deterministic) | does the deterministic model beat us on stochastic data? |
| Structured/UDE-SDE (known drift, free diffusion) | **ceiling, not a competitor** |
| SDE-GAN | *optional*; included only if it can be given equal tuning budget |

Every baseline receives the same epochs, the same hidden width where
architecturally meaningful, the same learning-rate search, and the same device.
Deviations are recorded in the ledger as a fairness caveat.

### 1.5 Ablation grid

```
physics ∈ {none, drift, martingale/generator}      (3)
MIC     ∈ {off, on}                                 (2)
loss    ∈ {em_nll, <best kernel/OT alternative>}    (2)
```
= 12 cells × 5 seeds = 60 confirmatory runs. `physics = generator` is included
because the existing drift-only residual places **no** constraint on `g_θ`; the
grid is designed so that this is testable rather than assumed.

The `loss` third level is left as a named placeholder to be fixed by an
amendment **before** the confirmatory runs, chosen on the validation split only.

### 1.6 Data-generating process and the `E[H]` law

Reference testbeds, in order of evidential weight:

1. **OU / double-well Langevin** — closed-form transition density and
   stationary measure. The correctness rig: any estimator that fails here is
   disqualified before it reaches Lotka–Volterra.
2. **Lotka–Volterra, multiplicative noise** `g = σ|z|`, σ = 0.05 — the headline
   testbed. Positivity-safe over `t_train = 30`.
3. **Lotka–Volterra, conservative (tangent) noise** — the sharp physical-
   consistency rig where `H` is conserved pathwise.

M4's target law is the exact Itô result for the noise model in use. For
LV with diagonal multiplicative noise `g = diag(σ₁x, σ₂y)`:

```
dE[H]/dt = ½(γσ₁² + ασ₂²)   ⇒   E[H(t)] = H(0) + ½(γσ₁² + ασ₂²)·t
```

**This law is registered as a hypothesis to be verified numerically, not as
established fact.** It is an Itô statement; the repo's default solver is Heun,
which reads noise in the Stratonovich sense. The verification must resolve that
discrepancy before M4 is used for adjudication. If the law does not hold as
stated, the corrected law is entered here by amendment and M4 is recomputed
against it.

### 1.7 Splits and hygiene

- **Training ICs**: resampled every epoch from the MIC mixed distribution.
- **Validation ICs**: a fixed seeded draw, used for *all* model selection —
  checkpoint choice, λ values, learning rate, early stopping.
- **Test ICs** (`test_ic_oos`): touched **once** per configuration, at the end.
- Any hyperparameter inherited from the deterministic predecessor
  (`physics_weight = 10`, `lr = 3e-3`) is **not** thereby validated for the
  stochastic setting; a log-likelihood and an MSE do not share units, so these
  are re-selected on the validation split and the resulting effective weights
  are reported.
- **Known overlap to declare**: validation ICs are drawn uniformly from
  `[0.1, 10]²`, which *contains* four of the six `test_ic_oos` points as a
  region (not as points). The two remaining OOS points, `(10,10)` and
  `(15,20)`, lie outside. This is a distributional overlap, not point
  contamination, and is declared here rather than discovered at review.

### 1.8 Seeds and uncertainty

- **5 seeds minimum** for any reported comparison. Seeds `0..4`, fixed.
- Report **mean ± bootstrap 95% CI** over seeds.
- Report the **MC standard error** from the path ensemble alongside, for every
  distributional metric. A difference below MC error is null.
- No run is deleted from the ledger. Losing configurations are reported.

### 1.9 Compute protocol

Development and smoke-testing happen on CPU/MPS. **All confirmatory runs are
executed on CUDA by the user**; this session produces no confirmatory numbers.
Any number appearing in a report must carry a run directory, a git SHA, a seed,
and a config.

---

## Amendments

### Amendment 1 — 2026-07-25 · the M4 target law is solver-dependent

**Justification.** §1.6 registered `dE[H]/dt = ½(γσ₁² + ασ₂²)` as a hypothesis
to be verified before use. It has now been verified — and the verification
found the registered form is only half the story.

Symbolically (SymPy, exact in α, β, γ, δ, σ₁, σ₂): `∇H·f = 0` exactly,
`∇²H = diag(γ/x², α/y²)` exactly, and `½tr(ggᵀ∇²H) = ½(γσ₁² + ασ₂²)` exactly.
**The Itô law is proven.**

But `cfg.sde_solver` defaults to `heun`, which integrates in the **Stratonovich**
sense. The Stratonovich→Itô correction `c = (½σ₁²x, ½σ₂²y)` contributes
`∇H·c`, whose `−γ` and `−α` terms cancel the Itô constant identically, leaving

```
Stratonovich:  dE[H]/dt = ½(σ₁²·δ·E[x] + σ₂²·β·E[y])      — state-dependent
Itô:           dE[H]/dt = ½(γσ₁² + ασ₂²)                   — constant
```

Measured through the repo's own `integrate_sde` (σ = (0.15, 0.30), IC (1,1),
T = 1, 8000 antithetic paths, float64, MC SE 0.0043):

| solver | measured ΔH(1) | vs Itô law 0.10125 | vs Strat law 0.04062 |
|---|---|---|---|
| `euler` (Itô) | 0.10179–0.10249 | **+0.12 to +0.29 SE** ✓ | +14 SE ✗ |
| `heun` (Strat, **default**) | 0.04155–0.04181 | −13.7 SE ✗ | **+0.27 SE** ✓ |

**Registered change.** M4 is scored against the law matching the solver that
produced the run, and the run's `sde_solver` is recorded beside the M4 value.
Scoring a Heun run against the Itô law is a 2.4× error at sub-period horizons.

**Scope limit, recorded so it is not overstated.** Over a complete LV orbit
`⟨x⟩ = γ/δ` and `⟨y⟩ = α/β` exactly, so the Stratonovich rate *time-averages*
to the Itô constant: the measured ratio is 0.865 at T=2, 0.899 at T=5, 0.9973
at T≥10, and 0.943 at the shipped `ham_drift` settings (IC (0.1,0.1),
t_eval=30). **The already-published `ham_drift` numbers are therefore off by
≤6%, not by 2.4×.** The large discrepancy is a sub-period transient. This
amendment corrects the metric definition; it does not overturn prior runs.

### Amendment 2 — 2026-07-25 · M5 requires a rank-1 Brownian driver

**Justification.** M5 (pathwise `H` conservation on the conservative-noise rig)
was registered without specifying the noise structure. Verification found this
is not a free choice: `integrate_sde` multiplies `g` elementwise by
**independent** per-component increments, and for d = 2 the tangent space of an
`H` level set is 1-dimensional, so a diagonal-independent diffusion can never
be tangent — a column `(g₁, 0)` is tangent only if `g₁ ∂ₓH = 0`.

M5 therefore requires a **common (rank-1) Brownian driver**, supplied via
`integrate_sde`'s existing `noise=` argument (`testbeds.common_brownian`), and
the solver must be `heun`: with a shared driver, max|H − H₀| is 1.6e-3 under
Heun versus 1.84 under Euler (≈1150× worse), and Euler's failure is
quantitatively the Itô term (measured E[H] growth 1.1303 ± 0.0080 against a
predicted 1.1260, i.e. 0.5 SE). Independent per-component noise gives
0.57–2.35 and is not a conservation rig at all.

### Amendment 3 — 2026-07-25 · the long-horizon axis (M2) was never a long horizon

**Justification.** `Config.t_train = t_eval = 30.0`, and
`run_full_experiment_grid.py:257` forces `"t_eval": spec.t_train`. `oos_mse`
and `long_mse` therefore integrate the **identical** time grid. Verified on
committed artefacts: **47 of 74** metric blocks in `runs/` have
`oos_mse == long_mse` bit-identically; the 27 that differ are stochastic blocks
differing only by Monte-Carlo seed, and that MC noise is 19–39% of the entire
claimed between-method spread.

**Registered change.** M2 is evaluated at `t_eval = 2 × t_train` so that it
measures extrapolation beyond the training window. Any M2 value reported with
`t_eval == t_train` is void. This applies to the deterministic pipeline's
long-horizon axis as well, which shares the defect.

### Amendment 4 — 2026-07-25 · every σ number ships with its state distribution

**Justification.** M7 was registered without specifying the states at which
`g_θ` and `g_true` are compared. Verification shows that is not a detail: the
oracle EM σ multiplier at obs dt = 0.1 ranges from **1.057 ± 0.004** near the
LV interior equilibrium to **42.17 ± 5.24** on the MIC mixed training sampler —
a 40× spread on one protocol, varying only the IC set. A further ~2× depends on
the estimand (a global scalar multiplier on `g_true` gives 6.29 where fitting
the actual `DiffusionHead` gives 3.01 on the same data).

This also resolves a 4× disagreement between four independent measurements of
"the" EM σ bias: all four were correct for their own protocol. The σ-vs-σ²
hypothesis, L1 on the diffusion head, the fine-grid solver and float32-vs-64
were each ruled out by measurement as explanations.

**Registered change.** Any reported σ quantity — M7, the legacy `sigma_rel`, or
a bias factor — must be accompanied by (i) the IC set, (ii) the horizon, (iii)
the readout state set, and (iv) the function class of `g_θ`. A σ number without
these is not interpretable and will not be reported.

**Registered reference values**, at the settings `evaluate_sde` actually uses
(64 states from the 32-path MC-mean over the 6 `test_ic_oos`, T = 30, σ = 0.05
multiplicative), for a zero-drift-error `DiffusionHead` trained by `em_nll`:

| obs dt | oracle multiplier `mean(g)/mean(g_true)` |
|---|---|
| 0.1 | **2.92 ± 0.22** (sd 0.46 from the 64-point draw itself) |
| 0.05 | ~1.49 |
| 0.025 | **~1.26** — the floor is *not* 1.0 on this distribution |

The dt-sweep is scored against these, not against 1.0. A method is credited
with recovering σ when it reaches the oracle **for its own settings**, and the
oracle is reported beside it.
