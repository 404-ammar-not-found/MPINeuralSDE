# FINDINGS

Status as of 2026-07-25, after wave 1 + wave 2 (in progress). Base SHA `c65b71c`.

**Read this first: no confirmatory result is claimed here.** Per the operating
constraint for this work, this machine runs smoke tests and numerical
verification only; every training comparison is executed by the user on CUDA.
What follows is therefore *methodological*: derivations verified numerically,
defects demonstrated with numbers, and code that is ready to run. Where a
number appears, it comes from a test or script in this repo that reproduces it.

Deliverable-path mapping: the brief names `src/mpinsde/`; the work landed in
the repo's existing `stochastic/mpinode_sde/` (which already shipped a working
Neural SDE pipeline). `tests/` → `stochastic/tests/`. `runs/` unchanged.

---

## 1. The headline claim, as stated, is not recoverable

> "MPINeuralSDE recovers drift and diffusion better than baselines, on
> out-of-sample ICs, long horizons, conserved quantities, and noise recovery."

Four of the five axes it is scored on were invalid, and the fifth measured
nothing. This is not a judgement about the method — it is a property of the
evaluation, provable before any model is trained.

| Axis | Defect | Status |
|---|---|---|
| Noise recovery (`sigma_rel`) | Saturates at exactly 1.0 as `g→0`, unbounded above for overshoot ⇒ ranks a dead head above any honest over-estimate | **fixed** — `g_log_ratio` + `g_ratio` gate |
| Long horizon (`long_mse`) | `t_train == t_eval == 30`; **47 of 74** committed metric blocks have `oos_mse == long_mse` bit-identically | **fixed** — prereg Amendment 3 |
| Conservation (`ham_drift`) | Measures deviation from a *constant*, but under noise the truth itself drifts ⇒ a frozen model wins | **fixed** — exact law, Amendment 1 |
| Distributional accuracy (`oos_mse`) | Mean-path MSE is blind to spread: `g = 0` with a perfect drift scores perfectly | **fixed** — energy distance, W2, MMD, CRPS, coverage, ranks |
| Model selection | Checkpoint chosen by pathwise MSE vs the **deterministic** ODE ⇒ strictly minimised at `g ≡ 0` | **fixed** — held-out EM-NLL |

### 1.1 The single defect that corrupted the artefacts

Everything else is reporting; this one poisoned the saved checkpoints.

`train_sde` selected `best.pth` by pathwise MSE of a stochastic rollout against
the noise-free ODE. For a model path `z` with `E[z] = z*`,
`E[(z − z*)²] = bias² + Var(z)`, and the model controls `Var(z)` only through
`g_θ`. The criterion is therefore strictly decreasing as `g → 0` regardless of
drift quality. Measured on a true-drift model, held out
(`tests/test_selection_criterion.py`):

| `g` multiplier | 0.01 (dead) | 1.0 (truth) | 2.0 |
|---|---|---|---|
| retired MSE-vs-ODE | **0.000007** ← winner | 0.065393 | 0.254134 |
| held-out EM-NLL | 13412.7 | −1.4000 | **−1.7216** ← winner |

A ~10⁴ inversion. The red-team audit found the consequence in the run
artefacts: the published `NN` checkpoints were selected at **epoch 14, 16, 16
out of 1000**. The reported "dead diffusion head" was not a learning failure —
it was an epoch-16 checkpoint chosen by a rule that punishes diffusion.
**Any σ conclusion drawn from runs predating commit `0e20faf` is void.**

### 1.2 The physics residual never touched the diffusion

The shipped `physics_residual` is a drift MSE. Its value is **bit-identical to
all digits** for every diffusion multiplier (spread exactly `0.000e+00`), and
`d(physics_residual)/d(diffusion params)` **does not exist in the autograd
graph** (`allow_unused=True` returns `None`). A "physics-informed" Neural SDE
was imposing no physics whatsoever on its noise. This is the mechanism behind
the observed σ pathologies, and it is now fixed by an anchor whose generator
term `½Σ gᵢ² ∂ᵢᵢφ` carries `g` (§2.2).

### 1.3 The continuity penalty is a variance-collapse term

Multiple shooting ties each segment endpoint to the observed boundary state.
For `X` the model endpoint and `Y` the observation under **independent** noise,
`E‖X−Y‖² = ‖μ_X − μ_Y‖² + tr Σ_X + tr Σ_Y`; with `g_θ = c·g_true` the
derivative is `2cV ≥ 0`, so the minimiser is `c = 0` and the true model is not
even a stationary point. The repo implements the independent-noise case
(`_ROLE_DATA = 2` vs `_ROLE_NOISE = 3`). Measured on OU (σ = 0.3):

| `c` | pointwise (incumbent) | CRN | energy |
|---|---|---|---|
| 0.0 | **0.057126** ← argmin | 0.057126 | 0.566838 |
| 1.0 (truth) | 0.115426 | **0.000000** ← argmin | **0.401716** ← argmin |
| 2.0 | 0.288632 | 0.057126 | 0.475527 |

Consequence to propagate: **any σ number from `MIC` or `MPINODE` is
downward-biased by construction**, while `NN` and `PINN` have no MIC term — so
the cross-method σ comparison was confounded independently of the metric bug.

---

## 2. What is established (verified here, reproducible)

### 2.1 The `E[H]` law — and it is solver-dependent

SymPy-exact in α, β, γ, δ, σ₁, σ₂: `∇H·f = 0`, `∇²H = diag(γ/x², α/y²)`, and
`½tr(ggᵀ∇²H) = ½(γσ₁² + ασ₂²)`. **The brief's Itô law is proven.** But the
default solver is Heun, which integrates Stratonovich, where the correct law is
*state-dependent*: `dE[H]/dt = ½(σ₁²δE[x] + σ₂²βE[y])`. Measured through the
repo's own integrator (MC SE 0.0043): Heun gives 0.04155 against the Itô law's
0.10125 (**−13.7 SE**, rejected) and the Stratonovich law's 0.04062
(**+0.27 SE**, accepted).

**Scope limit, so this is not overstated:** over a full LV orbit
`⟨x⟩ = γ/δ`, `⟨y⟩ = α/β` exactly, so the Stratonovich rate time-averages to
the Itô constant — ratio 0.9973 at T ≥ 10, and 0.943 at the shipped `ham_drift`
settings. **Already-published `ham_drift` numbers are off by ≤6%, not 2.4×.**
The large discrepancy is a sub-period transient.

Correction to the repo: `integrate.py`'s claim that the Itô correction is
"negligible for the diffusions used here" is **false for O(σ²) functionals**.
It is negligible for the *state* (0.08% of the drift at σ = 0.05), but `E[H]`
*is itself* O(σ²), so the correction is a same-order term — −56% of the rate.

### 2.2 A physics anchor that identifies the diffusion, unbiased in dt

The Dynkin/martingale residual (`anchors.py`) supplies what the drift residual
cannot. Minimising over a diffusion multiplier:

| | obs dt = 0.1 | obs dt = 0.025 |
|---|---|---|
| **martingale-H** | c* = **0.940** | c* = **0.940** |
| `em_nll_loss` | c* = 2.420 | c* = 1.040 |

It is **flat in observation dt** where the EM pseudo-likelihood is not, because
`L H` is state-independent under multiplicative noise, so the quadrature is
exact. Three non-obvious design results, each pinned by a test:

- **Square-of-a-mean, not mean-of-squares** — the latter has an `O(dt)` floor
  that penalises the *correct* model.
- **Trapezoid, not left-rectangle** quadrature: accumulated `O(dt²)` vs `O(dt)`.
  At dt = 0.1 the left-rectangle bias is **22% of LV's entire σ² signal**.
- **One observable cannot identify `g`**: every `(c_x, c_y)` on
  `γc_x² + αc_y² = const` gives bit-identical residuals (differing by 3.5e-18).
  The observable *set* is required, with **inverse-variance weights** —
  unweighted, `x²` dominates and the loss prefers a wrong `g` (2.7e-5) over the
  truth (8.5e-5).

**Hard prerequisite:** Euler-Maruyama injects H at 8.95e-2 per unit time at the
repo's default `sde_dt = 0.01` — **16× the real 5.625e-3 signal** — and makes
the anchor report `c = 2.06`. Heun is five orders below. Anyone running this
anchor on Euler data gets a confident wrong answer.

**Falls out for free:** `σ̂² = 2⟨dH/dt⟩/(α+γ)` — a quadrature-free, dt-unbiased
σ estimator that does not require obs dt ≤ 0.05.

### 2.3 Solver orders, measured rather than assumed

GBM, exact solution reconstructed from the *same* increments:

| solver | strong | weak (φ=z) | weak (φ=z²) |
|---|---|---|---|
| `euler` | 0.5406 ± 0.0036 (0.497 driftless) | 0.9993 ± 0.0346 | 0.9846 ± 0.0304 |
| `heun` | **1.0015 ± 0.0016** | 1.0024 ± 0.0016 | 1.0063 ± 0.0021 |

Heun's advertised "order 2" is the **deterministic** order, recovered only as
`g → 0`. With noise on it is strong 1, weak 1. The default is still the right
choice (2× Euler's strong order, 4–29× smaller error at matched step), but the
docstring overstates it. Also: for Heun `E|e| ≈ |E[e]|`, so its error is a
systematic *bias* — more MC paths will not remove it, only a smaller step will.

### 2.4 The mechanism for "the diffusion never trains" is the loss

Gradient SNR, split by head:

| `sde_loss` | drift | diffusion | ratio |
|---|---|---|---|
| `em_nll` | 120 ± 36 | **89 ± 14** | 1.3× |
| `mse` | 338 ± 82 | **0.27 ± 0.09** | **~1250×** |

Under pathwise MSE the diffusion head's mean gradient is 8.1e-4 against
per-coordinate noise 4.5e-4 — it is not training, and the cause is the
objective, not the architecture. `em_nll` reaches `g` through `var = g²dt`;
MSE reaches it only through `g dW`, where the residual is dominated by target
noise independent of the model's own increments. **No σ conclusion may be drawn
from an `sde_loss="mse"` run.**

Antithetic variates give ×10.9–17.3 raw SNR improvement at σ = 0.05 — but
**×0.92 (i.e. none)** for MPINODE under MSE, where physics-collocation
resampling dominates the variance.

### 2.5 Drift-free σ initialisation

Plain realised quadratic variation *is* the EM estimator at `δf = −f`, so it
inherits the whole drift magnitude (+927% at dt = 0.2). **Second differences**
annihilate the locally-linear drift and reach oracle order:

| dt | 0.2 | 0.1 | 0.05 | 0.025 |
|---|---|---|---|---|
| plain QV | +927% | +634% | +425% | +278% |
| 2nd difference | +243% | +55.9% | +9.0% | +1.1% |
| oracle (true drift) | +233% | +49.3% | +7.3% | +0.8% |

### 2.6 Corrections to the repo's own committed facts

- The dt-bias constants **reproduce** (+233/+49.3/+7.3/+0.8 vs the committed
  +250/+52/+8/+1) — but they are **orbit-dependent**, not universal (§4.1).
- The dt exponent is **3.000**, not the committed 2.9.
- The leakage identity `E[ĝ²] = g² + δf²Δt + CΔt` is exact for any process and
  any dt, with the `δf²` coefficient exactly 1 — but the committed form **drops
  a real linear term** `−δf·(L¹f)·dt²`, which makes it look 39% wrong at
  `δf/f = 5%`, i.e. **worst exactly where a good model lives**.
- New: coarse dt degrades **drift** identification too (8.4× at dt = 0.2),
  because the inflated `σ̂` flattens the drift direction. The textbook "drift
  needs span, not rate" is false for the EM pseudo-likelihood at coarse dt.

---

## 3. Routes closed with evidence

**Fokker–Planck density-level anchor — BLOCKED.** The residual is a pointwise
identity in the transition density, needing `p`, `∇p`, `∇²p`, `∂ₜp`; this
pipeline observes samples, never `p`. Every closure is at least as hard as the
original problem: KDE at `n_paths = 32` cannot support a second derivative;
a score network *is* nonparametric estimation of the very transition law
`(f_θ, g_θ)` parametrises; a learnable `p_φ` makes the residual a
self-consistency condition between two free objects, satisfied degenerately by
`g_θ → 0`. **Useful reduction:** the martingale anchor is exactly the *weak
form* of Fokker–Planck — integration by parts moves the derivatives off the
unknown `p` onto the known `φ`. That is why (ii) works and (iii) does not.

**Gibbs / stationary-measure matching — INAPPLICABLE to LV.** With
multiplicative noise `L H = σ²(α+γ)/2 > 0` is a strictly positive constant, so
`E[H]` grows linearly forever: noisy LV is transient and **has no invariant
probability measure**. Verified exact on OU (residual < 1e-24 at truth), so the
code is correct — the testbed is wrong for it.

**Diffusion bridge / pinned shooting — BLOCKED.** Doob's h-transform needs
`∇ log p(T,y|t,x)` for the *learned* SDE — no closed form for a tanh-MLP drift
with softplus diffusion, and it changes every gradient step. Substitutes:
guided proposals need a per-segment per-epoch linearisation plus an intractable
path-integral Radon–Nikodym correction; score-matching bridges need a second
network solving a problem of equal difficulty; the small-Δ Gaussian degenerates
into `em_nll_loss`, which is already `L_data`.

**Pathwise MSE without common random numbers — DEAD by construction** (§1.3).

**`torchsde` for the Latent SDE — rejected on evidence, not built anyway.**
It installs cleanly (0.2.6) and works on CUDA, but its `BrownianInterval`
constructs `torch.Generator(device)`, unsupported on MPS, and would break the
CPU-generator-then-move convention that makes the batched-MC fold bit-identical.
Built on the repo's own integrator instead, with a KL path term verified
against the Girsanov closed form.

---

## 4. Open gaps — what is NOT established

### 4.1 RESOLVED: "the EM σ bias" is not a constant — it is a functional of the state distribution

Four routes measured the same quantity and got answers 4× apart. Adjudicated
independently (`docs/wave2_sigma_adjudication.md`): **every one was correct for
its own protocol.** The σ-vs-σ² hypothesis was ruled out by reading both
implementations — both quote σ. So were L1 on the head (3.014 with, 3.014
without, identical to 3 dp), the fine-grid solver (~5%), and float32/64 (<1.5%).

The oracle EM σ multiplier at obs dt = 0.1, measured on one protocol, varying
only the initial-condition set (T=30, σ=0.05, cluster SEs):

| IC set | dt=0.2 | **dt=0.1** | dt=0.05 | dt=0.025 |
|---|---|---|---|---|
| (3, 1.5) near equilibrium | 1.387±0.020 | **1.057±0.004** | 1.006±0.002 | 1.000±0.001 |
| (5, 2) — *the repo's committed constant* | 3.452±0.078 | **1.523±0.019** | 1.077±0.004 | 1.009±0.001 |
| (1, 1) | 6.952±0.137 | **2.506±0.038** | 1.277±0.008 | 1.039±0.002 |
| 32 × U[0.1,10]² (the training support) | 23.94±1.75 | **6.292±0.363** | 2.207±0.096 | 1.203±0.020 |
| `test_ic_oos` (what is reported) | 391±37 | **37.55±2.76** | 8.431±0.519 | 2.731±0.137 |
| the MIC mixed training sampler | 717±152 | **42.17±5.24** | 8.475±0.773 | 2.650±0.185 |

**A 40× spread, far outside every error bar.** The committed "+52% at dt=0.1"
is one orbit, not a property of the estimator. A second, opposing ~2× factor is
the *estimand*: a global scalar multiplier on `g_true` gives 6.29 on the same
data where fitting the actual `DiffusionHead` gives 3.01.

**At the settings `evaluate_sde` actually uses** (64 states drawn from the
32-path MC-mean over the 6 `test_ic_oos`, obs dt = 0.1) the oracle multiplier
is **m ≈ 2.8, range 2.5–3.3** — not ~1.4. So:

- On the readout the red team stated its claim in, `mean(g_pred)/mean(g_true)`:
  oracle 2.92 ± 0.22 vs MPINODE 2.83, **ratio 1.03**. Its inference stands.
- On the metric actually stored in `metrics.json`: MPINODE's `sigma_rel` is
  5.170/3.570/3.141 against an oracle 1.40–1.60 — **2–3× worse**. MPINODE
  matches the oracle in the *level* of `g` but not its *shape*; the excess
  comes from states where the mean path reaches `|z| ~ 2e-6`, so `g_true → 0`
  and any floored `g_pred` gives unbounded relative error.

**The deeper point, which weakens the framing whichever agent you back:** "the
estimator's optimum" is not a scalar. It is a function of (estimator) ×
(IC distribution) × (function class of `g_θ`) × (readout state set), and across
those choices it takes the values 41.5 / 4.83 / 3.9 / 2.5–3.3. Quoting any one
of them as *the* bias factor is the same under-specification the red team
correctly accused the repo of. **Every σ number must ship with its state
distribution.** This is registered as Amendment 4.

Two corrections this forces on `RESULTS_2026-07-25.md:175-183`: "removing the
1.52 factor leaves ~1.9×" is wrong — the factor is ~2.8 and removing it leaves
~1.0; and "at dt=0.025 the bias falls to ~1.01" is wrong — the floor on the
benchmark distribution is **~1.26**, so the planned `solver_dt` axis must be
judged against 1.26, not 1.0.

Still untested: whether a *drift-trained* MPINODE lands at 2.8 for the claimed
reason. The leakage identity says `δf ≠ 0` should push it **above** 2.8, and
2.83 leaves no room — so the mechanism is not yet confirmed.

### 4.2 No confirmatory comparison exists

Zero runs at the pre-registered 5 seeds. The ablation grid is unpopulated and
the closure claim (physics-only and MIC-only each worse than combined) is
**untested**. The prior poster runs are recorded as exploratory and cannot
substitute — they predate every fix above.

### 4.3 Known-weak points in what was built

- The martingale anchor supplies only `n_obs` (=5) scalar moment conditions per
  batch against EM-NLL's `(T−1)·B·d`. With one trainable scalar it recovers σ
  to −3.5%/+6.3%; with a full `DiffusionHead` MLP it only halves the pointwise
  error. **Five moment conditions cannot pin a function.** Recommended as a
  bias-correcting regulariser *on top of* EM-NLL, not a replacement.
- Sliced/1-D W2 is consistent but **biased upward** (`W2² ≈ 6/P`); no cheap
  unbiased estimator exists. Documented, not hidden.
- The `Structured`/UDE-SDE oracle is still absent from `METHODS_SDE`, so the
  ceiling is unmeasured in the stochastic pipeline.
- Everything is LV + multiplicative noise. Lorenz-63 and FHN get only the
  generic square-observable path, untested numerically.
- No CUDA execution anywhere — cpu/mps only, by constraint.

### 4.4 §7 audit attacks: current status

| Attack | Status |
|---|---|
| Variance collapse | **Answered** — proven, fixed, gated (`g_ratio`), diagnosed (SNR by head) |
| CRN leakage | **Answered** — repo uses independent noise; CRN implemented and flagged synthetic-only |
| Metric gaming | **Answered** — cross-family metrics added, each with MC stderr |
| Solver artefacts | **Answered** — orders measured; Euler shown to destroy the anchor |
| Oracle confusion | **Open** — no stochastic oracle implemented yet |
| Baseline sandbagging | **Partly** — Latent SDE + MC-Dropout built and budget-matched; DeepEnsemble still predicts with dopri5 while the SDE pays a fixed-step floor, and returns 5 member paths where the SDE returns 32 |
| Seed cherry-picking | **Open** — needs the 5-seed runs |
| Test-set contamination | **Answered** — `test_ic_oos` used only at evaluation; validation-region overlap declared in prereg §1.7 |
| Circularity | **Open** — `f_phys` is the exact generating law in every cell run so far; misspecified/absent variants not yet run |
| Effect size | **Open** — needs confirmatory runs |
| Degenerate testbed | **Partly** — additive noise diverges on OOS corners (known); 11/16 ensemble paths from IC (15,20) blow up even for a perfect-drift model, and `evaluate_sde` returns NaN unwarned |

---

## 5. The claim the evidence currently supports

Not (A). Stated precisely, as outcome **(B)**:

> The deterministic MPINeuralODE recipe does not transfer to the stochastic
> setting as written, and the reason is identifiable component-by-component:
> **every term that was supposed to constrain the diffusion is either flat in
> it (the drift-only physics residual, provably, to bit-identity) or actively
> minimised by its collapse (the pointwise continuity penalty, the MSE-vs-ODE
> selection rule, and four of the five reported metrics).** The observed
> "diffusion recovery failure" was therefore a property of the objective and
> the evaluation, not of the model class.
>
> The smallest modification the evidence supports is not a new method: it is
> (i) select checkpoints on held-out transition likelihood, (ii) replace the
> pointwise continuity penalty with a distributional or CRN one, (iii) add a
> generator/martingale term so the physics anchor sees `g` at all, and
> (iv) score the whole law with a collapse gate. All four are implemented and
> unit-tested; none has yet been run at the pre-registered seed count.

Whether MPINeuralSDE then *beats* its baselines is **open** and is exactly what
the GPU runs are for. The honest prior, from the exploratory poster runs, is
that it did not — but those runs were scored by broken metrics on checkpoints
chosen by a rule that punishes diffusion, so they are not evidence either way.
