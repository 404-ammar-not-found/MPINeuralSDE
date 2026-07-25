# Wave-1 route E — red team report

Adversarial audit of the Neural-SDE claim: *"recovers drift and the true noise
level, and physics + MIC beats baselines on OOS ICs, long horizons, conserved
quantities, and noise recovery."*

Read: `stochastic/mpinode_sde/{training,evaluation,losses,integrate,fields,systems}.py`,
`core/mpinode_core/config.py`, `RESULTS_2026-07-25.md`, `baselines.py`,
`scripts/run_baseline_comparison.py`, `experiments/lotka_volterra/run_full_experiment_grid.py`,
plus the 19 completed runs in `runs/poster1k/`.

All numbers below were produced by running the repo's own code. Scripts are in
the session scratchpad, not committed.

---

## Verdict summary

| # | Finding | Checklist item | Verdict |
|---|---|---|---|
| S1 | `oos_mse` is at or below chance for every method | 3 | **BROKEN** |
| S2 | Checkpoint selection is minimised by `g→0`, and is saturated | 1 | **BROKEN** |
| S3 | `long_mse` is not a long horizon — `t_eval == t_train` | 3, 8 | **BROKEN** |
| S4 | `ham_drift` is minimised by a constant function | 1, 3 | **BROKEN** |
| S5 | `sigma_rel` scores `2×σ` and `σ≈0` identically | 1, 3 | **BROKEN** |
| S6 | The σ-overshoot mechanism is confounded; bias constants ~4× off | 4, 8 | **BROKEN** |
| S7 | No common random numbers; `L_cont` penalises diffusion | 1, 2 | **BROKEN** |
| S8 | Silent NaN + solver-mismatch floor on the OOS corner IC | 6, 8 | **BROKEN** |
| S9 | 5 of 6 "out-of-sample" ICs are inside the training support | 5 | **BROKEN** (label), CLEAN (leakage) |
| S10 | L1 on the diffusion head inflates σ̂ — an anti-regulariser | 1, 8 | SUSPECT |
| S11 | Itô-vs-Stratonovich "negligible" is unjustified for the default mode | 6 | SUSPECT |
| S12 | Baselines: 5× budget, different integrator, 1 seed, no real competitor | 7 | **BROKEN** |

---

## S1 — `oos_mse` is at or below chance. **BROKEN**

The variance of the target signal over the 6 OOS ICs on `t_train` is the MSE of
the best possible *constant* predictor. Measured against the metric's own
reference (`_sde_ensemble(true_field, …).mean(0)`, `evaluation.py:102-108`):

```
variance of the target signal itself           =    7.260
reported @1000ep: MIC 7.394  NN 7.937  MPINODE 7.986  PINN 8.091  DeepEnsemble 7.52
=> R^2 of the best reported model (MIC): -0.018
```

Every reported number is **worse than predicting a per-IC constant**. A
zero-parameter model that merely relaxes toward the LV fixed point
`(γ/δ, α/β)`, scored through the unmodified `evaluate_sde` at the paper's
`n_paths=32`:

```
ZERO-PARAMETER 'relax to LV fixed point':  oos_mse=6.779  long_mse=7.117
```

It beats every trained method **and** the DeepEnsemble baseline. The
`drift_only` block in `runs/poster1k/.../metrics.json` is worse still —
`oos_mse = 14.995`, i.e. 2× worse than a constant.

Cause: pointwise MSE on an oscillator is dominated by phase, and over
`t_train=30` (≈7 LV periods from these ICs) phase error saturates at the signal
variance. The metric has no dynamic range left to rank models in.

> **This is the defect that most invalidates the headline.** The OOS axis is not
> measuring model quality; the reported ordering is a ranking of models that all
> score at chance, separated by less than the metric's own Monte-Carlo noise (S3).

---

## S2 — Checkpoint selection is minimised by a dead diffusion head. **BROKEN**

`training.py:144-146` builds the validation target from the **deterministic ODE**,
even when `cfg.sde_true_noise != "none"`:

```python
val_true = integrate_ode(system, val_z0, ts, rtol=cfg.rtol_eval, atol=cfg.atol_eval)
```

`training.py:241-246` scores **one noisy sample path** against it, and
`training.py:345-350` takes the argmin as `best.pth`.

For a model with drift `f` and diffusion `g`, against a deterministic target `z*`:

    E[(z − z*)²] = (E[z] − z*)² + Var(z),    Var(z) ≈ ∫ g² dt

The second term is strictly increasing in `g` and vanishes only at `g ≡ 0`. So
the checkpoint-selection rule is **strictly minimised by σ̂ = 0**, which is the
exact opposite of the quantity the paper claims to recover.

Measured with a **perfect drift held fixed**, using `_validate()`'s own generator
seed (`cfg.seed + 777`):

| model `g` | `val_mse` (the `best.pth` criterion) |
|---|---|
| `g = 0` (dead head) | **0.00309** |
| `g = 1e-3` (head init) | 1.05006 |
| `g = 0.25 × true` | 0.94529 |
| `g = TRUE 0.05·\|z\|` | **6.34991** |
| `g = 2 × true` | 10.57474 |

The true model scores **2055× worse** than a dead one.

**This is not hypothetical — it determined the published results.** From
`runs/poster1k/*/metrics.json`:

```
NN         best_epoch: 14, 16, 16      (of 1000)
PINN       best_epoch: 13, 14
MIC        best_epoch: 12, 47, 49
MPINODE    best_epoch: 888, 908, 992, 1000
```

and from `history.json`:

```
sde-NN-…-s42:  best val_mse 6.460 at ep 16; worse than best for 999/1000 epochs
```

The reported NN model **is an epoch-16 checkpoint out of 1000**. Its "dead
diffusion head" (`g_pred/g_true = 0.05`, `RESULTS_2026-07-25.md:136`) is not a
learning failure and not evidence about noise-fitting — it is because selection
froze the weights at 1.6% of training, before the head had grown, and every
later epoch scored worse *because* the head grew.

Second problem: the criterion is **saturated**. Reported `best_val` is 4.4–6.7
for every method; a perfect drift with the true diffusion scores 6.350 on the
same criterion. The criterion has already bottomed out at the diffusion noise
floor and carries essentially no information about drift quality.

So the entire σ-recovery table is a measurement of *when each method's
validation curve stopped improving*, under a criterion that rewards σ̂ → 0.

---

## S3 — `long_mse` is not a long horizon. **BROKEN**

`config.py:14-15`:

```python
t_train: float = 30.0
t_eval:  float = 30.0
```

`evaluation.py:91-94` builds `t_train` and `t_long` from these, so the grids are
**identical**. `evaluation.py:124-125` then evaluates both on `ics_oos`:

```python
oos_mse  = _mean_mse(ics_oos, t_train, 2, 3)
long_mse = _mean_mse(ics_oos, t_long,  4, 5)
```

The only difference is the Monte-Carlo seed. And the suite makes this structural
rather than accidental — `run_full_experiment_grid.py:257` forces it:

```python
"t_eval": spec.t_train,
```

Confirmed across the run artefacts:

```
drift_only long_mse == oos_mse BIT-IDENTICAL in 12/12 runs
```

The long-horizon claim is untested. Nothing in the suite extrapolates beyond the
training horizon.

**Free bonus:** in the stochastic case the oos/long gap is a direct measurement
of the metric's own MC noise, since they measure the same quantity:

```
oos-vs-long gap (same grid, different seed): mean 0.132, max 0.271
```

The entire between-method spread in the headline table is 7.394 → 8.091 = 0.70.
So **19–39% of the claimed effect is Monte-Carlo noise** in a single replicate.

---

## S4 — `ham_drift` is minimised by a constant function. **BROKEN**

`evaluation.py:127-137` measures `|H(model path) − H₀|/|H₀|` where `H₀` comes
from the reference at `t=0`. Under a genuinely stochastic true process `H` is
*not* conserved, so "least drift from the initial value" ranks models by *how
little they move*, not by how physical they are. The metric never compares
against the true process's own H-drift.

Scored through the unmodified `evaluate_sde`:

| model | `ham_drift` |
|---|---|
| **ORACLE** (true `f`, true `g = 0.05\|z\|`) | 0.1049 |
| true `f`, dead `g` (1e-5) | **0.0036** |
| true `f`, `g × 2` | 0.2562 |
| **TRIVIAL: `f ≡ 0`, freeze at the IC** | **0.0001** |

A model that does nothing at all is a **1000× better** "conservation" model than
the true data-generating process. The one axis where MPINODE-SDE is reported to
beat DeepEnsemble (`0.933` vs `0.942`, `RESULTS_2026-07-25.md:57-59`) is an axis
where `f ≡ 0` scores 0.0001. Additional weaknesses: it uses a single IC
(`ics_oos[:1]`, `evaluation.py:128`) with no averaging over ICs.

---

## S5 — `sigma_rel` cannot distinguish over- from under-estimation. **BROKEN**

`evaluation.py:150-152`. `RESULTS_2026-07-25.md:114-160` already flags the
saturation-at-1 property; here is the exact numeric proof that the two error
directions are **identically scored**:

| model | `sigma_rel` |
|---|---|
| true `f`, dead `g` (≈0) | 0.9989 |
| true `f`, `g × 2` | **1.0000** |
| ORACLE | 0.0000 |

`|g−2g|/|g| = 1` and `|g−0|/|g| = 1` by construction. A model 50× too small and
a model 2× too big are indistinguishable. The metric is unusable for ranking and
must be replaced before any σ claim is made.

Also: `evaluation.py:143` evaluates both `g_pred` and `g_true` at the ensemble
**mean** states. For `g = σ|z|`, `E[g(z)] ≠ g(E[z])` — the metric measures the
diffusion where the process's mean is, not where the process goes. And it reuses
`role(4)`, the same seed as the *model* ensemble in `long_mse`
(`evaluation.py:125` vs `:143`), correlating the two.

---

## S6 — The σ-overshoot mechanism is confounded. **BROKEN**

`RESULTS_2026-07-25.md:42-53` and `:162-173` attribute MPINODE's 2.83× σ
overshoot to the physics residual forcing noise into `g`, and attribute the
drift-only methods' behaviour to the leakage identity
`E[ĝ²] = g² + δf²·Δt + C·Δt`. Both require δf ≠ 0.

I ran the repo's own `em_nll_loss` + `DiffusionHead` + Adam(3e-3) + cosine with
the **true LV drift frozen** — δf = 0 exactly, fixed data, full-batch gradient,
i.e. the most favourable possible conditions for identifying `g`:

```
g_hat / g_true after N epochs (1.000 = perfect recovery)
setting                                           250     400    1000    2000    3000
BEST CASE em_nll (true drift, zero drift error)  3.155   3.065   2.712   2.769   2.785
L1 term ONLY - no data term at all               0.019   0.029   0.141   0.712   1.182

reported @1000ep: NN 0.05 | PINN 1.21 | MIC 1.58 | MPINODE 2.83
```

**A model with zero drift error overshoots by 2.79×.** MPINODE's reported 2.83
is *at* that value (2.83 / 2.79 = 1.01). The overshoot is therefore not drift
leakage — it is the estimator's own discretisation bias, present at δf = 0. The
`δf²·Δt` term cannot be the dominant explanation for numbers that reproduce
exactly when δf = 0.

It *is* a `dt` artefact, but the repo's documented constants are ~4× too small
at the benchmark's own training IC distribution (uniform on `[0.1,10]²`,
`config.py:47-52`):

| obs `dt` | repo claims | measured, zero drift error |
|---|---|---|
| 0.1 | +52% | **+201%** |
| 0.05 | +8% | **+59%** |
| 0.025 | +1% | **+13%** |

(The `dt=0.1` cell here is 3.01 vs 2.79 in the table above: 32 ICs / 1000 ep vs
64 ICs / 3000 ep. The zero-drift-error optimum sits in 2.71–3.01 across setups;
MPINODE's 2.83 is inside that band either way.)

This invalidates items 1 and 3 of `RESULTS_2026-07-25.md:71-80` ("what still
stands") as applied to this benchmark — the constants were verified on "a medium
LV orbit", not on the distribution actually trained on. It also invalidates the
plan at `:175-183`: subtracting the claimed 1.52 factor from 2.83 to leave
"~1.9×" is wrong; the correct factor at `dt=0.1` is ~3.0, and 2.83/3.01 = 0.94.

**The silver lining, and it is a real one:** once the correct bias factor is
used, MPINODE is the *only* method that reaches the EM estimator's optimum. The
others are not "worse estimators" — they are epoch-14 checkpoints (S2).

---

## S7 — No common random numbers; `L_cont` penalises diffusion. **BROKEN**

Generator trace. `training.py:50-51` assigns disjoint role streams:

```python
_ROLE_DATA  = 2      # ground-truth true-SDE targets, training.py:287-289
_ROLE_NOISE = 3      # model rollout,                 training.py:188-190, 220-227
```

Confirmed at runtime:

```
gt seed=42000254000385   model-rollout seed=42000255000388  ->  INDEPENDENT Brownian paths (no CRN)
```

So **every** pointwise comparison between a model rollout and a "true"
trajectory is between two independently-noised paths:

    E[(X − Y)²] = (E[X] − E[Y])² + Var(X) + Var(Y)

`Var(X)` is a function of the model's `g` and is minimised at `g ≡ 0`.

Measured with a perfect drift held fixed:

| model diffusion | `L_data` (`sde_loss="mse"`) | `L_cont` (MIC continuity) |
|---|---|---|
| `g = 0` (dead head) | **5.5028** | **1.8807** |
| `g = TRUE 0.05·\|z\|` | 7.0813 | 2.8252 |
| `g = 2 × true` | 9.9496 | 5.4103 |

Both monotonically increasing in `g`. Two consequences:

1. `sde_loss="mse"` is minimised by a dead diffusion head. It is documented as a
   "stage-0 sanity mode", but nothing prevents its use and it silently rewards
   variance collapse.
2. **The continuity term is a variance-collapse term inside the proposed
   method's own loss.** `training.py:202-212` ties the noisy model endpoint
   `seg_pred[-1]` to the noisy true state `gt[t_s]` drawn from an *independent*
   Brownian path, at weight `mic_continuity_weight = 1.0` — the same order as
   the data term. This term is active in exactly `MIC` and `MPINODE`. The
   proposed method therefore carries an O(1)-weighted objective term minimised
   by σ̂ → 0 while the headline claims σ recovery.

The correct multiple-shooting continuity target under a stochastic model is a
distributional one (or a CRN-shared path), not a pointwise L2 to an independent
realisation.

*Not* a defect: `evaluate_sde`'s mean-path metrics use different seeds for model
and reference (`evaluation.py:123-125`), which is correct for comparing means —
though it does leave a `(Var_model + Var_ref)/n_paths` bias that again slightly
favours `g→0`.

---

## S8 — Silent NaN, and a solver-mismatch floor on the OOS corner. **BROKEN**

A model with a **perfect drift** and near-zero noise makes `evaluate_sde` return
NaN with no warning:

```
g=1e-05  n_paths=16  oos_mse=nan  long_mse=nan  path_std=nan
g=1e-05  n_paths=32  oos_mse=nan  long_mse=nan  path_std=nan
  non-finite: paths 0,2,3,4,6,7,9,10,11,12,15  ->  ALL from IC [15.0, 20.0]
```

11 of 16 ensemble paths from the OOS corner IC blow up under the fixed-step Heun
integrator at `sde_dt=0.01`. This is a **selection effect that punishes
accuracy**: the true LV orbit from (15,20) is the stiffest one, so the closer a
model gets to the truth, the more likely its run is nulled out of the
aggregation. `RESULTS_2026-07-25.md:96-98` attributes the null cells to the
additive *reference* process; this shows the *model* also nulls, on the default
multiplicative setting, at zero drift error.

Separately, under the `Config` default `sde_true_noise="none"` the model is
rolled by fixed-step Heun while the reference uses adaptive dopri5
(`evaluation.py:107`, `integrate.py:29-30`). A perfect, noiseless model does not
score 0:

```
oos_mse of a PERFECT, NOISELESS model = 1.1081   <- floor from the solver mismatch alone
  IC [15.0, 20.0]  6.5553      (all other ICs <= 0.087)
```

The same mismatch is inside the model-selection criterion (`_validate` compares
Heun to `integrate_ode`, `training.py:145` vs `:244`).

Compounding: IC (15,20) alone carries 36% of the `oos_mse` average (signal
variance 15.703 of a 43.56 total across the 6 ICs). One IC dominates the metric,
blows up the integrator, and carries the solver floor.

---

## S9 — "Out-of-sample" ICs are mostly in-sample. **BROKEN** (label)

Training ICs (`training.py:156-167`, `config.py:47-52`) are uniform on
`[0.1, 10]²`, mixed with log-uniform on `[1e-3, 10]²`.

`config.py:90-93`:

```python
test_ic_oos = [[0.1,0.1], [0.5,8.0], [3.0,0.5], [10.0,10.0], [6.7,8.2], [15.0,20.0]]
```

Five of the six lie **inside the training support**. Only `(15,20)` is genuinely
out of distribution — and it is the one that blows up the integrator (S8) and
dominates the metric. `test_ic_in` (`config.py:86-89`) is drawn from the same
support, so `in_mse` and `oos_mse` test the *same distribution*; there is no
distribution shift anywhere in the evaluation.

**Leakage: CLEAN.** `test_ic_oos` appears only at `evaluation.py:96` and
`baselines.py:59` — never in training, never in checkpoint selection. Validation
ICs are drawn independently from the training distribution
(`training.py:141-143`). No hyperparameter is tuned on the OOS set inside this
repo. The defect is the *label*, not leakage.

---

## S10 — L1 on the diffusion head inflates σ̂. SUSPECT

`losses.py:81` sums over **all** parameters:

```python
def l1_penalty(field): return sum(p.abs().sum() for p in field.parameters())
```

That includes `DiffusionHead.raw_bias`, initialised at `softplus⁻¹(1e-3) =
−6.907` (`fields.py:87-88`). Since `raw_bias < 0`, `d|raw_bias|/d raw_bias = −1`,
so gradient descent *increases* it — L1 pulls the diffusion toward
`softplus(0) = 0.693`, i.e. **upward, by ~7 nats**. It is an anti-regulariser on
the exact quantity the paper claims to estimate. Adam's per-parameter
normalisation means the small coefficient (`l1_reg = 1e-5`) does not imply a
small effect.

With the data term **entirely removed** (see S6 table):

```
L1 term ONLY, no data at all:  g_hat/g_true = 0.141 @1000ep,  1.182 @3000ep
```

At the library-default 3000 epochs, a model that never saw the data reports
"σ recovered to within 18%". At 1000 epochs it reaches 0.141 — within a factor
of 3 of NN's reported 0.05. NN's σ̂ is not distinguishable from what the
regulariser alone produces.

SUSPECT rather than BROKEN only because the physics methods clearly do receive
real data gradient; but the confound is the same size as the claimed effect at
the default budget and must be removed (exclude the diffusion head from L1, or
centre the penalty at the init).

---

## S11 — Itô vs Stratonovich "negligible" is unjustified for the default mode. SUSPECT

`integrate.py:71-74` claims the Itô correction `0.5·g·∂g/∂y` is negligible. The
justification lives in `systems.py:7-9` and `:33-37`, which state that
**additive** noise is "the canonical mode" with Itô == Stratonovich, and that
multiplicative is "offered, not the default".

But the benchmark default is **multiplicative** (`run_benchmark.py:49-51`,
`run_baseline_comparison.py:44-45`, CLAUDE.md), for which `g ∂g/∂z = σ²|z| ≠ 0`.
The docstring's justification therefore applies only to the mode that is *not*
used — the stated default and the actual default disagree.

Measured, 4096 paths, `t=30`, default multiplicative σ=0.05:

```
E[z(30)] Heun(Strat) = [2.446, 1.521]
E[z(30)] Euler(Ito)  = [2.769, 1.398]
|difference| / MC s.e. = [3.82, 1.98]        (~12% of E[x], 3.8 sigma)
```

Not negligible in the mean path. Consequence: the true data are generated by the
**Stratonovich** SDE (Heun) while `em_nll_loss` is an **Itô** Euler–Maruyama
likelihood — a calculus-convention mismatch between the data-generating process
and the estimator, and the physics residual pins `f_θ` to the LV drift *without*
the `0.5σ²z` correction the Itô-form data actually carry.

In fairness, I tested whether this drives the σ bias and it does not — it moves
the wrong way (`g_hat/g_true = 3.795` with Euler-generated Itô data vs `3.014`
with Heun). Practical impact on the drift is small (`0.5σ² = 1.25e-3` vs LV
drift `~1.5`). SUSPECT: a documentation/justification defect a reviewer will
catch, not a numerical driver.

---

## S12 — Baseline comparison is not a fair comparison. **BROKEN**

`run_baseline_comparison.py:69-70` gives every method the same `--epochs`, but:

1. **5× compute to the baseline.** `baselines.py:135-138` trains `M` independent
   `train_sde("NN", …)` fields, default `--members 5`. DeepEnsemble gets 5×
   MPINODE-SDE's total training budget. This runs *against* the paper, so it is
   not cherry-picking — but "DeepEnsemble wins oos (7.52 vs 8.10)"
   (`RESULTS_2026-07-25.md:57-59`) cannot be reported at face value in either
   direction.
2. **Different integrator.** `baselines.py:141-144` predicts with
   `integrate_ode(f.f, ics, times)` — adaptive dopri5 at default
   `rtol=atol=1e-8`. MPINODE-SDE is rolled with fixed-step Heun at `dt=0.01`, so
   it alone pays the 1.108 solver floor of S8, 6.56 of which sits on the IC that
   dominates the metric. The reported gap is 0.58. **Roughly half the gap is the
   integrator, not the method.**
3. **One seed.** No seed loop anywhere in the script; the verdict at lines 99-102
   declares per-axis wins from single runs whose MC noise alone is ±0.13–0.27 (S3).
4. **`path_std` is in `_AXES` (line 32) and a "winner" is printed** (lines 89-94)
   with "lower is better". It compares epistemic ensemble spread (M=5 members)
   against aleatoric SDE marginal std (32 paths) — different quantities — and
   rewards whichever model is *less* dispersed. Meaningless as scored.
5. **No external baseline exists.** `MCDropout` and `LatentSDE` are stubs that
   raise (`baselines.py:150-162`). The only competitor is a deep ensemble of the
   paper's *own* `NN` method — an internal ablation. There is no comparison to
   any published Neural-SDE method, which is what the claim requires.
6. **No oracle.** `Structured` is excluded from `METHODS_SDE`
   (`training.py:46`), so the stochastic table has no upper bound at all.

---

## Would I bet the headline is recoverable?

**As literally stated, no.** Four of the five claimed axes are invalid as
measured (S1, S3, S4, S5), the fifth (drift on OOS ICs) is at chance (S1), the
selection rule contradicts the σ claim (S2), and the σ mechanism is confounded
by an estimator bias that reproduces at zero drift error (S6).

**As a diffusion-identifiability paper, yes — and S6 makes it stronger than
`RESULTS_2026-07-25.md` currently believes.** With the correct bias factor at
`dt=0.1` (3.01, not 1.52), MPINODE's 2.83 is 0.94× the estimator's own optimum:
it is the only method that actually *reaches* the EM optimum. The others are not
worse estimators — they are epoch-14 checkpoints frozen by a selection rule that
punishes diffusion. That is a coherent, defensible, and genuinely interesting
result: *"pathwise model selection against a deterministic reference silently
kills the diffusion head; with the physics prior and honest selection, the EM
estimator is reachable, and its residual error is a pure Δt artefact."*

### Smallest change that makes the evaluation honest

If only one thing changes, change **the validation criterion** (`training.py:141-146`,
`:241-246`). It is upstream of everything: it is why NN's head is dead, which is
the entire σ table. Score the model's Monte-Carlo **mean path** against the
*reference process's* mean path — the same quantity `evaluate_sde` already
reports — or simply select on held-out `em_nll_loss`. ~5 lines. Everything else
is reporting; this one corrupts the saved artefacts.

Four more, all cheap, to make the *reporting* honest:

| fix | where | cost |
|---|---|---|
| `t_eval = 2 × t_train` so the long-horizon axis exists | `run_full_experiment_grid.py:257` | 1 line |
| Report skill vs the constant predictor (R²), and add the zero-parameter baseline as a table row | reporting | ~3 lines |
| Replace `sigma_rel` with `\|log(g_pred/g_true)\|`, and report the zero-drift-error estimator bias at the same `dt` as a control column | `evaluation.py:150-152` | ~2 lines + 1 control run |
| Exclude the diffusion head from `l1_penalty` | `losses.py:81` | 1 line |

Then re-run the headline axis at obs `dt = 0.025`, where the estimator bias is
+13% rather than +201%. `RESULTS_2026-07-25.md:175-183` already identifies this
as the top priority; S6 says the payoff is larger than expected, but only after
S2 is fixed — at present the Δt sweep would just re-measure epoch-14 checkpoints.
