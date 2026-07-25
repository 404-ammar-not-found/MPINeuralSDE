# Wave-2 route ADJ — adjudicating the oracle EM sigma multiplier

Two wave-1 agents measured "the sigma that `em_nll_loss` wants when the drift is
frozen at the truth" and disagreed by ~2x:

* `docs/wave1_redteam.md` §S6: **2.79** at obs dt=0.1; dt sweep **+201 / +59 /
  +13 %** at 0.1 / 0.05 / 0.025; concludes the repo's committed +52/+8/+1% are
  ~4x too small *for this benchmark*, and that MPINODE's 2.83 is at the
  estimator's own optimum (2.83/3.01 = 0.94).
* `docs/wave1_identifiability.md` §2.4, §5.3: **+49.3%** (m = 1.493) at obs
  dt=0.1, valley minimiser **m\* = 1.388**, agreeing with the repo's committed
  constants.

**Both are arithmetically correct. Neither reproduces the other because they are
not measuring the same thing.** I reproduced both to 3 significant figures with
my own independent implementation, then measured the quantity that actually
matters for the paper.

---

## 0. Verdict

| # | Question | Answer |
|---|---|---|
| 1 | Is one of them quoting sigma-SQUARED? | **No.** Both quote sigma. This explains *zero* of the gap. |
| 2 | Is the red team's 2.79 / 3.01 reproducible? | **Yes**, exactly: I get **3.014 / 1.589 / 1.126** vs their 3.01 / 1.59 / 1.13. |
| 3 | Is the identifiability agent's 1.49 reproducible? | **Yes**: I get **1.523 ± 0.019** at IC (5,2), T=30, dt=0.1. |
| 4 | What explains the gap? | **IC distribution (dominant, ~4x) x estimand/function class (~2x, opposing sign).** |
| 5 | Oracle m at the repo's REAL `evaluate_sde` sigma settings | **~2.8** (measured 2.50–3.25 over data seeds; 64-point draw adds sd 0.46). **Not ~1.4.** |
| 6 | Does the red team's "MPINODE reaches the estimator's optimum" inference survive? | **Yes on the headline mean-ratio readout (2.83/2.8 ≈ 1.0). No on the metric actually stored in `metrics.json`.** See §6. |

---

## 1. The exact protocol difference

Read from the two agents' own scratch scripts
(`.../scratchpad/h_dtsweep.py` = red team, `.../scratchpad/final.py` =
identifiability), not from their prose.

| axis | wave1_identifiability | wave1_redteam |
|---|---|---|
| **estimand** | closed-form minimiser over a **global scalar multiplier** `m` on `g_true`: `s_hat = sqrt(mean R^2/(z^2 dt))`, reported `s_hat/sigma - 1` | **fits the real `DiffusionHead`** (2→64→2 tanh MLP) by Adam(3e-3)+cosine for 1000 ep, reports `mean(g_theta)/mean(g_true)` over the training states |
| **sigma or sigma^2** | **sigma** (`sqrt` taken before the ratio) | **sigma** (ratio of `g` means) |
| **ICs** | ONE orbit, IC (5,2), 256 independent Brownian copies | **32 ICs ~ U[0.1,10]^2** (`0.1 + 9.9*rand(32,2)`, seed 1) — the NN/PINN training support |
| **horizon** | T=30 (§2.4) but **T=8 for the §5.3 valley table** — so their headline `m* = 1.388` is the T=8 number; their own T=30 number is 1.493 | T = `cfg.t_train` = 30 |
| **fine simulator** | Heun on the **Stratonovich** form (drift − ½σ²z) at `dt_fine = 0.0025`, float64 → simulated law is exactly the Itô SDE | the repo's own `integrate_sde`, Heun **uncorrected**, `sde_dt = min(0.01, obs_dt/5)`, float32 |
| **L1** | n/a | `l1_reg = 1e-5` on the head, included |

Ruled out as explanations (measured, not assumed):

* **sigma vs sigma²** — both are sigma. `+152%` in wave1_identifiability means
  **2.52x in sigma**, not 1.23x. Settled by reading `s_hat`'s `torch.sqrt`.
* **L1** — I ran the red team's fit with and without it: **3.014 vs 3.014**
  (identical to 3 dp at every dt). Not a confound.
* **fine grid** — global multiplier on the mixed-IC set at `sde_dt` =
  0.01 / 0.005 / 0.002 → **41.5 / 44.1 / 43.4**. A ~5% effect, not a factor.
  The repo's uncorrected Heun is fine here.
* **float32 vs float64** — sub-1% (the two independent estimators in §2 agree to
  0.5–1.5% across dtypes).

What is left:

1. **IC / state distribution — dominant.** The EM bias is
   `~ ¼(z_ddot/z)^2 dt^3 / sigma^2` averaged over visited states, and LV's
   relative curvature varies by >2 orders of magnitude with orbit energy.
2. **Estimand / function class — ~2x, opposing sign.** On the *same* red-team
   data at dt=0.1 the global scalar minimiser is **6.29** but the fitted
   64-unit head reads **3.01**. The two effects partially cancel, which is why
   the red team's number is 2.8–3.0 and not 4 x 1.49 = 6.

---

## 2. My independent measurement

Protocol: fine grid = Heun on the Stratonovich form (drift − ½σ²z) at
`dt_fine = 0.0025`, float64, so the simulated law is exactly
`dz = f dt + sigma|z| dW` (Itô) and the fine grid contributes no drift error.
Estimand = the **global scalar multiplier**, i.e. the literal
`argmin_m em_nll_loss(f = f_true, g = m*g_true)`, which has the closed form

```
m*^2 = mean_{k,d} [ R_kd^2 / (g(z_k)_d^2 dt) ],   R = z_{k+1} - z_k - f(z_k) dt
```

(stationarity verified to `|dNLL/dm| = 2.7e-7`; pinned in
`stochastic/tests/test_sigma_bias.py`).

### 2.1 Oracle m\* vs IC and obs dt (T=30, sigma=0.05 multiplicative)

`+-` is a cluster (per-path) standard error.

| IC set | B | dt=0.2 | dt=0.1 | dt=0.05 | dt=0.025 |
|---|---|---|---|---|---|
| IC (3, 1.5) = interior equilibrium | 192 | 1.387 ± 0.020 | **1.057 ± 0.004** | 1.006 ± 0.002 | 1.000 ± 0.001 |
| IC (5, 2) "medium orbit" *(= the repo's constant)* | 192 | 3.452 ± 0.078 | **1.523 ± 0.019** | 1.077 ± 0.004 | 1.009 ± 0.001 |
| IC (1, 1) | 192 | 6.952 ± 0.137 | **2.506 ± 0.038** | 1.277 ± 0.008 | 1.039 ± 0.002 |
| red team's 32 x U[0.1,10]^2 | 192 | 23.94 ± 1.75 | **6.292 ± 0.363** | 2.207 ± 0.096 | 1.203 ± 0.020 |
| repo `test_ic_oos` (6 ICs) | 192 | 391 ± 37 | **37.55 ± 2.76** | 8.431 ± 0.519 | 2.731 ± 0.137 |
| repo mixed training sampler (MIC/MPINODE) | 192 | 717 ± 152 | **42.17 ± 5.24** | 8.475 ± 0.773 | 2.650 ± 0.185 |

The SEs are 1–12%; the spread across IC sets is **40x**. The disagreement is
100% IC-dependence, and it is far larger than either agent's error bar.

### 2.2 Two independent estimators agree

At dt=0.1 I computed m\* two ways: (a) realised MC residuals, (b) the
deterministic decomposition `E[R^2|z] = e_det(z)^2 + g^2 dt + O(dt) Ito` with
`e_det = phi_dt(z) - z - f(z) dt` from a dopri5 solve at rtol=atol=1e-12 (zero
MC variance).

| IC set | m\* MC | m\* deterministic | ratio |
|---|---|---|---|
| IC (5,2) | 1.523 ± 0.019 | 1.516 | 1.005 |
| IC (1,1) | 2.506 ± 0.038 | 2.493 | 1.005 |
| IC (3,1.5) | 1.057 ± 0.004 | 1.053 | 1.003 |
| red team 32xU | 6.292 ± 0.363 | 6.187 | 1.017 |
| `test_ic_oos` | 37.55 ± 2.76 | 32.54 | 1.154 |

A third check at the repo's 64 sigma_rel points: direct **one-step Monte-Carlo**
oracle (2048 transitions per state) vs the deterministic decomposition agree to
**mean 5.9% / max 24%** pointwise and to **2.5%** on every aggregate readout
(`1+sigma_rel` 1.675 vs 1.635; mean-ratio 1.786 vs 1.761). The decomposition is
sound; the Itô O(dt) terms are the small residue, as wave1_identifiability said.

### 2.3 The readout matters as much as the states

Three defensible ways to collapse a pointwise oracle `ghat(z)` to one number,
all in sigma units, all at obs dt=0.1:

| state set | global scalar m\* | `mean(ghat)/mean(g)` (the "2.83" readout) | `1 + sigma_rel` (the stored metric) |
|---|---|---|---|
| IC (5,2) | 1.516 | 1.353 | 1.289 |
| red team 32xU | 6.187 | **2.628** | 1.881 |
| repo mixed training ICs | 39.21 | 4.066 | 2.113 |
| repo's 64 `sigma_rel` points | 4.281 | 1.761 | 1.635 |

`2.628` on the red team's own IC set with the red team's own readout is their
2.79/3.01 — reproduced without training anything.

---

## 3. Reproducing both agents exactly

Fitting the repo's real `DiffusionHead` with the **true drift frozen**
(`delta_f = 0` exactly), 1000 epochs, on the repo's own data-generation path:

```
IC set          obs dt   L1   train    eval   1+sigma_rel     red team reported
redteam32U        0.1   on    3.014   2.533        2.909      3.01  (their h_dtsweep)
redteam32U        0.1   off   3.014   2.533        2.908
repoU32 (NN/PINN) 0.1   on    3.018   2.565        2.962
repoMixed128      0.1   on    3.607   2.600        2.458
```
```
dt sweep, red team's IC set, their readout ("train"):
  dt=0.1   3.014  (+201%)     they report +201%
  dt=0.05  1.589   (+59%)     they report  +59%
  dt=0.025 1.126   (+13%)     they report  +13%
```

Exact reproduction. `train` = their readout (mean g-ratio over the **training**
states); `eval` = the same ratio over the repo's 64 `sigma_rel` points.

---

## 4. The number the paper needs

`evaluation.py:139-153` computes sigma recovery on:

* `ref_states = _reference_mean(ics_oos, t_long, role 4)` — the **32-path MC
  mean path** of the true SDE over the **6 `cfg.test_ic_oos`**, `t in [0,30]`,
  obs dt = `cfg.dt` = 0.1;
* 64 = `cfg.n_phys_sample` of those 1806 states, sampled with `_gen(cfg.seed)`;
* `sigma_rel = mean_pts [ sum_d|g_pred-g_true| / sum_d|g_true| ]`.

The `2.83` headline in `RESULTS_2026-07-25.md:139` is *not* `1+sigma_rel`; it is
`mean(g_model)/mean(g_true)` over those points (per-seed `g_model` 0.310/0.322/0.304
against `g_true ~ 0.110`).

Zero-drift-error `DiffusionHead` trained by `em_nll_loss` on **MPINODE's own
mixed-IC training distribution**, read out at those points:

| obs dt | data seed | train ratio | **eval(64) ratio** | eval(all 1806) | 1+sigma_rel |
|---|---|---|---|---|---|
| 0.1 | 2 | 3.434 | **2.535** | 3.431 | 2.396 |
| 0.1 | 22 | 3.749 | **2.889** | 3.828 | 2.600 |
| 0.05 | 2 | 1.873 | 1.466 | 1.901 | 1.398 |
| 0.05 | 22 | 1.921 | 1.522 | 1.953 | 1.436 |
| 0.025 | 2 | 1.270 | 1.258 | 1.316 | 1.239 |
| 0.025 | 22 | 1.268 | 1.259 | 1.318 | 1.239 |

At 128 ICs (the true `batch_size_mic`) over 3 data seeds the eval(64) readout is
**3.014 / 3.252 / 2.496, mean 2.92 ± 0.22 (SE)**. The 64-point draw itself
carries **sd 0.46** (64 redraws: mean 3.97, [p5,p95] = [3.16, 4.74]; the shipped
`cfg.seed=42` draw sits low at 3.01).

> **Oracle EM sigma multiplier at the repo's real sigma-recovery settings
> (obs dt=0.1): m ≈ 2.8, plausible range 2.5–3.3.**
> Not 1.4. The wave-1 identifiability figure of 1.388 is the T=8 single-medium-orbit
> number and does not apply to this benchmark.

**Two corrections this forces on `RESULTS_2026-07-25.md:175-183`:**

1. "MPINODE's 2.83 contains the known +52% bias (factor ~1.52), removing it
   leaves ~1.9x" — **wrong**. The factor at the benchmark's own IC distribution
   is ~2.8, and removing it leaves ~1.0.
2. "At dt=0.025 the bias factor falls to ~1.01, so MPINODE could approach
   correct recovery" — **wrong**. On the benchmark distribution the floor at
   dt=0.025 is **~1.26** (`1+sigma_rel` floor ~1.24), not 1.01. The `solver_dt`
   axis is still the right experiment; the target it should be judged against
   is 1.26, not 1.0.

---

## 5. Is the fitted head actually *at* the estimator's optimum?

Pooled EM-NLL on one mixed-IC training batch (obs dt=0.1), lower is better:

| candidate `g` | pooled NLL | train mean-ratio |
|---|---|---|
| `g_true` (m = 1) | **+801.99** | 1.000 |
| best global scalar, m\* = 41.5 | −0.357 | 41.527 |
| the fitted `DiffusionHead` | −2.325 | 3.938 |
| pointwise oracle `sqrt(g^2 + e_det^2/dt)` | **−3.142** | 4.828 |

Two things follow.

* **`g_true` is catastrophically bad under EM at this dt and IC spread** (NLL
  +802 vs −3). The estimator does not mildly prefer a larger sigma; it prefers
  it by ~800 nats/transition. Nothing about "MPINODE overshoots" is surprising.
* **"The estimator's optimum" is not a scalar.** It is
  (estimator) x (IC distribution) x (function class of `g_theta`) x (readout
  state set): 41.5 for a global scalar, 4.83 for a pointwise-flexible `g`, 3.9
  for the actual 64-unit head, 2.5–3.3 once read at the eval points. Quoting
  "2.79" as *the* optimum is the same under-specification the red team correctly
  accuses the repo of.

---

## 6. Consequence for the red team's inference

The red team's claim: *"MPINODE's 2.83 is essentially the estimator's own optimum
(2.83/3.01 = 0.94), making MPINODE the only method that reaches it."*

**On the readout the claim is stated in — `mean(g_pred)/mean(g_true)` at the 64
`sigma_rel` points — the inference SURVIVES.** Oracle 2.92 ± 0.22, MPINODE 2.83,
ratio **1.03**. The identifiability agent's 1.388 does not refute it; it is a
different orbit.

**But it does not survive on the metric that is actually stored.** Cached
`runs/poster1k/headline/` `sigma_rel` for MPINODE is **5.170 / 3.570 / 3.141**
(seeds 42/43/44, mean 3.96), against my zero-drift-error oracle's **1.40 / 1.60**
at the same points. On the shipped metric MPINODE is **2–3x worse than the
oracle**. It matches the oracle in the *level* of `g`, not in its *shape* — the
excess `sigma_rel` comes from states where `|z|` is near zero (the mean path
reaches `|z| ~ 2e-6`), where `g_true -> 0` and any floored `g_pred` gives an
unbounded relative error.

Defensible one-liner for the paper:

> At the benchmark's own IC distribution and obs dt=0.1, a model with **zero
> drift error** already reads 2.8x on the sigma metric. MPINODE's 2.83 is
> therefore a property of the estimator at coarse dt, not of the method — but
> MPINODE only matches the oracle in scale (2.83 vs 2.8), not in shape
> (`sigma_rel` 3.96 vs 1.5).

The other half of the red team's S6 — that NN/PINN/MIC are "epoch-14
checkpoints" rather than worse estimators — is **not** addressed here and is not
implied by any of the above. Their `path_std` of 0.006–0.008 vs MPINODE's 0.44
says their heads are dead, whatever the optimum is.

---

## 7. What I did not test

* Whether a **real** MPINODE run (drift trained, physics + MIC on) lands at the
  oracle for the reason claimed. Everything above freezes the drift at the
  truth; the leakage identity says a real `delta_f != 0` should push `ghat`
  *above* the oracle, and 2.83 vs 2.8 leaves no room for that — worth a run.
* Convergence beyond 1000 epochs. The trace wanders non-monotonically
  (train ratio 3.88 / 4.07 / 3.94 at 250 / 500 / 1000 ep) rather than settling;
  the red team saw the same (3.155 / 3.065 / 2.712 / 2.769 / 2.785 at
  250/400/1000/2000/3000). Both are "the value at budget", not a limit.
* Per-epoch IC resampling. The real trainer draws fresh ICs and fresh noise
  every epoch; my oracle fits one fixed draw. The seed-to-seed spread (2.50–3.25)
  bounds this but does not replace it.
* `additive` true noise, and any system other than LV.

---

## Reproduce

```bash
# oracle m* vs IC and dt, MC + deterministic cross-check          (~5 s)
.venv/bin/python <scratch>/adj1.py
# the repo's real sigma_rel states; e_det decomposition vs one-step MC   (~9 s)
.venv/bin/python <scratch>/adj3.py
# reproduce the red team: fit DiffusionHead, true drift frozen     (~23 s / ~29 s)
BLOCK=1 .venv/bin/python <scratch>/adj4.py 1000
BLOCK=2 .venv/bin/python <scratch>/adj4.py 1000
# convergence / seed spread / NLL of candidate g / fine-grid sensitivity (~22 s)
.venv/bin/python <scratch>/adj5.py
# the number the paper needs: mixed-IC dt sweep, eval readout      (~49 s)
.venv/bin/python <scratch>/adj6.py
# regression pins
.venv/bin/python -m pytest stochastic/tests/test_sigma_bias.py -q
```

`<scratch>` = the session scratchpad
`/private/tmp/claude-501/-Users-ammarnagri-Documents-GitHub-MPINeuralODE/e3fc576b-1b41-43dd-a173-9839e0716f2a/scratchpad`.
Nothing in the repo was modified; the only file added is
`stochastic/tests/test_sigma_bias.py` (5 tests, 4.2 s, deterministic — no MC, no
seed dependence).
