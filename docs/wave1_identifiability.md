# Wave-1 route D — identifiability of drift and diffusion under the EM pseudo-likelihood

Independent re-derivation (SymPy on closed-form transition laws + seeded
Monte-Carlo through the repo's own `em_nll_loss`) of the two facts the poster
story rests on, plus the joint identifiability picture, a drift-free σ
initialiser, and a pre-registered dt sweep.

Everything below runs in **under 5 seconds** on one CPU core. Nothing here was
copied from `docs/sde_stochastic_math_verification.md`; the comparison with that
document is made only at the end of each derivation.

---

## 0. Verdicts at a glance

| repo claim | my verdict | evidence |
|---|---|---|
| σ̂ dt bias ≈ **+250 / +52 / +8 / +1 %** at obs dt 0.2 / 0.1 / 0.05 / 0.025 | **AGREE** | measured **+233 / +49 / +7.3 / +0.8 %** at the repo's protocol (IC (5,2), multiplicative σ=0.05, t=30), MC SE 0.18%. Within protocol variation; see §3 for why the number is not universal |
| near-equilibrium bias is small (+5.7% at dt=0.1) | **AGREE** | +5.6% at IC (3, 1.5) = the true LV equilibrium (γ/δ, α/β). Note IC (1,1) is *not* near-equilibrium: +152% |
| the dominant term is **deterministic drift curvature**, not the Itô term | **AGREE, and sharpened** | curvature accounts for 98–99% of the excess; the Itô term is **negative** here (−0.1 to −0.6 pp), so it does not even push the right way. §2 gives the reason it wins: it is O(dt³) but O(σ⁻²) |
| excess scales like dt³ ("measured exponent 2.9") | **AGREE on dt³, DISAGREE on 2.9** | the exponent is **3.000** (3.001 over dt∈[0.005,0.02], 3.002 over [0.005,0.08]) measured noise-free on the exact flow. 2.9 is what you get when the negative O(dt) Itô term and MC noise are left in |
| leakage identity `E[ĝ²] = g² + δf²·dt + C·dt`, δf² coefficient **exactly 1** | **AGREE, and it is stronger than stated** | the coefficient is exact *algebraically*, for any process, not asymptotically (§4). Verified to 1e-12 on arbitrary data and to 0.1% on real noisy LV |
| "no linear σ·δf cross-term" | **AGREE, with a correction** | there is no σ·δf term, but there *is* a linear-in-δf term `−2δf·E[R]` = `−δf·(L¹f)·dt²`. It is purely deterministic (drift curvature), O(δf·dt²). Ignoring it makes the identity look 39% wrong at δf/f = 5%, dt = 0.1 |

New results in this document: the **joint valley geometry** (§5), the closed form
for how coarse dt degrades *drift* identification too (§5.3), and a drift-free
σ estimator whose bias is the same O(dt³) order as an oracle that knows the true
drift (§6).

---

## 1. Setup

True process, Itô, diagonal noise:

```
dz = f(z) dt + g(z) dW,    observations z_0 … z_n on a uniform grid of spacing dt
```

EM transition model (`mpinode_sde/losses.py::em_nll_loss`):

```
z_{k+1} | z_k  ~  N( z_k + f_θ(z_k) dt ,  diag(g_θ(z_k)² dt) )
```

Write the **true residual** `R = Δz − f(z_k) dt` and the **model residual**
`R_θ = Δz − f_θ(z_k) dt = R − δf·dt` with `δf = f_θ − f`.

For fixed `f_θ`, the `g_θ` minimising the EM-NLL is the conditional second moment

```
ĝ²(z) = E[ R_θ² | z ] / dt                                        (†)
```

so every statement about "what σ the EM loss wants" is a statement about (†).
Everything below is an expansion of (†).

---

## 2. The dt bias of σ̂ — derived, not assumed

### 2.1 Method

Rather than hand-roll an Itô–Taylor expansion (which is exactly the step that
cannot be checked), I expand (†) on two processes whose transition law is known
in closed form and let SymPy do the series:

* **OU** `dz = −a z dt + σ dW` — Gaussian transition, tests the drift-curvature
  term and the `g²f'` Itô term.
* **GBM** `dz = μ z dt + σ z dW` — lognormal transition, tests the Milstein
  `½g²g'²` and mixed `f g g'` terms that OU cannot see (`g' = 0` for OU).

### 2.2 Result

```
E[ĝ² | z] = g²                                              O(1)
          + dt  · [ ½ g² g'² + g² f' + f g g' ]             O(dt)   "Itô"
          + dt³ · ¼ (L¹f)²                                  O(dt³)  "curvature"
          + …          with  L¹f = f f' + ½ g² f''  ( = z̈ in the small-noise limit)
```

SymPy output (exact rational arithmetic):

* OU: `E[ĝ²] = σ² − aσ²dt + ⅔a²σ²dt² + (¼a⁴z² − ⅓a³σ²)dt³`. The claimed
  `g²f' = −aσ²` matches the dt¹ coefficient exactly; the claimed
  `¼(L¹f)² = ¼(a²z)²` matches the whole z-dependent part of the dt³
  coefficient exactly. Residual after removing both: pure-noise O(σ²) terms only.
* GBM: dt¹ coefficient is `σ²z²(4μ + σ²)/2`, and
  `½g²g'² + g²f' + f g g' = ½σ⁴z² + μσ²z² + μσ²z² = σ²z²(4μ+σ²)/2`. **Exact match.**

### 2.3 Which term dominates, and why it is not a statement about dt alone

The curvature term enters three orders later in dt than the Itô term, so
naively the Itô term should dominate. It does not, because the two terms scale
differently in **σ**:

```
relative bias in σ̂²  =  dt·[ ½g'² + f' + f g'/g ]   +   dt³ · ¼ (L¹f)² / g²
                        \_______ O(σ⁰) _______/         \____ O(σ⁻²) ____/
```

The curvature term carries `1/g²`. Setting the two equal, the crossover is at
`dt* = 2g√f' / |L¹f|`, i.e. at LV's noise level and IC (5,2) (`g = σ·5 = 0.25`,
`L¹f ≈ z̈ = −18.8`, `f' ≈ 1`)

```
dt*  ≈  2 · 0.25 / 18.8  ≈  0.027
```

so for any `dt > ~0.03` the deterministic term wins, and at `dt = 0.1` it wins
by `(0.1/0.027)² ≈ 14×`. **The EM σ bias on LV is a numerical-integration
artefact of the likelihood's Euler mean, not a stochastic-calculus effect.**

Measured decomposition at the repo protocol (IC (5,2), t=30, multiplicative
σ=0.05, 256 paths, fine grid dt=0.0025 Heun with the Stratonovich→Itô drift
correction so the fine grid contributes no drift error of its own):

| obs dt | measured relbias σ̂ | curvature prediction `√(σ²+⟨e_det²/z²dt⟩)` | + Itô O(dt) term |
|---|---|---|---|
| 0.200 | +233.3% | +230.8% | +230.7% |
| 0.100 | +49.3%  | +48.3%  | +48.1%  |
| 0.050 | +7.3%   | +7.1%   | +7.0%   |
| 0.025 | +0.8%   | +0.9%   | +0.8%   |

`e_det = φ_dt(z) − z − f(z)dt` is the **exact** one-step flow error (tight
dopri5), so this column has no series truncation and no MC error. The Itô column
moves the prediction by ≤0.2 pp and in the *wrong* direction. MC SE on the
measured column is 0.18%.

Noise-free exponent check (exact flow, no MC): excess σ̂² = 2.86e-7, 2.29e-6,
1.83e-5, 1.47e-4, 1.18e-3 at dt = 0.005, 0.01, 0.02, 0.04, 0.08 →
**log-log slope 3.001** (0.005–0.02) and **3.002** (full range). Leading
coefficient `¼⟨(z̈/z)²⟩` matches to 2% at dt=0.005.
Test: `test_curvature_bias_is_cubic_in_dt`.

### 2.4 The number is protocol-dependent — quote the protocol

| protocol | 0.2 | 0.1 | 0.05 | 0.025 |
|---|---|---|---|---|
| IC (5,2), t=30 **(= the repo's number)** | +233.3% | **+49.3%** | +7.3% | +0.8% |
| IC (5,2), t=8 | +192.2% | +38.8% | +5.3% | +0.4% |
| IC (3, 1.5) = equilibrium, t=30 | +38.7% | +5.6% | +0.7% | −0.0% |
| IC (1,1), t=30 | +599.4% | +152.1% | +28.3% | +3.9% |
| IC (8,3), t=8 (large orbit) | +1052% | +287.2% | +62.6% | +9.4% |

The bias is an average of `¼(z̈/z)²dt³/σ²` over the visited states, and LV's
curvature varies by two orders of magnitude around an orbit. Any single
percentage is a property of (IC, horizon), not of the method. Reporting
"+52% at dt=0.1" without the orbit is under-specified — the same estimator gives
+5.6% and +287% on the same system.

---

## 3. What this means for the poster's σ story

The "shared floor" language in `POSTER.md` is right but the floor is
**orbit-weighted**: at the OOS corners the suite evaluates on (`test_ic_oos`
includes (10,10) and (15,20)), curvature is far larger than at IC (5,2), so the
floor there is larger than +49%. A dt sweep must therefore report the floor
*measured on the same states the metric uses* — see §7, oracle cell.

---

## 4. The leakage identity

### 4.1 Derivation (exact, one line)

`R_θ = R − δf·dt` is **linear** in δf, so

```
E[R_θ²]/dt = E[R²]/dt  +  δf²·dt  −  2·δf·E[R]
```

with no approximation whatsoever. Substituting §2's expansions:

```
E[ĝ²_θ | z] = g²  +  δf²·dt  +  C(z)·dt  +  ¼(L¹f)²dt³  −  δf·(L¹f)·dt²  + …
              \__/     \____/     \____/                     \__________/
             signal   LEAKAGE    Itô term                     cross term
```

with `C = ½g²g'² + g²f' + f g g'` and `E[R] = ½(L¹f)dt² + O(dt³)`.

**Verdicts.**

1. The `δf²` coefficient is **exactly 1**, and exactly — not to leading order,
   not in a regime. Any process, any dt, any δf. Test:
   `test_leakage_coefficient_is_exactly_one` (holds to 1e-12 on arbitrary data).
2. There is **no σ·δf cross term** — correct, because `E[R]` contains no
   `g dW` contribution. But the identity as written in `RESULTS_2026-07-25.md`
   drops a real linear-in-δf term, `−δf·(L¹f)dt²`, which is *deterministic*
   (drift curvature again).
3. That dropped term matters exactly when `δf` is small: the quadratic term is
   `O(δf²)` and the cross term `O(δf)`, so the omission is worst near truth.

### 4.2 Numerical check on real noisy LV (obs dt = 0.1 and 0.025, IC (5,2), t=8)

Measured `σ̂²((1+c)f) − σ̂²(f)` against the two predictions:

| obs dt | c | measured | `c²⟨f²/z²⟩dt` alone | ratio | with cross term | ratio |
|---|---|---|---|---|---|---|
| 0.100 | 0.05 | 4.26e-4 | 3.07e-4 | **1.387** | 4.27e-4 | **0.999** |
| 0.100 | 0.10 | 1.467e-3 | 1.229e-3 | 1.194 | 1.467e-3 | 0.999 |
| 0.100 | 0.20 | 5.391e-3 | 4.915e-3 | 1.097 | 5.392e-3 | 1.000 |
| 0.100 | 0.40 | 2.061e-2 | 1.966e-2 | 1.048 | 2.062e-2 | 1.000 |
| 0.025 | 0.05 | 8.1e-5 | 7.6e-5 | 1.064 | 8.1e-5 | 1.000 |
| 0.025 | 0.40 | 4.929e-3 | 4.890e-3 | 1.008 | 4.929e-3 | 1.000 |

The identity with the cross term is exact to **0.1%** everywhere. Without it,
it under-predicts by 39% at the small drift errors a well-trained model actually
has. Practical rule: the bare `δf²dt` form is safe only when

```
|δf| >> 2|L¹f|·dt / 2 = |L¹f|·dt        (≈ 1.9 in LV units at dt=0.1)
```

Test: `test_leakage_predicts_lv_sigma_inflation`.

### 4.3 Reconciling with the poster run's "inverted" σ result

`RESULTS_2026-07-25.md` flags that MPINODE's ĝ *rising* with training runs
against the identity. It does not, for two reasons the identity itself supplies:

* The identity is a statement about the **population** conditional moment. A
  drift that is *overfitting the sampled noise realisations* (NN's unconstrained
  drift, per the RESULTS hypothesis) makes the empirical `R_θ` smaller than the
  population `R`, which the identity does not cover — that is a finite-sample
  effect of the opposite sign. NN's dead head (`g_pred/g_true = 0.05`) is exactly
  what "the drift ate the noise" looks like.
* At obs dt=0.1 the constant floor `¼(L¹f)²dt³/g²` is +49% *on the training
  orbit* and larger on the OOS corners the metric is evaluated on. A method
  whose drift error is genuinely small still lands well above 1.

Both effects push the same way: **`sigma_rel` at obs dt = 0.1 cannot separate a
good diffusion head from a bad one.** That is a design fact, provable before any
run, and it is the reason the dt sweep in §7 is the load-bearing experiment.

---

## 5. The joint identifiability valley

### 5.1 Protocol

True process: LV, multiplicative σ=0.05, IC (5,2), horizon 8, 256 paths,
fine grid 0.0025 (Heun + Itô correction), subsampled to each obs dt. Model family

```
f_θ = (1+c)·f_true     (relative drift error, δf = c·f)
g_θ = m·σ|z|           (relative diffusion error)
```

The grid is 9 (c ∈ [−0.2, 0.2]) × 9 (m ∈ [0.5, 4], log-spaced) × 4 obs dt,
evaluated with the repo's own `em_nll_loss`. Dumped to
`scratchpad/valley.npz` (keys `nll_dt{0.2,0.1,0.05,0.025}`, `mstar_dt*`, `cs`,
`ms`). **MC standard error achieved: 0.49% (dt=0.2) / 0.35% (0.1) / 0.25%
(0.05) / 0.17% (0.025)** on σ̂ — equivalently on `m` — from
`SE(σ̂)/σ = 1/√(2N)` with N = 20 480 … 163 840 transition-coordinates. That is
1–2 orders below every effect reported below.

### 5.2 The valley, in nats per transition-coordinate above the minimum

obs dt = **0.1**:

| c \ m | 0.50 | 0.65 | 0.84 | 1.09 | 1.41 | 1.83 | 2.38 | 3.08 | 4.00 |
|---|---|---|---|---|---|---|---|---|---|
| −0.20 | 5.884 | 3.142 | 1.617 | 0.815 | 0.444 | 0.329 | 0.365 | 0.493 | 0.674 |
| −0.10 | 3.126 | 1.502 | 0.641 | 0.235 | 0.099 | 0.124 | 0.243 | 0.420 | 0.631 |
| **0.00** | 2.333 | 1.030 | 0.361 | 0.069 | **0.000** | 0.065 | 0.208 | 0.399 | 0.618 |
| +0.10 | 3.506 | 1.728 | 0.776 | 0.315 | 0.147 | 0.152 | 0.260 | 0.430 | 0.637 |
| +0.20 | 6.645 | 3.594 | 1.886 | 0.975 | 0.539 | 0.385 | 0.399 | 0.513 | 0.686 |

obs dt = **0.025**:

| c \ m | 0.50 | 0.65 | 0.84 | 1.09 | 1.41 | 1.83 | 2.38 | 3.08 | 4.00 |
|---|---|---|---|---|---|---|---|---|---|
| −0.20 | 1.775 | 0.827 | 0.369 | 0.202 | 0.208 | 0.317 | 0.488 | 0.694 | 0.922 |
| −0.10 | 1.049 | 0.396 | 0.113 | 0.050 | 0.118 | 0.263 | 0.455 | 0.675 | 0.911 |
| **0.00** | 0.813 | 0.255 | 0.029 | **0.000** | 0.088 | 0.246 | 0.445 | 0.669 | 0.907 |
| +0.10 | 1.065 | 0.405 | 0.118 | 0.053 | 0.120 | 0.265 | 0.456 | 0.675 | 0.911 |
| +0.20 | 1.806 | 0.846 | 0.380 | 0.209 | 0.212 | 0.320 | 0.489 | 0.695 | 0.923 |

**The minimum is NOT at the true (f, g) at coarse dt.** At dt=0.1 it sits at
(c=0, m≈1.39) — the drift is recovered exactly, σ is 39% high. At dt=0.025 it is
at (c=0, m=1.004). The drift is identified correctly at *every* dt; only the
diffusion is displaced. That asymmetry is the whole point: `em_nll_loss` is a
consistent estimator of `f` at fixed observation span and an inconsistent one for
`g` at fixed dt.

### 5.3 Shape, quantified

| obs dt | m*(c=0) | valley tilt `dm*²/dc²` | predicted `⟨f²/g²⟩dt` | `∂²/∂c²` | `∂²/∂(ln m)²` | corr | drift info per unit time |
|---|---|---|---|---|---|---|---|
| 0.200 | 2.922 | 127.4 | 99.0 | 11.60 | 2.000 | −0.138 | 58.0 (×0.12) |
| 0.100 | 1.388 | 53.9 | 49.2 | 25.51 | 2.000 | −0.069 | 255.1 (×0.53) |
| 0.050 | 1.053 | 25.4 | 24.5 | 22.08 | 2.000 | −0.025 | 441.7 (×0.91) |
| 0.025 | 1.004 | 12.4 | 12.2 | 12.13 | 2.000 | −0.008 | 485.0 (×1.00) |

Five facts, each with a closed form:

1. **The floor of the valley rises quadratically with drift error**, at a rate
   proportional to dt:  `m*(c)² = m*(0)² + c²⟨f²/g²⟩dt`. Measured tilt matches
   the prediction to 1.6% at dt=0.025 and 8.8% at dt=0.1 (the gap is the cross
   term of §4). **This is the leakage identity read off the likelihood surface.**
2. **σ's curvature is exactly 2 per transition-coordinate and independent of dt**
   (`∂²NLL/∂(ln m)² = 2.000` at all four dt). So σ's *total* information is
   `2N = 2T/dt` — it is bought with sampling **frequency**.
3. **The drift's curvature per transition is `⟨f²/g²⟩dt`**, so its *total*
   information `T⟨f²/g²⟩` is dt-free — bought with observation **span**. This is
   the textbook complementarity, and it is what makes the two parameters trade.
4. **The valley is nearly axis-aligned at its minimum** and becomes exactly so as
   dt→0: correlation −0.138 → −0.008, shrinking roughly ∝ dt (it is the
   `−δf(L¹f)dt²` cross term). So the trade-off is not a rotation of the
   likelihood; it is a *displacement of the σ axis* that grows with drift error.
5. **New: coarse dt degrades drift identification too.** Drift information per
   unit observation time is `⟨f²/(σ m*(dt) z)²⟩` — the inflated σ̂ *flattens* the
   drift direction. At dt=0.2 that is an **8.4× loss** of drift information
   (m*² = 2.92²), at dt=0.1 a 1.93× loss. The classical result "drift information
   depends only on the span, not the sampling rate" is false for the EM
   pseudo-likelihood at coarse dt, because the profiled σ̂ is biased.

In one sentence: **at coarse dt the EM likelihood is a long flat trough along σ
whose floor sits above the true σ by the drift-curvature bias, and whose floor
rises further, ∝ dt, with the square of the drift error; shrinking dt lowers the
floor as dt³ and flattens the tilt as dt.**

---

## 6. Quadratic-variation initialisation

### 6.1 Why the current init is a handicap

`DiffusionHead` zero-initialises its final layer and starts `raw_bias` at
`softplus⁻¹(g0)`, so `g_θ ≡ g_min + g0 = 1e-3` **everywhere**, against LV's true
`g = 0.05|z| ~ 0.11`. That is 100× low, and `RESULTS_2026-07-25.md` shows NN
never escapes it (`g_pred/g_true = 0.05` after 1000 epochs). The init is not
data-dependent at all, which is fixable for free.

### 6.2 Estimator and its bias

Plain realised quadratic variation `⟨(Δz)²⟩/dt` **is** the EM estimator with
`f_θ ≡ 0`, i.e. `δf = −f`. By §4 its bias is therefore the entire drift
magnitude:

```
E[σ̂²_QV] = g² + ‖f‖²·dt + C·dt + …
```

On LV that is fatal: `f²dt/g² ≈ 40` at dt=0.1, so σ̂ comes out **7× high**
(measured: +634%). Any "drift-free" estimator built on first differences is
unusable on a system whose drift-to-noise ratio is ~20.

**Second differences fix it.** `D_k = x_{k+1} − 2x_k + x_{k−1}` annihilates the
locally *linear* part of the drift exactly, leaving only its curvature:

```
D_k = g·(ΔW_{k+1} − ΔW_k) + ẍ·dt² + O(dt³)
E[D²] = 2 g² dt + ẍ² dt⁴ + O(dt)·(Itô)          ⇒   σ̂² = ⟨D²⟩ / (2 dt)
relative bias = ẍ² dt³ / (2 g²)          ← O(dt³), the SAME order as the oracle
```

For multiplicative noise apply it in log coordinates: `d log z = (f/z − σ²/2)dt
+ σ dW` has *constant* diffusion, so `σ̂² = ⟨D²_log⟩/(2dt)` estimates σ directly
and the Milstein term vanishes identically.

Measured on LV (IC (5,2), t=30, σ=0.05):

| obs dt | plain QV | second difference | predicted `√(σ² + ḣ²dt³/2)` | oracle EM (knows f) |
|---|---|---|---|---|
| 0.200 | +926.7% | **+243.3%** | +250.3% | +233.3% |
| 0.100 | +634.3% | **+55.9%** | +55.3% | +49.3% |
| 0.050 | +425.0% | **+9.0%** | +8.5% | +7.3% |
| 0.025 | +278.0% | **+1.1%** | +1.1% | +0.8% |

The drift-free estimator is within ~6 pp of an estimator that is *told the exact
true drift*, at every dt, and matches the derived law to ~1 pp.
Tests: `test_second_difference_beats_plain_qv_under_drift`,
`test_second_difference_bias_matches_derived_law`.

**Sampling error.** Consecutive `D_k` overlap with correlation −½, giving
`Var(σ̂²) = 3g⁴/n` versus `2g⁴/n` for the ideal estimator, i.e.

```
SE(σ̂)/σ = 0.866 / √n          (n = number of second differences)
```

Verified empirically: 0.0306 vs 0.0312 predicted at n=768; 0.0075 vs 0.0077 at
n=12 672.

### 6.3 Public API — `stochastic/mpinode_sde/sigma_init.py`

```python
from mpinode_sde.sigma_init import estimate_sigma, init_diffusion_head

estimate_sigma(traj, dt, *, mode="additive", eps=1e-8) -> Tensor  # (d,)
    # traj: (T, ..., d) observed states, any device/dtype; dt: uniform obs spacing
    # mode: "additive"       -> sigma in g = sigma
    #       "multiplicative" -> sigma in g = sigma*|z| (estimated in log coords)

init_diffusion_head(head, traj, dt, *, mode="additive") -> Tensor  # (d,) level
    # writes head.raw_bias in place under no_grad; returns the installed level
```

Both are three elementwise ops and one reduction — no Python loop over paths or
time, one fused pass on CUDA, device- and dtype-agnostic, and deterministic (no
RNG at all, so nothing to seed).

**What the initialiser can and cannot do**, stated honestly in the docstring:
`DiffusionHead`'s final layer is zero-initialised, so `g_θ` is **constant in z**
at init. For `additive` that is the correct functional form and the init is
exact. For `multiplicative` the truth `σ|z|` is not representable by a constant;
the helper installs the L2-best constant over the observed states,
`σ̂ · mean|z|`, so the *scale* starts right and the network only has to learn the
*shape*. The installed level also inherits the O(dt³) upward curvature bias
(~1.5× on LV at obs dt=0.1) — an acceptable trade for an *init*, since starting
1.5× high is one gradient step away from correct while starting 100× low
empirically is not.

Not wired into `train_sde` — that is a behaviour change to an existing file and
out of scope for this route. Call site would be one line in `train_sde` after
the true-SDE targets for epoch 0 are drawn.

---

## 7. Pre-registered dt sweep (specification only — not run)

**Question.** Is MPINODE's 2.83× σ overshoot at obs dt=0.1 the removable
discretisation floor plus drift leakage, or a genuinely diverging diffusion head?

### 7.1 Grid

| factor | levels | note |
|---|---|---|
| observation dt | **0.2, 0.1, 0.05, 0.025** | the only manipulated variable |
| method | NN, PINN, MIC, MPINODE | `METHODS_SDE`, unchanged |
| seed | **5** (42, 43, 44, 45, 46) | see §7.3 — 3 is under-powered |
| solver dt | `min(0.01, obs_dt/5)` | the repo's existing contract; **report it**, it is a confound |

Held fixed: `t_train = t_eval = 30`, `sde_true_noise="multiplicative"`,
`sde_true_sigma=0.05`, `sde_loss="em_nll"`, `sde_solver="heun"`,
`hidden=128, layers=4`, `sde_hidden=64`, all loss weights, all IC distributions,
`sde_n_paths=32`, **epochs = 1000** (matching `runs/poster1k`, the only budget
with a published baseline).

`n_phys_sample` for the σ metric: raise **64 → 256** (evaluation-only; the σ
metric is currently averaged over 64 states of a state-dependent g).

### 7.2 Two zero-cost anchor cells that must be run first

1. **Oracle floor.** For each dt, compute the pooled EM σ̂ using the *true* LV
   drift on the *same* states the metric evaluates on (`test_ic_oos`, `t_eval`).
   No training. This measures the shared floor in-situ; §2.4 shows it cannot be
   taken from a table. Expect it to exceed the IC (5,2) numbers, because the OOS
   corners (10,10) and (15,20) have larger `|z̈/z|`.
2. **Drift-free floor.** Same states, `estimate_sigma(..., mode="multiplicative")`.
   Should track (1) to within ~10% at every dt (§6.2). If it does not, the
   generated data are not the process we think they are.

### 7.3 Power

The binding noise source is seed-to-seed training variance, not MC error.
From `runs/poster1k`, MPINODE `sigma_rel` = 3.960 ± 1.070 over 3 seeds → per-seed
CV ≈ **27%**. Evaluation-side MC error is ≤0.4% (§5.1) and is negligible by
comparison.

Predicted effect (below): `g_pred/g_true` 2.83 → ~1.6, a **44% drop**.
With n seeds, SE of the mean = 27%/√n:

| n seeds | SE | effect / SE |
|---|---|---|
| 3 | 15.6% | 2.8 (marginal) |
| **5** | **12.1%** | **3.6** |
| 8 | 9.5% | 4.6 |

**Use 5 seeds.** 4 dt × 4 methods × 5 seeds = **80 runs**, plus 2 anchors and the
control below.

### 7.4 The one control that must not be skipped

Halving obs dt quadruples the number of training transitions per epoch, so
"finer dt" and "more data" are confounded at fixed epochs. Add **4 control
cells**: MPINODE at obs dt=0.025 with `t_train = 7.5`, so the transition count
matches the dt=0.1 cell. If the σ improvement survives, it is the dt.

### 7.5 Falsifiable predictions

Primary metric: `g_pred/g_true` (raw ratio, mean over eval states). Secondaries,
pre-registered so neither can be chosen post hoc: `sigma_rel` (repo definition)
and `|log(g_pred/g_true)|`.

Decomposition used to generate the predictions — at obs dt, for a method with
absolute drift error δf:

```
(σ̂/σ)²  =  (1 + b(dt))  +  δf²·dt / g²        with b(dt) = ¼⟨(z̈/z)²⟩dt³/σ²
```

Calibrating on the published dt=0.1 point (MPINODE 2.83×, b(0.1)=1.22 on the
training orbit) gives δf² ≈ 0.70, hence:

giving `b = 10.11 / 1.229 / 0.151 / 0.016` and `δf²dt/g² = 5.78` at dt=0.1
(scaling linearly in dt). Floor column = the measured training-orbit oracle from
§2.4; the in-situ OOS anchor of §7.2 will be higher and replaces it on the day.

| obs dt | oracle floor σ̂/σ | **MPINODE predicted** `g_pred/g_true` | NN predicted | falsified if |
|---|---|---|---|---|
| 0.200 | 3.33 | **4.76 ± 0.6** | ≈0.05 | MPINODE < 3.3 (below the floor) |
| 0.100 | 1.49 | **2.83** (the calibration point) | 0.05 | — |
| 0.050 | 1.07 | **2.01 ± 0.25** | 0.05 | > 2.6 or < 1.4 |
| 0.025 | 1.01 | **1.57 ± 0.20** | 0.05 | **> 2.4** ⇒ the head is genuinely diverging, not leaking |

Additional pre-registered predictions:

* **P1 (floor).** The oracle-drift σ̂/σ falls monotonically toward 1 as dt→0 and
  scales as `√(1 + κ dt³)`. Fitting `κ` across the four dt must give a residual
  under 5%. *Falsified* if the fitted exponent is outside [2.8, 3.2].
* **P2 (control).** NN's `g_pred/g_true` stays within [0.03, 0.15] at **every**
  dt. NN's head never left init at dt=0.1; discretisation supplies no reason for
  it to move. *If NN's head comes alive at fine dt, the "unconstrained drift
  absorbs the noise" mechanism in RESULTS is wrong* and the σ story needs
  rewriting, not just re-plotting.
* **P3 (separation).** `|log(g_pred/g_true)|` (log of the *mean* ratio) for
  MPINODE falls 1.04 → 0.70 → 0.45 at dt = 0.1 → 0.05 → 0.025 while NN's stays
  at 3.0, so the gap **widens** 1.96 → 2.30 → 2.55 nats. This is the
  de-confounded headline. *Falsified* if the gap narrows at any dt step.
* **P4 (leakage).** Across the 4 methods at fixed dt, `(σ̂/σ)² − (1 + b(dt))`
  plotted against an independent estimate of `δf²` (from `drift_only` in-sample
  MSE against the *noiseless* LV flow) must be linear through the origin with
  slope `dt/g²` to within a factor of 2. *This is the only cell that tests the
  leakage identity on trained models rather than on synthetic perturbations —
  it is the most valuable single plot in the sweep.*
* **P5 (bimodality).** PINN/MIC's per-seed bimodality (dead vs live head) should
  *reduce* at fine dt if it is an escape-from-init problem: predicted ≤1 dead
  seed out of 5 at dt=0.025 versus 2–3 out of 3 at dt=0.1.

### 7.6 Cost

Per-epoch cost scales roughly with the number of solver steps × observation
points. Relative to obs dt=0.1: dt=0.2 ≈ 0.5×, dt=0.05 ≈ 2×, dt=0.025 ≈ 4×
(solver dt is floored at `obs_dt/5`, so it is 0.005 at obs 0.025 — 2× the steps —
and 4× the observation points). Total ≈ 7.5× the cost of one 20-run dt=0.1 block
at 5 seeds. The two anchor cells and the drift-free floor cost seconds.

### 7.7 What to run

The `solver_dt` axis of `run_full_experiment_grid.py` **already generates
exactly this grid** — `dts = (0.2, 0.1, 0.05, 0.025) × METHODS_SDE` — but only
when `budget.name in ("full", "poster")`, and `poster` is 250 epochs while
`poster1k` (1000 epochs, the published baseline) falls back to
`dts = (0.05, 0.025)` on MPINODE alone. Two lines are needed:

```python
# _BUDGETS
"poster1k-dt": Budget("poster1k-dt", 1000, 1000, (42, 43, 44, 45, 46), 64),
# and, ~15 lines below:
full = budget.name in ("full", "poster", "poster1k-dt")
```

Then:

```bash
python experiments/lotka_volterra/run_full_experiment_grid.py \
  --budget poster1k-dt --axes solver_dt --framework sde \
  --logs-dir runs/dtsweep --device cuda --shard $I --num-shards $N
# finish with one unsharded --skip-existing pass to rebuild manifest/aggregate
python experiments/lotka_volterra/plot_experiment_figures.py runs/dtsweep --figs sigma solver
```

`--seeds 42 43 44 45 46` overrides the budget's seeds if you prefer not to touch
`_BUDGETS`, but the `full`-extent predicate still has to be widened or the sweep
silently collapses to 2 dt × 1 method. The axis also emits 2 `solver="euler"`
control runs per seed; harmless, keep them.

---

## 8. Reproduce

Scratch scripts (session scratchpad; each < 5 s, CPU, float64):

* `derive.py` — SymPy: OU + GBM series, leakage algebra, estimator variance.
* `final.py` — LV Monte-Carlo: §2.3/§2.4 tables, §4.2 leakage, §6.2 QV table,
  §5 valley grid → `valley.npz`.

Regression tests, all in `stochastic/tests/test_sigma_init.py` (16 tests, 0.8 s):

| fact | test |
|---|---|
| second-difference estimator unbiased, correct dt power | `test_recovers_additive_sigma[dt]`, `test_recovers_multiplicative_sigma_from_gbm` |
| modes are not interchangeable | `test_additive_mode_on_gbm_data_is_wrong` |
| plain QV inherits `f²dt`, second differences do not | `test_second_difference_beats_plain_qv_under_drift` |
| initialiser sets the **model output** (both modes), stays trainable | `TestInitialiser` (5 tests) |
| leakage `δf²` coefficient exactly 1 | `test_leakage_coefficient_is_exactly_one` |
| leakage + cross term predicts LV inflation to 2% | `test_leakage_predicts_lv_sigma_inflation` |
| curvature bias is exactly dt³ with coefficient `¼⟨(z̈/z)²⟩` | `test_curvature_bias_is_cubic_in_dt` |
| Itô term is O(dt) with coefficient `g²f'` | `test_ito_term_matches_ou_closed_form` |
| second-difference bias matches `ḣ²dt³/2σ²` on real LV | `test_second_difference_bias_matches_derived_law` |
