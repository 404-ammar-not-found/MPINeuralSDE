# Verification of `docs/sde_stochastic_math.md`

Independent symbolic (SymPy) + numerical (NumPy/SciPy, seeded Monte-Carlo via
Euler–Maruyama) verification of Claims 1–9. Each claim is attacked
adversarially — the first goal is to *falsify* it.

Systems used (defaults): LV drift `f(x,y)=(1.5x - x y, x y - 3y)`,
`H=δx-γln x+βy-αln y` with `α=1.5,β=1,γ=3,δ=1`. Additive true SDE
`dz=f dt+σ dW` (σ const), multiplicative `g=σ|z|`.

Scratch scripts: `scratchpad/{symbolic.py, numeric.py, numeric2.py, numeric3.py, numeric4.py}`.
Symbolic run in exact arithmetic; MC in float64.

## Summary table

| # | Claim (one line) | Verdict | Key evidence |
|---|------------------|---------|--------------|
| 1 | Itô=Stratonovich for additive noise (correction = 0) | **CONFIRMED** | ∂ of constant σ = 0 exactly |
| 2 | Multiplicative correction = ½σ²zᵢ, non-negligible | **CONFIRMED** | ½·σ|z|·∂(σ|z|)=½σ²z exactly; =0.005 at σ=0.1,z=1 (0.5% of unit state) |
| 3 | Mean-path correction is O(σ²); ODE ≤1e-2 proxy over training horizon | **CONFIRMED-WITH-CAVEAT** | order slope **1.998**≈2 ✓; but ≤1e-2 bound **fails** over t_train=30 (rel err ≈26%, ~8% paths blow up); holds only for T≲4 |
| 4 | MC mean unbiased, mean-path MSE ∝ 1/M | **CONFIRMED** | log-log slope **−1.031**≈−1 |
| 5 | `em_nll_loss` = independent-Gaussian NLL | **CONFIRMED** | symbolic diff = 0; code vs SciPy matches to 9e-6 (float32) |
| 6 | True drift minimises E[NLL] | **CONFIRMED** | NLL(true) strictly < all 10 perturbations; symmetric in ±c |
| 7 | Diffusion recovery, O(Δt) bias, ĝ²→σ² | **CONFIRMED** | OU intercept 0.01000=σ²; LV ĝ²→σ², 2.8% bias at Δt=0.01 |
| 8 | LV H is deterministic invariant; Itô drift O(σ²) | **CONFIRMED** | ∇H·f=0 exactly; Itô drift=(σ²/2)(γ/x²+α/y²)≠0, O(σ²) |
| 9 | `sigma_rel` scale-correct, well-posed | **CONFIRMED** | reduces to ‖g_θ−σ‖₁/(dσ); =0 iff exact; finite ∀σ>0 |

**Bottom line:** 8 of 9 fully confirmed. Only **Claim 3** carries a caveat — its
*order* claim (O(σ²)) is correct, but its *magnitude* sub-claim ("ODE is a
≤1e-2 relative proxy for E[z(t)] over the training horizon") is false for the
default training horizon `t_train=30`, where phase diffusion drives the
stochastic mean ~26% away from the ODE and ~8% of paths escape to infinity.

---

## Claim 1 — Itô = Stratonovich for additive noise

**Formalization.** For diagonal Σᵢᵢ=gᵢ(z), the Stratonovich→Itô drift correction
is cᵢ=½·gᵢ·∂_{zᵢ}gᵢ. For additive noise gᵢ=σ (constant), claim: cᵢ≡0 ∀i.

**Symbolic.** ∂σ/∂x = ∂σ/∂y = 0, so ½·σ·∂σ/∂zᵢ = **0** exactly (SymPy). The
Heun/Stratonovich reading therefore integrates the intended Itô SDE with zero
drift bias.

**Numerical.** N/A (exact zero; no finite-precision experiment can add
information beyond the symbolic proof).

**Falsification attempts.** Differentiated the constant in each coordinate; also
checked the multiplicative case (Claim 2) gives a *non*-zero result, confirming
the machinery is not trivially returning zero.

**Verdict: CONFIRMED.**
Reproduce: `.venv/bin/python scratchpad/symbolic.py`

---

## Claim 2 — Multiplicative correction is non-zero

**Formalization.** For g_i=σ|zᵢ|, zᵢ>0, the correction ½·gᵢ·∂_{zᵢ}gᵢ = ½σ²zᵢ,
claimed non-negligible at σ=0.1, z∼O(1).

**Symbolic.** With zᵢ>0, |zᵢ|=zᵢ: ½·(σzᵢ)·∂_{zᵢ}(σzᵢ) = ½σ²zᵢ. SymPy:
`simplify(correction − ½σ²zᵢ) = 0`. Exact.

**Numerical.** At σ=0.1, zᵢ=1: correction = **0.005**.

**Falsification attempts / caveat.** The exact algebraic form is unimpeachable.
The qualitative word "non-negligible" is a judgment call: 0.005 is 0.5% of a
unit state and ~0.3% of the drift magnitude αx=1.5 — small per step, but it is a
*systematic* drift bias that accumulates over the long (t=30) horizon and, unlike
noise, does not average out. The claim's operative content (correction ≠ 0,
grows with σ² and z, hence multiplicative is not the default) is correct.

**Verdict: CONFIRMED.**
Reproduce: `.venv/bin/python scratchpad/symbolic.py`

---

## Claim 3 — Mean-path correction is O(σ²)

**Formalization.** Two sub-claims: (a) `E[z](t) − z_ODE(t) = O(σ²)`;
(b) at σ=0.05 the ODE is a ≤1e-2 *relative* proxy for `E[z(t)]` over the
training horizon.

**Symbolic.** Taking E of the Itô SDE and using the bilinear LV drift,
`d/dt E[z] = f(E[z]) + (−β·Cov, +δ·Cov)ᵀ`; the covariance moment ODE is forced
only by the diffusion, so Cov=O(σ²). (Structure confirmed by hand; the *order*
is tested numerically below.)

**Numerical — sub-claim (a), CONFIRMED.** MC over antithetic + common-random-number
ensembles (M=8000, dt=0.002, T=8, IC=(1,1)), comparing the SDE mean to the
**sigma=0 deterministic-Euler baseline at the same dt** (this isolates the
stochastic correction from the integrator's O(dt) discretization error, which
otherwise dominates at small σ and masks the true scaling):

```
σ=0.01 max|Δmean|=1.598e-2
σ=0.02          =6.402e-2
σ=0.03          =1.442e-1
σ=0.04          =2.559e-1
σ=0.05          =3.976e-1
log-log slope = 1.998   (expected 2)   → O(σ²) CONFIRMED
```

(An earlier naive comparison against the accurate ODE gave a spurious slope ≈0.5
because the Euler discretization error is σ-independent and dominates at small σ
— a measurement artifact, documented in `scratchpad/numeric2.py`.)

**Numerical — sub-claim (b), REFUTED at the default horizon.** Pure stochastic
mean deviation (vs Euler baseline, σ=0.05, so discretization removed):

```
T= 3.0  time-avg-rel=2.5e-3  max-rel=8.0e-3   (≤1e-2 ✓)
T= 5.0  time-avg-rel=5.0e-3  max-rel=1.7e-2
T=10.0  time-avg-rel=3.5e-2  max-rel=1.8e-1
T=30.0  time-avg-rel=2.6e-1  max-rel=1.3e0 , and 8.4% of paths → ∞
```

Over the actual `t_train=30` (many LV periods) phase diffusion decoheres the
ensemble; the stochastic mean sits ~26% away from the ODE and ~8% of paths blow
up (additive noise breaks LV positivity). The ≤1e-2 bound holds only for short
horizons, T≲4.

**Falsification attempts.** Swept σ∈{0.01…0.05}; horizons T∈{1,2,3,5,10,30};
isolated stochastic vs discretization; used antithetic variates to kill the O(σ)
MC term and CRN to reduce variance. The O(σ²) order survives every probe; the
1e-2/training-horizon magnitude claim does not.

**Verdict: CONFIRMED-WITH-CAVEAT.** The O(σ²) scaling is proven (slope 1.998).
The doc's ≤1e-2-over-training-horizon proxy statement is false for `t_train=30`
and should be restricted to short horizons — or dropped, since §3 already
mandates MC-mean comparison rather than trusting the ODE proxy.
Reproduce: `.venv/bin/python scratchpad/numeric3.py` and `.../numeric4.py`

---

## Claim 4 — MC mean unbiased, error O(M^{-1/2})

**Formalization.** Mean-path MSE between two independent M-path ensembles of the
*same* process ∝ 1/M (since Var(z̄_M)=Var(z)/M, and E‖ā−b̄‖² = 2Var(z)/M).

**Numerical.** Additive LV σ=0.05, T=5, dt=0.005; 20 independent ensemble pairs
per M, averaged:

```
M= 16  MSE=5.519e-3
M= 32  MSE=2.776e-3
M= 64  MSE=1.188e-3
M=128  MSE=5.236e-4
M=256  MSE=3.567e-4
log-log slope = −1.031   (expected −1)
```

**Falsification attempts.** Averaged over 20 seed-pairs to suppress estimator
noise on the MSE itself; slope stable at −1.03 across the decade M∈[16,256].
Unbiasedness of the sample mean is definitional and holds by construction of the
i.i.d. draws.

**Verdict: CONFIRMED.**
Reproduce: `.venv/bin/python scratchpad/numeric.py` (Claim 4 block)

---

## Claim 5 — Loss = independent-Gaussian NLL

**Formalization.** `em_nll_loss` = mean over transitions & coords of
−log N(z_{k+1}; z_k+f_θΔt, g_θ²Δt).

**Symbolic.** SymPy: the per-coordinate formula
`½[(Δz−fΔt)²/(g²Δt) + log(2π g²Δt)]` minus the standard Gaussian NLL with
μ=z_k+fΔt, s=g√Δt reduces to **0** (`expand_log(force=True)`).

**Numerical (against the real code).** Fed a constant-drift/diffusion field into
the actual `mpineuralode.sde.losses.em_nll_loss` (T=40, dt=0.1) and compared to
`−scipy.stats.norm.logpdf` summed over coords: **|Δ| = 9.3e-6** (float32 jax).
Pure-NumPy formula vs SciPy: **2.8e-14** (float64, machine precision).

**Caveat (documented, negligible).** The code adds `var_eps=1e-10` to the
variance (a numerical floor). At LV scales g²Δt=σ²Δt=2.5e-5, so var_eps/var=4e-6
— negligible. It only matters if g²Δt collapses to ~1e-10.

**Falsification attempts.** Random non-constant g,f; verified the var_eps floor
is the *only* deviation from the exact Gaussian NLL and quantified it.

**Verdict: CONFIRMED.**
Reproduce: `.venv/bin/python scratchpad/symbolic.py`; code check inline in report.

---

## Claim 6 — True drift lowers the NLL

**Formalization.** For data from the true SDE with fixed g, E[NLL] over drifts is
minimised at f_θ=f_true.

**Symbolic sketch.** Substituting Δz=f_trueΔt+σ√Δt·ξ into the quadratic term,
E[(Δz−f_θΔt)²]=σ²Δt+(f_true−f_θ)²Δt², so E[NLL]=const+
(Δt/2g²)(f_true−f_θ)² — a non-negative quadratic in f_θ, zero-slope at f_θ=f_true.

**Numerical.** Additive LV σ=0.05, dt=0.005, T=8, 400 finite paths. NLL(true)=
−4.2263; every perturbation raises it:

```
drift×0.70:-2.633  ×0.85:-3.828  ×0.95:-4.182  ×1.05:-4.182  ×1.15:-3.828  ×1.30:-2.632
f+0.1z:-4.147  f+0.2z:-3.909  f−0.1z:-4.147  f−0.2z:-3.910   (all > −4.2263)
```

The ×0.95/×1.05 pair (and ±0.1z pair) give near-identical NLL — the hallmark of
a symmetric quadratic minimum at f_θ=f_true.

**Falsification attempts.** Multiplicative and additive perturbations, both
signs, small and large; none beat the true drift.

**Verdict: CONFIRMED.**
Reproduce: `.venv/bin/python scratchpad/numeric2.py` (Claim 6 block)

---

## Claim 7 — Diffusion recovery with O(Δt) bias

**Formalization.** ĝ²=⟨(Δz−fΔt)²⟩/Δt satisfies ĝ²=σ²+O(Δt); ĝ²→σ² as Δt→0.

**Numerical — OU control (clean, matches guarded test).** dz=−z dt+0.1 dW,
fine-grid (Δt_fine=5e-4) simulated then subsampled so the drift-integral
discretization is genuine:

```
Δt=0.005 ĝ²=0.009950   Δt=0.010 ĝ²=0.009899
Δt=0.020 ĝ²=0.009802   Δt=0.040 ĝ²=0.009606
linear fit ĝ² = −0.0098·Δt + 0.009998    intercept ≈ σ²=0.01 ✓, bias linear
```

**Numerical — LV target.** Additive LV σ=0.05 (σ²=0.0025), fine-grid subsampled:

```
Δt=0.0025 ĝ²=0.002500   Δt=0.005 ĝ²=0.002508
Δt=0.010  ĝ²=0.002574   Δt=0.020 ĝ²=0.003093
small-Δt linear fit ĝ² = 0.035·Δt + 0.00234   (intercept 6% of σ²)
```

ĝ²→σ² as Δt→0. At the doc's `sde_dt=0.01` the bias is 0.00257 vs 0.0025 = **2.8%**
— "small but real," exactly as the doc states; do not coarsen. Note: for LV the
bias is O(Δt) *to leading order* but the state-dependent higher-order terms grow
superlinearly by Δt≳0.02 (ĝ²=0.0073 at Δt=0.04), so "O(Δt)" describes only the
small-step regime.

**Falsification attempts.** Used EM data naively first (gives ĝ²=σ²Δt exactly by
construction — no discretization bias, a trap); switched to fine-grid+subsample
so the drift-integral error is real. Confirmed both intercept=σ² and linear
leading bias on the clean OU case.

**Verdict: CONFIRMED.**
Reproduce: `.venv/bin/python scratchpad/numeric3.py` (Claim 7 block)

---

## Claim 8 — LV Hamiltonian is a deterministic invariant; Itô drift O(σ²)

**Formalization.** ∇H·f_LV=0 (exact); under the SDE, Itô adds bounded-variation
drift ½Σᵢgᵢ²∂²_{zᵢ}H = O(σ²), non-zero.

**Symbolic.** H=δx−γln x+βy−αln y. ∇H=(δ−γ/x, β−α/y). SymPy:
`simplify(∇H·f_LV) = 0` **exactly**. Second derivatives ∂²H/∂x²=γ/x²,
∂²H/∂y²=α/y². For additive noise the Itô correction is
**½σ²(γ/x² + α/y²)** — manifestly O(σ²) and non-zero for finite x,y>0.

**Numerical.** Not required for the exact algebraic identity; the σ² order of the
leakage is corroborated by Claim 3's slope-2 result on the same additive LV SDE.

**Falsification attempts.** Kept α,β,γ,δ symbolic (positive) so the cancellation
is not a numerical coincidence at the defaults; checked the correction is a sum
of strictly positive terms (leakage sign is definite, not accidentally zero).

**Verdict: CONFIRMED.**
Reproduce: `.venv/bin/python scratchpad/symbolic.py` (Claim 8 block)

---

## Claim 9 — `sigma_rel` is scale-correct and well-posed

**Formalization.** With g_true≡σ (additive), `sigma_rel` = mean_z ‖g_θ(z)−σ‖₁ /
(‖σ‖₁+ε) reduces to a dimensionless relative error, =0 iff g_θ≡σ on 𝒵, finite
∀σ>0.

**Symbolic.** For d=2, g_true=(σ,σ): ratio = (|g₁−σ|+|g₂−σ|)/(2σ). SymPy:
substituting g₁=g₂=σ gives **0**; the numerator is a sum of absolute values
(≥0, =0 iff each gᵢ=σ); denominator 2σ>0 ∀σ>0, so the ratio is finite and
non-negative. The ε in code only guards σ=0 (correctly yielding the documented
NaN/undefined case when there is no true noise).

**Numerical.** N/A (closed-form; no floating-point ambiguity beyond the ε guard).

**Falsification attempts.** Checked =0 iff exact and finiteness at the σ→0⁺
boundary (where ε prevents division blow-up, matching the "NaN when no true
noise" spec).

**Verdict: CONFIRMED.**
Reproduce: `.venv/bin/python scratchpad/symbolic.py` (Claim 9 block)

---

## Caveats & untested surface

- **Claim 3(b)** is the one real problem — see below.
- Claim 2's "non-negligible" is qualitative; verified only the exact form and one
  magnitude point (0.005 at σ=0.1,z=1).
- MC claims used direct Euler–Maruyama, not the repo's diffrax Heun solver; the
  *mathematical* claims (order in σ, 1/M, Δt bias) are solver-agnostic and were
  tested at the EM level where the pseudo-likelihood is defined.
- Claim 7's LV bias verified for σ=0.05 only; the leading-O(Δt) statement is a
  small-step statement (breaks down by Δt≈0.04).
- Did not train an actual network — Claims 6/7 test the *loss landscape*
  (population objective), which is the mathematical content; whether SGD reaches
  the minimum is a separate, empirical question.

## Suggested regression protection

- Add a deterministic SymPy check `∇H·f_LV == 0` (Claim 8) and the additive-noise
  correction `== 0` (Claim 1) to a math-facts test.
- The existing `test_em_nll_matches_independent_gaussian_logpdf`,
  `test_em_nll_prefers_true_drift`, `test_em_nll_recovers_ou_diffusion` already
  guard Claims 5/6/7 — keep them.
