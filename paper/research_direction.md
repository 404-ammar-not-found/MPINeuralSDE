# Strengthening the direction: from "MPINODE + noise" to a real contribution

*Working strategy note. Companion to `stochastic_mpinode.tex`. The current draft
is honest but incremental; this document is about how to make it a research
direction reviewers can't file under "obvious extension."*

---

## 1. Honest diagnosis of where we are

The current story is: *we bolted a diffusion head onto MPINODE, and the physics
residual happened to help σ recovery.* Three problems with that framing:

1. **It reads as an extension, not a contribution.** "Method X, now with SDEs"
   is a workshop poster at best. The novelty budget is spent on plumbing.
2. **The one interesting result is stated as a side effect** ("as a side
   effect"). Side effects don't get cited. Mechanisms do.
3. **It's confounded and under-powered** — single seed, single system, 300
   undertrained epochs, and the σ numbers are polluted by the EM Δt-bias we
   ourselves documented. A reviewer kills this in one line.

But buried inside it is something with a spine. The finding "a prior that
touches *only the drift* improves the *diffusion* estimate" is, when you take it
seriously, a statement about **identifiability** — and identifiability results
are what turn an engineering paper into a science paper.

---

## 2. The reframe: physics priors resolve drift–diffusion confounding

**Stop selling "MPINODE for SDEs." Sell this:**

> In finite-sample identification of a stochastic dynamical system, systematic
> drift error is *absorbed into the estimated diffusion*. Drift and diffusion
> are statistically confounded at any finite observation step. A physics prior
> on the drift is a principled — and quantifiable — way to break that
> confounding, yielding calibrated noise estimates where a purely data-driven
> Neural SDE cannot.

This reframe changes the paper's category:

| | current framing | reframed |
|---|---|---|
| **claim type** | "our method scores better" | "here is a bias mechanism, its theory, and its fix" |
| **generality** | Lotka–Volterra | any SDE-ID problem |
| **novelty wedge** | physics-informed + SDE (crowded) | physics-informed *identifiability of the noise* (empty) |
| **failure it explains** | none | why flexible Neural SDEs mis-estimate noise |
| **stakes** | lower MSE | wrong uncertainty, wrong rare-event probabilities |

The literature has Neural SDEs (Li, Kidger), latent SDEs, SDE-GANs, and classical
SDE pseudo-likelihood ID (Aït-Sahalia, Elerian). Physics-informed ML is huge. The
**gap nobody sits in**: using a physics prior *specifically as a de-confounder
for the diffusion term*. That is the wedge — narrow, defensible, and ours.

---

## 3. The theoretical backbone we can actually prove

The whole reframe stands or falls on one clean fact. With EM pseudo-likelihood,
the diffusion pseudo-MLE at a state is
$$\hat g^2(z_k) = \tfrac1{\Delta t}\big\langle(\Delta z - f_\theta(z_k)\Delta t)^2\big\rangle .$$
Substitute $\Delta z = f_{\text{true}}\Delta t + \sigma\sqrt{\Delta t}\,\xi + (\text{curvature }O(\Delta t^2))$ with a misspecified drift $f_\theta=f_{\text{true}}+\delta f$. The cross term $\propto \mathbb E[\xi]=0$ drops, leaving the **leakage decomposition**:
$$
\boxed{\;\mathbb E[\hat g^2] = \underbrace{\sigma^2}_{\text{true}} + \underbrace{\|\delta f\|^2\,\Delta t}_{\text{drift-error leakage}} + \underbrace{O(\Delta t)\ \text{curvature}}_{\text{discretisation floor}}\;}
$$

Why this is the paper (all three now verified — SymPy + Monte-Carlo, see
appendix):

- **Quadratic in drift error, coefficient exactly 1** — halving drift error
  quarters the diffusion leakage. Proven: the coefficient of $\delta f^2$ at
  $O(\Delta t)$ is exactly $1$. That is a *strong*, non-obvious dependence, and
  it explains why a drift prior has an outsized effect on σ.
- **No linear cross-term** — the Brownian-increment × drift-error term is
  *exactly zero* in expectation (proven: $\partial_{\delta f}\mathrm{Var}(R)=0$).
  So there is no $\pm\delta f\,\sigma$ contribution; the leakage is purely the
  quadratic term.
- **Sign-definite at leading order** — the $\|\delta f\|^2\Delta t$ term is
  $\geq 0$: to leading order drift error can *only inflate* the noise estimate.
  This *matches the data*: NN/MIC overshoot (σ_rel 0.96–0.97), never undershoot.
  **Caveat (verified):** at $O(\Delta t^2)$ a $\delta f$-linear
  *drift-curvature* term (not a Brownian term) can slightly *deflate* the
  estimate, but only in a tiny window $|\delta f|\lesssim |f'||f|\,\Delta t$ —
  irrelevant for the large-$\delta f$ data-driven methods, and vanishing as
  $\Delta t\to 0$. State it; it doesn't weaken the story.
- **Separates the two biases** — the discretisation term $C(z_k)\,\Delta t$
  ($=\sigma^2 f'(z_k)\Delta t$, δf-*independent*; empirically the LV-multiplicative
  floor is $\approx 0.52$ at Δt=0.1) is what a prior *cannot* touch; the
  $\|\delta f\|^2\Delta t$ leakage is what it *can*. This cleanly explains why
  physics methods (0.73–0.78) approach the floor while data-driven methods (0.96)
  sit above it. Note $C$'s sign is system-dependent (negative for additive OU,
  positive for LV-multiplicative) — a point to state precisely per system.

---

## 4. The killer experiment: make the mechanism *causal*, not correlational

Right now we have four points (NN/MIC/PINN/MPINODE) and a plausible story. That
is correlation. **Turn it into a causal dose–response curve:**

- **λ_phys sweep.** Fix everything, sweep the physics-residual weight
  $\lambda_{\text{phys}} \in \{0, 10^{-2}, 10^{-1}, 1, 10\}$ on a *single* model,
  and plot σ_rel vs λ_phys. Theorem 1 predicts σ_rel should *decrease
  monotonically* toward the 0.52 floor as the prior tightens the drift. **A
  monotone dose–response curve is the single most convincing figure the paper
  can have** — it shows the drift prior *causes* the diffusion improvement, on
  one architecture, killing the "it's just a different model" objection.
- **Drift-injection validation of Theorem 1.** Inject a *known* constant drift
  error δf, hold the diffusion head at truth, and verify $\hat g^2-\sigma^2
  \approx \|\delta f\|^2\Delta t$ across a grid of δf and Δt. This directly
  validates the theorem's coefficient and sign, independent of any training.
- **The Δt sweep we already scoped** (0.1→0.05→0.025): show physics methods
  track the shrinking floor (0.52→0.08→0.01) while data-driven ones stay pinned
  above it by their δf leakage. De-confounds the finding from the EM bias.

These three are cheap relative to their evidentiary weight. The λ_phys curve in
particular is the difference between "suggestive" and "demonstrated."

---

## 5. Differentiators that widen the moat

Ordered by bang-for-buck. Pick 2–3; don't do all.

### 5a. Recover the noise *structure*, not just a scalar
Diagonal, constant-magnitude σ is the easy case. Make the true noise
**state-dependent with non-trivial shape** — e.g. $g_{\text{true}}(z)$ that is
large in one region and small in another — and score how well $g_\theta(z)$
recovers the *function*, not a number. "Our method recovers the noise *field*"
is a much stronger sentence than "recovers σ to 30%." This is where the neural
diffusion head earns its keep over a scalar estimator.

### 5b. Multiple systems, chosen so noise *matters*
- **FitzHugh–Nagumo** — excitable; noise causes *noise-induced spiking*. Getting
  σ wrong means predicting the wrong spike rate. Real scientific stakes, already
  in the repo.
- **Lorenz-63** — chaos, the textbook case where drift error and noise are
  confounded (positive Lyapunov exponent amplifies both). If the de-confounding
  survives chaos, that is a strong result.
- Keep LV as the analytically clean anchor (known Hamiltonian, known
  identifiability floor).

Three systems with error bars over ≥5 seeds turns "anecdote" into "phenomenon."

### 5c. Novel identification channel: the invariant as a noise sensor *(higher risk, higher reward)*
LV has a conserved $H$. Under noise, Itô's lemma makes $H$ drift at rate
$\tfrac12\sum_i g_i^2\,\partial^2_{z_i}H$ — i.e. **the rate at which the known
invariant leaks is a direct readout of $g^2$.** This suggests an *auxiliary
identification channel*: constrain / cross-check $g_\theta$ against the observed
Hamiltonian-drift rate, independent of the transition likelihood. If it works,
"we identify the noise from conservation-law violation" is a genuinely novel,
elegant mechanism no one else has. **Caveat:** the signal is $O(\sigma^2)$ and
tiny at σ=0.05 — validate it can be measured before betting the paper on it. Flag
as a stretch section, not the core.

### 5d. Beat the discretisation floor
The 0.52 floor is an artifact of the naive EM likelihood. A **bias-corrected
transition likelihood** — Milstein-order, Elerian/Aït-Sahalia density expansion,
Strang splitting, or Richardson extrapolation across two Δt to cancel the O(Δt)
term — could push the achievable floor toward 0. "Physics prior (kills δf
leakage) **+** bias-corrected likelihood (kills discretisation floor) = near-exact
σ at coarse Δt" is a complete, satisfying methods story: two orthogonal bias
sources, two matched fixes.

---

## 6. Stakes: why anyone should care

A paper needs a "so what." Concrete, measurable payoffs of de-confounded noise:

- **Calibration.** A model with σ̂ biased +52% produces predictive intervals with
  wrong coverage. Report empirical coverage / CRPS: physics-informed → calibrated,
  data-driven → over/under-confident. Calibration plots are concrete and damning.
- **Rare events.** In LV, extinction (a population hitting 0) is noise-driven; its
  probability is exponentially sensitive to σ. A +52% σ error makes the extinction
  probability off by orders of magnitude. Show it. First-passage / extinction-time
  is a headline-grade stake.
- **Noise-induced transitions** (FHN spiking rate) — same logic, different system.

This is the section that answers "why not just report MSE." Because the *noise*
is the scientifically load-bearing quantity, and everyone else gets it wrong.

---

## 7. Positioning / one-paragraph pitch to aim for

> Neural SDEs fit flexible drift and diffusion networks, but with finite-rate
> observations the two are confounded: systematic drift error is silently
> absorbed into the diffusion estimate, biasing the recovered noise upward
> (Theorem 1: leakage $=\|\delta f\|^2\Delta t$, sign-definite). We show that a
> physics-informed prior on the drift — even a *partial* one — is a principled
> de-confounder, reducing diffusion bias quadratically in the residual drift
> error. Across Lotka–Volterra, FitzHugh–Nagumo and Lorenz-63 the prior yields
> calibrated noise estimates and correct rare-event probabilities where
> data-driven Neural SDEs do not, and a dose–response curve in the prior weight
> establishes the effect is causal. A bias-corrected transition likelihood
> removes the residual discretisation floor, giving near-exact noise recovery at
> practical sampling rates.

That is a paper with a theorem, a causal experiment, a mechanism, generality, and
stakes. None of those words is "we added a diffusion head."

---

## 8. Risks / what could kill it (and pre-empts)

- **"Drift-misspecification-inflates-diffusion is classically known."** Partly
  true in econometrics (Aït-Sahalia). Our novelty is *neural + physics prior as
  the resolution*, the quadratic/sign-definite framing for the neural case, and
  the causal λ_phys demonstration. Cite the classical work, don't hide it; claim
  the resolution, not the observation.
- **The conservation-noise-sensor (5c) may be unmeasurably small.** Validate
  before committing; keep it optional.
- **Physics prior assumes known dynamics.** Address head-on with the *partial*
  physics case (known linear part / known conservation law only) — arguably the
  more compelling and realistic story anyway.
- **Effect could vanish when well-trained** (if enough data drives δf→0 without a
  prior). Pre-empt: show the gap as a function of data budget / obs rate — the
  prior's value should be *largest* in the data-scarce / coarse-Δt regime, which
  is exactly where it matters practically.

---

## 9. Staged plan (cheapest high-value first)

1. **Verify Theorem 1** (running now). Without it there is no reframe. *(hours,
   compute-free — SymPy + small MC.)*
2. **Drift-injection validation** (§4) — no training, pure estimator experiment.
   Confirms the theorem's coefficient empirically. *(hours.)*
3. **λ_phys dose–response curve** (§4) — the causal money figure, one system.
   *(a handful of jax-CPU runs.)*
4. **Δt sweep × ≥5 seeds** on LV (§4) — de-confound + error bars. *(overnight.)*
5. **Second system (FHN) + calibration/extinction stakes** (§5b, §6). *(a day of
   compute.)*
6. *(Optional stretch)* structure recovery (5a), invariant-sensor (5c),
   bias-corrected likelihood (5d).

Steps 1–4 already upgrade the current draft from "workshop poster" to "credible
short paper." Steps 5–6 are what make it a *strong* one.

---

## 10. Title / abstract candidates for the reframed version

- **"Physics Priors Resolve Drift–Diffusion Confounding in Neural SDEs"**
- **"You Can't Estimate the Noise Without the Physics: De-confounding Diffusion in Neural SDE Identification"**
- **"Where Does the Noise Go? Drift Misspecification Leaks into Learned Diffusion, and Physics Priors Plug the Leak"**

The first is the safe main-track title; the third is the memorable one.

---

### Appendix — verification status of Theorem 1

**Verdict: CONFIRMED-WITH-CAVEATS** (independent SymPy + Monte-Carlo run,
2026-07-12; scratch scripts `symbolic.py` / `mc.py`). Exact surviving statement:

> For a true Itô SDE observed at step Δt with a fixed drift error δf at the
> evaluation state,
> $$\mathbb E[\hat g^2\mid z_k] = g_{\text{true}}(z_k)^2 + (\delta f)^2\Delta t + C(z_k)\Delta t + o(\Delta t),$$
> with $C(z_k)$ a δf-independent discretisation/curvature term
> ($=\sigma^2 f'(z_k)$ in the additive case). The drift-error leakage is
> **quadratic, coefficient exactly 1**; the Brownian × drift-error cross term is
> **exactly zero** in expectation.

- **Proven (SymPy exact, OU one-step law):** coeff of $\delta f^2$ at $O(\Delta t)=1$;
  coeff of $\delta f^1$ at $O(\Delta t)=0$; $C=-a\sigma^2$ for OU $f=-az$.
- **Confirmed (MC, $4\times10^6$ paths, float64):** common-random-number ratio
  $[\hat g^2(\delta f)-\hat g^2(0)]/\Delta t \to \delta f^2$; Δt-sweep converges
  to $\delta f^2$ with residual exactly the predicted $-a^2 z_0\delta f\,\Delta t$.
- **Extends** to multiplicative $g=\sigma|z|$ (baseline shifts to $g(z_k)^2$;
  leakage unchanged) and coordinate-wise to diagonal vector noise (checked).
- **Caveat:** strict monotone inflation at finite Δt is *false* — the
  sub-leading $O(\Delta t^2)$ term $-2\delta f\,\mathbb E[D]$ (drift error ×
  deterministic drift-curvature) can deflate $\hat g^2$ for
  $|\delta f|\lesssim a^2 z_0\Delta t$; vanishes as Δt→0 and for large δf.
- **Untested surface:** strongly nonlinear drift adds more δf-*independent*
  curvature terms (structure unchanged); multiplicative/vector checked at single
  operating points; not yet averaged over a full non-stationary orbit (as the
  code's `em_nll` does).
- **Cheap regression test to add** (`tests/test_sde_math.py`): the closed-form
  OU identity $[\hat g^2(\delta f)-\hat g^2(0)]/\Delta t = \delta f^2 - a^2 z_0\delta f\,\Delta t$,
  no MC needed — guards both the coefficient and the sign-caveat window.
