# MPINDE — Autonomous Research & Build Brief for Claude Code

**Project:** a single, clean, ground-up repository implementing
**MPINeuralODE** (deterministic, already published — implemented here only as a baseline and
limiting case, **not** re-derived) and
**MPINeuralSDE** (stochastic, the new contribution — invent, build, validate),
structured and written for a NeurIPS main-track submission.

Save as `RESEARCH_BRIEF.md` in an empty repo. Start the session with:
`Read RESEARCH_BRIEF.md in full, then begin Wave 0.`

---

## 0. Mission and terminal condition

You are the root research agent. You are building a new repository from nothing. There is an
existing MPINeuralODE codebase and its results are **already published and settled** — §2 is a
specification to build against, not a target to re-derive. **Do not spend any wave re-running
the ODE benchmark or trying to match its published table.** Starting clean is nonetheless
deliberate: the ODE and SDE methods must share one core so that every comparison between them
is exact, and the old layout does not support that.

The ODE package exists in this repo for exactly three purposes — a required baseline (§6), the
deterministic-limit correctness check (§2), and shared infrastructure. It is not a research
target.

Your job ends in exactly one of two states.

**(A) Validated.** MPINeuralSDE meets every pre-registered criterion in §6, reproduces across
≥5 seeds, survives the adversarial audit in §9, regenerates end-to-end from a clean checkout,
and the paper in `paper/` states claims that the ledger actually supports.

**(B) Precisely characterised.** The wave budget is exhausted and you can state exactly which
component fails, with ablations isolating it, diagnostics identifying the mechanism, and the
smallest defensible modification to the method or to the claim.

**(B) is a legitimate outcome and is not failure.** What is forbidden is claiming (A) when the
evidence supports (B). A method paper that honestly reports where the closure argument breaks
is publishable; a method paper whose headline evaporates under a reviewer's seed-variance
question is not.

---

## 1. You have full research autonomy

This is not a closed-book task. Explicitly:

- **Search the literature freely.** arXiv, OpenReview, journals, GitHub. Read the actual papers
  when a method matters, not just abstracts.
- **Implement baselines from published descriptions.** Reimplement rather than guess.
- **Use published libraries.** `torchsde`, `torchdiffeq`, `torchcde`, `sigkernel`, `POT`,
  `signatory`, `diffrax`/JAX if you prefer. Check what is currently maintained before
  committing to a dependency.
- **Design the experiments yourself.** §5 gives a researched starting testbed ladder with
  justification. If you find something better, change it — but write the justification into
  `DECISIONS.md` and say what the replaced option would have shown.
- **Derive new mathematics where needed.** Several derivations in this brief are stated for you
  to *verify*, not to trust. Verify them numerically before building on them.
- **Contradict this brief when the evidence says so.** Record the contradiction and the
  evidence. This document is a hypothesis set.

The one thing you may not do is invent a number. See §8.

---

## 2. The deterministic predecessor — settled work, build against it

MPINeuralODE (Yang, Malpica-Morales, Papadakis Wood, Kalliadasis; AI4Physics @ ICML 2026).
**These results are done and are not to be re-derived.** The specification below tells you what
the ODE package must implement so it can serve as a baseline and a limiting case; the published
table is context for the paper's framing, not a milestone to hit.

**Model.** Field `f_θ`: MLP, 3 hidden layers × 128 units, tanh, ≈67k params, Xavier init.
Output wrapped by a positivity handler (`none` / `sigmoid` / `squared` / `clamp`); `clamp` to
`[-20, 20]` selected, and at width 128 it is the identity on essentially every forward pass —
it is a blow-up guard, not an active constraint.

**Objective.** `L = L_data + λ_phys·L_phys + λ_cont·L_cont + λ_reg·‖θ‖₁`
with `λ_phys = 10`, `λ_cont = 1`, `λ_reg = 1e-5`, `lr = 3e-3`.

| Term | Definition |
|---|---|
| `L_data` | trajectory MSE on the integrated rollout |
| `L_phys` | symmetric residual `‖f_θ − f_phys‖²` over predicted ∪ true collocation sets |
| `L_cont` | `‖ẑ_{k−1}(end) − z^true(t_k)‖²` at each shooting interface — against the true state at the next segment start, **not** the detached MIC initial condition |

**MIC sampler.** Per-epoch IC distribution: half uniform on `[0.1, 10]²`, half log-uniform on
`[1e-3, 10]²`; resampled fresh every epoch; `K = 4` shooting segments.

**Integrator.** `dopri5`, adaptive, tol `1e-8`, differentiable through the solver.

**Optimiser.** Adam + cosine schedule, grad-norm clip 10, 3000 epochs, full-window loss from
epoch one.

**Testbed.** Lotka–Volterra `(α,β,γ,δ) = (1.5,1,3,1)`; conserved
`H = δx − γ ln x + βy − α ln y`.

**Five methods.** `NN` (baseline), `PINN` (+physics), `MIC` (+multi-shooting),
`MPINODE` (both), `Structured` (UDE oracle, 4 scalars, known functional form — a ceiling for
reference, never a defeated competitor).

**Published three-axis table**, for context only — do not attempt to reproduce it
(out-of-sample MSE ↓ / long-horizon MSE @ t=30 ↓ / H drift ↓):

| Method | OOS | Long | H drift |
|---|---|---|---|
| NN | 20.46 | 20.46 | 1.082 |
| PINN | 16.56 | 16.56 | 0.940 |
| MIC | 15.97 | 15.97 | 0.943 |
| **MPINODE** | **15.12** | **15.12** | **0.943** |
| Structured (oracle) | 3.2e−6 | 3.2e−6 | 3.5e−3 |

**Phase-1 architecture sweep** (baseline-only, so the choice is decoupled from PINN/MIC
effects): architecture `128×4` over widths {32,64,128,256} × depths {2..6}; temporal sampling
`full` over {full, expanding, sliding}; positivity `clamp` ≡ `none`.

**The central claim to be carried into the stochastic setting:** MIC supplies the broad
state-space support that the physics residual needs; the physics residual pins the field
magnitude that MIC leaves loose. A closure, not a weighted sum. Your task is to determine
whether this survives when the dynamics are stochastic, and to make it survive if it can.

**Phase-1 sweep is inherited too** — the architecture is fixed by design. Do not re-run it for
the ODE. You *do* need the SDE analogue (§4 F8: the diffusion head has its own architecture
question, and the ODE sweep says nothing about it), run baseline-only so the choice stays
decoupled from the physics and MIC effects.

### Correctness gates on the shared core

The published ODE table used to be the obvious integration test for the shared core. Since you
are not re-running it, two cheaper and strictly sharper gates replace it. Both must pass before
any SDE comparison is trusted.

**Gate 1 — Tier-0 exactness.** On the Ornstein–Uhlenbeck rig (§5) every quantity has a closed
form: transition density, stationary distribution, moments. The core must recover the known
drift and diffusion to within a characterised Monte Carlo tolerance, and every metric in
`metrics/` must return its known exact value. This tests the same infrastructure the ODE table
would have tested, against analytic truth rather than against previously published numbers.

**Gate 2 — deterministic limit.** As `σ → 0` the SDE model, solver, losses and metrics must
converge to their ODE counterparts on the *same* system, to solver tolerance. Set `g_φ ≡ 0` and
confirm the SDE path agrees with the `dopri5` path, that the SDE data loss reduces to
trajectory MSE, and that the MIC continuity terms coincide.

Run this on **two** systems, for different reasons:

- **Undamped nonlinear pendulum** (`H = ½p² − cos q`; `q̇ = p`, `ṗ = −sin q`). A pure numerical
  test fixture — nonlinear, two-dimensional, closed orbits, conserved energy, no dissipation,
  and no connection to any experiment in this paper. What a differential test needs is error
  *persistence*: because the system is neutrally stable, a discrepancy between the two stacks
  neither grows nor decays, so it survives the whole horizon and is visible at `t = 30`. Run it
  long and compare pathwise. Assert on both trajectory agreement and conserved `H`.
- **The Tier-1 double well at `σ = 0`.** Exercises the code paths the real experiments actually
  use. Weaker as a differential test on its own — it is a gradient system, so at `σ = 0` it
  relaxes to a fixed point and any stack discrepancy is *damped away*, which can make the test
  pass vacuously. Include it for coverage, not for sensitivity, and assert on the transient
  rather than the endpoint.

The pairing is deliberate: one system that amplifies disagreement, one that covers the
production code path. Neither alone is sufficient.

**Lotka–Volterra appears nowhere in this repository.** It was the published ODE paper's testbed
and is described in §2 only as context for that work. It is not an SDE testbed (§5), it is not
needed as a Gate-2 fixture (the pendulum has the same neutral stability with none of the
baggage), and no reported number should come from it.

Gate 2 is a genuinely stronger test than reproducing the ODE table, because it exercises the
ODE↔SDE contract in `core/protocols.py` — the exact seam where a divergence between the two
stacks would silently corrupt every cross-method comparison in the paper. Wire both gates into
CI and re-run them after every change to `core/`.

---

## 3. The target object and the actual novelty

Learn an Itô SDE

```
dz = f_θ(z,t) dt + g_φ(z,t) dW_t
```

from trajectory data, with optional approximate physics knowledge, multiple-initial-condition
shooting, and a physics anchor.

**Where the genuine novelty lives.** In an ODE, "physics-informed" can only constrain the
vector field. In an SDE there is a second channel with no deterministic analogue: **physics
constrains the noise, and often ties the noise to the drift.** Two concrete instances:

- **Fluctuation–dissipation / Einstein relation.** For overdamped Langevin dynamics at
  temperature `T` with friction `γ`, the diffusion is fixed: `g gᵀ = 2 k_B T γ⁻¹`. Knowing the
  temperature fixes `g` outright.
- **Chemical Langevin equation.** For a reaction network with stoichiometry `S` and propensities
  `h(x,c)`, the diffusion approximation to the Markov jump process is
  `dX = S h(X,c) dt + sqrt(S diag{h(X,c)} Sᵀ) dW`.
  The diffusion is *determined by the drift* — a hard structural coupling, not a soft prior.

So `L_phys` for an SDE should be at least two-headed: a drift residual **and** a
drift–diffusion consistency residual. The second head has no counterpart in MPINeuralODE and
is the strongest candidate for the paper's headline contribution. Investigate whether it, MIC,
or the combination is what actually carries the result. If the drift–diffusion head does all
the work and MIC contributes nothing, **say so** — that is still a good paper, just a
different one.

**Prior work you must read, cite, and either beat or clearly differentiate from.** This is a
crowded neighbourhood; a reviewer will know it.

- **SPINODE / SPINN** (O'Leary, Paulson & Mesbah, *J. Comput. Phys.* 2022; arXiv 2109.01621).
  Stochastic physics-informed neural ODEs: propagates uncertainty through known SDE structure
  to get deterministic moment ODEs, then matches predicted to empirical moments. **This is a
  near-namespace collision and the single most dangerous related work.** Chemical-engineering
  venue, code on GitHub. You must state precisely how MPINeuralSDE differs and benchmark
  against it.
- **Neural SDEs as infinite-dimensional GANs** (Kidger, Foster, Li, Oberhauser & Lyons, ICML
  2021) and **Efficient and accurate gradients for neural SDEs** (Kidger et al., NeurIPS 2021)
  — reversible Heun, Brownian Interval, SDE-GAN training practice; all in `torchsde`.
- **Scalable gradients for SDEs** (Li, Wong, Chen & Duvenaud, AISTATS 2020) — stochastic
  adjoint, latent SDE.
- **Non-adversarial training of neural SDEs with signature kernel scores** (Issa, Horvath,
  Lemercier & Salvi, NeurIPS 2023) — strictly proper path-space scoring rules; likely your best
  training objective and your best evaluation metric. Salvi is at Imperial; the `sigkernel`
  library is public.
- **Multiple shooting for stochastic systems (MSS)** with linear-noise-approximation transition
  probabilities (systems-biology literature) — the existing, correct stochastic analogue of
  `L_cont`. Read before reinventing.
- **Hybrid Lie–Trotter loss** for assumption-free neural SDE coefficient inference
  (*npj Syst. Biol. Appl.* 2025) — combines simulation penalties with pseudo-likelihoods and
  benchmarks against moment matching.
- **PI-SDE** (Hamilton–Jacobi-regularised neural SDE, *Bioinformatics* 2024) and
  **physics-constrained neural SDEs** (Djeumou et al., arXiv 2306.06335) — two other ways to
  inject prior structure.
- Group context: the Kalliadasis lab works on Langevin equations, generalised Langevin
  equations with learned memory kernels, and fluctuating dynamic density functional theory.
  Aligning the testbed with that literature (§5) is both scientifically better and
  strategically better.

---

## 4. Failure-mode registry — test each, do not assume

**F1 — Pathwise MSE is the wrong data loss.** Trajectories are random; per-timestep MSE
against one realisation forces the drift to absorb noise and drives `g_φ → 0`. Admissible
replacements: transition-density pseudo-likelihood (Euler / Ozaki / Aït-Sahalia expansions);
signature-kernel scoring rule; MMD; Sinkhorn on marginals; latent-SDE ELBO; SDE-GAN. Pathwise
MSE is admissible **only** under common random numbers (same Brownian path to model and
reference), which is possible only with synthetic data and must be declared.

**F2 — Variance collapse through the continuity penalty.** `L_cont` stitches segment ends to
*truth*. For an SDE the segment end is a distribution, so a pointwise penalty is a bias term
dragging `g_φ` toward zero — silently turning your Neural SDE into a Neural ODE. This is the
most likely single point of failure, because `L_cont` is the ingredient the method is named
after. Correct forms: transition log-density under a Gaussian/LNA approximation on the segment
(the established MSS approach); distributional continuity via W2/MMD between segment-end
ensembles; diffusion-bridge or pinned formulations; or fixed per-segment Brownian paths via a
seeded `BrownianInterval` so that pathwise matching is legitimate.
**Mandatory diagnostic in every run: log `E‖g_φ‖` per epoch. Monotone decay toward zero is F2.**

**F3 — Identifiability depends on sampling frequency.** Drift and diffusion are jointly
identifiable only in favourable regimes; at coarse `Δt` their errors trade off. Fix and report
`Δt`. Initialise `g_φ` from realised quadratic variation. Run a `Δt` sweep — if the method only
works at one sampling rate, that is a finding, not something to hide.

**F4 — The conservation axis must be rebuilt, not renamed.** Under noise the deterministic
invariant is no longer conserved and *the truth itself drifts*, so "lowest H drift" now rewards
`g_φ = 0` — a collapsed model wins your physical-consistency metric. Two rigorous replacements
are given in §5. If you keep any Itô-corrected invariant metric, derive the exact target first.
For reference, one such derivation (verify it):

```
Itô:  dH = (∇H·f + ½ tr(g gᵀ ∇²H)) dt + ∇Hᵀ g dW
```
For the undamped pendulum `H = ½p² − cos q` with additive noise on the momentum
(`dp = −sin q dt + σ dW`): `∇H·f = p sin q − p sin q = 0`, `∇²H = diag(cos q, 1)`,
`ggᵀ = diag(0, σ²)`, so `tr(ggᵀ∇²H) = σ²` and

```
dE[H]/dt = ½σ²      ⇒      E[H(t)] = H(0) + ½σ² t
```

a **constant** rate: the correct target is a known straight line, not a flat one. Derive the
equivalent for whichever system you actually use, and unit-test it against Monte Carlo before
reporting anything on this axis.

**F5 — Solvers.** No `dopri5`. Euler–Maruyama is strong order 0.5; Milstein is order 1 but
needs Lévy areas under non-commutative noise; consider reversible Heun, SRK, Stratonovich
midpoint. Adaptive stepping needs a Brownian interval for reproducible noise. Establish the
empirical strong/weak convergence order of your solver on an analytically solvable SDE before
trusting anything downstream.

**F6 — Gradient variance, not bias, kills Neural SDE training.** Backprop-through-solver
(accurate, memory-heavy) vs stochastic adjoint (O(1) memory, noisier) vs reversible Heun
(algebraically reversible, near-exact gradients). Mandatory variance reduction: common random
numbers across compared methods, antithetic variates, control variates.
**Diagnostic: log per-step gradient SNR.**

**F7 — `λ_phys = 10` and `lr = 3e-3` do not transfer.** A log-likelihood, a kernel score and an
MSE do not share units, so the ODE-tuned weights are meaningless. Use gradient-norm balancing,
uncertainty/self-adaptive weighting, or NTK-based balancing, and report the effective weights.
Check the standard PINN pathologies too: gradient imbalance across terms, spectral bias,
causality violation.

**F8 — Diffusion parameterisation.** Diagonal vs full Cholesky vs low-rank; additive vs
multiplicative vs general state-dependent; positivity via softplus/exp; Lipschitz and
linear-growth constraints for existence and uniqueness of strong solutions. Unconstrained
`g_φ` produces explosions and NaNs that look like optimiser bugs.

**F9 — The `[-20,20]` clamp.** Saturating clamps zero the gradient. Stochastic excursions reach
the boundary far more often than deterministic orbits, so a guard that was provably inert in
the ODE setting may be an active training killer here. Test soft alternatives.

**F10 — MIC sampling distribution.** Resampling uniform/log-uniform ICs every epoch was cheap
and correct deterministically. Stochastically, an IC distribution ignoring the process's
*invariant measure* trains the field where the process never goes. Consider sampling from the
empirical occupation measure, or annealing broad → invariant-measure-weighted. Note the tension
with the paper's own claim: MIC exists precisely to cover regions the data does not visit.
Resolving that tension honestly is part of the contribution.

**F11 — The physics anchor has at least five distinct forms.** (i) drift residual; (ii)
drift–diffusion structural coupling (FDT / CLE — §3); (iii) Fokker–Planck / generator residual
`∂_t p = −∇·(fp) + ½ Σ ∂²ᵢⱼ((ggᵀ)ᵢⱼ p)`; (iv) martingale residual — `M_t = φ(z_t) − ∫₀ᵗ 𝓛φ(z_s)ds`
is a martingale for suitable `φ`, so its sample-mean deviation is directly penalisable with no
density estimate; (v) stationary-measure matching where the invariant density is known. These
are **different methods with different blind spots**. Compare them before collapsing them.

**F12 — Testbed viability.** See §5. A testbed that goes extinct, explodes, or leaves its
domain scores every method on garbage.

---

## 5. Testbed ladder — researched, with justification

### Why not stochastic Lotka–Volterra

The ODE paper's LV testbed was chosen because a neutrally stable centre with zero dissipation
makes field error accumulate rather than decay — a strict test. **That same property makes it a
bad stochastic testbed.** Under intrinsic noise the neutral centre is destroyed and coexistence
is lost on a timescale set by the population size (Dobrinevski & Frey, *Phys. Rev. E* 85,
051903, 2012). The stochastic LV system has no non-trivial stationary distribution to recover,
no invariant to preserve, and an absorbing extinction state that every method will hit —
so all methods score similarly badly and the comparison carries no information.

**LV appears nowhere in this repository** — not as an SDE testbed, not as a test fixture (§2
Gate 2 uses the pendulum), and not in any reported number. §2 describes it only as context for
the already-published ODE work. This paragraph exists so the paper can justify *why* the
predecessor's testbed was not carried forward; a reviewer familiar with the ODE work will ask.
Choose the SDE testbeds for what stochastic dynamics actually make checkable: invariant
measures, transition rates, and time-reversal structure.

### Tier 0 — Ornstein–Uhlenbeck (correctness rig, not a result)

Linear, exact Gaussian transition density, exact stationary distribution, exact moments. Used
only for unit tests: solver convergence order, gradient correctness, estimator consistency,
identifiability at each `Δt`, calibration of every metric. Multivariate OU with non-normal
drift matrix gives a controlled non-detailed-balance case.

### Tier 1 — 2D coupled double well (**primary testbed**)

```
dx₁ = [−16(x₁+x₂)³ + 2x₁ + 6x₂] dt + σ dW₁
dx₂ = [−16(x₁+x₂)³ + 6x₁ + 2x₂] dt + σ dW₂
```

This is a gradient system, `dz = −∇V dt + σ dW`, with

```
V(x) = ( [4(x₁+x₂)² − 1]² + 4(x₁−x₂)² ) / 4
```

and exact invariant density `ρ_∞ ∝ exp(−2V/σ²)`, i.e.

```
ρ_∞(x₁,x₂) ∝ exp{ −( [4(x₁+x₂)² − 1]² + 4(x₁−x₂)² ) / (2σ²) }
```

**Verify this by symbolic differentiation in a unit test before using it.** Wells at
`(¼,¼)` and `(−¼,−¼)`.

Why this one:

- **2D**, so the phase-portrait figure panels transfer directly from the ODE poster.
- **Exact closed-form invariant density** → the physical-consistency axis becomes an exact
  comparison, replacing "H drift" with something sharper than the original.
- **Bistable** → mean first passage time and Kramers transition rate are rare-event observables
  that no training loss sees. A model can fit marginals well and get MFPT wrong by an order of
  magnitude; this is the metric that separates memorising the data from learning the law, and
  it is the direct stochastic descendant of the ODE paper's "one error number can't tell whether
  the model learned the law."
- **Gradient system** → detailed balance holds and the stationary entropy production rate is
  exactly **zero**. A learned model with a spurious non-gradient component produces measurable
  spurious entropy production. Free, exact, and elegant.
- Add a **controlled divergence-free circulating perturbation** to break detailed balance by a
  known amount → entropy production becomes a *tunable known target* rather than just zero.
  This turns the third axis into a two-point calibration curve.
- Multi-well structure gives the MIC ingredient something real to do: with training data
  confined to one well, does MIC recover the other?

### Tier 2 — 2D double well with anisotropic multiplicative noise

```
b(x) = [4x₁ − 4x₁³, −2x₂],   σ(x) = [[0.7, x₁], [0, 0.5]]
```

(from the Koopman-generator estimation literature). State-dependent, non-diagonal, correlated
noise — the case where diagonal `g_φ` parameterisations quietly fail and where Milstein's
commutativity condition matters.

### Tier 3 — Chemical Langevin equation (domain relevance + drift–diffusion coupling)

Schlögl (bistable) or Brusselator (noise-induced oscillation), with Gillespie SSA as exact
ground truth and the CLE as the target SDE. **This is the tier where the §3 novelty is tested**:
the CLE's diffusion is a deterministic function of the drift, so the drift–diffusion
consistency head has a hard, checkable target. Also the tier that makes the paper legible to a
chemical-engineering audience. Note the CLE can fail to reproduce noise-induced multistability
of the master equation at small system size — pick the system size deliberately and say why.

### Tier 4 — Stochastic limit cycle (narrative continuity with LV)

Noisy Van der Pol or FitzHugh–Nagumo: a genuine stochastic oscillator with phase diffusion, so
you can still show orbit-shape figures and long-horizon phase coherence. This is the honest
stochastic replacement for "closed orbits", where SLV was the dishonest one.

### Tier 5 — optional, only if Tiers 0–3 are clean

A real dataset. Do not start here.

**Priority.** Tier 0 and Tier 1 are required. Tier 3 is required if the drift–diffusion
consistency head is a headline claim. Tiers 2 and 4 strengthen the paper. Report a
`Δt` sweep and a noise-amplitude sweep on Tier 1 at minimum.

---

## 6. Pre-registered success criteria

Held-out initial conditions, ≥5 seeds, mean ± bootstrap 95% CI, Monte Carlo error reported
separately.

| Axis | Metric | Bar |
|---|---|---|
| **1. Out-of-sample distribution** | signature-kernel score / MMD and W2 to ground-truth ensemble, unseen ICs | best data-driven method; gap > seed CI **and** > MC error |
| **2. Long horizon → invariant measure** | KL and W2 between empirical model density and exact `ρ_∞` | best; no divergence |
| **3a. Physical consistency — rare events** | MFPT and Kramers rate between wells, relative error | best |
| **3b. Physical consistency — time reversal** | entropy production rate vs known target (0 for gradient case, known non-zero for perturbed case) | best |
| **4. Calibration** | CRPS, PIT / rank histogram uniformity, empirical coverage of nominal 50/90% bands | calibrated, not merely accurate |
| **5. Noise recovery** | error in `g_φ` vs truth; `E‖g_φ‖` not collapsed; FDT/CLE consistency residual | non-degenerate |
| **6. Efficiency** | params, wall-clock, function evaluations | comparable to baselines |

**Baselines, all required.** Plain Neural SDE; +physics only; +MIC only; MPINeuralSDE;
SPINODE; latent SDE; SDE-GAN (or documented reason for omission); signature-kernel-trained
Neural SDE; MPINeuralODE run on stochastic data (if the deterministic model wins, that is the
paper's most important negative result); and a structured SDE oracle with known drift form and
free diffusion as the ceiling.

**The ablation grid is the paper.**
`{physics ∈ (none, drift, drift+diffusion-coupling, Fokker–Planck, martingale)} × {MIC ∈ (off, on)} × {data loss ∈ (F1 candidates)}`.

The closure claim of §2 is supported **only** if the physics-only and MIC-only cells are each
worse than the combined cell by more than the seed CI. If the interaction is additive rather
than synergistic, report that. If one ingredient does all the work, report that and rename the
contribution accordingly.

---

## 7. Repository architecture

Shared core, two method packages, no duplication. Every ODE↔SDE comparison must be exact by
construction.

```
mpinde/
├── README.md
├── RESEARCH_BRIEF.md          this file
├── PREREGISTRATION.md         §6, dated, append-only
├── DECISIONS.md               every design choice + rejected alternatives + why
├── REGISTRY.md                approach families, agent assignments, BLOCKED routes
├── RESULTS_LEDGER.md          every run incl. losses; deleting a losing run is an audit failure
├── FINDINGS.md                established / failed / exact remaining gaps
├── pyproject.toml
│
├── src/mpinde/
│   ├── core/
│   │   ├── config.py          frozen dataclasses; one config → one run dir; hashable
│   │   ├── nets.py            MLP field, Cholesky/diagonal diffusion heads, output wrappers
│   │   ├── ic_samplers.py     MIC distributions, shared by ODE and SDE
│   │   ├── weighting.py       λ balancing: fixed, GradNorm, NTK, uncertainty
│   │   ├── seeding.py         one call seeds torch, numpy, and the Brownian generator
│   │   ├── ledger.py          run dirs, git SHA capture, config serialisation
│   │   └── protocols.py       System / Loss / Metric / Solver ABCs — the ODE↔SDE contract
│   │
│   ├── ode/
│   │   ├── model.py           MPINeuralODE
│   │   ├── losses.py          data / physics-residual / MIC-continuity / L1
│   │   ├── solvers.py         torchdiffeq wrappers
│   │   └── train.py
│   │
│   ├── sde/
│   │   ├── model.py           drift f_θ + diffusion g_φ, Itô/Stratonovich flag
│   │   ├── losses/
│   │   │   ├── data_.py       pseudo-likelihood, sig-kernel score, MMD, Sinkhorn, ELBO, GAN
│   │   │   ├── physics.py     drift residual, FDT/CLE coupling, Fokker–Planck, martingale
│   │   │   └── continuity.py  LNA transition-density MSS, distributional, bridge, seeded-CRN
│   │   ├── solvers.py         torchsde wrappers; EM / Milstein / reversible Heun / SRK
│   │   ├── brownian.py        seeded BrownianInterval, CRN and antithetic machinery
│   │   └── train.py
│   │
│   ├── systems/
│   │   ├── base.py            DynamicalSystem ABC
│   │   ├── ode/               pendulum.py (Gate-2 fixture only), lorenz63.py,
│   │   │                      fitzhugh_nagumo.py
│   │   └── sde/               ou.py, double_well_2d.py, double_well_multiplicative.py,
│   │                          chemical_langevin.py, stochastic_van_der_pol.py
│   │
│   ├── metrics/
│   │   ├── deterministic.py   OOS MSE, long-horizon MSE, invariant drift
│   │   ├── distributional.py  W2, MMD, signature-kernel score, energy distance
│   │   ├── calibration.py     CRPS, PIT, rank histograms, coverage
│   │   ├── rare_events.py     MFPT, Kramers rate, committor
│   │   └── thermo.py          entropy production, detailed-balance residual, FDT check
│   │
│   ├── baselines/             spinode.py, latent_sde.py, sde_gan.py, sig_kernel_sde.py
│   └── experiments/           runners for each pre-registered table and figure
│
├── configs/                   one file per pre-registered configuration; nothing hardcoded
├── tests/
│   ├── test_core.py
│   ├── test_derivations.py    every §4/§5 formula verified numerically
│   ├── test_solver_order.py   empirical strong/weak convergence orders
│   ├── test_metrics.py        each metric zero at truth; MC error characterised
│   ├── test_gate1_ou.py       Tier-0 exactness against closed forms (§2 Gate 1)
│   ├── test_gate2_limit.py    σ→0 SDE stack ≡ ODE stack, to solver tol (§2 Gate 2)
│   └── test_no_collapse.py    g_φ does not collapse on a known-noisy system
├── scripts/                   run_ode_benchmark.py, run_sde_benchmark.py, make_figures.py
├── runs/                      raw outputs, never edited by hand
└── paper/
    ├── main.tex               NeurIPS 2026 style; 9pp main body
    ├── appendix.tex           derivations, full hyperparameters, extra ablations
    ├── checklist.tex          mandatory — omission is desk rejection
    ├── figures/               generated by scripts only, never hand-edited
    └── tables/                generated from RESULTS_LEDGER.md
```

### Code style — NeurIPS-grade, commented for reviewers

- **Every loss and metric carries a docstring with the mathematics** it implements, in LaTeX-ish
  notation, plus the reference it comes from. A reviewer opening `continuity.py` should see the
  transition density being approximated and why.
- **Comment the *why*, not the *what*.** `# Itô correction: ∇²H contributes ½tr(ggᵀ∇²H); see
  App. B eq. 14` is useful. `# loop over segments` is not.
- **Every magic number is either in a config or has a comment justifying it.** No bare `0.7`.
- Type hints throughout; `ruff` + `mypy` clean; deterministic given a seed.
- Every module maps to a paper section; put the mapping in the module docstring.
- **Numerical-convention notes are mandatory** wherever Itô vs Stratonovich, strong vs weak
  convergence, or a discretisation bias could confuse a reader. These are where reviewers find
  errors.

### Paper structure (NeurIPS 2026: 9 pages main body, mandatory checklist, double-blind, LaTeX)

1. Introduction — the gap: Neural SDEs learn a path distribution but not a *law*; nothing forces
   the learned generator to respect the physics that constrains the noise.
2. Background — Neural ODE/SDE, PINN residuals, multiple shooting, the ODE predecessor.
3. Method — MIC for SDEs; the two-headed physics anchor; the closure argument; the error bound.
4. Theory — the Grönwall-style bound's stochastic analogue. State honestly what it does and does
   not give: an expectation bound is not a pathwise bound.
5. Experiments — testbed ladder, six-axis evaluation, ablation grid, baselines.
6. Related work — SPINODE first and prominently.
7. Limitations — real ones: `Δt` sensitivity, cost, dimensional scaling, where the closure fails.
8. Checklist.

Write the paper **from `RESULTS_LEDGER.md`**. Numbers enter LaTeX by generated table only.

---

## 8. Non-negotiable rules

Override everything else, including the persistence instructions in §10.

1. **Never fabricate, extrapolate, or hand-edit a number.** Every reported number traces to a
   committed run directory with config, git SHA, seed, and raw output.
2. **Pre-register before comparing.** Metrics, baselines, ablation grid, seed count fixed in
   `PREREGISTRATION.md` before the first comparison run. Later changes are appended with a dated
   justification, never overwritten.
3. **Test-set hygiene.** All tuning on a validation split of held-out ICs; one final evaluation
   per configuration on the reported set.
4. **≥5 seeds, always.** A gap smaller than the seed spread is a null result and is reported as
   one.
5. **Monte Carlo error is a real error bar.** Report it alongside seed spread for every
   distributional metric. A difference below MC error is null.
6. **No silent metric substitution.** Where an ODE metric is ill-defined stochastically (§4 F4),
   say so explicitly and justify the replacement mathematically.
7. **Losing runs stay in the ledger.**
8. **Every derivation is numerically unit-tested** or it does not appear in the paper.
9. **Baselines get equal treatment** — same budget, same tuning effort, same architecture where
   applicable. Document the budget each received.

---

## 9. Adversarial audit

Run continuously, not at the end. A dedicated red-team agent from Wave 1.

- **Variance collapse** — did `g_φ` shrink toward zero? Is the "SDE" secretly an ODE?
- **Noise-fitting drift** — does `f_θ` reproduce wiggles it cannot know? Re-simulate with a fresh
  Brownian path.
- **CRN leakage** — was the model evaluated on the noise realisation it trained on? Any pathwise
  metric without an explicit CRN justification is disqualified.
- **Metric gaming** — does the winner win only on the metric its own loss optimises?
  Cross-check on a metric from a different family. This is why axes 3a/3b exist: MFPT and
  entropy production are in no training objective.
- **Seed cherry-picking** — recompute the full seed distribution; confirm nothing was deleted.
- **Test-set contamination** — trace every hyperparameter to the split it was chosen on.
- **Discretisation artefact** — re-run at finer step size and a different solver. A result that
  flips under refinement is not a result.
- **Baseline sandbagging** — the most common fake result in this literature.
- **Oracle confusion** — the structured oracle is a ceiling, never a defeated competitor.
- **Circularity** — if `f_phys` is the exact generating law, "no equations needed" is void.
  Verify under approximate, misspecified, and absent `f_phys`.
- **SPINODE differentiation** — can a reviewer restate your method as SPINODE with a different
  loss? If yes, the contribution is not yet stated correctly.
- **Effect size** — the ODE paper's headline is ~26% against an oracle three orders of magnitude
  better. Stochastic metrics add MC error on top of seed spread. Pre-empt this attack with
  numbers, not prose.
- **Degenerate testbed** — extinction, explosion, domain escape.
- **Core gates** — do §2 Gate 1 (OU exactness) and Gate 2 (σ→0 limit) still pass after the
  latest change to `core/`? A silent drift between the ODE and SDE stacks invalidates every
  cross-method number without any run visibly failing.

---

## 10. Orchestration

Use subagents aggressively and dynamically. No fixed "N agents for approach X."

- **Wave 0 — foundations.** Repo skeleton, config/seed/ledger infrastructure, `systems/`,
  metric library with MC-error characterisation, Tier-0 OU rig, the ODE package as a thin
  baseline implementation, and both §2 correctness gates. **Nothing else starts until Gate 1
  and Gate 2 pass.** Wave 0 is unglamorous and short — no benchmark re-runs — and it is what
  makes every later number trustworthy.
- **Waves 1+ — parallel exploration.** Diverse subagents in separate git worktrees so runs
  cannot contaminate each other.
- **Independence early.** Do not tell most agents the currently favoured approach for the first
  two waves. Otherwise everyone reinvents "pathwise MSE with a fixed seed."
- **`REGISTRY.md`** groups agents by underlying mathematical idea — data-loss family,
  physics-anchor family (F11 i–v), continuity formulation, solver+gradient scheme, diffusion
  parameterisation. Redirect when one family dominates.
- **Elegance is not evidence.** A route that reduces to "estimate the transition density well"
  has solved nothing without a working estimator.
- **Blocked routes** get marked with the exact blocking statement; reopen only on a materially
  new mechanism, not a rephrasing.
- **Keep incompatible routes alive** several waves; cross-pollinate only after each has exposed
  its real gaps.
- **Concrete artefacts only.** Runnable code, verified derivations, committed runs, or specific
  counterexamples. Reject status reports and "this should be routine."
- **Root loop.** Synthesise, challenge, redirect, relaunch. Do not stop after the first wave
  fails. Reformulate and launch again.
- **Budget.** At least 6 full wave cycles after Wave 0, or until §11 is met. Checkpoint to
  `RESULTS_LEDGER.md` continuously so the session is resumable.

### Wave 1 seed portfolio

1. Pseudo-likelihood data loss (Euler / higher-order expansions).
2. Signature-kernel scoring rule (read Issa et al.; use `sigkernel`).
3. Optimal transport — Sinkhorn on marginals, W2 on the invariant measure.
4. Latent SDE + stochastic adjoint.
5. SDE-GAN with Lipschitz discriminator (read Kidger et al. on weight clipping).
6. Fokker–Planck / generator PINN residual.
7. Martingale-residual anchor — no density estimation.
8. **Drift–diffusion structural coupling (FDT/CLE) — the §3 novelty.** Give this its own agent
   from Wave 1; it is the most likely headline.
9. MIC-for-SDEs theory: what multiple shooting *means* stochastically; LNA transition densities;
   bridges.
10. Numerics: solver order, Brownian reproducibility, gradient SNR, variance reduction.
11. Identifiability: `Δt` sweep, quadratic-variation initialisation.
12. Testbeds: verify the §5 Tier-1 potential symbolically; build the ladder.
13. Baselines: SPINODE reimplementation first.
14. Red team (§9), active immediately.
15. Paper: skeleton, notation table, related-work map — started in Wave 1, not at the end.

---

## 11. Termination

Return when either:

**(A)** a configuration meets every §6 criterion, reproduces across ≥5 seeds, survives the full
§9 audit, and `paper/` compiles from generated tables and figures on a clean checkout; or

**(B)** the wave budget is exhausted and `FINDINGS.md` states precisely which component fails,
with isolating ablations, mechanism diagnostics, and the smallest modification the evidence
would support.

Do **not** return a status report, an untested design, a claim unsupported by committed runs,
or an essay on why stochastic dynamics are hard. Do **not** return (A) with any §9 attack
unanswered — report it as (B) with the attack named.
