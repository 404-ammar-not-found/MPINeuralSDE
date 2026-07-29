# REGISTRY — approach families, agent assignment, blocked routes

Agents are grouped by the **underlying mathematical idea**, not by the file they touch. The point
(brief §10) is to see when one family is dominating and redirect, and to stop two agents from
rediscovering the same route under different names.

**How to use this file.**

- Claim a route by putting your agent id in `Agent`, then set `Status`.
- `Status ∈ {OPEN, ASSIGNED, ACTIVE, DONE, BLOCKED, PARKED}`.
- **`BLOCKED` requires the exact blocking statement** in the `Blocking statement` column — the
  specific mechanism that fails, in one falsifiable sentence. "Didn't work" is not a blocking
  statement. A blocked route reopens **only on a materially new mechanism, never on a rephrasing**
  (brief §10).
- `PARKED` means deliberately deferred with no evidence against it. Incompatible routes are kept
  alive for several waves on purpose; cross-pollination happens only after each has exposed its
  real gaps.
- Every row's evidence lands in `RESULTS_LEDGER.md`. **Elegance is not evidence** — a route that
  reduces to "estimate the transition density well" has solved nothing without a working estimator.

**Wave 0 status: every row below is OPEN and unassigned.** Wave 0 trains nothing *as a benchmark* —
25 exploratory and sanity runs exist in `RESULTS_LEDGER.md` Table 5, none of them a result. Wording
corrected 2026-07-28, when the unqualified version was found to contradict that table.

**Wave 0.5 update (2026-07-26).** Two cross-cutting passes have now run and their results are
recorded, so a later agent does not repeat them blind:

- **X1 (red team)** ran a full read-only pass and a mutation audit of the two gates. Outputs: the
  mutation result table and the four named gate holes in `FINDINGS.md` **E4**; the corrected
  green-suite claim at the top of `FINDINGS.md`; the filled gate rows in `RESULTS_LEDGER.md`
  Table 4. **All four holes measured OPEN at 18:16 UTC**; the strengthening they require is
  registered as a dated `PREREGISTRATION.md` amendment. X1's Wave-1 owner is still unassigned —
  §9 wants this continuous, not once.
- **Wave-0.5 integration pass** (single agent, after the six concurrent agents finished) reconciled
  the tree: one red test fixed by *making* the newly required CRN declaration rather than dropping
  it, six interface-drift items resolved (see the integration section of `FINDINGS.md`), suite
  233 → **238** with nothing weakened, `ruff check src tests` and `mypy src` clean. Two findings
  worth carrying forward, both of which contradict what the concurrent reports asserted:
  **(a) `pytest-randomly` is not installed**, so every `-p no:randomly` in the recorded history is
  a no-op and no order-independence evidence existed — replaced by `tests/conftest.py` plus a
  14-point seed × file-order sweep; **(b) two tests were genuinely irreproducible** (bare
  `torchsde.sdeint` ignores `torch.manual_seed`), including a 4-sigma moment comparison with its
  reference arm seeded and its model arm not. Both now pinned to a seeded `bm`.
- **Three errors in `RESEARCH_BRIEF.md` itself** are now recorded with their evidence, per brief §1:
  `DECISIONS.md` **D11** (§2's "≈67k params" describes the 5-hidden-layer net, not the 3-hidden
  one the same sentence specifies), **D6** (§4 F9's "tanh-based, non-saturating" is
  self-contradictory), **D7** (§2's Gate-2 "to solver tolerance" is unreachable with
  Euler–Maruyama — with the resolution, which is stronger than what was asked for).
- **No longer blocking (2026-07-28):** `mpinde/` is committed at `65e26df` — `git ls-files mpinde
  | wc -l` → 396, `git status --short | wc -l` → 0 — so §8.1 provenance exists for runs launched
  from that commit onward. `FINDINGS.md` **G17**, closed. Runs recorded before it stay
  inadmissible; that is repaired by re-running, not by editing their rows.

---

## Family A — data loss (§4 F1)

*The question:* pathwise MSE against one realisation forces the drift to absorb noise and drives
`g_φ → 0`. What replaces it?

| id | Route | Key reference | Agent | Status | Blocking statement |
|---|---|---|---|---|---|
| A1 | Euler–Maruyama transition-density pseudo-likelihood | Standard; Aït-Sahalia expansions for higher order | — unassigned — | OPEN | — |
| A2 | Higher-order transition expansions (Ozaki, Aït-Sahalia) | Aït-Sahalia 2002/2008 | — unassigned — | OPEN | — |
| A3 | Signature-kernel scoring rule (strictly proper on path space) | Issa, Horvath, Lemercier & Salvi, NeurIPS 2023 | — unassigned — | OPEN | — |
| A4 | MMD on path or marginal ensembles | — | — unassigned — | OPEN | — |
| A5 | Sinkhorn / entropic OT on marginals (**as a differentiable loss**) | POT | — unassigned — | OPEN | — |
| A5m | W2 on the invariant measure (**as an axis-1 metric**) — split out of A5 in Wave 0.7 | POT | — | DONE (exact only) | Entropic estimator deleted, see **D14**. `metrics.distributional.w2` is exact-OT only, capped at `n = 4096`; `EvalConfig.n_paths = 512`. |
| A6 | Latent-SDE ELBO | Li, Wong, Chen & Duvenaud, AISTATS 2020 | — unassigned — | OPEN | — |
| A7 | SDE-GAN (Lipschitz discriminator; weight clipping as in the paper) | Kidger et al., ICML 2021 | — unassigned — | OPEN | — |
| A8 | Hybrid Lie–Trotter loss (simulation penalty + pseudo-likelihood) | *npj Syst. Biol. Appl.* 2025 | — unassigned — | OPEN | — |
| A9 | Pathwise MSE under **declared** common random numbers | brief §4 F1 | — unassigned — | OPEN | **Conditionally admissible only.** Requires synthetic data, one Brownian path shared by model and reference, and an explicit CRN declaration in the run record. Without all three it is disqualified by §9 CRN-leakage, not merely discouraged. |

**Family-level watch item.** Whichever route wins must be cross-checked on a metric from a
*different* family (§9 metric gaming). A3/A4/A5 are simultaneously candidate losses and candidate
axis-1 metrics — a route may not be evaluated by its own objective. **A5/A5m is the sharpest case
and the reason for the split:** A5m (exact W2) already ships as a metric, so an A5 loss trained on
entropic OT would be scored by its own family. If A5 is ever claimed, its headline number must come
from outside family A.

---

## Family B — physics anchor (§4 F11, forms i–v)

*The question:* "physics-informed" has at least five distinct meanings for an SDE. **They are
different methods with different blind spots and must be compared before being collapsed.**

| id | Form | Residual | Agent | Status | Blocking statement |
|---|---|---|---|---|---|
| B-i | Drift residual | `‖f_θ − f_phys‖²`, symmetric over predicted ∪ true collocation sets — the direct MPINeuralODE carry-over | — unassigned — | OPEN | — |
| B-ii | **Drift–diffusion structural coupling (FDT / CLE)** | `g gᵀ = 2k_BTγ⁻¹` (Einstein relation), or `g gᵀ = S diag{h(X,c)} Sᵀ` (chemical Langevin). **The §3 novelty; no deterministic analogue; the most likely headline.** Gets its own agent from Wave 1. | — unassigned — | **BUILT 2026-07-29; SCOPE REGISTERED, WORDING CORRECTED** | Wired and runnable (`physics_anchor="drift_diffusion"`), which closes the 2026-07-28 P3 defect report. **Admissible on 2 of the 4 registered testbeds, and both refusals are physically correct rather than gaps** — Tier 2's `σσᵀ` varies 9.2× across its box with the correlation changing sign, so a constant FDT target there would be a *false* constraint; Tier 4 is a noise-driven limit cycle with no detailed balance, so there is no Einstein relation to invoke and forcing one would read `diag(σ_q², σ_p²)` off the ground truth (§9 circularity). `sde.train.coupling_refusal` states both, and `Cell.impl()` asks it before a run is paid for. **Tier 3 is the Brusselator since 2026-07-29** (`DECISIONS.md` **D16**): at Schlögl's `D = 1` the propensity cone has no shape, so the anchor was inert there — measured training-free, the shape channel fires on 100% of the Brusselator's IC lattice and *cannot be posed* at `D = 1`. **§3's "the diffusion is determined by the drift" is withdrawn as false on both presets** (`S` rank-deficient; residual blind to inflating `C` by 1e6): what is pinned is the noise *geometry*, with the magnitude bounded from below only. `FINDINGS.md` **G19** is CLOSED and carries the closure. |
| B-iii | Fokker–Planck / generator residual | `∂_t p = −∇·(fp) + ½ Σ ∂²ᵢⱼ((g gᵀ)ᵢⱼ p)` | — unassigned — | OPEN | — |
| B-iv | Martingale residual | `M_t = φ(z_t) − ∫₀ᵗ 𝓛φ(z_s) ds` is a martingale for suitable `φ`; penalise the sample-mean deviation. **Needs no density estimate.** | — unassigned — | OPEN | — |
| B-v | Stationary-measure matching | Match the model's empirical invariant density to the known `ρ_∞ ∝ exp(−2V/σ²)` | — unassigned — | OPEN | — |
| B-0 | No physics anchor | the ablation floor | — unassigned — | OPEN | — |

**Family-level watch items.**

- **Circularity (§9).** If `f_phys` is the exact generating law, "no equations needed" is void.
  Every route here is verified under **approximate, misspecified, and absent** `f_phys`.
- **B-v overlaps axis 2.** Training against `ρ_∞` and then reporting KL/W2 to `ρ_∞` is
  metric gaming by construction. B-v must be scored on axes 3a/3b, which its loss never sees.
- **B-ii is the SPINODE differentiation battleground.** If a reviewer can restate the method as
  SPINODE with a different loss, the contribution is not yet stated correctly (§9).

---

## Family C — continuity formulation (§4 F2)

*The question:* `L_cont` stitches segment ends to *truth*. Stochastically the segment end is a
**distribution**, so a pointwise penalty is a bias term dragging `g_φ → 0` — silently turning the
Neural SDE into a Neural ODE. **This is the single most likely point of failure, because
continuity is the ingredient the method is named after.**

| id | Route | Agent | Status | Blocking statement |
|---|---|---|---|---|
| C1 | LNA / Gaussian transition log-density on the segment — the established multiple-shooting-for-stochastic-systems (MSS) approach from the systems-biology literature. **Read before reinventing.** | — unassigned — | OPEN | — |
| C2 | Distributional continuity: W2 or MMD between segment-end ensembles | — unassigned — | OPEN | — |
| C3 | Diffusion-bridge / pinned formulation | — unassigned — | OPEN | — |
| C4 | Fixed per-segment Brownian paths via a seeded `BrownianInterval`, making pathwise matching legitimate | — unassigned — | OPEN | — |
| C5 | Pointwise `L_cont` carried over unchanged from the ODE method | — unassigned — | OPEN | **Registered a priori as the F2 failure mode, not as a candidate.** Kept in the grid solely as the ablation arm that is *expected* to collapse `g_φ`; a win here would itself need explaining. |
| C6 | MIC-for-SDEs theory: what multiple shooting *means* stochastically | — unassigned — | OPEN | — |

**Mandatory for every run in this family and every run in the repository:** log `E‖g_φ‖` per epoch.
Monotone decay toward the floor (`√D · g_min`, **not** zero) is F2 and disqualifies the run's
distributional claims.

---

## Family D — solver and gradient scheme (§4 F5, F6)

*The question:* there is no `dopri5` here. Which solver, and how are gradients taken through it?
**F6: gradient variance, not bias, is what kills Neural SDE training.**

| id | Route | Order / property | Agent | Status | Blocking statement |
|---|---|---|---|---|---|
| D1 | Euler–Maruyama | strong 0.5; valid for **every** `noise_type`; the default | — unassigned — | OPEN | — |
| D2 | Milstein | strong 1.0, **but requires commutative noise or Lévy areas** | — unassigned — | OPEN | Applicable to Tier-1 diagonal noise; **the commutativity condition fails for the Tier-2 non-diagonal multiplicative diffusion `σ(x)=[[0.7,x₁],[0,0.5]]`.** Using it there without Lévy-area approximation samples the wrong law. |
| D3 | SRK (stochastic Runge–Kutta) with Lévy-area approximation | higher weak order | — unassigned — | OPEN | — |
| D4 | Reversible Heun | algebraically reversible → near-exact gradients at O(1) memory | — unassigned — | OPEN | **Stratonovich-only in torchsde.** Pairing it with `sde_type="ito"` is a silent convention error (D8). Requires an explicit, unit-tested Itô↔Stratonovich drift conversion `f_Itô,i = f_Strat,i + ½Σ_{j,k} g_kj ∂g_ij/∂z_k` before any number from it is admissible. |
| D5 | Stratonovich midpoint | Stratonovich-only; same conversion requirement as D4 | — unassigned — | OPEN | — |
| D6 | Backprop through the solver | accurate, memory-heavy | — unassigned — | OPEN | — |
| D7 | Stochastic adjoint (`sdeint_adjoint`) | O(1) memory, noisier gradients | — unassigned — | OPEN | — |
| D8 | Variance reduction: CRN across compared methods, antithetic variates, control variates | **mandatory, not optional** (§4 F6) | — unassigned — | OPEN | — |

**Preconditions for this family.** (1) The empirical **strong and weak convergence order** of any
solver used must be measured on the analytically solvable OU rig before anything downstream is
trusted. (2) **Diagnostic, mandatory: log per-step gradient SNR.** (3) `BrownianInterval` is
deterministic given `(entropy, query schedule)`, **not entropy alone** — a CRN comparison between
runs with different query schedules (adaptive vs fixed-step, or different `ts` grids) is invalid
without `halfway_tree=True`. This is the most likely way a CRN claim in this repo becomes quietly
false.

---

## Family E — diffusion parameterisation (§4 F8, F3)

*The question:* how is `g_φ` shaped and constrained? Unconstrained `g_φ` produces explosions and
NaNs that look like optimiser bugs. **The inherited ODE Phase-1 architecture sweep says nothing
about this head — it needs its own, run baseline-only so the choice stays decoupled from the
physics and MIC effects.**

| id | Route | Agent | Status | Blocking statement |
|---|---|---|---|---|
| E1 | Isotropic scalar `g = s(z)·I` (`ScalarDiffusion`) | — unassigned — | OPEN | — |
| E2 | Diagonal `g = diag(g₁..g_D)` (`DiagonalDiffusion`, current default) | — unassigned — | OPEN | **Structurally cannot represent the Tier-2 correlated non-diagonal noise.** Reporting a Tier-2 noise-recovery number from a diagonal head is a parameterisation artefact, not a method result. |
| E3 | Full Cholesky `g = L`, `L_ii > 0` (`CholeskyDiffusion`) | — unassigned — | OPEN | Only `g gᵀ` is identifiable (`L` and `LQ`, `Q` orthogonal, give the same law), so any recovery metric must compare **covariances, never factors entrywise**. |
| E4 | Low-rank / structured `g` — `RectangularDiffusion`, `(D, M)` with `M` free of `D` | — unassigned — | **PARTIALLY CLOSED 2026-07-29** | `M > D` is built and config-selectable (`diffusion_head="rectangular"` + `SDEConfig.g_noise_dim`), which is what §5 Tier 3 needs: the CLE has one Brownian channel per *reaction*, and Tier 3 is `D = 2, R = 4` (the Brusselator, since `DECISIONS.md` **D16**; it was Schlögl at `D = 1, R = 4`, which needed the same head for the same reason). Before this, **every** Tier-3 cell raised `noise_dim 1 != 4` at **every** physics anchor while `Cell.impl()` reported it runnable. **Still open:** `M < D` (genuinely low-rank). That regime makes `g gᵀ` singular by construction, so it must not be paired with `em_nll`, which inverts it — the head's own docstring states this and `transition_covariance` rejects it. |
| E5 | Additive (`g` independent of `z`) | — unassigned — | OPEN | The one case where Itô ≡ Stratonovich and "drift is identified exactly" is an honest claim. |
| E6 | Multiplicative / general state-dependent `g` | — unassigned — | OPEN | — |
| E7 | Quadratic-variation initialisation of `g_φ` (§4 F3) | — unassigned — | OPEN | The QV estimator is biased **upward** by relative `f²Δt/(g gᵀ)ᵢᵢ = O(Δt)`. It is an *initialiser*, not an estimator of the truth; reporting it as a recovered `σ` is a discretisation artefact. |
| E8 | Identifiability: `Δt` sweep (§4 F3) | — unassigned — | OPEN | — |

**Family-level constraints.** Positivity via softplus with a floor `g_min > 0` (uniform ellipticity
→ existence and uniqueness of a strong solution and a non-degenerate transition density; exactly
zero diffusion makes the pseudo-likelihood infinite). Lipschitz / linear-growth constraints are
required for the same existence argument and are currently **unverified for the learned head** —
whoever claims a well-posedness property must test it.

---

## Cross-cutting agents (not a family — they audit the families)

| id | Role | Agent | Status | Blocking statement |
|---|---|---|---|---|
| X1 | **Red team (§9).** Active immediately and continuously, not at the end. Attacks: variance collapse, noise-fitting drift, CRN leakage, metric gaming, seed cherry-picking, test-set contamination, discretisation artefact, baseline sandbagging, oracle confusion, circularity, SPINODE differentiation, effect size, degenerate testbed, core-gate drift. | Wave-0.5 pass done; **owner for Wave 1 still unassigned** | ACTIVE | — |
| X2 | **Baselines.** SPINODE reimplementation **first** — it is the near-namespace collision and the single most dangerous related work. Then latent SDE, SDE-GAN, sig-kernel SDE, MPINeuralODE-on-stochastic-data, structured SDE oracle. Equal budget, documented. | — unassigned — | OPEN | — |
| X3 | **Testbeds.** Verify the Tier-1 potential symbolically; build the ladder Tier 0→4. | — unassigned — | OPEN | — |
| X4 | **λ weighting (§4 F7).** GradNorm / NTK / uncertainty balancing; report effective weights; check gradient imbalance, spectral bias, causality violation. `λ_phys = 10` and `lr = 3e-3` from the ODE paper are meaningless once the terms are a log-likelihood and a kernel score. | — unassigned — | OPEN | — |
| X5 | **MIC IC distribution (§4 F10).** Occupation-measure and annealed samplers vs uniform, and the honest resolution of the tension: MIC exists precisely to cover regions the data does not visit, yet sampling off the invariant measure trains the field where the process never goes. | — unassigned — | OPEN | — |
| X6 | **Paper.** Skeleton, notation table, related-work map — **started in Wave 1, not at the end.** Numbers enter LaTeX by generated table only. | — unassigned — | OPEN | — |

---

## Blocked routes (consolidated)

Nothing is blocked on evidence yet — Wave 0 has run no experiments. The entries below are blocked
by **decision**, with the decision recorded in `DECISIONS.md`.

| Route | Blocking statement | Decision |
|---|---|---|
| JAX / diffrax SDE stack | The §6 required baselines (SDE-GAN, latent SDE, stochastic adjoint, reversible Heun) are torchsde-native, and Gate 2 would have to bridge a torch ODE stack to a JAX SDE stack — a gate whose apparatus spans two frameworks cannot distinguish "the stacks disagree" from "the frameworks disagree". | D1 |
| `signatory` | Unmaintained; does not build against modern torch; would make a clean checkout un-installable. | D2 |
| Lotka–Volterra, in any role | Under noise the neutral centre is destroyed and coexistence is lost; no non-trivial stationary distribution, no invariant to preserve, an absorbing extinction state every method reaches — so every method scores similarly badly and the comparison carries no information. Reopening requires a mechanism giving stochastic LV a non-trivial stationary distribution over the reported horizon; a rephrasing does not reopen it. | D3 |
| Second system ABC in `systems/base.py` | Two ABCs is exactly where the ODE and SDE stacks could diverge invisibly — no run would fail. | D5 |
