# PREREGISTRATION — MPINeuralSDE

**Registered: 2026-07-26.** Registered before any comparison run. At the time of registration this
repository has produced **zero training runs** and **zero reported numbers**.

---

> ## **THIS FILE IS APPEND-ONLY.**
>
> **No entry below is ever edited, reworded, softened or deleted.** A later change to the plan is
> recorded as a *new dated entry* in the AMENDMENTS section at the bottom, stating what changed,
> why, and what the change costs in evidential strength. If an amendment weakens a criterion, it
> says so in those words.
>
> **The point of this rule is adversarial.** Brief §9 audits the paper against this file. A
> criterion that was quietly relaxed after seeing the results is indistinguishable, in the final
> artefact, from a criterion that was met — unless the relaxation is on the record with a date.
> Overwriting an entry here is an audit failure of the same class as deleting a losing run.

---

## 1. What is being tested

The closure claim inherited from the deterministic predecessor (brief §2), transported to the
stochastic setting:

> MIC supplies the broad state-space support that the physics residual needs; the physics residual
> pins the field magnitude that MIC leaves loose. A closure, not a weighted sum.

plus the claim that is new and has no deterministic analogue (brief §3):

> In an SDE, physics constrains the **noise**, and often ties the noise to the drift
> (fluctuation–dissipation; chemical Langevin `g gᵀ = S diag{h} Sᵀ`). A physics anchor with a
> drift–diffusion consistency head therefore constrains a channel that MPINeuralODE cannot reach.

**Registered null hypotheses.** Each is a real, publishable outcome, not a failure state:

- **H0-closure.** The physics-only and MIC-only cells are *not* each worse than the combined cell
  by more than the seed CI — i.e. the interaction is additive rather than synergistic.
- **H0-coupling.** The drift–diffusion consistency head contributes nothing beyond the plain drift
  residual.
- **H0-mic.** MIC contributes nothing stochastically; the drift–diffusion head does all the work.
- **H0-ode.** MPINeuralODE run on stochastic data wins. **This is registered in advance as the
  paper's most important negative result**, not as an outcome to be avoided.

If one ingredient does all the work, that is reported and the contribution is renamed accordingly.

## 2. Evaluation protocol (fixed now, for every reported number)

| Item | Registered value |
|---|---|
| Initial conditions | **Held out.** Evaluation ICs are drawn from a dedicated seeded entropy stream and are identical across every method and every seed. |
| Seeds | **≥ 5** model-training seeds per reported cell. Default set `(0,1,2,3,4)` (`EvalConfig.seeds`). |
| Central estimate | mean over seeds |
| Uncertainty (seeds) | **bootstrap 95% CI** over the seed distribution, `n_bootstrap = 1000` |
| Uncertainty (Monte Carlo) | **reported separately** as `MetricResult.mc_stderr` for every distributional metric; `ci95 = 1.96 · mc_stderr` |
| Null-result rule | a gap smaller than the seed CI **or** smaller than the MC error is a **null result** and is reported as one |
| Tuning | all hyperparameter selection on a validation split of held-out ICs; **one** final evaluation per configuration on the reported set |
| Brownian streams | training and evaluation draw from disjoint named entropy streams (`"train"` / `"eval"`) so an evaluated path can never be a trained-on path |
| Pathwise metrics | admissible **only** under explicitly declared common random numbers; otherwise disqualified |
| Discretisation | every headline result re-run at finer `dt` and with a different solver; a result that flips under refinement is not a result |

## 3. The six axes, their metrics, and their bars

Verbatim from brief §6. Held-out ICs, ≥5 seeds, mean ± bootstrap 95% CI, Monte-Carlo error
reported separately.

| Axis | Metric | Bar |
|---|---|---|
| **1. Out-of-sample distribution** | signature-kernel score / MMD and W2 to ground-truth ensemble, unseen ICs | best data-driven method; gap > seed CI **and** > MC error |
| **2. Long horizon → invariant measure** | KL and W2 between empirical model density and exact `ρ_∞` | best; no divergence |
| **3a. Physical consistency — rare events** | MFPT and Kramers rate between wells, relative error | best |
| **3b. Physical consistency — time reversal** | entropy production rate vs known target (0 for the gradient case, known non-zero for the perturbed case) | best |
| **4. Calibration** | CRPS, PIT / rank-histogram uniformity, empirical coverage of nominal 50/90% bands | calibrated, not merely accurate |
| **5. Noise recovery** | error in `g_φ` vs truth; `E‖g_φ‖` not collapsed; FDT/CLE consistency residual | non-degenerate |
| **6. Efficiency** | params, wall-clock, function evaluations | comparable to baselines |

Notes registered with the axes, so they cannot be added later as post-hoc excuses:

- **Axes 3a and 3b are in no training objective.** That is their purpose: they are the
  metric-gaming cross-check of brief §9. A method that wins axis 1 and loses 3a has fit the data,
  not the law.
- **Axis 5 is a guard, not a score.** `E‖g_φ‖` is logged **every epoch of every run** (brief §4
  F2). Monotone decay toward the floor is variance collapse and disqualifies the run's
  distributional claims regardless of its axis-1 number.
- **The old "H drift" conservation axis is not carried over.** Under noise the true invariant
  drifts (Itô: `dH = (∇H·f + ½tr(g gᵀ∇²H))dt + ∇Hᵀg dW`), so "lowest H drift" rewards `g_φ = 0` —
  a collapsed model would win the physical-consistency axis. Axes 2, 3a and 3b replace it. Any
  Itô-corrected invariant metric that is nonetheless reported must have its exact target derived
  and numerically unit-tested first (brief §8.6: no silent metric substitution).

**Bars are registered as the words above, not as numbers.** No numeric threshold is registered,
because no run exists and inventing one would be fabricating a number (brief §8.1).

## 4. Baselines — all required

Every one of these is trained and reported, or its omission is documented with a reason in
`FINDINGS.md` and `RESULTS_LEDGER.md`.

| # | Baseline | Role |
|---|---|---|
| B1 | Plain Neural SDE (no physics, no MIC) | floor |
| B2 | Neural SDE + physics only | ablation arm; tests H0-closure |
| B3 | Neural SDE + MIC only | ablation arm; tests H0-closure |
| B4 | **MPINeuralSDE** (physics + MIC) | the proposed method |
| B5 | **SPINODE** (O'Leary, Paulson & Mesbah, *J. Comput. Phys.* 2022; arXiv 2109.01621) | the near-namespace collision; the single most dangerous related work. Reimplemented from the published description. |
| B6 | Latent SDE + stochastic adjoint (Li, Wong, Chen & Duvenaud, AISTATS 2020) | required |
| B7 | SDE-GAN (Kidger, Foster, Li, Oberhauser & Lyons, ICML 2021) | required, **or** a documented reason for omission |
| B8 | Signature-kernel-trained Neural SDE (Issa, Horvath, Lemercier & Salvi, NeurIPS 2023) | required |
| B9 | **MPINeuralODE run on stochastic data** | if the deterministic model wins, that is the paper's most important negative result |
| B10 | Structured SDE oracle: known drift form, free diffusion | **ceiling for reference, never a defeated competitor** |

**Equal treatment is registered** (brief §8.9): same compute budget, same tuning effort, same
architecture where applicable. The budget each baseline received is recorded per run in
`RESULTS_LEDGER.md`. Baseline sandbagging is the most common fake result in this literature and is
an explicit §9 audit target.

## 5. The ablation grid — this grid *is* the paper

```
{ physics ∈ (none, drift, drift+diffusion-coupling, Fokker–Planck, martingale) }
      ×
{ MIC ∈ (off, on) }
      ×
{ data loss ∈ (F1 candidates) }
```

- **physics**, 5 levels — brief §4 F11 (i)–(v). These are *different methods with different blind
  spots*, registered as such; they are not to be collapsed into one "physics on/off" flag.
- **MIC**, 2 levels.
- **data loss** — the §4 F1 admissible set: transition-density pseudo-likelihood (Euler / Ozaki /
  Aït-Sahalia), signature-kernel scoring rule, MMD, Sinkhorn on marginals, latent-SDE ELBO,
  SDE-GAN. **Pathwise MSE is inadmissible** except under declared common random numbers, which is
  possible only on synthetic data and must be stated in the run record. The exact enumerated level
  set is fixed by a dated amendment below **before** the first comparison run in that family.

**Registered decision rule for the closure claim.** The claim is supported **only** if the
physics-only cell and the MIC-only cell are *each* worse than the combined cell by more than the
seed CI. Additive interaction is reported as additive. A single dominant ingredient is reported as
such and the contribution is renamed.

## 6. Testbeds

| Tier | System | Status |
|---|---|---|
| 0 | Ornstein–Uhlenbeck | **required** — correctness rig only, never a reported result |
| 1 | 2D coupled double well, `ρ_∞ ∝ exp(−2V/σ²)` | **required — primary testbed** |
| 2 | 2D double well, anisotropic multiplicative noise `σ(x)=[[0.7,x₁],[0,0.5]]` | strengthens |
| 3 | Chemical Langevin (Schlögl / Brusselator, Gillespie SSA as truth) | **required if the drift–diffusion coupling head is a headline claim** |
| 4 | Stochastic limit cycle (noisy Van der Pol / FitzHugh–Nagumo) | strengthens |
| 5 | Real dataset | optional; only if Tiers 0–3 are clean |

Registered as required on Tier 1 at minimum: a **`Δt` sweep** and a **noise-amplitude sweep**.
`Δt` sensitivity is a registered *finding*, not a defect to be hidden (brief §4 F3).

**Lotka–Volterra is excluded from this repository entirely** — not as an SDE testbed, not as a
Gate-2 fixture, not in any reported number. Reasoning in `DECISIONS.md` D4.
<sup>[ERRATUM 2026-07-26 — the pointer is wrong: the LV exclusion is **D3**; D4 is the double-well
testbed choice. Every word above is preserved unedited per the append-only rule; only this dated
annotation is added, because a dangling citation misleads a reader who never reaches AMENDMENTS.
Full erratum at the bottom of this file.]</sup>

## 7. Correctness preconditions

No comparison run is registered as valid until both gates pass, and both are re-run after every
change to `core/`:

- **Gate 1** — Tier-0 OU exactness against closed forms.
- **Gate 2** — `σ → 0`: the SDE stack reduces to the ODE stack on the pendulum (error-persisting)
  and on the Tier-1 double well at `σ = 0` (production code path).

## 8. What would falsify the paper's headline

Registered now so it cannot be renegotiated later. Any one of these, observed, is reported in
`FINDINGS.md` as a FAILED entry:

- `E‖g_φ‖` collapses monotonically toward its floor in the MPINeuralSDE cell (variance collapse:
  the "SDE" is secretly an ODE).
- The combined cell's advantage over the best single-ingredient cell is within the seed CI or
  within MC error.
- MPINeuralSDE wins only on metrics from the same family as its own training loss and loses axis
  3a or 3b.
- The result flips under solver refinement or a change of solver.
- The method's advantage exists only at one `Δt`.
- The method is restateable as SPINODE with a different loss, and no experiment distinguishes them.

---

# AMENDMENTS

**Append only. Newest at the bottom. Never edit an entry above this line or an entry already in
this section.**

### 2026-07-26 — OPEN: compute budget is UNKNOWN; the plan is CPU-first

**Status: OPEN.** This entry stays open until a compute budget is known and recorded in a later
dated amendment.

The plan registered above — ≥5 seeds × the full ablation grid (5 physics levels × 2 MIC levels ×
the F1 data-loss set) × the required baseline list × 2+ testbeds × a `Δt` sweep and a
noise-amplitude sweep — is registered **without a known compute budget**. Wave 0 has run no
training at all and has therefore measured no per-run wall-clock. The available hardware at
registration time is a 12-core CPU machine with 24 GB RAM and an MPS device; no GPU allocation is
committed.

The operating assumption is **CPU-first**: every test runs on CPU in seconds, and the first
training runs will be sized to CPU.

**Why this is being registered as an entry rather than left implicit.** The product of the grid
above is large, and the ≥5-seed requirement multiplies it. It is entirely possible that the full
grid at ≥5 seeds does not fit the budget once the budget is known. If that happens, the reduction
— fewer seeds, fewer grid cells, a testbed dropped, a baseline omitted — **must appear as a new
dated amendment in this section stating exactly what was cut and what evidential strength was
lost.** Recording the uncertainty now is what makes a later reduction a *visible* amendment
instead of a silent one that a reader could not distinguish from the original plan.

Registered constraints on any such future reduction:

- The ≥5-seed rule (brief §8.4) is **not** reduced silently. If it is reduced, the amendment says
  so explicitly, in those words, and every affected cell is flagged in `RESULTS_LEDGER.md`.
- A dropped grid cell is reported as **not run**, never as "not applicable" and never omitted from
  the paper's grid table.
- A dropped baseline is reported with a documented reason (brief §8.9 equal treatment, §9 baseline
  sandbagging).
- Reductions are chosen **before** seeing the results of the cells that survive, and the amendment
  records that ordering.

### 2026-07-26 — ERRATUM: §6 cites `DECISIONS.md` D4 for the Lotka–Volterra exclusion; the correct entry is D3

**Nature: pointer correction. No registered criterion is changed, added, weakened or removed.**

Section 6 above ends: *"Lotka–Volterra is excluded from this repository entirely — not as an SDE
testbed, not as a Gate-2 fixture, not in any reported number. Reasoning in `DECISIONS.md` D4."*
That sentence is **not edited**, because this file is append-only and a silent in-place repair is
indistinguishable from a silent in-place relaxation. The correction is recorded here instead.

- The LV exclusion is **`DECISIONS.md` D3** (line 85), "Lotka–Volterra is excluded from this
  repository entirely".
- **D4** (line 129) is "Tier-1 2D coupled double well as the primary testbed" — a different
  decision, which §6's testbed table above depends on separately.

Why this is worth an amendment rather than a shrug: `README.md` says in as many words that the LV
exclusion is what *"a reviewer who knows the ODE paper will ask"* about. A dangling pointer at the
single most predictable reviewer question reads as a fabricated citation, and it appeared in **two**
governance files (`README.md:49` and here), which is the signature of a copy rather than a typo.
The same error in `README.md` **was** corrected in place, that file not being append-only, with a
note recording what it used to say.

Found by the Wave-0.5 red-team pass (`FINDINGS.md`, red-team finding F10).

### 2026-07-26 — Wave 0.5 TIGHTENS the gates *after* Wave 0 passed them

**Nature: strengthening. No registered criterion is weakened, and none is removed.** Registered
here because pre-registration integrity is symmetric: a criterion made *stricter* after the results
were seen must be as visible as one made looser. A reader comparing the Wave-0 and Wave-1 gate
suites would otherwise find assertions that appear in neither the original registration nor any
amendment, and could not tell a strengthening from a retrofit.

**Ordering, stated for the record.** Both gates were run and **passed** before any of this was
written — Gate 1 `21 passed`, Gate 2 `13 passed`, 2026-07-26T18:11:23Z, recorded in
`RESULTS_LEDGER.md` Table 4. The tightening is therefore *not* a response to a failing gate. It is
a response to a **mutation audit of the passing gates** (`FINDINGS.md` E4), which injected 8 known
bugs and found that 1 survived with the suite 209/209 green and that 2 further classes of error are
invisible to both gates by construction. **Passing was measured to be insufficient**; that is the
justification, and no result from the method influenced it, because no training run exists.

**Registered constraints on the strengthening — all four bind every Wave-0.5 and later agent:**

1. **No hole may be closed by weakening or deleting a test.** The test count is a floor:
   **209 collected at 2026-07-26T18:15:03Z** (`pytest tests --collect-only -q`). It may rise; a
   drop is an audit failure of the same class as deleting a losing run. Adding `skip`, `xfail`, or
   a loosened tolerance to make a hole "closed" counts as a drop.
2. **Every new assertion carries a non-vacuity companion.** An assertion that would pass on zeros
   is not a test. Concretely: `assert abs(q - expected) < tol` must be paired with `assert |q| >
   <floor>` on the quantity constrained, so a degenerate input cannot satisfy it silently. Hole 1
   below additionally requires `seg_len > 1`, because the only existing path to the code under test
   runs at `seg_len == 1`, where the bug it targets is invisible.
3. **Every tolerance is derived from a stated quantity** — an ULP count, a Monte-Carlo standard
   error, a discretisation order — and the derivation is written next to it. Never
   reverse-engineered from an observed value. The defect at `tests/test_cle.py:125` (`err < 1e-15`
   asserted on a quantity whose unit roundoff is `eps·max|C| = 1.0733e-15`, failing on 60/2000
   seeds) is exactly that mistake and is the worked example.
4. **A closed hole is demonstrated by the mutation, not asserted.** Closure means: the named
   mutation is re-injected and the new assertion fails. `FINDINGS.md` E4 carries the reproduction
   procedure, including the editable-install hazard that silently voids the whole audit.

**The four targets, and their status when this entry was written.** Status measured
2026-07-26T18:16 UTC by the one-line check recorded with each hole in `FINDINGS.md` E4.

| Hole | What the added assertion must pin | Assertion landed as of 18:16 UTC? |
|---|---|---|
| 1 — MIC boundary index (`ode/train.py::_mic_rollout`); mutation M4b survives with the suite green | `true_starts` equals `[gt[(k+1)·seg_len]]` exactly, at `seg_len > 1`, called directly rather than re-derived in the test body | **NOT YET — no test references `_mic_rollout`** |
| 2 — Itô↔Stratonovich swap, invisible to both gates | on a *multiplicative*-noise system, the measured Itô−Stratonovich gap equals the analytic `½Σ g_kj ∂g_ij/∂z_k` correction, **and** that gap is visibly non-zero | **NOT YET — no multiplicative arm in `test_gate2_limit.py`** |
| 3 — a uniformly rescaled `g_φ` passes the `σ→0` gate | the **absolute** leading coefficient of the first-order fit, not only its relative convergence (which is a ratio of errors and cancels any constant factor on `g`) | **NOT YET — only the scale-invariant relative check is asserted** |
| 4 — `L_cont` degeneracy hangs on one assertion outside both gates | closed automatically by Hole 1 | **NOT YET**, dependent on 1 |

**This table is deliberately a list of "not yet".** Four other Wave-0.5 agents own those test files
and were working concurrently; this entry records the registered *commitment* and the state at the
moment it was registered, so that a later reader can tell which assertions were promised in advance
from which were added afterwards and back-filled. **Whoever lands one appends a dated follow-up
line to this section naming the test and the mutation it was demonstrated against.** An empty cell
that stays empty is itself the finding, and it stays visible either way.

### 2026-07-26T18:22Z — FOLLOW-UP to the entry above: all four assertions have landed

Recorded 6 minutes after the table above, by the same agent, under its own instruction. The "not
yet" column is now "landed" in all four rows:

| Hole | Assertion that landed | Where |
|---|---|---|
| 1 | `true_starts` pinned by `torch.equal` against `[gt[(k+1)·seg_len]]` at `seg_len = 10`, with non-vacuity gaps `> 1e-2` against **both** wrong choices §2 names (off-by-one, and the detached launch state) | `tests/test_integration.py::test_mic_rollout_targets_the_true_state_at_the_next_segment_boundary` |
| 2 | Tier-2 multiplicative-noise arm added — `DoubleWellMultiplicative` imported and a convention section added, so the fixture no longer has `∂g/∂z ≡ 0` | `tests/test_gate2_limit.py` |
| 3 | check (4): `abs(coefficients[-1]/expected_coefficient - 1) < 0.02`, with `expected_coefficient` a **required keyword-only argument**, so no call site can omit it and silently keep the scale-invariant behaviour | `tests/test_gate2_limit.py::_assert_first_order` |
| 4 | closed by Hole 1's test, which pins the target against the detached launch state explicitly | as Hole 1 |

Gates: Gate 1 `21 → 22 passed`, Gate 2 `13 → 15 passed`, both green at 18:22:33Z. Suite collected
**209 → 233**. **Constraint 1 held** — the count rose; nothing was skipped, xfailed or deleted.

**Constraint 4 is NOT yet demonstrated and this entry does not claim it.** Registered closure means
the named mutation is re-injected and the new assertion *fails*. What is recorded above is that the
assertions exist and the gates pass — which is strictly weaker. The mutation re-injection is owed
by the agents that landed each assertion and is tracked as gap **G17-holes** in `FINDINGS.md` until
it is reported here as a further dated follow-up.

### 2026-07-26 — FOLLOW-UP: constraint 4 (mutation-demonstrated closure), partially discharged

Recorded by the Wave-0.5 **integration** agent, after the six concurrent agents finished. The entry
above states that constraint 4 was not demonstrated and owes a dated follow-up. This is that
follow-up, and it discharges the constraint for **the five tests added during integration only**.

Method: each mutation injected into a shadow copy of `src/` selected by `PYTHONPATH`. The shadow was
first verified to be the module actually imported (`mpinde.core.config.__file__` resolving inside the
shadow, plus a marker string read back) — the editable-install hazard recorded in `FINDINGS.md` E4
silently voids this kind of audit otherwise.

| # | mutation | failing test |
|---|---|---|
| 1 | `RunConfig.__post_init__` CRN-leakage equality check removed | `test_core.py::test_runconfig_rejects_a_shared_brownian_stream` |
| 2 | `comparison` given a default (`= "crn"`), undoing the F12 tightening | `test_metrics.py::test_the_pathwise_metrics_refuse_an_undeclared_comparison` |
| 3 | an unregistered `-> MetricResult` function added to `metrics/calibration.py` | `test_metrics.py::test_every_metric_result_function_is_registered` |
| 4 | `collapse_verdict` requires 10 half-lives instead of 1 | `test_no_collapse.py` — both new tests |
| 5 | `collapse_verdict` Spearman monotonicity condition (ii) deleted | `test_no_collapse.py::test_the_collapse_criterion_uses_all_three_of_its_conditions` |
| 6 | `collapse_verdict` half-life measured from zero rather than from the floor | as 5 |

**Why this was worth doing, in one result.** Mutations 5 and 6 **escaped** the first version of the
new detector-agreement test. Both training arms — the collapsing arm and the CRN control — returned
an unchanged verdict with condition (ii) deleted outright, and again with the half-life measured
from zero. The test asserted the right thing and still could not see either bug. That is precisely
the assertion-exists-≠-mutation-caught failure this constraint was written to catch, observed on an
assertion written by an agent who had just read the constraint. Both are now caught, by two
constructed curves that isolate one condition each and that assert their own discriminating
property so they cannot silently stop discriminating.

**Still owed.** Constraint 4 remains undischarged for the assertions added by the other five
Wave-0.5 agents (`test_nets.py`, `test_gate1_ou.py`, `test_gate2_limit.py`, `test_integration.py`,
`test_cle.py`). Those agents reported their own mutation tables in their hand-off notes; those
tables are **attributed to them and were not re-run here**, so they are testimony, not measurement,
until someone re-runs them. Gap `G17-holes` in `FINDINGS.md` stays open for that reason.

Suite at the time of this entry: **238 collected, 238 passed**, green on 14 distinct global seeds
crossed with 14 distinct test-file orderings. Constraint 1 (count must not fall) held throughout:
209 → 233 → 238.

### 2026-07-27 — DECISION: compute budget ≈ **GBP 50** of cloud GPU; the **full** §6 grid on **all four** testbeds; three-stage execution with a pilot decision rule fixed **now**

**Nature: the user's decision, registered.** This entry answers the `Status: OPEN` of the
2026-07-26 entry *"compute budget is UNKNOWN; the plan is CPU-first"*. That entry is **not edited**
and its `OPEN` line is left standing, per the append-only rule — a reader must be able to see that
the plan was registered before the budget was known, and what it said at the time. Read the two
entries together; this one supersedes it on budget and on execution plan only.

---

#### 1. Compute budget

**≈ GBP 50 of cloud GPU.** This replaces "unknown / CPU-first". CPU-first is retained for the
correctness gates and for stage 1 (below), not for the comparison runs.

The budget is a **money** budget, not a wall-clock or GPU-hour budget. GPU-hours and runs-per-pound
are **[NOT MEASURED]** — they are produced by `experiments/costing.py` and the concurrency probe,
and no number appears in this file until they are.

#### 2. Scope: the full §6 grid as written

No cell is dropped at registration time.

```
5 physics anchors  ×  2 MIC  ×  6 data losses          =  60 cells
60 cells           ×  5 seeds                          = 300 runs   (grid, per testbed)
9 baselines        ×  5 seeds                          =  45 runs   (baselines, per testbed)
                                                         ---------
                                                         345 runs   per testbed
345 runs           ×  4 testbeds                       = 1,380 training runs
```

**1,380 is the registered planning figure.** Three qualifications on it are registered with it, so
that a later correction to the arithmetic is not mistaken for a scope change:

- **The 6 data-loss levels are a *count*, not yet an *enumeration*.** §5 above requires the exact
  level set to be fixed by a dated amendment **before the first comparison run in that family**;
  that amendment is still owed. The §4-F1 admissible set read as six families —
  transition-density pseudo-likelihood, signature-kernel score, MMD, Sinkhorn on marginals,
  latent-SDE ELBO, SDE-GAN — is the natural reading of "6" and is **not** hereby registered as the
  enumeration. Pathwise MSE remains inadmissible except under declared CRN.
- **The 9 baselines vs §4's ten rows.** §4 registers B1–B10. Nine is B1, B2, B3, B5, B6, B7, B8,
  B9, B10 — i.e. B4 (MPINeuralSDE) counted as the method rather than as a baseline. B1–B3 are also
  *grid cells* (physics none/on × MIC off/on), so up to 3 × 5 × 4 = 60 of the 1,380 may be a
  double-count. **1,380 is therefore an upper bound.** The exact de-duplication between §4's
  baseline list and §5's grid is fixed by a dated amendment before the full run launches. It can
  only reduce the count; a reduction from de-duplication is *not* a scope reduction and will be
  labelled as such.
- **1,380 EXCLUDES the sweeps that §6 above already registers as required on Tier 1** — the `Δt`
  sweep and the noise-amplitude sweep. Their run count is **[NOT FIXED]** and must be added to the
  budget, not absorbed silently. Tier 0 (OU) is correctly excluded: it is a correctness rig, never
  a training run or a reported result.

#### 3. Testbeds: all four

| Tier | System | Registered role in this plan |
|---|---|---|
| 1 | 2D coupled double well | **primary** |
| 2 | 2D double well, anisotropic multiplicative noise | full grid |
| 3 | Chemical Langevin (Schlögl / Brusselator) | full grid; **the tier that tests the §3 coupling head** |
| 4 | Stochastic Van der Pol | full grid |

Tier 3 moving from "required **if** the coupling head is a headline claim" (§6 above) to
unconditionally in scope also resolves open decision **O7** in `DECISIONS.md` in the affirmative
direction: the coupling head is being run as a headline claim, and §5 of this plan is the test of
whether it survives as one.

#### 4. Three-stage execution, each stage gated

| Stage | What it is | Hardware | Gate to the next stage |
|---|---|---|---|
| **1. Sanity** | one real ledger row, end to end, and the **measured per-run cost** everything downstream is sized from | this Mac (CPU; MPS permitted for training only — `DECISIONS.md` D12) | a `RESULTS_LEDGER.md` row exists with config, git SHA, seed, raw output, and a measured wall-clock |
| **2. Pilot** | *"will the full experiment give good results?"* — answered **before** the money is spent | cloud GPU, smallest sufficient | **the decision rule in §5 below, fixed before any pilot run** |
| **3. Full** | the 1,380 runs | cloud GPU | pilot verdict = GO **and** a cost approved by the user in a dated amendment quoting the measured GBP/run |

**Stage 3 has two independent gates and needs both.** A GO verdict on a plan that costs more than
GBP 50 is not authorisation to run it, and an affordable plan that failed the pilot is not
authorisation either.

**Test-set hygiene across all three stages (brief §8.3), registered explicitly because the pilot is
where it is most likely to be violated:** stages 1 and 2 evaluate on the **validation** split of
held-out ICs only. **The pilot never touches the reported test ICs.** Every hyperparameter the full
run inherits from the pilot is traceable to the validation split; §9's test-set-contamination audit
checks exactly this. Pilot runs are tagged `stage=pilot` in `RESULTS_LEDGER.md`, are **not** paper
results, and stay in the ledger whatever they say (§8.7).

#### 5. THE PILOT'S DECISION RULE — fixed here, before any pilot run

Written now, with no pilot number in existence. A go/no-go rule written after seeing the pilot's
numbers is not a decision rule, it is a rationalisation, and §9's audit is designed to catch it.
**Each rule below names what is measured, the threshold, and the consequence.** Consequences are
binding: "restate the claim" means the paper's claim changes, not that the threshold is revisited.

**Pilot shape (minimum, so the rules are well-defined).** Tier 1 (primary) **and** Tier 3 (required
for rule P3); the four ablation corners (physics ∈ {none, drift, drift+diffusion-coupling} × MIC ∈
{off, on} at minimum spanning the combined cell and both single-ingredient cells); ≥ 3 seeds — the
≥5-seed rule (§8.4) binds **reported** numbers, and the pilot reports none; reduced epochs, recorded
per run. Any pilot smaller than this cannot evaluate the rules below and does not count as the
pilot.

| # | Measured | Threshold | Consequence — binding |
|---|---|---|---|
| **P1** | `mpinde.sde.train.collapse_verdict(trace, floor=sqrt(D)·g_min).collapsed` on `E‖g_φ‖` in the MPINeuralSDE cell | `collapsed` is `True` on **≥ 2 pilot seeds** | **NO-GO. Hard stop; the full run does not launch.** This is prereg §8's first falsifier: the "SDE" is secretly an ODE. The fix is a change to the model or the loss, after which the pilot is **re-run from scratch as a new dated pilot** — a fix validated on the same pilot that motivated it is a tuned result. |
| **P2** | Required seeds `n_req` for the combined-vs-best-single-ingredient gap, computed as `n_req = ceil((1.96 · s_eff / Δ)²)` with `Δ` the observed gap and `s_eff² = s_seed² + s_MC²` (MC error enters in quadrature, §8.5) | `n_req > 15` | **The §6 design cannot succeed as written.** The closure claim is not reachable at any seed count this budget can buy. The claim is **restated** — as an effect-size-with-CI report, or as a null result — in a dated amendment, before the full run. Not: "run it anyway and hope." |
| | | `5 < n_req ≤ 15` | Seeds are raised to `n_req` for the affected cells, the budget is re-priced at the new count, and **the seed increase is itself a dated amendment** (it changes the registered design). |
| | | `n_req ≤ 5` | The registered 5 seeds stand. |
| **P3** | On **Tier 3**: physics = `drift+diffusion-coupling` vs physics = `drift`, on the axis-5 CLE consistency residual **and** on the axis-1 distributional metric | the coupling cell is **not** better than the drift-only cell by more than `max(seed CI, MC error)` on **either** | **The §3 headline is not supported.** The drift–diffusion consistency head is not the contribution. The contribution is **renamed** in a dated amendment, Tier 3's status is revisited, and `DECISIONS.md` O7 is resolved on that basis. The full run may still proceed — under the renamed claim. |
| **P4** | Whether the winner wins only on metrics of its own loss family — axis 3a (MFPT / Kramers rate) and 3b (entropy production), which no training loss sees | the combined cell loses **both** 3a and 3b while winning axis 1 | **NO-GO for the headline as written** (prereg §8, third falsifier; §9 metric gaming). The full run proceeds only with the claim restated to what 3a/3b support. |
| **P5** | Measured cost from stage 1 + the concurrency probe, extrapolated to 1,380 runs (+ the §2 sweeps) | projected cost **> GBP 50** | **Not a NO-GO — a scope decision, and it goes to the user.** The reduction is registered under §6 below. The full run does not launch on an unapproved overspend. |

**Rules P1–P4 are evaluated on the pilot's validation split.** No rule above may be re-evaluated
after seeing test-set numbers.

#### 6. KNOWN RISK, registered: 1,380 runs on GBP 50 may not fit

**Stated plainly: it may not.** The runs are 33k-parameter MLPs on 2–3-dimensional states stepped
sequentially through an SDE solver — a kernel-launch-bound rather than FLOP-bound workload, which
is *why* many configurations may be able to share one GPU at little marginal cost, and equally why
a serial execution of 1,380 runs may be unaffordable. Feasibility is therefore **being measured**,
not assumed, by `experiments/costing.py` and the concurrency probe. Both directions are open.

Every quantity that would decide it is currently **[NOT MEASURED]**:

- per-run wall-clock (any device) — **[NOT MEASURED — stage 1]**
- runs that fit concurrently on one GPU before per-run wall-clock degrades — **[NOT MEASURED — concurrency probe]**
- GBP per run, and the projected total for 1,380 (+ sweeps) — **[NOT MEASURED — `experiments/costing.py`]**

No cost, throughput, or projection appears anywhere in this repository until it traces to a command
that was run. An extrapolation states its measured basis, its extrapolation factor, and its
uncertainty **separately** (brief §8.1).

**If it does not fit, the scope reduction is a dated amendment in this section, stating what was cut
and what it cost the paper.** Not a silent shrink. The 2026-07-26 entry above already binds the form
of any such reduction and those constraints are carried forward unchanged and unweakened:

- the ≥5-seed rule is not reduced silently; if reduced, the amendment says so in those words and
  every affected cell is flagged in `RESULTS_LEDGER.md`;
- a dropped grid cell is reported as **not run**, never as "not applicable", and never omitted from
  the paper's grid table;
- a dropped baseline is reported with a documented reason (§8.9 equal treatment; §9 baseline
  sandbagging);
- **reductions are chosen before seeing the results of the cells that survive**, and the amendment
  records that ordering.

One addition to those constraints, specific to a money budget: **the amendment records the measured
cost figure that forced the cut**, so a reader can check the reduction against the arithmetic that
justified it. §8.2 exists precisely so that a reduction under budget pressure stays visible.

---

### 2026-07-27 — CORRECTION: two contradictory versions of the pilot's decision rule existed. One rule now, in code, cited from here

**Nature: a correction to the entry immediately above, made *before* the pilot was re-run and
before any pilot number was looked at.** The 2026-07-27 entry above is **not edited** and its P1–P5
table is left standing exactly as written, per the append-only rule — a reader must be able to see
what was registered, what was actually implemented, and that the two were different. Read the two
entries together; this one supersedes the earlier P1 and P2 rows, and adds the P4 and P5
implementations that were registered but absent.

#### 1. What was wrong

An adversarial audit of `src/mpinde/experiments/` found the registered rule and the coded rule were
**different rules**. Four confirmed defects, each with a file:line:

- **B1 — P2 was two different statistics.** This document registered a CI-width criterion,
  `n_req = ceil((1.96·s_eff/Δ)²)`. `power.py:216 required_seeds()` implemented an 80%-power
  noncentral-t inversion on `d = gap/seed_sd`. Measured divergence at equal effect size,
  reproduced by `power._selftest` assertion 10:

  | `d` | registered (CI-width) | coded (80% power) |
  |---|---|---|
  | 0.5 | 16 | 34 |
  | 0.6 | 11 | 24 |
  | 0.8 | 7 | 15 |
  | 1.0 | 4 | 10 |

  At `d = 0.6` the registered rule says "the design cannot succeed, restate the claim" and the code
  says "CONDITIONAL, buy 24 seeds". The thresholds also disagreed: this document declared the design
  unsalvageable above `n_req > 15`; `exp2_pilot.SEEDS_INFEASIBLE` was `25`.
- **B2 — the coded effect size dropped Monte-Carlo error, and that bias argued for spending.**
  `power.py:419` used `d = gap/seed_sd`; §8.5 and this document's P2 both require `s_MC` in the
  quadrature. On the pilot's own numbers `seed_sd = 0.00278` and `mc_stderr = 0.00556` — **MC error
  is 2.0× the seed spread** — so the coded `d` was 2.24× too large and its `n_req` correspondingly
  too small. B1 and B2 bias in opposite directions and cross at `gap ≈ 0.007`; **below that, the
  regime this pilot is actually in, the code authorised spending this document forbade.**
- **B3 — P4 and P5 were absent from the code.** `_decide` implemented P1, P2 and P3 only. Axes 3a
  and 3b were not computed at all, so the metric-gaming falsifier could not be evaluated, and no
  cost was ever compared with the budget. The pilot could not evaluate its own registered rule.
- **B4 — P1 tested the wrong thing.** This document registers `collapsed` on **≥ 2 seeds of the
  MPINeuralSDE cell**; the code used `any_collapsed` — any cell, any seed. Experiment 1 has already
  recorded F2 firing on `NeuralSDE+phys` at seed 1 only, which the code would have treated as a hard
  NO-GO and this document would not.

#### 2. The rule that is now in force, and why it is that one

**`src/mpinde/experiments/power.py` is the single source of truth.** This document cites it by
function name so the two cannot drift apart again:

| Registered quantity | The function that defines it |
|---|---|
| effect size | `power.GapStat.d_eff` = `gap / power.GapStat.s_eff` |
| noise bar for win / tie / lose | `power.GapStat.noise_floor` = `max(s_seed, s_MC)` |
| seeds required | `power.required_seeds(d_eff, paired=True)` at α = 0.05, power = 0.80 |
| P2's three bands | `power.seed_band(n_req)`, on `power.SEEDS_REGISTERED = 5` and `power.SEEDS_INFEASIBLE = 15` |
| P1's cell and threshold | `exp2_pilot.HEADLINE_CELL = "both"`, `exp2_pilot.P1_MIN_COLLAPSED_SEEDS = 2` |

**The rule adopted is neither of the two that existed. It takes the correct half of each.**

1. **80% power, not CI width.** `1.96·s/√n ≤ Δ` is the requirement that the interval exclude zero
   *when the observed gap equals its own expectation* — a ~50%-power design. "The design can
   succeed" must not mean "half the time". The noncentral-t inversion is the textbook quantity and
   reproduces Cohen (1988) Table 2.4.1 exactly (`power._selftest` assertion 1).
2. **Monte-Carlo error is in the denominator**, as this document registered and the code did not:
   `s_eff = sqrt(s_seed² + s_MC²)`. §8.5 makes MC error a real error bar; an effect size that
   ignores it is an effect size measured against the wrong noise.
3. **The quadrature is knowingly conservative and the direction is recorded.** `s_seed` is the sd of
   the *observed* per-seed differences and therefore already contains each run's evaluation noise,
   so adding `s_MC` in quadrature double-counts whatever part of that noise is independent across
   cells. It is kept because the double-count can only *raise* `n_req`, and a seed budget that errs
   high never authorises an unaffordable run. The size of the over-count is bounded and reported: if
   `s_MC` were an independent contribution to the paired difference then `s_seed ≥ s_MC` would have
   to hold, and on this pilot it does not (0.00278 vs 0.00556) — so most of `mc_stderr` is
   common-mode (the four cells share one validation-IC set and one ground-truth Brownian stream,
   both of which cancel in the difference). The true `s_eff` lies between `s_seed` and the quadrature
   value; `PowerResult.d_paired` carries the un-floored reading beside `d_eff` so the sensitivity is
   visible rather than argued.
4. **The two null bars stay separate from the effect-size denominator.** §8.4 ("below the seed
   spread is null") and §8.5 ("below MC error is null") are two bars each of which a gap must clear
   on its own, so `noise_floor = max(s_seed, s_MC)` decides win / tie / lose while `s_eff` decides
   how many seeds. Using the quadrature for both would invent a third bar neither rule states.

**Why this is not a rationalisation, stated as arithmetic.** The adopted rule is **uniformly
stricter than both rules it replaces**, at every effect size and every `s_MC/s_seed` ratio: against
the code it has the same power target and a denominator that is never smaller; against this
document's earlier P2 it has the same denominator and a higher power target, worth a fixed
`((1.96+0.842)/1.96)² = 2.04×` plus the t-correction. Both inequalities are asserted over a grid in
`power._selftest` assertion 9. A mid-project change to a decision rule is defensible only if it
cannot have been chosen to make the answer easier; this one cannot, by construction.

**Thresholds are this document's, unchanged.** `SEEDS_REGISTERED = 5` and `SEEDS_INFEASIBLE = 15`
stand; `exp2_pilot`'s competing `25` is deleted. Note plainly what this means: the registered
threshold is now applied to a **strictly harder statistic**, so the P2 gate is *harder to pass than
it was registered*. That is the safe direction. Raising the ceiling to 25 after discovering the two
rules disagreed would have been the §9 failure this correction exists to prevent.

#### 3. Assumptions of the power calculation — stated, and checked where checkable

The noncentral-t inversion assumes the per-seed differences are i.i.d. normal. Independence holds by
construction (`seed_everything(s)` per run). Normality does **not**, and at `n = 3` it cannot be
tested — Shapiro-Wilk on three points has essentially no power, so running it would manufacture a
reassuring p-value. `power.compare_cells` therefore does four things instead of assuming:

- reports `PowerResult.normality_tested = False` below `n = 8`, and **runs Shapiro-Wilk at `n ≥ 8`**,
  recording `normality_p` and warning in `PowerResult.notes` when it rejects — at which point the
  t-based `n_req` is not to be trusted and the permutation and bootstrap readings are the ones to
  use;
- runs an **exact permutation test** (`power.exact_permutation_p`) assuming only exchangeability —
  no normality, no equal variance;
- reports `min_attainable_p`, the smallest two-sided p the design *can* produce: at `n = 3` that is
  0.25 paired and 0.10 unpaired, so **a 3-seed pilot cannot reach p < 0.05 by any rank or
  permutation argument, whatever the data look like**. A p-value at that floor is saturation, not
  significance;
- reports `seeds_required_conservative`, the requirement re-evaluated at the lower end of a
  percentile bootstrap for `d_eff` (all `n^n` resamples enumerated at these sizes), flagged
  `bootstrap_reliable = False` below 5 seeds and to be read as an order of magnitude.

The binding number for P2 remains the point estimate `power.seeds_required`; the conservative
bootstrap value is reported alongside and is the number to budget against. A second binding
threshold on a bootstrap from three points would be inventing precision.

#### 4. P1, P4 and P5 as now implemented

- **P1** measures `exp2_pilot.HEADLINE_CELL` (`"both"` = MPINeuralSDE) only, and fires at
  `P1_MIN_COLLAPSED_SEEDS = 2`, as registered. A collapse in any other cell is **recorded and
  reported** (`collapse["any_collapsed"]`, `collapse["per_cell"]`, and the `P1` outcome's
  `other_cells_collapsed`) but is not a gate: a baseline losing its diffusion is a fact about the
  baseline. Consequence for the pilot's shape: stage (a) now trains **all** headline seeds before
  short-circuiting, because a short-circuit after one seed can only evaluate a different,
  unregistered rule. The extra cost is at most `len(seeds) − 1` runs, and only in the case that
  stops the project.
- **P4** is implemented in `exp2_pilot._p4` and fires when the combined cell **wins axis 1** and
  **loses both** axis 3a (MFPT relative error) and axis 3b (entropy-production error against the
  exact Tier-1 target of 0), all three decided by `GapStat` against `noise_floor`. A gap inside the
  bar is a **tie**, not a loss, so noise cannot fire the rule. Axes 3a and 3b come from
  `experiments.evaluation.six_axis_report` — the same code Experiment 1 and Experiment 3 use — and
  are not reimplemented.
- **P5** is implemented in `exp2_pilot._p5_cost` and reads `experiments.costing` for every figure,
  so the quote traces to the commands recorded on `costing.MEASURED_CPU`. It re-prices the grid at
  `n_req` seeds when P2's band is `"raise"`, gates on the **on-demand** CPU rate (not spot, whose
  discount is not guaranteed at launch), and budgets against `Quote.gbp_high`.

**Three states, not two, for every rule.** A rule that cannot be evaluated returns `unavailable`,
which is **never a pass** and always blocks a `GO` — an unmeasured `costing.MEASURED_CPU`, a blocked
Tier-3 coupling probe, a long rollout that diverged, or an MFPT with no barrier crossings all land
here. "We could not check" and "we checked and it was fine" are different statements and only one of
them licenses spending. All five rules are evaluated and reported on every run, fired or not, with
one ledger column each, so the pilot can be checked against this table line by line.

#### 5. What this correction does not change

No metric, no baseline, no ablation cell, no testbed, and no reported number. The ≥5-seed rule,
the six axes, the 1,380-run planning figure and the GBP 50 budget are untouched. The pilot has not
been run under the new rule at the time of this entry; the rule is fixed first, which is the whole
point of writing it here.

---

### 2026-07-28 — ENUMERATION: the six §4-F1 data-loss levels, fixed by name

**Nature: an enumeration owed since registration, not a scope change.** §5 above registers the
data-loss axis as "F1 candidates" and requires the exact level set to be fixed by a dated amendment
*before the first comparison run in that family*; the 2026-07-27 entry repeats that the "6" in
`5 × 2 × 6 = 60` is a **count** and explicitly declines to register any enumeration. This entry
registers it. The count is unchanged at 6, so the 60-cell / 345-run / 1,380-run arithmetic above
stands unaltered. Approved by the user on 2026-07-28.

**The six levels, by `REGISTRY.md` family-A id, with the config string each will use and a measured
feasibility note.**

| # | Route | `cfg.sde.data_loss` | Feasibility, measured 2026-07-28 |
|---|---|---|---|
| 1 | **A1** Euler–Maruyama transition-density pseudo-likelihood | `em_nll` | A working implementation exists in the predecessor package at `mpineuralode/sde/losses.py::em_nll_loss`, so this is a port with a reference to differential-test against, not research — but that reference is **diagonal-only** (`var = g**2 * dt`) and `mpinde` must handle general matrix `g` (§5 Tier 2's noise is non-diagonal). No new dependency. Lowest-risk of the unbuilt levels and the natural default for `DECISIONS.md` O1. |
| 2 | **A9** Pathwise MSE under **declared** CRN | `pathwise_mse` | The only level implemented before 2026-07-28 (`_IMPLEMENTED["data_loss"] = ("pathwise_mse",)`). Registered as the **control arm, not a contender**: family A exists because pathwise MSE drives `g_φ → 0`, and its presence in the grid is what makes that visible. Admissible only under the three `REGISTRY.md` A9 conditions (synthetic data, one shared Brownian path, explicit CRN declaration in the run record); without all three it is disqualified by §9 CRN-leakage. |
| 3 | **A4** MMD on marginal / path ensembles | `mmd` | Not implemented; declared as planned. Needs no dependency beyond torch — a kernel and a double sum. Cheapest of the unbuilt levels. |
| 4 | **A5** Sinkhorn / entropic OT on marginals, **as a differentiable loss** | `sinkhorn` | Not implemented. POT **is** installed and importable (`ot 0.9.7`). **`DECISIONS.md` D14 must not be cited as evidence against this row** — D14 deleted `_w2_sinkhorn`, a `.numpy()`/POT/bootstrap **metric**, and its own Scope section says so in as many words. Watch item carried from `REGISTRY.md` family A: A5m (exact W2) already ships as an axis-1 metric, so if A5 ever wins, its headline number **must** come from outside family A. |
| 5 | **A6** Latent-SDE ELBO | `latent_elbo` | Not implemented. `torchsde 0.2.6` supplies the stochastic adjoint, so no new dependency. Shares its implementation with baseline **B6** (Li et al. 2020) — one build serves both, which is the argument for including it over a cheaper route. Note `src/mpinde/baselines/` is empty, so this level and B6 are the same piece of unwritten work. |
| 6 | **A3** Signature-kernel scoring rule | `sig_kernel` | Not implemented, **and its dependency does not resolve.** Measured: `uv pip install --dry-run sigkernel` → *"sigkernel was not found in the package registry"*; `-e ".[sig]"` fails identically; control `requests` resolved in 75 ms, so the resolver had network. `pyproject.toml`'s `sig` extra is **unresolvable as declared**. Registered *with the substitution rule below* rather than omitted, because it is the only strictly-proper path-space scoring rule in the set and `DECISIONS.md` D2 calls it likely both the best training objective **and** the best axis-1 metric. |

**Pre-declared substitution for level 6, fixed now so it cannot be chosen after seeing results.**
If `sigkernel` cannot be installed from its upstream source and made to run on CPU on the Tier-0
rig by the time the family-A comparison launches, level 6 becomes **A2 — higher-order transition
expansion (Ozaki / Aït-Sahalia)**, and the substitution is recorded as a further dated line here
quoting the install failure. The substitution is deliberately **not** to MMD: MMD is already
level 3, and substituting it would silently collapse the axis from six levels to five while the
grid table still said six. D2's MMD fallback governs **axis 1's metric**, a different question,
unaffected by this.

**Excluded from this axis, with reasons, so the exclusions are visible.**

- **A7 (SDE-GAN)** — stays as baseline **B7** only. It is an adversarial training *procedure* with
  its own discriminator, not a drop-in `L_data` for the shared MPINeuralSDE net; running it as a
  grid cell would put a differently-architected method in a row that §8.9 equal treatment reads as
  an ablation of ours.
- **A2** — held in reserve as the level-6 substitution above.
- **A8 (hybrid Lie–Trotter)** — a *combination* of levels 1 and 2 rather than an independent level;
  admitting it would double-count A1.

**What this amendment costs in evidential strength, stated plainly.** Four of the six levels have
no implementation as of this entry (`mmd`, `sinkhorn`, `latent_elbo`, `sig_kernel`), and
`_check_implemented` **raises** on every unimplemented value rather than substituting — so no
ledger row can silently describe an objective that did not run. Fixing the enumeration therefore
fixes a **build plan**, not a menu of things that work. If a level is still unbuilt when the full
run launches, it is reported as **not run**, never as "not applicable" and never omitted from the
grid table.

**Ordering, for the record.** This enumeration is registered before any family-A comparison run
exists; the only data loss ever executed in this repository is `pathwise_mse`, in the Table-5
sanity runs.

---

### 2026-07-28 — B10's ceiling is measured with the L1 penalty removed (resolves `DECISIONS.md` O9)

**Nature: it fixes what an already-registered row means. No cell, metric, testbed, seed count or
run count changes.** §4 registers **B10** (structured SDE oracle) as a *ceiling for reference*.
Measured, and recorded in `DECISIONS.md` O9 and D15: because the oracle initialises its four free
scalars at the system's true values, `L_data` is exactly `0.0` with exactly `0.0` gradient at
epoch 0, so `λ_reg·d‖θ‖₁` is the only force acting and it pulls physical constants toward zero.
The ceiling therefore got monotonically **worse with epoch budget** — 40 epochs on FitzHugh–Nagumo
at seed 42 multiplied its validation MSE by 25.3× — which makes two B10 rows trained at different
budgets incomparable, and makes the "ceiling" a function of a knob rather than of the system.

**Registered:** B10 is trained and reported **with no L1 term**. `λ_reg` is unchanged for every
other method and both stacks. The user chose this (option (a)) on 2026-07-28 over perturbing the
initialisation (option (b)) and over reporting epoch 0 only (option (c)); the full reasoning,
rejected alternatives, measured before/after numbers and reversal condition are in `DECISIONS.md`
**D15**.

**Evidential cost, stated:** `Structured` is now the only method whose objective differs from the
others', which a reviewer may read against §8.9 (equal treatment). The reading registered here is
§9's — the oracle is a **ceiling**, not a baseline, and a ceiling degraded by its own regulariser
is not one. A reviewer who reads §8.9 as covering the oracle would have chosen option (b). That
fork is recorded rather than hidden.

**Not measured:** the effect at the §2 budget (`lr = 3e-3`, 3000 epochs). Only the 40-epoch fixture
was run. **[NOT MEASURED]**

---

### 2026-07-28 — MEASURED: pilot rule P3 is unrunnable as registered, and is being repaired rather than restated

**Nature: a defect report against an already-registered rule, filed before the pilot runs.** P3
compares `physics = drift+diffusion-coupling` against `physics = drift` on Tier 3, and is the test
that keeps the §3 coupling head as the headline claim (and the test on which `DECISIONS.md` O7
resolves). Measured 2026-07-28: **both arms error out**, so P3 returns `unavailable` — a value the
2026-07-27 correction registers as *never a pass*. Two independent causes:

1. `physics_anchor="drift_diffusion"` is unimplemented — `sde/train.py`'s `_check_implemented`
   raises, by design, rather than substituting a different anchor.
2. The Schlögl arm has a channel mismatch: model `noise_dim = 1` against system `noise_dim = 4`.

**What is registered here is that the repair is a build, not a restatement.** The rule's text is
unchanged; no threshold is loosened and no arm is dropped. Both defects are being closed in code,
and the pilot does not launch until P3 can return a real verdict. Recording it this way is
deliberate: the alternative — quietly amending P3 to compare something runnable — would be a
scope reduction disguised as a fix, which §8.2 exists to prevent.

**Consequence if the repair fails:** P3 stays `unavailable`, the pilot cannot reach `GO`, and the
§3 headline claim is untested rather than refuted. That is a blocked state, not a null result, and
must not be reported as either.

### 2026-07-29 — FOLLOW-UP: the P3 repair is complete. Both causes closed; P3 can now return a real verdict, and the verdict is likely to be negative on Tier 3

**Nature: discharge of the 2026-07-28 defect report above, plus the measurement that discharge
made visible.** No threshold is loosened, no arm is dropped and the rule's text is still unchanged.

**Cause 1 — `physics_anchor="drift_diffusion"` unimplemented — CLOSED.** It is wired end to end:
`_build_coupling` has a caller, `"coupling"` enters the weighting's term names, `_terms` evaluates
it symmetrically over pred ∪ true, and `FluctuationDissipation.from_covariance` (which raised
`TypeError` on **every** call) installs the covariance un-inverted and no longer downcasts it.

**Cause 2 — the Schlögl channel mismatch — CLOSED.** `diffusion_head="rectangular"` is now
selectable from a config: `"rectangular"` is in `core.protocols.DIFFUSION_HEADS`, `SDEConfig` has
`g_noise_dim` (required by that head, rejected by the three square ones), `from_config` forwards it,
and `core.nets.DIFFUSION_HEAD_CLASSES` registers the class. Tier 3's `Testbed` carries
`noise_dim = 4`, pinned in `grid._selfcheck` against `build_system(tb).noise_dim` so the
transcription cannot drift. Measured 2026-07-29: Tier 3 now trains at **every** physics anchor.
Before this it trained at **none** — the `1 != 4` refusal was not specific to `drift_diffusion`, so
all 30 of its grid cells were dark while `Cell.impl()` reported them runnable.

**What the repair made visible, and what is registered about it.** P3's Tier-3 arm now runs, and
the coupling residual carries **6.384e−08** of the weighted objective there (grid config,
`weighting="gradnorm"`, 8 epochs, seed 0), against **9.673e−02** on Tier 1. `FINDINGS.md` **G19**
carries the table and the derivation: Schlögl is `D = 1`, so its propensity cone has no *shape* to
constrain and the entire residual is one inequality with 43×–121× slack.

**This is registered now, before the pilot, precisely so that a negative P3 is read as a result
rather than as a repair that did not work.** The two are distinguishable and the distinction is
already in the 2026-07-28 rule: `unavailable` (arm errors) is never a pass, whereas *runs and shows
no effect* is a real verdict on the §3 claim. P3 is now in the second state on Tier 3. No
substitute testbed is registered here and none is smuggled in: `FINDINGS.md` G19 lists the three
candidate closures (Brusselator, Tier 4 at `sigma_q > 0`, or accepting one testbed and saying so in
§3), and choosing among them is a decision that has not been taken.

**`DECISIONS.md` O7 still resolves on the pilot's P3 verdict and only then.** It is not resolved by
this entry.

---

### 2026-07-29 — REGISTERED: Tier 3's Chemical-Langevin preset is Schlögl → Brusselator, and the coupling-share diagnostic is retired

**Nature: a choice inside an already-registered tier, taken after the registered preset
returned a null and before the pilot runs. Stated plainly so the ordering is on the record.**
No threshold moves, no arm is dropped, no rule text changes, no run count changes.
`RESEARCH_BRIEF.md` §5 registers Tier 3 as "Schlögl (bistable) **or** Brusselator
(noise-induced oscillation)" and §5/§6 of this document transcribe it as "Chemical Langevin
(Schlögl / Brusselator)". Choosing between them is a decision this plan left open. It is taken
here, and the measurement that takes it is training-free.

**Why. The §3 coupling anchor is the reason Tier 3 exists, and at Schlögl's `D = 1` the
covariance is a scalar, so the propensity cone has no *shape* to constrain.** Measured with
this repository's own `cle_residual`, float64, over a 225-point lattice of each preset's IC box
with the **true drift held fixed**, reported as the relative residual
`sqrt(rho^2) / ||Omega C||_F` so that two systems of different dimension and system size are
comparable at all:

| channel (true drift, perturbed `C`) | Schlögl `(0.05, 5.0)` | Brusselator `(0.1,0.1)-(4,4)` |
|---|---|---|
| **shape** — isotropic `C` at equal trace | **channel does not exist** (`D = 1`: `C` is a scalar, so the perturbation is the identity) | median **0.4430**, fires at **100%** of points, min 0.4280 |
| collapse `C x 0.5` | fires at **0.4%** (1 of 225, at the lowest concentration) | fires at **59%**, median 0.0067 |
| collapse `C x 0.25` | fires at **1%** | fires at **88%**, median 0.1083 |
| inflate `C x 10` | 0% (1.95e-15) | 0% (1.96e-15) |
| inflate `C x 1e6` | 0% (1.91e-10) | 0% (1.86e-10) |

The shape figure is 0.4484 on a tight box around the `(1, 1.7)` focus and 0.4430 on the wide
box registered below, so it is a property of `S` at `D = 2` and not of the box. Pinned in
`tests/test_physics_anchors.py::test_the_cle_cone_has_no_shape_channel_at_d1`, which asserts
on the *fraction* of the lattice that responds rather than on its maximum — Schlögl does have
one responding point, and a max-based bound would hide that the other 224 sit at 1e-16.

**Registered IC box: `ic_low = (0.1, 0.1)`, `ic_high = (4.0, 4.0)`, measured for §4 F12** under
the trainer's own settings (`euler`, `dt = 0.01`, `t in [0,10]`, an 11x11 IC lattice, five
Brownian realisations of the *true* system): **5/5 realisations finite, negative path mass
exactly `0.00e+00`, 0% of ICs going negative**, min 0.0912, max 7.446. The box Schlögl had
registered fails the same protocol — **15–21% of its ICs go negative**, min −0.1768. The wide
box is registered rather than one drawn around the `(1, 1.7)` focus because it is the direct
analogue of Schlögl's registered box, because it is an order of magnitude more sensitive on
the collapse channel (59% against 5% at `C x 0.5`), and because a box chosen around the fixed
point is a free parameter that moves any *training* statistic by ~64x.

**The coupling-share diagnostic is retired and does not appear in the paper.** The
`|lambda_k L_k| / sum_i |lambda_i L_i|` figures in the 2026-07-29 follow-up above and in
`FINDINGS.md` **G19** (Tier 1 `9.673e-02`, Tier 3 `6.384e-08`) are withdrawn as an
**instrument**, not as a verdict. They reproduce exactly on this tree under their own rig — and
that is the problem, because the rig is not registered. Re-measured 2026-07-29, same tree, same
seed 0, same 8 epochs, `double_well_2d`:

| rig | coupling share |
|---|---|
| `mic_batch=4` (the rig that produced `9.673e-02`) | `9.673404e-02` |
| `mic_batch=64` (the grid's own default) | `1.144224e-02` |
| `mic_batch=64`, `snr_every=0` | `2.566303e-02` |

An **8.5x** swing from the IC batch size and a further **2.2x** from whether gradient-SNR
logging is enabled, because both perturb GradNorm's `lambda` state; `lambda_coupling` itself
runs from `4.3e-01` to `3.1e+07` across the tiers. A share of a balancer-adjusted objective is
not an effect size. The sensitivity table above replaces it. The **verdict** the share
supported — the anchor is inert on Schlögl — stands, and is now carried by the shape row
instead, which no training knob can move.

**Schlögl is reported, not deleted.** It is retained as the ungraded `D = 1` **negative
control** (`tests/test_physics_anchors.py::test_schlogl_is_the_registered_d1_negative_control_and_the_anchor_is_inert_on_it`),
and §3 reports the null as its own scope statement: **the CLE consistency head requires
`D >= 2`; at `D = 1` the propensity cone has no shape and the residual degenerates to a single
inequality with 43x–121x slack.** Two things are genuinely lost by removing it from the graded
registry and are recorded here rather than discovered later: the project's only exact
chemical-master-equation reference (`birth_death_rates`, `master_equation_stationary` and
`cle_stationary_density` all raise for `D != 1`), and Tier-3 bistability. Neither is read by a
registered rule — P4's MFPT/Kramers axis is evaluated on the Tier-1 headline cell — so no rule
above is affected.

**§3's wording is corrected in the same amendment, and the correction is against this
repository's own measurements, not against a reviewer's objection.** "The diffusion is
*determined by* the drift — a hard structural coupling, not a soft prior" is **false on both
registered presets**: `S` is rank-deficient (Schlögl `1 x 4`, Brusselator `2 x 4`), the residual
is blind to inflation of `C` at `1e6x` on both, and at the true covariance it is blind to a
wrong drift. The claim is restated as: **the pair `(f, C)` is constrained to the image of the
propensity cone — the noise *geometry* is pinned hard, the *magnitude* is bounded from below
only, and not at all from above.** A near-zero coupling residual is a **feasibility** statement
and is never reported as recovered noise (§9, metric gaming). `sde/losses/physics.py`'s
`CLEConsistency` docstring has carried this since 2026-07-27; what was missing was its
propagation to the claim.

**Two defects fixed in the same change, both recorded here because both change what a P3
verdict means.**

1. **`exp2_pilot._ensemble_score` dispatched its scoring IC box on `reference.state_dim == 2`.**
   That was correct only for as long as Schlögl's `D = 1` made Tier 3 the unique non-2-D
   testbed. A `D = 2` Tier 3 would have been scored on Tier 1's box `(-1,-1)-(1,1)` — negative
   concentrations — and it would have failed **silently**, returning a finite score rather than
   raising. `box` is now a required argument carried by the `Testbed`, and a box whose
   dimension does not match the reference system is rejected. Regression:
   `tests/test_physics_anchors.py::test_the_pilot_scores_each_tier_on_its_own_ic_box`.
2. **P3 is registered on the axis-5 CLE consistency residual *and* the axis-1 distributional
   metric; `coupling_probe` compared only axis 1.** The axis-5 arm is now computed
   (`_cle_residual_score`, on validation ICs, *not* read from `history["coupling"]`) and both
   are required, as registered. **This makes P3 strictly harder to pass, not easier.** It is a
   correctness fix, not a power increase: the arm that trains on the residual wins that half by
   construction, so P3's verdict remains decided by axis 1. Both halves are now printed
   separately, so a reader can see which one refused.

**Registered expectation, so that it is not a post-hoc excuse.** At pilot scale the axis-1 gap
is well below its own Monte-Carlo standard error on **every** Tier-3 preset and on Tier 1.
**P3 is therefore expected to fire, and this swap does not change that and is not intended
to.** What it changes is what a firing P3 *means*: from "the head does nothing on a preset the
repository's own docstring said in advance could not test it" to "the head does not beat the
drift residual on a preset where the anchor demonstrably constrains the noise geometry". That
is the difference between an uninterpretable null and a result.

**`DECISIONS.md` O7 still resolves on the pilot's P3 verdict and only then.** It is not
resolved by this entry.
