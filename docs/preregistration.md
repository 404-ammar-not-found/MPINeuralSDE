# Pre-registered experimental design

> **Registration record (dates from the repository history and run artefacts).** This
> document was first committed on 2026-08-03, before any comparison run. The preregistered
> primary is the held-out-IC strong error under common random numbers at λ_phys = 1.0 with
> n = 5 seeds and the floor max(seed spread, MC error). Comparison runs: λ = 1.0 arm
> 2026-08-19 14:21–17:39 UTC; λ = 0.01 arm seeds 0–4 2026-08-19 17:52–22:21 UTC; λ = 0.1
> 2026-08-19 22:22–23:27 UTC (2 of 10 shards); the λ sweep was declared exploratory and the
> raise of the λ = 0.01 arm to n = 10 was registered on 2026-08-20 — after the n = 5 look,
> with the stopping rule fixed (seeds 5–9 to completion, reported either way) before those
> seeds ran, 2026-08-20 00:27–06:01 UTC. The six-axis re-evaluation (2026-08-20) is
> eval-only and exploratory. Every timestamp is also in `results/extrap/extrap.*/meta.json`.

This document states the experimental design **before** any result exists. Nothing in it is
conditioned on an outcome. It is the reference against which the reported experiments should be
audited: if a published number does not correspond to a design element described here, it was not
pre-registered.

At the time of writing, **no benchmark experiment has been run.** See the repository README's
[Status and limitations](../README.md#status-and-limitations).

---

## 1. The claim under test

MPINeuralSDE learns an Itô SDE `dz = f_θ(z,t) dt + g_φ(z,t) dW_t` from trajectories. Two
ingredients are claimed to matter, and the claim is specifically a **closure** claim:

- a **physics anchor** that constrains the diffusion as well as the drift, in two non-equivalent
  instances: a fluctuation–dissipation target that fixes `g_φ g_φᵀ` outright from `(T, γ)` for a
  gradient system, taking no drift argument at all; and a propensity-cone feasibility residual that
  constrains `(f_θ, g_φ g_φᵀ)` *jointly* for a chemical-Langevin system. The phrase
  *drift–diffusion coupling* is registered for the second instance only;
- a **multiple-initial-condition (MIC) multiple-shooting curriculum**, which constrains the field
  away from the trajectories the data happens to visit.

The closure claim is that **each ingredient constrains the regime the other cannot**. It is
therefore not supported by the combination merely being good. It is supported only if the combined
cell beats **both** single-ingredient cells by more than the seed confidence interval. Beating
only the weaker of the two is consistent with "one ingredient does all the work", and is
pre-registered as *not* supporting the claim.

The quantity of interest is the worst-case gap

```
Δ = min(mean m_phys, mean m_MIC) − mean m_both
```

with `m` a lower-is-better score. `Δ > 0` means the combination wins. This is implemented in
`mpinde.experiments.power`, which contains no training and no simulation so that the statistics
can be unit-tested against known inputs.

## 2. Testbeds

| Tier | System | Role | Exact references available |
| --- | --- | --- | --- |
| 0 | Ornstein–Uhlenbeck | **Correctness rig only. Never a reported result.** | transition density, stationary distribution, all moments |
| **1** | **2-D coupled double well** | **Primary testbed. Every headline number.** | invariant density `ρ_∞ ∝ exp(−2V/σ²)`; stationary entropy production **exactly zero** (gradient system); well locations; mean first-passage time by reference simulation |
| 2 | Multiplicative anisotropic double well | State-dependent, non-isotropic noise | — |
| 3 | Chemical Langevin (Brusselator) | The drift–diffusion coupling head's hardest target | propensity cone `g gᵀ = Ω⁻¹ S diag(a(z)) Sᵀ`; SSA reference (means to 0.70 MC σ, standard deviations to 1.1% relative, over one quasi-period at Ω = 200) |
| 4 | Stochastic Van der Pol | Limit cycle under noise | — |

Tier 1 is the primary testbed because each of its properties buys a specific evaluation axis: 2-D
gives a phase portrait; the closed-form invariant density makes axis 2 an *exact* comparison
rather than one against a Monte-Carlo reference; bistability makes axis 3a a rare-event
observable that no training loss sees; the gradient structure makes axis 3b an exact zero; and the
multi-well structure gives MIC a real question — do held-out initial conditions in regions of low
stationary mass recover the dynamics there? At the registered `σ = 0.5`, `ρ(saddle)/ρ(well) = e⁻²`,
so a trajectory samples both wells ergodically and data *confined* to one well is not attainable at
this amplitude; a confinement variant is a separate registration with its own σ, its own IC
restriction and its own cost line, on which axis 3a is not evaluated.

Three of the six axes (2, 3b, 5) are exact comparisons on Tier 1 and on nothing else; axes 1, 3a
and 4 are scored against a reference simulation of the true system and carry Monte-Carlo error,
and axis 6 is a measurement. A system lacking a reference
quantity causes `experiments/evaluation.py` to **refuse**, not to silently drop an axis: a run
that skipped an axis would still write a plausible-looking result row.

Lotka–Volterra is excluded from every part of this design; the reasoning is in
[`design-decisions.md`](design-decisions.md) § D3.

## 3. Evaluation axes

One implementation (`experiments/evaluation.py`), entered at `evaluate_run`, used by every
experiment. A sanity run and the full grid must evaluate through the same code or the sanity run
proves nothing.

| Axis | Question | Metrics |
| --- | --- | --- |
| 1 | Short horizon, held-out initial conditions | `oos_mse` (strong error under common random numbers), `W2`, `MMD²` |
| 2 | Long horizon → invariant measure | `kl_rho_inf`, `w2_rho_inf`, both against the exact `ρ_∞` |
| 3a | Rare events | mean first-passage time, model and true, with relative error |
| 3b | Thermodynamic consistency | entropy production rate, detailed-balance residual |
| 4 | Calibration | CRPS, 50% and 90% coverage, rank uniformity |
| 5 | Noise recovery | `g` error against the true diffusion, FDT residual |
| 6 | Efficiency | parameter count, number of function evaluations |

**Axes 3a and 3b are the design's load-bearing choice.** No training loss sees either. A model can
fit marginals well and get the mean first-passage time wrong by an order of magnitude; a learned
field with a spurious non-gradient component produces measurable entropy production in a system
whose true stationary value is exactly zero. They are the cross-check against a headline that is
really a metric artefact.

**Stated approximations.** Axis 3b's Lebowitz–Spohn estimator needs a constant
`D = ½ g gᵀ`, but `g_φ` is state-dependent by construction. It is fed `D = ½ E[g_φ²]` over
stationary states — exact for the Tier-1 truth, where `g = σI` really is constant, and an
approximation for the model, flagged in the returned scalars as
`axis3b_model_D_is_constant_approximation = 1`. Under this substitution the entropy-production
*rate* keeps its exact zero — its limit is `∫ (D̄⁻¹f)·J`, which vanishes with the stationary
current — but the detailed-balance residual does not: it tests whether `D̄⁻¹f` is a gradient field
and is non-zero for a reversible model whose `g_φ` is state-dependent. The Lebowitz–Spohn
estimator is additionally biased at `O(Δt_obs)` in the observation interval; at the shipped
`dt_obs = 0.1` on the Tier-1 calibration point it reads about 65% low, so the axis-3b **rate**
should be reported as a `Δt` refinement (or a Richardson extrapolation from `dt_obs` and
`2·dt_obs`), not as a single number.

**A second stated approximation, on axis 5.** On Tier 0/1 the FDT coupling target is auto-built by
`sde/train.py::_build_coupling` from the true system's `g gᵀ`. Both axis-5 metrics on the
`drift_diffusion` arm — `g` error and the FDT residual — are therefore functions of the training
target rather than independent measurements, and that arm is handed oracle-grade knowledge of the
noise magnitude. Any claim turning on the anchor doing work must use a deliberately misspecified
temperature; the pre-registered coupling test (rule P3) runs on Tier 3, where the anchor is given
only `S` and `Ω`, and that is the uncontaminated instance.

**Common random numbers, and where they are and are not used.** Axis 1's `oos_mse` is pathwise, so
one Brownian path drives both the model rollout and the ground-truth rollout within a chunk,
making it a strong-error criterion; each run records its Brownian provenance. Every other axis
compares *laws* and uses independent draws — a two-sample distributional distance under common
random numbers measures pathwise error, not distance between laws.

## 4. The grid

`experiments/grid.py` enumerates the registered comparison. `python -m mpinde.experiments.grid`
prints the current state rather than requiring trust in this table.

| Axis of the grid | Levels |
| --- | --- |
| Physics anchor | `none`, `drift`, `drift_diffusion`, `fokker_planck`, `martingale` |
| MIC multiple shooting | off, on |
| Data loss | `em_nll`, `sig_kernel`, `mmd`, `sinkhorn`, `elbo`, `gan` |
| Seeds | 5 |
| Testbeds | 4 |

5 × 2 × 6 × 5 = 300 grid cells per testbed, plus 10 registered baselines × 5 seeds = 50 rows per
testbed; × 4 testbeds = 1,400 enumerated rows. B1–B4 are grid twins sharing a config hash, so 80
rows are trained once.

**1,400 enumerated cells, 1,320 distinct configurations. 180 enumerated cells are implemented
today — 100 distinct trainable configurations, the other 80 being B1–B4 rows populated from their
grid twins.** The 1,220 that are not report *why*; most name the module that would hold them, and
340 are registered levels (`sinkhorn`, `elbo`, `gan`) the trainer does not yet recognise at all.

**Baselines.** Ten are registered: the four ablation corners (grid twins, not separate runs),
SPINODE (O'Leary, Paulson & Mesbah, *J. Comput. Phys.* **468**:111466, 2022,
[arXiv:2109.01621](https://arxiv.org/abs/2109.01621) — the nearest related work; it propagates
uncertainty through *known* SDE structure into deterministic moment ODEs and fits by moment
matching, where this work identifies drift and diffusion from transition statistics and constrains
`g_φ` by a feasibility residual), latent SDE, SDE-GAN, signature-kernel SDE, MPINeuralODE trained
on SDE data (registered as the most important possible *negative* result), and a structured SDE
oracle as a ceiling. The
six external ones are unimplemented. Baselines receive the same budget, the same tuning effort and
the same architecture where applicable, and the budget each received is reported.

## 5. Stages, and the decision rules between them

The three experiments are ordered, and each gates the next.

### Experiment 1 — sanity and cost

`scripts/run_exp1.py`. Proves the pipeline emits a complete, admissible result row and measures
what one run costs. Exits non-zero if any cell fails. It produces no comparison and no claim.

Its measured throughput is written into `experiments/costing.MEASURED_CPU`, which currently holds a
laptop probe (1.3492 s/epoch, 2026-07-27) that Experiment 1 is meant to replace with a measurement
on the target hardware. Rule P5 below returns `unavailable` — a value that can never pass — only
while no basis exists; on the current basis it instead **fires**, because the 1,400-row grid prices
at £118.72 (£87.94–182.65) against the £50 ceiling, with five one-sided upward terms unpriced. The
full grid is not launchable on an unmeasured cost estimate, and on the present measured estimate it
is not launchable inside the example budget either.

### Experiment 2 — the go/no-go pilot

`scripts/run_exp2.py`. A reduced-epoch copy of the Experiment-3 cells. It does not define a
treatment; it *borrows* one from `grid.Cell.config`, so it cannot fall out of step with the grid.

All five rules are evaluated and reported on **every** run — not only the first that fires — so the
pilot can be checked against its own registration line by line. The process exit code is the
verdict: **0 = GO, 1 = CONDITIONAL, 2 = NO-GO.**

| Rule | Asks | Fires when | Consequence |
| --- | --- | --- | --- |
| **P1** | Did the diffusion collapse? | `collapse_verdict(...).collapsed` on the headline combined cell for ≥ 2 seeds | NO-GO. A collapsed `g_φ` makes the closure comparison a comparison between Neural ODEs. |
| **P2** | Can the grid resolve the effect at all? | required seeds exceed what is feasible (registered: 5; infeasible above 15), at α = 0.05, power = 0.80 | NO-GO, or a re-priced grid at the required seed count |
| **P3** | Does the drift–diffusion coupling head do anything? | the coupling cell fails to win **both** registered axes on Tier 3 | The §3 contribution is **renamed**, not quietly retained. |
| **P4** | Is the axis-1 win real, or metric gaming? | paired combined-vs-rival gaps on axes 3a and 3b contradict the axis-1 result | NO-GO on the headline as stated |
| **P5** | Does the full grid fit the budget? | projected cost exceeds the ceiling, or cost is unmeasured | CONDITIONAL |

Fired rules are reported in the order `P1, P2, P4, P3, P5` — the ones that invalidate later
measurements first.

**P3 is the largest single risk to the contribution as stated**, and it is registered as such
before the fact. If the coupling head is not separable from the plain drift residual, the honest
move is to rename the contribution, not to keep the claim and report the head as present.

### Experiment 3 — the full grid

`scripts/run_exp3.py`. Resumable under a hard spend ceiling; refuses to launch on unmeasured cost.
`--dry-run` prints exactly what would run, at what cost, and which cells cannot run yet.

## 6. Rules that bind the reporting

1. **No number is fabricated, extrapolated or hand-edited.** Every reported number traces to a run
   directory carrying its configuration, git SHA, seed and raw output. Tables are generated by
   `scripts/build_tables.py`, never typed.
2. **This design is fixed before comparison.** Amendments are dated additions, not edits.
3. **Test-set hygiene.** Tuning happens on a validation split of held-out initial conditions — one
   fixed set, shared by every cell, seed and experiment, via `core.seeding.split_context('val')`.
   The `test` split has its own master seed, so no choice of stream name can reach it, and
   requesting it requires a claim receipt that records, once per configuration, that the
   configuration has spent its single test evaluation. The pilot is by definition tuning and never
   claims one. **Amendment, stated rather than glossed:** the *reported* evaluation set drawn by
   `experiments/evaluation.py::evaluate_run` is currently forked from the run seed and is neither
   the `val` nor the `test` split, so it changes with the seed. Cells at a matched seed still share
   the same draw, so the paired `Δ` remains a controlled comparison; but the seed spread `Δ` is
   judged against therefore contains evaluation-IC variance as well as training-seed variance.
4. **≥ 5 seeds, always. A gap smaller than the seed spread is a null result** and is reported as
   one.
5. **Monte-Carlo error is a real error bar**, reported alongside seed spread, and separate from it.
   `MetricResult` has no default for `mc_stderr`.
6. **No silent metric substitution.** Where a deterministic metric is ill-defined stochastically,
   the replacement is named and justified mathematically.
7. **Losing runs are reported.** Deleting one is an audit failure.
8. **Every derivation is numerically unit-tested** or it does not appear in the paper.
9. **Baselines get equal treatment**, and the budget each received is documented.

## 7. Correctness gates that precede all of the above

Nothing downstream is trusted until both pass, and both are re-run after every change to `core/`.

- **Gate 1 — Tier-0 exactness.** On the OU rig the core must recover the known drift and diffusion
  to a characterised Monte-Carlo tolerance, and every metric must return its known exact value.
- **Gate 2 — the deterministic limit.** With `g_φ ≡ 0` the SDE model, solver, losses and metrics
  must reduce to their ODE counterparts on the *same* system.

  Gate 2's assertion form is registered and is **not** "agrees with `dopri5` to solver tolerance";
  see [`design-decisions.md`](design-decisions.md) § D7 for why that form is unachievable and what
  replaces it.

  A known limitation, stated because it bounds what "Gate 2 passes" licenses: the convergence-rate
  form of the assertion is a ratio of errors, so a uniform rescaling of `g_φ` cancels out of it.
  The rate form tests the *order*, not the *scale*. Gate 2 does not certify the diffusion
  amplitude.
