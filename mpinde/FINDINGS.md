# FINDINGS

Three sections, and no **claim** lives outside them: **ESTABLISHED**, **FAILED**, **EXACT REMAINING
GAPS**. A claim that is not in one of them is not a claim this project makes. What precedes them is
the admission rules and a dated, measured statement of the tooling's state — not results, and not
admissible as any.

**Admission rules.**

- An **ESTABLISHED** entry states its evidence type — `analytic`, `numerical`, or `run` — and, for
  `run`, the `run_id` in `RESULTS_LEDGER.md` it traces to. Brief §8.8: *every derivation is
  numerically unit-tested or it does not appear in the paper.* An analytic result is therefore
  admitted here with its test status attached, and it stays flagged until the test exists.
- A **FAILED** entry is a real result and is written with the same care as a success. Brief §0:
  outcome (B) — precisely characterised failure — is legitimate and publishable. What is forbidden
  is claiming (A) when the evidence supports (B).
- **EXACT REMAINING GAPS** are stated as the specific thing that is not known, not as a task list.
  "Needs more work" is not a gap; "the strong convergence order of the solver on this rig has never
  been measured" is.

**Standing rule — a "the suite is green" claim is a reported number (brief §8.1).** Added
2026-07-26 after this file was caught asserting a false one. Such a claim may be written here only
with **all four** of:

1. the **exact command**, and the **count and wall-clock pytest printed**;
2. the **date** it was run, because the claim decays — five agents edit this tree concurrently and
   a green suite is a statement about a moment, not a property of the repository;
3. a **stated seed- and order-independence check** — green *on the seeds this run happened to
   draw* is not green. A suite containing one unseeded `torch.rand` is a Bernoulli trial, and
   reporting one success as "the suite passes" is the same error as reporting one seed's result as
   a method's performance (§8.4). The check is: name every unseeded draw, or sweep the seed;
4. a link to the `RESULTS_LEDGER.md` row for any **gate** included in the claim (rule 8 there).

"Order-independent" specifically requires running both orders and saying so. It is not implied by
`pytest-randomly` being installed — that plugin *randomises* order and per-test seeds, which makes
a flaky suite pass most of the time rather than proving it cannot fail.

> **Correction 2026-07-26 (Wave 0.5 integration).** `pytest-randomly` **is not installed in this
> environment** and never was: `pytest -p randomly` → `ImportError: No module named 'randomly'`.
> Consequently `-p no:randomly`, which appears on nearly every command recorded in this file and in
> `RESULTS_LEDGER.md`, is a **silent no-op** — pytest does not object to disabling a plugin that was
> never loaded. Every recorded pair of runs labelled "fixed order" and "randomised order" was
> therefore *the same order twice*, and no order-independence evidence existed for Wave 0 or 0.5.
> Replaced by `tests/conftest.py`: an autouse fixture reseeding `random`/`numpy`/`torch` per test
> from `MPINDE_TEST_SEED` (default 0), plus a sweep that also permutes the order test **files** are
> collected in. Ten lines, no new dependency. Keeping `-p no:randomly` in a command is harmless but
> means nothing; new commands should omit it.

---

## Status at 2026-07-26 (18:15 UTC) — measured, not asserted

Wave 0 has produced no training run, so nothing here traces to a `run_id`, and the FAILED section
is empty.

**Both correctness gates pass.** Run 2026-07-26T18:11:23Z:
`pytest tests/test_gate1_ou.py -p no:randomly` → **21 passed in 5.66 s**;
`pytest tests/test_gate2_limit.py -p no:randomly` → **13 passed in 3.17 s**. Recorded with date
and SHA in `RESULTS_LEDGER.md` Table 4, which is the §8.1 authority for them. Until this date that
table read `<not yet run>` on all three gate rows while G1 and G2 below read CLOSED; the ledger has
been corrected, and the contradiction is recorded rather than erased.

**The suite passes, and is provably seed-dependent.** Run 2026-07-26T18:12:33Z–18:15:03Z:

```
$PY -m pytest tests -p no:randomly   ->  209 passed in 47.09s      (fixed order)
$PY -m pytest tests                  ->  209 passed in 47.14s      (randomised order + per-test seeds)
```

> **Correction 2026-07-26 (Wave 0.5 integration).** The second line's parenthetical is false: see the
> standing-rule correction above. `pytest-randomly` is not installed, so both runs were the same
> order with the same ambient entropy, and the two lines are one measurement reported twice.

209 collected, per file: `test_cle` 24, `test_core` 41, `test_derivations` 9, `test_gate1_ou` 21,
`test_gate2_limit` 13, `test_integration` 19, `test_metrics` 12, `test_no_collapse` 5,
`test_solver_order` 18, `test_systems_symbolic` 39, `test_thermo` 8.

**The seed-independence check fails, so this is not a green-suite claim under the standing rule
above.** `tests/test_cle.py:125` asserts `err < 1e-15` on an **unseeded** `torch.rand(64, D)`
(line 121). Re-measured this session over 2000 explicit `torch.manual_seed` values
(`scratchpad/flake_remeasure.py`, replicating the test body verbatim):

```
Schlogl      fail_rate=60/2000 (3.00%)  worst_err=1.7764e-15  max|C|=4.8335
Brusselator  fail_rate= 0/2000 (0.00%)  worst_err=1.6653e-16  max|C|=0.3785
```

The arithmetic is **correct**; the tolerance is wrong. For the Schlögl contraction, unit roundoff
on the compared quantity is `eps·max|C| = 2.2204e-16 × 4.8335 = 1.0733e-15` (`math.ulp(4.8335) =
8.8818e-16` under the other common ULP definition), and the worst observed error is 1.7764e-15 —
**1.66 × eps·max|C|, or 2 ULP**. A `(B,D,M)@(B,M,D)` contraction cannot be bit-exact against a
separately-formed covariance; asking for a sub-ULP tolerance is asking floating-point arithmetic
for a guarantee it does not offer. This is the *exact* mistake brief §8 rule 4 names: a tolerance
reverse-engineered from a value that happened to be observed, rather than derived from a stated
quantity.

**This paragraph previously read** *"Wave 0's test suite is complete and green — 209 tests, 42 s,
CPU, order-independent"*. That was false roughly 3% of the time, and the red team observed
`1 failed, 208 passed` on its first run. The claim is corrected here rather than deleted, because
the correction is the finding.

**Status of the fix.** At 18:15 UTC `tests/test_cle.py:125` still reads `assert err < 1e-15` with
the unseeded draw on line 121. A concurrent Wave-0.5 agent owns that file; this agent did not
touch it. **Anyone quoting the suite as green must re-run the two commands above and re-check that
line first.** Whatever tolerance replaces `1e-15` must be *derived* — an ULP count or a stated
condition-number bound times `eps·max|C|` — and must be paired with a non-vacuity assertion, or it
will have re-introduced the same defect with a bigger number.

**Re-measured 8 minutes later, and it had already changed — which is the rule's whole point.**
2026-07-26T18:22–18:23Z, after four concurrent Wave-0.5 agents landed work:

```
$PY -m pytest tests/test_gate1_ou.py   -p no:randomly  ->  22 passed in 5.43s   (was 21)
$PY -m pytest tests/test_gate2_limit.py -p no:randomly ->  15 passed in 3.34s   (was 13)
$PY -m pytest tests                     -p no:randomly ->  1 failed, 232 passed in 56.95s
$PY -m pytest tests --collect-only -q                  ->  233 collected        (was 209)
```

Both gates got **stricter and stayed green**, and the count rose 209 → 233, so the
no-weakening floor held. The single failure is a **transient mid-edit state in another agent's
file**, not a defect in the code under test:

```
tests/test_metrics.py:403: at_truth = trajectory_mse(paths, paths.clone())
TypeError: trajectory_mse() missing 1 required keyword-only argument: 'comparison'
```

i.e. `metrics/deterministic.py::trajectory_mse` has just gained a **required** CRN declaration
argument — a genuine tightening, closing the red team's F12 (a pathwise metric with no CRN
declaration, which §9 disqualifies) — and one call site in `tests/test_metrics.py` had not yet been
updated when this snapshot was taken. This agent owns neither file and did not touch either;
the state is **reported**, per Wave-0.5 file ownership. Anyone quoting a suite status must re-run,
not cite this block.

`ruff check src tests` and `mypy src` were reported clean by Wave 0 and are **not** re-measured
here (they are not this agent's files); they are attributed, not restated.

---

## Wave 0.5 integration — 2026-07-26, measured by the integrating agent

The six concurrent agents left the tree **red on one test**; that is now fixed and the suite is
green under a real seed sweep. Everything in this block was run this session.

```
$PY -m pytest tests                     ->  238 passed in 41.72s
$PY -m pytest tests --collect-only -q   ->  238 collected      (209 baseline -> 233 -> 238)
$PY -m ruff check src tests             ->  All checks passed!
$PY -m mypy src                         ->  Success: no issues found in 43 source files
```

Per file: `test_cle` 24, `test_core` 42, `test_derivations` 9, `test_gate1_ou` 22,
`test_gate2_limit` 15, `test_integration` 20, `test_metrics` 14, `test_nets` 20,
`test_no_collapse` 7, `test_solver_order` 18, `test_systems_symbolic` 39, `test_thermo` 8.

All seven `src/` edits in this integration are **docstring-only** — no behaviour change anywhere in
the package. The five test additions are the only new assertions.

**The one failure, fixed without weakening anything.** `tests/test_metrics.py:403` called
`trajectory_mse(paths, paths.clone())` after that function gained a required keyword-only
`comparison` (the F12 tightening). The repair is to *make the declaration*, not to drop the
requirement: `comparison="deterministic"`, which is what a tensor against its own clone is. The
other two call sites (`tests/test_gate1_ou.py`) had already been adapted concurrently, and
`ode/train.py`'s three positional calls go to `ode.losses.trajectory_mse`, a **different function**
with an unchanged signature — checked, not assumed.

**Seed independence — the F1 requirement, now actually satisfied.** See the standing-rule
correction above: `pytest-randomly` is not installed, so every previously recorded
"randomised order" run was the same order twice. Replaced by `tests/conftest.py` (autouse reseed of
`random`/`numpy`/`torch` per test from `MPINDE_TEST_SEED`, default 0) plus a sweep that also
permutes the order test **files** are collected in. The knob is verified live before the sweep is
believed — same seed reproduces, different seeds diverge:

```
MPINDE_TEST_SEED=0  -> [0.49625658988952637, 0.7682217955589294, 0.08847743272781372]
MPINDE_TEST_SEED=0  -> [0.49625658988952637, 0.7682217955589294, 0.08847743272781372]
MPINDE_TEST_SEED=7  -> [0.5349225401878357,  0.19880318641662598, 0.6592116951942444]
MPINDE_TEST_SEED=42 -> [0.8822692632675171,  0.9150039553642273,  0.38286375999450684]
```

Without that check a green sweep would be 14 identical runs proving nothing.

The sweep itself, 14 points, each a different global seed **and** a different test-file collection
order (all 14 orderings verified distinct, none equal to the default):

```
seed=0         first_file=core              238 passed in 40.92s
seed=1         first_file=nets              238 passed in 41.16s
seed=2         first_file=solver_order      238 passed in 40.81s
seed=3         first_file=core              238 passed in 40.77s
seed=7         first_file=nets              238 passed in 40.98s
seed=11        first_file=derivations       238 passed in 40.94s
seed=42        first_file=nets              238 passed in 40.68s
seed=101       first_file=systems_symbolic  238 passed in 41.28s
seed=1234      first_file=derivations       238 passed in 41.41s
seed=20260726  first_file=systems_symbolic  238 passed in 40.98s
seed=65535     first_file=solver_order      238 passed in 40.40s
seed=999983    first_file=systems_symbolic  238 passed in 41.15s
seed=314159    first_file=nets              238 passed in 41.58s
seed=2718281   first_file=integration       238 passed in 42.16s
```

14/14 green, zero flakes. This is the **first** order-independence evidence that exists for this
repository. Note what it does and does not license: it is 14 draws, not a proof, and the standing
rule above still applies to anyone quoting it later.

**Two genuinely irreproducible tests found and pinned — the F1 defect class, still live.** The
Wave-0.5 reports asserted that every bare `torchsde.sdeint` call survived "because its assertions
are noise-invariant". That is true of one of the three and **false of the other two**. `sdeint`
without an explicit `bm` seeds from OS entropy and ignores `torch.manual_seed`; measured, three
consecutive runs of the same call *under* `torch.manual_seed(20260726)`:

```
sum(sdeint(Brusselator, ..., dt=5e-3))  ->  32454.9453   32463.5273   32467.0234
```

* `test_cle.py::test_cle_moments_match_ssa_moments_within_mc_error` asserts `n_sigma < 4.0` and
  `rel_std < 0.05` — statistical assertions — with its **SSA arm seeded** (`_generator(2)`) and its
  **CLE arm not**. An asymmetry, not a design choice. Now driven by a seeded `bm`; reproducible
  (checksum `32497.8984375` twice) with wide headroom: worst `n_sigma` 1.056 / 1.218 against 4.0,
  worst `rel_std` 0.0017 / 0.0140 against 0.05. It was not *failing*; it was untrustworthy.
* `test_systems_symbolic.py` shape contract asserts `torch.isfinite(out).all()`, which is a claim
  about the realisation that was drawn. Now seeded.
* The third (`test_cle.py` protocol smoke test) asserts only `out.shape` and `out[0] == z0` and is
  left alone — no realisation can change either.

**Interface drift resolved across the six agents.**

| drift | resolution |
|---|---|
| `trajectory_mse` gained a required `comparison`; one caller stale | caller declared `"deterministic"`; all callers audited |
| `log_ode` documented three mutually contradictory ways | measured against torchsde 0.2.6 and unified across 7 sites — see `DECISIONS.md` D6 erratum |
| `Metric` protocol lost `.name`; two modules still said `isinstance(f, Metric) is False` | measured `True` for all 19; both docstrings corrected |
| `chemical_langevin.diffusion` claimed `g gᵀ = cov` *exactly* | measured 1.61 ULP in float32; docstring now states the rounding floor and points at the derived-bound test |
| `brownian.py` claimed stream defaults made CRN leakage "structurally impossible" | corrected to name the real guard (`RunConfig.__post_init__`) |
| `sde/train.py::collapse_verdict` duplicated `test_no_collapse.py::is_collapsing` | both kept, and pinned to the same verdict by a new test — see below |
| `sde/__init__.py` exports nothing | **not** drift: `ode/__init__.py` is identical, so this is the deliberate convention |

**Five tests added, none removed, nothing weakened** (233 → 238):

* `test_core.py::test_runconfig_rejects_a_shared_brownian_stream` — the §9 CRN-leakage guard
  shipped in Wave 0.5 with **zero** test coverage. Non-vacuity asserts the leak is *exact*
  (`torch.equal`) and non-zero before asserting the guard against it.
* `test_metrics.py::test_the_pathwise_metrics_refuse_an_undeclared_comparison` — the F12
  declaration, likewise uncovered. All three functions, 6 bad values each, then all four legal
  declarations required to return the *same* finite non-zero value, so the refusal is about the
  declaration and not about the data.
* `test_metrics.py::test_every_metric_result_function_is_registered` — runs
  `mpinde.metrics._selfcheck` (~0.2 s), which was a `python -m` entry point nothing invoked. The
  three heavy Monte-Carlo `_selfcheck`s stay out: `deterministic` 6.9 s, `rare_events` 3.8 s,
  `distributional` 33.4 s (measured), i.e. 44 s against a 46 s suite, and their numerical content
  is already asserted by dedicated tests.
* `test_no_collapse.py::test_the_production_detector_agrees_with_the_reference` — pins
  `collapse_verdict` to `is_collapsing` on both measured arms. The local predicate is deliberately
  **kept**, not replaced by the import: `collapse_verdict` is a stricter three-part AND, so
  swapping it in would make the CRN arm's required `not collapsed` *easier* to satisfy. Measured
  naive `fall=+0.12865 (se 1.54e-03), rho=-0.9999, half_lives=+4.597`; CRN `fall=-0.28609,
  rho=+0.6811, half_lives=-1.563, tail/floor=306.81 vs 4.92`.
* `test_no_collapse.py::test_the_collapse_criterion_uses_all_three_of_its_conditions` — added
  **because the mutation check below found the previous bullet insufficient**, not on suspicion.

### Closure standard: every new assertion re-checked under mutation

Gap **G17-holes** below recorded that Wave 0.5 never demonstrated its new assertions
actually fail under the bug they target. Done here for all of this session's additions, by shadow
tree (`PYTHONPATH` over a copy of `src/`; the shadow was verified to be the module actually
imported before any result was believed, which is the hazard E4 warns about).

| mutation | site | caught by |
|---|---|---|
| remove the CRN-leakage equality check | `core/config.py` `RunConfig.__post_init__` | `test_runconfig_rejects_a_shared_brownian_stream` |
| give `comparison` a default (`= "crn"`) | `metrics/deterministic.py` | `test_the_pathwise_metrics_refuse_an_undeclared_comparison` |
| add an unregistered `-> MetricResult` function | `metrics/calibration.py` | `test_every_metric_result_function_is_registered` |
| require 10 half-lives instead of 1 | `sde/train.py` `collapse_verdict` | both `test_the_production_detector_…` and `…uses_all_three_of_its_conditions` |
| **drop the Spearman condition (ii)** | `sde/train.py` `collapse_verdict` | `…uses_all_three_of_its_conditions` |
| **half-life measured from zero, not the floor (iii)** | `sde/train.py` `collapse_verdict` | `…uses_all_three_of_its_conditions` |

The last two rows are the finding: with only the two training arms, **both escaped** — deleting
condition (ii) outright, or measuring the half-life from zero instead of from the floor, changed
neither arm's verdict. Those two arms are a real but blunt instrument, so the conditions are now
isolated on constructed curves, each built from the *definition* of the condition it probes:

* (ii) permute **only the middle** of the naive trace (first `w` and last `w` untouched), so
  `head`, `tail`, `fall`, `fall_stderr` and `half_lives` are identical *by construction* and `rho`
  is the only quantity that can move: measured `rho −0.9999 → +0.0239`, verdict `True → False`.
* (iii) a geometric curve from `3φ` to `1.7φ` whose **excess over the floor** halves (`2φ → 0.7φ`)
  while its **raw value** does not (`3φ → 1.7φ`). The test asserts that disagreement explicitly, so
  the fixture cannot silently stop discriminating.

Both are derived, not fitted, and neither is a tolerance.

The suite is the evidence behind every `numerical` entry below; it is not a result about the
method. **And passing it is not sufficiency** — see E4, the mutation audit, which found an injected
bug that left the Wave-0 suite 209/209 green. A Wave-0.5 assertion now targets that bug; whether it
actually catches it is gap G17-holes, not a settled matter.

---

## Wave 0.6 repair — 2026-07-26, measured by the repair agent

Two defects, both of the same shape as the `-p no:randomly` no-op: a control that was believed to
be doing something and was measurably doing nothing.

**1. `MPINDE_TEST_SEED` did not affect run order.** It reseeded `random`/`numpy`/`torch` and never
touched collection. Every "ordering sweep" recorded against it — including the Wave 0.5 line above
reading "green under a real seed sweep" — was one order run repeatedly. Measured before the fix,
sha256 of the 254 collected node ids under `pytest tests --collect-only -m 'slow or not slow'`:

```
seed 0  d53fe42a286dfa65     seed 13     d53fe42a286dfa65
seed 7  d53fe42a286dfa65     seed 12345  d53fe42a286dfa65
```

Four seeds, one hash. `conftest.pytest_collection_modifyitems` now permutes items within each
module and then permutes the module blocks (modules stay contiguous, so the ten `scope="module"`
fixtures are still built once each). `tests/test_conftest_ordering.py` is the standing check, and
it is a subprocess collection so that unwiring the hook fails it. After the fix, 14 seeds:

```
14 seeds, 258 tests each, 14 DISTINCT order hashes, 1 set hash
most-similar pair (13 vs 17) shares 2.7% of positions
13/14 green as run; the seed-1 failure was self-inflicted (conftest.py was mutated
by a concurrent mutation test mid-run) and seed 1 is 258-green on two clean re-runs
```

**2. `metrics.distributional._selfcheck` exited non-zero in 3 of 8 runs.** Root cause: its Sinkhorn
call was the one of nine estimator calls that omitted `generator=g`, so `_bootstrap_stderr`
resampled from the *global* RNG — which a `python -m` subprocess never seeds. The Sinkhorn
self-term on a resampled cloud has a heavy-tailed iteration count (measured at reg 0.2457:
4_300 / 5_510 / 25_820 for three draws), and a draw past POT's 200_000 cap raises. This had twice
been written off as a rare flake; it is 37.5%. With `generator=g` restored, 8 concurrent runs give
8 exit-0 and **one** distinct stdout hash, and the binding iteration margin is 47.8x.

The gate for it was probabilistic — `test_selfcheck_exits_zero` only caught the mutation on the
3-in-8 of runs where the draw was unlucky. `test_no_selfcheck_draws_from_the_global_rng` is the
deterministic replacement: a self-check must either seed the global RNG itself or pass a generator
to every call that accepts one. It is a static AST check because the defect is static, and it is
free where a runtime tripwire costs a second self-check run (7.3 s measured).

Not a fix but worth recording: `-p no:randomly` still appears in the commands above this section.
It remains a no-op and is not evidence of anything; `MPINDE_TEST_SEED` is the knob.

---

## ESTABLISHED

### E1 — The Tier-1 potential reproduces the brief's stated drift exactly

With

```
V(x) = ( [4(x₁+x₂)² − 1]² + 4(x₁−x₂)² ) / 4
```

the gradient system `dz = −∇V dt + σ dW` reproduces the drift stated in brief §5 component by
component:

```
−∂V/∂x₁ = −16(x₁+x₂)³ + 2x₁ + 6x₂
−∂V/∂x₂ = −16(x₁+x₂)³ + 6x₁ + 2x₂
```

The minima are at `(¼,¼)` and `(−¼,−¼)`, where `V = 0`.

*Evidence:* **analytic + numerical.** `tests/test_systems_symbolic.py::`
`test_double_well_drift_is_minus_grad_v_symbolically` (SymPy differentiation of `V` matched
against the coded drift), `::test_double_well_torch_matches_sympy_drift_and_potential` (numeric
spot-check at random states), `::test_double_well_minima_are_exactly_at_quarter`, and
independently `tests/test_derivations.py::test_minus_grad_potential_is_the_brief_drift`.
*Why it matters:* the whole primary testbed rests on this identification. If the drift in §5 were
*not* `−∇V`, the system would not be a gradient system, detailed balance would not hold, the
stationary entropy production would not be exactly zero, and axis 3b would have no target.
*Test that must exist before any number is reported from this system:* symbolic differentiation of
`V` (SymPy) matched against the coded drift, plus a numeric spot-check at random states.

### E2 — `ρ_∞ ∝ exp(−2V/σ²)` gives identically zero probability flux

For `dz = −∇V dt + σ dW` (isotropic, constant `σ`), the stationary Fokker–Planck probability
current

```
J = −∇V ρ − (σ²/2) ∇ρ
```

vanishes **identically**, not merely in divergence, when `ρ = ρ_∞ ∝ exp(−2V/σ²)`. Hence

```
ρ_∞(x₁,x₂) ∝ exp{ −( [4(x₁+x₂)² − 1]² + 4(x₁−x₂)² ) / (2σ²) }
```

is the exact invariant density, detailed balance holds, and the stationary entropy production rate
is exactly **zero**.

*Evidence:* **analytic + numerical.** `tests/test_systems_symbolic.py::`
`test_stationary_density_has_zero_flux_for_the_gradient_system` (symbolic `J ≡ 0`, the strong
form), `::test_full_fokker_planck_stationarity_with_circulation`,
`::test_partition_function_separation_matches_2d_quadrature`,
`::test_stationary_sampler_reproduces_the_exact_density`, and the Monte-Carlo histogram check
`tests/test_derivations.py::test_empirical_density_matches_the_exact_invariant_measure`.
*Why it matters:* this is what makes axis 2 an *exact* comparison rather than a Monte-Carlo one,
and what makes axis 3b's target a known constant instead of an estimate. Zero flux (not just zero
divergence of flux) is the strictly stronger statement and is the one detailed balance needs.
*Caveats already known:* `ρ_∞` is known only up to normalisation, so every consumer must be
normalisation-invariant or estimate `log Z` itself — a self-normalised KL is fine, a raw
log-density comparison is not. The result as stated is for **isotropic constant** `σ`; it does not
transfer unmodified to Tier 2's state-dependent anisotropic `σ(x)`.
*Test that must exist:* symbolic verification that `J ≡ 0`, plus a long-run Monte-Carlo histogram
compared against `ρ_∞` on the Tier-1 system with a characterised MC tolerance.

### E3 — Pendulum under momentum noise: `dE[H]/dt = ½σ²`, a known straight line

For the undamped nonlinear pendulum `H = ½p² − cos q`, `q̇ = p`, with additive noise on the
momentum only (`dp = −sin q dt + σ dW`), Itô's lemma gives

```
dH = ( ∇H·f + ½ tr(g gᵀ ∇²H) ) dt + ∇Hᵀ g dW
```

with `∇H·f = p sin q − p sin q = 0`, `∇²H = diag(cos q, 1)` and `g gᵀ = diag(0, σ²)`, so
`tr(g gᵀ ∇²H) = σ²` and

```
dE[H]/dt = ½σ²      ⇒      E[H(t)] = H(0) + ½σ² t
```

*Evidence:* **analytic + numerical.**
`tests/test_derivations.py::test_pendulum_ito_correction_is_state_independent_sigma_squared`
(the `tr(g gᵀ ∇²H) = σ²` step, autograd, state-independent),
`::test_pendulum_expected_hamiltonian_rises_at_half_sigma_squared` (Monte-Carlo `E[H(t)]`
regressed on `H(0) + ½σ²t` with the MC error bar), and the negative control
`::test_deterministic_pendulum_shows_no_such_rise`. The inversion this entry warns about is
itself asserted in `mpinde/metrics/deterministic.py::_selfcheck`: against the correct Itô
target a collapsed `g = 0` model scores 74× *worse*, against a flat target it scores perfectly.
*Why it matters:* this is the concrete instance of failure mode F4. Under noise the deterministic
invariant is no longer conserved and **the truth itself drifts**, so a metric that rewards "lowest
`H` drift" rewards `g_φ = 0` — a collapsed model would win the physical-consistency axis. The
correct target is a known *straight line of slope ½σ²*, not a flat one. Any Itô-corrected
invariant metric reported anywhere in this project must have its exact target derived for the
system it is applied to and unit-tested against Monte Carlo first (brief §8.6: no silent metric
substitution).
*Test that must exist:* Monte-Carlo estimate of `E[H(t)]` over many paths, regressed against
`H(0) + ½σ²t`, with the MC error bar characterised so the test can fail for the right reason.

### E4 — The Wave-0 gates catch 7 of 8 injected bugs; the 8th leaves the suite 209/209 green

This is an ESTABLISHED result **about the gates**, not about the method, and it is recorded here as
a first-class one because brief §9's last audit item — *do Gate 1 and Gate 2 still pass after the
latest change to `core/`?* — is worthless if the answer is uninformative. A gate that passes
because it cannot see the bug is worse than no gate: it converts an untested seam into a documented
guarantee. §9 requires this audit re-run after **every** `core/` change.

*Evidence:* **numerical.** Phase-4b mutation driver, `scratchpad/mutation_driver.py` — patches one
exact source string, runs `pytest tests -p no:randomly` **and** `python -m mpinde.metrics.deterministic`,
restores the file from an in-memory backup in a `finally`. Baseline `209 passed in 46.55s`,
selfcheck OK; after the sweep the tree was byte-identical to pristine apart from caches and the
final run was `209 passed in 43.02s`.

*Reproduction hazard that voids the whole audit if missed.* `mpinde` is installed as an **editable
`.pth` pointing at the real repo**, so `pytest` run inside a copied tree imports the *real* source
and every mutation is a silent no-op — the audit would "prove" the gates catch everything. Every
run must set `PYTHONPATH=<copy>/src`:

```
$ .venv/bin/python -c "import mpinde; print(mpinde.__file__)"
  .../mpinde/src/mpinde/__init__.py            # WRONG target — the real repo
$ PYTHONPATH=<copy>/src .venv/bin/python -c "import mpinde; print(mpinde.__file__)"
  <copy>/src/mpinde/__init__.py                # correct
```

**Every number in this entry is the Phase-4b auditor's measurement, attributed and not re-run in
Wave 0.5** — the sweep costs 8 × 45 s of full-suite time and mutates source files, which is not
safe to do while five agents are editing the tree. What *was* re-measured in Wave 0.5 is the
per-hole status (the one-line checks below) and the gate/suite counts, which carry their own
timestamps.

**Result table** (`gate hits` = failing tests inside `test_gate1_ou.py` / `test_gate2_limit.py`):

| id | mutation | suite | gate hits | non-gate hits | verdict |
|---|---|---|---|---|---|
| M1 | double well: sign flip on drift component 0 | 21 failed, 188 passed | 4 | 17 | CAUGHT by Gate 2 |
| M2 | drop `½tr(g gᵀ∇²H)` from `ito_hamiltonian_rate` | 4 failed, 205 passed, **selfcheck FAIL** | 2 | 2 | CAUGHT by Gate 1 |
| M3 | `g_φ` × 2 in `MPINeuralSDE.diffusion` | 3 failed, 206 passed | 1 | 2 | caught — by an incidental line, see Hole 3 |
| M4a | `L_cont` target = detached IC | 1 failed, 208 passed | **0** | 1 | caught by ONE assertion, not a gate |
| M4b | `L_cont` target off by one grid step | **209 passed** | **0** | **0** | **SURVIVES — SUITE GREEN** |
| M5 | Itô→Stratonovich in the solver call | 10 failed, 199 passed | 3\* | 7 | \*spurious, see caveats |
| M6 | OU stationary covariance × 1.05 | 10 failed, 199 passed | 4 | 6 | CAUGHT by Gate 1 |
| M7 | pendulum `−sin q` → `−q` | 4 failed, 205 passed | 2 | 2 | CAUGHT by Gate 2 |

**Caveats on the auditor's own method** — recorded because an audit that hides its own weaknesses
is the thing it exists to detect:

- **M5's first form is excluded from the verdict.** It set `system.sde_type = 'stratonovich'`
  *persistently on the instance*, so the next call through `_check_compatible` raised
  `ValueError: solver 'euler' is a ito scheme but ...` — the pre-existing declaration guard firing
  on leftover state, not detection of a changed law. Its 3 Gate-2 "hits" are artefacts. The number
  to quote is the **non-persistent** re-run (restore `sde_type` in a `finally`, so the only
  observable change is the sampled law): `6 failed, 79 passed`, with **Gate 1: 0 failures, Gate 2:
  0 failures** — all six failures in `test_solver_order.py`'s locally-defined GBM rig.
- **M1's 21 hits partly reflect numerical blow-up, not geometric detection.** Flipping the sign of
  drift component 0 destabilises the system, so EM diverges and tests fail for "it exploded"
  rather than "the field is wrong". The verdict still stands, because 4 hits are genuine Gate-2
  assertions and `test_double_well_torch_matches_sympy_drift_and_potential` is exact — but a
  mutation that is caught by blow-up is not evidence that a *subtle* version of the same bug would
  be caught.
- **M2's selfcheck failure is not a pytest failure.** `python -m mpinde.metrics.deterministic`
  asserts the analytic rate `½σ²` against the mutated `0.`; that is the module's own `__main__`
  check, is **not** in `pytest testpaths`, and would not run in CI.

*Why it matters:* the headline is not "7/8". It is that the one survivor is a bug in the
**continuity target index** — i.e. in the ingredient the method is *named after* — and that the
two structural blind spots below (Itô/Stratonovich, `g_φ` scale) are precisely the two errors the
repository's own conventions documentation spends the most words warning about.

#### The four holes, most serious first

**Status is a measurement with a timestamp, not a property.** Five agents edited this tree
concurrently on 2026-07-26; all four holes were **OPEN at 18:16 UTC** and **CLOSED-in-0.5 at
18:22 UTC**, six minutes apart. Re-run the one-line check before quoting a status.

| # | Hole | One-line check | 18:16 UTC | 18:22 UTC |
|---|---|---|---|---|
| 1 | MIC boundary index untested: `M4b` survives with the suite green | `grep -rn "_mic_rollout\|true_starts" tests/` | **OPEN** — returned nothing | **CLOSED-in-0.5** — `test_integration.py::test_mic_rollout_targets_the_true_state_at_the_next_segment_boundary` |
| 2 | Neither gate detects an Itô↔Stratonovich swap | `grep -rn "multiplicative\|euler_heun" tests/test_gate2_limit.py` | **OPEN** — returned nothing | **CLOSED-in-0.5** — `test_gate2_limit.py` now imports `DoubleWellMultiplicative` and adds a Tier-2 convention section |
| 3 | Gate 2's `σ→0` machinery is provably blind to a rescaled `g_φ` | an *absolute* coefficient bound in `tests/test_gate2_limit.py::_assert_first_order` | **OPEN** — only the scale-invariant relative convergence `abs(coefficients[-1]/coefficients[-2] - 1) < 0.02` | **CLOSED-in-0.5** — check (4) added: `abs(coefficients[-1]/expected_coefficient - 1) < 0.02`, a keyword-only required argument, so no call site can omit it |
| 4 | `M4a` hangs on a single assertion outside both gates | closed automatically by Hole 1 | **OPEN**, dependent on 1 | **CLOSED-in-0.5** — the Hole-1 test pins `true_starts` against *both* wrong choices §2 names (off-by-one and detached launch state), at `seg_len = 10`, with the non-vacuity assertions `> 1e-2` on each gap |

Two things this table does **not** claim, because this agent did not measure them:

- that each closing assertion **fails under the mutation it targets**. That is the closure standard
  registered in `PREREGISTRATION.md` (2026-07-26, constraint 4), and the evidence belongs to the
  agent that landed each assertion. "The assertion exists" is weaker than "the mutation is caught".
- that the holes are *exhaustive*. Eight mutations were injected. The audit bounds the gates from
  below; a ninth bug nobody thought of is not covered by any of this.

Test count over the same interval: **209 → 233 collected** (`pytest tests --collect-only -q`,
18:15 → 18:22 UTC). The floor registered in `PREREGISTRATION.md` held — no hole was closed by
weakening or removing a test.

**Hole 1 — the MIC boundary index is untested; M4b survives entirely.**
`ode/train.py::_mic_rollout:115` is the *only* production site that picks the continuity target:

```python
true_starts = torch.stack([gt[(k + 1) * seg_len] for k in range(n_segments - 1)])
```

Changing it to `gt[(k + 1) * seg_len - 1]` leaves **209/209 green**. Measured cost of the
undetected error (pendulum, 41-point grid, K=4, one step = 0.1 time units):

```
L_cont, correct boundary gt[(k+1)*seg_len]   = 1.57272403
L_cont, off-by-one       gt[(k+1)*seg_len-1] = 1.47247373     (6.37% off)
target displacement  ||gt[t_k] - gt[t_k - dt]||_max = 0.153673
```

(The test that closed this hole quotes 1.2092 / 1.1306 / 6.5% / 0.1633 for the same defect. Not a
discrepancy: it is a different fixture — its own model seed, width and `z0` batch — and the point
is invariant to that, namely that the error is several percent of a loss term and the boundary
states are ~0.16 apart in max-norm. The *ratio* is the transferable quantity; the absolute
`L_cont` is not.)

Nothing catches it because **no test calls `_mic_rollout` directly** — `grep -rn
"_mic_rollout\|true_starts" tests/` returns nothing — and the only test that reaches it at all
reaches it through `train()`, at a degenerate segment length (Hole 4). Gate 2's
`test_mic_continuity_terms_of_the_two_stacks_coincide` re-derives `k * per_segment` boundaries *in
the test body*, so it verifies that two loss *functions* agree on tensors the test built — never
that the trainer hands them the right tensors. `test_no_collapse.py` likewise re-implements its own
segmentation. The published method's definition has three independent transcriptions in this
repository and **zero** of them is checked against `train()`.

**Hole 2 — neither gate detects an Itô↔Stratonovich swap, and this is structural.** Every system
either gate touches has **state-independent `g`** (pendulum `g = σ` additive, double well `g = σI`,
OU `Σ` constant), where the correction `½ Σ_{j,k} g_kj ∂g_ij/∂z_k` is *identically zero*. The two
conventions coincide there, so the gates are blind **by construction** to the one convention error
that `core/protocols.py` Convention 2 devotes a full section to. Detection under the non-persistent
M5 came solely from `test_solver_order.py`'s GBM rig — a fixture defined locally in that file, not
a repository system. The existing `test_stratonovich_solver_on_an_ito_system_is_rejected` tests the
**declaration** check, not the **law**. Closing it needs a multiplicative-noise arm asserting that
the measured Itô−Stratonovich gap equals the analytic correction, *and* a non-vacuity assertion
that the gap is visibly non-zero — otherwise the new test passes on an additive system for the same
reason the old ones do.

**Hole 3 — Gate 2's `σ→0` rate machinery cannot see a rescaled `g_φ`.** M3 (`g_φ × 2`) was caught,
but only by

```
tests/test_gate2_limit.py:608: assert 0.09999999999999998 < 1e-15
```

which is `assert float((g_phi - g0).abs().max()) < 1e-15` — a sanity check that the zero-init head
equals `g0`, present only to justify using `g0` as a noise knob. The `_assert_first_order`
machinery, the part §2 actually asks for, is **provably scale-invariant**: fitted exponent,
coefficient convergence and quadratic-correction ratio are all *ratios of errors*, so a constant
factor on `g` cancels from every one. Measured with the mutation injected in-process:

```
g_phi scale = 1.0:  errors = [0.541322, 0.0536963, 0.00537279, 0.000537311]
  order=1.0009  coefficients=[5.4132, 5.3696, 5.3728, 5.3731]  quad-ratio=10.928  => PASS
g_phi scale = 2.0:  errors = [1.12784,  0.107323,  0.0107449,  0.00107461]
  order=1.0062  coefficients=[11.2784, 10.7323, 10.7449, 10.7461] quad-ratio=10.858 => PASS
```

A head that is systematically 2× too large passes the σ→0 gate — as would the `g` vs `g gᵀ`
factor-vs-covariance confusion `core/nets.py` warns about, which is exactly a factor error. Delete
line 608 and M3 becomes invisible to Gate 2. Closing it means pinning the **absolute leading
coefficient** (the module docstrings already quote ~5.37 for the model head, ~67 for the pendulum,
~0.727 for the double well) — with the bound derived from the recorded convergence of that
coefficient, not from the observed value.

**Hole 4 — M4a hangs on a single assertion, outside both gates.** The §2-flagged degeneracy
(`mse(x, x.detach()) ≡ 0`) is caught by exactly one line, in
`tests/test_integration.py::test_physics_and_continuity_terms_switch_on_exactly_with_the_method`:
`for m in ("MIC", "MPINODE"): assert terms[m]["cont"] > 0.0`. Gate 2's
`test_mic_continuity_terms_of_the_two_stacks_coincide` carries an `assert loss_ode > 1e-3` whose
docstring claims it is "what makes this test unable to pass in that degenerate arrangement" —
**that claim is false**, because the test never routes through `_mic_rollout`. Secondary, and worse:
`test_integration.py::_tiny()` uses `t1=1.0, dt_obs=0.25` → `n_obs=5`, `seg_len = 4//4 = 1`. At
`seg_len == 1` an off-by-one makes the target the segment's own launch state and `cont > 0.0` still
holds — so the only test that reaches `_mic_rollout` at all (indirectly, through `train()`) runs it
at the one segment length where boundary-index bugs are least visible.

---

## FAILED

*(empty — no experiment has been run)*

This section records routes, hypotheses and mechanisms that were tried and did not work, each with
the isolating evidence and the exact statement of what fails. Entries here are results, not
embarrassments: brief §0 makes "precisely characterised failure" a legitimate terminal state, and
brief §10 requires blocked routes to carry the exact blocking statement so they are not reopened by
rephrasing. Nothing is deleted from this section either — the same rule as `RESULTS_LEDGER.md`.

---

## EXACT REMAINING GAPS

Stated as what is *not known*, in a form that can be closed by a specific test or run.

**Correctness, blocking everything downstream (brief §10: nothing else starts until these pass):**
G1–G5 are **CLOSED**; they are kept, not deleted, with what closed them and what each still does
*not* cover.

- **G1 — CLOSED**, ledger row *Gate 1 — Tier-0 OU exactness*, 2026-07-26T18:11:23Z, `21 passed in
  5.66s` (`RESULTS_LEDGER.md` Table 4 — that row is the authority; this entry is the
  interpretation). Gate 1 runs as `tests/test_gate1_ou.py`, 21 tests. Tolerance policy `k = 4` σ (Bonferroni over ~50 scalar comparisons), with the
  Euler–Maruyama discretisation bias budgeted *separately* and asserted to consume `< 0.5` σ.
  **Residual gap:** Gate 1 certifies "correct to a few percent", not to machine precision. Its
  module docstring carries the CRN-paired mutation table that establishes this — at `K_SIGMA = 4`
  and `N_PATHS = 4096` a 1% error in `A` and a 0.5% error in `Σ` both pass (invisible), 5% in
  either fails. The exactly-zero quantities (`out[0] == z0`, reversible-preset entropy
  production, FDT residual, `log Z`) are the machine-precision half. §2's "within a
  characterised Monte Carlo tolerance" is satisfied only in that sense, and that resolution
  figure *is* the characterisation.
- **G2 — CLOSED**, ledger rows *Gate 2 — pendulum* / *Gate 2 — double well*, 2026-07-26T18:11:23Z,
  `13 passed in 3.17s` for the file (4 pendulum + 4 double-well + 5 shared model/loss tests;
  `RESULTS_LEDGER.md` Table 4 is the authority). **The two stacks agree**; no disagreement was
  found. **Closure is closure of the gap as stated, not sufficiency** — E4 Holes 2 and 3 record two
  classes of error this gate is structurally blind to. Both forms are asserted:
  matched-scheme (torchsde EM at `g ≡ 0` vs `ODESolver.fixed_step` explicit Euler at the same
  `dt`) at round-off, and the `O(dt)`/`O(σ)` rates. Every *shared* term of the composite objective
  is covered — `L_data`, `L_phys` and `L_cont` each agree bit-for-bit between the two stacks on
  identical inputs, so no SDE term can be quietly rescaled relative to the published ODE
  baseline. (`L_reg` is an L1 on `θ` with no stack-specific definition and is not compared.) The double-well assertions are on the transient, and
  `test_double_well_endpoint_assertion_would_be_vacuous` pins the reason so it cannot be silently
  reverted. Both assertion families were **mutation-tested**: a 0.1% drift divergence and a `g`
  mis-scaled as `σ²` were each injected and each caught (the second *only* by the σ-rate test).
- **G3 — CLOSED.** E1, E2 and E3 now carry numerical unit tests; see their evidence lines above.
- **G4 — CLOSED.** The gate's assertion form and its tolerances are fixed and measured.
  Re-measured independently while writing this entry, float64, `dt = 1e-2`: matched-scheme
  residue **6.034e-14** (pendulum, `t ≤ 30`, 3000 steps) and **1.110e-16** (double well,
  `t ≤ 10`) — i.e. the two stacks are doing the same arithmetic, not merely agreeing to a
  tolerance. Against `dopri5` on the pendulum transient (`t ≤ 2`): 5.039e-2 / 2.507e-2 /
  1.250e-2 / 6.243e-3 at `dt` = 4e-2 / 2e-2 / 1e-2 / 5e-3, **fitted order 1.0042**. The `σ→0`
  rate is asserted as a fitted exponent inside `(0.90, 1.10)` with the leading coefficient
  converged to 2% at the tail — see `tests/test_gate2_limit.py::_assert_first_order`; that
  sweep's own numbers are in the module docstring. §2's literal "agrees with the `dopri5` path
  to solver tolerance" remains **unachievable** and is not what is asserted
  (`DECISIONS.md` D7).
- **G5 — CLOSED.** `tests/test_solver_order.py` measures strong and weak order on geometric
  Brownian motion (a linear SDE with a closed-form solution and *multiplicative* noise). **The
  brief's instruction to establish strong order ≈ 0.5 "on the analytically-solvable OU system" is
  self-contradictory and was not followed:** OU has additive noise, so `∂g/∂x = 0`, the Milstein
  correction vanishes and Euler–Maruyama *is* Milstein there — measured EM strong slope on
  additive OU is **1.0151**, not 0.5. That measurement is itself a test
  (`test_euler_is_strong_order_one_on_additive_noise`). On GBM: EM strong 0.5445 / weak 0.9429,
  Milstein strong 0.9559, SRK strong 1.4841. SRK's *weak* order is deliberately not asserted — at
  the finest step its weak error is below one MC standard error, so a fitted slope there would be
  measuring Monte-Carlo noise.

**Numerics, before anything downstream is trusted (§4 F5, F6):**

- **G6 — PARTIALLY CLOSED.** `gradient_snr` exists, is calibrated against a closed form, and has
  been measured for backprop vs the stochastic adjoint on the test rig
  (`test_gradient_snr_ranks_backprop_against_the_stochastic_adjoint`). What is **not** known is
  the SNR of either on a real §5 system at training scale, or for reversible Heun at all. F6's
  claim that *variance, not bias, kills Neural SDE training* is still taken from the literature.
- **G7 — PARTIALLY CLOSED.** Answered for the fixed-step, shared-`bm` case, which is what Wave 0
  uses: `tests/test_solver_order.py::test_brownian_interval_is_additive_across_step_sizes`
  asserts that one `BrownianInterval` queried on five different grids yields increments summing
  to the same endpoint (`atol = 1e-12`, float64), so CRN across those runs is real *without*
  `halfway_tree`, and the fitted convergence orders are measuring discretisation rather than
  sampling noise. The adaptive hazard is now blocked in code rather than by discipline —
  `SDESolver` raises on `adaptive=True` with a `bm` built without `halfway_tree=True`
  (`test_adaptive_stepping_without_halfway_tree_is_rejected`). **Still unknown:** whether
  `halfway_tree=True` is usable in the regimes Wave 1 needs it. It is measurably slower, and
  `BrownianInterval` recurses roughly one Python frame per bisection, so a long horizon at a
  fine step can raise `RecursionError` — reported at ~30 000 steps over `t ∈ [0, 30]` with the
  default cached tree, and *not* reliably cured by `halfway_tree=True`, whose survival depended
  on how the query grid rounded. Wave 0 never exceeds ~6 000 steps and so never hits it; this
  is untested at Wave-1 step counts and `sys.setrecursionlimit` is deliberately **not** called
  anywhere in the package (a hidden global mutation on import is the same class of bug as the
  default-dtype leak fixed in this phase).

**Method, the actual research questions:**

- **G8.** It is unknown whether the §2 closure claim survives stochastically — i.e. whether the
  physics-only and MIC-only cells are *each* worse than the combined cell by more than the seed CI,
  or whether the interaction is merely additive, or whether one ingredient does all the work.
- **G9.** It is unknown whether the drift–diffusion structural coupling head (§3, FDT/CLE) — the
  most likely headline — contributes anything beyond a plain drift residual.
- **G10.** It is unknown which continuity formulation avoids F2 variance collapse in practice. The
  pointwise `L_cont` carried over from the ODE method is *predicted* to collapse `g_φ`; that
  prediction has not been tested here.
- **G11.** It is unknown how the method behaves across `Δt`. F3 says drift and diffusion are
  jointly identifiable only in favourable sampling regimes and that their errors trade off as
  sampling coarsens; if the method works at only one sampling rate, that is a finding, and the
  finding has not been made either way.
- **G12.** No statement of how MPINeuralSDE differs from **SPINODE** has been tested by experiment.
  §9's attack — "can a reviewer restate your method as SPINODE with a different loss?" — is
  currently unanswered, and until an experiment distinguishes them the contribution is not yet
  stated correctly.
- **G13.** The five physics-anchor forms (F11 i–v) have never been compared. They are asserted to
  be *different methods with different blind spots*; that assertion is untested.
- **G14.** Behaviour under **approximate, misspecified and absent** `f_phys` is unmeasured. If
  `f_phys` is the exact generating law, the "no equations needed" framing is void (§9
  circularity).

**Gate sufficiency (E4), before any `core/` change is trusted:**

- **G17-holes — NARROWED, not closed.** (**G17-holes is unrelated to G17**; the shared prefix is an
  accident of numbering, and G17's closure on 2026-07-28 says nothing whatever about this gap.)
  Four measured holes in the gates, listed with their
  one-line status checks in E4: all four **OPEN at 18:16 UTC**, all four with a closing assertion
  landed by **18:22 UTC**, gates 21→22 and 13→15 tests, suite 209→233 collected.
  **What remains unknown** is whether each new assertion actually *fails under the mutation it
  targets* — the registered closure standard. Assertion-exists is not mutation-caught, and this
  agent measured only the former. *Closed by:* re-running the E4 mutation driver (with the
  `PYTHONPATH` hazard respected) and recording, per hole, the test that now fails.

  > **Update 2026-07-26 (Wave 0.5 integration).** The closure standard is now met **for the five
  > tests added during integration** — six mutations, per-mutation failing test recorded in the
  > table in the integration section above, shadow tree verified to be the imported one first. It
  > paid for itself immediately: two mutations of `collapse_verdict` (deleting the Spearman
  > monotonicity condition; measuring the half-life from zero rather than from the floor) **escaped**
  > the first version of the new test, which is exactly the assertion-exists-≠-mutation-caught
  > failure this gap predicted. Both are now caught. **Still open** for the assertions added by the
  > other five Wave-0.5 agents (`test_nets.py`, `test_gate1_ou.py`, `test_gate2_limit.py`,
  > `test_integration.py`, `test_cle.py`) — those agents reported their own mutation tables, which
  > are attributed to them and were *not* re-run here.
- **G18.** The mutation audit covered **8** injected bugs; it bounds the gates from below and says
  nothing about the ninth. Unknown: whether the gates catch a *subtle* version of M1 — the audit's
  own caveat is that M1's 21 hits partly reflect numerical blow-up rather than geometric detection,
  so a sign flip small enough not to destabilise the system may be invisible.
- **G19 — CLOSED 2026-07-29 (closure 1 of the three below taken; §5 Tier 3 is now the
  Brusselator). The text below is the gap as it was opened, kept verbatim; the closure follows
  it.** Read the closure first if you are resuming: **the share-of-objective numbers in the
  table below are withdrawn as an instrument** and must not be quoted, cited or carried into a
  paper table. The verdict they supported is unchanged and is now carried by a training-free
  measurement instead.

- **G19 — OPENED 2026-07-29, measured. §3's headline anchor has exactly one testbed on which it
  demonstrably does work.** `physics_anchor="drift_diffusion"` is now wired, reachable and
  *runnable*, which is what round 3 was asked for. What that made visible is a separate fact, and
  it is a claim-level one rather than a bug: the anchor is **admissible on 2 of the 4 registered
  §5 tiers, and informative on 1**. Measured over the grid's own `Cell.config()` (so
  `weighting="gradnorm"`, not `"fixed"`), 8 epochs, seed 0, `t1 = 1.0`, as the coupling term's
  share of the weighted objective at the last epoch. **These are diagnostics from a dirty tree,
  not ledger rows** — they are quoted here to state a structural fact (`D = 1` leaves the cone no
  shape) that does not turn on their third digit, and `RESULTS_LEDGER.md` §8.1 admits none of them
  as a paper number:

  | tier | testbed | instance | `train()` | coupling share of `Σ λᵢ\|Lᵢ\|` |
  |---|---|---|---|---|
  | 1 | `double_well_2d` | FDT | runs | **9.673e−02** |
  | 2 | `double_well_multiplicative` | — | refuses | — |
  | 3 | `schlogl_cle` | CLE | runs | **6.384e−08** |
  | 4 | `stochastic_van_der_pol` | FDT | refuses | — |

  Both refusals are **correct**, and neither is a defect: Tier 2 has state-dependent noise and no
  reaction structure, so a constant FDT target would be a *false* constraint rather than a weak one
  (`sde/train.py::_build_coupling` says so and raises); Tier 4 defaults `sigma_q = 0.0`, so its
  constant `g gᵀ` is `diag(0, σ_p²)`, rank 1, and the log-determinant divergence is undefined.
  Both are now visible **before** a run is paid for rather than on its first epoch — `Cell.impl()`
  asks `sde.train.coupling_refusal`, and the enumeration went 200 → 180 implemented as a result.

  The Tier-3 number is the one that matters and it is not a weighting artefact: `D = 1` leaves the
  covariance a scalar, so the cone has no *shape* to constrain and the whole residual is the single
  inequality `Ω C ≥ |f|` — which the derivation measures at **43×–121× slack** over the IC box, and
  which QV initialisation starts well inside. `rho²` is machine zero with machine-zero gradient
  there. (A round-3 claim recorded this ratio as `2.475e-12` under `weighting="fixed"`; the grid
  uses `"gradnorm"`, and the number above is the grid's. Both say inert.)

  **What is unknown, and what closes it.** Whether §3's claim can be supported at all beyond Tier 1.
  Three candidate closures, none of them taken here because each is a registered decision and not a
  measurement:

  1. **Brusselator** — the only Tier-3 preset with `D = 2`, hence the only one whose cone has a
     shape. It ships (`systems/sde/chemical_langevin.py`) and is not a registered testbed.
  2. **Tier 4 at `sigma_q > 0`** — the refusal is a *parameter* choice, not a structural fact. The
     system module offers `sigma_q > 0` explicitly and calls it "a *modelling* change, not a
     numerical trick — say which one was used". PREREGISTRATION §6's noise-amplitude sweep already
     varies σ deliberately, so the machinery exists; registering the value does not.
  3. **Accept one testbed** and say so in §3, which is honest and much weaker than the brief plans.

  **CLOSURE, 2026-07-29 — closure 1 taken, closures 2 and 3 rejected on measurement.** Registered
  in `PREREGISTRATION.md` ("Tier 3's Chemical-Langevin preset is Schlögl → Brusselator"), which
  carries the full tables; the summary and the reasons for rejecting the other two are here.

  **(a) The instrument is retired, and this is the part that must not be lost.** The
  share-of-weighted-objective figures above (`9.673e-02`, `6.384e-08`) *do* reproduce exactly on
  this tree at the rig that produced them — and that is why they are withdrawn rather than
  corrected. Same tree, same seed 0, same 8 epochs, `double_well_2d`: `mic_batch=4` gives
  `9.673404e-02`, the grid's own default `mic_batch=64` gives `1.144224e-02`, and adding
  `snr_every=0` gives `2.566303e-02` — **8.5x from the IC batch size, a further 2.2x from a
  diagnostic-logging flag**, both by perturbing GradNorm's `lambda` state. `lambda_coupling`
  itself ranges over `4.3e-01`–`3.1e+07` across the tiers. A share of a balancer-adjusted
  objective is not an effect size. Nothing derived from it may enter a paper table (§8.1).

  **(b) The verdict is unchanged and now rests on a training-free measurement.** Perturbing the
  *true* covariance and asking whether this repository's own `cle_residual` notices, float64,
  225-point lattice, relative residual `sqrt(rho^2)/||Omega C||_F`, true drift held fixed:
  the **shape** channel (isotropic `C` at equal trace) fires on **100%** of Brusselator points,
  median **0.4430** — and **cannot be posed at all** on Schlögl, where the covariance is a scalar
  and the perturbation is the identity. Halving `C` fires on **59%** of Brusselator points against
  **0.4%** (one of 225) of Schlögl's. Seed-free, box-robust (0.4430 wide vs 0.4484 tight), two
  seconds to compute, pinned in
  `tests/test_physics_anchors.py::test_the_cle_cone_has_no_shape_channel_at_d1`.

  **(c) Closure 2 (Tier 4 at `sigma_q > 0`) is rejected, and rejected on physics rather than on
  cost.** Van der Pol is a noise-driven limit cycle: its stationary state is not in detailed
  balance, so there is no fluctuation–dissipation relation to anchor to and no Einstein relation
  to invoke. Worse, `_build_coupling` would install the FDT target by reading `diag(sigma_q^2,
  sigma_p^2)` straight off the ground truth — handing the anchor the answer to §6 axis 5 and
  making the arm circular (§9). Forcing a physically invalid constraint to *build* is not
  coverage. **The refusal is correct and is now reported as a property of the method, not as a
  gap.** Same for Tier 2: its `sigma(x)sigma(x)^T` varies 9.2x across the registered box with the
  correlation changing sign, so a constant FDT target there is a *false* constraint, not a weak
  one.

  **(d) Closure 3 (accept one testbed) is rejected because the instance it would keep is the
  weaker one.** The Tier-1 FDT target is auto-built by reading the testbed's true `g g^T`, which
  `sde/train.py` itself labels oracle-grade; the CLE instance is built from `S` and `Omega` only —
  reaction topology and system size, not rate constants, not rate laws. Keeping only FDT would
  retain the arm that knows the most and discard the one that answers §9's circularity attack.

  **(e) What did NOT survive, and it is §3's own sentence.** "The diffusion is *determined by* the
  drift — a hard structural coupling, not a soft prior" is **false on both CLE presets**. `S` is
  rank-deficient for both (`1 x 4`, `2 x 4`); the residual is blind to inflating `C` by `1e6`
  (relative residual `1.9e-10`) on both; and at the true covariance it is blind to a wrong drift.
  The defensible statement, which `sde/losses/physics.py::CLEConsistency` has carried since
  2026-07-27 and which is now registered: **`(f, C)` is constrained to the image of the propensity
  cone — the noise geometry is pinned hard, the magnitude is bounded from below only and not at
  all from above.** A near-zero residual is a feasibility statement, never recovered noise.

  **(f) Two defects found while closing this, both now fixed** (see the amendment): the pilot
  chose its scoring IC box by `reference.state_dim == 2`, which a `D = 2` Tier 3 would have sent
  to Tier 1's *signed* box — negative concentrations — **silently**; and P3, registered on axis 5
  **and** axis 1, was comparing only axis 1. Adding axis 5 makes P3 harder, not easier.

  **Still open, and it is now the largest §9 exposure**: `f_phys` parity between the two P3 arms.
  Both arms default `f_phys` to the exact generating drift, so P3 is a clean incremental ablation
  — but any claim that turns on the anchor doing real work needs `f_phys` degraded in **both**
  arms together, or the ablation is destroyed. Not attempted here; orthogonal to the swap.

  Related, same root cause, and **worse because it fails silently**: at `sigma_q = 0` the Tier-4
  one-step EM transition covariance is `diag(0, σ_p²)Δt`, rank 1 — so the §4 F1 pseudo-likelihood,
  which is `HEADLINE_DATA_LOSS` for *every* Tier-4 cell, is `−∞` for any observed `Δq ≠ p Δt`. It
  does not crash, because the *model's* `g` carries the `g_min` floor and the likelihood is
  evaluated under the model's covariance; `g_q` is simply driven to that floor against a truth that
  has no `q`-noise. The FDT refusal is the same degeneracy failing **loudly**, one layer up. The
  system's own module docstring derives this (Hörmander holds, so a smooth density exists — but the
  *Euler* one is singular) and `tests/test_systems_symbolic.py` checks the bracket; what is new is
  only that it applies to 100 registered grid cells. **Unmeasured:** whether `g_q` does collapse to
  `g_min` on a Tier-4 run, and what `sigma_rel` reports when it does.

**Project-level:**

- **G17 — CLOSED 2026-07-28.** The gap's text is kept verbatim below, because the caveat it
  describes is attached to every run recorded before that date and does not stop being true of
  them. Closure evidence, measured at the commit:

  ```
  $ git -C /Users/ammarnagri/Documents/GitHub/MPINeuralODE rev-parse --short HEAD
    65e26df
  $ git -C /Users/ammarnagri/Documents/GitHub/MPINeuralODE ls-files mpinde | wc -l
    396
  $ git -C /Users/ammarnagri/Documents/GitHub/MPINeuralODE status --short | wc -l
    0
  ```

  The registered closure condition — *`git ls-files mpinde | head -1` returning a path, nothing
  less* — is met. **What is closed is provenance for runs launched from `65e26df` onward.** The
  25 Table-5 rows and the Table-4 gate rows dated 2026-07-26/27 were launched before it and stay
  inadmissible as paper numbers; the gap's own text says re-running is the repair, and editing
  those rows is forbidden by `RESULTS_LEDGER.md`'s first rule. **G17-holes is a different gap,
  still open** — the shared prefix is an accident of numbering.

  *The gap as it stood, 2026-07-26 to 2026-07-28:*

  > **HARD BLOCKER ON WAVE 1: `mpinde/` is entirely untracked.** Measured 2026-07-26:
  > `git status --short` → `?? mpinde/`; `git ls-files mpinde` → empty; `git rev-parse --short HEAD`
  > → `3e5d737`, a 2026-07-07 commit of the *predecessor* package containing none of this code.
  >
  > Brief §8.1 requires every reported number to trace to a **committed** run directory with its
  > config, git SHA, seed and raw output. Today that is unsatisfiable: every ledger row would carry a
  > `git_sha` describing **none** of the code that ran, and `-dirty` does not repair it — a dirty
  > marker says "this tree differs from the commit", whereas here there *is* no commit of the tree at
  > all. The failure is silent and total: the row looks well-formed, the SHA resolves, and it points
  > at the wrong repository. No amount of care in later waves recovers provenance that was never
  > recorded, and re-running is not a fix, because the tree that produced the number will have moved
  > on.
  >
  > This is **not** a tidiness item and must not be triaged as one. It blocks *every* Table 1–3 row,
  > which is to say it blocks the paper. **`mpinde/` is committed before the first training run, or
  > Wave 1 produces nothing admissible.** The three Table-4 gate rows recorded on 2026-07-26 are
  > written *with* this caveat stated in their `notes`, not in spite of it; they are admissible as
  > gate status, not as paper numbers.
  >
  > *Closed by:* `git ls-files mpinde | head -1` returning a path. Nothing less.

- **G15 — NARROWED 2026-07-27, the half that was a decision.** The budget is no longer unknown:
  **GBP 50 of cloud GPU**, registered in `PREREGISTRATION.md` (2026-07-27 §1) as the user's
  decision. **The half that was always a measurement is still open:** per-run wall-clock on the
  target device, runs that fit concurrently on one GPU, and GBP/run are each **[NOT MEASURED]**,
  and whether the registered 1,380-run scope fits GBP 50 is therefore still unknown in exactly the
  way it was. Stage 1 produces the first of the three; the concurrency probe produces the second.
  The original entry read *"The compute budget is **unknown** and no per-run wall-clock has ever
  been measured here"* — the first clause is now false and the second is still true.
- **G16 — MEASURED 2026-07-28, and the answer is worse than "deferred".** `sigkernel` **is not in
  the PyPI registry at all**: `uv pip install --dry-run sigkernel` → *"sigkernel was not found in
  the package registry"*, and `uv pip install --dry-run -e ".[sig]"` fails identically, so
  `pyproject.toml`'s `sig` extra **cannot resolve as declared**. The resolver had network (control:
  `requests` resolved in 75 ms), so this is an absent package, not an offline machine. The entry
  previously read *"whether `sigkernel` installs and runs on this machine is unknown … deliberately
  not installed in Wave 0"*, which framed it as a deferral; it is an unresolvable dependency.
  Axis 1's strictly-proper path-space scoring rule depends on it, and so does data-loss level 6
  (`PREREGISTRATION.md`, 2026-07-28 enumeration), which is why that amendment registers a
  pre-declared substitution to **A2** rather than leaving the level to be filled in later.
  **Still unknown:** whether an upstream-source install builds against this torch, which is the
  measurement that decides the substitution. Note `DECISIONS.md` **D2** already blocked `signatory`
  for the neighbouring reason (unmaintained, will not build against modern torch).
