# HANDOFF — Wave 0.7, session of 2026-07-28/29

**This file is not an authority and makes no claims of its own.** The five authorities are
`FINDINGS.md` (claims), `DECISIONS.md` (forks taken), `PREREGISTRATION.md` (append-only design),
`RESULTS_LEDGER.md` (§8.1 provenance for every number), `REGISTRY.md` (routes and their status).
This file exists for one purpose: **so the next session can resume without re-deriving what this
one already established.** Where it states a number, that number traces to one of the five, or to
the workflow transcript path given at the bottom. Anything here that contradicts one of the five is
wrong by construction, and the five win.

---

## 1. The task this session was given

> *"Continue on Wave 0.7 and iterate until the experiment is completely ready. Use ultracode and
> ask any questions that are required."*

Wave 0.7 had been stopped mid-run in a previous session, with two blockers that had been raised
three times and never answered. The session's shape was therefore: answer the blockers, finish the
gate hardening, and take "experiment ready" as far as the user's definition allows.

**"Completely ready" was defined by the user as: Stage 1 complete + Stage 2 launchable, with no
cloud spend.** Not the pilot itself, and not the full grid.

---

## 2. Decisions the user made this session — do not re-litigate these

Six, all recorded in the authorities as well:

| # | Decision | Where it lives now |
|---|---|---|
| 1 | Commit `mpinde/` into this repo (closing G17) | commit `65e26df`, branch `mpinde-wave0` |
| 2 | "Ready" = Stage 1 complete + Stage 2 launchable, no cloud spend | this file, §1 |
| 3 | **O9 → option (a)**: the `Structured` oracle is exempt from the L1 penalty | `DECISIONS.md` **D15** + `PREREGISTRATION.md` 2026-07-28 amendment |
| 4 | Data-loss enumeration: six levels, **A3 registered with a pre-declared fallback to A2** | `PREREGISTRATION.md` 2026-07-28 enumeration amendment |
| 5 | **Build both P3 blockers** (drift–diffusion coupling anchor + Schlögl `noise_dim`) rather than restate the rule | `PREREGISTRATION.md` 2026-07-28 P3 defect report; built in round 3 |
| 6 | LNA continuity: register **both** forms as two family-C levels and let the pilot decide; keep `n_obs`, so legal `K ∈ {4, 50, 100}` | round 3 build; `REGISTRY.md` family C |

Decision 6 has a rationale worth carrying: `FINDINGS.md` **G10** already registers "which
continuity formulation avoids F2 collapse in practice" as *unknown*. Picking one form now would
have answered an open research question by assertion.

---

## 3. What was closed, with the evidence that closed it

**G17 — the §8.1 provenance blocker. CLOSED.** `mpinde/` was entirely untracked, so every ledger
row carried `3e5d737-dirty`, a SHA of the *predecessor* package describing none of the code that
ran. Committed 2026-07-28: `git ls-files mpinde | wc -l` → 396, `git status --short | wc -l` → 0,
HEAD `65e26df`. The gap's registered closure condition was *"`git ls-files mpinde | head -1`
returning a path. Nothing less."* — met.

**What that does NOT repair, and the next session must not assume otherwise:** every row already in
`RESULTS_LEDGER.md` (25 Table-5 rows, all Table-4 gate rows) was launched *before* the commit and
stays inadmissible as a paper number. Editing them is forbidden by the file's own first rule. The
repair is a re-run, and that re-run is the outstanding Stage-1 deliverable (§5 below).

**O9 → D15.** The `Structured` oracle initialises at truth, so `L_data` is exactly 0.0 with exactly
0.0 gradient, leaving `λ_reg·d‖θ‖₁` as the only force — pulling physical constants toward zero.
Measured before: 40 epochs of FitzHugh–Nagumo at seed 42 moved it off truth by 2.384e−3 (`a`) and
1.220e−2 (`b`), val_mse 2.212e−9 → 5.593e−8 (**25.3×** worse). After: parameters bit-exactly equal
to the system buffers, val_mse identically 0.0 at all 40 epochs. Neural methods byte-for-byte
unchanged. **Verified 0/3 refuted** — the blast-radius verifier reproduced the bit-identity itself
rather than accepting it.

**The Stage-2 primary blocker.** `data_loss="em_nll"` and `continuity_loss="lna"` are implemented
and in `_IMPLEMENTED`. Measured through `Cell.impl()`: **160 of 1400** pilot-grid cells now build,
up from **0**. (A figure of "280" appears in a round-2 agent report and is **wrong** — it
double-counted 120 baseline cells blocked on missing modules. Re-measure rather than quoting
either.)

---

## 4. Two derivations that are results, not plumbing

Both are verified symbolically (SymPy) and numerically (Monte Carlo), per §8.8. Full working:
`scratchpad/derivations_round2.md`, `scratchpad/derivations_round3.md` (paths in §8 below).

**(a) The em_nll diffusion bias has an exact form, and its sign is the sign of `∂f/∂z`.** The EM
pseudo-likelihood is strictly convex in the precision, so the population optimum is exact rather
than asymptotic: `Ĝ(z) = Cov(Δz|z)/Δ + Δ·δf δfᵀ`. Expanding gives

```
Ĝ − G = (Δ/2)[ J G + G Jᵀ + 𝓛G ]  +  (Δ³/4)(𝓛f)(𝓛f)ᵀ  +  O(Δ²),    J = ∂f/∂z
```

This reconciles two figures that had looked contradictory in prior sessions: OU (Hurwitz `J`) is
**negative** (−8.55% at Δ=0.1, measured across a 7-point ladder, every point within |z| ≤ 1.6 of
the derived value), and LV-multiplicative is **positive** (+52%) — same formula, opposite sign of
`J`. The `Δ³` term is the drift-curvature mechanism behind the LV number.

**Consequence the next session must respect:** `|bias|/stderr = a√(ΔT/2)` for OU, so the bias
dominates the MC error bar whenever `a²ΔT > 2`. At `a=1, Δ=0.1` it is sub-σ only for `T < 20`.
**There is no usable budget on which this bias is invisible.** A recovered σ from `em_nll` is
reportable only with this bias stated.

**(b) The LNA continuity inflates `g_φ` — it does not collapse it.** This is the *opposite*
direction to the §4-F2 prediction the whole of family C was built around. The LNA covariance
under-predicts true segment-end spread, and `g` is the only knob that closes the gap. Measured over
400k MC segment ends, Tier-1 double well, σ-scale bias by segment length `L`:

| `L` | 0.10 | 0.25 | 0.50 | 1.00 | **2.50** |
|---|---|---|---|---|---|
| Tier 1 | +3.9% | +20.4% | +61.4% | +126.8% | **+217.8%** |
| OU (linear ⟹ LNA exact) | −0.03% | −0.07% | +0.05% | −0.10% | −0.14% |

`L = 2.5` is `CoreConfig`'s default (`t1 = 10`, `mic_num_segments = 4`). **At the default this
would report a σ three times too large and call it noise recovery.** OU being exact at every `L` is
why it is the right *correctness* gate and the wrong *validity* test — a trap worth remembering.

The mechanism that makes the term work at all: the Gaussian log score is strictly proper for mean
**and** covariance (`∂E/∂G = ½(G⁻¹ − G⁻¹SG⁻¹)`, zero iff `G = S`), whereas pointwise MSE has
`∂E/∂(tr P) = +1` uniformly — constant collapse pressure at every `P`, independent of noise level.
That one line is all of F2.

---

## 5. THE RESUME POINT — what is still open, in the order to do it

### 5.1 Immediately, before anything else

1. **Check the suite is green.** From `mpinde/`: `../.venv/bin/python -m pytest tests -q`.
   It was **red at the time this section was written** — 1 failed, 391 passed — on
   `tests/test_selfchecks.py::test_selfcheck_exits_zero[mpinde.experiments.grid]`, because
   `experiments/grid.py` still asserted the Wave-0 literal `"grid cannot be runnable today"`, which
   round 2 deliberately falsified by implementing two loss levels. Round 3 was tasked with fixing
   it. **Verify, do not assume.**
2. **Re-run both correctness gates** — `pytest tests/test_gate1_ou.py tests/test_gate2_limit.py`.
   §9 requires this after every change reaching `core/`, and this session changed `core/nets.py`.
3. **`ruff check src tests` and `mypy src`.**

### 5.2 Then, the Stage-1 deliverable that is still outstanding

**Commit the round-2/round-3 work, then run the full pre-registered exp-1 grid from a clean tree**,
so the rows carry a SHA that determines the code:

```
python scripts/run_exp1.py --logs-dir runs/stage1
```

Predicted cost from the measured model in `runs/exp1_summary-cpu.json` (0.173 s/epoch train +
26.1 s eval per run): **minutes, not hours, on CPU.** Note evaluation is ~72% of a 60-epoch run, so
the eval budget — not the epoch count — sizes the bill. This is what finally puts admissible rows
in Tables 1–3 and supersedes the 25 inadmissible Table-5 rows.

**Then populate `costing.MEASURED_CPU` from that run.** Pilot rule **P5** reads it, and an
unmeasured `MEASURED_CPU` makes P5 return `unavailable`, which can never pass — so the pilot cannot
reach GO even if every other rule succeeds. This is a small step that silently gates everything.

### 5.3 Known-open, each with its blocking statement

| Item | State | What closes it |
|---|---|---|
| **Baselines** — `src/mpinde/baselines/` is an empty `__init__` | All nine unimplemented. **Not a pilot blocker** (the registered pilot is four ablation corners, no baselines); it is the **largest single piece of unwritten work in the plan** and a Stage-3 blocker | REGISTRY **X2**: SPINODE first — it is the near-namespace collision and the most dangerous related work. Note B6 (latent SDE) and data-loss level 5 (`latent_elbo`) are the same build |
| **`sigkernel`** | **Not on PyPI at all** — `uv pip install --dry-run sigkernel` → "not found in the package registry"; the `sig` extra cannot resolve as declared. Control (`requests`) resolved in 75 ms, so this is an absent package, not an offline machine | Try the upstream-source install. If it will not build against this torch, level 6 becomes **A2** by the pre-declared substitution already registered. `FINDINGS.md` **G16** |
| **G17-holes** | NARROWED, not closed. **Unrelated to G17** despite the prefix | Constraint-4 mutation re-injection is still owed for `test_gate1_ou.py` and `test_cle.py` — those tables are testimony, not measurement |
| **Owed amendments** | Three | Baseline/grid de-duplication (1,380 is an **upper bound**; up to 60 cells may double-count); Δt + noise-amplitude sweep run counts, currently `[NOT FIXED]`; the Stage-3 cost amendment, which cannot be drafted until §5.2 produces its numbers |
| **Table 3 `verdict` / `null_vs`** | Refuses to render | Needs two registered decisions: which direction is better per metric (note `coverage_50`/`coverage_90` target 0.5/0.9 — neither direction is "better"; `entropy_production_rate` targets 0 in the gradient case but a known non-zero under circulation), and which comparator each row is scored against. ~15 lines in `experiments/power.py` once both exist |
| **O7** | **Not resolved** — wording corrected this session from "provisionally resolved" | Resolves on the pilot's P3 verdict, and only then |

---

## 6. The method that actually works in this repository

Carried forward because it found every real defect this session, and the plain test suite found
none of them.

1. **Mutation-test the gates, in a `PYTHONPATH`-shadowed copy.** `mpinde` is installed as an
   editable `.pth` to the real tree, so a copy *without* `PYTHONPATH=<copy>/src` silently imports
   the original and every mutation becomes a no-op — the audit then "proves" the gates catch
   everything. **Print `mpinde.__file__` and confirm it is inside the copy before believing any
   result.**
2. **Choose mutations that attack what the docstring calls load-bearing — not the ones the fixtures
   are shaped around.** This is the single highest-yield lesson of the session. Across three rounds
   the adversarial verifiers refuted **2 of 3, then 5 of 6** claims, and *every single time* the
   cause was the same: the claimant picked mutations its own tests were built to catch. Concretely,
   a rig built at `T = 2` cannot see a reduction bug; an AST check on an argument's *text* cannot
   see that argument's *value* being clobbered a line above; a constant pinned to itself is not
   pinned to whatever renders it.
3. **A knob nobody checked is probably inert.** Twice in prior waves a control cited as evidence
   was doing nothing (`-p no:randomly` with the plugin never installed; `MPINDE_TEST_SEED`
   reseeding RNGs but never reordering collection). Prove a control moves something before citing
   it.
4. **Assert on the gradient, not the value, wherever a detach could hide.** A detached target
   passes any value check that tolerates zero. The same off-by-one/detached MIC continuity target
   has now shipped at three separate call sites.
5. **Derive every ratio you state.** Round 2 shipped a governance claim of "10×, 15× graded" for a
   ratio that measures **3.0**, and the verifier caught it. Two of the three variants were mutually
   inconsistent — the signature of a number written rather than computed.
6. **File ownership between concurrent agents, and the orchestrator owns all five governance
   files.** Wave 0.5's six-agent collision is what this prevents; it held for three rounds here.

---

## 7. Session shape, for cost calibration

Three `ultracode` workflow rounds, orchestrator-integrated between each:

| Round | Agents | Shape |
|---|---|---|
| 1 | 16 | 4 auditors → 3 writers → 3 adversarial verifiers per writer |
| 2 | 9 | 1 mathematician → 2 writers → 3 verifiers each |
| 3 | 9 | 1 mathematician → 2 writers → 3 verifiers each |

The verify phase paid for itself every round and should not be dropped to save budget — it is what
caught the wrong headline number, the wrong ratio, the vacuous pins and the OU/Lorenz `sigma`
blast radius.

---

## 8. Artefacts

- Workflow transcripts and per-agent journals:
  `~/.claude/projects/-Users-ammarnagri-Documents-GitHub-MPINeuralODE/<session>/subagents/workflows/`
  — `wf_ec9a145c-09a` (round 1), `wf_ccdea385-4da` (round 2), `wf_5ed3c771-913` (round 3).
  Each has a `journal.jsonl` with one result line per agent.
- Derivations: `scratchpad/derivations_round2.md` (em_nll + LNA), `scratchpad/derivations_round3.md`
  (FDT/CLE coupling + Schlögl channels). **Scratchpad is session-temporary** — anything in them
  that matters long-term must be lifted into a docstring or into `FINDINGS.md`, and §4 above is
  the summary that survives if the files do not.
- Cost model: `runs/exp1_summary-cpu.json`.

---

---

## 9. Round 3 — what happened, and what the session of 2026-07-29 (afternoon) did about it

**Round 3 was cut off twice by the laptop shutting down**, at ~02:11 and again at ~11:45. Its
writers finished and their work is on disk; **its verifiers did not report**. Two of them had
completed a verdict in their own transcript that never reached the orchestrator, and **both were
`REFUTED`**. Recovering those two verdicts and acting on them is what this session did.

Transcripts: `wf_5ed3c771-913/agent-a46dd3df8fba204eb.jsonl` and `.../agent-ab7d7b09cddee9d5f.jsonl`
(the journal has a `result` line only for the first).

### 9.1 The six findings, each re-measured here before being acted on

Every one reproduced. Two of the mechanisms the verifiers *stated* did not, and are corrected below
— which is the reason for re-measuring rather than integrating a report.

| # | Finding | Verdict here |
|---|---|---|
| 1 | **Tier 3 `schlogl_cle` could not run at any anchor** (`noise_dim 1 != 4`), while `Cell.impl()` called all 30 of its cells IMPLEMENTED | reproduced; **fixed** |
| 2 | `drift_diffusion` refuses on Tiers 2 and 4; `Cell.impl()` said all four tiers were fine | reproduced; **fixed** |
| 3 | `_build_coupling`'s docstring instructs `train(..., coupling=...)`; `train` had no such keyword | reproduced; **fixed** |
| 4 | `coverage()["n_implemented"]` — the number the module *prints* — was unpinned | reproduced; **fixed** |
| 5 | `_SUITE_FLOOR` / `_MIN_COLLECTED` were 392 against a tree of 424 | reproduced; **fixed** (→ 430) |
| 6 | λ_coupling reaches 1.6e7 under `gradnorm` | reproduced — **but not for the stated reason.** See 9.3 |

### 9.2 What changed, and the one thing that made it worth doing

The largest item is **Tier 3**. `core/nets.py` already carried a numbered four-step recipe for
making `RectangularDiffusion` config-selectable, with steps 1, 2 and 4 marked `STILL OPEN`; this
session executed exactly those. `"rectangular"` is now in `DIFFUSION_HEADS`, `SDEConfig` has
`g_noise_dim` (required by that head, rejected by the square three), `from_config` forwards it, and
the class is registered. **Tier 3 now trains at every physics anchor; it previously trained at
none.** That is a quarter of the registered grid going from dark to runnable, and it is the second
half of the 2026-07-28 P3 defect report.

Admissibility is now asked *before* a run is paid for: `sde.train.coupling_refusal` is the single
predicate, `_build_coupling` and `Cell.impl()` both use it, and the enumeration dropped 200 → 180
implemented as a result. The 20 cells it removed are the ones that used to raise on epoch 1.

### 9.3 The finding the next session must not inherit in the form it was reported

Verifier `ab7d7b09`'s R4 attributed λ_coupling = 1.6e7 to *round-off*: "GradNorm divides by
`mean|∇coupling|` **clamped at `_EPS=1e-12`**". **That mechanism is wrong and I falsified it twice.**
Measured: `mean|∇coupling| = 1.346e-09` on Tier 3, three orders **above** the clamp, so `_EPS` never
binds; and every gradient is non-`None`, so the zero-fill in `_grad_norm_stats` is not diluting the
mean either (the coupling term reaches the drift parameters through the rollout states). I wrote a
fix for each mechanism, measured it, found it inert, and **reverted both** — `core/weighting.py` is
untouched.

What is actually true is simpler and is a claim, not a bug: λ is large because the CLE residual is a
**feasibility distance that is satisfied**, so gradnorm faithfully divides by a genuine near-zero.
The product is what matters, and it is `6.384e-08` of the weighted objective (against `9.673e-02` on
Tier 1). Registered as `FINDINGS.md` **G19** and in the 2026-07-29 `PREREGISTRATION.md` amendment.
**Do not "fix" the balancer for this.** The right move is P3's verdict, and G19 lists the three
candidate closures.

This is method lesson 5 of §6 ("derive every ratio you state") applying to a *verifier* rather than
a writer. The verdict was right, its stated cause was not, and integrating the report unread would
have shipped a change to the optimiser that measurably does nothing.

### 9.4 Mutation table for this session's own assertions

Shadow tree under `PYTHONPATH`, `mpinde.__file__` printed and asserted inside the copy before every
run (§6 lesson 1). One exact source string per row.

| mutation | verdict |
|---|---|
| `Cell.impl()` stops asking `coupling_refusal` | CAUGHT |
| `coupling_refusal` always returns `""` (goes permissive) | CAUGHT |
| `train(coupling=...)` accepted and silently dropped | CAUGHT |
| `from_covariance` casts to `get_default_dtype()` again | **SURVIVED**, then CAUGHT |
| `"rectangular"` dropped from `DIFFUSION_HEAD_CLASSES` | CAUGHT |

The survivor is the one worth carrying: `tests/test_physics_anchors.py` has an autouse **float64**
fixture, so `torch.get_default_dtype()` is float64 inside it and the downcast is a *no-op* — my
test could not see the bug it was written for. It now forces float32, the shipped default, inside
the test. **§6 lesson 2 again, and this time against my own rig: a test that runs only at the dtype
the bug cannot occur in is not evidence.**

### 9.5 P3 fired, and what that is and is not

Once stage (c) could run, `exp2_pilot`'s self-check produced a **P3 verdict** where it had only
ever produced `unavailable`:

> **P3 [FIRE]** the drift-diffusion coupling head is statistically indistinguishable from the plain
> drift residual at pilot scale: the §3 headline is not supported and the contribution must be
> renamed.

**This is the self-check's 12-epoch smoke run on a dirty tree, not the registered pilot**, and it
must not be quoted as one: the pilot's registered spec is 200 epochs at 3 seeds from a committed
tree, and `DECISIONS.md` **O7** resolves on *that*, not on this. What it does establish is that the
machinery now returns a verdict instead of a blocked state — the 2026-07-28 defect report's stated
success condition — and that the verdict at smoke scale points the same way as `FINDINGS.md` G19's
`6.4e-08`. Two independent measurements, same direction. Expect the real pilot to fire P3 too, and
read the 2026-07-29 `PREREGISTRATION.md` amendment before deciding what that means; it was written
before this fired, for exactly this reason.

`P5` also fires (GBP 118.72 against a GBP 50 budget) — but `costing.MEASURED_CPU` is still
unpopulated, so that number is the projection §5.2 exists to replace. Do not act on it yet.

### 9.6 A cost trap that will recur

`exp2_pilot`'s self-check went **12.9 s → over 600 s** and started failing `test_selfcheck_exits_zero`
on a timeout. Nothing about it changed: it branches on `pilot_cell(HEADLINE_CELL, 0).impl()
.implemented`, and that flipped, so it went from training *nothing* to training a real 8-run pilot.
The specific bug was that its spec reduced `epochs` to 12 and left `coupling_epochs` at its default
**200** — harmless for as long as stage (c) could never run. Now 140 s.

**The general shape will happen again**: a self-check whose cost is set by a branch on what is
implemented is unbounded by anything, and the next level to land will re-trigger it. If a self-check
starts timing out after you implement something, look for a reduced-length knob that only some
stages read before you raise any timeout.

### 9.7 State at the end of this session

`pytest tests` **430 collected, 430 passed in 244 s** (`exp2_pilot`'s self-check is 140 s of it),
`ruff check src tests` clean, `mypy src` clean, `python -m mpinde.experiments.grid` and `-m
mpinde.experiments.exp3_full` both exit 0, at **180 implemented / 1400**. Nothing is committed — the
tree is dirty, and every number in §9 is a diagnostic from a dirty tree, not a ledger row.

**Resume at §5.2, unchanged and now unblocked:** commit, then run the exp-1 grid from a clean tree,
then populate `costing.MEASURED_CPU` (P5 reads it and returns `unavailable` without it, which can
never pass). One new thing to know before you do: `exp2_pilot`'s selfcheck now **trains** a 12-epoch
smoke cell, because its headline objective is finally implemented — it used to skip. That single
selfcheck is minutes, and it is why the suite is slower than round 3's 200 s.
