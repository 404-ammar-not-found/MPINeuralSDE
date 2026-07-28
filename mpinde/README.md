# MPINDE

Physics-informed, multiple-shooting neural differential equations — deterministic and stochastic,
on one shared core.

Two method packages live here:

- **MPINeuralODE** (`src/mpinde/ode/`) — the deterministic predecessor
  (Yang, Malpica-Morales, Papadakis Wood, Kalliadasis; AI4Physics @ ICML 2026).
  **This is a baseline and a limiting case, not a research target.** Its results are published
  and settled. They are *not* re-derived, re-run, or re-tuned in this repository, and no wave of
  work here is spent trying to match its published table. It exists for exactly three reasons:
  (i) it is a required baseline in the §6 comparison, (ii) it is the `σ → 0` limit that Gate 2
  checks the stochastic stack against, and (iii) it shares infrastructure with the SDE stack.
- **MPINeuralSDE** (`src/mpinde/sde/`) — the new contribution. Learn an Itô SDE
  `dz = f_θ(z,t) dt + g_φ(z,t) dW_t` from trajectories, with a physics anchor that constrains
  **both** the drift and the noise, plus multiple-initial-condition (MIC) multiple shooting.

The full specification this repo is built against is `../RESEARCH_BRIEF.md`. Section numbers
throughout the code and the governance documents refer to it.

## The ODE↔SDE relationship, and why the core is shared

The stochastic method is not a separate codebase that happens to resemble the deterministic one.
An ODE system and an SDE system are described by the **same** `BaseSystem` ABC
(`core/protocols.py`) and integrated through the **same** `Solver` interface. That is what makes
the two correctness gates real tests rather than tautologies:

- **Gate 1 — Tier-0 exactness.** On the Ornstein–Uhlenbeck rig every quantity has a closed form
  (transition density, stationary distribution, moments). The core must recover the known drift
  and diffusion to a characterised Monte-Carlo tolerance, and every metric must return its known
  exact value.
- **Gate 2 — deterministic limit.** With `g_φ ≡ 0`, the SDE model, solver, losses and metrics must
  reduce to their ODE counterparts on the *same* system. Run on the undamped pendulum (neutrally
  stable, so a discrepancy persists to `t = 30` instead of being damped away) and on the Tier-1
  double well at `σ = 0` (weaker as a differential test, but it exercises the production code
  path).

**Nothing downstream is trusted until both gates pass**, and both are re-run after every change to
`core/`. If the two stacks ever diverge at this seam, every cross-method number in the paper is
silently corrupted with no run visibly failing.

A known numerical caveat for Gate 2, measured in Wave 0 Phase 1 and recorded in `DECISIONS.md`:
Euler–Maruyama has an `O(dt)` *drift* error that is present even at `σ = 0` exactly, so
"agrees with `dopri5` to solver tolerance" is not achievable with EM at practical step sizes. The
gate asserts against a fixed-step reference at matched `dt`, or on the convergence *rate*.

**Lotka–Volterra appears nowhere in this repository** — not as a testbed, not as a test fixture,
not in any reported number. The reasoning is recorded in `DECISIONS.md` **D3** because a reviewer
who knows the ODE paper will ask. (D3, not D4: D4 is the choice of the 2D coupled double well as
the primary testbed. This pointer read `D4` until 2026-07-26; the same error in
`PREREGISTRATION.md` §6 is corrected there by dated erratum, since that file is append-only.)

## Install

The interpreter for this project is the repo-root uv venv:

```
/Users/ammarnagri/Documents/GitHub/MPINeuralODE/.venv/bin/python
```

Install the package into it, editable, with the dev extra:

```bash
cd /Users/ammarnagri/Documents/GitHub/MPINeuralODE/mpinde
VIRTUAL_ENV=/Users/ammarnagri/Documents/GitHub/MPINeuralODE/.venv \
  uv pip install -e ".[dev]"
```

Everything Wave 0 needs is already installed: torch, torchsde, torchdiffeq, POT, scipy, sympy,
numpy, pytest, ruff, mypy. `sigkernel` is declared as the `sig` extra but is deliberately **not**
installed in Wave 0 (see `DECISIONS.md` D2). `signatory` is not a dependency and must not become
one — it is unmaintained and does not build against modern torch. JAX is not used here; the
sibling `mpineuralode/` package's JAX/diffrax pipeline is a separate, untouched artifact
(`DECISIONS.md` D1).

## Run the tests

```bash
cd /Users/ammarnagri/Documents/GitHub/MPINeuralODE/mpinde
PY=/Users/ammarnagri/Documents/GitHub/MPINeuralODE/.venv/bin/python

$PY -m pytest                    # THE GATE. everything. the only run that may be called green.
$PY -m pytest -m 'not slow'      # explicit dev shortcut, ~35 s cheaper. NOT the gate.
$PY -m pytest tests/test_core.py # one file
$PY -m ruff check src tests
$PY -m mypy src
```

**There is one selection, and the bare `pytest` is it.** Until Wave 0.7 `addopts` carried
`-m 'not slow'`, so the default invocation was a proper *subset*: it ran 257 of 258 tests, and
the one it hid was the only gate coverage `metrics.distributional` had. Every "the suite is
green" in this repo's history was therefore a claim about 257 tests, and nobody noticed. Proved
rather than asserted — lowering `_w2_exact`'s `numItermax` to POT's default (which the anchor's
own comment says returns a suboptimal plan at n ≳ 2000) left the default selection at
`257 passed, 1 deselected` GREEN while the full selection failed. Measured 2026-07-27, closing
it: `66.93s` → `101.87s`, i.e. 34.9 s for a gate with no hidden half.

The `slow` marker is still declared and still applied — "this check costs 34 s" is useful — but
it is now an opt-*out* you type deliberately, never the default.
`tests/test_selfchecks.py::test_the_default_selection_is_the_whole_suite` collects both
selections in subprocesses and fails if the default ever becomes the smaller one — a marker
filter back in `addopts`, a stray `-k`, anything *differential*. Verified by injection: putting
`-m 'not slow'` back fails it in 4.4 s, naming the node id it stopped selecting.

A deselection hitting both selections *equally* is invisible to that diff — two equally-shrunken
collections are still equal. It is caught instead by the `_SUITE_FLOOR` count in the same test,
which was ratcheted from the stale 258 to the measured suite size (**345**) at the close of
Wave 0.7. Verified by injection both ways: a `conftest` hook dropping all of
`tests/test_solver_order.py` **passed** against the old floor (287 ≥ 258) and **fails** against the
shipped one — `full selection collected only 326`, `assert 326 >= 344`.

Raise the floor in the same commit whenever the suite grows; it is a floor, so adding tests never
breaks the gate, only removing them does. What no count-plus-diff check can see is a hook that
removes tests and adds at least as many — that is rule 2 below, not a mechanism.

Every test in this repository must pass on CPU in seconds and must be deterministic given a seed.
Anything longer is marked `@pytest.mark.slow` — which no longer removes it from the gate.

### Order independence

`MPINDE_TEST_SEED` is the ordering knob (`tests/conftest.py`); `pytest-randomly` is **not**
installed, so `-p no:randomly` is a silent no-op and is not evidence of anything.

```bash
MPINDE_TEST_SEED=7 $PY -m pytest
```

The seed reseeds `random`/`numpy`/`torch` before every test **and** permutes the run order
(tests shuffled within each module, then the module blocks shuffled — modules stay contiguous so
the ten `scope="module"` fixtures are still built exactly once). Before Wave 0.6 it did only the
former, so every "ordering sweep" recorded against it was one order run repeatedly;
`tests/test_conftest_ordering.py` is the check that the knob still moves, and it is a subprocess
collection so that it fails if the hook is ever unwired.

### The standing rule for any green-suite claim

Three waves of this repository ran on mechanisms nobody had checked were live: `-p no:randomly`
(the plugin was never installed), `MPINDE_TEST_SEED` (reseeded RNGs, never touched collection
order), and `addopts -m 'not slow'` (the default selection was a subset of the gate). All three
were silently false while being cited as evidence. So:

> **A claim that the suite is green must name the selection it used, and must state that the
> ordering knob was verified live in that same run.** Naming the selection means pasting the
> command and its `N passed` line, deselections included. Verified live means the run included
> `tests/test_conftest_ordering.py` and `tests/test_selfchecks.py` (the checks that
> `MPINDE_TEST_SEED` still permutes and that the default selection is still the whole suite) —
> not merely that the knob was set. Setting a knob is not evidence that it did anything.

The same rule applies to any new mechanism: it does not count as evidence until you have watched
it fail under the defect it claims to catch.

## Run the gates

The two §2 gates are ordinary pytest files, so they run the same way:

```bash
$PY -m pytest tests/test_gate1_ou.py tests/test_gate2_limit.py -v
```

Current pass/fail status is recorded in `RESULTS_LEDGER.md` **Table 4** — which is the §8.1
authority, carrying the date, the git SHA and the observed pass counts — and interpreted in
`FINDINGS.md`. It is never claimed here: this file describes how to run things, not what the
outcome was. If the two ever disagree, the ledger wins and the disagreement is itself a finding
(that is exactly how the 2026-07-26 contradiction was caught).

## Repo map

```
mpinde/
├── README.md              this file
├── PREREGISTRATION.md     §6 as the registered plan. APPEND-ONLY.
├── DECISIONS.md           every design choice + rejected alternatives + why
├── REGISTRY.md            approach families, agent assignment, BLOCKED routes
├── RESULTS_LEDGER.md      every run, including losing ones. Deleting one is an audit failure.
├── FINDINGS.md            ESTABLISHED / FAILED / EXACT REMAINING GAPS
├── pyproject.toml
│
├── src/mpinde/
│   ├── core/              the ODE↔SDE contract and everything both stacks share
│   │   ├── protocols.py     System / Loss / Metric / Solver ABCs; shape + Itô conventions
│   │   ├── config.py        frozen, hashable dataclasses; one config → one run dir
│   │   ├── nets.py          MLP drift field, diffusion heads, output wrappers
│   │   ├── seeding.py       one call seeds torch/numpy/Brownian; named entropy streams
│   │   ├── ic_samplers.py   MIC initial-condition distributions, shared by both stacks
│   │   ├── weighting.py     λ balancing: fixed, GradNorm, NTK, uncertainty
│   │   └── ledger.py        run dirs, git SHA capture, config serialisation
│   ├── ode/               MPINeuralODE: model, losses, torchdiffeq wrappers, train
│   ├── sde/               MPINeuralSDE: model, torchsde wrappers, brownian.py (CRN), train
│   │   └── losses/          data_.py, physics.py, continuity.py
│   ├── systems/           base.py + ode/ (pendulum, lorenz63, fitzhugh_nagumo)
│   │                            + sde/ (ou, double_well_2d, double_well_multiplicative,
│   │                                    chemical_langevin, stochastic_van_der_pol)
│   ├── metrics/           deterministic, distributional, calibration, rare_events, thermo
│   ├── baselines/         spinode, latent_sde, sde_gan, sig_kernel_sde
│   └── experiments/       one runner per pre-registered table and figure
│
├── configs/               one file per pre-registered configuration; nothing hardcoded
├── tests/                 test_core, test_derivations, test_solver_order, test_metrics,
│                          test_gate1_ou, test_gate2_limit, test_no_collapse
├── scripts/               run_ode_benchmark.py, run_sde_benchmark.py, make_figures.py
├── runs/                  raw outputs; never edited by hand
└── paper/                 main.tex, appendix.tex, checklist.tex, figures/, tables/
```

The tree above is the target layout from brief §7. Directories fill in wave by wave; what exists
right now is whatever `find src tests -name '*.py'` reports.

## Conventions you must know before writing code here

Three, all enforced in `core/protocols.py` and all repo-wide:

1. **Shapes are time-first `(T, B, D)`.** `z0` is `(B, D)`, `ts` is `(T,)`, output is `(T, B, D)`
   with `out[0] == z0` exactly. Both torchdiffeq and torchsde return time-first natively, so this
   needs zero permutes in either stack — a `(B, T, D)` convention would require a transpose in
   exactly one of them, which is precisely the asymmetry Gate 2 exists to catch.
2. **Itô is the default.** Every system, loss and metric is written in the Itô convention unless
   its docstring says otherwise. torchsde's `reversible_heun`, `midpoint`, `heun`,
   `log_ode` and `adjoint_reversible_heun` are Stratonovich-**only**; pairing one with
   `sde_type="ito"` is a silent convention error, not a solver preference. Spell the log-ODE
   scheme `log_ode`, not `log_ode_midpoint`: torchsde dispatches on the *value* of
   `settings.METHODS.log_ode_midpoint`, which is `'log_ode'`, so the longer spelling is the one
   string in that table that never runs.
3. **Monte-Carlo error is mandatory, not decorative.** `MetricResult` has no default for
   `mc_stderr`. A difference below MC error is a null result and is reported as one (§8.5).

## The rules that govern this repository

From brief §8, and they override everything else:

1. Never fabricate, extrapolate or hand-edit a number. Every reported number traces to a committed
   run directory with config, git SHA, seed and raw output.
2. Pre-register before comparing. `PREREGISTRATION.md` is append-only.
3. Test-set hygiene: tuning on a validation split of held-out ICs; one final evaluation per
   configuration on the reported set.
4. ≥5 seeds, always. A gap smaller than the seed spread is a null result.
5. Monte-Carlo error is a real error bar, reported alongside seed spread.
6. No silent metric substitution. Where an ODE metric is ill-defined stochastically, say so and
   justify the replacement mathematically.
7. Losing runs stay in the ledger. Deleting one is an audit failure.
8. Every derivation is numerically unit-tested or it does not appear in the paper.
9. Baselines get equal treatment — same budget, same tuning effort, same architecture where
   applicable, and the budget each received is documented.
