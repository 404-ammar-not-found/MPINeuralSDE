# mpinde

Physics-informed, multiple-shooting neural differential equations — deterministic and stochastic,
on one shared core.

**The method, the experimental design and the commands to run are documented in the
[repository README](../README.md).** This file is the package-level reference.

Two method packages live here:

- **MPINeuralSDE** (`src/mpinde/sde/`) — the contribution. Learn an Itô SDE
  `dz = f_θ(z,t) dt + g_φ(z,t) dW_t` from trajectories, with a physics anchor that constrains
  **both** the drift and the noise, plus multiple-initial-condition (MIC) multiple shooting.
- **MPINeuralODE** (`src/mpinde/ode/`) — the published deterministic predecessor, present as a
  required baseline and as the `σ → 0` limit the stochastic stack is checked against. It is not a
  research target here and its results are not re-derived.

Both are described by the same `BaseSystem` ABC and integrated through the same `Solver`
interface. That is what makes the two correctness gates real differential tests rather than
tautologies.

## Layout

```
src/mpinde/
├── core/          the ODE↔SDE contract and everything both stacks share
│   ├── protocols.py   System / Loss / Metric / Solver ABCs; shape and Itô conventions
│   ├── config.py      frozen hashable dataclasses; one config → one run directory
│   ├── nets.py        MLP drift field, diffusion heads, output wrappers
│   ├── seeding.py     one call seeds torch/numpy/Brownian; named entropy streams
│   ├── ic_samplers.py MIC initial-condition distributions, shared by both stacks
│   ├── weighting.py   λ balancing: fixed, GradNorm, NTK, uncertainty
│   └── ledger.py      run directories, git SHA capture, config serialisation
├── ode/           model, losses, torchdiffeq wrappers, train
├── sde/           model, torchsde wrappers, brownian.py (common random numbers), train
│   └── losses/      data_.py, physics.py, continuity.py
├── systems/       ode/ (pendulum, lorenz63, fitzhugh_nagumo)
│                  sde/ (ou, double_well_2d, double_well_multiplicative,
│                        chemical_langevin, stochastic_van_der_pol)
├── metrics/       deterministic, distributional, calibration, rare_events, thermo
├── baselines/     external comparisons (registered; not yet implemented)
└── experiments/   grid, evaluation, exp1_sanity, exp2_pilot, exp3_full, power, costing

configs/           the entry configuration per experiment stage; nothing hardcoded. Grid and
                   pilot configurations are derived from grid.Cell.config(), not stored.
tests/             18 modules, including both gates and the SymPy derivation checks
scripts/           run_exp1, run_exp2, run_exp3, probe_throughput, build_tables
```

## Install

```bash
pip install -e ".[dev]"          # from this directory
uv pip install -e ".[dev]"       # or with uv
```

Dependencies: `torch`, `torchsde`, `torchdiffeq`, `numpy`, `scipy`, `POT`, `matplotlib`. JAX is
not used. `sigkernel` is declared as the optional `sig` extra to put the dependency decision on
the record; it is not installed. It has no PyPI release at all and installs only from its git URL,
which is outside this repository's PyPI-only dependency policy.

## Tests

```bash
pytest                                    # the whole suite — this is the gate
pytest tests/test_gate1_ou.py tests/test_gate2_limit.py -v
MPINDE_TEST_SEED=7 pytest                 # permuted collection order and re-seeded RNGs
pytest -m 'not slow'                      # development shortcut, ~35 s cheaper, NOT the gate
ruff check src tests
mypy src
```

Every test runs on CPU in seconds and is deterministic given a seed. Anything longer is marked
`@pytest.mark.slow`, which does *not* remove it from the default selection —
`tests/test_selfchecks.py` fails if the default selection ever becomes a strict subset of the
suite, and `tests/test_conftest_ordering.py` fails if `MPINDE_TEST_SEED` stops permuting
collection order. Both are subprocess collections, so they fail when the mechanism is unwired
rather than merely misconfigured.

`filterwarnings` promotes `RuntimeWarning` **and** `UserWarning` to errors: `torchsde` signals an
out-of-span Brownian query as a `UserWarning` and then silently clamps it.

## Conventions

Three, all enforced in `core/protocols.py` and all repository-wide:

1. **Shapes are time-first `(T, B, D)`.** `z0` is `(B, D)`, `ts` is `(T,)`, output is `(T, B, D)`
   with `out[0] == z0` exactly. Both `torchdiffeq` and `torchsde` return time-first, so this needs
   zero permutes in either stack — a batch-first convention would require a transpose in exactly
   one of them, which is the asymmetry Gate 2 exists to catch.
2. **Itô is the default.** Every system, loss and metric is written in the Itô convention unless
   its docstring says otherwise. In `torchsde` only `euler`, `milstein` (Itô variant) and `srk` are
   Itô schemes; every other method — `reversible_heun`, `midpoint`, `heun`, `euler_heun`,
   `log_ode` — is Stratonovich-**only**, and pairing one with `sde_type="ito"` is a silent
   convention error, not a solver preference. Spell the log-ODE scheme `log_ode`, not
   `log_ode_midpoint`: `torchsde` dispatches on the *value* of `settings.METHODS.log_ode_midpoint`,
   which is `'log_ode'`, so the longer spelling is the one string in that table that never runs.
3. **Monte-Carlo error is mandatory, not decorative.** `MetricResult` has no default for
   `mc_stderr`. A difference below Monte-Carlo error is a null result and is reported as one.
