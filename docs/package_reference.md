# mpinde

Physics-informed, multiple-shooting neural differential equations — deterministic and stochastic,
on one shared core.

**The workshop study and the commands that regenerate it are in the
[repository README](../README.md) and [REPRODUCE.md](REPRODUCE.md); the full registered programme is in
[overview.md](overview.md).** This file is the package-level reference (written for the programme;
the paper uses `sde/`, `systems/sde/double_well_2d`, `metrics/deterministic`, `experiments/{evaluation,power}`).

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
│   ├── protocols.py   System / Metric / Solver protocols; shape and Itô conventions
│   ├── config.py      frozen hashable dataclasses; one config → one run directory
│   ├── nets.py        MLP drift field, diffusion heads, output wrappers
│   ├── seeding.py     one call seeds torch/numpy/Brownian; named entropy streams
│   ├── ic_samplers.py MIC initial-condition distributions, shared by both stacks;
│   │                  HalfSpaceSampler restricts the training support (extrapolation arm)
│   ├── weighting.py   λ balancing: fixed, GradNorm, NTK, uncertainty
│   └── ledger.py      run directories, git SHA capture, config serialisation
├── ode/           model, losses, torchdiffeq wrappers, train
├── sde/           model, torchsde wrappers, brownian.py (common random numbers), train
│   └── losses/      data_.py, physics.py, continuity.py
├── systems/       ode/ (pendulum, lorenz63, fitzhugh_nagumo)
│                  sde/ (ou, double_well_2d, double_well_multiplicative,
│                        chemical_langevin, stochastic_van_der_pol)
├── metrics/       deterministic, distributional, calibration, rare_events, thermo
└── experiments/   grid, evaluation, exp1_sanity, exp2_pilot, exp3_full, power, costing

configs/           the entry configuration per experiment stage; nothing hardcoded. Grid and
                   pilot configurations are derived from grid.Cell.config(), not stored.
tests/             25 modules, including both gates and the SymPy derivation checks
scripts/           verb taxonomy. run_ trains (run_extrapolation + run_queue.sh, the paper; run_exp1/2/3,
                   the programme); eval_/probe_ derive artefacts from checkpoints into results/derived/
                   (eval_transient, eval_gnorm, eval_six_axis, eval_extrap_shells, eval_extrap_decompose,
                   eval_drift_recovery, eval_residual_diag, probe_support_occupancy, probe_throughput);
                   build_ writes derived text (paper .tex via build_workshop_table, build_robustness_table,
                   build_pairwise_table, build_six_axis_table, build_fixed_table, build_extrap_shell_table,
                   build_decompose_macros, build_ozaki_sigma_macros, build_mfpt_signed_macros,
                   build_run_inventory, build_short_tables; the job file via build_jobs; ledger tables via
                   build_tables); fig_ draws paper figures (fig_drift_field, fig_extrap_mech);
                   sweep_report prints the paired statistics; shipped.py is the shared checkpoint loader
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

## What axis 1 measures, and what it does not

`evaluation.EXTRAP_STRATA` splits the held-out ICs by distance from the **training** support and
scores each stratum on one shared rollout: `interior`, `boundary`, `exterior` (out of support, up
to a measured ceiling), and `cross_basin` on restricted-support runs only.

This distinction is the point. Before 2026-08-14 the held-out ICs were drawn from the *same box*
the training sampler uses, so every axis-1 number graded generalisation **inside** the support —
which is a real measurement, and is not extrapolation. Two rules follow:

- **The unsuffixed keys (`oos_mse`, `w2`, `mmd2`) are in-support only** and keep their original
  meaning. Out-of-support ICs are never folded into them.
- **Only `rel_mse` may be compared across strata.** The raw MSE is unnormalised and exterior ICs
  sit at a larger radius, so their trajectories have a bigger second moment before any model
  error: measured on the first stratified run, interior→exterior degradation was 15× raw and
  3.5× scale-free. Cross-*cell* contrasts at a fixed stratum are unaffected.

`cross_basin` is empty unless `CoreConfig.ic_region` restricts training to one basin. With the
default `"full"` support the Tier-1 box is symmetric about the separatrix and every run already
sees both basins (measured `P(u > 0) = 0.4972`), so holding a basin out requires narrowing
training — which is why the extrapolation arm is a training change, carries its own config hash,
and runs *beside* the full-support grid rather than instead of it.

## The closure test is an interaction, not a gap

`power.closure_interaction` computes `S = (m_phys + m_MIC) − (m_both + m_base)`; `S > 0` is
synergy on a lower-is-better score. Only its `SYNERGY` verdict supports the closure claim.

The pairwise gap `min(m_phys, m_MIC) − m_both` is still reported and still means "did the
combination win at all" — but it equals `min(|a|, |b|)` under a purely additive truth, i.e. it is
**strictly positive whenever both ingredients help, interaction or not**. `ADDITIVE` is a
registered outcome (H0-closure), not a failure. Two scales are required to agree before a synergy
claim, because a raw-scale contrast calls every multiplicative improvement antagonistic and a
log-scale one calls every additive improvement synergistic.

At the registered five seeds the sign-flip p-value floor is `2^(1−5) = 0.0625 > α`, so
significance is **unattainable**; the gate is the noise floor and `p_signflip` is an audit column.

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
