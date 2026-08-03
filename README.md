# MPINDE

**Physics-informed, multiple-shooting neural differential equations — deterministic and stochastic, on one shared core.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue?logo=python&logoColor=white)](https://python.org)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

[Aim](#aim) · [What is here](#what-is-in-this-repository) · [How it works](#how-it-works) · [Install](#install) · [What to run](#what-to-run-and-what-it-produces) · [Layout](#repository-layout) · [Status](#status-and-limitations)

---

## Aim

Fitting a neural SDE to observed trajectories fits one realisation, pathwise. It does not, on its
own, recover the *law*. A model can match short-horizon paths closely and still place the
invariant measure in the wrong place, get the escape rate between metastable states wrong by an
order of magnitude, and manufacture entropy production in a system that has none — because **no
term in a pathwise training loss can see any of those things.** Matching every one-time marginal
is not sufficient either: for any Itô process there is an SDE with non-random coefficients sharing
all its one-dimensional marginals (Gyöngy, *Probab. Theory Relat. Fields* **71**:501–516, 1986,
[doi:10.1007/BF00699039](https://doi.org/10.1007/BF00699039); extended by Brunick & Shreve,
[arXiv:1011.0111](https://arxiv.org/abs/1011.0111)).

MPINeuralSDE learns an Itô SDE

$$\mathrm{d}z = f_\theta(z,t)\,\mathrm{d}t + g_\phi(z,t)\,\mathrm{d}W_t$$

from trajectory data, and adds two constraints aimed exactly at that gap:

1. **A physics anchor that constrains the noise, not only the drift.** Two instances, and they are
   not equivalent. On a gradient system the fluctuation–dissipation relation pins
   $g_\phi g_\phi^{\mathsf T}$ to $2k_BT\gamma^{-1}$ from known temperature and friction — an
   absolute target on the diffusion, with **no dependence on the learned drift**; the residual's
   signature takes no drift, and that is the mathematics, not an omission. On a chemical Langevin
   system the propensity cone $g g^{\mathsf T} = \Omega^{-1} S\,\mathrm{diag}(a(z))\,S^{\mathsf T}$
   is a genuine joint feasibility constraint on $(f_\theta, g_\phi)$: it pins the noise *geometry*
   everywhere and bounds the magnitude only from below (1.8×–399× of slack on the Brusselator).
   Neither makes the diffusion a *function* of the drift, and the phrase *drift–diffusion
   coupling* is used below only for the chemical-Langevin instance. Diffusion is otherwise
   identified only from transition statistics, which is where the estimator bias lives.
2. **A multiple-initial-condition (MIC) multiple-shooting curriculum**, so the field is
   constrained away from the trajectories the training data happens to visit — in a multi-well
   system, the sharpest form of the question: does the model recover the dynamics in regions of
   low stationary mass? At the registered Tier-1 amplitude $\sigma = 0.5$ the barrier is
   $2V^\ddagger/\sigma^2 = 2$, so $\rho(\text{saddle})/\rho(\text{well}) = e^{-2} \approx 0.135$
   and a training trajectory is an ergodic sample of *both* wells (measured: 99% of paths cross by
   $t = 20$). A genuinely one-well-confined variant needs its own $\sigma$, its own IC
   restriction and its own cost line, and is not registered here.

Evaluation is then deliberately **six-axis**, chosen so that no single training objective can see
all six at once. A method that wins axis 1 and loses axis 3a has not learned the dynamics; it has
learned the sample.

The deterministic predecessor, **MPINeuralODE**, is in this repository as a required baseline and
as the $\sigma \to 0$ limit that the stochastic stack is checked against — not as a research
target. Its results are reported in the preprint ([arXiv:2605.13305](https://arxiv.org/abs/2605.13305))
and are not re-derived here.

> **This repository reports no experimental results.** The method, the systems, the metrics, the
> two correctness gates and the training pipeline are implemented and tested; the benchmark has
> not been run. See [Status and limitations](#status-and-limitations).

## Related work

**Physics-informed learning of an SDE.** The nearest named method is SPINODE (O'Leary, Paulson &
Mesbah, *J. Comput. Phys.* **468**:111466, 2022, [arXiv:2109.01621](https://arxiv.org/abs/2109.01621)),
which propagates stochasticity through the *known* structure of the SDE into deterministic moment
ODEs and learns the hidden physics by matching predicted to empirical moments. MPINeuralSDE
identifies drift and diffusion from transition statistics instead, and constrains $g_\phi$ by a
feasibility residual rather than by moment matching. The differentiation is per instance, not
global: a drift residual is $f$-only and provably silent on $g$ (a $g_\phi \equiv 0$ model scores
identically on it); the chemical-Langevin instance is a joint feasibility constraint on
$(f_\theta, C_\phi)$ whose only physics input is the stoichiometry $S$ — topology, not rate law —
so on Tier 3 it assumes strictly less than a drift residual does; the Tier-1 FDT instance is *not*
in that position, because its target is auto-built from the system's true covariance (see
[Status](#status-and-limitations)). Physics-informed neural SDEs otherwise put the physics in the
drift: Djeumou, Neary & Topcu (CoRL 2023, [arXiv:2306.06335](https://arxiv.org/abs/2306.06335))
compose the drift from known and learned terms and repurpose the diffusion as a distance-aware
epistemic-uncertainty estimate; PI-SDE (Jiang & Wan, *Bioinformatics* **40**(Suppl_2):ii120–ii127,
2024, [doi:10.1093/bioinformatics/btae400](https://doi.org/10.1093/bioinformatics/btae400))
parametrises a potential function and a diffusion coefficient with separate networks and
regularises the potential landscape with a Hamilton–Jacobi term.

**Fluctuation–dissipation-constrained diffusions.** These exist. Sachs, Stark, Maurer & Ortner
(*Mach. Learn.: Sci. Technol.* **6** 015016, 2025,
[doi:10.1088/2632-2153/ada248](https://doi.org/10.1088/2632-2153/ada248)) parametrise the diffusion
matrix in an equivariant ACE basis and derive the friction tensor from it via the
fluctuation–dissipation relation, so the relation holds *by construction* rather than as a
residual. Concurrent preprints impose consistency architecturally in the same spirit: Giorgini
([arXiv:2505.01895](https://arxiv.org/abs/2505.01895)) parametrises the drift through the
steady-state score and a constant mobility whose antisymmetric part carries the non-equilibrium
circulation; Zhu, Soh, Pavliotis & Li ([arXiv:2510.24160](https://arxiv.org/abs/2510.24160)) learn
identifiable dissipative dynamics and read entropy production off the parameters. All three impose
the structure on a single system class by construction. Here it is a soft residual inside a
composite objective, which admits a second, non-equilibrium instance (the CLE cone) with no
by-construction parameterisation, and makes the anchor an ablatable term separable from MIC.

**Multiple shooting.** The MIC curriculum's lineage — Bock & Plitt (1984), Turan & Jäschke
(*IEEE L-CSS* **6**:1897–1902, 2022) — is carried by the deterministic predecessor cited below.
The hop this work makes is to a *stochastic* system, and multiple shooting has already been taken
there: GOKU-UI ([arXiv:2307.05735](https://arxiv.org/abs/2307.05735)) trains latent SDEs with a
multiple-shooting strategy in latent space, and Iakovlev et al. (ICLR 2023) use sparse Bayesian
multiple shooting for latent neural ODEs. The differentiators here are per-epoch resampling of
initial conditions over a domain, in the *observed* state space rather than a learned latent one,
and combination with a physics anchor on the diffusion. The stochastic continuity term itself is
the LNA multiple-shooting form of Zimmer & Sahle (*IET Syst. Biol.* **9**(5):181–192, 2015).

**Training objectives.** Neural-SDE training objectives are cited at their level in
[`docs/design-decisions.md`](docs/design-decisions.md) D1–D2 (SDE-GAN, latent SDE, signature-kernel
scores). The registered data-loss axis predates 2024 by design and not by oversight; see D2 for why
Finite Dimensional Matching (Zhang, Viktorov, Jung & Pitler, ICLR 2025,
[arXiv:2410.03973](https://arxiv.org/abs/2410.03973)), SDE Matching (Bartosh, Vetrov & Naesseth,
ICML 2025, [arXiv:2502.02472](https://arxiv.org/abs/2502.02472)) and DynGMA (Zhu & Li,
[arXiv:2402.14475](https://arxiv.org/abs/2402.14475)) are not on the grid.

## What is in this repository

| Package | What it is |
| --- | --- |
| **`mpinde/`** | **MPINeuralSDE — the contribution.** A PyTorch package (`torchsde` + `torchdiffeq`) holding the stochastic method, the deterministic baseline, five testbeds, nineteen metrics, the six-axis evaluator and the pre-registered experiment runners. Everything below refers to this unless stated otherwise. |
| `mpineuralode/` | **The deterministic predecessor** (Yang, Malpica-Morales, Papadakis Wood, Kalliadasis; [arXiv:2605.13305](https://arxiv.org/abs/2605.13305); AI for Physics Workshop @ ICML 2026 — non-archival). Torch Neural ODE with a physics residual and MIC multiple shooting, plus an optional JAX/diffrax neural-SDE prototype. Kept intact and reproducible; see [its section below](#the-deterministic-predecessor). |

The two are separate installs. `mpinde/` does not import `mpineuralode/`, and does not use JAX.

## How it works

### The objective

$$\mathcal{L} = \mathcal{L}_{\text{data}} + \lambda_{\text{phys}}\mathcal{L}_{\text{phys}} + \lambda_{\text{cont}}\mathcal{L}_{\text{cont}} + \lambda_{\text{reg}}\lVert\theta\rVert_1$$

Every term is a swappable *level*, selected by a field on the frozen `RunConfig`. Requesting an
unimplemented level raises with a message naming what is missing — it never silently degrades.

| Term | Config field | Implemented levels | What it does |
| --- | --- | --- | --- |
| $\mathcal{L}_{\text{data}}$ | `sde.data_loss` | `em_nll` (default), `ozaki`, `pathwise_mse` | Transition pseudo-likelihood: identifies drift **and** diffusion from transition statistics, with no model rollout. `ozaki` is the local-linearisation form, which removes the Euler–Maruyama bias below **for state-independent diffusion**, and reduces but does not remove it otherwise: its own residual is $\hat G - G = \tfrac{\Delta}{4}\,G{:}\nabla^2 G + O(\Delta^2)$, non-zero for any state-dependent $g$ — which includes every chemical-Langevin system. `pathwise_mse` is the $\sigma\to0$ anchor. |
| $\mathcal{L}_{\text{phys}}$ | `sde.physics_anchor` | `drift`, `drift_diffusion` | Symmetric drift residual against known partial mechanics; `drift_diffusion` adds the coupling head (FDT / chemical-Langevin feasibility). `drift_diffusion` is admissible on Tiers 0/1 (FDT, constant `g`) and Tier 3 (CLE) only: Tier 2 and Tier 4 refuse, and both refusals are properties of the physics — state-dependent `g` with no reaction structure has no constant target, and Tier 4's `σ_q = 0` makes `2k_BTγ⁻¹` singular. `mpinde.sde.train.coupling_refusal` emits the exact strings. |
| $\mathcal{L}_{\text{cont}}$ | `sde.continuity_loss` | `pointwise`, `lna`, `lna_boundary` | MIC shooting penalty across segment interfaces. `pointwise` is registered *a priori* as the diffusion-collapse failure mode; the LNA forms carry the segment covariance instead of a point value, following the stochastic multiple-shooting formulation of Zimmer & Sahle (*IET Syst. Biol.* **9**(5):181–192, 2015, [doi:10.1049/iet-syb.2014.0020](https://doi.org/10.1049/iet-syb.2014.0020)), with `g_φ` learned rather than implied by known rate parameters. |
| $\lambda_{\text{reg}}\lVert\theta\rVert_1$ | `core.lambda_reg` | — | Sparsity prior on the network. The `Structured` oracle is exempt: on four physical constants an L1 term is a shrink-to-zero bias, not a prior. |

$\lambda$ balancing is itself a level (`core.weighting`): `fixed`, `gradnorm`, `ntk`, `uncertainty`.

### The methods

A 2×2 ablation, so the two contributions are separable:

| Method | Physics anchor | MIC shooting |
| --- | :---: | :---: |
| `NeuralSDE` | ✗ | ✗ |
| `NeuralSDE+phys` | ✓ | ✗ |
| `NeuralSDE+MIC` | ✗ | ✓ |
| **`MPINeuralSDE`** | **✓** | **✓** |

The ODE stack carries the predecessor's five: `NN`, `PINN`, `MIC`, `MPINODE`, `Structured`.

### Two correctness gates, and why the core is shared

An ODE system and an SDE system are the **same** `BaseSystem` object (`core/protocols.py`)
integrated through the **same** `Solver` interface. Two ABCs would let the stacks drift apart
invisibly — no run would fail. Because there is one, two differential tests become available:

- **Gate 1 — Tier-0 exactness.** On the Ornstein–Uhlenbeck rig every quantity has a closed form
  (transition density, stationary distribution, moments). The core must recover the known drift
  and diffusion to a characterised Monte-Carlo tolerance, and every metric must return its known
  exact value.
- **Gate 2 — the deterministic limit.** With $g_\phi \equiv 0$, the SDE model, solver, losses and
  metrics must reduce to their ODE counterparts on the *same* system. Run on the undamped
  pendulum — neutrally stable, so a discrepancy persists to $t=30$ instead of being damped away —
  and on the double well at $\sigma = 0$.

  Gate 2 does **not** assert agreement with `dopri5` to solver tolerance. Euler–Maruyama has a
  first-order *drift* error that is present at $\sigma = 0$ exactly, ten decades above any
  sensible adaptive tolerance, so such an assertion would fail permanently for a reason the gate
  is not about. It asserts instead against a fixed-step reference at matched $\Delta t$ — which
  reaches $6.0\times10^{-14}$ over 3000 float64 steps on the pendulum, i.e. bit-level agreement,
  a strictly stronger statement — or on the empirical $O(\Delta t)$ convergence *rate*.

Nothing downstream is trusted until both gates pass, and both are re-run after every change to
`core/`.

### The testbed ladder

| Tier | System | Why it is here |
| --- | --- | --- |
| 0 | Ornstein–Uhlenbeck | Correctness rig. Everything closed-form. **Never a reported result.** |
| **1** | **2-D coupled double well** | **Primary testbed.** A gradient system $\mathrm{d}z = -\nabla V\,\mathrm{d}t + \sigma\,\mathrm{d}W$ with exact invariant density $\rho_\infty \propto e^{-2V/\sigma^2}$, two wells, and — because it is a gradient system — a stationary entropy production rate that is *exactly zero*. Axes 2, 3b and 5 have exact targets on it. |
| 2 | Multiplicative anisotropic double well | State-dependent, non-isotropic noise. |
| 3 | Chemical Langevin — **Brusselator** | Where the drift–diffusion coupling head has a real geometric constraint. Schlögl was rejected: at $D=1$ the diffusion covariance is a scalar, the propensity cone has no *shape*, and the feasibility residual is inert by construction. Schlögl is retained as the $D=1$ negative control. |
| 4 | Stochastic Van der Pol | Limit cycle under noise. |

**Lotka–Volterra appears nowhere**, deliberately, and a reader of the ODE paper will ask why. The
property that made LV a good *deterministic* testbed is what makes it a bad *stochastic* one:
deterministically it is a neutrally stable centre, so vector-field error accumulates rather than
decaying. Add noise and that same centre is destroyed — coexistence is lost on a timescale set by
the population size. The stochastic system then has no non-trivial stationary distribution to
recover, no invariant to preserve, and an absorbing extinction state that every method reaches.
Every method scores similarly badly and the comparison carries no information.

### The six evaluation axes

One implementation (`experiments/evaluation.py`), used by every experiment. Three of the six axes
(2, 3b, 5) are *exact* comparisons on Tier 1; axes 1, 3a and 4 are scored against a reference
simulation of the true system and carry Monte-Carlo error, and axis 6 is a measurement rather than
a comparison. A system lacking a reference quantity causes the evaluator to **refuse**, not to
silently drop an axis.

| Axis | Question | Metrics |
| --- | --- | --- |
| 1 | Held-out initial conditions | `oos_mse` (strong error, under common random numbers), $W_2$, MMD² |
| 2 | Long horizon → invariant measure | KL and $W_2$ against the exact $\rho_\infty$ |
| 3a | Rare events | mean first-passage time, model vs. true, with relative error |
| 3b | Thermodynamic consistency | entropy production rate, detailed-balance residual |
| 4 | Calibration | CRPS, 50% and 90% coverage, rank uniformity |
| 5 | Noise recovery | $g$ error against the true diffusion, FDT residual |
| 6 | Efficiency | parameter count, number of function evaluations |

Axes 3a and 3b are the point of the design: **no training loss sees them.** A model can fit
marginals well and get the mean first-passage time wrong by an order of magnitude, and a learned
field with a spurious non-gradient component produces measurable entropy production in a system
whose true value is exactly zero.

## Install

Python ≥ 3.10. CPU is sufficient for the tests and both gates.

```bash
git clone https://github.com/LakeYang0818/MPINeuralODE.git
cd MPINeuralODE
python -m venv .venv && source .venv/bin/activate

pip install -e "mpinde[dev]"        # the contribution
pip install -e ".[dev,plotting]"    # the deterministic predecessor (optional, separate package)
```

or, with [uv](https://docs.astral.sh/uv/):

```bash
uv venv && uv pip install -e "mpinde[dev]"
```

`mpinde` pulls `torch`, `torchsde`, `torchdiffeq`, `scipy`, `POT`, `numpy`, `matplotlib`. The
`sig` extra (`sigkernel`) is declared to put the dependency decision on the record but is **not
installed and is not currently resolvable on PyPI**; nothing in the implemented path needs it.

## What to run, and what it produces

All commands are run from `mpinde/` unless noted.

### Verify the implementation

| Command | Produces |
| --- | --- |
| `pytest` | The whole suite, both correctness gates included. There is one selection and this is it. |
| `pytest tests/test_gate1_ou.py tests/test_gate2_limit.py -v` | The two gates alone, with per-assertion output. |
| `pytest tests/test_systems_symbolic.py` | SymPy verification that each system's potential, invariant density and generator are what the docstrings claim. |
| `MPINDE_TEST_SEED=7 pytest` | The same suite under a permuted collection order and re-seeded RNGs. |
| `ruff check src tests && mypy src` | Lint and types. |

`pytest -m 'not slow'` is a development shortcut, roughly 35 s cheaper. It is a strict subset and
is not the gate.

### Run the experiments

No benchmark result exists. Experiment 1 and the throughput probe have been executed locally for
cost measurement only; those runs predate the commit that made `mpinde/` tracked and are recorded
as provenance-inadmissible rather than reported. Experiments 2 and 3 have never been launched.
They execute in this order, and each one gates the next.

| Command | Produces | Lands in |
| --- | --- | --- |
| `python -m mpinde.experiments.grid` | Coverage report: which cells of the pre-registered grid are implemented today. Trains nothing. | stdout |
| `python scripts/probe_throughput.py --out cost.json` | Measured seconds/epoch and the concurrency at which one device saturates. | `cost.json` |
| `python scripts/run_exp1.py --root runs/stage1` | **Experiment 1** — pipeline sanity and cost measurement. Proves the pipeline emits an admissible ledger row. Exit 1 if any cell fails. | `runs/stage1/`, one directory per run: `config.json`, `history.json`, `metrics.json`, `six_axis.json`, `timings.json`, `best.pt` |
| `python scripts/run_exp2.py --dry-run --seconds-per-epoch <measured>` | **Experiment 2** cost projection only. Trains nothing, and refuses to run without a measured per-epoch cost from the step above. | stdout |
| `python scripts/run_exp2.py` | **Experiment 2** — the go/no-go pilot against the pre-registered rules P1–P5. **Exit code is the verdict: 0 = GO, 1 = CONDITIONAL, 2 = NO-GO.** | `runs/`, plus the verdict on stdout |
| `python scripts/run_exp3.py --dry-run` | **Experiment 3** — exactly what the full grid would run, at what cost, and which cells cannot run yet. Launches nothing. | stdout |
| `python scripts/run_exp3.py --budget-gbp 50 --workers 4` | **Experiment 3** — the full pre-registered grid, resumable: rerun the same line after any interrupt. Refuses to launch on unmeasured cost. | `runs/` |
| `python scripts/build_tables.py --stage final` | Tables 1–3, generated from the run directories. Tables are generated, never hand-typed. | stdout or `--out` |

Throughput is measured: `experiments/costing.MEASURED_CPU` records 1.3492 s/epoch, probed on an
Apple M-series laptop on 2026-07-27, which Experiment 1 is meant to replace with a measurement on
the target hardware. At that basis the 1,400-row grid prices at £118.72 (£87.94–182.65) on the P5
reference rate, with five one-sided upward terms unpriced, so **P5 fires** against the £50 ceiling
used in the Experiment-3 example above and the best pilot verdict currently reachable is
CONDITIONAL until the grid is re-scoped, the basis re-measured, or the ceiling raised. The grid
remains not launchable on an unmeasured cost estimate.

Run directories and the generated results ledger are local artifacts and are not committed.

### The deterministic predecessor

From the repository root, with the `mpineuralode` package installed:

```bash
python scripts/run_benchmark.py --logs-dir runs/v1                 # all five ODE methods
python scripts/run_benchmark.py --methods NN MPINODE --device cpu  # a subset
python -m pytest tests/test_smoke.py -q                            # its own suite
```

Full five-method run: about two hours on one CPU core, under twenty minutes on CUDA.

## Repository layout

```
mpinde/                          the contribution
├── src/mpinde/
│   ├── core/                    the ODE↔SDE contract and everything both stacks share
│   │   ├── protocols.py           System / Loss / Metric / Solver ABCs; shape + Itô conventions
│   │   ├── config.py              frozen hashable dataclasses; one config → one run directory
│   │   ├── nets.py                MLP drift field, diffusion heads, output wrappers
│   │   ├── seeding.py             one call seeds torch/numpy/Brownian; named entropy streams
│   │   ├── ic_samplers.py         MIC initial-condition distributions, shared by both stacks
│   │   ├── weighting.py           λ balancing: fixed, GradNorm, NTK, uncertainty
│   │   └── ledger.py              run directories, git SHA capture, config serialisation
│   ├── ode/                     MPINeuralODE: model, losses, torchdiffeq wrappers, train
│   ├── sde/                     MPINeuralSDE: model, torchsde wrappers, brownian.py (CRN), train
│   │   └── losses/                data_.py, physics.py, continuity.py
│   ├── systems/                 ode/ (pendulum, lorenz63, fitzhugh_nagumo)
│   │                            sde/ (ou, double_well_2d, double_well_multiplicative,
│   │                                  chemical_langevin, stochastic_van_der_pol)
│   ├── metrics/                 deterministic, distributional, calibration, rare_events, thermo
│   ├── baselines/               external comparisons (registered; see Status)
│   └── experiments/             grid, evaluation, exp1_sanity, exp2_pilot, exp3_full,
│                                power, costing
├── configs/                     the entry configuration per experiment stage; grid and pilot
│                                configurations are derived from grid.Cell.config(), not stored
├── tests/                       18 modules, both gates, SymPy derivation checks
└── scripts/                     the runners in the table above

mpineuralode/                    the published deterministic predecessor
scripts/                         its benchmark drivers; cloud runners under scripts/cloud/
tests/                           its test suite
docs/                            preregistration, design decisions, stochastic-extension notes
plots/                           committed figures from the published work
```

## Reproducibility conventions

Three are enforced in `core/protocols.py` and hold repository-wide:

1. **Shapes are time-first `(T, B, D)`**, with `out[0] == z0` exactly. Both `torchdiffeq` and
   `torchsde` return time-first, so this needs zero permutes in either stack; a batch-first
   convention would require a transpose in exactly one of them — an asymmetry at the precise seam
   Gate 2 exists to police.
2. **Itô is the default** for every system, loss and metric unless a docstring says otherwise.
   In `torchsde` only `euler`, `milstein` (Itô variant) and `srk` are Itô schemes; every other
   method — `reversible_heun`, `midpoint`, `heun`, `euler_heun`, `log_ode` — is
   Stratonovich-**only**. Pairing one with `sde_type="ito"` is a convention error, not a solver
   preference, and the wrappers reject it loudly.
3. **Monte-Carlo error is mandatory.** `MetricResult` has no default for `mc_stderr` — every
   metric author supplies either an estimated standard error or `0.0` meaning "closed form, no
   sampling". A difference below Monte-Carlo error is a null result and is reported as one.

And in the experimental protocol:

- **Every reported number traces to a run directory** carrying its config, git SHA, seed and raw
  output. Numbers are never hand-edited or transcribed; tables are generated.
- **≥5 seeds.** A gap smaller than the seed spread is a null result.
- **Training and evaluation draw Brownian paths from disjoint named entropy streams**, checked in
  `RunConfig.__post_init__`, so a model cannot be scored on the noise realisation it trained on.
- **Losing runs are reported**, not deleted.
- **Every derivation is numerically unit-tested** or it does not appear in the paper.
- **Baselines get equal treatment** — same budget, same tuning effort, same architecture where
  applicable, and the budget each received is documented.

The registered experimental design is in [`docs/preregistration.md`](docs/preregistration.md);
the design choices and the alternatives rejected are in
[`docs/design-decisions.md`](docs/design-decisions.md).

## Status and limitations

Stated plainly, because the honest version is short.

**Implemented and tested.** The shared core, both stacks, five stochastic testbeds, nineteen
metrics, the six-axis evaluator, both correctness gates, the deterministic baseline and the SDE
training loop. The test suite covers all of it, including SymPy verification of each system's
derivations and measured strong/weak convergence orders for the solvers.

**Not done.**

- **No benchmark experiment has been run**, so this repository reports no results. Experiments 1–3
  above are implemented and unlaunched.
- **The external baselines are registered but unimplemented** — SPINODE (O'Leary, Paulson & Mesbah,
  *J. Comput. Phys.* **468**:111466, 2022, [arXiv:2109.01621](https://arxiv.org/abs/2109.01621)),
  latent SDE, SDE-GAN, signature-kernel SDE, MPINeuralODE trained on SDE data (registered as the
  most important possible *negative* result), and the structured SDE oracle. That is six, not five;
  the four ablation corners exist as grid cells. This is the largest piece of remaining work.
- **On Tier 0/1 the FDT coupling target is auto-built from the true system's diffusion.**
  `sde/train.py::_build_coupling` reads `g gᵀ` off the testbed and installs it as the anchor's
  target, so the default `drift_diffusion` arm is handed the noise magnitude, and **both** axis-5
  metrics on that arm — `g_err` and the FDT residual — are functions of the training target rather
  than independent measurements. Any claim that turns on the anchor doing work must use a
  deliberately misspecified temperature. The pre-registered coupling test (rule P3) already runs on
  Tier 3, where the anchor sees only the stoichiometry `S` and the system size `Ω`; that is the
  uncontaminated instance.
- **`sigkernel` has no PyPI release** and installs only from its git URL, which is outside this
  repository's PyPI-only dependency policy; the signature-kernel scoring rule — likely both a good
  training objective and a good axis-1 metric — is therefore not on the implemented path, and the
  pre-registered fallback is the local-linearisation data loss. This is a policy choice, not an
  impossibility: a git install builds against torch 2.13.0 today.
- **Of the pre-registered grid, 180 of 1,400 enumerated cells are implemented.**
  `python -m mpinde.experiments.grid` prints the current figure rather than trusting this one.

**Two derivations that are results in their own right**, and are stated with their sign because
each one contradicts the assumption it was written to check:

- The Euler–Maruyama transition-likelihood estimator's diffusion bias has leading order, at
  $f_\theta = f_{\text{true}}$,

  $$\hat{G} - G = \tfrac{\Delta}{2}\left[JG + GJ^{\mathsf T} + \mathcal{L}G\right] + O(\Delta^2)$$

  The sign is system-specific: it is $\mathrm{sign}(\partial f/\partial z)$ only in 1-D with
  state-independent noise, because $\mathcal{L}G$ can dominate and flip it, and in $D > 1$ the
  bias is a matrix that can be indefinite even for a stable drift. The
  $\tfrac{\Delta^3}{4}(\mathcal{L}f)(\mathcal{L}f)^{\mathsf T}$ contribution from the
  drift-mismatch term is higher order but dominates numerically on strongly nonlinear drifts, and
  a misspecified drift adds $\Delta(f_\theta - f)(f_\theta - f)^{\mathsf T}$ at $O(\Delta)$. There
  is no observation budget at which the bias is invisible, so a diffusion recovered by `em_nll` is
  reportable only with the bias stated. The `ozaki` local-linearisation alternative removes the
  $JG + GJ^{\mathsf T}$ terms and the $(f\!\cdot\!\nabla)G$ half of $\mathcal{L}G$; the
  $\tfrac12 G{:}\nabla^2 G$ half survives, leaving $\tfrac{\Delta}{4} G{:}\nabla^2 G + O(\Delta^2)$
  for any state-dependent diffusion.
- The **boundary-scored** linear-noise-approximation continuity term (`lna_boundary`) **inflates**
  $g_\phi$ rather than collapsing it, by an amount set entirely by the segment length
  $L = (t_1 - t_0)/K$. At the registered corner $K = 4$ ($L = 2.5$) it recovers a $\sigma$ roughly
  three times too large — +201% with the LNA propagator at the production step
  `lna_dt = 0.01`, +218% as that step is refined to zero — while at $L \le 0.1$ the bias is under
  4%. The grid's MIC-on cells run the interval-wise `lna` level at $L = \mathtt{dt\_obs} = 0.1$
  and are not affected. This is the opposite direction to the failure mode the whole family was
  built around, and the reason that combination is kept as a positive control rather than a
  candidate.

## Citation

```bibtex
@misc{Yang2026MPINeuralODE,
  author        = {Yang, Lake and Malpica-Morales, Antonio and
                   Papadakis Wood, Frank Ioannis and Kalliadasis, Serafim},
  title         = {{MPINeuralODE}: Multiple-Initial-Condition Physics-Informed
                   Neural {ODE}s for Globally Consistent Dynamical System Learning},
  year          = {2026},
  eprint        = {2605.13305},
  archivePrefix = {arXiv},
  note          = {Presented at the AI for Physics Workshop at ICML 2026 (non-archival)},
}
```

## License

MIT — see [LICENSE](LICENSE).

Department of Chemical Engineering, Imperial College London.
