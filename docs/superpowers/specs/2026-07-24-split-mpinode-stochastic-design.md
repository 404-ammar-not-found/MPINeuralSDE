# Split MPINeuralODE into deterministic + stochastic folders

**Date:** 2026-07-24
**Status:** Approved for implementation

## Goal

Split the single `mpineuralode/` package into two ICML-grade, clearly separated
codebases — one for the deterministic **MPINODE** (Neural ODE) pipeline, one for
the **stochastic MPINODE** (Neural SDE) pipeline — without duplicating the shared
core they both genuinely depend on.

## Why this is non-trivial

The base package has *zero* dependency on `sde/` (one-way), but `sde/` reaches
into the base for load-bearing things, verified by import graph:

- `sde/fields.py` → `models.NeuralODEField` — `DriftMLP` **subclasses** it (live
  inheritance, so torch checkpoints transfer via `drift_from_torch`).
- `sde/training.py`, `sde/evaluation.py` → `config.Config` — one shared dataclass.
- `sde/systems.py` → `systems.{LotkaVolterra, Lorenz63, FitzHughNagumo}`.

And two experiment scripts are deliberately cross-pipeline (they compare torch
baselines against Neural SDEs): `run_full_experiment_grid.py`,
`run_det_vs_stoch_mirror.py`. They cannot live in only one folder.

## Decisions (from brainstorming)

1. **Shared `core/` package** — no duplication, no drift. (Not: full duplicate; not: two repos.)
2. **Clean break, new names** — `mpinode_core`, `mpinode`, `mpinode_sde`. Old
   `mpineuralode` import name and `mpineuralode` console script are gone. The repo
   is the only consumer, so this is safe.
3. **ICML bar via layout/docs/reproducibility, not packaging ceremony** — ONE root
   `pyproject.toml` workspace declaring all three packages. No Hydra/Makefile/CI/Docker.

## Target layout

```
MPINeuralODE/
  pyproject.toml            # workspace: 3 packages, console script `mpinode`
  README.md                 # top-level map of the 3 packages
  ARCHITECTURE.md  CLAUDE.md # updated
  docs/  paper/             # shared write-up (stay)

  core/mpinode_core/        # SHARED
    __init__.py             #   re-exports Config, systems, NeuralODEField, PositivityWrapper
    config.py               #   Config (incl. sde_* fields — shared contract)
    fields.py               #   NeuralODEField + PositivityWrapper (SDE subclasses these)
    systems/                #   DynamicalSystem, LotkaVolterra, Lorenz63, FitzHughNagumo

  mpinode/                  # DETERMINISTIC
    README.md
    mpinode/                #   package `mpinode`
      __init__.py           #     train, train_method, METHODS, evaluate, three_axis_report,
      models.py             #       StructuredField (torch-only UDE oracle)
      losses.py training.py evaluation.py cli.py
    scripts/run_benchmark.py  # was scripts/run_deterministic_benchmark.py
    examples/run_three_systems.py
    tests/test_smoke.py

  stochastic/               # STOCHASTIC
    README.md
    mpinode_sde/            #   package `mpinode_sde` (was mpineuralode/sde/)
      __init__.py fields.py integrate.py losses.py systems.py training.py evaluation.py
    scripts/run_benchmark.py  # was experiments/lotka_volterra/run_sde_quick_benchmark.py
    tests/test_sde.py test_sde_math.py test_sde_stochastic.py

  experiments/lotka_volterra/  # CROSS-PIPELINE (imports all 3)
    run_full_experiment_grid.py  run_det_vs_stoch_mirror.py
    plot_experiment_figures.py   README.md
```

## The core boundary (load-bearing)

`models.py` **splits**:
- `NeuralODEField` + `PositivityWrapper` → `mpinode_core.fields` (SDE subclasses `NeuralODEField`).
- `StructuredField` → `mpinode.models` (deterministic-only `Structured` method).

`Config` and `systems/` → `mpinode_core` verbatim.

## Dependency DAG (acyclic)

```
mpinode_core  ←  mpinode
mpinode_core  ←  mpinode_sde
mpinode_core, mpinode, mpinode_sde  ←  experiments
```
Runtime packages never import across the mpinode/mpinode_sde boundary. (The
`test_sde_math.py` parity test imports `mpinode.losses` for a base-vs-SDE math
cross-check — a test-only cross-import, fine in a single installed workspace.)

## Import rewrites (per-submodule, not a blind sed)

- `mpineuralode.sde.X`     → `mpinode_sde.X`
- `mpineuralode.config`    → `mpinode_core.config` (or `mpinode_core`)
- `mpineuralode.systems`   → `mpinode_core.systems` (or `mpinode_core`)
- `mpineuralode.models`    → `mpinode_core` for NeuralODEField/PositivityWrapper;
                             `mpinode.models` for StructuredField (split by symbol)
- `mpineuralode.losses`    → `mpinode.losses`
- `mpineuralode.evaluation`→ `mpinode.evaluation`
- `mpineuralode.training`  → `mpinode.training`
- `from mpineuralode import (...)` → split: Config/systems from `mpinode_core`,
  train/evaluate/etc from `mpinode`.
- Console script `mpineuralode` → `mpinode`.

## pyproject workspace

```toml
[project]
name = "mpinode"
# same deps (numpy, torch, torchdiffeq, matplotlib) + dev/plotting extras

[project.scripts]
mpinode = "mpinode.cli:main"

[tool.setuptools.packages.find]
where   = ["core", "mpinode", "stochastic"]
include = ["mpinode_core*", "mpinode*", "mpinode_sde*"]
exclude = ["tests*", "scripts*", "examples*"]
```

## Verification gate

`pip install -e .` then run all four suites:
`test_smoke.py`, `test_sde.py`, `test_sde_math.py`, `test_sde_stochastic.py`.
Green = split correct (the tests already exercise every cross-package seam). Also
smoke the two console/reproduce scripts import-resolve. Not "done" until green.

## Mechanics

- `git mv` throughout so file history follows.
- Docs (`CLAUDE.md`, `ARCHITECTURE.md`, `docs/*.md`, `.claude/agents/mathematician.md`)
  updated to the new module paths and reproduce commands. The already-removed
  `cloud/` section is dropped from `CLAUDE.md`.

## Out of scope

Hydra config trees, Makefile, CI yaml, Dockerfile — not in the current workflow;
excluded as "looks rigorous, rots unused."
