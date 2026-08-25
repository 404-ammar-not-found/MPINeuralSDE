# MPINSDE — physics-informed multiple-shooting neural SDEs, and what held-out initial conditions test

Anonymous code and data release for the NeurIPS 2026 workshop submission *MPINSDE: Physics-Informed
Multiple-Shooting Neural Stochastic Differential Equations, and What Held-Out Initial Conditions
Actually Test*. The package learns an Itô SDE `dz = f_θ(z,t) dt + g_φ(z,t) dW_t` from trajectories
with a physics residual on the drift and a multiple-initial-condition (MIC) multiple-shooting
curriculum, and scores the four cells of the 2×2 ablation (NeuralSDE / +phys / +MIC / MPINSDE) on
held-out initial conditions stratified by distance from the training support. Everything the paper
reports is regenerated from `results/` by the commands in [`docs/REPRODUCE.md`](docs/REPRODUCE.md).

## Installation

Python 3.12 (tested: 3.12.13); CPU is sufficient — nothing here needs a GPU.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt     # exact versions the numbers were produced with
pip install -e ".[dev]"                  # the package + pytest/ruff/mypy
```

`pyproject.toml` carries the lower bounds (`torch>=2.0`, `torchsde>=0.2.6`, `torchdiffeq>=0.2.3`,
`numpy`, `scipy`, `POT`, `matplotlib`); `requirements-lock.txt` is the pinned superset
(torch 2.13.0, torchsde 0.2.6, torchdiffeq 0.2.5, numpy 2.5.1, scipy 1.18.0, matplotlib 3.11.1).

## Quickstart: smoke test (≈ 25 s on a laptop CPU)

```bash
pytest tests/test_smoke_pipeline.py -q
```

It (i) rebuilds every shipped run directory's configuration from `configs/extrapolation.py` and
checks the hash in the directory name, and (ii) trains the baseline and MPINSDE for 6 epochs on a
short horizon into a temporary directory, writes the shard JSON the tables are built from, and draws
Figure 1 from those checkpoints. The same thing by hand:

```bash
python scripts/run_extrapolation.py --epochs 6 --seeds 0 --cells NeuralSDE MPINeuralSDE --t1 2 \
    --n-ics 4 --n-paths 4 --weighting pinned_phys --lambda-phys 0.01 \
    --runs-root /tmp/smoke/runs --ledger /tmp/smoke/LEDGER.md --out /tmp/smoke/shard.json
```

The full test suite (`pytest`, ≈ 2 min) includes the two correctness gates (analytic OU; `g = 0`
recovers the ODE stack) and SymPy checks of every system's derivations.

## Repository layout

```
configs/extrapolation.py   the paper's configuration: the four cells and build_cfg (nothing hardcoded in the runner)
configs/exp1_sanity.py     registered Experiment-1 config (programme, not the paper)
src/mpinde/
  core/        config (frozen, hashed), nets, seeding (named entropy streams), IC samplers, λ weighting, ledger
  sde/         model, torchsde wrappers, Brownian CRN, train loop, losses/ (data, physics, continuity)
  ode/         the σ→0 deterministic stack (Gate-2 fixture; not trained by the paper)
  systems/     sde/ (double_well_2d = the paper's testbed; ou, chemical_langevin, … = gates/programme), ode/
  metrics/     deterministic (axis 1, primary), distributional / calibration / rare_events / thermo (the six-axis re-evaluation, Table `tab:sixaxis`)
  experiments/ evaluation (strata), power (paired tests, Holm), grid / exp1–3 / costing (registered programme)
scripts/
  run_extrapolation.py     trains one (cell, seed, λ) shard and scores the strata   ← the paper's driver
  run_queue.sh             drains a job file of shards (how the sweep was run)
  eval_transient.py, eval_gnorm.py, probe_support_occupancy.py, eval_six_axis.py   eval-only derived artefacts from checkpoints
  sweep_report.py          the statistics (paired gaps, floors, Holm) — stdout
  build_*.py, fig_workshop_setup.py, fig_drift_field.py, fig_extrap_mech.py   paper tables/figures
  run_exp1/2/3.py, build_tables.py, probe_throughput.py   registered programme (not used by the paper)
results/     IMMUTABLE: what the paper reads (see below); ≈ 336 MB, 2327 tracked files (history.json dominates)
runs/        raw outputs of new runs (gitignored)
paper/       LaTeX source: hand-written prose at the root (main.tex, appendix.tex, sections/); every
             number-bearing .tex file is generated into paper/generated/; latexmk by-products go to paper/build/
tests/       the suite; tests/test_smoke_pipeline.py is the reviewer smoke test
docs/        REPRODUCE.md, MISSING.md, overview.md (programme), preregistration.md, design-decisions.md
```

### What `results/` contains (and its naming schema)

A curated, byte-for-byte copy of the run outputs the paper reads — nothing is edited, nothing else
is added. Per-run directories are named `extrap.<cell>-<sha256(config)[:12]>-<seed>` (the hash
is over the full `RunConfig`; `config.json`, `meta.json`, `metrics.json`, `history.json`,
`best.pt`, `grad_snr.json`, `g_norm_trajectory.json` inside). Method and seed are in the name;
λ_phys and the system are in `config.json`. Run directories live under `results/extrap/`; sweep
shards are `results/arms/<tag>/<cell, '+'→'_'>.s<seed>.json` across 18 arm tags: the λ sweep
(`conv3000` = λ_phys 1.0, `lam0.01`, `lam0.1`, `lam10`/`lam10r2`), the fixed-data arms
(`fixed8`, `fixed32`), residual v2 (`resid2*`), the small-box extrapolation arms (`extrapS*`),
and the consistent-likelihood Ozaki arms (`ozaki*`). Derived, eval-only artefacts sit in
`results/derived/`: `transient_<tag>.json`, `gnorm_lam0.01.json`, `support_occupancy.json`,
per-shell extrapolation scores (`extrap_shells_*.json`, `extrap_decompose_*.json`), and
`six_axis/<cell>.lam<λ>.s<seed>.json` (one six-axis evaluation per shipped checkpoint). The two
λ-independent cells (NeuralSDE, +MIC) are trained once and reused across arms by `(cell, seed)`
(`--reuse`). On disk: `conv3000/` 20 shards (4 cells × seeds 0–4), `lam0.01/` 30 shards (MPINSDE
and +phys seeds 0–9; NeuralSDE and +MIC seeds 5–9, with 0–4 reused from `conv3000`), `lam0.1/`
20 shards (physics cells, n = 10), `lam10/` + `lam10r2/` 15 + 15 (MPINSDE v1 and residual-v2
n = 10, +phys n = 5). The arm-by-arm shard inventory is in `docs/MISSING.md`.

## Reproducing the paper

One command recreates everything — every table, macro file and figure from `results/`,
verified byte-for-byte against the committed files, then the PDF (≈ 4 min on a laptop CPU;
on a fresh clone it first bootstraps `.venv`):

```bash
bash reproduce.sh
```

Per-artefact commands, all from the repository root, all reading `results/`, are in
[`docs/REPRODUCE.md`](docs/REPRODUCE.md) (the full artefact → command table with runtimes).
The main ones:

```bash
python scripts/build_workshop_table.py --arm 0.01=results/arms/lam0.01 --arm 0.1=results/arms/lam0.1 \
    --arm 1.0=results/arms/conv3000 --arm 10=results/arms/lam10 \
    --reuse results/arms/conv3000 --reuse results/arms/lam0.01 \
    --runs-root results --out paper/generated             # table1/2, numbers.tex + macros
python scripts/build_robustness_table.py --runs-root results --out paper/generated/robustness_table.tex
python scripts/fig_workshop_setup.py --mpinsde results/extrap/extrap.MPINeuralSDE-4033bdca050c-0 \
    --baseline results/extrap/extrap.NeuralSDE-4307d3bcd30c-0 --out paper/figures/fig_setup.pdf
cd paper && SOURCE_DATE_EPOCH=0 latexmk -pdf main.tex
```

The generated `.tex` files are committed; rebuilding them from `results/` reproduces them exactly
except for the provenance stamp in the header comment.

## Retraining the study

One command retrains every run behind `results/` and re-derives the evaluation artefacts
from the fresh checkpoints (into the gitignored `runs/`; resumable, so a killed queue
restarts where it stopped):

```bash
bash retrain.sh          # ≈ 3–5 days at SLOTS=7; the cheap path is reproduce.sh
```

The job list is generated by `scripts/build_jobs.py` from the `argv` recorded in every
shipped run's `meta.json` and checked to cover exactly the shard JSONs in `results/arms/`
— 280 jobs, one per shipped run. Seeds pin every random stream, so the same hardware and
library stack reproduces the shipped numbers exactly; a different CPU/BLAS reproduces the
paper's conclusions, not bit-identical floats (see `docs/REPRODUCE.md` §Determinism).
To retrain a subset, hand `run_queue.sh` your own job file:

```bash
cat > jobs.txt <<'JOBS'
conv3000 NeuralSDE 0 -
conv3000 MPINeuralSDE 0 -
lam0.01 MPINeuralSDE 0 0.01
JOBS
JOBS=jobs.txt SLOTS=7 EPOCHS=3000 bash scripts/run_queue.sh    # job line: <tag> <cell> <seed> <lambda_phys|->
python scripts/sweep_report.py --arm 0.01=runs/lam0.01 --arm 1.0=runs/conv3000 --reuse runs/conv3000
```

`-` means the CoreConfig default λ_phys = 1.0. Each shard is one process
(`OMP_NUM_THREADS=2`); measured wall-clock per 3000-epoch shard on the uncontended run
(`results/arms/conv3000/*.json`, field `seconds`, medians): NeuralSDE 22 min, +phys 63 min, +MIC 67 min,
MPINSDE 111 min. Resume is by artefact: an existing shard JSON is skipped.

## Known limitations

- **Seeds / arms.** λ_phys = 0.01 has n = 10 seeds, λ_phys = 1.0 has n = 5 (n = 10 for the
  λ-independent cells), λ_phys = 0.1 has n = 10 for the physics cells (`results/arms/lam0.1/`),
  λ_phys = 10 has n = 10 for MPINSDE and n = 5 for +phys (`results/arms/lam10/`, `lam10r2/`).
  Seed counts per arm are stated in the table captions; unequal arms are tested on the seed
  intersection.
- **One testbed.** Only the Tier-1 double well was run at paper grade. The preregistered
  measurement is the axis-1 held-out-IC error; the six-axis re-evaluation of the same 52
  checkpoints (`results/derived/six_axis/`, Table `tab:sixaxis`) is confirmatory and, with 42 paired
  tests at n = 10, cannot survive Holm correction by construction. The other testbeds and the
  external baselines in `docs/overview.md` are implemented but not part of the study.
- **Provenance of the shipped runs.** They were produced on a remote Linux CPU host from a
  non-git copy of the tree: each `meta.json` records `git.sha = "unavailable"`, and the host's
  CPU model and thread count are not recorded. Re-training reproduces the *procedure* and the
  seeds; bitwise-identical losses across machines are not promised (see REPRODUCE.md).
- **Rare events.** On the six-axis table every treated cell's mean first-passage time is
  further from the truth than the baseline's (`results/derived/six_axis/`); the paper gives this a
  Kramers reading (cancelling errors in the baseline) that was not tested by measuring the
  learned barrier directly.

See [`docs/MISSING.md`](docs/MISSING.md) for the full list of what is not in this repository and
what is still pending.

## License

MIT — see [LICENSE](LICENSE). Anonymised for review; `CITATION.cff` will carry the authors in
the camera-ready version.
