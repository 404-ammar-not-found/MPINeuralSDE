# MPINSDE: When Does Prior Knowledge Help a Neural SDE Extrapolate?

[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.13-EE4C2C?logo=pytorch&logoColor=white)](requirements-lock.txt)
[![torchsde](https://img.shields.io/badge/torchsde-0.2.6-555555)](requirements-lock.txt)
[![torchdiffeq](https://img.shields.io/badge/torchdiffeq-0.2.5-555555)](requirements-lock.txt)
[![NumPy](https://img.shields.io/badge/NumPy-2.5-013243?logo=numpy&logoColor=white)](requirements-lock.txt)
[![SciPy](https://img.shields.io/badge/SciPy-1.18-8CAAE6?logo=scipy&logoColor=white)](requirements-lock.txt)
[![NeurIPS 2026](https://img.shields.io/badge/NeurIPS%202026-workshop%20submission-8A2BE2)](paper/main.tex)
[![License: CC BY 4.0](https://img.shields.io/badge/license-CC%20BY%204.0-green)](LICENSE)

Anonymous code and data release for the NeurIPS 2026 workshop submission (AI for Stochastic
Dynamics) *MPINSDE: When Does Prior Knowledge Help a Neural SDE Extrapolate?*

MPINSDE learns an Itô SDE `dz = f_θ(z) dt + g_φ(z) dW_t` from trajectories and builds prior
knowledge into it in two ways, each reformulated for noise:

- **A physics residual on the drift.** The gap `f_θ − f_phys` between the learned drift and
  the known one, penalised at collocation states. Its weight `λ_phys` has no natural scale
  against a likelihood, so it is swept over three decades.
- **A multiple-initial-condition (MIC) multiple-shooting curriculum.** Training initial
  conditions (ICs) are resampled every epoch from a queryable process (a slow simulator or a
  resettable experiment), each trajectory is split into shooting segments, and continuity
  between segments is scored under a linear-noise-approximation transition density instead
  of stitched pointwise.

Three design choices make this an SDE method rather than an ODE method with noise added. The
data term is the Euler--Maruyama transition pseudo-likelihood, not rollout error (rollout MSE
is minimised by a model with no noise). Continuity is scored as a distribution for the same
reason. The drift is bounded and the diffusion is softplus-positive, so the SDE has a unique
strong solution at every parameter value.

The four variants of the 2×2 ablation are **NeuralSDE** (neither), **+phys**, **+MIC** and
**MPINSDE** (both). Every number in the paper is regenerated from `results/` by one command.

## What the paper finds

The testbed is a two-dimensional double well `dz = −∇V dt + σ dW` with `σ = 0.5`, observed
every `Δ = 0.1` on `t ∈ [0, 10]`. Models are scored on held-out ICs by the strong error
under common random numbers (truth and model driven by the same Brownian paths).

- **Extrapolation, where it is representable and unvisited.** In a dedicated experiment
  (training ICs in `[−0.5, 0.5]²`, drift bound raised so the true drift outside is
  representable), MPINSDE cuts the baseline's out-of-support error by 58% on every seed and
  its first-step error by 84%. It is level with +MIC alone, so the combination carries MIC's
  gain. Under the preregistered effect-size gate the first-step contrast passes
  (`d_z = 1.12`) and the full-rollout contrast narrowly misses (`d_z = 0.91`).
- **Where MIC alone fails, the residual matters.** On leading windows over out-of-support
  samples, +MIC falls below the baseline (−6.1% to −1.6%) while MPINSDE gains (8.8% to
  14.5%). Across the `λ_phys` sweep under Euler--Maruyama it is the only variant that never
  loses to the baseline.
- **In support the gain is MIC's.** Diffusion recovery, calibration and invariant-law
  recovery all improve over the baseline (diffusion error 0.20 → 0.013) and pass the gate.
  Swapping the Euler--Maruyama density for the Ozaki density removes the gain, which locates
  it in the interval-wise LNA continuity term.
- **Rare events remain unsolved.** Every treated model underestimates the mean first-passage
  time. The MIC variants escape the well too early (−14% and −15% against −5% for the
  baseline) because their barrier is too low while their noise is right.
- **What a held-out-IC "extrapolation" score actually tests.** On the standard held-out
  exterior region only 2.2% of samples are out of the training support. The state returns to
  the wells within about one observation interval, so that region measures recovery, not
  extrapolation. This is why extrapolation gets its own experiment.

## Installation

Python ≥ 3.10 (developed and locked on 3.12.13). CPU only; nothing here needs a GPU.

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu   # CPU wheel (Linux would otherwise pull CUDA)
pip install -r requirements-lock.txt     # exact versions the numbers were produced with
pip install -e ".[dev]"                  # the package + pytest/ruff/mypy
```

`pyproject.toml` carries the lower bounds; `requirements-lock.txt` pins the versions the
shipped results were produced with (torch 2.13.0, torchsde 0.2.6, torchdiffeq 0.2.5,
numpy 2.5.1, scipy 1.18.0, POT 0.9.7, matplotlib 3.11.1).

## Quickstart: the smoke test (about 25 s on a laptop CPU)

```bash
pytest tests/test_smoke_pipeline.py -q
```

It rebuilds every shipped run's configuration from `configs/extrapolation.py` and checks the
hash in the run directory's name, then trains NeuralSDE and MPINSDE for 6 epochs on a short
horizon into a temporary directory and writes the shard JSON the tables are built from. The
same training step by hand:

```bash
python scripts/run_extrapolation.py --epochs 6 --seeds 0 --cells NeuralSDE MPINeuralSDE --t1 2 \
    --n-ics 4 --n-paths 4 --weighting pinned_phys --lambda-phys 0.01 \
    --runs-root /tmp/smoke/runs --ledger /tmp/smoke/LEDGER.md --out /tmp/smoke/shard.json
```

The full suite (`pytest tests`, 507 tests, about 5 min) includes two correctness gates (exact
Ornstein--Uhlenbeck statistics; `g = 0` recovers the ODE stack), SymPy checks of every
testbed's derivations, numerical checks of the appendix theorems, and the self-checks
embedded in the package modules.

## Reproducing the paper

One command regenerates every table, macro file and figure from `results/`, checks each
against the committed file byte-for-byte (modulo the provenance stamp), and builds the PDF.
Tables, macros and the figure provenance JSON are gated; the figure PDFs themselves are only
reported, since their vector paths move at the last digit across CPUs (see Determinism).
About 4 min on a laptop CPU; on a fresh clone it first bootstraps `.venv`.

```bash
bash reproduce.sh
```

`reproduce.sh` is also the artefact-by-artefact record: each `scripts/build_*.py` and
`scripts/fig_*.py` invocation in it names the `results/` inputs it reads and the
`paper/generated/` or `paper/figures/` file it writes. The PDF alone:

```bash
cd paper && SOURCE_DATE_EPOCH=0 latexmk -pdf main.tex     # -> paper/main.pdf, by-products in paper/build/
```

The same in a container, with TeX Live included so the PDF is built too:

```bash
docker build -t mpinsde .
docker run --rm -v "$PWD/paper:/app/paper" mpinsde       # runs reproduce.sh; regenerated paper/ lands on the host
```

`.github/workflows/ci.yml` runs ruff, mypy, the smoke test and a tables-only `reproduce.sh` on
every push.

## Repository layout

```
configs/extrapolation.py   the paper's configuration: the four variants and build_cfg (nothing is hardcoded in the runner)
configs/exp1_sanity.py     registered Experiment-1 config (programme, not the paper)
src/mpinde/
  core/        config (frozen, hashed), nets, seeding (named entropy streams), IC samplers, λ weighting, ledger
  sde/         model, torchsde wrappers, Brownian common random numbers, train loop, losses/ (data, physics, continuity)
  ode/         the σ → 0 deterministic stack (Gate-2 fixture; not trained by the paper)
  systems/     sde/ (double_well_2d = the paper's testbed; ou, chemical_langevin, ... = gates and programme), ode/
  metrics/     deterministic (the primary axis), distributional / calibration / rare_events / thermo (six-axis re-evaluation)
  experiments/ evaluation (regions), power (paired tests, Holm), grid / exp1-3 / costing (registered programme)
scripts/       verb taxonomy
  run_extrapolation.py     trains one (variant, seed, λ) shard and scores the regions   <- the paper's driver
  run_queue.sh             drains a job file of shards (how the sweep was run)
  eval_*.py, probe_*.py    checkpoint-only derived artefacts -> results/derived/
  build_*.py               paper tables and macros -> paper/generated/; build_jobs.py the retrain job file
  fig_*.py                 paper figures -> paper/figures/
  sweep_report.py          the paired statistics (gaps, floors, Holm) -> stdout
  shipped.py               shared loader for the shipped checkpoints
  run_exp1/2/3.py, build_tables.py, probe_throughput.py   registered programme (not used by the paper)
results/     IMMUTABLE: what the paper reads (see below); about 337 MB, 2327 tracked files
runs/        raw outputs of new runs (gitignored)
paper/       LaTeX source: hand-written prose (main.tex, appendix.tex, sections/); every number-bearing
             .tex file is generated into paper/generated/; latexmk by-products go to paper/build/
tests/       25 modules; tests/test_smoke_pipeline.py is the reviewer smoke test
```

### What `results/` contains

A curated, byte-for-byte copy of the run outputs the paper reads. Nothing is edited and
nothing else is added.

- `results/extrap/` holds the 280 run directories, named
  `extrap.<variant>[.suffixes]-<sha256(config)[:12]>-<seed>`, each with `config.json`,
  `meta.json`, `metrics.json`, `best.pt`, `grad_snr.json` and `g_norm_trajectory.json`. The
  per-epoch `history.json` is tracked for 240 of them; the 40 Ozaki runs' curves are not.
  Variant and seed are in the name; `λ_phys` and the system are in `config.json`. The paper's
  run inventory counts the 250 runs trained for the full 3000 epochs.
- `results/arms/<tag>/<variant, '+' -> '_'>.s<seed>.json` are the 280 sweep shards across 19
  arm tags: the `λ_phys` sweep (`conv3000` = 1.0, `lam0.01`, `lam0.1`, `lam10`, `lam10r2`),
  the fixed-dataset arms (`fixed8`, `fixed32`), residual v2 (`resid2*`), the small-box
  extrapolation experiment (`extrapS`, `extrapSlam1r2`, `extrapScolloc*`) and the
  consistent-likelihood Ozaki arms (`ozaki*`). `ozaki3000/` also carries `ledgers/`, 40
  per-run Markdown ledgers read by nothing. The two λ-independent variants (NeuralSDE,
  +MIC) are trained once and reused across arms by `(variant, seed)` via `--reuse`. Seed
  counts: `conv3000` 4 variants × seeds 0–4; `lam0.01` MPINSDE and +phys seeds 0–9 with
  NeuralSDE and +MIC seeds 5–9 (0–4 reused); `lam0.1` the two physics variants at n = 10;
  `lam10` + `lam10r2` MPINSDE n = 10 and +phys n = 5.
- `results/derived/` holds the eval-only artefacts computed from the checkpoints:
  `transient_<tag>.json` (leading windows), `gnorm_lam0.01.json` (diffusion recovery),
  `support_occupancy.json`, `drift_recovery.json`, `diag_residual.json`,
  `extrap_shells_*.json` and `extrap_decompose_*.json` (per-shell scores and their
  decomposition), `ozaki_sigma_recovery.json`, `mfpt_signed.json`, and
  `six_axis/<variant>.lam<λ>.s<seed>.json` (52 files, one six-axis evaluation per shipped
  checkpoint at λ = 0.01). Five further entries (`six_axis_ozaki/`,
  `drift_recovery_{box0.5,box2_phase1,fixed}.json`, `extrap_shells_box1.json`) are read by
  nothing and kept only because `results/` is immutable; `drift_recovery.json`,
  `diag_residual.json` and `transient_conv3000.json` are written by `retrain.sh` but feed no
  table.

## Retraining the study

One command retrains every run behind `results/` into the gitignored `runs/` and re-derives
the evaluation artefacts from the fresh checkpoints. Resumable: a shard whose JSON exists is
skipped.

```bash
bash retrain.sh          # about 3-5 days at SLOTS=7; the cheap path is reproduce.sh
```

The job list is generated by `scripts/build_jobs.py` from the `argv` recorded in every
shipped run's `meta.json` and checked to cover exactly the shard JSONs in `results/arms/`,
280 jobs in all. To retrain a subset, hand `run_queue.sh` your own job file:

```bash
cat > jobs.txt <<'JOBS'
conv3000 NeuralSDE 0 -
conv3000 MPINeuralSDE 0 -
lam0.01 MPINeuralSDE 0 0.01
JOBS
JOBS=jobs.txt SLOTS=7 EPOCHS=3000 bash scripts/run_queue.sh    # job line: <tag> <variant> <seed> <lambda_phys|-> [extra run_extrapolation.py args]
python scripts/sweep_report.py --arm 0.01=runs/lam0.01 --arm 1.0=runs/conv3000 --reuse runs/conv3000
```

`-` means the default `λ_phys = 1.0`. Each shard is one process (`OMP_NUM_THREADS=2`). A
3000-epoch run takes 30 min (NeuralSDE) to 111 min (MPINSDE) on one CPU node. The code stores
the variants under the labels `NeuralSDE`, `NeuralSDE+phys`, `NeuralSDE+MIC` and
`MPINeuralSDE`.

## Determinism

- `--seeds S` seeds `random`, NumPy and torch, and every random object is drawn from a
  named entropy stream `sha256(f"{seed}:{stream}")`. Training Brownian paths, validation ICs,
  MIC IC batches and evaluation noise are separate streams, and `RunConfig` refuses equal
  train and eval streams, so a model is never scored on the noise it trained on.
- Held-out ICs are identical for every variant and seed (a fixed split seed, not the run
  seed), and at one seed the four variants share the training streams and differ only in
  the objective. Comparisons are therefore paired by seed.
- Every `torchsde` integration passes a seeded Brownian motion explicitly; `torch.manual_seed`
  alone does not reach it.
- **Not bitwise reproducible across machines.** The procedure and the noise realisation are
  fixed by the seed, but floating-point reduction order depends on the BLAS build, the
  thread count and the CPU. The shipped runs were produced on a remote Linux CPU host from a
  non-git copy of the tree, so each `meta.json` records `git.sha = "unavailable"`. A rerun
  on the same stack reproduces the shipped numbers; different hardware reproduces the
  paper's conclusions, not bit-identical floats.
- The test suite pins its own RNG with `MPINDE_TEST_SEED` (default 0) and fails if a
  filtered default selection is ever reintroduced.

## Known limitations

- **One testbed, exact prior.** Only the double well was run at paper grade, with the exact
  drift as the physics prior. Other testbeds and external baselines (latent SDEs, SDE-GANs,
  signature-kernel scoring) are implemented or declared in the registered programme but are
  not part of the study.
- **Seeds and arms.** Later `λ_phys` settings have n = 5 for some variants; unequal arms are
  tested on the seed intersection, and the paper's Holm family of 27 hypotheses reports
  resolution only (an n = 5 contrast cannot fall below adjusted p = 0.56).
- **The drift bound saturates** outside the extrapolation experiment (`L = 20` against a
  true drift of 120 to 8160 on the exterior region), which is why extrapolation is measured
  in its own experiment with `L = 200`.
- **Rare events.** Every treated variant is worse on mean first-passage time; whether a
  gradient drift head `f_θ = −∇U_θ` with constant scalar diffusion fixes the barrier height
  is untested.
- **Fixed datasets cannot run MIC** as shipped, since the curriculum needs fresh
  trajectories from chosen ICs.

## License

Creative Commons Attribution 4.0 International (CC BY 4.0), see [LICENSE](LICENSE). Anonymised
for review; `CITATION.cff` will carry the authors in
the camera-ready version.
