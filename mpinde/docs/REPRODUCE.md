# Reproducing every figure and table

All commands run from the repository root with the environment from the README installed. Every
artefact is built from `results/` (immutable copy of the raw outputs); nothing retrains. The
LaTeX build then consumes the generated files. Runtimes are wall-clock on a laptop CPU
(Apple M-series, 2026); "s" = seconds.

## Artefact → command

| Paper artefact | Included at | Command | Reads | Writes | Time |
|---|---|---|---|---|---|
| Table 1 (`tab:sweep`, held-out MSE per stratum × λ, gaps, floors, verdicts, p, Holm) | `paper/sections/experiments.tex:43` | `python scripts/build_workshop_table.py --arm 0.01=results/lam0.01 --arm 0.1=results/lam0.1 --arm 1.0=results/conv3000 --arm 10=results/lam10 --reuse results/conv3000 --runs-root results --out paper` | `results/{lam0.01,lam0.1,conv3000,lam10}/*.json`, `results/extrap.*/{config,history,metrics}.json`, `results/transient_*.json`, `results/gnorm_lam0.01.json`, `results/support_occupancy.json` | `paper/table1.tex` | 3 s |
| Table 2 (`tab:perseed`, per-seed exterior MSE, mean±sd) | `paper/appendix.tex:61` | same command | same | `paper/table2.tex` | — |
| Table 3 (`tab:transient`, leading-window re-scoring at λ = 0.01) | `paper/sections/experiments.tex:75` | same command | `results/transient_lam0.01.json` | `paper/transient_table.tex` | — |
| Table (`tab:transient-registered`, same at λ = 1.0) | `paper/appendix.tex:62` | same command | `results/transient_conv3000.json` | `paper/transient_table_registered.tex` | — |
| Table (`tab:gnorm`, diffusion recovery, paired) | `paper/sections/experiments.tex:125` | same command | `results/gnorm_lam0.01.json` | `paper/gnorm_table.tex` | — |
| All numeric macros in the prose (`\IntHolm`, `\TransientShortInt`, `\Gnorm*`, `\ExtOccupancyPct`, …) | `paper/main.tex` | same command | as above | `paper/numbers.tex` | — |
| Table 4 (`tab:robustness`, wins over the baseline on 12 measures) and its macros (`\Robust*`) | `paper/appendix.tex`, `paper/main.tex` | `python scripts/build_robustness_table.py --runs-root results --out paper/robustness_table.tex` | `results/{lam0.01,conv3000}/*.json`, `results/transient_lam0.01.json`, `results/gnorm_lam0.01.json` | `paper/robustness_table.tex`, `paper/robustness_macros.tex` | 1 s |
| Figure 1 (testbed, strata, one extrapolation from an exterior IC) | `paper/sections/experiments.tex:129` | `python scripts/fig_workshop_setup.py --mpinsde results/extrap.MPINeuralSDE-4033bdca050c-0 --baseline results/extrap.NeuralSDE-4307d3bcd30c-0 --out paper/figures/fig_setup.pdf` | the two run dirs (`config.json` + `best.pt`) | `paper/figures/fig_setup.pdf` + `.json` provenance | 8 s |
| Figure 2 (held-out MSE per stratum vs λ) | `paper/sections/experiments.tex:158` | `python scripts/fig_workshop_sweep.py --arm 0.01=results/lam0.01 --arm 0.1=results/lam0.1 --arm 1.0=results/conv3000 --arm 10=results/lam10 --reuse results/conv3000 --out paper/figures/fig_sweep.pdf` | shard JSON | `paper/figures/fig_sweep.pdf` | 2 s |
| Figure `fig:extrap-mech` (drift-only descent + error-over-time, extrapolation arm) | `paper/sections/results.tex` | `python scripts/fig_extrap_mech.py --base results/extrap.NeuralSDE.box0.5.L200-96b944cd08ee-0 --phys results/extrap.NeuralSDE+phys.box0.5.L200-0c041418b0ad-0 --mic results/extrap.NeuralSDE+MIC.box0.5.L200-e6f5002b61aa-0 --mpinsde results/extrap.MPINeuralSDE.box0.5.L200-5572e01183e7-0 --out paper/figures/fig_extrap_mech.pdf` (panel (b)'s t=0.1 value reproduces the eval's seed-0 `mse_step1` exactly) | the four seed-0 run dirs | `paper/figures/fig_extrap_mech.pdf` + `.json` provenance | 3 min |
| Figure `fig:drift-extrap` (learned drift fields, extrapolation arm, appendix) | `paper/appendix.tex` | `python scripts/fig_drift_field.py --base results/extrap.NeuralSDE.box0.5.L200-96b944cd08ee-0 --phys results/extrap.NeuralSDE+phys.box0.5.L200-0c041418b0ad-0 --mic results/extrap.NeuralSDE+MIC.box0.5.L200-e6f5002b61aa-0 --mpinsde results/extrap.MPINeuralSDE.box0.5.L200-5572e01183e7-0 --lim 1.5 --train-box 0.5 --out paper/figures/fig_drift_extrap.pdf` | the four seed-0 run dirs (`config.json` + `best.pt`) | `paper/figures/fig_drift_extrap.pdf` | 5 s |
| Extrapolation-gain decomposition (drift-only ODE, pre/post box-entry, ensemble mean) | `sections/results.tex`, `appendix.tex` | `python scripts/eval_extrap_decompose.py --runs-root results --filter box0.5.L200 --shells 0.25 0.5 0.75 1.0 1.5 --out results/extrap_decompose_box0.5.json` (validates: its `mse_oos` reproduces `extrap_shells_box0.5.json` exactly) | the 20 `*.box0.5.L200` run dirs | `results/extrap_decompose_box0.5.json` | 12 min |
| `\Dec*` macros from the decomposition | `sections/results.tex`, `appendix.tex` | `python scripts/build_decompose_macros.py --in results/extrap_decompose_box0.5.json --shell '(0.75,1]' --lam 0.01 --shells-json results/extrap_shells_box0.5.json --out paper/decompose_macros.tex` | `results/extrap_decompose_box0.5.json` | `paper/decompose_macros.tex` | 1 s |
| `\DecFar*` macros (non-representable shell) | `sections/results.tex` | `python scripts/build_decompose_macros.py --in results/extrap_decompose_box0.5.json --shell '(1,1.5]' --lam 0.01 --prefix DecFar --out paper/decompose_far_macros.tex` | decomposition JSON | `paper/decompose_far_macros.tex` | 1 s |
| Ozaki-arm diffusion recovery + `\OzSig*` macros | `sections/results.tex`, `appendix.tex` | grid re-score of `g_phi` on the Ozaki checkpoints (forward passes; see `results/ozaki_sigma_recovery.json` provenance) then `python scripts/build_ozaki_sigma_macros.py --in results/ozaki_sigma_recovery.json --out paper/ozaki_sigma_macros.tex` | Ozaki run dirs | `results/ozaki_sigma_recovery.json`, `paper/ozaki_sigma_macros.tex` | 2 min |
| Signed MFPT errors + `\MfptSigned*`/`\MfptTooFast*` macros | `sections/results.tex` | `python scripts/build_mfpt_signed_macros.py --in-dir results/six_axis --json-out results/mfpt_signed.json --out paper/mfpt_signed_macros.tex` | `results/six_axis/*.json` | `results/mfpt_signed.json`, `paper/mfpt_signed_macros.tex` | 1 s |
| Run inventory (`tab:inventory`) | `paper/appendix.tex` | `python scripts/build_run_inventory.py --runs-root results --out paper/run_inventory.tex` | run directories | `paper/run_inventory.tex` | 1 s |
| Table `tab:pairwise-compact` (main body) and Table `tab:pairwise` (appendix): MPINSDE vs each cell, paired, + `\Pw*` macros | `paper/sections/results.tex`, `paper/appendix.tex` | `python scripts/pairwise_report.py --arm 0.01=results/lam0.01 --arm 1.0=results/conv3000 --arm 0.1=results/lam0.1 --arm 10=results/lam10 --reuse results/conv3000 --out paper/pairwise_table.tex --compact-out paper/pairwise_compact.tex` | shard JSON | `paper/pairwise_table.tex`, `pairwise_compact.tex`, `pairwise_table_macros.tex` | 1 s |
| Table `tab:sixaxis` (six-axis re-evaluation at λ = 0.01) and its `\Six*` macros | `paper/sections/results.tex`, `paper/main.tex` | `python scripts/build_six_axis_table.py --in-dir results/six_axis --lam 0.01 --out paper/six_axis_table.tex` | `results/six_axis/*.json` (52 files) | `paper/six_axis_table.tex`, `paper/six_axis_table_macros.tex` (incl. the exploratory MPINSDE-vs-+MIC and per-axis interaction macros `\Six*HtoH*`, `\Six*Closure*`) | 2 s |
| Table `tab:sixaxis-registered` (same at λ = 1.0) and its `\SixReg*` macros | `paper/appendix.tex` | `python scripts/build_six_axis_table.py --in-dir results/six_axis --lam 1.0 --out paper/six_axis_table_registered.tex --label tab:sixaxis-registered --macro-prefix SixReg` | same | `paper/six_axis_table_registered.tex`, `..._macros.tex` | 2 s |
| Table `tab:drift` + `\Drift*`/`\Barrier*`/`\EmBias*` macros | `paper/sections/results.tex` | `python scripts/build_drift_table.py --in results/drift_recovery.json --out paper/drift_table.tex --exclude .box --exclude .resid2 --exclude .fixed --exclude .ozaki --exclude .colloc --exclude .K50` (the main-sweep cells only) | `results/drift_recovery.json` | `paper/drift_table.tex`, `drift_table_macros.tex` | 1 s |
| Residual-v2 table `tab:resid2` + `\Rtwo*` macros | appendix | `python scripts/build_resid2_table.py --arm Fresh=results/resid2:results/lam0.01:results/conv3000 --arm FreshLamOne=results/resid2lam1:results/conv3000:results/lam0.01 --arm FixedEight=results/resid2fixed8:results/fixed8 --out paper/resid2_table.tex` |
| Residual diagnostic macros `\Diag*` | `paper/sections/resid2.tex` | `python scripts/diag_residual.py` (→ `results/diag_residual.json`), then `python scripts/build_diag_macros.py --out paper/diag_macros.tex` |
| Small-box arm table `tab:smallbox` + `\Small*` macros | appendix | `python scripts/build_fixed_table.py --arm Small=results/extrapS --arm SmallLamOne=results/extrapSlam1r2:results/extrapS --prefix Small --label tab:smallbox --caption '...' --out paper/smallbox_table.tex` |
| Per-shell extrapolation tables `tab:shells-*` + `\Shell*` macros | appendix / `sections/extrapolation.tex` | `python scripts/eval_extrap_shells.py --runs-root results --filter box0.5 --shells 0.25 0.5 0.75 1.0 1.5 --out results/extrap_shells_box0.5.json`; `python scripts/build_extrap_shell_table.py --in results/extrap_shells_box0.5.json --lam {0.01,1.0} --metric {mse_oos,mse_step1,drift_err} --prefix Shell{A,B}{Oos,Step,Drift} --out paper/shell_<metric>_<A|B>.tex` (the A `mse_oos` table adds `--label tab:shells-A-Oos --variant Colloc=results/extrap_shells_colloc.json` for the collocation contrast quoted in `sections/results.tex`) (and the shipped models: `--filter ''`, shells `0.5 1.0 1.25 1.5 2.0`, prefix `ShellOne*`) |
| Drift recovery macros for the later arms | text | `python scripts/eval_drift_recovery.py --runs-root results --out results/drift_recovery.json` then `build_drift_table.py` with `--filter/--exclude/--prefix` per arm (see the `paper/drift_*_macros.tex` headers) |
| Consistent-likelihood table `tab:ozaki` + `\OzK*` macros | appendix / `sections/results.tex` | `python scripts/build_fixed_table.py --arm OzT=results/ozaki3000 --prefix OzT --label tab:ozaki --caption PLACEHOLDER --out paper/ozaki_table.tex` (then `scripts/make_short_tables.py` supplies the caption in `ozaki_table_short.tex`) |
| λ = 10 / collocation macros used in the text | `sections/results.tex`, `sections/extrapolation.tex` | four-arm generators above (λ = 10 now n = 10); `build_extrap_shell_table.py --variant Colloc=results/extrap_shells_colloc.json` |
| The statistics printed in the text (same numbers as Table 1, human-readable) | — | `python scripts/sweep_report.py --arm 0.01=results/lam0.01 --arm 0.1=results/lam0.1 --arm 1.0=results/conv3000 --arm 10=results/lam10 --reuse results/conv3000` | shard JSON | stdout | 1 s |
| The PDF | — | `cd paper && SOURCE_DATE_EPOCH=0 latexmk -pdf main.tex` (pdfTeX; `neurips_2026.sty` is in `paper/`) | the above | `paper/main.pdf` | 20 s |

`paper/robustness_paragraph.tex` and `paper/six_axis_results.tex` are hand-written prose that only
consume generated macros (`\Robust*`, `\Six*`); they are the two `.tex` files in `paper/` that are
not generated, and `six_axis_results.tex` states the macro values it was written to. Re-running the generators reproduces the
committed `.tex` files byte-for-byte except the `% generated <UTC stamp> at git <sha>` provenance
line; the figure PDFs are written without Creator/Producer/CreationDate metadata.

### Derived artefacts (eval-only from checkpoints; already in `results/`)

Re-create them from the shipped checkpoints with (each re-integrates the SDE; CPU):

| Artefact | Command | Time |
|---|---|---|
| `results/transient_lam0.01.json` | `python scripts/eval_transient.py --tag lam0.01 --lam-label 0.01 --reuse-tag conv3000 --runs-root results --out /tmp/transient_lam0.01.json` | ≈ 40 runs × ~10 s |
| `results/transient_conv3000.json` | `python scripts/eval_transient.py --tag conv3000 --lam-label 1.0 --runs-root results --out /tmp/transient_conv3000.json` | ≈ 20 × ~10 s |
| `results/gnorm_lam0.01.json` | `python scripts/gnorm_report.py --tag lam0.01 --reuse-tag conv3000 --runs-root results --out /tmp/gnorm_lam0.01.json` | 10 s |
| `results/six_axis/<cell>.lam<λ>.s<seed>.json` (52 files) | `python scripts/eval_six_axis.py --runs-root results --out-dir /tmp/six_axis --workers 6 --threads 2` | 52 × ~95 s on 2 threads (≈ 2.0 CPU-h; 21 min wall at 6 workers on a 12-core laptop); each file records its `eval_wall_s` |
| `results/drift_recovery.json` (drift error of f_θ vs −∇V, effective barrier, EM bias by region) | `python scripts/eval_drift_recovery.py --runs-root results --out /tmp/drift_recovery.json` | 5 s |
| `results/support_occupancy.json` | `python scripts/probe_support_occupancy.py --config results/extrap.MPINeuralSDE-4033bdca050c-0/config.json --out /tmp/support_occupancy.json` | 30 s |

(Write to `/tmp` and diff against `results/` — do not overwrite the shipped files.)

### The data-limited (fixed-data) regime

`--fixed-data --n-traj N` trains on ONE batch of N trajectories drawn once (ICs uniform over the
box for every cell, one fixed Brownian stream) instead of a fresh batch every epoch; run dirs are
named `extrap.<cell>.fixed<N>-<hash>-<seed>`. Job lines for `run_queue.sh` take the flags as extra
fields, e.g. `fixed8 MPINeuralSDE 0 0.01 --fixed-data --n-traj 8`. The config hash omits
`core.fixed_data` at its default, so every shipped fresh-data run keeps its hash.

## Retraining the runs (the expensive part)

Every shipped run was launched by `scripts/run_queue.sh` as one process per (tag, cell, seed, λ):

```
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python scripts/run_extrapolation.py --epochs 3000 --seeds S \
    --cells CELL [--lambda-phys L] --weighting pinned_phys --n-ics 32 --n-paths 32 \
    --out runs/<tag>/<cell>.s<seed>.json --ledger runs/<tag>/ledgers/<cell>.s<seed>.md
```

The exact `argv` of each shipped run is in its `meta.json`. Job file for the full study
(`JOBS=jobs.txt SLOTS=7 bash scripts/run_queue.sh`):

```
conv3000 <cell> <seed 0–4> -          # 4 cells × 5 seeds, λ_phys = 1.0 (CoreConfig default)
lam0.01  NeuralSDE+phys <0–9> 0.01    # λ-dependent cells at n = 10
lam0.01  MPINeuralSDE   <0–9> 0.01
lam0.01  NeuralSDE      <5–9> -       # λ-independent cells, seeds 5–9 (0–4 reused from conv3000)
lam0.01  NeuralSDE+MIC  <5–9> -
lam0.1   NeuralSDE+phys <0–9> 0.1     # λ = 0.1 arm (physics cells; λ-independent cells reused)
lam0.1   MPINeuralSDE   <0–9> 0.1
lam10    NeuralSDE+phys <0–4> 10      # λ = 10 arm
lam10    MPINeuralSDE   <0–9> 10
lam10r2  {NeuralSDE+phys,MPINeuralSDE} <0–9> 10 --physics-norm floored --physics-mask 0.5   # residual v2 at λ = 10 (+phys seeds 0–4)
fixed8   <cell> <0–4> 0.01 --fixed-data --n-traj 8      # data-limited arms
fixed32  <cell> <0–4> 0.01 --fixed-data --n-traj 32
resid2        {NeuralSDE+phys,MPINeuralSDE} <0–4> 0.01 --physics-norm floored --physics-mask 0.5
resid2lam1    {NeuralSDE+phys,MPINeuralSDE} <0–4> 1.0  --physics-norm floored --physics-mask 0.5
resid2fixed8  {NeuralSDE+phys,MPINeuralSDE} <0–4> 0.01 --physics-norm floored --physics-mask 0.5 --fixed-data --n-traj 8
extrapS       NeuralSDE / NeuralSDE+MIC <0–4> -     --ic-half-width 0.5 --wrapper-limit 200   # extrapolation arm
extrapS       {NeuralSDE+phys,MPINeuralSDE} <0–4> 0.01 --ic-half-width 0.5 --wrapper-limit 200
extrapSlam1r2 {NeuralSDE+phys,MPINeuralSDE} <0–4> 1.0  --physics-norm floored --physics-mask 0.5 --ic-half-width 0.5 --wrapper-limit 200
extrapScolloc {NeuralSDE+phys,MPINeuralSDE} <0–4> 1.0  --physics-norm floored --physics-mask 0.5 --ic-half-width 0.5 --wrapper-limit 200 --physics-colloc-box 1.0
extrapScollocSmall MPINeuralSDE <0–4> 0.01 --ic-half-width 0.5 --wrapper-limit 200 --physics-colloc-box 1.0
ozaki3000      NeuralSDE / NeuralSDE+phys(0.01) / NeuralSDE+MIC / MPINeuralSDE(0.01) <0–9> --data-loss ozaki [MIC cells: --continuity-loss lna_boundary --mic-segments 50]   # the paper's Ozaki arm, 3000 epochs
ozaki          NeuralSDE / NeuralSDE+MIC <0–4> -   --data-loss ozaki --continuity-loss lna_boundary            # EPOCHS=1500 (superseded)
ozakilam1r2    {NeuralSDE+phys,MPINeuralSDE} <0–4> 1.0 --physics-norm floored --physics-mask 0.5 --data-loss ozaki --continuity-loss lna_boundary
ozakiK50       NeuralSDE+MIC <0–4> -  --data-loss ozaki --continuity-loss lna_boundary --mic-segments 50
ozakiK50lam1r2 MPINeuralSDE  <0–4> 1.0 --physics-norm floored --physics-mask 0.5 --data-loss ozaki --continuity-loss lna_boundary --mic-segments 50
# not run to completion for lack of compute (flags exist): --physics-anchor drift_diffusion (FDT coupling),
# --physics-support-bw 0.1 (support-aware residual), Ozaki at other lambdas / on the small box
```

**Cost** (measured on the shipped shards, field `seconds`): medians on the uncontended
`conv3000` run 22 / 63 / 67 / 111 min for NeuralSDE / +phys / +MIC / MPINSDE per 3000-epoch shard
on two threads; the `lam0.01` shards ran contended at 7 slots and took 38 / 105 / 150 / 220 min.
Total for the 52 shipped shards ≈ 95 CPU-hours; ≈ 14 h wall-clock at 7 slots. **Hardware**: a
remote Linux CPU host; its CPU model, core count and library versions were not recorded in the
run metadata (`meta.json` has `git.sha = "unavailable"`). No GPU was used for any reported number
(`--device cuda` exists and is documented in the runner as a *different* noise realisation).

## Determinism: what a seed fixes, and what it does not

- `--seeds S` sets `cfg.core.seed = S`; `mpinde.sde.train` calls
  `seed_everything(seed)` (`src/mpinde/core/seeding.py`) which seeds `random`, NumPy and torch
  and returns a `SeedContext`.
- **Named entropy streams.** Every random object is drawn from
  `entropy_for(seed, stream) = sha256(f"{seed}:{stream}")[:8] mod (2³¹−1)`. Streams are disjoint
  by name: training Brownian paths `train:<epoch>`, validation ICs `val_ic`, validation Brownian
  `val_bm`, MIC IC batches `mic_ic`, evaluation `eval:extrap`. `RunConfig.__post_init__`
  refuses equal train/eval streams, so a model is never scored on the noise it trained on.
- **Held-out ICs are identical for every method and seed**: `split_context("val")` uses the
  fixed `SPLIT_SEEDS["val"] = 20_260_727`, not the run seed, so the strata compare cells on the
  same initial conditions.
- **Common random numbers.** The four cells at one seed share the training IC/Brownian streams
  and differ only in the objective; evaluation drives model and truth with one `BrownianInterval`
  (`eval:extrap`). The paper's comparisons are therefore paired by seed (`build_workshop_table.py`
  intersects seeds before any test).
- To reproduce a specific shipped number: take its `meta.json["argv"]`, run it with `runs/` as
  root, and compare the new shard against `results/<tag>/<cell>.s<seed>.json`.
- **Not bitwise reproducible across machines.** The procedure and the noise realisation are
  fixed by the seed, but floating-point reduction order depends on the BLAS build, the thread
  count (`OMP_NUM_THREADS`) and the CPU; a re-run on different hardware gives the same
  qualitative table with last-digit differences in losses. `--device cuda` is a different
  Monte-Carlo realisation, not a reproduction. The shipped runs' host is undocumented (above), so
  we do not claim bitwise agreement even on the same torch version.
- Tests pin the suite's own RNG with `MPINDE_TEST_SEED` (default 0) and forbid a filtered default
  selection (`tests/test_selfchecks.py`).
