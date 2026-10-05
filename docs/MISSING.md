# MISSING — what is not in this repository, and what is still pending

State as of the release branch (2026-08-21). Kept honest by the same rule as the paper: an arm
that did not run is reported as not run, never filled.

## Not in the repository

1. **Raw checkpoints of every run.** `results/` ships every paper-grade run directory (3000
   epochs, `status: ok`, with `best.pt`) that the tables and figures read: the four λ arms,
   the fixed-data arms, the residual-v2 arms and the extrapolation (small-box) arms. Pilot, smoke, 1000-epoch
   and killed/stub run directories (status `running` or `raised`) stay in the private `runs/` and
   are not part of any reported number.
2. **Six-axis evaluation at training scale.** The six axes were run eval-only on the 52
   shipped checkpoints (`results/derived/six_axis/`, 32 ICs × 128 paths, t_long = 30) and are in the
   paper as a confirmatory table; they were not part of the preregistration, the learned
   barrier behind the MFPT finding was not measured directly, and the signature-kernel score
   is not implemented (design decision D2: sigkernel has no PyPI release).
3. **External baselines** registered in `docs/overview.md` (SPINODE, latent SDE, SDE-GAN,
   signature-kernel SDE, structured oracle) are unimplemented. The 2×2 ablation cells are the only
   comparison.
4. **Other testbeds at paper grade.** Only the Tier-1 double well is reported; the chemical
   Langevin (Brusselator) pilot has no baselines and no shipped checkpoints.
5. **Run-host provenance.** Shipped `meta.json` files record `git.sha = "unavailable"` and no
   CPU/thread/library fields (the sweep ran from a non-git copy on a remote Linux host). The
   code at release is the code that ran, up to the uncommitted edits recorded in
   `dirty: true`; the `argv` of every run is recorded.
6. **The job files** that drove `scripts/run_queue.sh` on the remote host were not committed;
   `scripts/build_jobs.py` regenerates the full 280-line file exactly, from the `argv`
   recorded in every shipped run's `meta.json` (`bash retrain.sh` runs it end to end), and
   REPRODUCE.md lists the equivalent job lines for every arm.
7. **Internal working notes** (findings log, decisions log, results ledger,
   pre-registration appendix), which were the authors' lab notebook and are not anonymisable
   without rewriting; the published statements of the design are `docs/preregistration.md` and
   `docs/design-decisions.md`.

## Arms (all complete; reported in the paper)

| Arm | Shards on disk | Status |
|---|---|---|
| λ_phys = 1.0 (`results/arms/conv3000/`) | 20 (4 cells × seeds 0–4) | complete, n = 5 (preregistered) |
| λ_phys = 0.01 (`results/arms/lam0.01/` + reuse) | 30 (+ 10 reused) | complete, n = 10 |
| λ_phys = 0.1 (`results/arms/lam0.1/`) | 20 | complete, n = 10 (physics cells); λ-independent cells reused |
| λ_phys = 10 (`results/arms/lam10/`, `lam10r2/`) | 15 + 15 | complete, n = 10 for MPINSDE (v1 and residual v2), n = 5 for +phys |
| fixed data N = 8 / 32 (`results/arms/fixed8/`, `results/arms/fixed32/`) | 20 + 20 | complete, n = 5 |
| residual v2 (`results/arms/resid2/`, `resid2lam1/`, `resid2fixed8/`) | 10 + 10 + 10 | complete, n = 5 |
| extrapolation, small box (`results/arms/extrapS/`, `extrapSlam1r2/`) | 20 + 10 | complete, n = 5 |
| extrapolation, collocation box (`results/arms/extrapScolloc*/`) | 5 + 5 (MPINSDE at λ = 1 v2 and λ = 0.01) | complete, n = 5 |
| consistent-likelihood (Ozaki) arm (`results/arms/ozaki/`, `ozakilam1r2/`, `ozakiK50/`, `ozakiK50lam1r2/`) | 10 + 10 + 5 + 5 | complete, n = 5, **1500 epochs** (MIC cells with the segment-boundary LNA at K = 4 and K = 50) |
| Ozaki at λ = 0.01 / λ = 10, Ozaki small-box and collocation, FDT coupling, support-aware residual | — | not run to completion for lack of compute (flags exist; see REPRODUCE.md) |

## Pending for the submission (not code)

- The `% TODO before submission` comment in `paper/appendix.tex` (reproducibility section) — create the anonymous mirror (anonymous.4open.science) from the orphan branch and insert its URL; `docs/preregistration.md` carries the dated registration record the paper's "registered in advance" claims point to.
- Page budget: the main body fits the 4-page short-paper limit (checked with `pdftotext`).
- Six-axis evaluation was run on the 52 checkpoints of the λ = 0.01 / 1 arms only; the later
  arms carry the held-out strata, drift recovery and (extrapolation) per-shell scores.

## Known defects / rough edges in the code (not blocking)

- Three scripts carry near-duplicate shard-loading helpers (`sweep_report.load`,
  `eval_transient.load_runs`, `eval_gnorm.collect`); `build_workshop_table.py`
  imports `sweep_report.py` by file path and must stay beside it.
- Five entries under `results/derived/` are read by no builder, script, test or doc and are kept
  only because `results/` is immutable: `six_axis_ozaki/`, `drift_recovery_box0.5.json`,
  `drift_recovery_box2_phase1.json`, `drift_recovery_fixed.json`, `extrap_shells_box1.json`.
- `run_extrapolation.py` records stage `"smoke"` in `meta.json` for every run, including the
  3000-epoch paper runs (the ledger stage label was never promoted).
- `results/` is ≈ 336 MB in git (history.json dominates); it is within reason for a supplementary
  but would be better hosted as a release asset if the repository grows.
