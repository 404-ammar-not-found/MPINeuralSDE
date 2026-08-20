# MISSING — what is not in this repository, and what is still pending

State as of the release branch (2026-08-20). Kept honest by the same rule as the paper: an arm
that did not run is reported as not run, never filled.

## Not in the repository

1. **Raw checkpoints of every run.** `results/` ships the 52 paper-grade run directories (3000
   epochs, `status: ok`, with `best.pt`) that the tables and figures read. Pilot, smoke, 1000-epoch
   and killed/stub run directories (status `running` or `raised`) stay in the private `runs/` and
   are not part of any reported number.
2. **Six-axis evaluation at training scale.** The six axes were run eval-only on the 52
   shipped checkpoints (`results/six_axis/`, 32 ICs × 128 paths, t_long = 30) and are in the
   paper as a confirmatory table; they were not part of the preregistration, the learned
   barrier behind the MFPT finding was not measured directly, and the signature-kernel score
   (`metrics.distributional.signature_kernel_score`) is unimplemented (no PyPI dependency).
3. **External baselines** registered in `docs/overview.md` (SPINODE, latent SDE, SDE-GAN,
   signature-kernel SDE, structured oracle) — unimplemented. The 2×2 ablation cells are the only
   comparison.
4. **Other testbeds at paper grade.** Only the Tier-1 double well is reported; the chemical
   Langevin (Brusselator) pilot has no baselines and no shipped checkpoints.
5. **Run-host provenance.** Shipped `meta.json` files record `git.sha = "unavailable"` and no
   CPU/thread/library fields (the sweep ran from a non-git copy on a remote Linux host). The
   code at release is the code that ran, up to the uncommitted edits recorded in
   `dirty: true`; the `argv` of every run is recorded.
6. **The job file and deadline** that drove `scripts/run_queue.sh` (the reason λ = 0.1 has 2/10
   shards and λ = 10 has 0/10). The queue's refusal rule is in the script; the file itself was
   never committed. REPRODUCE.md lists the equivalent job lines.
7. **Internal working notes** (findings log, decisions log, results ledger, handoff notes,
   pre-registration appendix) — these were the authors' lab notebook and are not anonymisable
   without rewriting; the published statements of the design are `docs/preregistration.md` and
   `docs/design-decisions.md`.

## Incomplete arms (by design, reported as such in Table 1's caption)

| Arm | Shards on disk | Status |
|---|---|---|
| λ_phys = 1.0 (`results/conv3000/`) | 20 (4 cells × seeds 0–4) | complete, n = 5 |
| λ_phys = 0.01 (`results/lam0.01/` + reuse) | 30 (+ 10 reused) | complete, n = 10 |
| λ_phys = 0.1 (`results/lam0.1/`) | 2 (+phys seeds 0–1) | **incomplete**; rendered INCOMPLETE, no row |
| λ_phys = 10 (`results/lam10/`) | 0 | **not run**; rendered NOT RUN |

## Pending for the submission (not code)

- `\todo{cite: the deterministic MPINeuralODE predecessor}` in `paper/sections/intro.tex` needs a
  bib entry (`paper/refs.bib` also carries one `PLACEHOLDER` entry to verify).
- `\todo{anon repo link}` in `paper/appendix.tex` — insert the anonymous URL of this repository.
- Page budget: the main body exceeds the 4-page cap; the cut is an editorial decision.
- Optional: measure the learned barrier height / effective potential of each cell to test the
  Kramers reading of the MFPT finding (eval-only from checkpoints).

## Known defects / rough edges in the code (not blocking)

- Four scripts carry near-duplicate shard-loading helpers (`sweep_report.load`,
  `build_robustness_table.load`, `eval_transient.load_runs`, `gnorm_report.collect`); `build_workshop_table.py` and
  `fig_workshop_sweep.py` import `sweep_report.py` by file path and must stay beside it.
- `run_extrapolation.py` records stage `"smoke"` in `meta.json` for every run, including the
  3000-epoch paper runs (the ledger stage label was never promoted).
- `results/` is ≈ 64 MB in git (history.json dominates); it is within reason for a supplementary
  but would be better hosted as a release asset if the repository grows.
