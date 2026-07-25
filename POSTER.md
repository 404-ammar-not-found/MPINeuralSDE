# Producing the ICML workshop poster

Every command needed to go from a fresh clone to a full set of poster-ready
numbers and figures, in the order you'd run them. All commands are run **from the
repo root** and all flags are verified against the scripts' argparse.

**The story the poster tells** (lead with this): give a Neural SDE the MPINODE
inductive bias (physics residual + multiple-IC shooting) and it (a) recovers the
true noise level better than drift-only methods, and (b) beats external
stochastic baselines on the conservation + long-horizon axes. The *headline* is
the **σ-recovery split**, not an OOS-MSE ranking (the ranking is budget-fragile —
own that in an honesty panel).

---

## 0 · Install (once)

```bash
git clone https://github.com/LakeYang0818/MPINeuralODE.git && cd MPINeuralODE
pip install -e ".[dev,plotting]"        # installs all 3 packages + matplotlib/seaborn/scipy
```

## 1 · Instant preview — see the whole figure set with NO training (~15–30 s)

Do this first to see what the poster figures look like and to check your
matplotlib renders. It fabricates a schema-conformant fake suite and renders all
six figures:

```bash
python experiments/lotka_volterra/plot_experiment_figures.py --synthetic runs/sde_suite_synthetic
# → plots/sde/synthetic/fig_sde_{headline,sigma_recovery,fanchart,loss_ablation,solver_noise,hamiltonian}.{pdf,png} + captions.md
```

## 2 · The numbers (tables + the verdict callout)

```bash
# (a) Deterministic 3-axis headline table — the MOTIVATION panel (5 methods)
python deterministic/scripts/run_benchmark.py --logs-dir runs/v1
#     → runs/v1/metrics.json   {method: in_mse, oos_mse, long_mse, ham_drift}

# (b) Stochastic 4-method table + σ-recovery — the HEADLINE panel source
python stochastic/scripts/run_benchmark.py --logs-dir runs/sde_v1
#     → runs/sde_v1/sde_metrics.json   {method: oos_mse, long_mse, ham_drift, sigma_rel, sigma_mae, path_std}

# (c) "Beats OTHER stochastic methods" — comparison table + per-axis winner + verdict (stdout + json)
python stochastic/scripts/run_baseline_comparison.py --epochs 400 --members 5 --logs-dir runs/cmp
#     → runs/cmp/baseline_comparison.json ; prints "MPINODE-SDE wins N/3 home-turf axes"

# (d) "Does the deterministic ordering survive noise?" — the HONESTY panel + pull-quote verdict
python experiments/lotka_volterra/run_det_vs_stoch_mirror.py --mode reframed --logs-dir runs/mirror_reframed
#     → runs/mirror_reframed/mirror_metrics.json (per-seed + mean±std + verdict text)
```

Speed knobs: add `--device cuda` (or `auto`) everywhere; on CPU, subset with
`--methods NN MPINODE`. There is **no `--epochs` flag** on (a)/(b) — epoch count
is baked into `Config.n_epochs` (3000/method); only `--methods` shortens them.

## 3 · The figures (train the suite, then render)

The six poster figures all come from **one** suite directory. Render is a
separate, fast, CPU-only step you can re-run freely.

```bash
# Preview the grid + wall-time estimate, write nothing:
python experiments/lotka_volterra/run_full_experiment_grid.py --budget full --dry-run

# Train the full paper suite (96 runs, 3 seeds, all four axes), auto device:
python experiments/lotka_volterra/run_full_experiment_grid.py --budget full --logs-dir runs/sde_suite_full
#   resumable (--skip-existing default on); add --full-logging --ckpt-every 25 for the exhaustive artefact tree

# Render the poster figure set (PDF + 300 dpi PNG, 2-col & 1-col):
python experiments/lotka_volterra/plot_experiment_figures.py runs/sde_suite_full
#   → plots/sde/full/fig_sde_*.{pdf,png} + captions.md   (use the vector PDFs for print)

# The numbers beside the panels (mean ± std over seeds), same loader as the figures:
python experiments/lotka_volterra/poster_tables.py runs/sde_suite_full --out tables.md
```

**`--budget poster`** is the fixed-budget variant: the same 96-run extent and 3
seeds at 250 SDE / 400 torch epochs, sized so the slowest run finishes in a
bounded window. Use it when wall-clock is the constraint and report the epoch
budget alongside the numbers — these are result-at-budget, not converged.

**Parallelism.** The driver is a sequential loop; `--shard I --num-shards N`
runs `grid[I::N]` so N processes cover the grid at once and wall-clock becomes
the *slowest run* rather than the sum. Shards race only on the root
`manifest.json`/`aggregate.json`, so finish with one unsharded
`--skip-existing` pass to rebuild them (every run skips; takes seconds).
Size N to the machine's **real** core budget — inside a container check
`/sys/fs/cgroup/cpu.max`, because `nproc` reports host cores and will happily
lead you to oversubscribe by 9x, at which point nothing completes.

**Cheaper alternative** (laptop, ~45 min, 15 runs, 1 seed) if you don't need the
full grid — swap the suite command for:

```bash
python experiments/lotka_volterra/run_full_experiment_grid.py --budget reduced --plot --logs-dir runs/sde_suite_reduced
#   --plot renders figures automatically at the end → plots/sde/reduced/
```

Render just the two money figures from a finished suite:

```bash
python experiments/lotka_volterra/plot_experiment_figures.py runs/sde_suite_full --figs sigma solver --formats pdf
```

### Pick the observation dt deliberately — it changes what panel 4 *means*

The verified EM σ bias is `+250/+52/+8/+1 %` at obs Δt `0.2/0.1/0.05/0.025`.
The leakage identity is

```
E[ĝ² | z] = g_true(z)² + (δf)²·Δt + C(z)·Δt + o(Δt)
```

so shrinking obs Δt collapses the **floor every method shares** while leaving
the `δf²` drift-error term — the thing that actually separates PINN/MPINODE
from NN/MIC. Δt=0.025 therefore *de-confounds* the σ split rather than just
shrinking it. Render both and show them together:

```bash
python experiments/lotka_volterra/plot_experiment_figures.py runs/sde_suite_full                 # Δt=0.1, artefact story
python experiments/lotka_volterra/plot_experiment_figures.py runs/sde_suite_full --head-dt 0.025 # de-confounded story
```

`--head-dt` sets the obs dt for the per-method σ_rel bars in
`fig_sde_sigma_recovery`. The full-budget dt sweep covers **all four** SDE
methods, so panel (b) is a per-method σ-vs-Δt curve. The solver step follows
the contract `sde_dt = min(0.01, obs_dt/5)` automatically — Δt=0.025 runs at
`sde_dt=0.005`, which is 2× the solver steps and 4× the observation points, so
budget ~2× the per-epoch cost of a Δt=0.1 run.

For a standalone table at the accurate dt:

```bash
python stochastic/scripts/run_benchmark.py --dt 0.025 --logs-dir runs/sde_dt025
```

---

## Poster panel plan — what goes where, and which command feeds it

Portrait A0, 3-column top→bottom / left→right narrative spine.

| # | Panel | Content | Fed by |
|---|-------|---------|--------|
| 1 | **Header + one-glance takeaway** | Title + the single result sentence (the σ-recovery split) | — (text) |
| 2 | **Motivation / home turf** | Three-axis idea + deterministic 5-method table (MPINODE best on all axes); pivot: "real data is noisy — does it survive?" | `runs/v1/metrics.json` — step 2(a) |
| 3 | **Method** | `dz = f_θ(z)dt + g_θ(z)dW`; DriftMLP mirrors the ODE field, DiffusionHead = softplus noise; EM-NLL identifies drift **and** σ; NN/PINN/MIC/MPINODE = two flags | schematic (adapt README "How It Works"); `fig_sde_headline` |
| 4 | **Headline: the σ-recovery split** | Physics methods (PINN, MPINODE) recover σ near the EM floor (`sigma_rel≈0.73–0.78`) vs drift-only (NN, MIC ≈0.96–0.97) | `fig_sde_headline` + `fig_sde_sigma_recovery` (axis A) |
| 5 | **It's a Δt³ discretisation artefact, not a diffusion failure** | obs-Δt sweep: σ bias +250/+52/+8/+1 % at Δt=0.2/0.1/0.05/0.025 — converts the "bias" into a provable, removable property | `fig_sde_solver_noise` (axis solver_dt) |
| 6 | **Beats external stochastic baselines** | MPINODE-SDE vs Deep Ensemble (+ scoped MC-Dropout / Latent SDE), same scorer; per-axis winner; only the SDE family reports σ at all | `runs/cmp/baseline_comparison.json` — step 2(c) |
| 7 | **Honesty: does the ordering survive?** | Mirror table + auto verdict; fan-chart + Hamiltonian-drift curve make the conservation win visible; state plainly OOS ranking isn't always separated at reachable budgets | `runs/mirror_reframed/` + `fig_sde_fanchart` + `fig_sde_hamiltonian` |
| 8 | **Takeaway + repro** | 3 bullets; repo QR/URL; one reproduce command; LV-scope caveat; overnight/Jetson compute note | this file + `RESEARCH_DIRECTION.md` §7 |

## Figure → command map

| Figure (in `plots/sde/<budget>/`) | Produced by |
|---|---|
| `fig_sde_headline` — drift metrics + σ-recovery bars | full suite (axis headline) → `plot_experiment_figures.py` |
| `fig_sde_sigma_recovery` — per-method σ_rel, physics-residual split **(money figure)** | same suite → plot script |
| `fig_sde_solver_noise` — σ bias ~ Δt³ **(critical ablation)** | suite `--axes solver_dt` → plot script |
| `fig_sde_loss_ablation` — em_nll vs pathwise MSE | suite `--axes loss` → plot script |
| `fig_sde_fanchart` — MC mean ± band vs true paths | suite `eval_arrays.npz` → plot script |
| `fig_sde_hamiltonian` — Hamiltonian drift over time | suite `eval_arrays.npz` → plot script |
| Deterministic 3-axis table (motivation) | `deterministic/scripts/run_benchmark.py` → `metrics.json` |
| Baseline-comparison table + per-axis winner | `stochastic/scripts/run_baseline_comparison.py` |
| Mirror verdict pull-quote | `run_det_vs_stoch_mirror.py` (`--mode reframed` and `--mode positive`) |

## Compute budget (measured this session, 1 CPU thread: NN 0.73 s/ep, MPINODE 3.62 s/ep)

| Step | CPU (1 core) | CUDA |
|---|---|---|
| 2(a) deterministic table (5 methods) | ~2 h | <20 min |
| 2(b) SDE table (4 methods) | ~1.5–2.5 h | <30 min |
| 2(c) baseline comparison (400 ep ×6 trainings) | ~30–60 min | few min |
| 2(d) mirror reframed (400 ep ×15) | ~2–4 h | ~30–60 min |
| 3 full suite (78 runs ×3 seeds) | ~160 h (grid `--dry-run` estimate) | hours |
| 3 **reduced** suite (15 runs) | ~45 min (M-series) | — |
| render figures (any) | ~10–40 s CPU-only | — |
| preview `--synthetic` | ~15–30 s, no training | — |

**Fastest credible poster:** `--synthetic` preview → `--budget reduced --plot` for
figures → steps 2(a)/2(c)/2(d) for the tables and verdict. Full grid only if you
need the 3-seed headline numbers. See `stochastic/RESEARCH_DIRECTION.md` §7 for
the Jetson Orin Nano projection (reduced budget ≈ overnight).

## Design tips (workshop poster, skimmed in <1 min)

- **Lead with one sentence.** The top banner carries the whole finding (the σ-recovery split). Everything below is evidence.
- **6–8 panels, 5–6 figures.** `fig_sde_sigma_recovery` and `fig_sde_solver_noise` must be big; shrink the rest.
- **Font floor:** title ≥72 pt, headers ≥36 pt, body ≥24 pt, axis labels ≥20 pt. Below 24 pt body = too many words; cut, don't shrink.
- **Consistent method colors** in every figure; keep the plot script's hatch channel (euler `xxx`, mse `\\\\`, additive `...`) so the split reads in grayscale.
- **Put the Δt³ slope next to the σ bars** so a reviewer sees the artefact explanation without asking — this is what stops the headline being dismissed.
- **Vector/PDF at 300 dpi** (the script already sets this); never rasterize for print.
- **Keep the honesty panel.** Owning "OOS ranking isn't always separated" is more credible at a workshop than overclaiming, and motivates why σ-recovery is the contribution. Use the machine-generated verdict string as a pull-quote.
- **Footer only:** repo QR + URL, one reproduce command, the LV-scope caveat, the compute note. Whitespace is a feature.
