# RESULTS LEDGER

Every configuration run, **including the ones that lost**. Deleting a losing run
is an audit failure. Each row must be traceable to a run directory holding its
config, git SHA, seed and raw output.

Two sections, and the distinction is load-bearing:

- **Exploratory** — run before `PREREGISTRATION.md` existed, or outside a
  registered configuration. May motivate a hypothesis. **May not be reported as
  confirmatory evidence.**
- **Confirmatory** — matches a registered block, ≥5 seeds, one final evaluation.

---

## Exploratory runs (pre-registration)

### E-1 · poster suite · 2026-07-25 · rented A100 box (13.6 CPU cores in practice)

| field | value |
|---|---|
| dirs | `runs/poster` (28/96 runs, 149 MB), `runs/poster1k` (19/27 runs, 158 MB), `runs/extra` (7 json) |
| budget | 250 SDE / 400 torch epochs (`poster`); 1000 epochs headline-only (`poster1k`) |
| seeds | 3 |
| noise | multiplicative, σ = 0.05, obs Δt = 0.1 |
| status | **stopped early on credit**; `solver_dt` axis never collected |
| write-up | `RESULTS_2026-07-25.md` |

Outcome, as recorded at the time — **all negative**:

- The σ-recovery claim did not hold. `sigma_rel` at 1000 ep: NN 0.977 ± 0.014,
  MIC 1.165 ± 0.184, PINN 1.992 ± 1.763, MPINODE 3.960 ± 1.070.
- Post-hoc correction in the same document: `sigma_rel` saturates at 1.0 for a
  **dead** diffusion head and is unbounded above for overshoot, so that ranking
  is an artefact of the metric. Measured `g_pred/g_true`: NN **0.05** (never
  left its 1e-3 init), PINN 1.21, MIC 1.58, MPINODE 2.83.
- `oos_mse` at 1000 ep: MIC 7.394 ± 0.322 < NN 7.937 ± 0.093 <
  MPINODE 7.986 ± 0.084 < PINN 8.091 ± 0.514. MPINODE **not** best.
- vs external baselines: DeepEnsemble won `oos` (7.52 vs 8.10) and `long`
  (7.86 vs 8.42). MPINODE-SDE won only `ham_drift`, marginally.
- Deterministic motivation panel inverted: the `Structured` oracle came out
  *worst* (oos 22.34 ± 1.35). One torch MPINODE seed diverged to 1.5e+04.
- PINN and MIC were **bimodal** across seeds — diffusion head dead on some
  seeds, live on others.

Caveats that bar these from confirmatory use: 3 seeds (< the registered 5);
`sigma_rel` since shown defective; `oos/long/in_mse` are **mean-path MSE**, not
a distributional metric; no MC standard errors; additive-noise cells returned
null metrics because the *reference* process diverges on the OOS corners.

**What survived from this run** and is worth re-testing under registration:
the EM σ bias is a removable Δt discretisation artefact (+250/+52/+8/+1 % at
obs Δt = 0.2/0.1/0.05/0.025), and drift-only methods overshoot σ consistently
with a leakage identity `E[ĝ²] = g² + δf²·Δt + C·Δt`. Both are being
independently re-derived in wave 1 rather than inherited.

### E-2 · wave-1 verification runs · 2026-07-25 · this machine (CPU/MPS)

Numerical verification and smoke tests only — **no training runs, no
confirmatory numbers**. Per the operating constraint for this session, all
real experiments are executed by the user on CUDA. Artefacts are unit tests
and derivations, recorded in `FINDINGS.md`, not metric rows.

Base state: SHA `c65b71c`, 63 fast tests green, torch 2.13.0, py 3.12.13,
CUDA unavailable on this machine (MPS only).

---

## Confirmatory runs

*None yet.* No configuration in this session has been run at the registered
seed count, and this session produces none by design.

Schema for rows added later:

| run id | dir | SHA | config | method | seeds | M1 energy↓ | M2 long↓ | M4 H-law↓ | M6 CRPS↓ / cov50 / cov90 | M7 \|log ĝ/g\|↓ | M8 gate | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|

Each row carries mean ± bootstrap 95% CI over seeds **and** the MC standard
error. A row whose M8 gate fails is marked `DEGENERATE` and is ineligible to
win a distributional axis.
