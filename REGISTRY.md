# REGISTRY — approach families and agent assignments

Grouped by the **underlying mathematical idea**, not by agent. The purpose is to
notice when a family is over- or under-subscribed and to redirect, and to record
BLOCKED routes with an exact blocking statement so they are reopened only on a
materially new mechanism — not on a rephrasing.

Status vocabulary: `OPEN` (being developed) · `LIVE` (implemented + verified) ·
`BLOCKED` (stalled on a named missing component) · `DEAD` (falsified) ·
`PARKED` (viable, deprioritised).

---

## A. Data-loss family — how `L_data` is defined for a random trajectory

| Route | Idea | Status | Owner |
|---|---|---|---|
| A1 | **Transition pseudo-likelihood** (Euler–Maruyama; higher-order Ozaki / Aït-Sahalia) | LIVE (EM, in repo) · identifiability under study | W1-D |
| A2 | Kernel / **signature-kernel MMD** on path ensembles | OPEN | *unassigned — wave 2* |
| A3 | **Optimal transport** — Sinkhorn on time-marginals, W2 on the invariant measure | OPEN | *unassigned — wave 2* |
| A4 | **Latent-SDE ELBO** (stochastic adjoint) | OPEN | W1-G |
| A5 | **Adversarial** — SDE-GAN, Lipschitz path discriminator | OPEN | *unassigned — wave 2* |
| A6 | Pathwise MSE **under common random numbers** | OPEN — admissible only on synthetic data; must be flagged | W1-F |
| A7 | Pathwise MSE **without** CRN | **DEAD by construction** — see blocking note below | — |

> **A7 blocking note.** Pathwise MSE between a model path and an independently
> noised reference path decomposes as `‖E X − E Y‖² + Var X + Var Y`. The model
> controls `Var X`, which enters as a pure penalty. Minimising it drives the
> diffusion to zero. Registered as DEAD *a priori*; W1-F is verifying the
> algebra numerically and checking which case the repo actually implements.

## B. Physics-anchor family — how an approximate law is imposed

| Route | Idea | Constrains `g`? | Status | Owner |
|---|---|---|---|---|
| B1 | **Drift residual** `‖f_θ − f_phys‖` | **no** | LIVE (in repo) | — |
| B2 | **Generator / martingale residual** — `φ(z_t) − φ(z_0) − ∫ 𝓛φ ds` is a martingale; `𝓛φ` contains `½tr(ggᵀ∇²φ)` | **yes** | OPEN | W1-H |
| B3 | **Fokker–Planck PINN** on the density | yes | OPEN — density estimator is the suspected blocker | W1-H |
| B4 | **Stationary-measure matching** (Gibbs form known) | yes | OPEN | W1-H |

> B1 is the incumbent and is the suspected mechanism behind the repo's observed
> diffusion pathologies: it pins `f_θ` and is *identically flat* in `g_θ`.
> B2 is the highest-value route precisely because its trace term is not.

## C. Shooting family — what multiple shooting means when the endpoint is a law

| Route | Idea | Status | Owner |
|---|---|---|---|
| C1 | **Pointwise continuity to truth** (incumbent) | LIVE (in repo) — suspected bias term | — |
| C2 | **CRN shooting** — shared segment-keyed Brownian path | OPEN | W1-F |
| C3 | **Distributional continuity** — energy distance / MMD / W2 between segment-end ensembles | OPEN | W1-F |
| C4 | **Bridge / pinned** — condition the segment on the observed boundary | OPEN — tractability under assessment | W1-F |

## D. Solver + gradient family

| Route | Idea | Status | Owner |
|---|---|---|---|
| D1 | Fixed-step Euler–Maruyama / Heun, backprop-through-solver | LIVE (in repo) — order unverified | W1-C |
| D2 | Stochastic adjoint (O(1) memory) | OPEN | W1-G (via `torchsde`) |
| D3 | Variance reduction — antithetic variates, common random numbers, control variates | OPEN | W1-C |
| D4 | Higher-order / adaptive (Milstein, SRK, reversible Heun) | PARKED — revisit only if D1 order is inadequate | — |

## E. Noise-parameterisation family

| Route | Idea | Status | Owner |
|---|---|---|---|
| E1 | Diagonal, softplus-positive, zero-init head | LIVE (in repo) | — |
| E2 | **Quadratic-variation initialisation** of `g` from data | OPEN | W1-D |
| E3 | Full Cholesky / low-rank diffusion | PARKED — diagonal suffices for the registered testbeds | — |
| E4 | Lipschitz / linear-growth constraints for strong existence + uniqueness | OPEN | *unassigned — wave 2* |

## F. Testbed + metric family

| Route | Idea | Status | Owner |
|---|---|---|---|
| F1 | **Exact-ground-truth rig** — OU / double-well Langevin, closed-form transition + stationary density | OPEN | W1-A |
| F2 | LV multiplicative noise + the exact `E[H]` law | OPEN — law registered as hypothesis, being verified | W1-A |
| F3 | **Conservative (tangent) noise rig** — `H` conserved pathwise | OPEN | W1-A |
| F4 | Distributional metric library — energy distance, sliced-W2, MMD, CRPS, PIT, coverage, MC stderr | OPEN | W1-B |

## G. Audit

| Route | Idea | Status | Owner |
|---|---|---|---|
| G1 | Adversarial audit of the incumbent pipeline | OPEN | W1-E |

---

## Wave log

### Wave 1 — launched 2026-07-25, base SHA `c65b71c` (63 tests green)

Eight independent agents, **file-partitioned** so they cannot collide (no
worktrees: the repo's editable install resolves imports to the primary checkout,
so a worktree would give false isolation rather than real isolation). No agent
was told the root agent's working hypothesis; W1-E was given no hypothesis at
all and asked to form its own, as an independence check on the root analysis.

| Agent | Route | Families | Exclusive files |
|---|---|---|---|
| W1-A | testbed / exact rigs | F1, F2, F3 | `mpinode_sde/testbeds.py`, `tests/test_testbeds.py` |
| W1-B | distributional metrics | F4 | `mpinode_sde/metrics.py`, `tests/test_metrics.py` |
| W1-C | numerics, solver order, gradient SNR | D1, D3 | `tests/test_numerics_order.py`, `mpinode_sde/diagnostics.py`, `docs/wave1_numerics.md` |
| W1-D | identifiability, Δt, QV init | A1, E2 | `mpinode_sde/sigma_init.py`, `tests/test_sigma_init.py`, `docs/wave1_identifiability.md` |
| W1-E | red team (independent) | G1 | `docs/wave1_redteam.md` (read-only elsewhere) |
| W1-F | shooting theory | A6, C2, C3, C4 | `mpinode_sde/continuity.py`, `tests/test_continuity.py`, `docs/wave1_shooting.md` |
| W1-G | baselines: latent SDE, MC-dropout | A4, D2 | `mpinode_sde/baselines_extra.py`, `tests/test_baselines_extra.py` |
| W1-H | physics anchors | B2, B3, B4 | `mpinode_sde/anchors.py`, `tests/test_anchors.py` |

Integration of `training.py`, `evaluation.py`, `losses.py`, `config.py` is
reserved to the root agent so that no two agents edit a shared file.

**Under-subscribed after wave 1 (redirect targets for wave 2):** A2 (signature
kernel), A3 (optimal transport), A5 (adversarial), E4 (Lipschitz constraints).
Family A is currently dominated by likelihood-and-variational routes; if wave 2
adds nothing to A2/A3/A5 the loss-family comparison in the pre-registered
ablation grid cannot be populated.

**Wave 1 outcome.** All 8 routes returned artefacts. 212 fast tests green.
Family status changes:

| Route | Was | Now | Why |
|---|---|---|---|
| A1 likelihood | LIVE | **LIVE, characterised** | dt bias is a functional of the state distribution, not a constant (40× spread) |
| A4 latent SDE | OPEN | **LIVE** | built on the repo's own integrator; KL path term verified against Girsanov |
| A6 CRN pathwise | OPEN | **LIVE** | exact quadratic bowl, argmin at truth; synthetic-data-only |
| A7 pathwise no-CRN | DEAD *a priori* | **DEAD, measured** | argmin at c=0 confirmed on OU |
| B1 drift residual | LIVE | **LIVE but flat in `g`** | bit-identical for all c; no autograd path to diffusion params |
| B2 martingale | OPEN | **LIVE** | dt-unbiased (c*=0.940 at both dt); needs Heun, needs an observable *set*, needs inv-var weights |
| B3 Fokker–Planck | OPEN | **BLOCKED** | see blocking statement below |
| B4 Gibbs | OPEN | **DEAD for LV** | noisy LV is transient — no invariant probability measure |
| C1 pointwise continuity | LIVE | **DEAD** | variance-collapse term, minimiser at c=0 |
| C3 distributional continuity | OPEN | **LIVE** | energy-distance continuity, argmin at truth |
| C4 bridge | OPEN | **BLOCKED** | see blocking statement below |
| D1 fixed-step solver | LIVE | **LIVE, orders measured** | heun strong 1.00, euler strong 0.50; "order 2" is deterministic-only |
| D3 variance reduction | OPEN | **LIVE** | antithetic ×10.9–17.3, but ×0.92 (none) for MPINODE under MSE |
| E2 QV init | OPEN | **LIVE** | second differences reach oracle order; plain QV does not |
| F1/F2/F3 testbeds | OPEN | **LIVE** | OU + double-well + both LV noise rigs; `E[H]` law corrected to be solver-dependent |
| F4 metrics | OPEN | **LIVE** | 7 estimators, each with a bootstrap MC stderr |

> **B3 BLOCKED — Fokker–Planck.** The residual is a pointwise identity in the
> transition density and needs `p, ∇p, ∇²p, ∂ₜp`; this pipeline observes samples,
> never `p`. KDE at `n_paths = 32` cannot support a second derivative; a score
> network *is* nonparametric estimation of the same transition law
> `(f_θ, g_θ)` parametrises; a learnable `p_φ` makes the residual a
> self-consistency condition between two free objects, satisfied degenerately by
> `g_θ → 0`. **Reopen only on a mechanism that supplies density derivatives from
> an independent source.** Note B2 is exactly its weak form — integration by
> parts moves the derivatives off the unknown `p` onto the known `φ`.

> **C4 BLOCKED — diffusion bridge.** Doob's h-transform needs
> `∇ log p(T,y|t,x)` for the *learned* SDE: no closed form for a tanh-MLP drift
> with softplus diffusion, and it changes every gradient step. Guided proposals
> need a per-segment per-epoch linearisation plus an intractable path-integral
> Radon–Nikodym correction; score-matching bridges need a second network solving
> a problem of equal difficulty; the small-Δ Gaussian degenerates into
> `em_nll_loss`, which is already `L_data`. **Not a budget question.**

### Wave 2 — launched 2026-07-25

| Agent | Route | Outcome |
|---|---|---|
| W2-ADJ | adjudicate the σ-bias conflict across A1/B2/G1 | **RESOLVED** — all four measurements correct for their own protocol; the bias is a functional of the state distribution (40× across IC sets). Forced prereg Amendment 4. |
| W2-CUDA | host-sync audit, launch-bound integrator, GPU smoke script | *in flight* |

**Still under-subscribed (wave 3 targets).** A2 (signature kernel), A3 (optimal
transport), A5 (adversarial), E4 (Lipschitz/linear-growth constraints). The
pre-registered ablation grid's `loss` axis has a named placeholder that **cannot
be filled** until at least one of A2/A3/A5 lands. Family A remains dominated by
likelihood + variational routes — the exact concentration the protocol says to
redirect against.
