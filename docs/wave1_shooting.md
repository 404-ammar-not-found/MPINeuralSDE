# Wave-1 route F — what multiple shooting means for an SDE

Scope: the MIC continuity term in the stochastic pipeline
(`stochastic/mpinode_sde/training.py::_loss`, MIC branch →
`losses.continuity_loss`). Deliverables: `stochastic/mpinode_sde/continuity.py`,
`stochastic/tests/test_continuity.py`, this note.

**Verdict up front.** The continuity penalty the stochastic pipeline inherited
from the deterministic pipeline is not a fitting term. Under the independent
noise streams the trainer actually uses, its minimiser over the model's
diffusion magnitude is **g ≡ 0**, and its value at the true model is
`2·tr Var(Y)`, not zero. It is a shrinkage prior on σ̂ wearing a shooting
term's clothes. Two sound replacements are implemented; `energy` is
recommended as the default and `crn` as the synthetic-data diagnostic.

---

## 1. What the current penalty actually computes

### 1.1 Setup

Fix a segment boundary at time `t_k` and condition on the epoch's initial
condition `z0` (shared by both rollouts, deterministic given the epoch).

- `X` = the model's segment endpoint at `t_k`, random through the model's
  Brownian path `W^m`.
- `Y` = the observed boundary state `gt[t_k]`, random through the
  data-generating Brownian path `W^d`.

Write `μ_X = E[X]`, `μ_Y = E[Y]`, `Σ_X = Var(X)`, `Σ_Y = Var(Y)` (all
conditional on `z0`). The implemented penalty is
`torch.mean((X - Y)**2)`, i.e. `E‖X − Y‖² / d` up to the batch/dim mean, so
everything below is stated for `E‖X − Y‖²`.

### 1.2 Independent noise (`W^m ⟂ W^d`)

```
E‖X − Y‖² = ‖μ_X − μ_Y‖² + tr Σ_X + tr Σ_Y
```

Cross term vanishes because `Cov(X, Y) = 0`. Three consequences:

1. **`tr Σ_Y` is an irreducible floor.** No θ can remove it. The reported
   `cont` history channel is offset by it.
2. **`tr Σ_X` is a penalty on the model's own diffusion.** Parameterise
   `g_θ = c·g_true`; then `tr Σ_X = c²·V` with `V > 0` (to leading order in the
   segment length, and exactly for additive noise with a shared drift), so
   `∂/∂c (c²V) = 2cV ≥ 0` for all `c ≥ 0`.
   **The minimiser is the boundary point `c = 0`.**
3. **The true model is not even a stationary point.** At `g_θ = g_true` and
   `μ_X = μ_Y` the penalty equals `2·tr Σ_Y > 0`.

Stated plainly: *with independent noise the pointwise continuity penalty is a
bias term, not an objective.* Its gradient contribution w.r.t. the diffusion is
`+2c·V·w_cont`, always non-negative, always pointing at zero. Compose it with a
data term (`em_nll_loss`) whose minimiser in `g` is the truth `σ`: at `g = σ` we
have `∂_g L_data = 0` and `∂_g L_cont > 0`, so `∂_g L_total > 0` there — the
total is still *increasing* at the truth and its minimiser lies **strictly
below** it for any `w_cont > 0`. `g = 0` is also a local minimum of the
continuity term alone (`∂_g tr Σ_X = 0` there), so a diffusion head initialised
near zero — which `DiffusionHead` is, `g_θ ≈ g0 = 1e-3` — sits in a basin this
term maintains.

This is a *second, independent* mechanism pushing σ̂ down, on top of the
already-recorded finding that `sigma_rel` rewards a dead diffusion head
(commit c65b71c). The loss and the metric were pulling the same wrong way.

### 1.3 Common random numbers (`W^m = W^d`)

```
E‖X − Y‖² = ‖μ_X − μ_Y‖² + tr Σ_X + tr Σ_Y − 2 tr Cov(X, Y)
```

Now the cross term is live. If model and truth share the initial condition, the
Brownian path, the time grid and the solver, and `f_θ = f_true`, `g_θ = g_true`,
then `X = Y` pathwise (same recursion, same inputs) and the penalty is **exactly
zero**. For additive noise with a shared drift and `g_θ = c·g_true`,
`X − Y = (c − 1)·g_true·∫dW`, so

```
E‖X − Y‖² = (c − 1)² · V,     minimiser c = 1 = the truth, value 0.
```

CRN converts the penalty from a *weak* (distributional) comparison into a
*strong* (pathwise, L²) one. Strong convergence is a stronger requirement than
matching the law, and that is what makes it a legitimate objective.

### 1.4 Numerical verification

Toy: `dz = −a z dt + (c·σ) dW`, `a = 0.5`, `σ = 0.3`, `T = 1`, `dt = 0.05`,
`d = 2`, `B = 20 000`, Heun (`integrate_sde`), float64. Endpoint variance per
dimension is analytic: `V = σ²(1 − e^{−2aT})/(2a) = 0.056891`.
Reproduce with `pytest stochastic/tests/test_continuity.py -s -k Minimiser`.

```
  pointwise / independent noise  (repo's current penalty)
    g_mult      penalty    predicted (c²+1)V
      0.00     0.057126     0.056891      <- minimiser
      0.25     0.060928     0.060447
      0.50     0.071912     0.071114
      0.75     0.090078     0.088892
      1.00     0.115426     0.113782      <- the truth, 2.02x the minimum
      1.50     0.187666     0.184895
      2.00     0.288632     0.284454

  CRN / shared noise
    g_mult      penalty    predicted (c-1)²V
      0.00     0.057126     0.056891
      0.25     0.032133     0.032001
      0.50     0.014281     0.014223
      0.75     0.003570     0.003556
      1.00     0.000000     0.000000      <- minimiser == the truth, exactly 0
      1.50     0.014281     0.014223
      2.00     0.057126     0.056891

  energy score / independent noise, 64-path ensemble vs 1 observation
    g_mult      penalty
      0.00     0.566838
      0.25     0.480733
      0.50     0.430311
      0.75     0.406650
      1.00     0.401716      <- minimiser == the truth
      1.50     0.425948
      2.00     0.475527
```

Both closed forms match Monte Carlo to <2% at every point. The claim reproduces
exactly as predicted: current penalty → `argmin c = 0`; CRN → `argmin c = 1`;
energy → `argmin c = 1`.

### 1.5 Magnitude in the real benchmark

LV defaults (`t_train = 30`, `dt = 0.1`, `K = 4` → 7.5 time units per segment,
`sde_true_noise = "multiplicative"`, `sde_true_sigma = 0.05`,
`mic_continuity_weight = 1.0`), 4000 paths per IC:

| IC | `tr Var(Y)` | `E‖X−Y‖²` at the truth |
|---|---|---|
| (5.01, 7.71) | 2.55 | 2.55 |
| (0.98, 1.41) | 0.17 | 0.17 |
| (3.14, 6.38) | 3.34 | 3.34 |
| (4.95, 8.97) | 1.19 | 1.19 |

(`continuity_loss` reports the per-element mean, i.e. `tr Var / d`; the last
column is `2·tr Var(Y)/d`.) So the floor the term contributes at `w_cont = 1.0`
is O(0.1–3) per boundary and is IC-dependent — it fluctuates epoch to epoch with
the mixed-IC draw, which also makes the `cont` history channel uninterpretable
as a convergence signal.

### 1.6 Which case does the repo implement?

**Independent noise.** Traced through the generator seeds:

| what | file:line | seed tuple |
|---|---|---|
| role constants | `stochastic/mpinode_sde/training.py:50-51` | `_ROLE_DATA = 2`, `_ROLE_NOISE = 3` |
| target rollout `gt` | `training.py:287-289` | `_mk_gen(cfg.seed, _ROLE_DATA, ep)` |
| model segment rollout | `training.py:188-190` | `_mk_gen(cfg.seed, _ROLE_NOISE, ep, k)` |
| the pair fed to the loss | `training.py:201-203` | `seg_ends ← seg_pred[-1]`, `seg_starts ← gt[t_s]` |
| the penalty | `training.py:210` → `losses.py:65-77` | `mean((e − s)²)` |

`_mk_gen` folds the tuple into one seed (`training.py:55-67`), so `(seed, 2, ep)`
and `(seed, 3, ep, k)` are different streams by construction — the module
docstring says as much ("every stochastic role … draws from its own CPU
Generator"). The two rollouts also use *different fine-step blocks*: `gt` draws
one `(n_steps_full, B, d)` block for the whole horizon while each segment draws
its own `(n_steps_seg, B, d)` block, so even sharing a stream would not align
them. Section 1.2 is the case in force.

Two further structural notes, both inherited verbatim from the deterministic
pipeline (`deterministic/mpinode/training.py:78-107`):

- Segments run in **relay**: `seg_ic = next_ic.detach()` where `next_ic` is the
  model's *own* previous endpoint, not the observed boundary. So the penalty
  measures a genuine shooting gap (the model's chain drifting off the observed
  path) rather than a per-segment vector-field error. That framing is preserved
  by every option below — CRN must roll the *reference* from the observed
  boundary, not from the model's IC, or the term degenerates into a second data
  term that is zero at the truth regardless of the gap.
- The pairing is time-aligned (`seg_pred_{k−1}[−1]` and `gt[k·seg_len]` are both
  at index `k·seg_len`). No bug there.

---

## 2. The sound alternatives

### (a) Common-random-numbers shooting — IMPLEMENTED

**Definition.** Draw one Brownian increment block `ΔW` for the whole horizon.
Integrate the target with it; hand segment `k` the slice of rows covering that
segment's fine steps; integrate the model segment with that slice. Penalise
`mean((X_k − gt[t_k])²)` unchanged.

**Exact validity condition.** The penalty is zero at the true parameters iff all
of: (i) the model and the reference are driven by the *same* increments, (ii) on
the same fine grid with the same step and solver, (iii) with the same coordinate
ordering (diagonal noise: the same `d` scalar streams), and (iv) the reference
segment starts from the *observed* boundary while the model segment starts from
its own previous endpoint. Break any of (i)–(iii) and the cross term collapses,
returning §1.2. Break (iv) and it stops being a shooting term.

**When it is NOT available.** CRN requires the data-generating Brownian path.
That exists only when *we* generated the data. On real observations the driving
noise is unobserved and unrecoverable (recovering it is the smoothing problem —
route (c)). **CRN is a synthetic-data-only technique and any paper using it must
say so explicitly**; a CRN result is evidence about optimisation and
identifiability under a known noise realisation, not a method that transfers to
measured data.

Additional caveat: the strong error also pins the Brownian *frame*. With the
diagonal, softplus-positive `DiffusionHead` this is harmless (`g` is identified
componentwise), but for a general matrix diffusion `g` and `gQ` (`Q` orthogonal)
induce the same law while only one has zero strong error — CRN would reject a
distributionally-perfect model.

### (b) Distributional continuity — IMPLEMENTED

**Definition.** Replace the pointwise gap with a probability metric between the
model's segment-end ensemble `{X_i}_{i=1..P}` and the observed boundary sample
`{Y_j}_{j=1..Q}` (`Q = 1` in practice — one observed trajectory per IC).

Energy distance, `‖·‖` Euclidean:

```
E²(P, Q) = 2 E‖X − Y‖ − E‖X − X'‖ − E‖Y − Y'‖ ≥ 0,  = 0 iff the laws agree
```

Unbiased U-statistic estimator (within-sample sums exclude the diagonal):

```
Ê = (2/PQ) Σ_ij ‖X_i − Y_j‖ − (1/(P(P−1))) Σ_{i≠j} ‖X_i − X_j‖
                             − (1/(Q(Q−1))) Σ_{i≠j} ‖Y_i − Y_j‖
```

**`Q = 1` is the important case** and it is not a degradation: the third term
drops and the estimator becomes exactly twice the *energy score*
`ES(P, y) = E‖X − y‖ − ½E‖X − X'‖`, a **strictly proper scoring rule**. So a
single observed boundary state per IC is enough to identify the full predictive
law, including its spread. `P = 1` is refused by the implementation — it
collapses to `2‖x − y‖`, a pointwise penalty carrying the same bias as §1.2.

Estimator cost: one batched `cdist` per boundary, `O(B·(P+Q)²·d)`.
Rollout cost: `P` paths per segment, batched into the batch dimension exactly as
`evaluation._sde_ensemble` does — one rollout of `P·B` rows, not `P` rollouts.

Why energy distance and not the alternatives:
- **MMD** with a characteristic kernel has the same U-statistic form and the
  same cost, but needs a bandwidth. The median heuristic makes the bandwidth
  data-dependent, i.e. the loss surface moves with the batch. Energy distance
  *is* MMD with the conditionally-negative-definite kernel `−‖x−y‖`, so it is
  the bandwidth-free member of the family. Take it and skip the knob.
- **W₂** is exact in 1-D by sorting (`O(P log P)`) but multi-dimensional exact
  OT is `O(P³ log P)`; Sinkhorn is biased and adds ε and an iteration count.
  Sliced-W₂ is affordable but reintroduces a projection-count hyperparameter and
  its own Monte-Carlo noise. No advantage over energy distance here.

Scale caveat: energy distance has units of **length**, not length². The existing
`mic_continuity_weight = 1.0` was tuned against a squared penalty and must be
retuned.

### (c) Bridge / pinned formulation — **BLOCKED**

**Derivation.** For `dX_t = f(X_t)dt + g(X_t)dW_t` on `[s, T]` conditioned on
`X_T = y`, Doob's h-transform gives a diffusion with the *same* diffusion
coefficient and drift

```
f̃(t, x) = f(x) + g(x)g(x)ᵀ ∇_x log p(T, y | t, x)
```

where `p(T, y | t, x)` is the transition density of the *unconditioned* process,
i.e. the solution of the Kolmogorov backward equation

```
∂_t p + f·∇_x p + ½ tr(g gᵀ ∇²_x p) = 0,    p(T, y | T, ·) = δ_y.
```

`h(t,x) := p(T,y|t,x)` is space-time harmonic for the generator; the h-transform
is the textbook construction. The correct pinned continuity objective is then
the exact transition likelihood of hitting the observation,
`−log p(t_{k+1}, y_{k+1} | t_k, x_k)` — the honest "shoot at a distribution"
penalty, of which §1's squared error is a crude Gaussian-with-fixed-variance
caricature.

**BLOCKING STATEMENT.** `p` is the transition density of the *learned* neural
SDE. It has a closed form only when the drift is affine and the diffusion
state-independent; here the drift is a 4-layer tanh MLP (`DriftMLP`) and the
diffusion a softplus MLP (`DiffusionHead`), so no closed form exists, and `p`
changes at every gradient step, so nothing can be precomputed. Every tractable
substitute costs at least as much as the original inference problem:

- *Guided proposals* (Delyon–Hu 2006; Schauer–van der Meulen–van Zanten 2017)
  replace `p` by the transition density `p̃` of an auxiliary linear process. The
  proposal is absolutely continuous w.r.t. the true bridge, but the
  Radon–Nikodym correction is a path integral that must be Monte-Carlo'd along
  every segment at every epoch, and validity requires the auxiliary process to
  match `f_θ, g_θ` at the endpoint — a per-segment, per-epoch linearisation of
  the network.
- *Score-matching bridges* (Heng et al. 2022) learn `∇_x log p` with a **second
  neural network**: a nested inference problem in the same complexity class as
  the outer one, with its own training loop and its own convergence question.
- *Small-Δ Euler–Maruyama*, `p ≈ N(x + f Δ, g gᵀ Δ)`, is exact only as `Δ → 0`.
  Over a full 7.5-time-unit MIC segment it is not an approximation, it is a
  different model. Taken to `Δ = dt` it degenerates into
  `losses.em_nll_loss` — which the pipeline already uses as `L_data`. So the
  one tractable bridge is not a *shooting* term at all; it spans one step, not a
  segment, and adds nothing new.

**Marked BLOCKED**: exact bridge continuity requires the score of the learned
transition density, which is unavailable in closed form and whose only
approximations are (i) a per-segment linearisation plus an intractable path
integral, or (ii) a second learned network solving a problem of the same
difficulty. Not attempted; not a budget question.

### (d) Other defensible formulations (documented, not implemented)

1. **Ensemble-mean continuity.** Penalise `‖X̄ − Ȳ‖²` with `P`-sample and
   `Q`-sample means. Exactly:
   `E‖X̄ − Ȳ‖² = ‖μ_X − μ_Y‖² + tr Σ_X/P + tr Σ_Y/Q`.
   The bias does not vanish, it decays as `1/P` — at `P = 32` it is 3% of the
   current term. Cheapest structurally-honest fix once ensembles exist, but it
   is blind to `g` (it constrains only the mean dynamics), so it is *neutral*
   rather than *correct*: it stops punishing diffusion instead of identifying
   it.
2. **Moment-matched Gaussian log-score.** `−log N(y_k; m̂_k, diag(ŝ²_k))` with
   `m̂, ŝ` from the model's segment-end ensemble. A proper scoring rule for the
   first two moments, same cost as (1). It is the Gaussian surrogate of (b);
   preferred only if the endpoint law is near-Gaussian, which LV's spiky orbits
   are not — hence (b).
3. **Drop the term for the stochastic pipeline** (`mic_continuity_weight = 0`)
   and let `em_nll_loss` carry identification. This is the *control the ablation
   needs*: if MIC's advantage survives at weight 0, the shooting story is about
   the segmented rollout, not the penalty.

---

## 3. Implementation

`stochastic/mpinode_sde/continuity.py` — new, self-contained, imports only
`integrate.sde_n_steps` and `losses.continuity_loss`. Nothing existing was
modified; the parent agent wires the config switch.

### Public API

```python
crn_noise(ts, batch, dim, *, dt, generator=None, dtype=torch.float32) -> Tensor
    # (sde_n_steps(ts, dt), batch, dim) raw increments, drawn on CPU.
    # Pass to integrate_sde(noise=...) for the TARGET rollout.

crn_segment_noise(noise, ts, seg_ts, *, dt) -> Tensor
    # the rows of that block belonging to sub-grid seg_ts (offset = (seg_ts[0]-ts[0])/dt).
    # Pass to integrate_sde(noise=...) for the MODEL segment rollout.

crn_continuity_loss(seg_endpoints, seg_true_starts, *, device=None) -> Tensor
energy_continuity_loss(seg_endpoints, seg_true_starts, *, device=None) -> Tensor
    # both signature-compatible with losses.continuity_loss.
    # energy: seg_endpoints[k] must be (n_paths, B, d) with n_paths >= 2;
    #         seg_true_starts[k] may be (B, d) or (n_ref, B, d).

energy_distance(x, y) -> Tensor
    # x: (..., m, d), y: (..., n, d) -> (...). Unbiased U-statistic, one batched
    # cdist. n == 1 -> twice the energy score. m < 2 raises.

CONTINUITY_LOSSES = {"pointwise": ..., "crn": ..., "energy": ...}
    # registry for the config switch; "pointwise" is losses.continuity_loss.
```

**Duplication note.** A sibling wave-1 route landed
`stochastic/mpinode_sde/metrics.py::energy_distance` — the same U-statistic, but
on the *evaluation* contract: `(n_paths, T, B, d)` in, `dict[str, float]` with a
bootstrap CI out, and `P ≥ 2` required in **both** ensembles. It cannot back a
training loss (not a differentiable tensor; rejects the `Q = 1` single-
observation case that makes route (b) work on real data). The genuinely shared
code is four lines of arithmetic. Deduplicate only if the coupling is judged
worth it; the two contracts are not accidentally different.

`crn_continuity_loss` is deliberately a one-line delegation to
`losses.continuity_loss`: **the fix for route (a) is upstream in the rollouts,
not in the penalty**. Its docstring carries the contract. It exists so the
config switch is total and so the validity condition has a home. This is the one
place a mis-wiring fails silently — if the trainer selects `"crn"` without
routing `crn_noise` into both rollouts, it gets §1.2 back with no error.

### Wiring sketch (for the parent agent)

```python
# once per epoch, before the target rollout:
noise = crn_noise(ts, n_ic, state_dim, dt=cfg.sde_dt,
                  generator=_mk_gen(cfg.seed, _ROLE_DATA, ep))
gt = integrate_sde(true_field, z0, ts, dt=cfg.sde_dt, solver=cfg.sde_solver,
                   noise=noise)
# inside the segment loop, replacing the generator= kwarg:
seg_pred = integrate_sde(field, seg_ic, seg_ts, dt=cfg.sde_dt,
                         solver=cfg.sde_solver,
                         noise=crn_segment_noise(noise, ts, seg_ts, dt=cfg.sde_dt))
```

For `energy`, the segment rollout needs an ensemble: tile `seg_ic` to
`(P·B, d)`, build `(n_steps, P·B, d)` noise, one `integrate_sde` call, reshape
the endpoint to `(P, B, d)` — the `evaluation._sde_ensemble` pattern verbatim.

### CUDA / cost

All batched: no Python loop over paths or batch elements (the only loop is over
the `K = 4` segments, which the existing code already has). Generators are CPU,
tensors move with `.to(device)` — `evaluation.py`'s convention. `cdist` is a
tuned kernel and has a finite subgradient at coincident points on torch ≥ 2
(verified on 2.13; a hand-rolled `sqrt` of an expanded square does not, which is
why it is not hand-rolled).

Per-call cost relative to the current penalty (rollout FLOPs dominate; the MIC
branch does ~`K · seg_fine_steps · 4` network evaluations per epoch at
`B = batch_size_mic`):

| option | rollout | penalty arithmetic | extra memory | verdict |
|---|---|---|---|---|
| `pointwise` (current) | 1.0× | `O(K·B·d)` | — | baseline |
| `crn` | **1.0×** | `O(K·B·d)` | one `(n_steps, B, d)` block, ≈1.5 MB at LV defaults | free |
| `ensemble-mean` (d1) | `P`× | `O(K·B·d)` | `P`× activations | — |
| `energy` | `P`× | `O(K·B·P²·d)` ≈ 1.3e5 mults at `B=64, P=32` — under 1% of the rollout | `P`× activations | dominated by the rollout |
| `bridge` | — | — | — | BLOCKED |

CRN is free: the increment block is one CPU `randn` the trainer *already* draws
for the target rollout; segment noise is a view. Energy costs `P`× the segment
rollout in FLOPs, but the fixed-step integrator at `B = 64` is **launch-bound**
on a modern GPU — batching `P` paths into the batch dimension keeps the kernel
count identical and only widens each kernel, so the wall-clock multiplier is far
below `P` up to `P ≈ 32`. That is what makes (b) affordable every epoch.

### Tests

`stochastic/tests/test_continuity.py`, 12 tests, **1.0 s**, CPU, no `slow`
marker. Covers: the three sweeps of §1.4 with assertions against the closed
forms and on the arg-min; U-statistic unbiasedness (mean ≈ 0 and *negative*
individual estimates when the laws agree — the signature a plug-in V-statistic
would not show); symmetry and positivity; the `m < 2` refusal; finite gradients
through coincident points; that relay-rolling `K` segments with
`crn_segment_noise` slices reproduces the single full rollout to 1e-12; off-grid
and overlong-segment rejection; registry call-compatibility for all three
entries including the empty-list zero; and that gradients reach
`DiffusionHead.raw_bias`.

---

## 4. Recommendation

**Adopt `energy` as the default continuity term; keep `crn` as a synthetic-data
diagnostic; report `pointwise` only as a labelled baseline, alongside a
`mic_continuity_weight = 0` control.**

Reasons, in order:

1. `energy` is the only option that is simultaneously *correct* (minimised at
   the true law, verified), *usable on real data* (needs no access to the
   driving noise — one observed boundary state per IC suffices, via the energy
   score), and *hyperparameter-free* (unlike MMD's bandwidth or Sinkhorn's ε).
2. Its cost is a `P`× rollout whose wall-clock multiplier is small on GPU
   because the integrator is launch-bound at these batch sizes; the estimator
   itself is under 1% of the rollout.
3. `crn` is strictly better *as a measurement*: zero at the truth, zero
   Monte-Carlo noise, exact quadratic bowl around the true σ. Use it to isolate
   the shooting gap from the noise and to sanity-check that MIC helps at all.
   It cannot be the headline method — it is unavailable on measured data, and
   claiming otherwise would be a real error in the paper.
4. `pointwise` should not be silently retained. If it is kept for continuity
   with the deterministic table, it must be described as what it is: an L²
   shrinkage prior on the diffusion with an IC-dependent additive floor.

Two consequences the root agent should propagate:

- Any σ-recovery number produced with `mic_continuity_weight > 0` under
  `pointwise` is **downward biased by construction**, on top of the `sigma_rel`
  metric bias already recorded in commit c65b71c. `NN`/`PINN` (no MIC) are not
  affected; `MIC`/`MPINODE` are. That is a confound in the current σ comparison
  across methods, not just a scale error.
- The switch changes the units of the `cont` history channel (length, not
  length²) and its floor (removed). Existing `history.json` `cont` traces are
  not comparable across the switch.
