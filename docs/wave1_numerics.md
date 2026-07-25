# Wave-1 route C — numerics of the hand-written SDE integrator

Three measurements on `mpinode_sde.integrate.integrate_sde`, the fixed-step
Euler / Heun scheme the whole stochastic pipeline trains through. Nobody had
measured its convergence order or the gradient noise it produces.

Code:
- `stochastic/tests/test_numerics_order.py` — convergence + Itô/Stratonovich, as
  pytest assertions on the measured slopes (`-m "not slow"` runs in ~2.1 s;
  full file ~3.1 s).
- `stochastic/mpinode_sde/diagnostics.py` — `gradient_snr(...)`, plus a
  self-check at `python -m mpinode_sde.diagnostics` (~1.4 s).

Everything below is a smoke-scale measurement on CPU. Nothing here took more
than ~15 s; the real runs belong on the GPU.

---

## 1. Convergence order, measured

**Instrument.** Geometric Brownian motion `dz = mu z dt + sigma z dW`
(`mu=1`, `sigma=0.5`, `T=1`, `z0=1`), whose two exact solutions depend on the
driving path only through `W_T`:

```
Itô           z_T = z0 exp((mu - sigma^2/2) T + sigma W_T)
Stratonovich  z_T = z0 exp( mu           T + sigma W_T)
```

so the exact answer can be reconstructed from the **same** increments the
integrator consumed. `integrate_sde(noise=...)` takes raw standard normals
(scaled by `sqrt(dt)` internally), so increments are drawn once on the finest
grid and coarsened by summation `/sqrt(m)` (Higham's nested-grid scheme): every
step size drives the identical Brownian path. 8192 paths, float64 — this
measures the *scheme*, not float32 round-off.

Because the levels share a path, the fitted slopes are correlated across
levels; the error bar is a **bootstrap over paths** (150 resamples), not an OLS
residual, which would ignore that correlation.

**Weak error** is estimated as `E[phi(num) - phi(exact)]` under the common
path. That is exactly the weak error (difference of expectations = expectation
of the difference) at a small fraction of the variance of two independent MC
means.

**dt grid.** 1/16 … 1/1024 (7 levels).

| solver | strong `E|z_T^num − z_T^exact|` | weak, `phi(z)=z` | weak, `phi(z)=z²` |
|---|---|---|---|
| `euler` | **0.5406 ± 0.0036** | **0.9993 ± 0.0346** | **0.9846 ± 0.0304** |
| `heun`  | **1.0015 ± 0.0016** | **1.0024 ± 0.0016** | **1.0063 ± 0.0021** |

Euler's strong slope sits slightly above 1/2 because the `O(dt)` drift error is
still comparable to the `O(sqrt(dt))` noise error at these steps. Removing the
confound confirms the asymptote:

- driftless GBM (`mu=0`, same sigma): **0.4972 ± 0.0049**
- same `mu=1` scan pushed to `dt=1/4096` (9 levels): **0.528 ± 0.003**

Raw errors (mu=1 scan), showing the clean factor-2 halving for Heun:

```
dt          1/16      1/32      1/64      1/128     1/256     1/512     1/1024
euler  E|e| 1.17e-1   7.58e-2   5.03e-2   3.50e-2   2.45e-2   1.73e-2   1.21e-2
heun   E|e| 2.68e-2   1.33e-2   6.64e-3   3.31e-3   1.66e-3   8.28e-4   4.17e-4
heun   E[e] -2.63e-2 -1.30e-2  -6.47e-3  -3.23e-3  -1.62e-3  -8.07e-4  -4.07e-4
```

### Verdict on the docstring

`integrate.py` says Heun gives "order-2 deterministic" accuracy.

- **True as stated, misleading as read.** Order 2 is the *deterministic* order
  and is recovered only in the `g -> 0` limit. With the noise on, Heun is
  **strong order 1 and weak order 1** — an order-1 scheme, not an order-2 one.
- The real, measured justification for the `heun` default is still strong:
  it is **2× the strong order** of Euler and ~4–29× smaller absolute error at
  matched step (test `test_heun_beats_euler_at_matched_step` pins this at every
  level).
- Note the third row above: for Heun `E|e| ≈ |E[e]|`. The Heun error is almost
  entirely a **systematic bias**, not a random fluctuation — averaging more
  Monte-Carlo paths will not remove it, only a smaller `dt` will.

---

## 2. Itô vs Stratonovich

### The scheme's own reading — unambiguous

At `dt=1/512`, 32768 paths, `mu=1, sigma=0.5, T=1`:

| solver | measured `E[z_T]` | Itô mean `e^{mu T}` = 2.7183 | Strat mean `e^{(mu+sigma²/2)T}` = 3.0802 |
|---|---|---|---|
| `euler` | 2.7176 ± 0.0056 | **0.03 % off** | 11.8 % off |
| `heun`  | 3.0817 ± 0.0064 | 13.4 % off | **0.05 % off** |

The docstring's claim that Heun "reads the noise as Stratonovich" is
**confirmed**. Euler is Itô.

The gap is a property of `g`, not of `dt`. Measured `|z_heun − z_euler|` under a
common path when the step is cut 8× (T/64 → T/512):

| noise | gap at T/64 | gap at T/512 | ratio |
|---|---|---|---|
| multiplicative (GBM, `g = sigma z`) | 3.76e-1 | 3.63e-1 | **1.03 — plateau, a real gap** |
| additive (OU, `g = sigma`) | 1.90e-3 | 2.34e-4 | **8.09 — pure O(dt), no gap** |

This confirms `TrueDiagonalSDE`'s docstring exactly: `additive` is Itô ==
Stratonovich; `multiplicative` is not.

### How big is it at the repo's actual defaults?

Benchmark default: Lotka–Volterra, `sde_true_noise="multiplicative"`
(`g_i = sigma|z_i|`), `sigma=0.05`, `t_train=30`, `sde_dt=0.01`, `solver=heun`.

For diagonal `g_i = sigma|z_i|`, `0.5 g_i ∂g_i/∂z_i = 0.5 sigma² z_i`, so Heun
on `(f, g)` is *exactly* the Itô SDE with the extra drift `+0.5 sigma² z`.
Running Heun on `(f − 0.5 sigma² z, g)` with the **same** noise therefore gives
the Itô solution and isolates the gap with zero discretisation confound. 512
paths × 6 `test_ic_in` ICs, 3 seeds, float64:

| quantity | `sigma=0.05` (default) | `sigma=0.10` | `sigma=0.20` |
|---|---|---|---|
| MC-mean-path relative bias (time-RMS) | **0.36 % ± 0.01 %** | 0.95 % ± 0.01 % | 2.96 % ± 0.09 % |
| …at `t = 30` | 0.36 % ± 0.02 % | 0.70 % ± 0.12 % | 4.35 % ± 1.04 % |
| Hamiltonian tail bias `|H_strat − H_ito| / |H_ito|` | **0.061 % ± 0.011 %** | 0.183 % ± 0.031 % | 1.17 % ± 0.25 % |

Context for those numbers at `sigma=0.05`:

- The spurious drift `0.5 sigma² z` is **0.105 % of `|f_LV(z)|`** along a
  typical orbit (median; p90 0.136 %; 0.009–0.20 % across the 12 eval ICs).
- The noise itself inflates `E[H]` by **9.4 %** over `t=30`. The Itô/Strat
  contribution to that is 0.061 % — **~150× smaller than the effect it sits
  inside**.
- The MC noise floor of the repo's own evaluation (`sde_n_paths=32`) is
  **1.4 % at t=5 rising to 15 % at t=30** (relative std of the mean path).
  The bias is **4× to 40× below the metric's own noise** — it is not
  measurable by anything in the pipeline.
- Why so small on LV specifically: `dH/dt = ∇H·(f + eps z) = eps(delta x − gamma + beta y − alpha)`,
  and LV's time-averages are exactly the equilibrium (`<x> = gamma/delta`,
  `<y> = alpha/beta`), so the spurious drift is **H-neutral to first order**.
  Do not assume this carries to Lorenz-63 or FitzHugh–Nagumo.

**Verdict: "negligible" is justified — at `sigma=0.05`.** The number is
**0.36 % on the mean path and 0.06 % on the Hamiltonian**, both far under the
evaluation's own Monte-Carlo noise.

Two caveats that belong in the paper, not in a footnote:

1. **It is a claim about sigma, not about the scheme.** The spurious drift is
   exactly ∝ `sigma²`; it reaches 1 % of `|f_LV|` at `sigma ≈ 0.15` and 10 % at
   `sigma ≈ 0.49`. Any experiment that raises `sde_true_sigma` past ~0.15 is
   running a first-order modelling error, not a rounding one.
   `test_ito_bias_grows_steeply_with_sigma` (marked `slow`) pins the scaling.
2. **The physics prior and the data-generating process disagree by exactly this
   amount.** `physics_residual` pulls `f_theta` toward the *analytic* LV drift,
   while the Heun-generated targets are consistent with the Itô drift
   `f + 0.5 sigma² z`. At `sigma=0.05` that conflict is 0.1 % and invisible; it
   becomes a genuine bias floor on drift identification at larger `sigma`.

---

## 3. Gradient signal-to-noise

`gradient_snr` holds the parameters and the IC batch fixed, resamples the
Brownian noise `R` times, and reports

```
SNR      = ||E[grad]|| / mean_coord(std[grad])
snr_rms  = SNR / sqrt(n_params)     <- size-independent, use this across heads
```

split by head, because `||E[grad]||` grows like `sqrt(n_params)` and the two
heads have different parameter counts.

**Scale used (smoke, CPU).** `hidden=32, layers=2` drift (162 params),
`sde_hidden=16` diffusion head (84 params), `n_ic=8` ICs, horizon `t_end=2.0`
(not `t_train=30`), `sde_dt=0.01` (200 fine steps), LV,
`sde_true_noise="multiplicative"`, `R=32`, 3 seeds. Error bars are ±1 sd over
seeds. A 30-unit horizon backpropagated 32 times is minutes, not seconds — that
run belongs on the GPU.

### The headline: the loss decides whether the diffusion head trains

`sigma=0.05` (repo default), method `NN`:

| `cfg.sde_loss` | drift `snr_rms` | diffusion `snr_rms` | drift / diffusion |
|---|---|---|---|
| `em_nll` (default) | 120 ± 36 | **89 ± 14** | **1.3×** |
| `mse` (stage-0 mode) | 338 ± 82 | **0.27 ± 0.09** | **~1250×** |

Absolute magnitudes for the `mse` case make the mechanism concrete:

```
grad_norm_drift     3.76e+1    noise_drift     1.15e-2   snr_drift      3264
grad_norm_diffusion 8.09e-4    noise_diffusion 4.48e-4   snr_diffusion  1.81
```

Under pathwise MSE the diffusion head's mean gradient is `8e-4` against a
per-coordinate noise of `4.5e-4` — the signal barely clears the noise, and per
coordinate (`snr_rms = 0.20`) it does not clear it at all. **This is a concrete
mechanism for "the diffusion never trains."** The reason is structural: MSE
reaches `g_theta` only through the rollout's `g dW` term, and `pred − gt` is
dominated by the *target's* noise, which is independent of the model's `dW`, so
the expectation nearly cancels. `em_nll` reaches `g_theta` through
`var = g² dt` in the transition likelihood — a deterministic function of the
observed targets — and its diffusion SNR lands within 1.3× of the drift head.

This is direct numerical support for `em_nll` being the default, and it says
the `mse` mode should not be used for any experiment whose conclusion involves
`sigma_rel`.

At `sigma=0.3` the same pattern holds with everything scaled down (drift 19 ± 7
/ diffusion 14 ± 5 for `em_nll`; 53 ± 14 / 0.27 ± 0.09 for `mse`).

### Antithetic variates

Each Brownian block is paired with its negation and the two gradients averaged
into one sample; a sample then costs two rollouts, so the fair work-normalised
gain is `factor / sqrt(2)`.

| loss | head | raw SNR gain | work-normalised |
|---|---|---|---|
| `em_nll` | drift | **×17.3 ± 3.3** | ×12.2 |
| `em_nll` | diffusion | **×10.9 ± 1.9** | ×7.7 |
| `mse` | drift | **×23.2 ± 5.2** | ×16.4 |
| `mse` | diffusion | **×6.0 ± 1.2** | ×4.3 |

Large — and explicable: at `sigma=0.05` the gradient is nearly *linear* in the
Brownian increments, which is precisely the regime where negation cancels the
dominant (odd) part of the variance. The gain degrades as the noise grows, as
expected: at `sigma=0.3` it drops to ×3.3 (drift) and ×2.0 (diffusion) for
`em_nll`.

Two limits worth knowing before anyone wires this into the trainer:

- **It only cancels Brownian variance.** For `MPINODE` under `mse`, where the
  physics-residual collocation resampling dominates, the drift gain is
  **×0.92 — no gain at all** (and the drift `snr_rms` itself collapses from 338
  to 9.2 because the `pw=10` physics term dominates the gradient). Antithetic
  Brownian sampling is not a general variance reduction here.
- It halves the number of independent samples, so the same `n_repeats` buys a
  noisier std estimate. With `R=32` the reported SNRs carry ~13 % statistical
  uncertainty from the std estimate alone (~18 % for the antithetic case, 16
  pairs); the ±1 sd seed spread quoted above already dominates that.

---

## `diagnostics.py` public API

```python
from mpinode_sde.diagnostics import gradient_snr

gradient_snr(field, system, cfg=None, *,
             method="NN",          # NN | PINN | MIC | MPINODE (use_pinn only)
             n_ic=8,               # ICs, batched into the rollout's batch dim
             t_end=2.0,            # horizon (NOT cfg.t_train — this is a smoke tool)
             n_repeats=16,         # noise resamples; = rollouts, so //2 antithetic pairs
             antithetic=False,
             seed=0,
             device="auto") -> dict
```

Returns a flat dict:

```
snr_total, snr_drift, snr_diffusion              ||E[g]|| / mean_coord(std)
snr_rms_total, snr_rms_drift, snr_rms_diffusion  the above / sqrt(n_params)  <- compare heads with this
grad_norm_total, grad_norm_drift, grad_norm_diffusion
noise_total, noise_drift, noise_diffusion        mean per-coordinate std
n_params_total, n_params_drift, n_params_diffusion
n_samples, n_rollouts, antithetic
```

The loss mirrors `train_sde`'s **non-MIC** branch, honouring `cfg.sde_loss`,
`cfg.sde_true_noise`, `cfg.physics_weight` and `cfg.l1_reg`. `field` is an
`SDEField` at whatever parameters it currently holds, so the same call works at
init and mid-training.

Device-agnostic and CUDA-friendly: the IC batch is the batch dim of one
rollout, Brownian blocks are pre-drawn on CPU via a seeded `torch.Generator` and
passed through `integrate_sde(noise=...)` (the `evaluation._sde_ensemble`
pattern), and gradients accumulate as device tensors with a **single** host sync
at the end. The `n_repeats` loop stays a Python loop deliberately — they are
independent *backward* passes and cannot be collapsed into one without
`torch.func` machinery that the measurement does not need.

Edge case: `sde_loss="em_nll"` + `sde_true_noise="none"` + `method="NN"` is a
deterministic loss with no Brownian input, so the reported SNR is ~1e30 rather
than NaN. That is the correct answer, not a bug.

---

## Caveats

- All numbers are smoke-scale CPU measurements at the sizes stated above. The
  convergence orders are scheme properties and will not move; the SNR numbers
  are architecture- and horizon-dependent and should be re-measured at
  `hidden=128, layers=4, t_end=30` before they go in a paper.
- The SNR diagnostic fixes the IC batch, so it measures *Brownian* gradient
  noise. Per-epoch IC resampling (the MIC curriculum) adds variance on top and
  is not included.
- `ruff check stochastic` reports 50 **pre-existing** findings across the
  committed `stochastic/` files under ruff 0.16's expanded defaults (`I001`,
  `C408`, `RUF022`, `RUF100`, … in `__init__.py`, `training.py`, `systems.py`,
  `integrate.py`, `scripts/`, and the existing test suites) — fixing them would
  mean editing files outside this route's remit. The two files added here
  contribute **zero**:
  `ruff check stochastic/mpinode_sde/diagnostics.py stochastic/tests/test_numerics_order.py`
  → *All checks passed*.
