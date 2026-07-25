# Wave-2: CUDA throughput of the stochastic pipeline

Written on an Apple-Silicon box with **no CUDA**. Everything here is either
(a) measured on cpu/mps, (b) a static property of the code, or (c) explicitly
flagged as a CUDA-only claim that could not be measured. `stochastic/scripts/cuda_smoke.py`
exists so the CUDA-only half gets checked on the GPU box before any credit burns.

Baseline: `python -m pytest stochastic/tests deterministic/tests -q -m "not slow"
--ignore=stochastic/tests/test_anchors.py` → **191 passed** before and after.
Bit-parity of `train_sde` (parameter SHA-256, full loss history, `evaluate_sde`
scalars) verified **identical** across NN/MPINODE × {multiplicative+em_nll,
none+mse} against the pre-change source in a `git worktree` at HEAD.

## 1. Host synchronisation points

Every `.item()` / `float(t)` / `bool(t)` / `.cpu()` / `.tolist()` on a device
tensor drains the CUDA queue and serialises the pipeline. Counted by wrapping
`Tensor.{item,cpu,tolist,to,numpy}` and running 6 epochs on **MPS** (so
`self.device.type != "cpu"` isolates genuine device→host traffic), config
`multiplicative` + `em_nll`:

| method  | before | after | change |
|---------|--------|-------|--------|
| NN      | 19.3 D2H/epoch | 3.3 | −83% |
| MPINODE | 31.3 D2H/epoch | 4.0 | −87% |

### Removed

| site (HEAD) | what | fix |
|---|---|---|
| `integrate.py:46,47` (`sde_n_steps`) | `float(ts[0].item())`, `float(ts[-1].item())` | `_grid()` memo |
| `integrate.py:85,86` (`integrate_sde`) | same two, **per call** (≈6 calls/epoch) | `_grid()` memo |
| `integrate.py:95` | `ts.detach().to("cpu")`, **per call** | `_grid()` memo |
| `training.py:335` | `bool(torch.isfinite(total).detach().cpu())`, **every epoch** | folded into the scalar transfer |
| `training.py:302` | initial `best_state`: 13 separate `.cpu()` | `_cpu_state()`: one `cat`→`cpu`→unflatten |
| `training.py:382` | `best_state` on every improving epoch: 13 `.cpu()` | same |
| `training.py:411` | `ckpt_every` snapshot: 13 `.cpu()` | same |

`_grid` caches `(t0, n_steps, save_at, T)` as an attribute of the `ts` tensor —
it is a pure function of `(ts, dt)` and time grids are never mutated in place.
`training.py` also hoists the K MIC segment slices out of the epoch loop so the
same tensor objects (and therefore the same cache entries) are reused every
epoch: K reads/epoch → K reads/run.

### Kept, deliberately

- `training.py:370` — `torch.stack([total, d, p, c]).cpu().tolist()`, **1/epoch.**
  This is now the *only* sync in the epoch body and it also produces `finite`.
  The rollback guard cannot be made device-side: Adam's `exp_avg`/`exp_avg_sq`
  would still be advanced by a NaN gradient even at `lr=0`, so the skip has to
  be a host-side `if`. `math.isfinite(float32_value)` ≡ `torch.isfinite` on device.
- `training.py:279/287` — `_validate()`, **1 per `sde_val_every` epochs.** Needed
  for the `vmse < best_val` comparison that selects `best.pth`. Throttle with
  `cfg.sde_val_every`.
- `training.py:315-324` — `_cpu_state()`, 1 sync per improving epoch (was 13).
  Still writes `best.pth` on every improvement: that is crash-safety on a long
  GPU run and 1 sync + ~200 kB is not worth trading it away.
- `training.py:381-389,430` — `log_param_stats`, ~5 syncs per parameter. Opt-in
  diagnostic (`--full-logging`); left alone on purpose.

### Verified *not* to sync

`torch.nn.utils.clip_grad_norm_` (no `.item()`/`.cpu()` in its source; the clip
coefficient is computed with `torch.clamp` device-side), `opt.param_groups[0]["lr"]`
(host float from the Python scheduler), `l1_penalty` (device-side sum).

### Not fixed (outside this route's file scope)

- `evaluation.py` — 7 `.cpu().item()` per `evaluate_sde`. Called once per run, irrelevant.
- `integrate_ode` → torchdiffeq `dopri5`: the adaptive step controller syncs
  internally on **every step**. Only on the path where `cfg.sde_true_noise == "none"`
  (ground truth from the ODE). The benchmark default is `multiplicative`, which
  goes through `integrate_sde`, so this does not bite the headline runs — but it
  is the reason a `--noise none` run is disproportionately slow on CUDA.

## 2. The launch-bound fixed-step integrator

At `t_train=30, sde_dt=0.01` the rollout is a **3000-iteration Python loop**. Per
Heun step, eager: ~14 kernels for the drift MLP (4×`addmm` + 4×`tanh` + clamp),
×2 (predictor + corrector), ~12 for the diffusion head, ~12 for the update
arithmetic ≈ **40 launches/step ≈ 120 k launches/rollout**, on tensors of
128×128 floats. That is kernel-launch latency, not FLOPs.

**What changed.** The step body is now one function, `integrate.py::_make_step`,
and `integrate_sde` gained `compile_step` (default: on). On CUDA it is
`torch.compile`d once per `(field, solver, dt, mode)` and cached on the field;
off CUDA it is a plain closure, so cpu/mps stay bit-identical (verified). The
arithmetic is character-for-character the old inline loop.

The compile point **moved** from the two nets to the step:
`training.py` no longer calls `maybe_compile(field.drift/…)`. Compiling the
whole step lets inductor fuse the drift, the diffusion *and* the update
together, and avoids nesting `torch.compile` inside `torch.compile`. The other
callers of `field.f`/`field.g` (`em_nll_loss`, `physics_residual`) are single
large batched calls — FLOP-bound, nothing to win there. `maybe_compile` itself
is untouched (`baselines_extra.py` and `tests/test_device.py` still use it).

**Failure containment.** Compilation is lazy, so a broken toolchain (no C
compiler, unlinkable `libcuda.so.1` — both common in slim CUDA containers)
raises at *first call*, inside the training loop. `integrate_sde` therefore
wraps the rollout: on any exception from a compiled step it warns, demotes the
cached entry to eager permanently, and re-runs the rollout. The rollout is a
pure function of `(z0, noise)`, so the retry is exact. Worst case is "slower
than hoped", never a dead run.

**Not done, and why.** `mode="reduce-overhead"` (CUDA graphs) is what a
launch-bound loop actually wants — one graph launch instead of ~40 kernels —
but the loop keeps the outputs of earlier replays alive (they are saved into
the trajectory), which is exactly the case cudagraph-trees may bail on, and I
cannot run a single CUDA kernel here to find out. Default is therefore
inductor-only. `MPINODE_SDE_COMPILE_MODE=reduce-overhead` switches it, and
`cuda_smoke.py --bench-compile` times both so the choice is made from data.

**CUDA-specific claims I could not verify:** that compilation succeeds at all;
the actual kernel-count reduction; whether cudagraphs engage. Everything above
about kernel counts is a static count of the eager op sequence.

**Measured here (indicative only — CPU/MPS have no launch-latency problem, so
these numbers do *not* transfer):** eager rollout, 300 steps × batch 128,
width 128 → 114 ms on MPS, 121 ms on CPU.

**Remaining CUDA cost, not fixed.** Brownian increments are drawn on **CPU**
(`torch.Generator`, then moved to device) because the cross-device
reproducibility contract requires it. Measured: 5.3 ms for the full
`(3000,128,2)` block on this machine, ≈10.6 ms + ~6 MB H2D per MPINODE epoch.
On an H100 that is a double-digit percentage of a fast epoch. Fixing it means
drawing on a CUDA generator, which breaks bit-reproducibility across devices
and the seeded tests — a deliberate trade, not an oversight.

## 3. Batching

`evaluation.py::_sde_ensemble` already folds `n_paths` into the batch dim. ✔

**The MIC segment loop cannot be batched.** `training.py::_loss`:

```
seg_ic  = next_ic if k == 0 else next_ic.detach()
...
next_ic = seg_pred[-1]
```

Segment *k*'s initial condition is the (detached) **endpoint of segment k−1's
model rollout**. `detach()` cuts the gradient, not the value: the forward pass
is a strict sequential data dependency, so segment k's IC does not exist until
segment k−1 has been integrated. Stacking the K ICs into one rollout would
require substituting a value that is known up front — the true boundary state
`gt[t_s]` — which is a *different algorithm* (that value is what the continuity
loss penalises the endpoint against; using it as the IC would make the
continuity term identically zero). Verdict: **not batchable without changing
the method.**

What was done instead: the K per-segment grid analyses are hoisted so they cost
K device reads per *run* rather than per epoch, and the compiled step is shared
across all K segments (compiled once, keyed on the field).

## 4. TF32

**The path is taken.** `train_sde` calls `enable_tf32(device, cfg.tf32)` with
`cfg.tf32=True` by default. Verified on this torch (2.13): setting
`torch.backends.cuda.matmul.allow_tf32 = True` flips
`torch.backends.cuda.matmul.fp32_precision` to `"tf32"` and
`torch.get_float32_matmul_precision()` to `"high"` — the latter is what inductor
reads, so the compiled step inherits TF32 too. No deprecation warning is raised.
`cuda_smoke.py` prints this state so it can be confirmed on the box (`sm_80+`
required).

**Nothing needs forcing to fp32.** TF32 affects `matmul`/`addmm` only; every
numerically delicate step in the SDE pipeline is elementwise and stays fp32:

- `em_nll_loss`: `var = g²·dt + 1e-10`. With `g_min=1e-5`, `dt=0.1` the floor is
  `1.1e-10` — fp32 min normal is `1.2e-38`, so no underflow, and
  `log(2π·1.1e-10) ≈ −21.9` is comfortably in range. The division
  `residual²/var ≈ 1e4` is fine. All of this is elementwise.
- `DiffusionHead`: `linear1` is zero-init, so `raw ≡ raw_bias` exactly at init;
  TF32 on a zero matrix is exact. The low-noise-limit invariant survives.
- `hamiltonian`, `softplus`, `l1_penalty`: elementwise.

**Two hazards to be aware of (parity, not stability):**

1. **Physics-residual noise floor.** `f_true` (`LotkaVolterra.forward`) is pure
   elementwise → exact fp32; `f_θ` picks up TF32's ~1e-3 relative error. So
   `L_phys = MSE(f_θ, f_true)` has a floor of roughly `(1e-3·|f|)²`, i.e.
   ~1e-6 … 1e-4 for LV where `|f|` reaches ~10. **If a CUDA run's `phys` term
   plateaus around 1e-5 while a CPU run goes lower, that is TF32, not the
   optimiser** — set `cfg.tf32=False` to confirm.
2. **CUDA↔CPU comparability.** TF32's 1e-3 relative error on `f` enters the NLL
   through `mean = z + f·dt`; at `σ=0.05, dt=0.1` the residual scale is
   `σ√dt ≈ 0.016`, so the perturbation is ≲1 % of the residual. Loss curves and
   metrics from a TF32 CUDA run should not be expected to match CPU beyond
   ~2–3 significant figures. Not a problem for the science; it is a problem if
   anyone diffs the numbers.

## 5. The smoke script

```
python stochastic/scripts/cuda_smoke.py
```

Device/capability/TF32/fused-Adam/compile-mode report → 3 epochs of each of the
four SDE methods at **production width and solver step** (only `t_train` is cut)
with per-epoch timing → forced-NaN rollback-guard check → finite-metric check →
eager integrator timing. 11.4 s on MPS here; well under a minute on a GPU.
`--bench-compile` additionally A/Bs `default` vs `reduce-overhead` (opt-in
because cold inductor compilation is tens of seconds per graph). Exit code is
non-zero if any check fails.
