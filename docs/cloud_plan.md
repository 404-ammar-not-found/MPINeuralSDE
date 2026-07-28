# Cloud execution plan — £50, the §6 grid

**Status: proposal awaiting approval. Nothing in `scripts/cloud/` launches anything.**
Rewritten 2026-07-27 after an audit found the previous version's cost basis was void.
All prices carry their source and fetch date. Every throughput figure traces to a command
in this document.

**Superseded, do not cite:** the previous version derived per-run time from an Apple-MPS
figure of 0.52 ms/step and a "judgement factor of 1.5–3.0". Apple MPS has since been measured
at **5.8× slower than one CPU core** for this workload; the 0.52 ms/step figure came from a
dense batch-2048 MLP, which is not what this trains. Everything downstream of it — §2's
0.43–1.30 h/run, §5's concurrency table, §7's decision rule — was wrong. This version is
rebuilt from process-concurrency measurements, which are the ones that reproduced.

---

## 0. The verdict in five lines

- **The grid cannot be run at any price today.** `enumerate_cells()` produces **1,400 cells;
  `Cell.impl().implemented` is `False` for all 1,400** — every one of the six §6 data losses
  is in `sde/train.py::_NOT_IMPLEMENTED`, and `train_cell` raises `NotImplementedError` on
  each. This is a build blocker, not a budget one, and it is upstream of everything below.
- One run of the §6 cell's *shape* costs **1.45 h on one core** of this laptop (1.14 h
  training + 0.32 h evaluation). The previous plan's working figure was 0.5–1.5 h *on a GPU*,
  from a device since measured at 5.8× slower than one CPU core.
- On the only hardware where throughput has been measured, 1,400 runs cost
  **£119 on-demand CPU** and **£44 on spot**, ±35%.
- **Every GPU row in this document is unquotable.** There is no CUDA device on the measuring
  machine, so no GPU throughput exists — only GPU *prices*. The launch-bound argument says a
  cheap card should match an expensive one; it does not say what either delivers.
- **Verdict: UNRESOLVED, and one hour of rented pilot settles it.** See §7.

---

## 1. Scope: what the runner actually enumerates

§6 fixes the ablation grid and the baseline list. The brief's arithmetic gives 345 per
testbed:

| | count |
|---|---|
| physics anchors (none, drift, drift+diffusion-coupling, Fokker–Planck, martingale) | 5 |
| × MIC (off, on) | 2 |
| × data losses (F1 candidates) | 6 |
| = grid cells | **60** |
| × seeds (§8.4 floor) | 5 |
| = ablation runs per testbed | **300** |
| required baselines (§6) | 9 |
| × 5 seeds | **45** |
| per testbed total | **345** |

× 4 testbeds = 1,380. **The runner enumerates 1,400.** Measured:

```
$ .venv/bin/python -c "from mpinde.experiments.grid import enumerate_cells; \
                       print(len(enumerate_cells()))"
1400
```

The 20-run difference is small but it is the number that gets billed, so **1,400** is used
throughout. A plan costed against a count the runner does not produce is off before it starts.

**1,400 is a floor, not a ceiling.** Not included, and both are required by the brief:

- §5: *"Report a `Δt` sweep and a noise-amplitude sweep on Tier 1 at minimum."* At 4 Δt values
  and 4 σ values × 3 methods × 5 seeds that is **+120 runs → 1,520**.
- §9: *"re-run at finer step size and a different solver"* for the discretisation-artefact
  check. Mostly re-**evaluation**, not re-training — but §2 shows evaluation is not cheap.
- §8.7: losing, diverged and NaN'd runs stay in the ledger and still consumed compute.

### 1.1 The blocker that precedes cost

```
$ .venv/bin/python -c "
from mpinde.experiments.grid import enumerate_cells
c = list(enumerate_cells())
print(len(c), sum(x.impl().implemented for x in c))"
1400 0
```

`sde/train.py::_IMPLEMENTED` is `data_loss=("pathwise_mse",)`,
`continuity_loss=("pointwise",)`, `physics_anchor=("drift",)`. The grid's six data losses are
`em_nll, elbo, gan, mmd, sig_kernel, sinkhorn` — **none implemented**, and `pathwise_mse` is
not among them. `train_cell` refuses to substitute (correctly: a substituted objective makes
the ledger row name a loss that was never optimised).

**Consequence for costing:** the only thing that can be timed today is the run *shape* with
`pathwise_mse` substituted. Every number in §2 is therefore a **lower bound**, and not by a
small margin — `sinkhorn`, `mmd`, `sig_kernel` and `gan` are at least quadratic in the path
batch that `pathwise_mse` reduces in linear time, and `elbo` adds an encoder network.

---

## 2. What one run costs — measured, on the config the runner runs

The previous version of this file timed nothing; this section is a measurement.

```
$ .venv/bin/python scripts/probe_throughput.py --mode grid --device cpu \
      --threads 1 --epochs 20,40,80 --repeats 2 --out probe_grid.json
```

`--mode grid` builds its config with `probe_throughput.grid_config`, which calls
`exp3_full.run_config(min(enumerate_cells(), key=priority))` — the first cell the sweep would
train — and overrides only the two unimplemented objectives. That matters more than it
sounds. An earlier probe used a hand-written config whose marginal cost is ~0.54 s/epoch
against this cell's 1.349 — **2.5× out on the term that gets multiplied by 3000**:

| field | earlier probe | §6 cell | cost consequence |
|---|---|---|---|
| `sde.weighting` | `fixed` | **`gradnorm`** | one backward **per loss term**, not one |
| `sde.physics_anchor` | none, `f_phys=None` | `drift`, `f_phys=system` | extra field evals |
| `core.out_wrapper` | `clamp` | `softclamp` | no identity fast path |
| `core.ic_sampler` | `uniform` | `mic` | log-uniform half of the batch |
| `snr_every` | `0` (off) | trainer default | ~10 SNR diagnostics per run |

### 2.1 Raw timings

```
$ tail -6 probe_grid.log
  grid E=  20  wall=   65.18s  cpu=   63.95s  load=5.1
  grid E=  20  wall=   67.07s  cpu=   64.23s  load=6.9
  grid E=  40  wall=   93.20s  cpu=   91.10s  load=7.0
  grid E=  40  wall=   90.68s  cpu=   88.20s  load=7.2
  grid E=  80  wall=  145.83s  cpu=  140.00s  load=8.7
  grid E=  80  wall=  146.26s  cpu=  139.65s  load=6.0
grid[cpu] 1.349 s/epoch (+/-0.094 contention), fixed 37.6s, max resid 1.0% |
          cpu 1.265 core-s/epoch | load 6.0 -> 68.1 min wall at 3000 epochs
          (LOWER BOUND: {'data_loss': 'pathwise_mse', 'continuity_loss': 'pointwise'} substituted)
```

**The machine was not quiet** — 1-minute load average 5.1–8.7 on 12 cores, other agents
running. Repeats are reduced by the **minimum**, not the mean: contention is a strictly
one-sided error (a neighbour can only make a run slower), so the sample minimum is the best
available estimate of the uncontended cost, and the max−min spread (±0.094 s/epoch, ±7%) is
reported rather than hidden. `n_params = 38,148` — the 33,666 quoted everywhere for this model
is the drift alone; the diffusion head adds 4,482.

### 2.2 The fitted cost line

Three epoch counts, not one, and least-squares rather than a two-point subtraction:
a two-point fit has **zero residual by construction** and therefore cannot report that it is
wrong. That is how the previous model's negative setup time survived — a superlinear `t(E)`
was silently absorbed into the slope with nothing to flag it.

```
t_train(E) = 49.8 s  +  E × 1.349 s        max residual 1.0%
```

The intercept is **49.8 s**, not the 37.6 s the log above prints. The log times `train` inside
one interpreter; 49.8 s comes from the `--mode procs` N=1 fit, whose unit of work is a whole
OS process and therefore includes the ~12 s of interpreter startup and torch import a sweep
pays *per run*. The larger, per-process figure is the one the cost model uses (§3.3).

All epoch counts are ≥ 20 on purpose. `train` sets `snr_period = max(1, epochs // 10)`, so
the SNR diagnostic fires ~10 times at **any** budget above 10 and its cost is *fixed*, not
per-epoch — below 20 the count varies point to point (8 at E=8, 12 at E=24) and pollutes the
slope with a term that is neither. Above 20 it lands cleanly in the intercept, which is where
a 3000-epoch extrapolation needs it. **This is the trap that matters:** a naive `wall/epochs`
at 24 epochs charges ~40 s of fixed cost to the slope and then multiplies it by 3000.

At the grid's `epochs = 3000`:

```
training  3000 × 1.349 s  + 49.8 s = 4097 s  = 1.14 h
```

### 2.3 Evaluation is not a rounding error

```
$ .venv/bin/python scripts/probe_throughput.py --mode eval --device cpu --threads 1
eval[cpu] one §6 evaluation rollout: 1137s projected (17.8s measured at 1/64 paths),
          16384 paths x 30000 steps, 3.9 GB if materialised whole
```

`EvalConfig` defaults are `n_paths=512 × n_ics=32 = 16,384` paths over `t_long=30` at
`dt_eval=1e-3` = 30,000 sequential steps. That is **28% on top of training**, and it
is a floor three times over:

1. **Rollout only.** No metric is computed on the trajectory. `EvalConfig.n_bootstrap` is
   **1,000** resamples for the seed-level CI, and the distributional axis contains a
   Wasserstein-2 estimate which is superlinear in sample count. Neither is in the 1,137 s.
2. **One evaluation per run.** §9's discretisation check needs a second at a finer `dt_eval`.
3. **A drift-only stack, not `MPINeuralSDE`** — the cheapest field of that shape.

It also materialises **3.9 GB** in one tensor if the trajectory is kept whole. Chunk it.

The previous version of this document put evaluation at "~8% of a training run, nearer 3% in
time". It is 28%.

**So one run, alone on one core:  5234 s = 1.45 h.**

---

## 3. Which device — what is measured, and where the measurement stops

### 3.1 The workload is launch-bound. This part is measured, not derived.

The model is **38,148 parameters** — a 33,666-parameter drift at
`state_dim=2, hidden=128, layers=4` plus a 4,482-parameter diffusion head — stepped
**sequentially** by Euler–Maruyama for `(t1-t0)/dt = 1000` steps per rollout. Each step is a
handful of kernel launches on tensors of a few hundred floats. Three measurements say the wall
clock is set by launch count rather than FLOPs:

| observation | measured | what it proves |
|---|---|---|
| Apple MPS, unpacked, vs one CPU core | **5.6–5.8× slower** | an accelerator that loses to one core is paying pure launch latency |
| 32 configs folded into one MPS batch | **1.36× the time of one** (23.6× throughput) | 32× the arithmetic is ~free; the time was never arithmetic |
| 8 torch threads vs 1 | same wall clock, **2.0× the core-seconds** | the tensors are too small to amortise thread sync |

The MPS row deserves its own note, because the headline "4.09 vs 0.709 s/epoch" compares two
*different* loops — `--mode pack` on MPS against `train` on CPU — and a device comparison built
from two different pieces of code is not a device comparison. The like-for-like figure is the
same `pack` loop at N=1 on both devices:

```
$ .venv/bin/python scripts/probe_throughput.py --mode pack --device cpu --threads 1 \
      --n 1 --pack-epochs 8 --quiet
  pack[stacked] N=  1    0.729s/epoch    729.2ms/epoch/config
```

**4.09 s/epoch on MPS against 0.729 on one CPU core — 5.6×**, same code, and the conclusion is
unchanged. That 0.729 also lands within 3% of `train`'s own 0.709 on the probe config, which is
the calibration that makes the whole `pack` curve evidence about `train` rather than about
itself.

The previous version derived this from published fp32 TFLOP/s and an assumed 3–10 µs launch
cost. The derivation reached the right conclusion; it is replaced here by measurements because
a derived number cannot be checked and a measured one can.

**Consequence: never pay the H100 premium.** At equal throughput it is 8.5× a community 4090
(§4). The predecessor repo's "A100 ≈ H100" is the same signature.

### 3.2 The 23.6× is real and **unreachable**. It is not in any number in this plan.

Batch packing genuinely delivers 23.6× on MPS, and the previous version of this document used
that as its headroom argument. It should not have:

```
$ grep -rn "StackedSDE\|baddbmm" src scripts | grep -v probe_throughput
$ echo $?
1                                              # no hits anywhere outside the probe
$ grep -n "ProcessPoolExecutor" src/mpinde/experiments/exp3_full.py
142:from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
958:    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as pool:
```

`StackedSDE` exists only in `scripts/probe_throughput.py`. The runner uses one OS process per
run. Wiring packing into `exp3_full` is a real project — and before anyone starts it, note
that bit-identity of packed vs solo has been verified **only for a single drift forward pass
at N=2 under `no_grad`**. Never a diffusion evaluation, never a backward pass, never an
optimiser step, never a whole run. A packed sweep needs run-level equivalence evidence first.

**A plan resting on unreachable throughput is worse than a plan with less headroom.** The
tables below use process concurrency, which is what the runner does.

### 3.3 Process concurrency — the number the plan rests on, and it did *not* reproduce today

```
$ .venv/bin/python scripts/probe_throughput.py --mode procs --device cpu \
      --threads 1 --n 1,12 --epochs 20,40,80 --repeats 1
```

```
  procs N=  1 E=  20  wall=   75.24s     3762ms/epoch/config (incl fixed)  load=6.5
  procs N=  1 E=  40  wall=   94.66s     2367ms/epoch/config (incl fixed)  load=6.0
  procs N=  1 E=  80  wall=  145.48s     1818ms/epoch/config (incl fixed)  load=6.1
  procs N= 12 E=  20  wall=  161.67s      674ms/epoch/config (incl fixed)  load=28.6
  procs N= 12 E=  40  wall=  190.91s      398ms/epoch/config (incl fixed)  load=41.3
  procs N= 12 E=  80  wall=  330.43s      344ms/epoch/config (incl fixed)  load=30.0
  procs N=  1   1184.9 ms/epoch/config  speedup  1.00x  efficiency  100%  resid 2.7%
  procs N= 12    242.4 ms/epoch/config  speedup  4.89x  efficiency   41%  resid 9.1%
```

The `ms/epoch/config (incl fixed)` column is the naive `wall / N / E` divide and is printed
only so the trap is visible: it falls from 3762 to 1818 across a single N as the fixed cost
amortises. The two summary rows are the **fitted marginal** figures, which do not move with E.
That difference is the whole reason this mode fits a line instead of dividing.

**This measurement does not settle the question, and saying so is the point.** The N=1 rows
were taken at load ~6 and the N=12 rows at load 28–41 — other agents arrived mid-sweep — so
the ratio compares *one* process against ~6 competitors with *twelve* against ~30. That is a
property of the afternoon, not of the hardware.

| source | speedup at N=12 | conditions |
|---|---|---|
| prior measurement | 7.66× | quiet machine, probe config, flat N=12→32 |
| prior, independent reproduction | 7.45× | quiet machine, 91 ms/epoch/config |
| **this sweep, today** | **4.89×** | load 28–41 during the N=12 rows, 9.1% fit residual |

**1.52× spread on the single most important multiplier in the model.** `costing.py` therefore
carries 7.45× (the lower of the two quiet-machine figures) with a **±35% band whose low end is
today's 4.89×**. Widening the band until it is honest is the correct outcome here; a tighter
number would be false precision. The N=1 slope also came out 1.185 s/epoch against the
in-process 1.349 — a 14% disagreement, inside the same contention band, and the reason the
per-epoch figure is quoted to three digits and not five.

The fixed cost splits cleanly and usefully: 49.83 s per process at N=1 against 37.60 s
in-process. The 12.2 s difference is interpreter startup plus torch import, which a sweep pays
once per run — so `costing.py` uses **49.83 s**, and the affine fit is what keeps it from being
multiplied by 3000.

**12 is the saturation process *count*, not the saturation *throughput*.** Four of this
laptop's twelve cores are efficiency cores. Dividing a serial run time by 12 books a
1.61× discount the hardware does not give — and that is exactly the bug the previous
`costing.py` shipped: two models in one file, one using the measured speedup and one assuming
linear, disagreeing by 1.56× on the same grid. There is now one `Basis` in `costing.py` and a
self-test that fails if the two ever diverge again.

**This efficiency is the number most likely to be different on the rented box.** A uniform
16-vCPU Graviton instance has no efficiency cores; it may scale better. Its per-core speed
against an Apple P-core is also unmeasured. Both directions are open, which is why the band in
§5 is wide.

---

## 4. Prices — verified, dated, one FX rate

FX: **£1 = $1.3348**, xe.com mid-market, 2026-07-27 07:03 UTC. **£50 = $66.74.**
One rate, used everywhere. The previous version used 1.3357 here and `costing.py` used
1.3308 — a 0.4% inconsistency that made two documents disagree about the same purchase for no
reason.

### 4.1 Verified — each read individually off the provider's own page, 2026-07-27

| unit | $/h | source |
|---|---|---|
| RunPod RTX 4090, Community | **0.34** | runpod.io/pricing |
| RunPod L4 24GB, Secure | 0.39 | runpod.io/pricing |
| RunPod RTX 3090, Secure | 0.50 | runpod.io/pricing |
| RunPod RTX A5000 24GB, Secure | 0.27 | runpod.io/pricing |
| RunPod RTX 4090, Secure | 0.69 | runpod.io/pricing |
| RunPod A100 80GB PCIe, Secure | 1.39 | runpod.io/pricing |
| RunPod H100 80GB PCIe, Secure | 2.89 | runpod.io/pricing |
| RunPod H100 SXM, Secure | 2.99 | runpod.io/pricing |
| **AWS c7g.4xlarge (16 vCPU Graviton3), on-demand** | **0.58** | instances.vantage.sh/aws/ec2/c7g.4xlarge |

`c7g.4xlarge` is priced as a **real instance size**. The previous costing module priced a
12-vCPU Graviton by interpolating `c7g.large × 6`; AWS sells 8 or 16 vCPU, not 12, so that row
priced a machine that cannot be rented.

### 4.2 Unverified — carried, but not spent against

| unit | $/h | claimed source | why unverified |
|---|---|---|---|
| AWS c7g.4xlarge spot | 0.213 | vantage.sh spot column | a rolling cross-region average, not a us-east-1 quote at rental time |
| Vast.ai RTX 3090 interruptible | 0.131 | computeprices.com | third-party aggregator; Vast interruptible is a **bidding** market, so the listed price is a *maximum* and the clearing price is unobservable without an account |
| RunPod Community A5000 | 0.16 | previous version of this doc | not on runpod.io/pricing as fetched today (Secure A5000 is 0.27) |
| Salad / Theta / Novita 4090 | 0.20 / 0.23 / 0.33 | getdeploying.com | aggregator, not the provider |
| Lambda A100 / H100 | 1.99 / 4.29 | lambda.ai | not re-fetched today |

**Any row in 4.2 that decides the answer must be verified in the provider's console before
the money is committed.** They are listed so the shape of the market is visible, not so a
budget can be built on them.

### 4.3 Storage and egress — priced, because a paused box still bills

The previous version asserted "residual storage is pennies a day" with no figure. It is not
pennies, and the direction is the opposite of the one the plan assumed:

| item | RunPod list, 2026-07-27 | note |
|---|---|---|
| pod volume, **running** | $0.10/GB/mo | |
| pod volume, **idle (stopped)** | **$0.20/GB/mo** | **double the running rate** |
| container disk | $0.10/GB/mo | |
| network volume < 1 TB | $0.07/GB/mo | survives instance destruction |
| egress / ingress | not listed on the pricing page | **verify before assuming free** |

**This inverts §6's resume story.** The plan's whole interruption argument is "a pause is
cheap because the disk survives" — and a stopped RunPod pod bills its disk at *twice* the
running rate. A 50 GB volume idle for a week is $2.33 ≈ £1.75, **3.5% of the £50 budget for
doing nothing**. A month of forgetting to destroy it is $10 ≈ £7.49, **15%**.

Two consequences, both cheap:
- keep the volume small — the working set is a ~2 MB `git archive` plus `runs/` at ~135 KB of
  weights per run, so 1,400 runs is well under 1 GB; the `.venv` is the only bulky item;
- `ctl.sh kill` already tells you to destroy the instance provider-side. §9 now says why in
  money.

---

## 5. The cost table

One throughput basis: `costing.MEASURED_CPU`, the §2/§3.3 measurement, and nothing else.

```
runs/h per unit  =  3600 × concurrency_speedup / (fixed + E × per_epoch + eval)
```

```
1.349 s/epoch × 3000 + 49.8 s fixed + 1137 s eval = 5,234 s = 1.45 h solo
7.45× at 12 processes                             = 5.12 runs/h per 12-core unit
1,400 runs                                        = 273 h  (band 202–420 h at ±35%)
```

| unit | $/h | £ central | £ band (±35% throughput) | vs £50 |
|---|---|---|---|---|
| AWS c7g.4xlarge spot, 16 vCPU | 0.213 | **44** | 32–67 | **OVER** at the pessimistic end; rate **unverified** |
| RunPod RTX 4090 Community | 0.340 | 70 | 52–107 | OVER |
| RunPod L4 24GB | 0.390 | 80 | 59–123 | OVER |
| **AWS c7g.4xlarge on-demand, 16 vCPU** | **0.580** | **119** | 88–183 | **OVER, 2.4×** |
| RunPod A100 80GB PCIe | 1.390 | 285 | 211–438 | OVER |
| RunPod H100 80GB PCIe | 2.890 | 592 | 438–910 | OVER |

Read the H100 row against the 4090 row: **£592 against £70, 8.5×, to deliver by §3.1 the same
throughput.** That is the one decision this table settles on its own, and it does not depend on
the absolute number being right — only on the two rows sharing it.

The GPU rows quote **CPU throughput at a GPU's price**. They are a statement about relative
prices under the launch-bound hypothesis, *not* a quote. `probe_throughput.py --mode procs` on
the rented card is what turns one of them into a number.

**Sensitivity — the two levers that actually move this**, at the measured throughput:

| change | h/run solo | runs/h | total h | £ spot (0.213) | £ on-demand (0.58) |
|---|---|---|---|---|---|
| **as planned** — 3000 epochs, 1,400 runs | 1.45 | 5.12 | 273 | 44 | 119 |
| epochs 3000 → 2000 | 1.08 | 6.90 | 203 | 32 | 88 |
| epochs 3000 → 1500 | 0.89 | 8.35 | 168 | 27 | 73 |
| epochs 3000 → 1000 | 0.70 | 10.58 | 132 | 21 | 58 |
| **R1** — 1,400 → 730 runs | 1.45 | 5.12 | 142 | 23 | 62 |
| **R2** — 730 → 580 runs | 1.45 | 5.12 | 113 | 18 | 49 |
| **R3** — Tier 1 only, 350 runs | 1.45 | 5.12 | 68 | 11 | 30 |

`epochs` is the largest single lever in the plan and the only one that costs nothing to pull if
the loss curve supports it. **Have the pilot log the full loss curve.**

---

## 6. Interruption — what it costs, corrected

On a marketplace interruptible instance, an interruption is a **pause**, not a destroy: the
container stops and the disk survives (vast.ai/article/Rental-Types, 2026-07-27). Cost of one
interruption, at C concurrent runs and a 100-epoch checkpoint interval (3.3% of a run):

| component | cost |
|---|---|
| training since last checkpoint | ≤ 0.033 × C × t_solo |
| restart: image + `pip install -e .` + repo untar | ~3–5 min of billed compute |
| **disk while paused** | **$0.20/GB/mo, i.e. 2× the running rate** (§4.3) |
| your attention | the real cost |

At C = 12 and t_solo = 1.45 h, one interruption loses ≤ 0.58 compute-hours plus
restart. The compute part is small. **The disk part is the one the previous version missed, and
it accrues whether or not you are interrupted again** — it is a function of wall-clock calendar
time in the paused state, not of interruption count.

**This is only true because the runner checkpoints and resumes.** If it does not, an
interruption costs `C × t_solo` and interruptible stops being worth the discount. `--resume` in
`RUN_CMD` is load-bearing, not decorative.

---

## 7. The honest verdict

**Can 1,400 runs be done for £50?**

**On measured throughput: no, at every rate that has been verified.**

| | needed | measured | gap |
|---|---|---|---|
| runs/h for £50 on c7g spot ($0.213) | 4.47 | **5.12** | fits centrally, **not** at −35% |
| runs/h for £50 on c7g on-demand ($0.58) | 12.17 | **5.12** | needs **2.4×** |

Precisely:

- **Full scope, on-demand CPU: OVER by 2.4×.** £119 central, £88 at the *optimistic* end of the
  band. It does not fit anywhere in the band.
- **Full scope, spot CPU: £44 central, £32–67.** Fits at the central estimate and does not fit
  at the pessimistic one — and the spot rate is *unverified* (§4.2). Calling this "it fits"
  would be reporting one end of a band as a result.
- **Full scope on any GPU: unquotable.** No CUDA throughput exists. The £70 shown for a
  community 4090 is *this laptop's CPU throughput priced at a 4090's rate* and means nothing
  until someone runs `--mode procs` on the card.
- **And none of it is executable today** (§1.1): 0 of 1,400 cells are implemented.

**So the verdict is UNRESOLVED, and the residual uncertainty is named, bounded and cheap to
remove.** Three unknowns, in order of how much they move the answer:

1. **Concurrency on real hardware.** 4.89× vs 7.45× is a 1.52× spread (§3.3) and is most of
   the ±35%. One rented hour measures it.
2. **Per-core speed, Graviton3 vs Apple.** Entirely unmeasured. Same rented hour.
3. **The real objective's cost.** `pathwise_mse` was substituted; the six §6 losses are all
   dearer, several superlinearly (§1.1). Measurable for free on this laptop the moment one of
   them exists.

**What would make it fit, in order of cheapness:**

| lever | new total | fits £50? | cost to the paper |
|---|---|---|---|
| epochs 3000 → 1500, **if the loss curve supports it** | £27 spot / £73 on-demand | spot yes | none, if justified by evidence |
| R1 (Tiers 2 and 4 as confirmations) | £23 spot / £62 on-demand | spot yes | one second-order claim |
| R1 + epochs 1500 | £12 spot / £31 on-demand | **both** | as above |
| R3 (Tier 1 only) | £11 spot / £30 on-demand | both | single-testbed paper |

The top row costs nothing but a convergence curve, which the sanity run produces on this
laptop for free. **Measure that before cutting any science.**

### 7.1 Ranked scope reductions, with what each costs the paper

Ordered by compute saved per unit of damage.

**R0 — implement one data loss and run Tier 1 only.** Not a reduction of an executable plan;
it is the only executable plan that exists today (§1.1). Everything below assumes R0 is done.

**R5 — cut epochs from 3000.** Promoted to the top because it is the largest lever (§5) and it
is free if the evidence supports it. Currently unmeasured: nobody has a convergence curve. If
the loss is flat after 1,200 epochs this is a 2.5× saving that dominates every structural cut
below. **Have the pilot log the full loss curve so this is decided on evidence.**

**R1 — Tiers 2 and 4 become headline confirmations, not full grids.** 1,400 → **~730 runs**.
Tiers 1 and 3 keep the full 60-cell grid at 5 seeds; Tiers 2 and 4 run only
`{MPINDE, best baseline, structured oracle} × 5 seeds`.
*Cost to the paper:* you can still write "the headline result replicates on multiplicative
noise and on a stochastic limit cycle" — the claim a reviewer actually probes. You lose "the
*ablation structure* replicates across testbeds", a second-order claim.
*Why this is first among structural cuts:* §5 of the brief already ranks Tiers 2 and 4 as
"strengthen the paper", against Tiers 1 and 3 which are "required".
**Keeps every reported comparison at 5 seeds — §8.4 is not touched.**

**R2 — reduce the Tier-3 data-loss axis from 6 to 3.** ~730 → **~580 runs**. Tier 1 keeps all
6; Tier 3 carries the 3 that Tier 1 identified as live.
*Cost:* weakens F1 (data-loss family) conclusions specifically.
*Hygiene warning:* picking "the 3 that won on Tier 1" is selection on results. It must be
pre-registered as *"the 3 selected by Tier-1 validation ICs"* before Tier 3 runs, and Tier 3
reported as confirmatory (§8.2, §8.3). Otherwise it is contamination.

**R3 — Tier 1 only.** **350 runs.** §5's stated minimum plus the Δt and σ sweeps.
*Cost:* single-testbed paper. Reviewers will ask whether the result is a property of the
double well. Real damage, but a complete honest single-testbed paper beats four half-done ones.

**R4 — cut seeds below 5.** **Rejected, not ranked.** §8.4 makes a sub-5-seed comparison
unreportable: it would save money by producing numbers that cannot go in the paper. If the
budget forces a choice between fewer testbeds and fewer seeds, it is always fewer testbeds.

---

## 8. Data hygiene and provenance

### 8.0 — the blocker

**`mpinde/` is untracked in git.** Measured 2026-07-27:

```
$ git -C /Users/ammarnagri/Documents/GitHub/MPINeuralODE status --short
 M .gitignore
 M CLAUDE.md
?? RESEARCH_BRIEF.md
?? mpinde/
$ git -C ... ls-files mpinde     # empty
$ git -C ... rev-parse --short HEAD
3e5d737                          # the predecessor package; contains none of mpinde/
```

§8.1 requires every reported number to trace to a committed run directory carrying config, git
SHA, seed and raw output. Today the only SHA available is `3e5d737`, which describes the
*predecessor* repo and none of the code that would run. `RESULTS_LEDGER.md` already flags this
as **G17** and records its gate rows as `3e5d737-dirty`.

**Consequence: not one rented hour should be bought before `mpinde/` is committed.** Spending
£50 to produce 1,400 rows that are inadmissible under §8.1 is the single most expensive mistake
available here. `ctl.sh push` therefore **refuses to ship a dirty or untracked `mpinde/`**
unless `ALLOW_DIRTY=1` is set explicitly, and says why.

### 8.1 — what goes up

`git archive HEAD -- mpinde scripts`, a tarball of a **committed SHA**, never an rsync of the
working tree. The SHA is written to `$WORK/state/GIT_SHA` and stamped into every heartbeat, so
the box can always be asked "what code are you running" and answer with something the ledger
can name. Total ~2 MB.

Not uploaded: `runs/`, `.venv/`, `__pycache__`, any dataset (there is none — targets are
generated on the fly from the systems, seeded by `cfg.seed`).

### 8.2 — what lives on the box

Everything under `$WORK` = `/workspace`, which is the persistent volume on both Vast.ai and
RunPod and **survives an interruptible pause** — at the idle disk rate of §4.3. That is the
whole resume story; putting checkpoints anywhere else silently converts a cheap interruption
into an expensive one.

```
/workspace/
  mpinde/               git archive of the SHA
  .venv/                built once, survives restarts
  runs/<config_hash>/   config.json, meta.json, metrics.json, checkpoints  (core.ledger layout)
  runs/RESULTS_LEDGER.cloud.md
  state/GIT_SHA STATUS.json {DONE,ERROR,BUDGET}.json ABORT
```

Keep this volume small: at ~135 KB of weights per run, 1,400 runs is under 200 MB, and the
`.venv` is the only bulky item. Volume size is a monthly bill that keeps running while paused.

### 8.3 — what comes back

`ctl.sh pull` rsyncs `runs/` down. Incremental, so pulling mid-flight is cheap and safe — pull
often, not only at the end. There is no reason to leave results on a stranger's machine
overnight, and every reason not to: the disk bills either way.

### 8.4 — how the ledger reconciles across machines

`core/ledger.py::_append_row` appends markdown rows to a single file, and `open_run` takes a
`ledger=` argument. Two machines appending to the same `RESULTS_LEDGER.md` is a guaranteed git
conflict, so:

- the cloud runner passes `ledger=runs/RESULTS_LEDGER.cloud.md` — **one ledger file per box**;
- `ctl.sh reconcile` appends that file's data rows to the master `RESULTS_LEDGER.md`.

This is safe *because* of §8.7: rows are append-only and never edited, each row is keyed by its
own run directory, and row order carries no meaning. Concatenation is therefore the complete
merge algorithm — no new code, no merge tool, and no way for a losing row to disappear in a
conflict resolution. Commit `runs/` and the reconciled ledger **in the same commit**, so the
git SHA that names the runs also names the ledger that indexes them.

Two provenance points to watch:

- The `git_dirty` flag `core/ledger.py` records is computed **on the box**, from the extracted
  archive. `git archive` output is not a git repository, so `git_provenance()` will report
  unknown → dirty. Either ship `.git` (bigger, simplest) or have the runner read
  `$WORK/state/GIT_SHA`. **This is a real gap and it belongs to the runner agent.**
- Multiple boxes must not run the same `(config_hash, seed)`. The manifest split is the
  runner's job; noted here so it does not fall between agents.

---

## 9. Kill switch and spend alarm

Four layers, ordered by how little they depend on the user being awake.

**1 — Hard deadline on the box (the only one that matters).** `bootstrap.sh` converts
`BUDGET_GBP` into hours at the configured rate and runs the entire job under
`timeout --signal=TERM --kill-after=120 ${BUDGET_SECS}s`, then powers off unconditionally.
**Runs are checkpointed, so hitting the deadline costs one checkpoint interval, not the batch.**
This bounds spend whether or not the laptop is open, whether or not ssh works, and whether or
not the runner has hung. A rate that resolves to under 60 seconds is refused rather than run —
a fat-fingered `RATE_USD_PER_HOUR` should stop the box, not start it forever.

**2 — Spend alarm.** Every heartbeat writes `spent_gbp = elapsed × rate / fx` into
`STATUS.json`. `ctl.sh watch` renders a progress bar and rings the terminal bell past 80%:

```
2026-07-27T14:03:11Z  training  [########............] GBP 6.12/15.00 (41%)  46.7h  sha=a1b2c3d4
```

The rate is typed into `config.env` from the instance card at rental time — no billing API, no
provider SDK, and the alarm is only as honest as that one number.

**The alarm counts compute only.** It does not see storage. §4.3: a stopped pod bills its
volume at $0.20/GB/mo, so `spent_gbp` under-reports whenever the box is paused rather than
destroyed. Reconcile against the provider's billing page, not against `STATUS.json`.

**3 — `ctl.sh abort`.** Graceful: touches `$WORK/state/ABORT`, runner finishes the run in
flight, syncs, powers off. Use when the answer is already visible and the rest is waste.

**4 — `ctl.sh kill`.** Immediate `poweroff` — compute billing stops within seconds — then
prints the provider destroy command (`vastai destroy instance <id>` /
`runpodctl remove pod <id>`).

**Poweroff stops compute; it does not release the disk, and the disk gets *more* expensive
when you stop.** On a marketplace the instance must be destroyed provider-side, which the
script tells you to do rather than doing itself: self-destruct needs a full-power provider API
key sitting on a machine owned by a stranger. Bounded compute spend without handing out a
credential is the right trade — but "I'll destroy it tomorrow" costs $0.20/GB/mo, so destroy
it today.

**Verified locally**, no rental required:

```
$ bash scripts/cloud/selfcheck.sh
ok   budget_hours(GBP15,$0.131) = 152.94
ok   budget_hours(GBP15,$4.29) = 4.67
ok   tiny budget (0 s) trips the <60s refusal
ok   alarm(spent=1/15) = 0
ok   alarm(spent=8/15) = 1
ok   alarm(spent=12/15) = 2
ok   alarm(spent=20/15) = 2
exit=0
```

**Budget split.** Do not authorise £50 in one instance. Pilot £1 → first tier £15 → review →
remaining £34. `BUDGET_GBP` is per-box, so each rental carries its own ceiling and a runaway
costs at most that box's allocation.

---

## 10. What was reused from `cloud/`, and what was not

`cloud/` (AWS EC2, predecessor pipeline) was read in full before writing anything.

**Reused — the operational shape, which is sound and battle-tested:** tmux session so ssh
dropping does not kill the job; periodic heartbeat to a status file; `DONE`/`ERROR` sentinels;
background result sync on an interval; auto-shutdown after the run; numbered laptop-side steps
collapsed here into one `ctl.sh` with subcommands.

**Not reused — the AWS half, which does not transfer to a marketplace GPU box:**
`1_setup_aws.sh` (IAM roles, instance profile, S3 bucket, keypair), `3_launch.sh`
(`aws ec2 run-instances`, AMI lookup via SSM), `user_data.sh` (EC2 user-data, IMDS, `dnf`), and
every `aws s3` call. A marketplace box has no IAM, no instance metadata service, no S3 and no
AMI — it is a container you ssh into. The prior art also targets the predecessor's
`mpineuralode.py --workers` CLI, which does not exist in `mpinde/`.

Note this cuts differently now that the CPU rows are the only quotable ones: if the answer
turns out to be "rent CPU", the existing AWS flow is *more* relevant, not less. It is left
untouched and still works for the predecessor repo.

`RUN_CMD` is a config variable rather than hardcoded because the runner entrypoint is owned by
another agent. The placeholder in `config.env.example` documents the interface these scripts
need — `--manifest`, `--workers`, `--resume` — without inventing it.

---

## 11. Approval checklist

Nothing below happens without an explicit go, and the first three are free.

- [ ] **Implement at least one §6 data loss.** Blocks everything: 0 of 1,400 cells run today
      (§1.1). No rented hour before this.
- [ ] **Commit `mpinde/`.** Blocks everything (§8.0, G17).
- [ ] **Re-run `probe_throughput.py --mode grid` on the *implemented* loss.** §2's numbers are
      a lower bound taken with `pathwise_mse` substituted; the real objective may cost more.
- [ ] Run the **sanity** experiment on this Mac. Logs the full loss curve, which decides R5 —
      the largest lever in the plan.
- [ ] **Pilot: one hour on the cheapest candidate, ~£0.30.** Measures per-core speed and
      concurrency efficiency *on the rented hardware* — the two numbers §3.3 says are most
      likely to differ. Decides scope via §7. A £0.30 measurement that decides a £50 commitment
      is the cheapest thing in this document.
- [ ] Choose scope from §7 given measured throughput. Record the choice and its date in
      `PREREGISTRATION.md` **before** any comparison run (§8.2).
- [ ] Fill `scripts/cloud/config.env` from the rented instance card — `RATE_USD_PER_HOUR` is
      the number the whole alarm depends on. **Add the volume size**; §4.3 is not in the alarm.
- [ ] `bash scripts/cloud/selfcheck.sh` → exit 0.
- [ ] `ctl.sh push`, then `ctl.sh watch`. Pull incrementally, do not wait for the end.
- [ ] `ctl.sh pull && ctl.sh reconcile`, commit `runs/` and the ledger together.
- [ ] `ctl.sh kill`, then **destroy the instance in the provider UI the same day** (§4.3).
      Confirm £ spent against the provider's own billing page, not against `STATUS.json`.

---

## Sources

- [RunPod pricing](https://www.runpod.io/pricing) — GPU and storage, fetched 2026-07-27
- [Vantage — AWS c7g.4xlarge](https://instances.vantage.sh/aws/ec2/c7g.4xlarge) — fetched 2026-07-27
- [xe.com GBP/USD](https://www.xe.com/currencyconverter/convert/?Amount=1&From=GBP&To=USD) — £1 = $1.3348, 2026-07-27 07:03 UTC
- [Vast.ai — on-demand vs interruptible](https://vast.ai/article/Rental-Types) — fetched 2026-07-27
- Throughput: `scripts/probe_throughput.py`, this machine, 2026-07-27. Commands inline above.
- Run-shape constants: `mpinde/src/mpinde/core/config.py`, read via
  `exp3_full.run_config(min(enumerate_cells(), key=priority))` rather than transcribed.
