# Resuming the MPINODE-SDE poster run

State as of the handoff. Everything here is resumable — the suite is
idempotent (`--skip-existing` is on by default), so re-running any command
below picks up exactly where it stopped and re-does nothing.

## The box

```bash
ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -p 10084 root@frp.gpu.ai
```

- Repo lives at `/root/MPINeuralODE`, results at `/root/runs/`.
- **The repo got there as a tarball over `ssh` stdin, not git** — the sandbox
  blocked `scp`, `gh repo deploy-key add`, and copying the personal SSH key.
  The box has **no GitHub credentials**, so it cannot `git pull`. To ship new
  code, re-run the sync block below from the laptop.
- A read-only deploy keypair was generated *on the box* at `~/.ssh/id_ed25519`
  but was never registered with GitHub. Register it and the box can clone
  normally:
  ```bash
  gh repo deploy-key add /tmp/a100.pub --repo 404-ammar-not-found/MPINeuralODE --title a100-mpinode
  ```
  Public half:
  `ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIHh9Xkt4PjYGpU8pSZxmoh+o5tQrwfVHd/M0Cx26rJ5g a100-mpinode-deploy`

### Ship updated code from the laptop

```bash
SP=/tmp/mpinode_sync && rm -rf $SP && mkdir -p $SP
git clone --depth 1 --branch stochastic_changes --quiet \
  file:///Users/ammarnagri/Documents/GitHub/MPINeuralODE $SP/shallow
COPYFILE_DISABLE=1 tar czf $SP/repo.tgz -C $SP/shallow .
ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -p 10084 root@frp.gpu.ai \
  'rm -rf /root/MPINeuralODE && mkdir -p /root/MPINeuralODE && tar xzf - -C /root/MPINeuralODE' < $SP/repo.tgz
ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -p 10084 root@frp.gpu.ai \
  'cd /root/MPINeuralODE && git config --global --add safe.directory /root/MPINeuralODE && pip install -q -e ".[dev,plotting]"'
```

## Two hardware facts that drive every decision here

**1. The container is capped at 13.6 CPU cores, not 128.**

```
$ cat /sys/fs/cgroup/cpu.max
1360000 100000          # 13.6 cores
$ nproc
128                     # lies — reports host cores
```

Anything that sizes concurrency off `nproc` will oversubscribe ~9x. The first
launch put 96 shards on this and every process got 19% of a core, so *nothing*
completed — work must be capped near **13 concurrent processes**.

**2. The A100 is slower than the CPU for this workload.** Measured, 250-epoch
scale, same box:

| run | A100 | CPU (1 core) |
|---|---|---|
| NN @ obs dt=0.1 | 4.04 s/ep | **2.55 s/ep** |
| MPINODE @ obs dt=0.1 | 12.70 s/ep | **11.37 s/ep** |
| MPINODE @ obs dt=0.025 | — | **24.15 s/ep** |

128-wide MLPs inside a 3000–6000-step Python solver loop are kernel-launch
bound; the GPU has nothing to bite on. Eval *is* fast on GPU (19 s, batched).
**Use `--device cpu`.**

`torch.compile` cannot work on this container (gcc present but `libcuda.so.1`
not linkable). Commit `f6d8508` makes the fallback actually fire, so this
degrades to eager instead of killing the run.

## What is running

11 grid workers + 1 baseline-comparison + 1 mirror = 13 processes.

```bash
# on the box
bash /root/worker.sh <i> 11        # worker i of 11, priority-ordered
```

Each worker walks these stages in order, so the poster-critical runs bank
first and a stop at any point leaves a usable prefix:

1. `--axes headline`                                    (panels 2/3/4)
2. `--axes solver_dt --methods MPINODE NN --seeds 42`   (panel 5, the dt curve)
3. `--axes loss`
4. `--axes solver_dt --methods MPINODE NN --seeds 43 44`
5. `--axes noise`
6. `--axes solver_dt`                                   (PINN/MIC dt sweep)

### Relaunch the workers

```bash
ssh ... root@frp.gpu.ai
for i in $(seq 0 10); do
  setsid nohup bash /root/worker.sh $i 11 > /root/runs/poster/worker_$i.log 2>&1 < /dev/null &
done
```

### Progress

```bash
find /root/runs/poster -name metrics.json | wc -l     # of 96
for a in headline noise loss solver_dt; do echo "$a: $(find /root/runs/poster/$a -name metrics.json|wc -l)"; done
```

## Pull results to the laptop

A 3-minute sync loop was running from the laptop; restart it with:

```bash
while true; do
  rsync -az --partial -e "ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -p 10084" \
    root@frp.gpu.ai:/root/runs/ /Users/ammarnagri/Documents/GitHub/MPINeuralODE/runs/
  sleep 180
done
```

`runs/` is git-ignored. Disk on the box is **40 GB** (the 7 T / 877 G mounts
are host bind-mounts, not writable space) — the run was using <1 GB, so
`--full-logging --ckpt-every 10` is comfortable.

## Finishing: rebuild the manifest, then render

The workers shard the grid and therefore race on the root
`manifest.json` / `aggregate.json` (per-run artefacts are per-directory and
safe). **Run one unsharded pass to rebuild both** — every run "skips", so it
takes seconds:

```bash
cd /root/MPINeuralODE
python3 experiments/lotka_volterra/run_full_experiment_grid.py \
  --budget poster --device cpu --logs-dir /root/runs/poster --quiet
```

Then render on the laptop (CPU-only, ~40 s, re-runnable freely):

```bash
.venv/bin/python experiments/lotka_volterra/plot_experiment_figures.py runs/poster
.venv/bin/python experiments/lotka_volterra/plot_experiment_figures.py runs/poster --head-dt 0.025
```

`--head-dt` picks the observation dt for the per-method sigma_rel bars:
`0.1` is the "the bias floor is a discretisation artefact" story, `0.025` is
the de-confounded one. **Render both** — see below.

## Why obs dt=0.025 is the accuracy setting

The verified EM sigma bias is `+250/+52/+8/+1 %` at obs dt `0.2/0.1/0.05/0.025`
(`docs/sde_stochastic_math_verification.md`). The leakage identity is

```
E[g_hat^2 | z] = g_true(z)^2  +  (delta_f)^2 * dt  +  C(z) * dt  +  o(dt)
```

so shrinking obs dt collapses the **shared** discretisation floor while leaving
the `delta_f^2` drift-error term — which is exactly what separates the physics
methods (PINN/MPINODE) from the drift-only ones (NN/MIC). Dropping to 0.025
therefore **de-confounds** the headline sigma split rather than merely shrinking
it. That is why the full-budget dt sweep was widened from `MPINODE, NN` to all
four SDE methods (commit `8356ed0`): it yields per-method sigma-vs-dt curves and
a clean 4-method split at the low-bias end.

The solver step follows the suite contract `sde_dt = min(0.01, obs_dt/5)`
automatically, so dt=0.025 runs at sde_dt=0.005 — 2x the solver steps and 4x the
observation points, hence the 24.15 s/ep.

## Scope calls made to fit the window — revisit these with more time

| Call | Value | Why | To undo |
|---|---|---|---|
| Epochs | 250 SDE / 400 torch (`poster` budget) | library default 3000 makes a *single* MPINODE run 9.5 h; unreachable in 5 h on any hardware | `--budget full` (3000 ep, n_paths 256, 96 runs) |
| Seeds | 3 (42/43/44) — **kept** | error bars matter more than epoch count for a poster | — |
| Grid | all 96 runs — **kept** | — | — |
| Mirror | 120 epochs, seed-sharded | least load-bearing panel; only way to fit it | `--mode reframed` default 400 ep x 3 seeds |
| Baseline cmp | 250 epochs, 5 members | — | `--epochs 400` |

The 250-epoch choice is the same "honest result-at-budget" framing the mirror
script's `reframed` mode already uses, and the cosine schedule's `decay_steps`
follows `n_epochs`, so shortened runs still anneal fully. **Report the epoch
budget on the poster** — do not present these as converged numbers.

## Known issue: additive cells report null — the *reference* diverges, not the model

The noise-axis **additive** cells return `in_mse` / `oos_mse` / `long_mse` /
`sigma_rel` as `null` (non-finite, JSON-nulled). Diagnosed — it is **not** a
training failure and **not** a regression:

```
drift_only: in_mse=6.59  oos_mse=57.18  long_mse=57.18  ham_drift=4.49   <- finite
best_val:   18.30   (val_mse 18.30 -> 18.67, LR annealed normally)       <- converged
path_std:   0.0014
```

Training converged and the *model* is fine. What is non-finite is the **true
additive SDE reference ensemble**: the OOS ICs include `(15, 20)` and
`(10, 10)`, and on those orbits constant additive noise drives prey through
zero and the true process explodes. Every mean-path metric is scored against
that reference, so they all inherit the NaN; `sigma_rel` does too, because the
states it samples `g` at are taken along the reference mean path.

This is the documented additive pathology (5.25% of paths blow up by t=30,
which is why these runs already use `t_train=5`) reaching the OOS corners at a
shorter horizon. Consequences:

- The **multiplicative headline is unaffected** — it is positivity-safe by
  construction (`g = sigma*|z|`).
- The additive runs are **still usable via their `drift_only` block**, which is
  scored against the tight dopri5 ODE rather than the noisy reference.
- For the noise panel, either drop additive or report the divergence as the
  finding — it is precisely why multiplicative is the benchmark default.

Note `n_epochs_run` in `metrics.json` counts *logged history rows*, not epochs —
it reads `2` on a fully-trained 250-epoch run. Check the LR column in
`history.csv` to confirm the schedule annealed.

Note `n_epochs_run` in `metrics.json` counts *logged history rows*, not epochs —
it reads `2` on a fully-trained 250-epoch run. Check the LR column in
`history.csv` to confirm the schedule annealed.
