# PINODE-MIC Cloud (EC2) Runner

Run PINODE-MIC training on AWS EC2 for faster compute (32 vCPU vs 14 local).

## Prerequisites

- AWS CLI configured (`aws sts get-caller-identity` works)
- `jq` installed locally (`brew install jq`)

## Quick Start

```bash
# One-shot: setup + sync + launch
bash cloud/run_all.sh

# Then monitor progress
bash cloud/laptop/4_monitor.sh

# When done, pull results
bash cloud/laptop/5_pull_results.sh

# Terminate instance
bash cloud/laptop/6_teardown.sh
```

## Step by Step

By default `2_sync_to_cloud.sh` uses **`SYNC_REPO=minimal`** (only `mpineuralode.py`,
`plot.py`, `requirements.txt`, and `cloud/`) and **`SYNC_LOGS=winners`** (uploads
`logs/phase1_winners.json` only when present). Override in `cloud/config.env`:
`SYNC_REPO=full` or `SYNC_LOGS=full|none`.

```bash
# 1. Create S3 bucket, IAM role, keypair, security group (idempotent)
bash cloud/laptop/1_setup_aws.sh

# 2. Upload minimal training bundle + optional winners JSON → S3
bash cloud/laptop/2_sync_to_cloud.sh

# 3. Launch EC2 instance
bash cloud/laptop/3_launch.sh

# 4. Monitor (polls S3 every 30s; Ctrl-C safe)
bash cloud/laptop/4_monitor.sh

# 5. Pull results to local (logs_ec2/ and plots_ec2/)
bash cloud/laptop/5_pull_results.sh

# 6. Terminate instance (--full to also delete bucket/role/SG/keypair)
bash cloud/laptop/6_teardown.sh
```

## Run Modes

Edit `cloud/config.env` before launching:

| `RUN_MODE` | Description |
|---|---|
| `full` (default) | Phase 1 ablations + Phase 2 main methods |
| `phase2-only` | Skip Phase 1, use `phase1_winners.json` from local sync |
| `replot-only` | No training, just regenerate plots from checkpoints |

### Recommended: Local Phase 1 → EC2 Phase 2

If your local run is in progress and Phase 1 is almost done:

1. Wait for local Phase 1 to finish (creates `logs/phase1_winners.json`)
2. `bash cloud/laptop/2_sync_to_cloud.sh` (uploads repo + Phase 1 results)
3. Set `RUN_MODE=phase2-only` in `cloud/config.env`
4. `bash cloud/laptop/3_launch.sh`

This lets EC2 skip the ~4-hour Phase 1 and jump straight to training the 5
main methods with 30 parallel workers.

### Fixed winners (e.g. hidden=128, layers=4, time_split=full)

`neg_handling` in code is **not** “imperial”; valid values are `none`, `sigmoid`,
`squared`, `clamp`. If you meant bounded RHS smoothing, use `sigmoid`; otherwise
`none` matches the architecture-search baseline.

```bash
cd /path/to/PINODE-MIC-Lake

python cloud/laptop/write_phase1_winners.py \
  --hidden 128 --layers 4 --time-split full --neg-handling none

# If you want sigmoid RHS bounding instead:
#   ... --neg-handling sigmoid
```

Then set `RUN_MODE=phase2-only` in `cloud/config.env`, sync, and launch so EC2
runs **only** Phase 2 for all five methods (`NN PINN MIC MPINODE Structured`)
unless you override `METHODS`.

## Configuration

| Key | Default | Description |
|---|---|---|
| `INSTANCE_TYPE` | `c7i.8xlarge` | 32 vCPU compute-optimized |
| `EC2_WORKERS` | `0` (auto) | Worker processes (0 = nproc - 2) |
| `METHODS` | all 5 | Space-separated subset of methods |
| `RESULTS_SYNC_INTERVAL` | 300 | S3 sync frequency (seconds) |
| `POST_RUN_GRACE` | 1800 | Wait before auto-shutdown (seconds) |

## Cost Estimate

- `c7i.8xlarge`: ~$1.4/hr on-demand
- Full run (Phase 1 + 2) with 30 workers: ~1-2 hours → **~$2-3**
- Phase 2 only: ~30-60 min → **~$1-1.5**

## SSH Access

```bash
ssh -i ~/.ssh/pinodemicl-runner.pem ec2-user@<PUBLIC_IP>

# Attach to training session
ssh -i ~/.ssh/pinodemicl-runner.pem ec2-user@<PUBLIC_IP> -t 'tmux attach -t pinode'
```

The IP is printed by `3_launch.sh` and saved in `cloud/.last_instance_ip`.

## Interrupted run / deleted instance (warm-start)

The trainer does **not** save optimizer state; **`best.pth` is only the best-so-far weights**
(by validation MSE). If the instance died mid-run but **`results/logs/` was syncing to S3**
every few minutes, you may recover partial checkpoints.

1. Pull from S3 (or use what you already have in `logs_ec2/`):

   ```bash
   aws s3 sync "s3://$S3_BUCKET/results/logs/" ./logs/
   ```

   Ensure `./logs/<NN|PINN|MIC|MPINODE|Structured>/best.pth` exist where you want to continue.

2. Enable warm-start and upload **full** logs layout:

   In `cloud/config.env`: `PINODE_WARM_START=1`, `SYNC_LOGS=full`, keep `RUN_MODE=phase2-only`.

3. `bash cloud/laptop/2_sync_to_cloud.sh` then `bash cloud/laptop/3_launch.sh`.

Training runs **another full 3000 epochs** per method, but **weights initialize from the recovered `best.pth`** (fresh Adam + cosine schedule). Methods without a checkpoint behave as a cold start.

Locally you can do the same:

```bash
python mpineuralode.py --workers 5 --warm-start --methods NN PINN  # example subset
```

## Results

EC2 results are pulled to separate directories to avoid clobbering local runs:

- `logs_ec2/` — training logs, checkpoints, metrics
- `plots_ec2/` — generated figures
