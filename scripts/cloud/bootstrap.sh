#!/usr/bin/env bash
# bootstrap.sh -- runs ON the rented GPU box. Started by `ctl.sh push`.
#
# Shape borrowed from cloud/ec2/run_pinode.sh (heartbeat + periodic sync + sentinel +
# auto-shutdown), with the AWS half removed: a marketplace box has no IAM, no instance
# metadata service and no S3, so state lives on the persistent volume ($WORK) and the
# laptop pulls it. See docs/cloud_plan.md.
#
# Three things this script guarantees, in decreasing order of how much they matter:
#   1. GPU spend is bounded by BUDGET_GBP even if the laptop is closed  -- `timeout`.
#   2. Every completed run is on the persistent volume within SYNC_INTERVAL seconds,
#      so an interruptible preemption costs at most that much work.
#   3. STATUS.json always says what is happening and what it has cost so far.

set -uo pipefail

WORK="${WORK:-/workspace}"
REPO="$WORK/mpinde"
STATE="$WORK/state"
LOG="$WORK/bootstrap.log"
mkdir -p "$STATE"

ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
START_EPOCH=$(date -u +%s)

# ---- the spend ceiling, resolved to a wall-clock deadline --------------------
# BUDGET_GBP / (RATE_USD_PER_HOUR / USD_PER_GBP) = hours of GPU this box may burn.
# bc, not bash arithmetic: these are not integers and silently truncating the
# budget to 0 hours would be a worse bug than any this script prevents.
RATE="${RATE_USD_PER_HOUR:?set RATE_USD_PER_HOUR in config.env}"
FX="${USD_PER_GBP:-1.3357}"
BUDGET_GBP="${BUDGET_GBP:?set BUDGET_GBP in config.env}"
BUDGET_HOURS=$(echo "scale=4; $BUDGET_GBP * $FX / $RATE" | bc)
BUDGET_SECS=$(echo "$BUDGET_HOURS * 3600 / 1" | bc)
if (( BUDGET_SECS < 60 )); then
  echo "[$(ts)] refusing to start: budget resolves to ${BUDGET_SECS}s. Check RATE/BUDGET_GBP." >&2
  exit 2
fi

spent_gbp() {
  local elapsed=$(( $(date -u +%s) - START_EPOCH ))
  echo "scale=4; $elapsed / 3600 * $RATE / $FX" | bc
}

write_status() {
  local stage="$1" extra="${2:-null}"
  local elapsed=$(( $(date -u +%s) - START_EPOCH ))
  cat > "$STATE/STATUS.json" <<EOF
{"stage":"$stage","heartbeat_utc":"$(ts)","elapsed_h":$(echo "scale=3;$elapsed/3600"|bc),
 "budget_gbp":$BUDGET_GBP,"spent_gbp":$(spent_gbp),
 "budget_hours":$BUDGET_HOURS,"rate_usd_per_hour":$RATE,
 "git_sha":"$(cat "$STATE/GIT_SHA" 2>/dev/null || echo unknown)",
 "workers":${WORKERS:-1},"extra":$extra}
EOF
}

sentinel() { printf '{"kind":"%s","message":"%s","utc":"%s","spent_gbp":%s}\n' \
  "$1" "$2" "$(ts)" "$(spent_gbp)" > "$STATE/$1.json"; }

exec >> "$LOG" 2>&1
echo "[$(ts)] bootstrap start. budget GBP $BUDGET_GBP at \$$RATE/h -> ${BUDGET_HOURS}h deadline."
write_status "installing"

# ---- environment -------------------------------------------------------------
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1

# NVIDIA MPS lets the WORKERS processes share one GPU context instead of being
# time-sliced between contexts. For a launch-bound 33k-parameter model this is the
# difference between concurrency being ~free and concurrency being ~pointless
# (docs/cloud_plan.md section 3). Non-fatal: some hosts disallow it.
if command -v nvidia-cuda-mps-control >/dev/null 2>&1; then
  nvidia-cuda-mps-control -d 2>/dev/null && echo "[$(ts)] NVIDIA MPS daemon up" \
    || echo "[$(ts)] NVIDIA MPS unavailable on this host; workers get separate contexts"
fi

cd "$REPO" || { echo "[$(ts)] no repo at $REPO -- did ctl.sh push run?"; sentinel ERROR "no repo"; exit 1; }
python -m venv "$WORK/.venv" 2>/dev/null || true
# shellcheck disable=SC1091
source "$WORK/.venv/bin/activate"
pip install --quiet --upgrade pip wheel setuptools
pip install --quiet -e . || { sentinel ERROR "pip install failed"; write_status failed; exit 1; }

# ---- background heartbeat ----------------------------------------------------
(
  while :; do
    write_status "training"
    # Graceful stop: `ctl.sh abort` drops this file; the runner is expected to
    # notice it, finish the run in flight, and exit 0. If the runner does not
    # implement that yet, `ctl.sh kill` is the blunt instrument that always works.
    [[ -f "$STATE/ABORT" ]] && { echo "[$(ts)] ABORT file seen"; break; }
    sleep "${SYNC_INTERVAL:-300}"
  done
) & HB=$!
trap 'kill $HB 2>/dev/null || true' EXIT

# ---- the job, under a hard deadline ------------------------------------------
# Runs are checkpointed and --resume is passed, so a SIGTERM at the deadline (or a
# preemption) costs at most one checkpoint interval of work, not the whole batch.
echo "[$(ts)] exec: ${RUN_CMD:?set RUN_CMD in config.env}"
timeout --signal=TERM --kill-after=120 "${BUDGET_SECS}s" bash -c "$RUN_CMD"
RC=$?
kill $HB 2>/dev/null || true

case $RC in
  0)   write_status complete;  sentinel DONE    "runner exited 0" ;;
  124) write_status budget_hit; sentinel BUDGET "hit ${BUDGET_HOURS}h deadline; runs are checkpointed, resume on a fresh box" ;;
  *)   write_status failed;    sentinel ERROR   "runner exited $RC" ;;
esac
echo "[$(ts)] runner rc=$RC, spent ~GBP $(spent_gbp)"

# Powering off stops the GPU billing immediately. It does NOT release the disk --
# on a marketplace the instance must be *destroyed* from the provider side, which
# `ctl.sh kill` does. Deliberately not done from here: destroying yourself needs a
# provider API key sitting on a stranger's machine, and residual storage is pennies
# a day. Bounded GPU spend without handing out a credential is the right trade.
sync
sleep 30
poweroff || shutdown -h now || kill -9 1
