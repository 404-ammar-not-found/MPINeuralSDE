#!/usr/bin/env bash
# run_pinode.sh — runs on EC2 inside the 'pinode' tmux session.
# Trains PINODE-MIC models, syncs results to S3, then shuts down.

set -uo pipefail

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

REPO_DIR="/home/ec2-user/pinode-mic"
LOG_FILE="/home/ec2-user/run_pinode.log"
S3_LOG="s3://$S3_BUCKET/logs/run_pinode.log"

cd "$REPO_DIR"

if [[ "${EC2_WORKERS:-0}" == "0" ]]; then
  NCPU="$(nproc)"
  WORKERS=$(( NCPU > 4 ? NCPU - 2 : NCPU ))
else
  WORKERS="$EC2_WORKERS"
fi

ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }

ec2_instance_id() {
  local token id
  token=$(curl -sS -m 2 -X PUT "http://169.254.169.254/latest/api/token" \
    -H "X-aws-ec2-metadata-token-ttl-seconds: 21600" 2>/dev/null) || true
  if [[ -n "$token" ]]; then
    id=$(curl -sS -m 2 -H "X-aws-ec2-metadata-token: $token" \
      "http://169.254.169.254/latest/meta-data/instance-id" 2>/dev/null) || true
  fi
  if [[ -z "${id:-}" || "$id" == *"401"* || "$id" == *"404"* ]]; then
    id=$(curl -sS -m 2 "http://169.254.169.254/latest/meta-data/instance-id" 2>/dev/null) || true
  fi
  echo "${id:-unknown}"
}

write_status() {
  local stage="$1"
  local extra="${2:-}"
  local body
  body="{\"stage\":\"$stage\",\"heartbeat_utc\":\"$(ts)\",\"instance_id\":\"$(ec2_instance_id)\""
  if [[ -n "$extra" ]]; then body+=",\"extra\":$extra"; fi
  body+="}"
  echo "$body" | aws s3 cp - "s3://$S3_BUCKET/state/STATUS.json" --quiet 2>/dev/null || true
}

sync_results() {
  aws s3 sync "$REPO_DIR/logs/"  "s3://$S3_BUCKET/results/logs/"  --exclude "*.DS_Store" --quiet 2>/dev/null || true
  aws s3 sync "$REPO_DIR/plots/" "s3://$S3_BUCKET/results/plots/" --exclude "*.DS_Store" --quiet 2>/dev/null || true
}

sync_log() {
  aws s3 cp "$LOG_FILE" "$S3_LOG" --quiet 2>/dev/null || true
}

write_sentinel() {
  local kind="$1" msg="$2"
  local body
  body=$(cat <<EOF
{
  "kind": "$kind",
  "message": "$msg",
  "completed_utc": "$(ts)",
  "instance_id": "$(ec2_instance_id)"
}
EOF
)
  echo "$body" | aws s3 cp - "s3://$S3_BUCKET/state/${kind}.json" --quiet 2>/dev/null || true
}

echo "[$(ts)] run_pinode starting"
echo "[$(ts)] RUN_MODE=$RUN_MODE  WORKERS=$WORKERS  METHODS=$METHODS"
write_status "starting"

# Background sync loops
(
  while :; do
    sync_results
    sync_log
    sleep "${RESULTS_SYNC_INTERVAL:-300}"
  done
) &
SYNC_PID=$!

(
  while :; do
    sync_log
    sleep 60
  done
) &
LOG_PID=$!

cleanup_bg() {
  kill "$SYNC_PID" "$LOG_PID" 2>/dev/null || true
}
trap cleanup_bg EXIT

CMD="python mpineuralode.py --workers $WORKERS"

case "${RUN_MODE:-full}" in
  full)
    echo "[$(ts)] Running full pipeline (Phase 1 + Phase 2)"
    write_status "phase1_running"
    ;;
  phase2-only)
    echo "[$(ts)] Running Phase 2 only (Phase 1 skipped — using synced winners)"
    write_status "phase2_running"
    ;;
  replot-only)
    CMD="$CMD --replot-only"
    echo "[$(ts)] Replot only — no training"
    write_status "replot_running"
    ;;
esac

if [[ -n "${METHODS:-}" && "${METHODS:-}" != "NN PINN MIC MPINODE Structured" ]]; then
  CMD="$CMD --methods $METHODS"
fi

if [[ "${PINODE_WARM_START:-0}" == "1" ]]; then
  CMD="$CMD --warm-start"
  echo "[$(ts)] PINODE_WARM_START=1 → continuing from existing log_dir/best.pth when present"
fi

# Heartbeat during training
(
  while sleep 120; do
    write_status "training" "{\"workers\":$WORKERS}"
  done
) &
HB_PID=$!

echo "[$(ts)] Executing: $CMD"
set +e
eval "$CMD"
RC=$?
set -e

kill "$HB_PID" 2>/dev/null || true

echo "[$(ts)] Training exit code: $RC"
sync_results
sync_log

if (( RC != 0 )); then
  write_status "failed" "{\"rc\":$RC}"
  write_sentinel "ERROR" "Training failed with exit code $RC"
  echo "[$(ts)] Training failed; see log."
  echo "[$(ts)] Sleeping ${POST_RUN_GRACE:-1800}s before shutdown."
  sleep "${POST_RUN_GRACE:-1800}"
  sync_log
  sudo shutdown -h now
  exit "$RC"
fi

echo "[$(ts)] === TRAINING COMPLETE ==="
write_status "complete"
sync_results
sync_log
write_sentinel "DONE" "Training complete"

echo "[$(ts)] Sleeping ${POST_RUN_GRACE:-1800}s before shutdown."
echo "[$(ts)] Pull results: bash cloud/laptop/5_pull_results.sh"
sleep "${POST_RUN_GRACE:-1800}"

sync_log
echo "[$(ts)] Shutting down."
sudo shutdown -h now
