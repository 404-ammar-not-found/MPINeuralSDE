#!/usr/bin/env bash
# 5_pull_results.sh — sync PINODE-MIC results from S3 back to local.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLOUD_DIR="$(dirname "$SCRIPT_DIR")"
REPO_ROOT="$(cd "$CLOUD_DIR/.." && pwd)"
# shellcheck source=/dev/null
source "$CLOUD_DIR/config.env"

if [[ -z "${S3_BUCKET:-}" ]]; then
  echo "[5_pull] S3_BUCKET not set." >&2
  exit 1
fi

LOCAL_LOGS="$REPO_ROOT/logs_ec2"
LOCAL_PLOTS="$REPO_ROOT/plots_ec2"
mkdir -p "$LOCAL_LOGS" "$LOCAL_PLOTS"

echo "[5_pull] Syncing from s3://$S3_BUCKET/"

echo "[5_pull] logs → $LOCAL_LOGS/"
aws s3 sync "s3://$S3_BUCKET/results/logs/" "$LOCAL_LOGS/" --exclude "*.DS_Store"

echo "[5_pull] plots → $LOCAL_PLOTS/"
aws s3 sync "s3://$S3_BUCKET/results/plots/" "$LOCAL_PLOTS/" --exclude "*.DS_Store"

# Also grab cloud run log
mkdir -p "$LOCAL_LOGS/cloud_logs"
aws s3 sync "s3://$S3_BUCKET/logs/" "$LOCAL_LOGS/cloud_logs/"
aws s3 sync "s3://$S3_BUCKET/state/" "$LOCAL_LOGS/cloud_logs/state/" \
  --exclude "repo.tar.gz"

echo
echo "[5_pull] ✅ Pull complete."
echo "  Logs:  $LOCAL_LOGS/"
echo "  Plots: $LOCAL_PLOTS/"
echo
echo "Check metrics: cat $LOCAL_LOGS/metrics.json"
echo "If you're done, terminate: bash cloud/laptop/6_teardown.sh"
