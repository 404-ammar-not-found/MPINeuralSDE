#!/usr/bin/env bash
# 2_sync_to_cloud.sh — upload a small tarball + optional logs to S3.
#
# SYNC_REPO (config.env or env):
#   minimal — mpineuralode.py, plot.py, requirements.txt, cloud/ only (default)
#   full    — whole repo minus heavy excludes (legacy, manuscripts, local logs/plots, …)
#
# SYNC_LOGS:
#   none    — do not upload anything under logs/
#   winners — only logs/phase1_winners.json → state/logs/  (default)
#   full    — aws s3 sync entire logs/

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLOUD_DIR="$(dirname "$SCRIPT_DIR")"
REPO_ROOT="$(cd "$CLOUD_DIR/.." && pwd)"
# shellcheck source=/dev/null
source "$CLOUD_DIR/config.env"

SYNC_REPO="${SYNC_REPO:-minimal}"
SYNC_LOGS="${SYNC_LOGS:-winners}"

if [[ -z "${S3_BUCKET:-}" ]]; then
  echo "[2_sync] S3_BUCKET not set in config.env. Run 1_setup_aws.sh first." >&2
  exit 1
fi

echo "[2_sync] Repo:       $REPO_ROOT"
echo "[2_sync] Bucket:     s3://$S3_BUCKET"
echo "[2_sync] SYNC_REPO:  $SYNC_REPO"
echo "[2_sync] SYNC_LOGS:  $SYNC_LOGS"

STAGING="$(mktemp -d)"
trap 'rm -rf "$STAGING"' EXIT

REPO_TAR="$STAGING/repo.tar.gz"

build_minimal() {
  local root="$STAGING/minimal_root"
  mkdir -p "$root"
  for f in mpineuralode.py plot.py requirements.txt; do
    if [[ ! -f "$REPO_ROOT/$f" ]]; then
      echo "[2_sync] ERROR: missing $REPO_ROOT/$f" >&2
      exit 1
    fi
    cp -a "$REPO_ROOT/$f" "$root/"
  done
  mkdir -p "$root/cloud"
  rsync -a \
    --exclude='config.env' \
    --exclude='.last_*' \
    "$REPO_ROOT/cloud/" "$root/cloud/"
  echo "[2_sync] Building minimal tarball (training + cloud scripts only)"
  tar czf "$REPO_TAR" -C "$root" \
    --exclude='__pycache__' \
    --exclude='*.pyc' \
    .
}

build_full() {
  echo "[2_sync] Building full-repo tarball (excluding bulky dirs)"
  tar czf "$REPO_TAR" -C "$REPO_ROOT" \
    --exclude=".git" \
    --exclude="__pycache__" \
    --exclude=".pytest_cache" \
    --exclude=".DS_Store" \
    --exclude="*.pyc" \
    --exclude=".venv" \
    --exclude="venv" \
    --exclude="cloud/.last_*" \
    --exclude="cloud/config.env" \
    --exclude="logs" \
    --exclude="logs_seeds" \
    --exclude="plots" \
    --exclude="plots_seeds" \
    --exclude="figures" \
    .
}

case "$SYNC_REPO" in
  minimal) build_minimal ;;
  full)    build_full ;;
  *)
    echo "[2_sync] ERROR: SYNC_REPO must be 'minimal' or 'full', got: $SYNC_REPO" >&2
    exit 1
    ;;
esac

REPO_SIZE_MB="$(du -m "$REPO_TAR" | cut -f1)"
echo "[2_sync] Repo tarball: ${REPO_SIZE_MB} MB"

echo "[2_sync] Uploading to s3://$S3_BUCKET/state/"
aws s3 cp "$REPO_TAR" "s3://$S3_BUCKET/state/repo.tar.gz" --only-show-errors

LOGS_DIR="$REPO_ROOT/logs"
case "$SYNC_LOGS" in
  none)
    echo "[2_sync] SYNC_LOGS=none — skipping logs upload"
    ;;
  winners)
    if [[ -f "$LOGS_DIR/phase1_winners.json" ]]; then
      echo "[2_sync] Uploading only logs/phase1_winners.json"
      aws s3 cp "$LOGS_DIR/phase1_winners.json" \
        "s3://$S3_BUCKET/state/logs/phase1_winners.json" --only-show-errors
      echo "[2_sync] EC2 Phase 2 can use RUN_MODE=phase2-only with these winners"
    else
      echo "[2_sync] No logs/phase1_winners.json — skipping winners upload"
      echo "[2_sync]          (generate with: python cloud/laptop/write_phase1_winners.py …)"
    fi
    ;;
  full)
    if [[ -d "$LOGS_DIR" ]]; then
      echo "[2_sync] Syncing entire logs/ → state/logs/"
      aws s3 sync "$LOGS_DIR/" "s3://$S3_BUCKET/state/logs/" \
        --exclude "*.DS_Store" --only-show-errors
    else
      echo "[2_sync] No logs/ directory — skipping"
    fi
    ;;
  *)
    echo "[2_sync] ERROR: SYNC_LOGS must be none|winners|full, got: $SYNC_LOGS" >&2
    exit 1
    ;;
esac

echo "{\"uploaded_at\":\"$(date -u +%Y-%m-%dT%H:%M:%SZ)\",\"repo_mb\":$REPO_SIZE_MB,\"sync_repo\":\"$SYNC_REPO\",\"sync_logs\":\"$SYNC_LOGS\"}" \
  | aws s3 cp - "s3://$S3_BUCKET/state/upload.json" --only-show-errors

echo
echo "[2_sync] ✅ Upload complete."
echo "  s3://$S3_BUCKET/state/repo.tar.gz"
echo
echo "Next: bash cloud/laptop/3_launch.sh"
