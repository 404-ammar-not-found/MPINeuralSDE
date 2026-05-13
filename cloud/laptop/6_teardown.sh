#!/usr/bin/env bash
# 6_teardown.sh — terminate the EC2 instance.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLOUD_DIR="$(dirname "$SCRIPT_DIR")"
# shellcheck source=/dev/null
source "$CLOUD_DIR/config.env"

FULL=0
if [[ "${1:-}" == "--full" ]]; then FULL=1; fi

if [[ -f "$CLOUD_DIR/.last_instance_id" ]]; then
  INSTANCE_ID="$(cat "$CLOUD_DIR/.last_instance_id")"
  STATE="$(aws ec2 describe-instances --region "$AWS_REGION" \
    --instance-ids "$INSTANCE_ID" \
    --query 'Reservations[0].Instances[0].State.Name' --output text 2>/dev/null || echo "missing")"
  if [[ "$STATE" != "missing" && "$STATE" != "terminated" ]]; then
    echo "[6_teardown] Terminating $INSTANCE_ID (current state: $STATE)"
    aws ec2 terminate-instances --region "$AWS_REGION" --instance-ids "$INSTANCE_ID" >/dev/null
    aws ec2 wait instance-terminated --region "$AWS_REGION" --instance-ids "$INSTANCE_ID"
    echo "[6_teardown] Instance terminated."
  else
    echo "[6_teardown] Instance $INSTANCE_ID already $STATE."
  fi
  rm -f "$CLOUD_DIR/.last_instance_id" "$CLOUD_DIR/.last_instance_ip"
else
  echo "[6_teardown] No .last_instance_id found; nothing to terminate."
fi

if (( FULL == 0 )); then
  echo
  echo "[6_teardown] ✅ Instance terminated. Bucket / role / SG kept for next run."
  echo "  Pass --full to delete those too."
  exit 0
fi

echo
echo "[6_teardown] --full requested. Deleting all pinode-mic cloud resources."
read -r -p "  Type 'yes' to confirm: " CONFIRM
if [[ "$CONFIRM" != "yes" ]]; then
  echo "[6_teardown] Aborted."
  exit 0
fi

if aws s3api head-bucket --bucket "$S3_BUCKET" 2>/dev/null; then
  echo "[6_teardown] Emptying bucket s3://$S3_BUCKET (incl. versions)"
  aws s3api list-object-versions --bucket "$S3_BUCKET" \
    --query '{Objects: Versions[].{Key:Key,VersionId:VersionId}}' --output json 2>/dev/null \
    | jq -c '.Objects // [] | _nwise(500) | {Objects: ., Quiet: true}' \
    | while read -r BATCH; do
        aws s3api delete-objects --bucket "$S3_BUCKET" --delete "$BATCH" >/dev/null || true
      done
  aws s3api list-object-versions --bucket "$S3_BUCKET" \
    --query '{Objects: DeleteMarkers[].{Key:Key,VersionId:VersionId}}' --output json 2>/dev/null \
    | jq -c '.Objects // [] | _nwise(500) | {Objects: ., Quiet: true}' \
    | while read -r BATCH; do
        aws s3api delete-objects --bucket "$S3_BUCKET" --delete "$BATCH" >/dev/null || true
      done
  aws s3 rb "s3://$S3_BUCKET" --force >/dev/null
  echo "[6_teardown] Bucket deleted."
fi

if aws iam get-instance-profile --instance-profile-name "$EC2_ROLE_NAME" >/dev/null 2>&1; then
  aws iam remove-role-from-instance-profile \
    --instance-profile-name "$EC2_ROLE_NAME" --role-name "$EC2_ROLE_NAME" 2>/dev/null || true
  aws iam delete-instance-profile --instance-profile-name "$EC2_ROLE_NAME"
  echo "[6_teardown] Instance profile deleted."
fi

if aws iam get-role --role-name "$EC2_ROLE_NAME" >/dev/null 2>&1; then
  for POL in $(aws iam list-role-policies --role-name "$EC2_ROLE_NAME" --query 'PolicyNames[]' --output text); do
    aws iam delete-role-policy --role-name "$EC2_ROLE_NAME" --policy-name "$POL"
  done
  aws iam delete-role --role-name "$EC2_ROLE_NAME"
  echo "[6_teardown] Role deleted."
fi

if [[ -n "${EC2_SG_ID:-}" ]]; then
  aws ec2 delete-security-group --region "$AWS_REGION" --group-id "$EC2_SG_ID" 2>/dev/null \
    && echo "[6_teardown] Security group deleted." \
    || echo "[6_teardown] (Could not delete SG $EC2_SG_ID — may have other dependencies)"
fi

if aws ec2 describe-key-pairs --region "$AWS_REGION" --key-names "$EC2_KEY_NAME" >/dev/null 2>&1; then
  aws ec2 delete-key-pair --region "$AWS_REGION" --key-name "$EC2_KEY_NAME"
  rm -f "$HOME/.ssh/${EC2_KEY_NAME}.pem"
  echo "[6_teardown] Keypair + local PEM deleted."
fi

rm -f "$CLOUD_DIR/config.env" "$CLOUD_DIR/.last_account_id"
echo
echo "[6_teardown] ✅ Full teardown complete."
