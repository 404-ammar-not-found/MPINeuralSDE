#!/usr/bin/env bash
# 3_launch.sh — start an EC2 instance for PINODE-MIC training.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLOUD_DIR="$(dirname "$SCRIPT_DIR")"
unset RUN_MODE METHODS EC2_WORKERS RESULTS_SYNC_INTERVAL POST_RUN_GRACE PINODE_WARM_START
source "$CLOUD_DIR/config.env"

if [[ -z "${S3_BUCKET:-}" || -z "${EC2_SG_ID:-}" ]]; then
  echo "[3_launch] config.env missing S3_BUCKET or EC2_SG_ID. Run 1_setup_aws.sh first." >&2
  exit 1
fi

INSTANCE_TYPE="${INSTANCE_TYPE:-c7i.8xlarge}"

if [[ "${RUN_MODE:-full}" == "full" ]]; then
  echo "[3_launch] NOTE: RUN_MODE=full → EC2 will run Phase 1 + Phase 2 (long)."
  echo "[3_launch]       For Phase 2 only: set RUN_MODE=phase2-only in cloud/config.env,"
  echo "[3_launch]       run write_phase1_winners.py + 2_sync_to_cloud.sh, then launch."
fi

AMI_ID="$(aws ssm get-parameter --region "$AWS_REGION" \
  --name /aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64 \
  --query 'Parameter.Value' --output text)"
echo "[3_launch] AMI: $AMI_ID (Amazon Linux 2023, x86_64)"

USER_DATA_TPL="$CLOUD_DIR/ec2/user_data.sh"
USER_DATA_RENDERED="$(mktemp)"
sed \
  -e "s|__S3_BUCKET__|$S3_BUCKET|g" \
  -e "s|__AWS_REGION__|$AWS_REGION|g" \
  -e "s|__RUN_MODE__|${RUN_MODE:-full}|g" \
  -e "s|__EC2_WORKERS__|${EC2_WORKERS:-0}|g" \
  -e "s|__METHODS__|${METHODS:-NN PINN MIC MPINODE Structured}|g" \
  -e "s|__RESULTS_SYNC_INTERVAL__|${RESULTS_SYNC_INTERVAL:-300}|g" \
  -e "s|__POST_RUN_GRACE__|${POST_RUN_GRACE:-1800}|g" \
  -e "s|__PINODE_WARM_START__|${PINODE_WARM_START:-0}|g" \
  "$USER_DATA_TPL" > "$USER_DATA_RENDERED"

echo "[3_launch] Launching $INSTANCE_TYPE in $AWS_REGION"
INSTANCE_JSON="$(aws ec2 run-instances \
  --region "$AWS_REGION" \
  --image-id "$AMI_ID" \
  --instance-type "$INSTANCE_TYPE" \
  --key-name "$EC2_KEY_NAME" \
  --security-group-ids "$EC2_SG_ID" \
  --iam-instance-profile "Name=$EC2_ROLE_NAME" \
  --instance-initiated-shutdown-behavior stop \
  --user-data "file://$USER_DATA_RENDERED" \
  --block-device-mappings "[{
    \"DeviceName\":\"/dev/xvda\",
    \"Ebs\":{
      \"VolumeSize\":${EBS_VOLUME_SIZE:-50},
      \"VolumeType\":\"gp3\",
      \"DeleteOnTermination\":true,
      \"Encrypted\":true
    }
  }]" \
  --tag-specifications "ResourceType=instance,Tags=[
    {Key=Project,Value=pinode-mic},
    {Key=Role,Value=training-runner},
    {Key=Name,Value=pinode-mic-runner}
  ]" \
  --output json)"

rm -f "$USER_DATA_RENDERED"

INSTANCE_ID="$(echo "$INSTANCE_JSON" | jq -r '.Instances[0].InstanceId')"
echo "$INSTANCE_ID" > "$CLOUD_DIR/.last_instance_id"
echo "[3_launch] Instance ID: $INSTANCE_ID"

echo "[3_launch] Waiting for instance to enter running state…"
aws ec2 wait instance-running --region "$AWS_REGION" --instance-ids "$INSTANCE_ID"

PUBLIC_IP="$(aws ec2 describe-instances --region "$AWS_REGION" \
  --instance-ids "$INSTANCE_ID" \
  --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)"
echo "$PUBLIC_IP" > "$CLOUD_DIR/.last_instance_ip"

PEM="$HOME/.ssh/${EC2_KEY_NAME}.pem"
cat <<EOF

[3_launch] ✅ Instance running.
  Instance ID:   $INSTANCE_ID
  Public IP:     $PUBLIC_IP
  Type:          $INSTANCE_TYPE
  S3 bucket:     s3://$S3_BUCKET
  Run mode:      ${RUN_MODE:-full}

  SSH:
    ssh -i $PEM ec2-user@$PUBLIC_IP
  Attach tmux (after ~3-5 min for bootstrap):
    ssh -i $PEM ec2-user@$PUBLIC_IP -t 'tmux attach -t pinode'

Bootstrap takes ~3–5 min (dnf + pip install torch/torchdiffeq).
Training starts as soon as bootstrap completes.

Next: bash cloud/laptop/4_monitor.sh
EOF
