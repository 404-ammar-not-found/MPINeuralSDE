#!/usr/bin/env bash
# 1_setup_aws.sh — one-time AWS resource setup for PINODE-MIC. Idempotent.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLOUD_DIR="$(dirname "$SCRIPT_DIR")"

if [[ ! -f "$CLOUD_DIR/config.env" ]]; then
  echo "[1_setup] No config.env found; copying from config.env.example"
  cp "$CLOUD_DIR/config.env.example" "$CLOUD_DIR/config.env"
fi
# shellcheck source=/dev/null
source "$CLOUD_DIR/config.env"

ACCOUNT_ID="$(aws sts get-caller-identity --query Account --output text)"
echo "$ACCOUNT_ID" > "$CLOUD_DIR/.last_account_id"
echo "[1_setup] Account: $ACCOUNT_ID  Region: $AWS_REGION"

S3_BUCKET="${S3_BUCKET:-pinodemicl-${ACCOUNT_ID}-${AWS_REGION}}"
echo "[1_setup] Bucket: s3://$S3_BUCKET"

if aws s3api head-bucket --bucket "$S3_BUCKET" 2>/dev/null; then
  echo "[1_setup] S3 bucket exists (skipping create)"
else
  echo "[1_setup] Creating S3 bucket"
  if [[ "$AWS_REGION" == "us-east-1" ]]; then
    aws s3api create-bucket --bucket "$S3_BUCKET" --region "$AWS_REGION" >/dev/null
  else
    aws s3api create-bucket --bucket "$S3_BUCKET" --region "$AWS_REGION" \
      --create-bucket-configuration LocationConstraint="$AWS_REGION" >/dev/null
  fi
  aws s3api put-public-access-block --bucket "$S3_BUCKET" \
    --public-access-block-configuration \
      "BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true" >/dev/null
  aws s3api put-bucket-encryption --bucket "$S3_BUCKET" \
    --server-side-encryption-configuration \
    '{"Rules":[{"ApplyServerSideEncryptionByDefault":{"SSEAlgorithm":"AES256"}}]}' >/dev/null
  aws s3api put-bucket-versioning --bucket "$S3_BUCKET" \
    --versioning-configuration Status=Enabled >/dev/null
  echo "[1_setup] S3 bucket created with encryption + versioning + public-access-block"
fi

TRUST="$CLOUD_DIR/iam/ec2_trust_policy.json"
ROLE_TPL="$CLOUD_DIR/iam/ec2_role_policy.json"
ROLE_RENDERED="$(mktemp)"
sed "s/__BUCKET_NAME__/$S3_BUCKET/g" "$ROLE_TPL" > "$ROLE_RENDERED"

if aws iam get-role --role-name "$EC2_ROLE_NAME" >/dev/null 2>&1; then
  echo "[1_setup] IAM role $EC2_ROLE_NAME exists (updating inline policy)"
else
  echo "[1_setup] Creating IAM role $EC2_ROLE_NAME"
  aws iam create-role --role-name "$EC2_ROLE_NAME" \
    --assume-role-policy-document "file://$TRUST" >/dev/null
fi

aws iam put-role-policy --role-name "$EC2_ROLE_NAME" \
  --policy-name "${EC2_ROLE_NAME}-inline" \
  --policy-document "file://$ROLE_RENDERED" >/dev/null
rm -f "$ROLE_RENDERED"

if aws iam get-instance-profile --instance-profile-name "$EC2_ROLE_NAME" >/dev/null 2>&1; then
  echo "[1_setup] Instance profile exists (skipping create)"
else
  echo "[1_setup] Creating instance profile"
  aws iam create-instance-profile --instance-profile-name "$EC2_ROLE_NAME" >/dev/null
  aws iam add-role-to-instance-profile --instance-profile-name "$EC2_ROLE_NAME" \
    --role-name "$EC2_ROLE_NAME" >/dev/null
  echo "[1_setup] Waiting 10 s for IAM propagation"
  sleep 10
fi

PEM_PATH="$HOME/.ssh/${EC2_KEY_NAME}.pem"
if aws ec2 describe-key-pairs --key-names "$EC2_KEY_NAME" --region "$AWS_REGION" >/dev/null 2>&1; then
  echo "[1_setup] EC2 keypair $EC2_KEY_NAME exists"
  if [[ ! -f "$PEM_PATH" ]]; then
    echo "[1_setup] WARNING: keypair exists in AWS but PEM is missing locally at $PEM_PATH"
    echo "[1_setup]          Delete in AWS and re-run to recreate:"
    echo "[1_setup]          aws ec2 delete-key-pair --key-name $EC2_KEY_NAME --region $AWS_REGION"
  fi
else
  echo "[1_setup] Creating EC2 keypair (PEM → $PEM_PATH)"
  mkdir -p "$HOME/.ssh"
  aws ec2 create-key-pair --key-name "$EC2_KEY_NAME" --region "$AWS_REGION" \
    --query 'KeyMaterial' --output text > "$PEM_PATH"
  chmod 400 "$PEM_PATH"
fi

VPC_ID="$(aws ec2 describe-vpcs --region "$AWS_REGION" \
  --filters Name=isDefault,Values=true --query 'Vpcs[0].VpcId' --output text)"

if SG_ID="$(aws ec2 describe-security-groups --region "$AWS_REGION" \
  --filters "Name=group-name,Values=$EC2_SG_NAME" "Name=vpc-id,Values=$VPC_ID" \
  --query 'SecurityGroups[0].GroupId' --output text 2>/dev/null)" && [[ "$SG_ID" != "None" ]]; then
  echo "[1_setup] Security group $EC2_SG_NAME exists ($SG_ID)"
else
  echo "[1_setup] Creating security group $EC2_SG_NAME"
  SG_ID="$(aws ec2 create-security-group --region "$AWS_REGION" \
    --group-name "$EC2_SG_NAME" --vpc-id "$VPC_ID" \
    --description "PINODE-MIC runner - SSH from operator IP only" \
    --query GroupId --output text)"
fi

MY_IP="$(curl -s https://checkip.amazonaws.com)"
MY_CIDR="${MY_IP}/32"
echo "[1_setup] Detected your public IP: $MY_IP"

EXISTING_RULES_JSON="$(aws ec2 describe-security-groups --region "$AWS_REGION" \
  --group-ids "$SG_ID" \
  --query 'SecurityGroups[0].IpPermissions[?FromPort==`22`]' --output json)"
if [[ "$EXISTING_RULES_JSON" != "[]" ]]; then
  aws ec2 revoke-security-group-ingress --region "$AWS_REGION" --group-id "$SG_ID" \
    --ip-permissions "$EXISTING_RULES_JSON" >/dev/null 2>&1 || true
fi

aws ec2 authorize-security-group-ingress --region "$AWS_REGION" --group-id "$SG_ID" \
  --protocol tcp --port 22 --cidr "$MY_CIDR" >/dev/null
echo "[1_setup] SSH ingress: $MY_CIDR → port 22"

TMP_CFG="$(mktemp)"
{
  grep -v -E '^(S3_BUCKET|EC2_SG_ID)=' "$CLOUD_DIR/config.env" || true
  echo "# Resolved at setup (do not edit by hand):"
  echo "S3_BUCKET=$S3_BUCKET"
  echo "EC2_SG_ID=$SG_ID"
} > "$TMP_CFG"
mv "$TMP_CFG" "$CLOUD_DIR/config.env"

echo
echo "[1_setup] ✅ Setup complete."
echo "  Bucket:           s3://$S3_BUCKET"
echo "  Role:             $EC2_ROLE_NAME"
echo "  Keypair PEM:      $PEM_PATH"
echo "  Security group:   $SG_ID"
echo
echo "Next: bash cloud/laptop/2_sync_to_cloud.sh"
