#!/bin/bash
# user_data.sh — runs once at instance boot as root.
# Placeholders __S3_BUCKET__, __AWS_REGION__, etc. are replaced by 3_launch.sh.

set -eux
exec >> /var/log/user-data.log 2>&1

S3_BUCKET="__S3_BUCKET__"
AWS_REGION="__AWS_REGION__"
RUN_MODE="__RUN_MODE__"
EC2_WORKERS="__EC2_WORKERS__"
METHODS="__METHODS__"
RESULTS_SYNC_INTERVAL="__RESULTS_SYNC_INTERVAL__"
POST_RUN_GRACE="__POST_RUN_GRACE__"
PINODE_WARM_START="__PINODE_WARM_START__"

REPO_DIR="/home/ec2-user/pinode-mic"
USER="ec2-user"

dnf -y update
dnf -y install \
  git tmux htop tar gzip jq \
  python3.11 python3.11-pip python3.11-devel \
  gcc gcc-c++ make \
  awscli-2 || dnf -y install awscli

alternatives --set python3 /usr/bin/python3.11 || true
ln -sf /usr/bin/python3.11 /usr/local/bin/python3
ln -sf /usr/bin/pip3.11    /usr/local/bin/pip3

mkdir -p "$REPO_DIR"
cd "$REPO_DIR"

for attempt in 1 2 3 4 5; do
  if aws s3 cp "s3://$S3_BUCKET/state/repo.tar.gz" /tmp/repo.tar.gz --region "$AWS_REGION"; then
    break
  fi
  echo "[bootstrap] S3 download failed, retry $attempt/5 in 15s"
  sleep 15
done

tar xzf /tmp/repo.tar.gz -C "$REPO_DIR"
rm -f /tmp/repo.tar.gz

# If Phase 1 logs were synced, restore them so EC2 can skip Phase 1
if aws s3 ls "s3://$S3_BUCKET/state/logs/" --region "$AWS_REGION" >/dev/null 2>&1; then
  echo "[bootstrap] Restoring logs/ from S3 (Phase 1 winners, checkpoints)"
  mkdir -p "$REPO_DIR/logs"
  aws s3 sync "s3://$S3_BUCKET/state/logs/" "$REPO_DIR/logs/" --region "$AWS_REGION" || true
fi

chown -R "$USER:$USER" "$REPO_DIR"

sudo -u "$USER" -i bash <<'EOSU'
set -eux
cd /home/ec2-user/pinode-mic
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip wheel setuptools
pip install -r requirements.txt
EOSU

sudo -u "$USER" -i tmux new-session -d -s pinode \
  "cd $REPO_DIR && source .venv/bin/activate && \
   S3_BUCKET=$S3_BUCKET \
   AWS_DEFAULT_REGION=$AWS_REGION \
   RUN_MODE=$RUN_MODE \
   EC2_WORKERS=$EC2_WORKERS \
   METHODS='$METHODS' \
   RESULTS_SYNC_INTERVAL=$RESULTS_SYNC_INTERVAL \
   POST_RUN_GRACE=$POST_RUN_GRACE \
   PINODE_WARM_START=$PINODE_WARM_START \
   bash cloud/ec2/run_pinode.sh 2>&1 | tee -a /home/ec2-user/run_pinode.log"

echo "[bootstrap] tmux session 'pinode' started; ec2-user owns it."
echo "[bootstrap] Reattach with: sudo -u ec2-user tmux attach -t pinode"
echo "[bootstrap] Done at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
