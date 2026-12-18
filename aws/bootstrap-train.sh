#!/bin/bash
# EC2 user-data body for the GPU training instance (runs as root via cloud-init, first boot).
# aws/launch_train.sh prepends `export FDT_...=...` lines and aws/instance-prelude.sh;
# see aws/common.sh make_user_data.
set -Eeuo pipefail
exec > >(tee -a /var/log/fdt-bootstrap.log) 2>&1
echo "[bootstrap] $(date -u) role=train run=${FDT_RUN_ID} dataset=${FDT_DATASET}"

# Safeguard 1: hard runtime cap. shutdown -> instance terminates (InstanceInitiatedShutdownBehavior).
shutdown -h "+$(( ${FDT_MAX_HOURS:-12} * 60 ))" "fdt max runtime reached"
# Safeguard 2: any bootstrap failure powers off instead of idling on a paid GPU.
on_err() {
  echo "[bootstrap] FAILED at line $1"
  aws s3 cp /var/log/fdt-bootstrap.log \
    "s3://${FDT_BUCKET}/${FDT_PREFIX}/runs/${FDT_RUN_ID}/logs/bootstrap-$(date +%s).log" || true
  systemctl stop fdt-agent 2>/dev/null || true
  shutdown -h now
}
trap 'on_err $LINENO' ERR
# SSH key, heartbeat/control agent (aws/instance-prelude.sh); never aborts the job
fdt_access_setup

fdt_phase setup

command -v aws >/dev/null || snap install aws-cli --classic
curl -LsSf "https://astral.sh/uv/${FDT_UV_VERSION}/install.sh" | env UV_INSTALL_DIR=/usr/local/bin UV_NO_MODIFY_PATH=1 sh

mkdir -p /opt/fdt
aws s3 cp --only-show-errors "${FDT_CODE_URI}" /tmp/fdt-code.tar.gz
tar -xzf /tmp/fdt-code.tar.gz -C /opt/fdt
chown -R ubuntu:ubuntu /opt/fdt
fdt_phase deps

export -p | grep -E '^declare -x (FDT_[A-Z0-9_]*|AWS_REGION|AWS_DEFAULT_REGION)=' > /opt/fdt/run.env
# Train + export deps only (torch, timm, onnx, boto3). No prep deps on the GPU box.
# The CPU models (M1/M3) add the small "cpu" group only when they are asked for.
groups="--group train --group export"
[[ -n "${FDT_EXTRA_MODELS:-}" ]] && groups+=" --group cpu"
sudo -u ubuntu -H bash -c "cd /opt/fdt && uv sync --frozen ${groups}"
trap - ERR
fdt_phase train
# run_train.sh powers the instance off when it finishes (success or failure).
sudo -u ubuntu -H bash -c 'source /opt/fdt/run.env; cd /opt/fdt && exec bash train/run_train.sh'
