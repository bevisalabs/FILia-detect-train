#!/bin/bash
# EC2 user-data body for the CPU prep instance (Ubuntu 24.04, root via cloud-init, first boot).
# aws/launch_prep.sh prepends `export FDT_...=...` lines and aws/instance-prelude.sh.
set -Eeuo pipefail
exec > >(tee -a /var/log/fdt-bootstrap.log) 2>&1
echo "[bootstrap] $(date -u) role=prep dataset=${FDT_DATASET}"

shutdown -h "+$(( ${FDT_MAX_HOURS:-8} * 60 ))" "fdt max runtime reached"
on_err() {
  echo "[bootstrap] FAILED at line $1"
  aws s3 cp /var/log/fdt-bootstrap.log \
    "s3://${FDT_BUCKET}/${FDT_PREFIX}/logs/prep-bootstrap-$(date +%s).log" || true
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
# Prep deps only (conseal, jpeglib, pillow, boto3). No torch here.
sudo -u ubuntu -H bash -c 'cd /opt/fdt && uv sync --frozen --group prep'
trap - ERR
fdt_phase prep
sudo -u ubuntu -H bash -c 'source /opt/fdt/run.env; export FDT_ROOT=/opt/fdt-data FDT_SHUTDOWN=1; sudo mkdir -p /opt/fdt-data; sudo chown ubuntu:ubuntu /opt/fdt-data; cd /opt/fdt && exec bash prep/run_prep.sh'
