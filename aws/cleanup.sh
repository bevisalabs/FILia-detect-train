#!/usr/bin/env bash
# Cost hygiene: find (and optionally terminate) instances started by these scripts, and show
# what is stored in the bucket.
#
#   aws/cleanup.sh                  # report only
#   aws/cleanup.sh --terminate      # terminate every running fdt-* instance
#   aws/cleanup.sh --delete-ckpt    # delete checkpoints of finished runs (keeps model + metrics)
set -Eeuo pipefail
# shellcheck source=aws/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
load_config

# shellcheck disable=SC2016  # backticks are JMESPath literals, not shell
ids="$(aws ec2 describe-instances \
  --filters Name=tag-key,Values=fdt-role Name=instance-state-name,Values=pending,running,stopping,stopped \
  --query 'Reservations[].Instances[].[InstanceId,InstanceType,InstanceLifecycle,State.Name,Tags[?Key==`Name`]|[0].Value]' \
  --output text)"
if [[ -n "$ids" ]]; then
  log "instances still alive:"; echo "$ids" >&2
  if [[ "${1:-}" == --terminate ]]; then
    # shellcheck disable=SC2046
    aws ec2 terminate-instances --instance-ids $(awk '{print $1}' <<< "$ids") >/dev/null
    log "terminate requested"
  fi
else
  log "no fdt instances running"
fi

vols="$(aws ec2 describe-volumes --filters Name=tag-key,Values=fdt-role Name=status,Values=available \
  --query 'Volumes[].[VolumeId,Size]' --output text)"
[[ -z "$vols" ]] || { log "unattached fdt volumes (cost money, delete them):"; echo "$vols" >&2; }

if [[ "${1:-}" == --delete-ckpt ]]; then
  aws s3 ls "${S3_BASE}/runs/" | awk '{print $2}' | tr -d / | while read -r r; do
    if s3_exists "${S3_BASE}/runs/${r}/DONE.json"; then
      aws s3 rm --only-show-errors --recursive "${S3_BASE}/runs/${r}/ckpt/"
      log "deleted checkpoints of $r"
    fi
  done
fi
log "bucket usage:"
aws s3 ls --summarize --human-readable --recursive "${S3_BASE}/" | tail -n 2 >&2
