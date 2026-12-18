#!/usr/bin/env bash
# Launch the CPU preparation stage on a Spot c7a/c7i-class instance (no GPU).
#
#   aws/launch_prep.sh                       # uses aws/config.env
#   FDT_DATASET=v1-512 FDT_TILE=512 aws/launch_prep.sh
#
# The instance downloads the covers listed in $FDT_MANIFESTS (hash-verified), builds tiles,
# embeds stego with conseal on all cores, writes shards, uploads them to
# s3://$FDT_BUCKET/$FDT_PREFIX/datasets/$FDT_DATASET/ and terminates itself.
# You can run the same thing on a laptop instead: FDT_BUCKET=... prep/run_prep.sh
set -Eeuo pipefail
# shellcheck source=aws/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
load_config

export FDT_RUN_ID="prep-${FDT_DATASET}"
[[ "$FDT_DATASET" =~ ^[A-Za-z0-9._-]+$ ]] || die "FDT_DATASET may only contain [A-Za-z0-9._-]"
if s3_exists "${S3_BASE}/datasets/${FDT_DATASET}/dataset.json"; then
  die "dataset ${FDT_DATASET} already exists in S3; pick a new FDT_DATASET (datasets are immutable)"
fi
upload_code
export FDT_CODE_URI="$CODE_URI"
if [[ -n "${FDT_OI_TRAIN_N:-}" ]]; then
  log "prep ${FDT_DATASET}: builds an Open Images train manifest of ${FDT_OI_TRAIN_N} covers on the instance, tile ${FDT_TILE}, methods ${FDT_METHODS}"
else
  log "prep ${FDT_DATASET}: manifests '${FDT_MANIFESTS}', tile ${FDT_TILE}, methods ${FDT_METHODS}"
fi

launch_and_watch prep "$FDT_PREP_AMI_SSM" "${FDT_PREP_ROOT_GB:-300}" "${FDT_PREP_MAX_HOURS:-8}" \
  "$AWS_DIR/bootstrap-prep.sh" "${S3_BASE}/datasets/${FDT_DATASET}/dataset.json" \
  "$FDT_PREP_INSTANCE_TYPES" "${FDT_PREP_MARKET:-spot}" \
  FDT_BUCKET FDT_PREFIX FDT_DATASET FDT_RUN_ID FDT_CODE_URI FDT_UV_VERSION FDT_MANIFESTS FDT_OI_TRAIN_N \
  FDT_TILE FDT_TILES_PER_IMAGE FDT_METHODS FDT_EVAL_ONLY_FAMILIES AWS_REGION AWS_DEFAULT_REGION
