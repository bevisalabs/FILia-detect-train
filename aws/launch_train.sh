#!/usr/bin/env bash
# Launch the GPU training stage (M6) on a Spot instance (on-demand fallback optional).
#
#   aws/launch_train.sh                      # uses aws/config.env
#   FDT_RUN_ID=m6-b0-lr3e4 FDT_TRAIN_ARGS="--epochs 30 --lr 3e-4" aws/launch_train.sh
#   FDT_TRAIN_MARKET=on-demand aws/launch_train.sh
#   FDT_PROFILE=cheap aws/launch_train.sh    # cheap | default | fast | multi, see docs/AWS-TRAINING.md
#   FDT_PROFILE=multi FDT_TRAIN_ARGS="--epochs 25 --stem-stride 1 --lr-scale linear" aws/launch_train.sh
#                                            # 8x H200 (p5en.48xlarge), Spot only, torchrun + DDP
#   FDT_DRY_RUN=1 FDT_PROFILE=fast aws/launch_train.sh   # print the resolved choice, call no AWS API
#
# The instance pulls s3://$FDT_BUCKET/$FDT_PREFIX/datasets/$FDT_DATASET/, trains, checkpoints to
# s3://.../runs/$FDT_RUN_ID/, exports ONNX, writes DONE.json and terminates itself.
# With FDT_WATCH=1 this script stays attached and relaunches after Spot interruptions.
set -Eeuo pipefail
# shellcheck source=aws/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
load_config
apply_train_profile
check_multi_gpu_market

export FDT_RUN_ID="${FDT_RUN_ID:-m6-$(date -u +%Y%m%d-%H%M%S)}"
[[ "$FDT_RUN_ID" =~ ^[A-Za-z0-9._-]+$ ]] || die "FDT_RUN_ID may only contain [A-Za-z0-9._-]"
if [[ "${FDT_DRY_RUN:-0}" == 1 ]]; then
  log "dry run: profile '${FDT_PROFILE:-(none)}', region ${AWS_REGION}, run ${FDT_RUN_ID}, dataset ${FDT_DATASET}"
  log "types: ${FDT_TRAIN_INSTANCE_TYPES}; market ${FDT_TRAIN_MARKET:-spot}; on-demand fallback ${FDT_ONDEMAND_FALLBACK:-0}; max ${FDT_TRAIN_MAX_HOURS:-12} h; extension cap ${FDT_EXTEND_CAP_HOURS:-6} h"
  log "args: '${FDT_TRAIN_ARGS:-}'"
  check_train_budget
  log "dry run: nothing launched, no AWS API called"
  exit 0
fi
s3_exists "${S3_BASE}/datasets/${FDT_DATASET}/dataset.json" \
  || die "dataset ${FDT_DATASET} not found in ${S3_BASE}/datasets/ - run the prep stage first"

upload_code
export FDT_CODE_URI="$CODE_URI"
log "run ${FDT_RUN_ID}: dataset ${FDT_DATASET}, args '${FDT_TRAIN_ARGS:-}', code ${CODE_URI}"
log "profile '${FDT_PROFILE:-(none)}'; types: ${FDT_TRAIN_INSTANCE_TYPES}; market ${FDT_TRAIN_MARKET:-spot}; max ${FDT_TRAIN_MAX_HOURS} h"
check_train_budget

launch_and_watch train "$FDT_TRAIN_AMI_SSM" "${FDT_TRAIN_ROOT_GB:-120}" "${FDT_TRAIN_MAX_HOURS:-12}" \
  "$AWS_DIR/bootstrap-train.sh" "${S3_BASE}/runs/${FDT_RUN_ID}/DONE.json" \
  "$FDT_TRAIN_INSTANCE_TYPES" "${FDT_TRAIN_MARKET:-spot}" \
  FDT_BUCKET FDT_PREFIX FDT_DATASET FDT_RUN_ID FDT_TRAIN_ARGS FDT_CODE_URI FDT_UV_VERSION \
  FDT_EXTRA_MODELS FDT_EXTRA_MODELS_DEMO \
  AWS_REGION AWS_DEFAULT_REGION

log "results: aws/results.sh ${FDT_RUN_ID}"
