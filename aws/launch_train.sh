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
#   FDT_BENCH=1 aws/launch_train.sh          # benchmark: the same settings, 600 steps; writes the
#                                            # record a full run needs (docs/AWS-TRAINING.md)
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

if [[ "${FDT_BENCH:-0}" == 1 ]]; then
  # benchmark = the real run's settings, cut to a few hundred steps (later flags win in argparse)
  FDT_TRAIN_ARGS="${FDT_TRAIN_ARGS:-} --epochs 1 --max-steps ${FDT_BENCH_STEPS:-600} --log-every 100 --no-export"
  export FDT_TRAIN_ARGS
  FDT_RUN_ID="${FDT_RUN_ID:-bench-$(date -u +%Y%m%d-%H%M%S)}"
fi
export FDT_RUN_ID="${FDT_RUN_ID:-m6-$(date -u +%Y%m%d-%H%M%S)}"
[[ "$FDT_RUN_ID" =~ ^[A-Za-z0-9._-]+$ ]] || die "FDT_RUN_ID may only contain [A-Za-z0-9._-]"
if [[ "${FDT_DRY_RUN:-0}" == 1 ]]; then
  log "dry run: profile '${FDT_PROFILE:-(none)}', region ${AWS_REGION}, run ${FDT_RUN_ID}, dataset ${FDT_DATASET}"
  log "types: ${FDT_TRAIN_INSTANCE_TYPES}; market ${FDT_TRAIN_MARKET:-spot}; on-demand fallback ${FDT_ONDEMAND_FALLBACK:-0}; max ${FDT_TRAIN_MAX_HOURS:-12} h; extension cap ${FDT_EXTEND_CAP_HOURS:-6} h"
  log "args: '${FDT_TRAIN_ARGS:-}'"
  check_train_budget
  if is_train_bench; then log "benchmark gate: exempt (benchmark run)"
  else log "benchmark gate: needs bench/train/<type>/$(git -C "$REPO_DIR" rev-parse --short=12 HEAD).json (verdict ok, <= ${FDT_BENCH_MAX_AGE_DAYS:-7} days) for one of the types${FDT_SKIP_BENCH:+; SKIPPED (FDT_SKIP_BENCH)}"; fi
  log "dry run: nothing launched, no AWS API called"
  exit 0
fi
s3_exists "${S3_BASE}/datasets/${FDT_DATASET}/dataset.json" \
  || die "dataset ${FDT_DATASET} not found in ${S3_BASE}/datasets/ - run the prep stage first"

if is_train_bench; then
  log "benchmark run (FDT_BENCH=1 or --max-steps <= 2000): exempt from the benchmark gate"
else
  require_bench train FDT_TRAIN_INSTANCE_TYPES
fi
upload_code
export FDT_CODE_URI="$CODE_URI" FDT_CODE_SHA="$CODE_SHA"
log "run ${FDT_RUN_ID}: dataset ${FDT_DATASET}, args '${FDT_TRAIN_ARGS:-}', code ${CODE_URI}"
log "profile '${FDT_PROFILE:-(none)}'; types: ${FDT_TRAIN_INSTANCE_TYPES}; market ${FDT_TRAIN_MARKET:-spot}; max ${FDT_TRAIN_MAX_HOURS} h"
check_train_budget

launch_and_watch train "$FDT_TRAIN_AMI_SSM" "${FDT_TRAIN_ROOT_GB:-120}" "${FDT_TRAIN_MAX_HOURS:-12}" \
  "$AWS_DIR/bootstrap-train.sh" "${S3_BASE}/runs/${FDT_RUN_ID}/DONE.json" \
  "$FDT_TRAIN_INSTANCE_TYPES" "${FDT_TRAIN_MARKET:-spot}" \
  FDT_BUCKET FDT_PREFIX FDT_DATASET FDT_RUN_ID FDT_TRAIN_ARGS FDT_CODE_URI FDT_UV_VERSION \
  FDT_EXTRA_MODELS FDT_EXTRA_MODELS_DEMO FDT_BENCH FDT_CODE_SHA \
  AWS_REGION AWS_DEFAULT_REGION

log "results: aws/results.sh ${FDT_RUN_ID}"
