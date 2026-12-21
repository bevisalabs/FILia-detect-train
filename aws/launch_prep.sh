#!/usr/bin/env bash
# Launch the CPU preparation stage on a Spot c7a/c7i-class instance (no GPU).
#
#   aws/launch_prep.sh                       # uses aws/config.env
#   FDT_DATASET=v1-512 FDT_TILE=512 aws/launch_prep.sh
#   FDT_DRY_RUN=1 aws/launch_prep.sh         # print what would launch, call no AWS API
#   FDT_SELFTEST_MINUTES=20 FDT_DATASET=access-test-1 FDT_PREP_INSTANCE_TYPES=c7i.xlarge \
#     FDT_PREP_ROOT_GB=20 FDT_PREP_MAX_HOURS=1 aws/launch_prep.sh   # access test, see docs/AWS-TRAINING.md
#   FDT_STEGO_BENCH=4000 FDT_DATASET=stego-bench-1 FDT_MANIFESTS=data/covers-openimages-train-100000.toml \
#     FDT_PREP_ROOT_GB=40 FDT_PREP_MAX_HOURS=1 aws/launch_prep.sh   # stego speed benchmark
#
# The instance downloads the covers listed in $FDT_MANIFESTS (hash-verified), builds tiles,
# embeds stego with conseal on all cores, writes shards, uploads them to
# s3://$FDT_BUCKET/$FDT_PREFIX/datasets/$FDT_DATASET/ and terminates itself.
# A full run needs a benchmark of the same commit on the same type first (FDT_STEGO_BENCH=...,
# see docs/AWS-TRAINING.md "Benchmark before every full run"); FDT_SKIP_BENCH=1 = owner's OK only.
# You can run the same thing on a laptop instead: FDT_BUCKET=... prep/run_prep.sh
set -Eeuo pipefail
# shellcheck source=aws/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
load_config

export FDT_RUN_ID="prep-${FDT_DATASET}"
[[ "$FDT_DATASET" =~ ^[A-Za-z0-9._-]+$ ]] || die "FDT_DATASET may only contain [A-Za-z0-9._-]"
if [[ "${FDT_DRY_RUN:-0}" == 1 ]]; then
  log "dry run: region ${AWS_REGION}, run ${FDT_RUN_ID}, dataset ${FDT_DATASET}, tile ${FDT_TILE:-256}, methods ${FDT_METHODS:-}"
  log "covers: ${FDT_TILES_PER_IMAGE:-1} tile(s)/photo, QF ${FDT_QFS:-75,90,95}, double-compressed share ${FDT_DOUBLE_SHARE:-0} (QF1 ${FDT_QF1S:-as QF})"
  log "types: ${FDT_PREP_INSTANCE_TYPES}; market ${FDT_PREP_MARKET:-spot}; max ${FDT_PREP_MAX_HOURS:-8} h (+ up to ${FDT_EXTEND_CAP_HOURS:-6} h via aws/control.sh extend); root ${FDT_PREP_ROOT_GB:-300} GB"
  if [[ -n "${FDT_SELFTEST_MINUTES:-}" ]]; then log "job: self-test, idles ${FDT_SELFTEST_MINUTES} min, uploads no dataset"
  elif [[ -n "${FDT_STEGO_BENCH:-}" ]]; then log "job: stego benchmark on ${FDT_STEGO_BENCH} covers, uploads no dataset"
  elif [[ -n "${FDT_SYNTHETIC:-}" ]]; then log "job: ${FDT_SYNTHETIC} synthetic covers"
  elif [[ -n "${FDT_OI_TRAIN_N:-}" ]]; then log "job: Open Images train manifest of ${FDT_OI_TRAIN_N} covers"
  else log "job: manifests '${FDT_MANIFESTS}'"; fi
  if [[ -f "${FDT_SSH_KEY}.pub" ]]; then log "SSH key: ${FDT_SSH_KEY}.pub"; else log "SSH key: none (aws/ssh-key.sh)"; fi
  log "security group: ${FDT_SECURITY_GROUP_ID:-(default; port 22 closed)}"
  if [[ -n "${FDT_STEGO_BENCH:-}${FDT_SELFTEST_MINUTES:-}${FDT_SYNTHETIC:-}" ]]; then log "benchmark gate: exempt"
  else log "benchmark gate: needs bench/prep/<type>/$(git -C "$REPO_DIR" rev-parse --short=12 HEAD).json (verdict ok, <= ${FDT_BENCH_MAX_AGE_DAYS:-7} days) for one of the types${FDT_SKIP_BENCH:+; SKIPPED (FDT_SKIP_BENCH)}"; fi
  log "dry run: nothing launched, no AWS API called"
  exit 0
fi
if s3_exists "${S3_BASE}/datasets/${FDT_DATASET}/dataset.json"; then
  die "dataset ${FDT_DATASET} already exists in S3; pick a new FDT_DATASET (datasets are immutable)"
fi
if [[ -n "${FDT_STEGO_BENCH:-}${FDT_SELFTEST_MINUTES:-}${FDT_SYNTHETIC:-}" ]]; then
  log "benchmark/self-test/smoke run: exempt from the benchmark gate"
else
  require_bench prep FDT_PREP_INSTANCE_TYPES
fi
upload_code
export FDT_CODE_URI="$CODE_URI" FDT_CODE_SHA="$CODE_SHA"
if [[ -n "${FDT_SELFTEST_MINUTES:-}" ]]; then
  log "prep ${FDT_DATASET}: self-test, the job idles ${FDT_SELFTEST_MINUTES} min and uploads no dataset"
elif [[ -n "${FDT_OI_TRAIN_N:-}" ]]; then
  log "prep ${FDT_DATASET}: builds an Open Images train manifest of ${FDT_OI_TRAIN_N} covers on the instance, tile ${FDT_TILE:-256}, methods ${FDT_METHODS:-}"
else
  log "prep ${FDT_DATASET}: manifests '${FDT_MANIFESTS}', tile ${FDT_TILE:-256}, methods ${FDT_METHODS:-}"
fi

launch_and_watch prep "$FDT_PREP_AMI_SSM" "${FDT_PREP_ROOT_GB:-300}" "${FDT_PREP_MAX_HOURS:-8}" \
  "$AWS_DIR/bootstrap-prep.sh" "${S3_BASE}/datasets/${FDT_DATASET}/dataset.json" \
  "$FDT_PREP_INSTANCE_TYPES" "${FDT_PREP_MARKET:-spot}" \
  FDT_BUCKET FDT_PREFIX FDT_DATASET FDT_RUN_ID FDT_CODE_URI FDT_UV_VERSION FDT_MANIFESTS FDT_OI_TRAIN_N \
  FDT_SYNTHETIC FDT_SELFTEST_MINUTES FDT_STEGO_BENCH FDT_STEGO_BENCH_VARIANTS FDT_STEGO_WORKERS FDT_CODE_SHA FDT_TILE FDT_TILES_PER_IMAGE FDT_QFS FDT_DOUBLE_SHARE FDT_QF1S FDT_MAX_TILE_OVERLAP FDT_METHODS FDT_EVAL_ONLY_FAMILIES AWS_REGION AWS_DEFAULT_REGION
