#!/usr/bin/env bash
# GPU-box entry point (started by aws/user-data-train.sh, or by hand on any GPU machine).
#
#   1. put the prepared shards on the fastest local disk (instance-store NVMe if present),
#   2. watch for a Spot interruption notice and tell the trainer to checkpoint,
#   3. run train/m6_jpeg_stego.py (resumes from S3 automatically),
#   4. upload the console log, then power off (the instance terminates) unless FDT_NO_SHUTDOWN=1.
#
# No data preparation happens here: no downloads from the internet, no JPEG work, no stego.
#
# Required env: FDT_BUCKET, FDT_DATASET, FDT_RUN_ID
# Optional env: FDT_PREFIX (default filia-detect), FDT_TRAIN_ARGS, FDT_DATA_ROOT, FDT_NO_SHUTDOWN,
#               FDT_NPROC (processes/GPUs; default: the GPUs nvidia-smi lists. More than one ->
#               torchrun + DDP, shards unpacked to ${DATA_ROOT}/unpacked/, see docs/AWS-TRAINING.md),
#               FDT_EXTRA_MODELS ("m1_names m3_structure": CPU models to train after M6 on this box),
#               FDT_EXTRA_MODELS_DEMO=1 (train those on built-in demo data, a wiring test)
set -Eeuo pipefail

: "${FDT_BUCKET:?set FDT_BUCKET}"
: "${FDT_DATASET:?set FDT_DATASET (dataset version under datasets/)}"
: "${FDT_RUN_ID:?set FDT_RUN_ID}"
FDT_PREFIX="${FDT_PREFIX:-filia-detect}"
FDT_TRAIN_ARGS="${FDT_TRAIN_ARGS:-}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
S3_BASE="s3://${FDT_BUCKET}/${FDT_PREFIX}"
S3_RUN="${S3_BASE}/runs/${FDT_RUN_ID}"

log() { printf '[run_train %(%H:%M:%S)T] %s\n' -1 "$*"; }

# Until finish() is installed below, any failure must still power the box off, or a paid GPU
# idles until the hard stop (seen on 2026-12-18: a failed mount ended the script early).
# shellcheck disable=SC2329  # invoked via trap
early_exit() {
  local rc=$?
  log "early exit (code ${rc}) before the trainer started"
  if [[ "${FDT_NO_SHUTDOWN:-0}" != "1" ]]; then sudo shutdown -h now || true; fi
}
trap early_exit EXIT

# ---------------------------------------------------------------- 1. fast local disk
# The Deep Learning AMI mounts the instance-store NVMe itself (dlami-nvme.service, LVM, at
# /opt/dlami/nvme); use that. Elsewhere format a bare instance-store disk. Any problem falls back
# to the root volume: slower, never fatal.
pick_data_root() {
  if [[ -n "${FDT_DATA_ROOT:-}" ]]; then echo "$FDT_DATA_ROOT"; return; fi
  local dev dlami=/opt/dlami/nvme
  if systemctl list-unit-files dlami-nvme.service >/dev/null 2>&1 \
     && systemctl cat dlami-nvme.service >/dev/null 2>&1; then
    for _ in $(seq 24); do   # up to 2 min for the AMI's own mount
      mountpoint -q "$dlami" && break
      sleep 5
    done
    if mountpoint -q "$dlami" && sudo mkdir -p "$dlami/fdt" && sudo chown "$(id -u):$(id -g)" "$dlami/fdt"; then
      echo "$dlami/fdt"
      return
    fi
  fi
  # instance-store NVMe (g5/g6/g6e have one 250 GB+ local SSD); never the EBS root volume
  for dev in /dev/nvme*n1; do
    [[ -b "$dev" ]] || continue
    [[ "$(cat "/sys/block/$(basename "$dev")/device/model" 2>/dev/null)" == *"Instance Storage"* ]] || continue
    if findmnt -S "$dev" >/dev/null; then
      findmnt -n -o TARGET -S "$dev"
      return
    fi
    # in use by something else (LVM, RAID, a filesystem someone else mounts): leave it alone
    [[ -z "$(lsblk -n -o FSTYPE "$dev" 2>/dev/null | tr -d '[:space:]')" ]] || continue
    [[ -z "$(ls -A "/sys/block/$(basename "$dev")/holders" 2>/dev/null)" ]] || continue
    if sudo mkfs.ext4 -q -F -E nodiscard "$dev" >&2 && sudo mkdir -p /mnt/fdt \
       && sudo mount -o noatime "$dev" /mnt/fdt && sudo chown "$(id -u):$(id -g)" /mnt/fdt; then
      echo /mnt/fdt
      return
    fi
    log "could not use ${dev}; falling back to the root volume" >&2
  done
  mkdir -p "$HOME/fdt-data"
  echo "$HOME/fdt-data"
}
DATA_ROOT="$(pick_data_root)" || DATA_ROOT="$HOME/fdt-data"
DATA_DIR="${DATA_ROOT}/datasets/${FDT_DATASET}"
mkdir -p "${DATA_ROOT}/features"
RUN_DIR="${DATA_ROOT}/runs/${FDT_RUN_ID}"
STOP_FILE="${RUN_DIR}/STOP"
mkdir -p "$DATA_DIR" "$RUN_DIR"
rm -f "$STOP_FILE"
exec > >(tee -a "${RUN_DIR}/console.log") 2>&1
log "data root ${DATA_ROOT}; dataset ${FDT_DATASET}; run ${S3_RUN}"

# On an instance, /var/lib/fdt (aws/instance-prelude.sh) tells fdt-agent where the logs and the
# stop file are; aws/control.sh TARGET stop makes the agent create STOP_FILE, so the trainer
# checkpoints to S3 and exits exactly as on a Spot interruption notice.
FDT_STATE=/var/lib/fdt
fdt_state() { [[ -w "$FDT_STATE/job.env" ]] && printf '%s\n' "$@" >> "$FDT_STATE/job.env" || true; }
stop_requested() { [[ -f "$FDT_STATE/stop-requested" ]]; }
fdt_state "FDT_JOB_LOG=${RUN_DIR}/console.log" "FDT_TRAIN_LOG=${RUN_DIR}/train_log.jsonl" \
  "FDT_STOP_FILE=${STOP_FILE}"

# shellcheck disable=SC2329  # invoked via trap
finish() {
  local rc=$?
  log "trainer exit code ${rc}"
  fdt_state "FDT_EXIT_CODE=${rc}"
  aws s3 cp --only-show-errors "${RUN_DIR}/console.log" "${S3_RUN}/logs/console-$(date +%s).log" || true
  if [[ "${FDT_NO_SHUTDOWN:-0}" != "1" ]]; then
    log "powering off (instance terminates: InstanceInitiatedShutdownBehavior=terminate)"
    sudo systemctl stop fdt-agent 2>/dev/null || true   # final heartbeat while the network is up
    sudo shutdown -h now || true
  fi
}
trap finish EXIT

# ---------------------------------------------------------------- 2. pull shards (in-region S3 -> EC2 is free)
aws configure set default.s3.max_concurrent_requests 64
t0=$SECONDS
aws s3 sync --only-show-errors "${S3_BASE}/datasets/${FDT_DATASET}" "$DATA_DIR"
log "dataset synced in $((SECONDS - t0)) s ($(du -sh "$DATA_DIR" | cut -f1))"
if stop_requested; then log "stop requested (aws/control.sh) before training started"; exit 3; fi

# ---------------------------------------------------------------- 3. spot interruption watcher (IMDSv2)
spot_watch() {
  while sleep 5; do
    local tok code
    tok=$(curl -s -m 2 -X PUT http://169.254.169.254/latest/api/token \
      -H "X-aws-ec2-metadata-token-ttl-seconds: 300") || continue
    code=$(curl -s -m 2 -o /dev/null -w '%{http_code}' -H "X-aws-ec2-metadata-token: $tok" \
      http://169.254.169.254/latest/meta-data/spot/instance-action) || continue
    if [[ "$code" == "200" ]]; then
      log "spot interruption notice received - asking trainer to checkpoint"
      touch "$STOP_FILE"
      return
    fi
  done
}
spot_watch &
WATCH_PID=$!

# ---------------------------------------------------------------- 4. train
cd "$REPO_DIR"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
# One GPU: the trainer as before. Several: one process per GPU under torchrun (DDP over NCCL);
# the shards are unpacked once to uncompressed .npy on the fast disk and memory-mapped.
NGPU=0
if [[ "${FDT_DEVICE:-cuda}" == cuda* ]]; then
  NGPU="$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ' || true)"
fi
NPROC="${FDT_NPROC:-$NGPU}"
[[ "$NPROC" =~ ^[0-9]+$ ]] || NPROC=1
if (( NPROC > 1 )); then
  launcher=(python -I -m torch.distributed.run --standalone --nproc_per_node "$NPROC"
            -m train.m6_jpeg_stego --cache-dir "${DATA_ROOT}/unpacked/${FDT_DATASET}")
  export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
  log "multi-GPU: ${NPROC} processes (torchrun, DDP); --batch-size is per GPU"
else
  NPROC=1
  launcher=(python -I -m train.m6_jpeg_stego)
fi
fdt_state "FDT_WORLD_SIZE=${NPROC}" "FDT_GPUS=${NGPU}"
rm -f "${RUN_DIR}/INTERRUPTED"
# Benchmark run (FDT_BENCH=1 or --max-steps <= 2000): sample GPU use and the CPU split for the
# record a full run needs (fdtlib/benchrec.py, aws/bench_check.py)
BENCH=0
if [[ "${FDT_BENCH:-0}" == 1 ]] || { [[ " ${FDT_TRAIN_ARGS} " =~ \ --max-steps[=\ ]+([0-9]+)\  ]] \
     && (( BASH_REMATCH[1] > 0 && BASH_REMATCH[1] <= 2000 )); }; then
  BENCH=1
  cpu0="$(head -n1 /proc/stat | cut -d' ' -f3-)"
  nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -l 5 \
    > "${RUN_DIR}/gpu-util.txt" 2>/dev/null &
  GPU_PID=$!
fi
set +e
# shellcheck disable=SC2086  # FDT_TRAIN_ARGS is intentionally word-split
uv run --frozen --no-sync "${launcher[@]}" \
  --data "$DATA_DIR" --run-dir "$RUN_DIR" --s3-run "$S3_RUN" --stop-file "$STOP_FILE" \
  --device "${FDT_DEVICE:-cuda}" ${FDT_TRAIN_ARGS}
rc=$?
set -e
# torchrun reports any worker exit as 1; the trainer marks a checkpoint-and-stop itself
[[ "$rc" != 0 && -f "${RUN_DIR}/INTERRUPTED" ]] && rc=3
kill "$WATCH_PID" 2>/dev/null || true
if [[ "$BENCH" == 1 ]]; then
  cpu1="$(head -n1 /proc/stat | cut -d' ' -f3-)"
  kill "$GPU_PID" 2>/dev/null || true
  tok="$(curl -s -m 2 -X PUT http://169.254.169.254/latest/api/token \
    -H 'X-aws-ec2-metadata-token-ttl-seconds: 60' || true)"
  itype="$(curl -s -m 2 -H "X-aws-ec2-metadata-token: ${tok}" \
    http://169.254.169.254/latest/meta-data/instance-type || true)"
  if [[ "$rc" == 0 && -n "${FDT_CODE_SHA:-}" && "$itype" =~ ^[a-z0-9]+\.[a-z0-9]+$ ]] \
     && uv run --frozen --no-sync python -I -m fdtlib.benchrec train \
          --train-log "${RUN_DIR}/train_log.jsonl" --gpu-samples "${RUN_DIR}/gpu-util.txt" \
          --cpu0 "$cpu0" --cpu1 "$cpu1" --type "$itype" --commit "$FDT_CODE_SHA" \
          --args "${FDT_TRAIN_ARGS} dataset=${FDT_DATASET} nproc=${NPROC}" --out "${RUN_DIR}/bench-record.json"; then
    aws s3 cp --only-show-errors "${RUN_DIR}/bench-record.json" \
      "${S3_BASE}/bench/train/${itype}/${FDT_CODE_SHA}.json" || true
    log "benchmark record: bench/train/${itype}/${FDT_CODE_SHA}.json"
  else
    log "WARNING: no benchmark record written (needs exit code 0, FDT_CODE_SHA and the instance type)"
  fi
fi

# ---------------------------------------------------------------- 5. optional CPU models (M1, M3)
# They need no GPU; running them here just saves a separate session. Only after M6 finished
# (rc 0), so a Spot interruption (rc 3) relaunches straight into M6.
if [[ "$rc" == 0 && -n "${FDT_EXTRA_MODELS:-}" ]]; then
  for m in ${FDT_EXTRA_MODELS}; do
    case "$m" in m1_names|m3_structure) ;; *) log "unknown extra model '$m', skipped"; continue ;; esac
    out="${RUN_DIR}/${m}"
    feat="${DATA_ROOT}/features/${m}.jsonl"
    if [[ "${FDT_EXTRA_MODELS_DEMO:-0}" == "1" ]]; then
      src=(--demo)
    elif aws s3 cp --only-show-errors "${S3_BASE}/features/${m}.jsonl" "$feat" 2>/dev/null; then
      src=(--data "$feat")
    else
      log "no ${S3_BASE}/features/${m}.jsonl - ${m} skipped (set FDT_EXTRA_MODELS_DEMO=1 for demo data)"
      continue
    fi
    log "training ${m} (${src[*]})"
    if uv run --frozen --no-sync python -I -m "train.${m}" "${src[@]}" --out "$out"; then
      aws s3 cp --only-show-errors --recursive "$out" "${S3_RUN}/${m}/"
    else
      log "${m} failed"; rc=1
    fi
  done
fi
exit "$rc"
