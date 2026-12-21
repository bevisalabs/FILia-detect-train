#!/usr/bin/env bash
# CPU preparation stage: manifests -> verified downloads -> cover tiles -> stego -> shards -> S3.
#
# Runs on a laptop or a CPU Spot instance (aws/launch_prep.sh), NEVER on the GPU box.
# Every step is resumable: re-running skips work whose outputs already exist.
#
# Env (all optional except where noted):
#   FDT_MANIFESTS   space-separated manifest paths   (default: data/covers-openimages-starter.toml)
#   FDT_DATASET     dataset version name             (default: dev-<tile>)
#   FDT_TILE        256 | 512                        (default: 256)
#   FDT_TILES_PER_IMAGE                              (default: 1)
#   FDT_QFS         final JPEG qualities, list and/or range, e.g. 60-98 (default: 75,90,95)
#   FDT_DOUBLE_SHARE  share of covers double-compressed QF1 -> pixels -> QF2 (default: 0)
#   FDT_QF1S        first-compression qualities for those (default: FDT_QFS)
#   FDT_MAX_TILE_OVERLAP  max shared area of two tiles of one photo, fraction (default: 0.25)
#   FDT_METHODS     stego methods                    (default: juniward,uerd,nsf5)
#   FDT_EVAL_ONLY_FAMILIES  families forced into test only (e.g. alaska2,bossbase)
#   FDT_ROOT        working root                     (default: ./fdt-data)
#   FDT_SYNTHETIC   N -> use N synthetic images instead of manifests (smoke test)
#   FDT_OI_TRAIN_N  N -> first build an Open Images train manifest of N covers here (each image
#                   is downloaded once, pinned and reused by step 1) and use it instead of
#                   FDT_MANIFESTS; the manifest is uploaded to .../manifests/ for committing
#   FDT_RAW_BACKUP  1 (default) with FDT_BUCKET: restore the Open Images originals from
#                   s3://$FDT_BUCKET/$FDT_PREFIX/raw/openimages/ before downloading anything, and
#                   back them up there after step 1 (in parallel with the CPU steps). The copy is
#                   private (never redistributed); hashes are still checked against the manifest
#   FDT_BUCKET / FDT_PREFIX  if FDT_BUCKET is set, upload the dataset to
#                   s3://$FDT_BUCKET/$FDT_PREFIX/datasets/$FDT_DATASET/
#   FDT_SHUTDOWN=1  power off at the end (used on the prep instance)
#   FDT_STEGO_WORKERS  stego processes (default: 5/8 of the CPUs, the fastest measured; prep/stego.py)
#   FDT_STEGO_BENCH N -> benchmark only: covers from the first N items of the first manifest
#                   (no raw backup), then prep.stego_bench runs the stego step once per variant
#                   (FDT_STEGO_BENCH_VARIANTS, see prep/stego_bench.py) and uploads bench.json/.md
#                   to s3://$FDT_BUCKET/$FDT_PREFIX/logs/stego-bench-<time>/; no dataset is built
#   FDT_SELFTEST_MINUTES  N -> do no prep work: log one line a minute for N minutes, honour a
#                   stop request, upload nothing (access/heartbeat test of the AWS scripts)
#
# On an instance, /var/lib/fdt (aws/instance-prelude.sh) tells fdt-agent where the log is and
# carries a stop request from aws/control.sh; the run ends cleanly before the next step.
set -Eeuo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"
TILE="${FDT_TILE:-256}"
DATASET="${FDT_DATASET:-dev-${TILE}}"
ROOT="${FDT_ROOT:-$REPO_DIR/fdt-data}"
RAW="$ROOT/untrusted/raw"          # downloaded, untrusted: only parsed, never executed/imported
WORK="$ROOT/work/${DATASET}"
OUT="$ROOT/datasets/${DATASET}"
read -r -a MANIFESTS <<< "${FDT_MANIFESTS:-data/covers-openimages-starter.toml}"
PY=(uv run --frozen --no-sync python -I -m)   # -I: isolated mode, cwd is not on sys.path

log() { printf '[run_prep %(%H:%M:%S)T] %s\n' -1 "$*"; }
FDT_STATE=/var/lib/fdt
fdt_state() { [[ -w "$FDT_STATE/job.env" ]] && printf '%s\n' "$@" >> "$FDT_STATE/job.env" || true; }
check_stop() {  # aws/control.sh TARGET stop -> fdt-agent creates the marker
  if [[ -f "$FDT_STATE/stop-requested" ]]; then
    log "stop requested (aws/control.sh) - ending before: $*"
    exit 4
  fi
}
RAW_S3="s3://${FDT_BUCKET:-}/${FDT_PREFIX:-filia-detect}/raw/openimages"
backup_pid=""
raw_backup_on() { [[ -n "${FDT_BUCKET:-}" && "${FDT_RAW_BACKUP:-1}" == 1 ]]; }
finish() {
  local rc=$?
  if [[ -n "$backup_pid" ]]; then
    wait "$backup_pid" && log "raw backup done: ${RAW_S3}/" || log "WARNING: raw backup failed"
    backup_pid=""
  fi
  log "exit code ${rc}"
  fdt_state "FDT_EXIT_CODE=${rc}"
  if [[ -n "${FDT_BUCKET:-}" && -f "$ROOT/prep-${DATASET}.log" ]]; then
    aws s3 cp --only-show-errors "$ROOT/prep-${DATASET}.log" \
      "s3://${FDT_BUCKET}/${FDT_PREFIX:-filia-detect}/logs/prep-${DATASET}-$(date +%s).log" || true
  fi
  if [[ "${FDT_SHUTDOWN:-0}" == "1" ]]; then
    sudo systemctl stop fdt-agent 2>/dev/null || true   # final heartbeat while the network is up
    sudo shutdown -h now || true
  fi
}
trap finish EXIT
mkdir -p "$RAW" "$WORK" "$OUT"
exec > >(tee -a "$ROOT/prep-${DATASET}.log") 2>&1
log "dataset ${DATASET}, tile ${TILE}, root ${ROOT}, $(nproc) CPUs"
fdt_state "FDT_JOB_LOG=$ROOT/prep-${DATASET}.log"
check_stop "start"

if [[ -n "${FDT_SELFTEST_MINUTES:-}" ]]; then
  [[ "$FDT_SELFTEST_MINUTES" =~ ^[0-9]+$ ]] || { log "FDT_SELFTEST_MINUTES must be a number"; exit 2; }
  for (( m = 1; m <= FDT_SELFTEST_MINUTES; m++ )); do
    log "selftest minute ${m}/${FDT_SELFTEST_MINUTES}: idle, no data is touched"
    for (( s = 0; s < 12; s++ )); do sleep 5; check_stop "selftest minute ${m}"; done
  done
  log "selftest done"
  exit 0
fi

if [[ -n "${FDT_STEGO_BENCH:-}" ]]; then
  [[ "$FDT_STEGO_BENCH" =~ ^[0-9]+$ ]] || { log "FDT_STEGO_BENCH must be a number"; exit 2; }
  if [[ -z "${FDT_SYNTHETIC:-}" ]]; then
    bench_manifest="$ROOT/bench-${FDT_STEGO_BENCH}.toml"
    # header + the first N [[item]] tables of the first manifest
    awk -v n="$FDT_STEGO_BENCH" '/^\[\[item\]\]/ { if (++k > n) exit } { print }' \
      "${MANIFESTS[0]}" > "$bench_manifest"
    MANIFESTS=("$bench_manifest")
  fi
  export FDT_RAW_BACKUP=0 FDT_OI_TRAIN_N=""
  log "stego benchmark on ${FDT_STEGO_BENCH} covers"
fi

if [[ -n "${FDT_OI_TRAIN_N:-}" && -z "${FDT_SYNTHETIC:-}" ]]; then
  [[ "$FDT_OI_TRAIN_N" =~ ^[0-9]+$ ]] || { log "FDT_OI_TRAIN_N must be a number"; exit 2; }
  oi_subset="${FDT_OI_SUBSET:-train}"
  oi_manifest="data/covers-openimages-${oi_subset}-${FDT_OI_TRAIN_N}.toml"
  if raw_backup_on; then
    log "0/5 restore originals from ${RAW_S3}/ (if any)"
    mkdir -p "$ROOT/untrusted/oi/images"
    aws s3 sync --only-show-errors --exclude '*.part' "${RAW_S3}/" "$ROOT/untrusted/oi/images/" \
      || log "WARNING: restore failed, downloading instead"
  fi
  log "0/5 build ${oi_manifest} (downloads and pins ${FDT_OI_TRAIN_N} Open Images covers)"
  "${PY[@]}" prep.openimages_manifest --subset "$oi_subset" --n "$FDT_OI_TRAIN_N" \
    --out "$oi_manifest" --work "$ROOT/untrusted/oi" --jobs 64
  # Hand the pinned images to step 1, which then only verifies their hashes.
  if [[ ! -e "$RAW/openimages" ]]; then mv "$ROOT/untrusted/oi/images" "$RAW/openimages"; fi
  if [[ -n "${FDT_BUCKET:-}" ]]; then
    aws s3 cp --only-show-errors "$oi_manifest" \
      "s3://${FDT_BUCKET}/${FDT_PREFIX:-filia-detect}/manifests/$(basename "$oi_manifest")"
  fi
  MANIFESTS=("$oi_manifest")
fi

if [[ -n "${FDT_SYNTHETIC:-}" ]]; then
  check_stop "1/5"
  log "1/5 synthetic covers (${FDT_SYNTHETIC})"
  "${PY[@]}" prep.synth --raw "$RAW" --n "$FDT_SYNTHETIC"
else
  if raw_backup_on && [[ -z "${FDT_OI_TRAIN_N:-}" && ! -e "$RAW/openimages" ]]; then
    log "1/5 restore originals from ${RAW_S3}/ (if any)"
    mkdir -p "$RAW/openimages"
    aws s3 sync --only-show-errors --exclude '*.part' "${RAW_S3}/" "$RAW/openimages/" \
      || log "WARNING: restore failed, downloading instead"
  fi
  log "1/5 fetch + verify: ${MANIFESTS[*]}"
  "${PY[@]}" prep.fetch "${MANIFESTS[@]}" --raw "$RAW" --jobs 64
fi

if raw_backup_on && [[ -z "${FDT_SYNTHETIC:-}" && -d "$RAW/openimages" ]]; then
  log "backing up originals to ${RAW_S3}/ in the background"
  aws s3 sync --only-show-errors --exclude '*.part' "$RAW/openimages/" "${RAW_S3}/" &
  backup_pid=$!
fi

check_stop "2/5"
log "2/5 cover tiles"
"${PY[@]}" prep.covers --raw "$RAW" --out "$WORK" --tile "$TILE" \
  --tiles-per-image "${FDT_TILES_PER_IMAGE:-1}" --qfs "${FDT_QFS:-75,90,95}" \
  --double-share "${FDT_DOUBLE_SHARE:-0}" --qf1s "${FDT_QF1S:-}" \
  --max-tile-overlap "${FDT_MAX_TILE_OVERLAP:-0.25}" \
  --eval-only-families "${FDT_EVAL_ONLY_FAMILIES:-}"

if [[ -n "${FDT_STEGO_BENCH:-}" ]]; then
  check_stop "3/5"
  log "3/5 stego benchmark"
  bench_rc=0
  "${PY[@]}" prep.stego_bench --work "$WORK" --out "$ROOT/bench" \
    --methods "${FDT_METHODS:-juniward,uerd,nsf5}" \
    ${FDT_STEGO_BENCH_VARIANTS:+--variants "$FDT_STEGO_BENCH_VARIANTS"} \
    || bench_rc=$?
  if [[ -n "${FDT_BUCKET:-}" ]]; then
    aws s3 cp --only-show-errors --recursive "$ROOT/bench" \
      "s3://${FDT_BUCKET}/${FDT_PREFIX:-filia-detect}/logs/stego-bench-$(date -u +%Y%m%dT%H%M%SZ)/"
    # the record aws/launch_prep.sh needs before a full run on this type with this commit
    tok="$(curl -s -m 2 -X PUT http://169.254.169.254/latest/api/token \
      -H 'X-aws-ec2-metadata-token-ttl-seconds: 60' || true)"
    itype="$(curl -s -m 2 -H "X-aws-ec2-metadata-token: ${tok}" \
      http://169.254.169.254/latest/meta-data/instance-type || true)"
    if [[ "$bench_rc" == 0 && -n "${FDT_CODE_SHA:-}" && "$itype" =~ ^[a-z0-9]+\.[a-z0-9]+$ ]] \
       && "${PY[@]}" fdtlib.benchrec prep --bench "$ROOT/bench/bench.json" --type "$itype" \
            --commit "$FDT_CODE_SHA" --out "$ROOT/bench/record.json"; then
      aws s3 cp --only-show-errors "$ROOT/bench/record.json" \
        "s3://${FDT_BUCKET}/${FDT_PREFIX:-filia-detect}/bench/prep/${itype}/${FDT_CODE_SHA}.json"
      log "benchmark record: bench/prep/${itype}/${FDT_CODE_SHA}.json"
    else
      log "WARNING: no benchmark record written (needs rc 0, FDT_CODE_SHA, the instance type and the 'malloc' variant)"
    fi
  fi
  log "stego benchmark done (rc ${bench_rc})"
  exit "$bench_rc"
fi

check_stop "3/5"
log "3/5 stego embedding (CPU heavy)"
t0=$SECONDS
"${PY[@]}" prep.stego --work "$WORK" --methods "${FDT_METHODS:-juniward,uerd,nsf5}"
log "stego took $((SECONDS - t0)) s"

check_stop "4/5"
log "4/5 shards"
"${PY[@]}" prep.shards --work "$WORK" --out "$OUT"
du -sh "$OUT"

check_stop "5/5"
if [[ -n "${FDT_BUCKET:-}" ]]; then
  dest="s3://${FDT_BUCKET}/${FDT_PREFIX:-filia-detect}/datasets/${DATASET}"
  log "5/5 upload to ${dest}"
  aws configure set default.s3.max_concurrent_requests 64
  aws s3 sync --only-show-errors --delete "$OUT" "$dest"
  # dataset.json last-but-not-least: its presence marks a complete upload
  aws s3 cp --only-show-errors "$OUT/dataset.json" "$dest/dataset.json"
else
  log "5/5 FDT_BUCKET not set - dataset stays in $OUT"
fi
log "done"
