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
#   FDT_QFS         JPEG qualities                   (default: 75,90,95)
#   FDT_METHODS     stego methods                    (default: juniward,uerd,nsf5)
#   FDT_EVAL_ONLY_FAMILIES  families forced into test only (e.g. alaska2,bossbase)
#   FDT_ROOT        working root                     (default: ./fdt-data)
#   FDT_SYNTHETIC   N -> use N synthetic images instead of manifests (smoke test)
#   FDT_OI_TRAIN_N  N -> first build an Open Images train manifest of N covers here (each image
#                   is downloaded once, pinned and reused by step 1) and use it instead of
#                   FDT_MANIFESTS; the manifest is uploaded to .../manifests/ for committing
#   FDT_BUCKET / FDT_PREFIX  if FDT_BUCKET is set, upload the dataset to
#                   s3://$FDT_BUCKET/$FDT_PREFIX/datasets/$FDT_DATASET/
#   FDT_SHUTDOWN=1  power off at the end (used on the prep instance)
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
finish() {
  local rc=$?
  log "exit code ${rc}"
  if [[ -n "${FDT_BUCKET:-}" && -f "$ROOT/prep-${DATASET}.log" ]]; then
    aws s3 cp --only-show-errors "$ROOT/prep-${DATASET}.log" \
      "s3://${FDT_BUCKET}/${FDT_PREFIX:-filia-detect}/logs/prep-${DATASET}-$(date +%s).log" || true
  fi
  if [[ "${FDT_SHUTDOWN:-0}" == "1" ]]; then sudo shutdown -h now || true; fi
}
trap finish EXIT
mkdir -p "$RAW" "$WORK" "$OUT"
exec > >(tee -a "$ROOT/prep-${DATASET}.log") 2>&1
log "dataset ${DATASET}, tile ${TILE}, root ${ROOT}, $(nproc) CPUs"

if [[ -n "${FDT_OI_TRAIN_N:-}" && -z "${FDT_SYNTHETIC:-}" ]]; then
  [[ "$FDT_OI_TRAIN_N" =~ ^[0-9]+$ ]] || { log "FDT_OI_TRAIN_N must be a number"; exit 2; }
  oi_subset="${FDT_OI_SUBSET:-train}"
  oi_manifest="data/covers-openimages-${oi_subset}-${FDT_OI_TRAIN_N}.toml"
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
  log "1/5 synthetic covers (${FDT_SYNTHETIC})"
  "${PY[@]}" prep.synth --raw "$RAW" --n "$FDT_SYNTHETIC"
else
  log "1/5 fetch + verify: ${MANIFESTS[*]}"
  "${PY[@]}" prep.fetch "${MANIFESTS[@]}" --raw "$RAW" --jobs 64
fi

log "2/5 cover tiles"
"${PY[@]}" prep.covers --raw "$RAW" --out "$WORK" --tile "$TILE" \
  --tiles-per-image "${FDT_TILES_PER_IMAGE:-1}" --qfs "${FDT_QFS:-75,90,95}" \
  --eval-only-families "${FDT_EVAL_ONLY_FAMILIES:-}"

log "3/5 stego embedding (CPU heavy)"
t0=$SECONDS
"${PY[@]}" prep.stego --work "$WORK" --methods "${FDT_METHODS:-juniward,uerd,nsf5}"
log "stego took $((SECONDS - t0)) s"

log "4/5 shards"
"${PY[@]}" prep.shards --work "$WORK" --out "$OUT"
du -sh "$OUT"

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
