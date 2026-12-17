#!/usr/bin/env bash
# Download the results of a training run (metrics, model card, ONNX model, logs; not checkpoints).
#
#   aws/results.sh <run-id> [dest-dir]        # default dest: ./results/<run-id>
#   aws/results.sh --list                     # list runs and whether they finished
set -Eeuo pipefail
# shellcheck source=aws/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
load_config

if [[ "${1:-}" == --list || -z "${1:-}" ]]; then
  aws s3 ls "${S3_BASE}/runs/" | awk '{print $2}' | tr -d / | while read -r r; do
    if s3_exists "${S3_BASE}/runs/${r}/DONE.json"; then echo "$r  done"; else echo "$r  not finished"; fi
  done
  exit 0
fi
run="$1"
dest="${2:-$REPO_DIR/results/$run}"
mkdir -p "$dest"
aws s3 sync --only-show-errors "${S3_BASE}/runs/${run}" "$dest" --exclude 'ckpt/*' --exclude 'best.pt'
log "downloaded to $dest"
if [[ -f "$dest/metrics.json" ]]; then
  python3 -c 'import json,sys; m=json.load(open(sys.argv[1])); print(json.dumps({"best_epoch": m["best_epoch"], "val": m["val"], "test": m["test"]}, indent=1))' "$dest/metrics.json"
fi
