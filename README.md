# FILia-detect-train

Detection rules and model training for [FILia](https://github.com/mrwiora/FILia)'s offline
analysis of suspicious file names and media content.

- `docs/PLAN.md` – training plan for the optional CPU-only models
- `docs/AWS-TRAINING.md` – runbook for training on AWS (Spot GPU), instance choice and costs
- `research/` – research reports the rules and plan are based on
- `data/` – data manifests (url, sha256, licence); the data itself is never in git
- `prep/` – CPU stage: download + verify, cover tiles, stego embedding, training shards
- `train/` – training: `m6_jpeg_stego.py` (GPU), `m1_names.py` / `m3_structure.py` (CPU only)
- `export/` – ONNX export and checks; `features/` – interface to `filia features` (placeholder)
- `aws/` – setup, launch (Spot with on-demand fallback), results and cleanup scripts

Quick start (Python 3.13 via [uv](https://docs.astral.sh/uv/)):

```bash
uv sync --group prep --group train --group export
FDT_SYNTHETIC=24 FDT_ROOT=/tmp/fdt FDT_DATASET=smoke prep/run_prep.sh      # CPU, ~30 s
uv run python -I -m train.m6_jpeg_stego --data /tmp/fdt/datasets/smoke \
    --run-dir /tmp/fdt/run --epochs 1 --batch-size 8 --no-pretrained --device cpu --amp none
```

FILia stays offline: it never downloads rules or models at runtime. It builds with a pinned copy
of the rules from this repository.
