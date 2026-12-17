# FILia-detect-train

Detection rules and model training for [FILia](https://github.com/mrwiora/FILia)'s offline
analysis of suspicious file names and media content.

- `docs/ARCHITECTURE.md` – binding rules, pipeline and key decisions
- `TESTING.md` – every test, with commands and expected results (evaluation corpus, AWS benchmark)
- `AGENTS.md` – guidance for AI agents
- `docs/PLAN.md` – training plan for the optional CPU-only models
- `docs/AWS-TRAINING.md` – runbook for training on AWS (Spot GPU in eu-north-1), instance choice and costs
- `docs/AGENT-TRAINING-INSTRUCTIONS.md` – step-by-step instructions for an LLM agent that runs the whole AWS training on its own (budget, safety rules, report format, required permissions)
- `docs/CPU-INFERENCE-TEST-PLAN.md` – how CPU speed optimisations and detection quality are tested
- `research/` – research reports the rules and plan are based on
- `data/` – data manifests (url, sha256, licence); the data itself is never in git
- `prep/` – CPU stage: download + verify, cover tiles, stego embedding, training shards
- `train/` – training: `m6_jpeg_stego.py` (GPU), `m1_names.py` / `m3_structure.py` (CPU only)
- `export/` – ONNX export and checks; `features/` – wrapper over FILia's `filia features` (run with `--no-config`)
  (every feature is computed by FILia's own Rust code), joined with a corpus index
- `eval/` – `matrix.py`: detection matrix per FILia component on the shared corpus (unique detections, false alarms per 100k, recall per family; see `docs/EVALUATION.md`); `engines.py`: ClamAV and sandbox results as extra engines; `cpu_bench.py`: CPU speed + quality of exported models, int8 variants, verdicts
- `corpus/` – `sources.toml` (every corpus source: URL, pinned revision/SHA-256, licence, bad/clean, enabled or not) and `fetch.py`, which downloads them and writes the corpus index; `gen/` – seeded, harmless generators for the synthetic bad families
- `docs/EVALUATION.md` – the shared evaluation corpus, licences, how to fetch it and run the matrix, first results
- `tests/` – `uv run --group dev pytest` (no network)
- `aws/` – setup, launch (Spot with on-demand fallback), results and cleanup scripts

M3 (structure trees) answers one question: does a tree model find files the rules miss, on attack
families it has never seen? It reads a corpus index (`{"path", "sha256", "label", "family",
"group", "source", "license"}` per line), extracts features with `filia features`, and reports
leave-one-family-out recall at FPR 1e-4 and 1e-3 (clean files split by group) next to the
rules-only baseline on the same files (any FILia finding at medium or above), the uplift and the
files only the model finds. 1e-4 needs at least 10,000 clean files; with fewer it is not reported.

```bash
uv sync --group cpu --group dev
uv run python -I -m train.m3_structure --index /data/corpus/index.jsonl \
    --filia /path/to/filia --features-out runs/m3/features.jsonl --out runs/m3
uv run python -I -m train.m3_structure --demo --out /tmp/m3-demo    # wiring test, no data
uv run --group prep python -I -m prep.toy_corpus --out /tmp/toy     # small labelled toy corpus
uv run python -m pytest                                              # FILIA=/path/to/filia for the end-to-end test
```

Quick start (Python 3.13 via [uv](https://docs.astral.sh/uv/)):

```bash
uv sync --group prep --group train --group export
FDT_SYNTHETIC=24 FDT_ROOT=/tmp/fdt FDT_DATASET=smoke prep/run_prep.sh      # CPU, ~30 s
uv run python -I -m train.m6_jpeg_stego --data /tmp/fdt/datasets/smoke \
    --run-dir /tmp/fdt/run --epochs 1 --batch-size 8 --no-pretrained --device cpu --amp none
```

## Expected effect compared with the static rules alone

FILia's deterministic rules stay the primary detector and always give the explanation. The
models are optional add-ons and only add a low-severity "unusual, not explained by a rule" finding and never change the
exit code. Their most probable effect, based on the measurements in `research/` (synthetic data,
so **estimates**, to be confirmed by the release gates in `docs/PLAN.md`):

| Area | Static rules alone | Most probable added effect of the models | Cost |
|---|---|---|---|
| **File names** (M1, M2) | Catch every known trick they were written for; miss variants they don't match exactly and new families entirely | **Variants of known tricks:** ≈ 95–99% caught (measured 99.97% at 0.1% FPR on known families). **New, unseen families:** ≈ 20–45% caught (measured 18% with n-grams, 45% with mechanism features; target ≥ 60% with both combined). | ≤ 1 s per 100k names; ≤ 10 false alarms per 100k files (release gate) |
| **Media structure** (M3) – appended payloads, polyglots, malformed containers | Catch known markers (data after end marker, executable headers, size lies) | Mainly **variants and combinations** the rules don't spell out: measured 97.8% recall at 0.1% FPR on synthetic JPEG/PNG with hand-made features (to be re-measured on FILia's features with `train/m3_structure.py`: leave-one-family-out at 1e-4 against the rules). Small gain where rules are already precise. | ≈ 10–50 µs per file, ≤ 5% scan time |
| **Text in metadata** (M4) – scripts, shell commands, webshells in EXIF/ID3/XMP | Catch literal patterns (`<?php`, `<script`, `powershell -enc`, …) | **Obfuscated variants** of those payloads. Structure features alone found only 6% of an unseen text family, so this needs the n-gram model; expect similar to names (≈ 20–45% on new families). | ≈ 5–20 µs per file with metadata |
| **LSB steganography** (M5) in PNG/BMP/WAV/FLAC | Tool signatures and the WS/SPA estimators | **Content-level LSB detection:** ≈ 95–97% accuracy at 0.4 bits per pixel, 83–86% at 0.1 bpp on unseen covers | ≈ 1–2 ms per tile; opt-in or flagged files only |
| **JPEG steganography** (M6) – J-UNIWARD, UERD, nsF5 | Only tool fingerprints (steghide, OutGuess, F5 signatures) | **Adaptive JPEG stego the rules cannot see at all:** AUC ≈ 0.76–0.94 on similar photos, but only ≈ 0.50–0.70 on photos from other cameras, with many false alarms. **Small practical gain**, so opt-in only (`--deep`) for files the user picks. | ≈ 0.1–1 s per photo on 4 cores (see the CPU test plan); +16 MB model file |
| **AI-generated media** | Provenance markers (C2PA, IPTC) | **None planned:** best open detectors reach ≈ 75%, and 18–30% on current generators | – |

**In short:** for file names and metadata the models are expected to catch most *variants* of
known tricks that slip past the rules and roughly a fifth to a half of *brand-new* tricks, at no
more than 10 false alarms per 100,000 files and negligible CPU time. For media structure they add
a little on top of already strong rules. For steganography they open a category the rules
barely cover, but with weaker reliability, so it stays opt-in. Rules remain the only source of
High/Critical findings.

## Hard requirements

- **Offline is mandatory.** FILia never downloads rules or models at runtime and never sends data
  anywhere. It builds with a pinned copy of the rules and (optionally) the models from this
  repository. Network access is only needed here, for training.
- **Everything works without the models.** The rules are the full product; every model is an
  optional add-on and ships only if the evaluation shows a real benefit over the rules alone.
- **We never redistribute other projects' models or datasets.** The user fetches them with a
  bundle command on an online machine (`filia models bundle`, from the original source, after
  accepting each licence) and installs the bundle on the offline scanner (`filia models install`).
  We ship only our own models and a manifest of URLs and SHA-256 hashes (see "Third-party
  models" in `docs/PLAN.md`).
- **A local LLM is an optional extra, still to be evaluated.** If it ever ships, it runs locally,
  is off by default, and nothing depends on it (see "Optional: local LLM" in `docs/PLAN.md`).

## License

AGPL-3.0-or-later ([LICENSE](LICENSE)): the GNU Affero General Public License, version 3 or (at your option) any later version. The project owner plans to offer FILia under other terms as well (dual licensing, for example for a hosted media-analysis service); contributions are therefore accepted only under the [contributor licence agreement](CLA.md) (draft, pending legal review).
