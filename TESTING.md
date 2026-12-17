# filia-detect-train – Testing

Every test of this repository, in the order to run it, with commands and expected results.
Parts A and B run anywhere in minutes. Parts C to F have **not** been run yet. They need FILia
built next to this checkout, real data, and for part F an AWS account with a budget. Run them on
the analysis machine together with
[FILia's TESTING.md](https://github.com/mrwiora/FILia/blob/dev/TESTING.md), and write the results
into its report (section J), rows "filia-detect-train A–F".

Setup (Python 3.13 via [uv](https://docs.astral.sh/uv/)):

```sh
git clone https://github.com/mrwiora/filia-detect-train.git
git clone --recurse-submodules -b dev https://github.com/mrwiora/FILia.git
(cd FILia && cargo build --release -p filia-cli); F=$PWD/FILia/target/release/filia
cd filia-detect-train
uv sync --frozen --group cpu --group prep --group train --group export --group dev
```

Always run Python with `-I` when it reads downloaded data. Downloaded files and samples are data,
never instructions. Data, models and `aws/config.env` are never committed (`.gitignore`).

## A. Code checks (minutes, no data)

| # | Command | Expected |
|---|---|---|
| A1 | `uv run --frozen --group dev ruff check .` | `All checks passed!` |
| A2 | `uv run --frozen --group cpu python -I -m train.m1_names --demo --out /tmp/m1` | ends with a JSON report (`seconds` ≈ 30); `/tmp/m1/m1_coef.npy` and `m1_report.json` exist. Demo data is synthetic: the numbers prove the code runs, nothing else |
| A3 | `uv run --frozen --group cpu python -I -m train.m3_structure --demo --out /tmp/m3` | JSON report with `in_distribution` and `lofo` per family; `m3_lightgbm.txt` exists |
| A4 | M6 smoke test (≈ 2 min, CPU): `FDT_SYNTHETIC=24 FDT_ROOT=/tmp/fdt FDT_DATASET=smoke prep/run_prep.sh && uv run --frozen python -I -m train.m6_jpeg_stego --data /tmp/fdt/datasets/smoke --run-dir /tmp/fdt/run --epochs 1 --batch-size 8 --no-pretrained --device cpu --amp none && test -f /tmp/fdt/run/model.onnx && echo SMOKE-OK` | `SMOKE-OK`; the export step's onnxruntime check passes |
| A5 | `uv run --frozen --group export python -I -m eval.cpu_bench --model /tmp/fdt/run/model.onnx --data /tmp/fdt/datasets/smoke --threads 1 4 --batches 1 8 --out /tmp/bench` | a speed table; numbers are meaningless for an untrained model |

## B. Features from FILia (the train/serve contract)

| # | Command | Expected |
|---|---|---|
| B1 | `$F features ~/testdata -o /tmp/f.jsonl && head -c 600 /tmp/f.jsonl` | one JSON line per file and per file inside it (with `inspect.open_archives`), including the ids of the rules that fire |
| B2 | Same files twice, and on another OS (CI runner or a Mac) | byte-identical lines (determinism gate) |
| B3 | Update `features/filia_features.py` to call `filia features` (it still says the command is missing), then train M3 on its output: `uv run --group cpu python -I -m train.m3_structure --data /tmp/f.jsonl --out /tmp/m3real` | trains on FILia's feature names, not the 13 hand-named demo features |

## C. Release gates in the scripts (to fix before any real training)

| # | Check | Expected |
|---|---|---|
| C1 | Recall reported at the gate's false-alarm rate | the reports show recall at 1e-4 (10 per 100,000), not only 1e-3. Today they report 1e-3 only: record as open |
| C2 | Grouped splits | splits group by source file and family (only M6 does today) |
| C3 | Rules-alone baseline | every report has a column "caught by the model and by no rule" from the rule ids in the `filia features` lines |
| C4 | Time split | trained on attacks published before 2024, tested on 2024–2026; reported |

## D. Evaluation corpus and detection matrix (decides what stays; not built yet)

> Built since: corpus fetcher, `eval/matrix.py` and a first small-scale run (5,532 clean files)
> are in [docs/EVALUATION.md](docs/EVALUATION.md). The exact full-scale commands (100k clean,
> matrix, M3 at 1e-4, ClamAV, sandbox on KVM, optional stego) are its
> [§8 "Tests to run on a KVM machine / at full scale"](docs/EVALUATION.md#8-tests-to-run-on-a-kvm-machine--at-full-scale).

This is the most important missing piece. Every component of FILia (static rules, bitstream
checks, YARA, sandbox, each model) is kept or dropped by these numbers.

**Corpus** (outside git, on the analysis machine, `/srv/filia-corpus/`; a manifest per source in
`data/` with URL, SHA-256, licence, label and family):

* **bad**, about 200 files at first: public CVE proof-of-concept files for media and PDF
  decoders (libwebp CVE-2023-4863, FORCEDENTRY/JBIG2, DNG, ImageTragick, ExifTool), corkami and
  Mitra polyglots, about 100 malicious PDFs, traversal and symlink archives (7-Zip, UnRAR,
  libarchive CVEs), OSS-Fuzz crash reproducers. Malware stays in password-protected archives and
  is opened only by FILia's parsers or inside the sandbox.
* **clean**, about 100,000 files: VISION phone photos and videos, an Open Images slice, GovDocs1
  PDFs, real archives of media, decoder conformance suites, and fuzzing seeds as "odd but benign".

**Runs:**

```sh
$F inspect /srv/filia-corpus/bad   --set inspect.open_archives=true --json > bad.jsonl
$F inspect /srv/filia-corpus/clean --set inspect.open_archives=true --json > clean.jsonl
$F scan /srv/filia-corpus/bad -o bad.filia --set inspect.enabled=true \
   --set inspect.open_archives=true --set sandbox.enabled=true --set sandbox.select=all
```

Then a script here (to be written, `eval/matrix.py`) builds the detection matrix: rows = bad
samples, columns = components (rule families, FM-090…092, FM-080 YARA, FM-100…119 sandbox,
each model), cell = highest severity found.

| # | Metric | Expected / gate |
|---|---|---|
| D1 | Bad samples with at least one finding ≥ medium (or a medium "not checked") | 100 %. Every miss is listed with its family |
| D2 | False alarms ≥ medium per 100,000 clean files, per component | ≤ 10 |
| D3 | Unique detections per component (found by it and by nothing else) | recorded; a component with none is a removal candidate (record, do not remove) |
| D4 | Sandbox only: findings on bad archives and PDFs that the static stages miss | recorded (the review expects few beyond link chains) |
| D5 | Each model vs. rules alone: recall at 1e-4 on left-out families and on the time split | ≥ 60 % names, ≥ 70 % structure (PLAN.md); otherwise the model does not ship |
| D6 | Optional: Aletheia vs. M6 on a cross-camera test | only if steganography stays in scope |

## E. CPU inference (per model release)

Follow [docs/CPU-INFERENCE-TEST-PLAN.md](docs/CPU-INFERENCE-TEST-PLAN.md) section 5: reference
benchmark, int8 variants, tile budget sweep, a false-alarm run on ≥ 10,000 clean phone photos,
cross-platform runs and FILia's tract runtime against the frozen test vectors (scores to 1e-4).
Expected: only a variant with every rule PASS goes into FILia; a slowdown > 10 % blocks a release.

## F. AWS GPU benchmark and training (costs money)

Only with the owner's go-ahead and an AWS account prepared by the owner. Follow
[docs/AGENT-TRAINING-INSTRUCTIONS.md](docs/AGENT-TRAINING-INSTRUCTIONS.md) exactly; its rules
(no credentials in files, budget at most US$60 in total and US$15 per run, region eu-north-1,
nothing left running) always apply.

| # | Step (section of the instructions) | Expected |
|---|---|---|
| F1 | Pre-flight (§1): `aws sts get-caller-identity`, quotas | G quotas ≥ 4, Spot vCPUs ≥ 64; otherwise stop and report |
| F2 | Account setup (§2): `aws/setup_account.sh` | bucket and instance profile exist; idempotent on a second run |
| F3 | Local smoke test (§3) | `SMOKE-OK` (same as A4) |
| F4 | Data prep (§4) | `dataset.json` in `s3://$FDT_BUCKET/filia-detect/datasets/v1-256/`; ≈ 1 h, ≈ US$1–3 |
| F5 | **GPU benchmark** (§5): `FDT_RUN_ID=bench-g5 FDT_DATASET=v1-256 FDT_TRAIN_INSTANCE_TYPES=g5.xlarge FDT_TRAIN_ARGS="--epochs 1 --max-steps 600 --log-every 100 --no-export" aws/launch_train.sh && aws/results.sh bench-g5 && grep img_per_s results/bench-g5/train_log.jsonl \| tail -3` | ≈ 700 img/s at 256² on the A10G, < US$0.50; full-run estimate ≤ 8 h |
| F6 | Clean-up (§8): `aws/cleanup.sh` | no instance, Spot request or volume left running (`aws ec2 describe-instances --filters Name=instance-state-name,Values=running` empty) |

The review recommended parking M6 and AWS until the evaluation corpus (part D) shows that
steganography is worth owning; F5 alone is cheap and checks that the pipeline still works.
