# CPU inference: test plan for optimisations and effectiveness

Status: draft, 2026-12-17. Owner: Matthias.

Training runs on a rented GPU (see [`AWS-TRAINING.md`](AWS-TRAINING.md)), but every model must
later **run efficiently on an ordinary CPU inside FILia**, offline, with no GPU and no C++ runtime.
This plan says how each optimisation is measured, and when it is accepted, so speed is never
bought with detection quality nobody checked.

The rule throughout: **an optimisation is only kept if speed and quality are measured on the
same test set, in the same report, against the unoptimised reference.** `eval/cpu_bench.py`
produces that report for ONNX models.

## 1. Targets

| Model | Runs on | CPU budget inside FILia | Size budget | Source |
|---|---|---|---|---|
| M1 names, M4 metadata text (n-gram LR + trees) | every file | ≤ 1 s extra per 100,000 names | < 1 MB, compiled in | PLAN.md release gates |
| M2 folder anomaly | every folder | negligible (statistics only) | none | PLAN.md |
| M3 structure (LightGBM) | every media file | ≤ 5% extra scan time; ≈ 10–50 µs per file | 100–300 KB | PLAN.md, research file 1 |
| M5 LSB stego (features + trees) | opt-in / flagged files | ≤ 2 ms per tile; ≤ 50 ms per photo (4 tiles) | < 500 KB | research file 1 |
| M6 JPEG stego CNN | opt-in (`--deep`), files the user picks | **≤ 1 s per 12 MP photo on 4 cores** (stretch: ≤ 0.3 s); ≤ 300 MB RAM | model file ≤ 16 MB; runtime +≤ 24 MB binary | research file 1, this plan |

Reference machines (every report states which one it ran on):

| ID | Machine | Why |
|---|---|---|
| R1 | 4-core x86-64 laptop/desktop, AVX2 (e.g. a 2019–2022 Intel/AMD) | typical user |
| R2 | 4-vCPU cloud x86 with AVX-512 (c7i.xlarge, ≈ US$0.18/h) | reproducible, rentable on demand |
| R3 | 4-core ARM64 (c7g.xlarge Graviton, or a Raspberry Pi 5 / Apple M for NAS and Mac users) | NEON code paths, no AVX |
| R4 | 2-core low-end (Celeron/N100 NAS class) | worst case; must stay usable, may be slower than target |

## 2. What "effective" means (quality metrics)

Measured on held-out data only (test split, never used for training, calibration or threshold
choice). Same definitions as training (`fdtlib/metrics.py`), so numbers are comparable.

| Metric | Why |
|---|---|
| AUC, and AUC per family / stego method | overall separability |
| **Recall at the shipped false-alarm rate** (1% and 0.1% FPR; 10 per 100k for M1/M3) | what the user actually sees |
| P_E (min. average of false alarm and miss rate) | steganalysis standard, comparable with literature |
| False alarms per 100k on **real, clean libraries** (VISION phone photos, own photos, music, source trees) | the main risk; synthetic negatives under-estimate it |
| Leave-one-family-out and time-split recall (PLAN.md) | "new attack" robustness must not drop with optimisation |
| Cross-source accuracy for M6 (train covers ≠ test covers: Open Images → VISION / own phones) | known weak spot of stego CNNs (0.50–0.70 in the literature) |
| Score agreement with the reference: mean/max abs diff of scores, and **decision flips** at the shipped threshold | catches quantisation damage that AUC hides |

## 3. Optimisations to test (in this order: cheapest first)

| # | Optimisation | Applies to | Expected gain | Risk to quality |
|---|---|---|---|---|
| O1 | Thread count and batch size (1, 2, 4, all cores; batch 1 vs 8 tiles) | M6 | 2–3× from 1 → 4 threads; batching +20–50% | none (same maths) |
| O2 | Graph optimisation (ORT `ENABLE_ALL`; tract `into_optimized()`, NNEF pre-optimised file) | M6 | 10–30% | none; verify bit-closeness |
| O3 | **Fewer tiles per photo**: analyse K of N tiles (K = 4, 8, 16, 32), chosen by texture/energy, max-pooled score | M6, M5 | ~N/K (183 tiles at 256² for 12 MP → 16 tiles ≈ 11×) | medium: low payload hidden in skipped areas; measure recall vs K |
| O4 | Smaller tile + stride-2 stem (default) vs stride-1 stem | M6 | stride-1 costs ≈ 4× | stride-2 may lose weak signals |
| O5 | **int8 quantisation**: dynamic (weights only), static QDQ with val-set calibration, per-channel | M6 | 1.5–3× on CPUs with VNNI/AVX-512 or ARM dot-product; **may be slower without them** | low–medium; calibration must use val, not test |
| O6 | Smaller architecture: MobileNetV3, EfficientNet-Lite0, Green-Steganalyzer / Yedroudj-class nets (132k–252k params) | M6 | 5–50× fewer FLOPs | medium–high: must be re-trained, not just converted |
| O7 | **Knowledge distillation**: B0 teacher → small student (O6) on teacher soft labels | M6 | as O6, recovers part of the loss | lower than O6 alone |
| O8 | Pruning (structured channel pruning, 20–50%) + fine-tune | M6 | 1.2–2× | medium |
| O9 | fp16 / bf16 weights | M6 | size ½; speed only on CPUs with native fp16/bf16 (AMX, ARMv8.2+) | low |
| O10 | Trees: fewer/shallower trees, feature pruning by importance, f16 thresholds | M1, M3, M5 | 2–5× | low; check family recall |
| O11 | n-gram model: hash size 2²⁰ → 2¹⁸, weight pruning, int8 weights | M1, M4 | size 3–4× smaller | low |
| O12 | Cascade: cheap model / rules first, expensive model only on survivors | all | ≥ 10× on typical libraries | none if the cheap stage has ~100% recall on the positives |

O3 and O12 usually give far more than O5–O9 and cost nothing in training, so they are tested
first for M6.

## 4. Acceptance rules for an optimisation

An optimised variant replaces the reference only if **all** hold on the same test set:

1. AUC drops by at most **0.005**, and recall at the shipped FPR by at most **1 point** (absolute),
   overall **and** for every family / stego method (no single family may drop by more than 3 points).
2. False alarms on the real clean set do not increase by more than 10% (relative).
3. Leave-one-family-out and cross-source numbers do not drop by more than 2 points.
4. Decision flips at the shipped threshold ≤ 0.5% of test samples.
5. Speed gain ≥ **1.3×** on R1 or R2, and **no slowdown > 10%** on any other reference machine
   (int8 is the usual offender: see the first measurement below).
6. Determinism: identical scores (to 1e-4) on Linux, macOS and Windows for the frozen test
   vectors (§6), and identical across repeated runs.

`eval/cpu_bench.py` checks rules 1 (overall), 4 (via score report) and 5 automatically and prints
PASS / QUALITY-OK, TOO SLOW / FAIL. Rules 2, 3 and 6 need the extra test sets and FILia's Rust
bench.

## 5. Procedure

For every trained M6 model (and every M1/M3 release):

1. **Export** the reference ONNX (done automatically at the end of a training run).
2. **Benchmark the reference** on R2 (rentable, so numbers are reproducible) with
   `eval/cpu_bench.py --threads 1 2 4 --batches 1 8`. Record it as the baseline in the model card.
3. **Build variants:** `--quantize dynamic static` adds int8 variants; other variants (smaller
   architecture, distilled student, pruned) are trained on the GPU box and exported with
   `export/onnx_export.py`, then passed as additional `--model` arguments.
4. **Tile-budget sweep (O3):** score photos with K = 4, 8, 16, 32 tiles and all tiles; plot recall
   at shipped FPR vs seconds per photo. Pick the knee.
5. **Real-world false-alarm run:** the chosen variant on ≥ 10,000 clean phone photos not used in
   training (VISION, own photos). Count alarms per 100k.
6. **Cross-platform run** of the chosen variant on R1, R3, R4 (and the tract runtime in FILia,
   via `cargo bench` with the same test vectors).
7. **Write the report** (`cpu_bench.md` + model card): speed table, quality table, deltas,
   verdict per rule, machine IDs. Only a variant with all rules PASS goes into FILia.

Total cost per model: a few CPU-hours on R2 (≈ US$1), plus the GPU time for any re-trained
variant (O6–O8: one training run each, see the AWS cost table).

## 6. Test vectors and regression tests

- **Frozen test vectors:** 64 coefficient tensors (covers + each stego method) with the
  reference model's scores, stored with the model (hash-pinned). FILia's Rust tests load the
  model with tract and must reproduce the scores to 1e-4 (fp32) / identical decisions (int8).
- **Golden-output test** in this repo: re-export from the checkpoint must give the same ONNX
  scores to 1e-5 (already checked against onnxruntime at export, `export/onnx_export.py`).
- **Speed regression:** the R2 benchmark is re-run on every model release; a slowdown > 10% blocks
  the release.

## 7. First measurement (sandbox, 2026-12-17)

A smoke-test EfficientNet-B0 (untrained, 256² tiles, so quality numbers are meaningless) on a
4-vCPU Intel Xeon 2.1 GHz cloud container without AVX-512 VNNI, ONNX Runtime 1.32:

| Variant | Size | ms/tile, 1 thread | ms/tile, 4 threads, batch 8 | s per 12 MP photo (all 183 tiles) |
|---|---|---|---|---|
| fp32 reference | 16.6 MB | 18.2 | 5.5 | **1.0** |
| int8 dynamic | 4.2 MB | 126 | 96 | 17.7 (**17× slower**) |
| int8 static (QDQ, per-channel) | 4.7 MB | 18.9 | 6.4 | 1.2 (no gain) |

Takeaways, to be confirmed on R1–R4 with a trained model:

- fp32 B0 at 256² is right at the ≤ 1 s per photo target on 4 cores **when all tiles are
  scanned** (batch 8); with a 16-tile budget (O3) it is ≈ 0.1 s.
- int8 is **not** a free win on CPUs without VNNI: dynamic quantisation of convolutions is very
  slow in ORT, and static QDQ only shrinks the file. Keep fp32 as default unless R1–R3 show a
  gain; use int8 static only for the smaller download.
- tract may be 1.5–3× slower than ORT (unverified); FILia's own bench decides.
