# Training on AWS: runbook, instance choice and costs

Status: 2026-12-17. Prices change daily. Re-check them before a big campaign (see "Sources").

Only **M6, the JPEG steganalysis CNN**, really needs a GPU. M1–M5 (n-gram logistic regression
and LightGBM trees) train in seconds to minutes on a CPU (`train/m1_names.py`,
`train/m3_structure.py`; the demos run in 33 s and 4 s on 4 vCPUs). They can run on a laptop, or
on the GPU instance after M6 in the same session (`FDT_EXTRA_MODELS`, see step 4.3), which adds
only minutes to the bill.

All models are trained on a GPU or a big CPU box but must **run efficiently on a normal CPU**
inside FILia. How that is tested is in [`CPU-INFERENCE-TEST-PLAN.md`](CPU-INFERENCE-TEST-PLAN.md).

## TL;DR

| | Choice | Why |
|---|---|---|
| Region | **eu-north-1 (Stockholm)** | Cheapest of the regions checked. On 2026-12-17 its on-demand prices were 15% below Frankfurt and only 6% above us-east-1, and its GPU Spot prices were 46–63% below on-demand in every zone (Frankfurt's ranged more widely, us-east-1's were only 4–32% off). g5, g6, g6e and c7a are all offered there. |
| GPU instance | **g5.xlarge** (1× A10G 24 GB, 4 vCPU, 16 GiB), **Spot**, falling back to g6.xlarge | EfficientNet-B0 training is limited by memory bandwidth. The A10G (600 GB/s) finishes a run in about 60% of the L4's (300 GB/s) time. In Stockholm a g6.xlarge Spot run costs about the same as a g5.xlarge one, but takes 7 h instead of 4 h. The cheapest size is enough because the GPU box does no data preparation. |
| Prep instance | **c7a.16xlarge Spot** (64 physical cores), or a laptop for 256² datasets | Stego embedding is the only heavy CPU step. About 1 h on 64 cores for 100k covers at 512², for about US$1. |
| Cost per M6 run (256² tiles, 25 epochs, 100k covers × 4 classes) | **≈ US$2.5–2.6 Spot (€2.4)**, ≈ US$4.4 on-demand | ≈ 4.1 GPU-h *(estimate)* |
| Tuning campaign (5–10 runs at 256² + 1 final run at 512², prep, storage) | **≈ US$25–40 Spot (€23–38)**, ≈ US$44–70 on-demand | Details below |

The plan's old estimate was US$15–40 per run on A100/L40S. Separating the stages and using a
smaller GPU brings that down by roughly 5×.

## Architecture: two stages, one bucket

```
 laptop or CPU Spot (c7a.16xlarge)          GPU Spot (g5.xlarge), all in eu-north-1
 ┌──────────────────────────────────┐                  ┌───────────────────────────────────┐
 │ prep/run_prep.sh                 │                  │ train/run_train.sh                │
 │  fetch   manifests → verify sha256│                  │  s3 sync shards → local NVMe      │
 │  covers  tiles, QF 75/90/95, split│   s3://bucket/   │  m6_jpeg_stego.py: IDCT on GPU,   │
 │          by source (no leakage)  │ ─ datasets/<v>/ ─▶│   bf16 AMP, EfficientNet-B0       │
 │  stego   conseal J-UNIWARD/UERD/ │                  │  checkpoint → S3 every 10 min     │
 │          nsF5, random payloads   │                  │  ONNX export + metrics → S3       │
 │  shards  int16 DCT .npz + index  │ ◀── runs/<id>/ ──│  DONE.json, then power off        │
 └──────────────────────────────────┘                  └───────────────────────────────────┘
```

- **The GPU box only learns.** Shards hold int16 quantised DCT coefficients, so the box never
  decodes JPEGs or embeds stego. Dequantising and the non-rounded inverse DCT run on the GPU as
  one batched 8×8 matmul. This is why a 4-vCPU g5.xlarge is enough, and the larger 8–16 vCPU
  sizes would only cost more.
- **Spot-safe.** A full checkpoint (weights, optimiser, scheduler, position in the epoch) goes to
  S3 every `--ckpt-minutes` (default 10). A watcher polls the instance metadata for the 2-minute
  Spot notice and makes the trainer checkpoint and exit. The launcher relaunches, and the trainer
  resumes from S3. An interruption costs at most about 10 min of training plus about 5 min of boot.
- **Safeguards against forgotten instances.**
  - `InstanceInitiatedShutdownBehavior=terminate`.
  - `shutdown -h +<max hours>` at boot (`FDT_TRAIN_MAX_HOURS`, default 12).
  - The instance powers off on any bootstrap error and at the end of every run.
  - `aws/cleanup.sh` lists anything still running.
- **Same region for everything.** S3 → EC2 in the same region is free. A cross-region bucket is
  refused by `aws/setup_account.sh`.
- **Licences.** Default manifests are `ship_ok = true` (CC BY 2.0 Open Images, own photos). Put
  ALASKA2 and BOSSbase into `FDT_EVAL_ONLY_FAMILIES` so they land in `test` only.
  `dataset.json` records `ship_ok` and the licences, and every model card carries them.

### Files

| Path | Stage | What |
|---|---|---|
| `data/covers-openimages-starter.toml` | – | 64 pinned Open Images CC BY 2.0 covers (url, sha256, licence, attribution) |
| `prep/openimages_manifest.py` | prep | builds bigger pinned manifests from the Open Images metadata CSV |
| `prep/fetch.py` | prep | downloads per manifest (https, s3, file), verifies SHA-256, untrusted dir |
| `prep/covers.py` | prep | luminance tiles 256²/512², random QF, split by source hash |
| `prep/stego.py` | prep | conseal J-UNIWARD / UERD / nsF5, random payload per image, all cores |
| `prep/shards.py` | prep | compressed int16 DCT shards + `dataset.json` with hashes |
| `prep/synth.py` | prep | synthetic images for smoke tests |
| `prep/run_prep.sh` | prep | runs the steps above and uploads to S3 |
| `train/m6_jpeg_stego.py` | GPU | trainer (AMP, resume, S3 checkpoints, metrics, ONNX) |
| `train/run_train.sh` | GPU | on-box entry: NVMe, data sync, Spot watcher, power-off |
| `train/m1_names.py`, `train/m3_structure.py` | CPU | CPU-only M1/M3 baselines with leave-one-family-out |
| `export/onnx_export.py` | GPU/CPU | ONNX (IDCT inside the graph), onnxruntime check, model card |
| `eval/cpu_bench.py` | CPU | CPU speed + detection quality of exported models and int8 variants ([test plan](CPU-INFERENCE-TEST-PLAN.md)) |
| `features/filia_features.py` | – | contract for `filia features --jsonl` (**placeholder**: not in FILia yet) |
| `aws/setup_account.sh` | once | bucket, IAM role scoped to the bucket prefix, quota check |
| `aws/launch_prep.sh`, `aws/launch_train.sh` | laptop | launch + watch + relaunch on Spot interruption |
| `aws/results.sh`, `aws/cleanup.sh` | laptop | fetch results; find leftovers, delete old checkpoints |
| `aws/config.env.example` | – | all parameters (copy to `aws/config.env`, git-ignored) |

## Runbook

### 0. Local prerequisites

- AWS CLI v2, signed in (`aws sts get-caller-identity` works); `git`, `uv` ≥ 0.11.
- `cp aws/config.env.example aws/config.env`, then set `FDT_BUCKET` (globally unique) and
  `AWS_REGION`. The config holds no account IDs or keys: the CLI uses your normal credentials.
  Values must not contain `#`.

### 1. One-time AWS setup

```bash
aws/setup_account.sh
```

This script:

- creates the bucket with public access blocked, SSE-S3, and abort of incomplete uploads after 3 days;
- creates the role and instance profile `fdt-ec2-training`, whose S3 rights cover
  `s3://$FDT_BUCKET/$FDT_PREFIX/*` only, plus optionally `AmazonSSMManagedInstanceCore` so you can
  open a shell with Session Manager. No SSH and no inbound ports are needed;
- prints your EC2 quotas.

**Quotas: read this.** New accounts often have **0 vCPUs** for G instances, both for
*"All G and VT Spot Instance Requests"* and *"Running On-Demand G and VT instances"*. A
g5.xlarge needs 4 vCPUs. Request at least **8** in each (the script prints the command). For the
prep stage, *"All Standard … Spot Instance Requests"* must be ≥ 64. Increases take minutes to a
few days, so request them first.

The default VPC works as is. If you use your own subnets (`FDT_SUBNET_IDS`), they need outbound
internet access (public IP or NAT) to reach PyPI, Hugging Face (pretrained weights) and Open
Images. List subnets in several AZs, because Spot capacity differs per AZ.

### 2. Smoke test locally (free, about 2 min)

```bash
uv sync --group prep --group train --group export
FDT_SYNTHETIC=24 FDT_ROOT=/tmp/fdt FDT_DATASET=smoke prep/run_prep.sh
uv run python -I -m train.m6_jpeg_stego --data /tmp/fdt/datasets/smoke --run-dir /tmp/fdt/run \
    --epochs 1 --batch-size 8 --no-pretrained --device cpu --amp none
```

### 3. Prepare data (CPU)

1. **Build a training manifest** (pins SHA-256 on first download; run on the prep box or any machine):

   ```bash
   uv run --group prep python -I -m prep.openimages_manifest --subset train --n 100000 \
       --out data/covers-openimages-100k.toml --work /tmp/fdt-untrusted/oi
   git add data/covers-openimages-100k.toml && git commit -m "Add 100k Open Images cover manifest"
   ```

   The launchers ship the *committed* code (`git archive HEAD`), so commit manifests before launching.

2. **Run prep on a CPU Spot instance** (or locally: `FDT_BUCKET=... prep/run_prep.sh`):

   ```bash
   FDT_DATASET=v1-256 FDT_TILE=256 FDT_MANIFESTS=data/covers-openimages-100k.toml aws/launch_prep.sh
   ```

   The instance downloads covers into `untrusted/raw` (only parsed, Python runs with `-I`),
   builds tiles, embeds stego on all cores and writes shards. It uploads them to
   `s3://$FDT_BUCKET/$FDT_PREFIX/datasets/v1-256/` and terminates. Datasets are immutable: a new
   setting needs a new `FDT_DATASET`.

### 4. Train (GPU)

1. **Benchmark first (about 15 min, under US$0.50).** This checks the driver, the quota and the
   real throughput before you spend on a full run:

   ```bash
   FDT_RUN_ID=bench-g5 FDT_TRAIN_INSTANCE_TYPES=g5.xlarge \
   FDT_TRAIN_ARGS="--epochs 1 --max-steps 600 --log-every 100 --no-export" aws/launch_train.sh
   aws/results.sh bench-g5      # img_per_s is in train_log.jsonl
   ```

   Repeat with `g6.xlarge` if you want to check the ranking below on your own data.

2. **Full run:**

   ```bash
   FDT_RUN_ID=m6-b0-256-r1 FDT_DATASET=v1-256 aws/launch_train.sh
   # tuning: FDT_RUN_ID=m6-b0-256-lr3e-4 FDT_TRAIN_ARGS="--epochs 25 --lr 3e-4" aws/launch_train.sh
   ```

   - With `FDT_WATCH=1` (default) the script stays attached and relaunches after Spot interruptions.
   - After `FDT_SPOT_ATTEMPTS` Spot launches it falls back to on-demand (`FDT_ONDEMAND_FALLBACK=1`).
   - Ctrl-C detaches. The instance still finishes and powers off by itself. Run the launcher in
     `tmux` or `nohup` if you want auto-relaunch while your laptop sleeps.
   - Several runs can go in parallel (one launcher each), up to your vCPU quota.

3. **CPU models on the same instance (optional).** M1 and M3 need no GPU, but they can run on
   the GPU box after M6, so one session trains everything:

   ```bash
   FDT_RUN_ID=all-r1 FDT_EXTRA_MODELS="m1_names m3_structure" aws/launch_train.sh
   ```

   For each model the box looks for `s3://$FDT_BUCKET/$FDT_PREFIX/features/<model>.jsonl`. If
   it is there, the model trains on it and its results go to `runs/<id>/<model>/`. If not, the
   model is skipped with a log line (until `filia features --jsonl` exists, upload JSONL in the
   format of `features/filia_features.py`). Use `FDT_EXTRA_MODELS_DEMO=1` to train on the built-in
   demo data instead, as a wiring test. They add minutes, i.e. a few cents, to a run.

### 5. Collect results

```bash
aws/results.sh --list
aws/results.sh m6-b0-256-r1          # -> results/m6-b0-256-r1/{metrics.json,model.onnx,model_card.json,logs/}
```

`metrics.json` holds the following:

- AUC (cover vs. any stego), P_E, recall at 1% and 0.1% false alarms;
- AUC per stego method, on val (best epoch) and test;
- the dataset hash, licences and `ship_ok`.

The ONNX model takes dequantised DCT coefficients `[N, H/8, W/8, 8, 8]` and returns
`probs`/`p_stego`. The IDCT is inside the graph and uses only standard ops (MatMul, Conv,
Transpose, …), so FILia's tract runtime gets no extra preprocessing.

### 6. Cleanup

```bash
aws/cleanup.sh                 # lists running fdt-* instances, loose volumes, bucket size
aws/cleanup.sh --terminate     # kill everything fdt-* that is still alive
aws/cleanup.sh --delete-ckpt   # drop checkpoints of finished runs (≈ 50 MB each)
# to remove everything: aws s3 rm --recursive s3://$FDT_BUCKET/$FDT_PREFIX/ ; delete the bucket,
# the role/instance profile fdt-ec2-training in IAM
```

## Instance recommendation and cost estimate

### Prices (USD per hour, Linux, collected 2026-12-17)

**eu-north-1 (Stockholm), the default region:**

| Instance | GPU (memory, bandwidth) | vCPU / RAM | On-demand | Spot per AZ | Spot interruption band |
|---|---|---|---|---|---|
| **g5.xlarge** | A10G (24 GB, 600 GB/s) | 4 / 16 GiB | 1.067 | **0.562 (1b), 0.573 (1c)** | > 20% |
| g5.2xlarge | A10G | 8 / 32 GiB | 1.286 | 0.610 (1c), 0.650 (1b) | > 20% |
| g6.xlarge | L4 (24 GB, 300 GB/s) | 4 / 16 GiB | 0.854 | 0.320 (1b), 0.412 (1a) | > 20% |
| g6.2xlarge | L4 | 8 / 32 GiB | 1.037 | 0.329 (1b), 0.406 (1a) | 15–20% |
| g6e.xlarge | L40S (48 GB, 864 GB/s) | 4 / 32 GiB | 1.974 | 0.958 (1a), 1.118 (1b) | > 20% |
| **c7a.16xlarge** (prep) | – | 64 / 128 GiB | 3.516 | **0.714 (1a), 0.771 (1c), 0.934 (1b)** | 5–10% |

g5 is offered in eu-north-1b and 1c only, g6 and g6e in 1a and 1b. List subnets in all three AZs
(`FDT_SUBNET_IDS`) so the launcher can use whichever has capacity. p4d/p5 were not checked in
Stockholm; they are overkill anyway (see below).

**For comparison (same day):**

| Instance | us-east-1 on-demand | us-east-1 Spot | eu-central-1 on-demand | eu-central-1 Spot |
|---|---|---|---|---|
| g5.xlarge | 1.006 | 0.68–0.96 | 1.258 | 0.47–0.75 |
| g5.2xlarge | 1.212 | 0.956 | 1.516 | 0.67–1.18 |
| g6.xlarge | 0.805 | 0.70–0.80 | 1.006 | 0.565–0.60 |
| g6.2xlarge | 0.978 | 0.825 | 1.223 | 0.73–0.86 |
| g6e.xlarge | 1.861 | 1.52–1.86 | 2.327 | 1.38 (1 AZ), else = on-demand |
| p4d.24xlarge (8× A100 40 GB) | 21.958 | 14.645 | not checked | not checked |
| p5.48xlarge (8× H100) | 55.040 | 27.931 | not checked | not checked |
| c7a.16xlarge | 3.285 | 0.91–1.22 | 3.748 | 1.04–1.22 |

Stockholm's on-demand prices are about 15% below Frankfurt's and about 6% above us-east-1's. Its
GPU Spot prices are low and steady across zones. Frankfurt's best zone is sometimes cheaper for
g5.xlarge but its other zones cost up to 0.75, and us-east-1 GPU Spot was only 4–32% below on-demand.

| Other costs | Price | Note |
|---|---|---|
| S3 Standard storage | about US$0.023–0.026/GB-month (us-east-1: 0.023 verified; eu-north-1 **not re-verified**) | datasets ≈ 11 GB (256²) / ≈ 40 GB (512²) per 100k covers (measured shard size, scaled) |
| S3 → EC2, same region | **free** | AWS S3 pricing page |
| Internet egress | first 100 GB/month free, then about US$0.09/GB | results are < 100 MB per run |
| S3 requests | PUT US$0.005/1k, GET US$0.0004/1k | ≈ 200 shards: negligible |
| EBS gp3 root | ≈ US$0.08/GB-month (**not re-verified**) | 120 GB for 5 h ≈ US$0.07 |
| Pulling Open Images from `open-images-dataset` (us-east-1 bucket) | ≈ US$0.09/GB inter-region, paid by the bucket owner, not by us; downloads run on the prep box | |

### Throughput estimate: EfficientNet-B0, AMP, 1 channel *(estimates, not measured here)*

Anchor: NVIDIA's NGC EfficientNet-B0 PyTorch AMP training reference gives **2,489 img/s on one
A100 80 GB** and 1,301–1,401 img/s on one V100, at ImageNet 224². Scaling:

1. Cost grows with pixel count: ×0.77 at 256², ×0.19 at 512².
2. EfficientNet's depthwise convolutions are bound by memory bandwidth. Throughput was scaled
   with (bandwidth ratio to the A100)^0.8, which reproduces the V100/A100 ratio of the NGC table.
   The L40S was raised a little for its 96 MB L2 cache and its compute.

| GPU | 224² | **256²** | **512²** | GPU-h per run at 256² | GPU-h per run at 512² |
|---|---|---|---|---|---|
| A100 (reference) | 2,489 (NGC) | ≈ 1,900 | ≈ 475 | ≈ 1.5 | ≈ 5.8 |
| A10G (g5) | ≈ 935 | **≈ 715** | **≈ 180** | **≈ 3.9** | **≈ 15.4** |
| L4 (g6) | ≈ 540 | ≈ 410 | ≈ 105 | ≈ 6.8 | ≈ 26.5 |
| L40S (g6e) | ≈ 1,250–1,700 | ≈ 1,100 | ≈ 270 | ≈ 2.5 | ≈ 10.3 |

A "run" here is 100k covers × (cover + J-UNIWARD + UERD + nsF5) = 400k samples × 25 epochs =
**10M samples**, the plan's size. Validation adds about 3%. Each launch adds about 0.25 h for
boot, `uv sync` and data sync.

- `--stem-stride 1` (an ALASKA2 trick: keep the first layer at full resolution) costs about 4× more.
- Measure before you trust these numbers: step 4.1 above, about 15 minutes.

### Cost per run and per campaign *(estimates)*

These use the GPU-h above plus 0.25 h overhead. Spot adds +10% for redone work after
interruptions. Euro figures use the ECB rate of 15 Dec 2026 (1 € = US$1.0733). Prices are
eu-north-1 unless a column says otherwise.

**256² tiles, one run:**

| Instance | Hours | On-demand | **Spot** | Frankfurt Spot | us-east-1 on-demand |
|---|---|---|---|---|---|
| **g5.xlarge** | 4.1 | $4.37 (€4.08) | **$2.54–2.58 (€2.36–2.41)** | $2.12–3.41 | $4.16 |
| g6.xlarge | 7.0 | $5.98 (€5.57) | $2.46–3.17 (€2.30–2.95) | $4.37–4.64 | $5.66 |
| g6e.xlarge | 2.8 | $5.53 (€5.15) | $2.95–3.44 (€2.75–3.21) | $4.22–7.10 | $5.16 |

**512² tiles, one run:**

| Instance | Hours | On-demand | **Spot** | Frankfurt Spot | us-east-1 on-demand |
|---|---|---|---|---|---|
| **g5.xlarge** | 15.7 | $16.75 (€15.61) | **$9.71–9.89 (€9.05–9.22)** | $8.04–12.94 | $15.78 |
| g6.xlarge | 26.7 | $22.79 (€21.23) | $9.40–12.09 (€8.75–11.27) | $16.60–17.63 | $21.50 |
| g6e.xlarge | 10.5 | $20.73 (€19.31) | $11.07–12.91 (€10.31–12.03) | $16.03–26.97 | $19.61 |

At 512², raise `FDT_TRAIN_MAX_HOURS` to about 20 (or 30 for g6) so the safety shutdown does not
stop the run. A run interrupted that way resumes from its checkpoint if relaunched with the same
`FDT_RUN_ID`.

**Campaigns on g5.xlarge in eu-north-1:**

| Campaign | Spot | On-demand |
|---|---|---|
| 5 runs at 256² | $12.7–12.9 (€12) | $22 (€20) |
| 10 runs at 256² | $25.4–25.8 (€24) | $44 (€41) |
| + 1 final run at 512² | + $10 | + $17 |
| + prep: c7a.16xlarge, about 1 h for 256², about 1.5 h for 512² (100k covers) | + $1–2 | + $4–7 |
| + S3, about 55 GB for 1–2 months | + $1.3–3 | + $1.3–3 |
| **Total, a realistic tuning campaign (5–10 runs + final)** | **≈ US$25–40 (€23–38)** | **≈ US$44–70 (€41–66)** |

The same campaign was ≈ US$23–54 on Frankfurt Spot and ≈ US$43–70 on us-east-1 on-demand: Stockholm
is about as cheap at the low end and has a clearly lower upper bound, because its Spot prices
are steadier across zones.

For comparison, p4d and p5 are overkill:

- One 256² run on one A100 of a p4d.24xlarge takes ≈ 1.7 h, ≈ US$37 on-demand: you pay for 8
  GPUs and use one.
- With multi-GPU training (not implemented) the same run takes ≈ 0.45 h, ≈ US$10 on-demand /
  US$6.6 Spot. That is still 2–3× a g5.xlarge Spot run, and it needs a 96-vCPU P quota that new
  accounts rarely get.
- A p5 costs US$55/h on-demand.
- These boxes only make sense for much larger models (EfficientNet-B4+ at 512², ensembles), or
  when wall-clock time matters more than money.

### Why g5.xlarge, and when to pick something else

- **Value.** In Stockholm, g5.xlarge and g6.xlarge Spot cost about the same per run (the L4's
  half memory bandwidth is offset by its low Spot price there), and g6e.xlarge costs 15–35% more.
  g5.xlarge wins on time: a 256² run takes ≈ 4 h instead of ≈ 7 h, so it is exposed to fewer
  Spot interruptions, and its price is the same in both of its zones. g6.xlarge on-demand would
  cost ≈ 35% more than g5.xlarge on-demand.
- **Smallest size.** The `.xlarge` size (4 vCPU) is enough because preprocessing happens before
  the GPU stage. The `2xlarge` sizes cost 20% more for no speed gain. They are in the fallback
  list only for capacity.
- **Fallback order** in `FDT_TRAIN_INSTANCE_TYPES`: `g5.xlarge g6.xlarge g6.2xlarge g5.2xlarge`.
  In Stockholm g6.2xlarge Spot (0.33–0.41) is cheaper than g5.2xlarge Spot and has the lowest
  interruption band of the GPU types (15–20%), so it comes before g5.2xlarge. If the benchmark
  in step 4.1 shows the L4 closer to the A10G than estimated, put g6.xlarge first.
- **g6e.xlarge (L40S)** gives the fastest results (≈ 2.8 h at 256², ≈ 10.5 h at 512²) for about
  1.5–2× the money. Use it for the final 512² run if a result by tomorrow morning matters.
- **Re-check prices** in the Vantage and DoiT tables below and with
  `aws ec2 describe-spot-price-history --instance-types g5.xlarge g6.xlarge --product-descriptions Linux/UNIX --start-time $(date -u +%FT%T)`.
  Spot prices move, and today's 46–63% discount in Stockholm may not hold.

### Measured here (4-vCPU sandbox, no GPU)

| What | Result |
|---|---|
| Prep, 64 real Open Images covers, 256² | fetch + tiles + 192 stego + shards in 10 s; stego ≈ 0.44 CPU-s per cover for all 3 methods |
| Prep, the same covers at 512² | stego ≈ 1.3 CPU-s per cover → 100k covers ≈ 36 CPU-h ≈ 35 min on 64 cores |
| Shard size | ≈ 28 KB/sample at 256², ≈ 100 KB/sample at 512² (compressed int16 DCT) |
| Trainer, CPU, 1 epoch, synthetic + real shards | runs end to end, checkpoint/stop/resume, ONNX export; onnxruntime vs PyTorch max abs diff 6e-8 |
| M1 / M3 CPU demos | 33 s / 4 s on 4 vCPU |

## Sources (all accessed 2026-12-17)

**Prices and instance data:**

- On-demand and Spot prices, us-east-1: Vantage, `instances.vantage.sh/aws/ec2/<type>`
  (g5.xlarge, g5.2xlarge, g6.xlarge, g6.2xlarge, g6e.xlarge, p4d.24xlarge, p5.48xlarge,
  c7a.16xlarge, c7i.16xlarge). Pages show "Updated 12/12/2026"–"12/17/2026".
- Spot price per AZ, interruption bands, eu-north-1 and eu-central-1 on-demand: DoiT,
  `www.doit.com/compute/spot/<region>/<type>` (eu-north-1: g5.xlarge, g5.2xlarge, g6.xlarge,
  g6.2xlarge, g6e.xlarge, c7a.16xlarge). The pages give no date; read 2026-12-17.
- AWS's own price endpoints (`b0.p.awsstatic.com` price-list JSON, `website.spot.ec2.aws.a2z.com`)
  were **blocked by this sandbox's network policy**, so the figures above are from these
  third-party trackers, which mirror the AWS Price List API.
- S3: `aws.amazon.com/s3/pricing/`. Same-region transfer is free and the first 100 GB of egress
  is free; the storage table did not render. The US$0.023/GB-month figure comes from CloudZero,
  "S3 pricing" (updated 2026-07-30). The Stockholm and Frankfurt storage and EBS gp3 prices are from
  memory, **not re-verified**.

**Throughput:**

- NVIDIA NGC, EfficientNet for PyTorch, performance page: B0 AMP training, 1× A100 80 GB
  2,489 img/s; 1× V100 1,301–1,401 img/s.
- The GPU ratios above are the author's **estimates** from memory bandwidth (A100 2.0 TB/s,
  A10G 600 GB/s, L4 300 GB/s, L40S 864 GB/s).

**AMI, data and currency:**

- DLAMI: AWS docs, "AWS Deep Learning OSS AMI GPU PyTorch 2.12 (Ubuntu 24.04)", latest release
  2026-11-21. SSM parameter
  `/aws/service/deeplearning/ami/x86_64/oss-nvidia-driver-gpu-pytorch-2.12-ubuntu-24.04/latest/ami-id`.
- Ubuntu AMI for prep: Canonical's SSM parameter
  `/aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id`.
- Open Images: `storage.googleapis.com/openimages/web/download_v7.html` and
  `github.com/cvdfoundation/open-images-dataset`. The bucket is `open-images-dataset`, accessed
  anonymously; images are rescaled to ≤ 1024 px.
- EUR/USD: ECB reference rate of 15 Dec 2026, 1.0733 (via poundsterlinglive.com).

## Open questions and risks

- **Throughput numbers are estimates.** Run the 15-minute benchmark (step 4.1) on g5.xlarge and
  g6.xlarge before a campaign. If the L4 does better than estimated, switch the order.
- **CUDA driver.** `torch==2.15.0` from PyPI ships CUDA 13 libraries and needs an NVIDIA driver
  ≥ 580. The DLAMI of 2026-11 should have it. The trainer exits at once if CUDA is unavailable,
  and the box powers off. If it fails, pin an older torch or use the DLAMI's `/opt/pytorch` venv.
- **Pretrained weights** come from the Hugging Face Hub via timm at run time (outbound HTTPS
  needed). If that fails, pre-stage them into S3.
- **`filia features --jsonl` does not exist yet.** M1/M3 run on demo data or on JSONL you supply
  (contract in `features/filia_features.py`).
- **Cover diversity.** Open Images is rescaled Flickr JPEG. Add own phone photos (licence `OWN`,
  `file://` URLs in a manifest) so the model does not learn "Flickr vs. not". Add more stego
  tools (steghide, F5, OutGuess) later as extra classes.
- **Spot interruptions:** the interruption band is above 20% for most G types in Stockholm and
  us-east-1. Checkpointing limits the loss,
  but the watcher must keep running on your laptop to relaunch.
