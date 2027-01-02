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
| GPU instance | **g5.xlarge** (1× A10G 24 GB, 4 vCPU, 16 GiB), **Spot**, falling back to g6.xlarge. Switch with `FDT_PROFILE=cheap\|default\|fast` ([Choosing the instance type](#choosing-the-instance-type)) | EfficientNet-B0 training is limited by memory bandwidth. The A10G (600 GB/s) finishes a run in about 60% of the L4's (300 GB/s) time. In Stockholm a g6.xlarge Spot run costs about the same as a g5.xlarge one, but takes 7 h instead of 4 h. The cheapest size is enough because the GPU box does no data preparation. |
| Prep instance | **c7a.16xlarge Spot** (64 physical cores), or a laptop for 256² datasets | Stego embedding is the only heavy CPU step: ≈ 330 covers/s at 256² (all 3 methods), so ≈ 5 min for 100k covers, ≈ 20 min for 400k ([Prep throughput](#prep-throughput-stego)). |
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
- **Licences.** Default manifests are `ship_ok = true` (CC BY 2.0 Open Images, own photos).
  ALASKA2, BOSSbase and other non-commercial data may be used for training too (a licence never
  blocks training or testing, owner 23 Dec 2026); `FDT_EVAL_ONLY_FAMILIES` puts them into `test`
  only when you want an evaluation-only use. `dataset.json` records `ship_ok` and the licences,
  every model card carries them, and a `ship_ok = false` model is listed in FILia's
  [HOSTED-SERVICE-LICENCES.md](https://github.com/bevisalabs/FILia/blob/dev/docs/HOSTED-SERVICE-LICENCES.md) (not for a hosted or paid service).

### Files

| Path | Stage | What |
|---|---|---|
| `data/covers-openimages-starter.toml` | – | 64 pinned Open Images CC BY 2.0 covers (url, sha256, licence, attribution) |
| `prep/openimages_manifest.py` | prep | builds bigger pinned manifests from the Open Images metadata CSV |
| `prep/fetch.py` | prep | downloads per manifest (https, s3, file), verifies SHA-256, untrusted dir |
| `prep/covers.py` | prep | luminance tiles 256²/512² (several distinct per photo), random QF from a list or range, optional double compression, split by source hash |
| `prep/stego.py` | prep | conseal J-UNIWARD / UERD / nsF5, random payload per image, all cores |
| `prep/shards.py` | prep | compressed int16 DCT shards + `dataset.json` with hashes |
| `prep/synth.py` | prep | synthetic images for smoke tests |
| `prep/run_prep.sh` | prep | runs the steps above and uploads to S3 |
| `train/m6_jpeg_stego.py` | GPU | trainer (AMP, resume, S3 checkpoints, metrics, ONNX) |
| `train/run_train.sh` | GPU | on-box entry: NVMe, data sync, Spot watcher, power-off |
| `train/m1_names.py`, `train/m3_structure.py` | CPU | CPU-only M1/M3 baselines with leave-one-family-out |
| `export/onnx_export.py` | GPU/CPU | ONNX (IDCT inside the graph), onnxruntime check, model card |
| `eval/cpu_bench.py` | CPU | CPU speed + detection quality of exported models and int8 variants ([test plan](CPU-INFERENCE-TEST-PLAN.md)) |
| `features/filia_features.py` | – | wrapper over FILia's `filia dev features`; writes the features JSONL (run locally, not on the box) |
| `aws/setup_account.sh` | once | bucket, IAM role scoped to the bucket prefix, quota check |
| `aws/launch_prep.sh`, `aws/launch_train.sh` | laptop | launch + watch + relaunch on Spot interruption |
| `aws/results.sh`, `aws/cleanup.sh` | laptop | fetch results; find leftovers, delete old checkpoints |
| `aws/status.sh`, `aws/logs.sh`, `aws/ssh.sh`, `aws/control.sh` | laptop | watch and steer running instances ([Watching and controlling a run](#watching-and-controlling-a-run)) |
| `aws/ssh-key.sh`, `aws/ssh-allow-ip.sh` | once | operator SSH key; point the SSH security group at the current IP |
| `aws/fdt_agent.py`, `aws/instance-prelude.sh` | instance | heartbeat + control agent and SSH key setup, embedded in the user data |
| `aws/config.env.example` | – | all parameters (copy to `aws/config.env`, git-ignored) |

## Runbook

### 0. Local prerequisites

- AWS CLI v2, signed in (`aws sts get-caller-identity` works); `git`, `uv` ≥ 0.14 (the version in `FDT_UV_VERSION`; uv.lock is written by it).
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
  `s3://$FDT_BUCKET/$FDT_PREFIX/*` only (optionally also `AmazonSSMManagedInstanceCore`; the
  scripts do not use Session Manager). Shell access is SSH from one IP, set up once by the owner,
  see [Watching and controlling a run](#watching-and-controlling-a-run);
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

2. **Run prep on a CPU Spot instance** (or locally: `FDT_BUCKET=... prep/run_prep.sh`), after
   the benchmark of the same commit and type
   ([Benchmark before every full run](#benchmark-before-every-full-run); the launcher refuses
   otherwise):

   ```bash
   FDT_DATASET=v1-256 FDT_TILE=256 FDT_MANIFESTS=data/covers-openimages-100k.toml aws/launch_prep.sh
   ```

   The instance downloads covers into `untrusted/raw` (only parsed, Python runs with `-I`),
   builds tiles, embeds stego on all cores and writes shards. It uploads them to
   `s3://$FDT_BUCKET/$FDT_PREFIX/datasets/v1-256/` and terminates. Datasets are immutable: a new
   setting needs a new `FDT_DATASET`.

#### Benchmark before every full run

Owner rule of 2026-12-21 (binding: [AGENT-TRAINING-INSTRUCTIONS.md §0, rule 10](AGENT-TRAINING-INSTRUCTIONS.md#0-rules-that-always-apply)):
the prep run `prep-v2-256` spent hours at a ninth of the possible speed, which a 10-minute
benchmark would have shown. So every full run is preceded by a short benchmark on the **same
instance type, commit and settings**, and the launchers enforce it:

| | Benchmark | Writes | Judged on |
|---|---|---|---|
| prep | `FDT_STEGO_BENCH=N` (first N covers of the first manifest; variant `malloc` = the real settings) | `bench/prep/<type>/<commit>.json` | covers/s; system time ≤ 20 %; ≥ 70 % busy of the CPUs the step uses |
| train | `FDT_BENCH=1` (configured `FDT_TRAIN_ARGS` + `--epochs 1 --max-steps 600 --log-every 100 --no-export`), or any `--max-steps` ≤ 2000 | `bench/train/<type>/<commit>.json` | img/s (median of the second half); GPU utilisation ≥ 70 %; system time ≤ 20 % |

A record has `verdict` `ok` or `investigate` with the reasons (`fdtlib/benchrec.py`). Without a
record with verdict `ok` for the shipped commit (`git rev-parse --short=12 HEAD`), at most
`FDT_BENCH_MAX_AGE_DAYS` (7) days old, `aws/launch_prep.sh` and `aws/launch_train.sh` stop before
launching anything; with records for only some of the configured types they launch only on
those, and they print each record's numbers (`aws/bench_check.py`). A new commit needs a new
benchmark. Dry runs show what the gate needs; dry runs, self-tests, synthetic smoke runs and the
benchmarks are exempt. `FDT_SKIP_BENCH=1` bypasses it with a loud warning: **owner's explicit OK
only**.

#### Prep throughput (stego)

Measured on 2026-12-21 with `FDT_STEGO_BENCH` (below), 12,000 real Open Images covers at 256²,
J-UNIWARD + UERD + nsF5 per cover, every variant byte-identical (same SHA-256 over all files):

| c7a.16xlarge (64 cores) | covers/s | CPU busy | of which system |
|---|---|---|---|
| before (64 workers, glibc defaults) | 37 | 98 % | 89 % |
| heap tuning, 64 workers | 239 | 98 % | 1 % |
| heap tuning, 48 / **40 (default)** / 32 / 24 workers | 310 / **333** / 327 / 287 | 74 / 62 / 50 / 38 % | ≈ 1 % |
| verification run, final code: before / 40 / 32 workers | 36.9 / **330** / 308 | 99 / 62 / 48 % | 90 / 1 / 1 % |
| c6i.16xlarge: before / tuned 64 / 40 / 32 workers | 41 / 67 / 73 / 77 | 98 / 99 / 62 / 50 % | 78 / 0.5 / 0.4 / 0.3 % |

- **Cause of the old slowness:** conseal's payload search allocates and frees ~1.5 MB numpy
  arrays hundreds of times per cover. With glibc's default heap settings each one was a fresh
  `mmap` that the kernel had to fault in and zero (≈ 110,000 page faults per cover), and 64
  processes doing that fight over kernel locks: 89 % of the CPU time went to the kernel.
  On AMD (c7a) CloudWatch showed only 25–37 % `CPUUtilization` meanwhile, most likely because vCPUs spinning on
  those kernel locks are parked by the hypervisor (inside the instance `/proc/stat` showed 98 %
  busy, no idle, all 64 CPUs usable); on Intel (c6i) the same run showed 98 % in CloudWatch.
  `prep/stego.py` now sets the heap thresholds with `mallopt` in every worker
  (`FDT_STEGO_MALLOPT=0` switches it off for comparisons).
- **Why 5/8 of the CPUs:** with the tuning the step is limited by memory bandwidth and shared
  cache, not cores. More than ~40 workers on c7a make every cover slower (0.26 CPU-s per cover
  at 64 workers vs 0.12 at 40), so the default is 5/8 of the CPUs (40 of 64; fastest on c7a,
  5 % behind 32 on c6i); `FDT_STEGO_WORKERS` overrides. The stego log line also prints how many
  CPUs the process may use and its cgroup quota (64 of 64, none, on the prep instance).
  Low CPU use in the heartbeat during stego is therefore expected now.
- **Benchmark it yourself** (≈ 10 min, ≈ US$0.15 on c7a Spot; uploads
  `logs/stego-bench-<time>/bench.md` and `bench.json`, builds no dataset):

  ```bash
  FDT_STEGO_BENCH=12000 FDT_STEGO_BENCH_VARIANTS=baseline-w1,malloc,malloc-w0.625 \
    FDT_DATASET=stego-bench-5 FDT_MANIFESTS=data/covers-openimages-train-100000.toml \
    FDT_PREP_INSTANCE_TYPES=c7a.16xlarge FDT_PREP_ROOT_GB=40 FDT_PREP_MAX_HOURS=1 \
    FDT_ONDEMAND_FALLBACK=0 aws/launch_prep.sh
  ```

  Variant names are documented in `prep/stego_bench.py` (`baseline`/`malloc`, `w<x>` workers as a
  multiple of the CPUs, `c<n>` chunk size, `thp`, `1thread`). Huge pages for the heap (`thp`),
  one BLAS thread and chunk size 1 made no difference.

#### Dataset versions: v1-256 and v2-256

| | **v1-256** (2026-12-18) | **v2-256** (2026-12-21) |
|---|---|---|
| Source photos | 100k Open Images train (`data/covers-openimages-train-100000.toml`) | the same 100k photos (originals restored from `raw/openimages/` in the bucket) |
| Tiles per photo | 1 | **4** distinct 256² crops (`FDT_TILES_PER_IMAGE=4`), pairwise overlap ≤ 25 % of a tile (`FDT_MAX_TILE_OVERLAP`), each with its own stego versions |
| Downscale before cropping | short side to 256–512 px | short side to 512–1024 px (room for 2 × 2 tiles; k = 1 keeps the v1 range) |
| Final JPEG quality | 75, 90 or 95 | **60–98** (`FDT_QFS=60-98`, every integer) |
| Compression history | single | **50 % double-compressed** (`FDT_DOUBLE_SHARE=0.5`): QF1 from 60–98, decode to pixels, re-encode at QF2 ≠ QF1; aligned on the 8×8 grid |
| Stego | J-UNIWARD, UERD, nsF5 on the final JPEG; payload 0.1–0.5 / 0.1–0.5 / 0.05–0.3 bpnzAC | unchanged |
| Covers | ≈ 100k | ≈ 400k (≈ 1.6M samples with stego) |

Why: M6 overfitted v1. In run `m6-stem1-e25` the val AUC peaked at 0.701 after epoch 2 and fell
to 0.61 by epoch 7 while the train loss kept falling, although the input pipeline already
decompresses to pixels, applies D4 flips/rotations, keeps covers next to their stego and uses
dropout 0.2 and weight decay 0.01. The data had too little variety. Four crops per photo give 4×
the covers at no download cost. Real JPEGs come from many quality settings and are often re-saved
(editor, messenger, social platform), which leaves double-quantisation traces that a detector
trained only on single-compressed covers at three qualities never sees (FILia's JPEG
steganography research report: realistic covers need double compression and a wide quality
range). The payload ranges stay: bpnzAC already scales with the number of non-zero coefficients,
so the relative difficulty stays comparable across qualities.

Splits stay per source photo (hash of its SHA-256): all four tiles of one photo are in the same
split, so no photo leaks between train, val and test. Every random choice (crop, scale, QF,
single/double, QF1) is derived from the seed and the photo's hash, so a re-run gives identical
files. The QF1/QF2 of each cover are in the work dir's `covers.jsonl`, in `covers.jsonl.gz` next
to `dataset.json` (per cover: `qf`, `qf1`, `double`, `split`, `source_id`, for subgroup
evaluation; not a shard field, the shard format is unchanged), and summarised in
`dataset.json → covers` (QF histograms single/double, QF1 histogram, QF1 < / > QF2, skipped
covers) and `dataset.json → class_counts`.

```bash
FDT_DATASET=v2-256 FDT_TILE=256 FDT_TILES_PER_IMAGE=4 FDT_QFS=60-98 FDT_DOUBLE_SHARE=0.5 \
FDT_MANIFESTS=data/covers-openimages-train-100000.toml FDT_PREP_MARKET=spot FDT_ONDEMAND_FALLBACK=0 \
FDT_PREP_MAX_HOURS=6 aws/launch_prep.sh
```

Stego is ≈ 4× v1's 45 min on c7a.16xlarge. Training on v2 takes ≈ 4× longer per epoch than on
v1 for the same number of epochs; fewer epochs should be needed.

### 4. Train (GPU)

1. **Benchmark first (about 15 min, under US$0.50; required, see
   [Benchmark before every full run](#benchmark-before-every-full-run)).** This checks the driver,
   the quota and the real throughput with the full run's settings before you spend on it:

   ```bash
   FDT_BENCH=1 FDT_RUN_ID=bench-g5 FDT_TRAIN_INSTANCE_TYPES=g5.xlarge aws/launch_train.sh
   aws/results.sh bench-g5      # img_per_s is in train_log.jsonl; the record in bench/train/
   ```

   To compare several types, use the loop in
   [Confirming the estimate](#confirming-the-estimate-kf5-benchmark-per-type).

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
   - Watch and steer it with `aws/status.sh`, `aws/logs.sh`, `aws/ssh.sh` and `aws/control.sh`
     ([Watching and controlling a run](#watching-and-controlling-a-run)).

3. **CPU models on the same instance (optional).** M1 and M3 need no GPU, but they can run on
   the GPU box after M6, so one session trains everything:

   ```bash
   FDT_RUN_ID=all-r1 FDT_EXTRA_MODELS="m1_names m3_structure" aws/launch_train.sh
   ```

   For each model the box looks for `s3://$FDT_BUCKET/$FDT_PREFIX/features/<model>.jsonl`. If
   it is there, the model trains on it and its results go to `runs/<id>/<model>/`. If not, the
   model is skipped with a log line (the box does not run FILia: write the JSONL locally with
   `features/filia_features.py`, which runs `filia dev features`, and upload it). Use `FDT_EXTRA_MODELS_DEMO=1` to train on the built-in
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

## Watching and controlling a run

Every instance the launchers start (prep and train) can be watched and steered at any time. Two
channels exist, and the first needs no inbound port at all:

1. **Heartbeat and control object in S3 (always on).** The user data starts `fdt-agent`
   (`aws/fdt_agent.py`, a systemd unit, Python standard library only) right after boot. Once a
   minute it writes `s3://$FDT_BUCKET/$FDT_PREFIX/status/<run-id>/<instance-id>.json` and reads
   `s3://$FDT_BUCKET/$FDT_PREFIX/control/<run-id>.json`. It signs these two small requests itself
   with the instance role (the AWS CLI is the fallback), so it reports before the CLI is
   installed and while the instance shuts down. When the job ends it writes a final heartbeat
   (`"final": true`, exit code) and uploads its log next to the job's logs.
2. **SSH (when the owner has opened port 22 for one IP).** Your own ed25519 key; the public half
   goes into `authorized_keys` of user `ubuntu` through the user data. No EC2 key pair is needed.

```bash
aws/status.sh                              # all live fdt instances
aws/status.sh m6-b0-256-r1                 # one run (also instances that ended in the last hour)
aws/logs.sh m6-b0-256-r1                   # bootstrap / job / agent log tails, nvidia-smi, df, top
aws/logs.sh m6-b0-256-r1 --follow          # tail -F of the job log (SSH only)
aws/ssh.sh m6-b0-256-r1                    # interactive shell (sudo works)
aws/ssh.sh m6-b0-256-r1 -- nvidia-smi      # one command, remote exit code
aws/control.sh m6-b0-256-r1 stop           # graceful stop, see below
aws/control.sh m6-b0-256-r1 extend 2       # power off 2 h later than planned
aws/control.sh m6-b0-256-r1 pause-relaunch # the watcher does not relaunch after a Spot interruption
aws/control.sh m6-b0-256-r1 resume-relaunch
aws/control.sh m6-b0-256-r1 show
```

`TARGET` is a run id (tag `fdt-run`) or an instance id. The scripts only ever see instances
tagged `fdt-role`. All of them honour `FDT_DRY_RUN=1` (print what they would do, call no AWS API).
Without SSH, `logs.sh` falls back to the heartbeat's last log lines and the serial console.

**`status.sh`** shows per instance: state, type, Spot/on-demand, AZ, uptime, cost so far (Spot
price history × time; on-demand from the table in `aws/common.sh`), whether port 22 answers,
CloudWatch CPU and network (5-minute basic monitoring, lags a few minutes), and from the
heartbeat: phase (`boot`, `setup`, `deps`, `prep`/`train`, `stopped`, `shutdown`), step
(`3/5 stego …` for prep), last train record (epoch, step, loss, img/s) and last validation
result, the shutdown deadline and extension, load, memory, disk, the CPU split since the last
heartbeat (user/system/iowait/steal/idle from `/proc/stat`, as seen inside the instance) with the
number of running (R) and blocked (D) processes, GPU utilisation, and the last 8 log lines. A heartbeat older than 3 minutes is flagged as stale. Before there is a heartbeat it
shows the bootstrap lines of the serial console. It also warns when the SSH security group does
not allow this machine's current IP.

**Heartbeat** (`status/<run-id>/<instance-id>.json`, about 2 KB, one PUT a minute):
`v, run_id, instance_id, role, type, az, market, time, boot, uptime_s, phase, final, deadline,
base_deadline, extend_max_hours, extend_cap_hours, stop_requested, exit_code, ssh_host_keys,
cpus, load, cpu_pct{user, nice, system, idle, iowait, irq, softirq, steal}, procs{R, S, D, …},
mem_used_pct, disk[{mount, used_pct, avail_gb}], gpu[{util_pct, mem_used_mb,
mem_total_mb, temp_c}], step, train{epoch, step, loss, img_per_s}, val{epoch, auc, …}, log_tail[]`.

**Control object** (`control/<run-id>.json`, written by `aws/control.sh`, reset to `run` by
every launch):

```json
{"v": 1, "action": "run", "extend_max_hours": 0, "pause_relaunch": false,
 "updated": "2026-12-18T15:28:01Z", "by": "launcher"}
```

| Field | Effect |
|---|---|
| `"action": "stop"` | **Train:** the agent creates the trainer's stop file; the trainer checkpoints to S3 (synchronously) and exits with code 3, exactly as on a Spot interruption notice; `run_train.sh` uploads its log and powers off. A later launch with the same `FDT_RUN_ID` resumes from that checkpoint. **Prep:** `run_prep.sh` ends before its next step (its work dir is local, so a stopped prep run starts over; the raw-image backup in S3 is kept). If the job has not exited after the grace period (`FDT_STOP_GRACE_MIN`, 15 min train / 2 min prep) the agent sends it SIGTERM, and 3 min later it uploads the logs and powers off itself. The watcher does not relaunch a stopped run. |
| `"extend_max_hours": H` | Power off H hours after the original deadline (`FDT_*_MAX_HOURS` after boot). Absolute, not cumulative; clamped to `FDT_EXTEND_CAP_HOURS` (default 6, set at launch), and never sooner than 10 minutes from now. The new deadline appears in the heartbeat. `launch_train.sh` prints the worst case including the cap. |
| `"pause_relaunch": true` | The local watcher (`FDT_WATCH=1`) waits instead of relaunching after a Spot interruption, until `resume-relaunch`. |

### One-time setup for SSH (owner)

The operator user cannot create or change security groups, so the owner creates one group
whose only inbound rule is TCP 22 from the operator machine's current public IP (/32). Port 22
is therefore open to that one address only, and only on fdt instances, which exist only while a
job runs (they terminate when done or at the deadline).

```bash
# 1. operator machine: create the key (private half stays in ~/.ssh, never in git or S3)
aws/ssh-key.sh
curl -fsS https://checkip.amazonaws.com           # the operator's public IP, for step 2

# 2. owner, eu-north-1, default VPC; OPERATOR_IP = the address printed above
VPC=$(aws ec2 describe-vpcs --region eu-north-1 --filters Name=is-default,Values=true \
      --query 'Vpcs[0].VpcId' --output text)
SG=$(aws ec2 create-security-group --region eu-north-1 --vpc-id "$VPC" --group-name fdt-ssh \
      --description "filia-detect-train: SSH from the operator IP only" \
      --query GroupId --output text)
aws ec2 authorize-security-group-ingress --region eu-north-1 --group-id "$SG" --ip-permissions \
  "IpProtocol=tcp,FromPort=22,ToPort=22,IpRanges=[{CidrIp=${OPERATOR_IP}/32,Description=fdt-operator}]"
echo "$SG"

# 3. operator: aws/config.env
FDT_SECURITY_GROUP_ID=sg-...                     # the id printed in step 2
```

The new group keeps the default outbound rule (all traffic), which the instances need for PyPI,
S3 and the data sources. Instances launched before the key or the group existed have no SSH; the
heartbeat and control object work for them anyway.

When the operator's IP changes, `status.sh` warns. The owner then runs `aws/ssh-allow-ip.sh` from
the operator machine's network (or the `authorize`/`revoke` pair by hand). To let the operator do
that alone, the owner can add this statement to the operator's policy (only that one group):

```json
{
  "Sid": "FdtSshRuleOperatorIp",
  "Effect": "Allow",
  "Action": ["ec2:AuthorizeSecurityGroupIngress", "ec2:RevokeSecurityGroupIngress"],
  "Resource": "arn:aws:ec2:eu-north-1:<account-id>:security-group/<sg-id of fdt-ssh>"
}
```

If `RunInstances` then fails with `UnauthorizedOperation` naming a `security-group` resource,
the operator's launch statement needs `arn:aws:ec2:eu-north-1:<account-id>:security-group/<sg-id>`
in its resources.

**Host keys are checked, never accepted blindly.** The bootstrap prints the instance's SSH host
keys to the serial console in cloud-init's format; `ssh.sh`/`logs.sh` read them with
`ec2 get-console-output`, fall back to the `ssh_host_keys` of the heartbeat (written with the
instance role), and pin them in `~/.cache/fdt/known_hosts/<instance-id>` (`HostKeyAlias` =
instance id, `StrictHostKeyChecking=yes`). The watcher pins them while the launch is fresh. If
neither source has them yet, the scripts wait and retry (10 × 30 s) and then refuse to connect.

## Choosing the instance type

Status: 2026-12-18, eu-north-1. On-demand prices come from AWS's own price list (published
2026-12-17T23:15Z). Spot prices per AZ come from DoiT (read 2026-12-18), interruption bands
from the AWS Spot Advisor data file. **Throughput figures are estimates until the benchmark
below has run on each type.** No instance was started to write this section.

### One setting

Set `FDT_PROFILE` in `aws/config.env`, or put it in front of one command:

```bash
FDT_PROFILE=default aws/launch_train.sh      # g5.xlarge first (the primary pick)
FDT_PROFILE=cheap   aws/launch_train.sh      # L4/T4, Spot only: lowest price per hour, slower
FDT_PROFILE=fast    aws/launch_train.sh      # L40S / RTX PRO 4500: result in ≈ 3–4 h
FDT_PROFILE=multi   aws/launch_train.sh      # 8× H200 (p5en.48xlarge), Spot only: see "Multi-GPU training"
FDT_DRY_RUN=1 FDT_PROFILE=fast aws/launch_train.sh   # print what would launch; no AWS call, no cost
```

| `FDT_PROFILE` | `FDT_TRAIN_INSTANCE_TYPES` (tried in order) | `FDT_ONDEMAND_FALLBACK` | `FDT_TRAIN_MAX_HOURS` |
|---|---|---|---|
| *(empty, the default)* | whatever `aws/config.env` says (the example: `g5.xlarge g6.xlarge`) | from config (1) | from config (12) |
| `default` | `g5.xlarge g6.xlarge` | 1 | 12 |
| `cheap` | `g6.xlarge g4dn.xlarge g6.2xlarge g4dn.2xlarge` | **0** (Spot only: on-demand L4/T4 runs cost more than on-demand g5) | 14 |
| `fast` | `g6e.xlarge g7.2xlarge` | 1 | 5 |
| `multi` | `p5en.48xlarge` (8× H200, torchrun + DDP) | **0** (Spot only; the launcher refuses on-demand for it) | 2 (and `FDT_EXTEND_CAP_HOURS=1`) |

- The profile sets only these three values. A variable you set in the environment wins over the
  profile, and the profile wins over `aws/config.env`. So
  `FDT_PROFILE=fast FDT_TRAIN_MAX_HOURS=14` is a fast 512² run.
- `FDT_TRAIN_ARGS` (batch size 64, bf16 AMP, 25 epochs) stays the same for every profile, so runs
  on different GPUs give comparable models. The T4 has no bf16; the trainer falls back to fp16
  with a gradient scaler by itself.
- Without a profile nothing changes: the launcher behaves exactly as before.
- Before every launch (and in a dry run), `launch_train.sh` prints the **worst case per
  instance**: the hard stop × the dearest on-demand price in the list. It warns if that exceeds
  `FDT_RUN_BUDGET_USD` (default 15). The warning does not block. The `default` list stays under
  it (12 h × g5.xlarge on-demand = US$12.80); a normal 256² run costs a fraction of that.
- All other guards stay as they were: the hard stop at boot, power-off on error and when done,
  terminate-on-shutdown, `FDT_MAX_RELAUNCHES` and `aws/cleanup.sh`.
- Only one launcher line changes per type, and the result is in the same bucket layout. You can
  switch between profiles from run to run.

### Recommendation per workload

| Workload | Pick | Price (eu-north-1) | Why |
|---|---|---|---|
| (a) Data prep (stego embedding, shards) | **c7a.16xlarge Spot** (unchanged; fallback c7i/c6a/c6i.16xlarge) | on-demand US$3.52/h; Spot ≈ US$0.71–0.93/h (2026-12-17), band 5–10% | 64 physical cores (c7i has 32 cores / 64 threads). Stego ≈ 330 covers/s at 256² (measured 2026-12-21); c6i.16xlarge only ≈ 77/s, so it is a fallback, not a saving. A 256² dataset can also be built on a laptop. |
| (b) M6 CNN, GPU | **g5.xlarge Spot** (`default`); cheaper: `cheap`; faster: `fast` | see the tables below | Lowest or near-lowest cost per run in every market, and ≈ 4 h. |
| (c) M1 / M3 (logistic regression, LightGBM) | **no extra instance**: a laptop, or `FDT_EXTRA_MODELS="m1_names m3_structure"` on the M6 box | a few cents on the GPU box | Demos run in 33 s and 4 s on 4 vCPU. If they ever need a box of their own: c7a.xlarge (US$0.22/h on-demand). |
| (d) CPU inference benchmarks ([test plan](CPU-INFERENCE-TEST-PLAN.md)) | **c7i.xlarge on-demand** (R2, x86 with AVX-512), **c7g.xlarge on-demand** (R3, ARM64) | US$0.191/h and US$0.155/h | Same hardware every time, so numbers are reproducible. On-demand, because a Spot interruption in a timing run costs more in time than it saves; an hour costs US$0.2. |

### (b) M6 on the GPU: cost per full run, not per hour

A full run is the plan's size: 100k covers × 4 classes × 25 epochs = 10M samples at 256²
(×1.03 for validation), plus 0.25 h for boot, `uv sync` and data sync. Spot adds 10% for redone
work after interruptions. Throughput is scaled from the A10G anchor (≈ 715 img/s, as KF5
expects) by memory bandwidth, as in the section on throughput further down.

| Instance | GPU (memory, bandwidth) | vCPU / RAM | On-demand $/h | Spot $/h per AZ | Spot band | **img/s at 256²** *(est.)* | **h/run** | **$/run Spot** | **$/run on-demand** |
|---|---|---|---|---|---|---|---|---|---|
| g4dn.xlarge | T4 (16 GB, 320 GB/s, no bf16) | 4 / 16 | 0.558 | 0.217 (1b), 0.230 (1a), 0.251 (1c) | 15–20% | ≈ 300 (250–400) | ≈ 9.8 | 2.3–2.7 | 5.5 |
| g6.xlarge | L4 (24 GB, 300 GB/s) | 4 / 16 | 0.854 | 0.325 (1b), 0.418 (1a) | > 20% | ≈ 410 | ≈ 7.2 | 2.6–3.3 | 6.2 |
| g6.2xlarge | L4 | 8 / 32 | 1.037 | 0.329 (1b), 0.406 (1a) | 15–20% | ≈ 410 | ≈ 7.2 | 2.6–3.2 | 7.5 |
| **g5.xlarge** | **A10G (24 GB, 600 GB/s)** | 4 / 16 | **1.067** | **0.561 (1b), 0.572 (1c)** | > 20% | **≈ 715** (KF5: ≈ 700) | **≈ 4.3** | **2.6–2.7** | **4.5** |
| g5.2xlarge | A10G | 8 / 32 | 1.285 | 0.610 (1c), 0.650 (1b) | > 20% | ≈ 715 | ≈ 4.3 | 2.9–3.0 | 5.5 |
| g7.2xlarge | RTX PRO 4500 Blackwell (32 GB GDDR7, ≈ 735–800 GB/s *unverified*) | 8 / 32 | 2.673 | 0.684 (1b), 0.689 (1a) | not published | ≈ 850 (750–1,000) *unverified* | ≈ 3.6 | 2.7 | 9.7 |
| g6e.xlarge | L40S (48 GB, 864 GB/s) | 4 / 32 | 1.974 | 0.958 (1a), 1.118 (1b) | > 20% | ≈ 1,100 | ≈ 2.9 | 3.0–3.5 | 5.6 |
| g7e.2xlarge | RTX PRO 6000 Blackwell (96 GB) | 8 / 64 | 4.852 | 2.222 (1a), 2.702 (1c) | not published | ≈ 1,600 *unverified* | ≈ 2.0 | 5.0–6.1 | 9.9 |

At 512² every run takes ≈ 4× as long: g5.xlarge ≈ 16 h, ≈ US$10 Spot and **≈ US$17 on-demand,
above the US$15 per-run limit**. On-demand is within the limit at 512² for none of the types
(g6e.xlarge ≈ US$21, g7.2xlarge ≈ US$37). A 512² run is a Spot-only run: set
`FDT_ONDEMAND_FALLBACK=0` and raise `FDT_TRAIN_MAX_HOURS` (20 on g5, 14 on g6e).

**The three picks:**

| | Profile | Instance | img/s (256²) | h per run | US$ per run Spot / on-demand | Budget fit (US$15 per run, US$60 in total) |
|---|---|---|---|---|---|---|
| **Primary** | `default` | **g5.xlarge Spot** | ≈ 715 | ≈ 4.3 | **≈ 2.6 / 4.5** | ≈ 6 % of the per-run cap. Even on-demand fallback stays at a third of it. US$60 pays for ≈ 20 Spot runs, or a 10-run campaign + a 512² Spot run + prep with room to spare. |
| Cheaper fallback | `cheap` | g6.xlarge Spot (then g4dn.xlarge) | ≈ 410 (T4 ≈ 300) | ≈ 7.2 (T4 ≈ 10) | ≈ 2.6–3.3 / *(no on-demand)* | Lowest price per hour (US$0.22–0.42), but per run it only beats g5 in the cheapest AZ (1b), by cents. Use it when g5 has no Spot capacity, or for long low-priority runs. The T4 run breaks KF5's "≤ 8 h". |
| Faster | `fast` | g6e.xlarge (then g7.2xlarge) | ≈ 1,100 (g7 ≈ 850) | ≈ 2.9 (g7 ≈ 3.6) | ≈ 3.0–3.5 / 5.6 (g7: 2.7 / 9.7) | Fits the per-run cap at 256² in both markets. US$60 pays for ≈ 15 Spot runs. At 512²: Spot only (≈ US$11–13). |

**Why this ranking:**

- **g5.xlarge is the only type that is cheap in both markets.** Spot runs on all types cost
  US$2.3–3.5, so the Spot price does not decide much. When the launcher falls back to on-demand,
  g5.xlarge is the cheapest per run (US$4.5 against US$5.5–9.7), because it is fast enough to
  pay back its higher hourly price.
- **"Cheap per hour" is not "cheap per run".** The T4 (g4dn) costs a third of a g5 per hour but
  needs ≈ 2.3× as long. EfficientNet-B0 is limited by memory bandwidth, and the T4 also throttles
  at 70 W. Long runs are exposed to more Spot interruptions, and every relaunch costs ≈ 15 min
  of boot plus up to 10 min of lost work.
- **xlarge vs 2xlarge.** The trainer reads shards in one background thread (`ShardStream`) and
  does the inverse DCT and the augmentation on the GPU, so it uses one core for data, plus one
  for the training loop. 4 vCPUs are enough even for the L40S (≈ 1,100 img/s ≈ 140 MB/s of
  decompressed int16 coefficients, well within one core's zlib speed). The 2xlarge sizes cost
  20–40% more for no speed gain. They are in the lists only for Spot capacity. g7 has no xlarge
  size.
- **Batch size and AMP stay fixed** (`--batch-size 64 --amp bf16`). A bigger batch on the
  48 GB L40S would raise its throughput a little, but it changes the optimisation (learning rate,
  BN statistics), and runs would no longer be comparable. The data loader has no worker
  setting. If the benchmark shows a fast GPU starved for data (img/s far below the table, GPU
  utilisation low), that is the place to add parallel shard reading.
- **Interruption risk.** Most G types in Stockholm sit in the "> 20%" band (g4dn.xlarge and
  g6.2xlarge 15–20%). With checkpoints every 10 min, an interruption costs ≈ 25 min; the +10% in
  the table covers about two per run. g5 is offered only in 1b and 1c, g6/g6e only in 1a and 1b,
  g4dn in all three: list subnets in all three AZs (`FDT_SUBNET_IDS`).
- **Newer families in Stockholm.** On 2026-12-17 the price list also has g7 (RTX PRO 4500
  Blackwell, from 2xlarge, US$2.67/h), g7e (RTX PRO 6000 Blackwell, from 2xlarge, US$4.85/h),
  g6f (fractions of an L4: too small), gr6 (L4 with more RAM: no gain) and p5.4xlarge (one H100,
  US$7.36/h on-demand). g7.2xlarge Spot is very cheap (−74%), so it is in `fast` as the second
  choice, but its bandwidth and throughput are **not verified**: benchmark it first. g7e and p5
  cost more per run than g6e and are not in any profile. p5 also needs a P-instance quota and is
  excluded by the agent rules.
- **Availability.** Every candidate above is offered in eu-north-1, so no other region is needed.
  The A100 exists there only as p4d.24xlarge (8 GPUs), which is overkill (see below). Trainium
  and Inferentia (trn/inf2) would need a port of the trainer and are not considered.

**Quotas.** All the GPU types above (g4dn, g5, g6, g6e, g7, g7e) count against the two "G and VT"
vCPU quotas: *"All G and VT Spot Instance Requests"* and *"Running On-Demand G and VT instances"*.
xlarge = 4 vCPUs, 2xlarge = 8. The `fast` profile needs **8** because g7 has no xlarge, and so
does running two xlarge benchmarks at once. Request 8 in both (see step 1).

### Confirming the estimate: KF5 benchmark per type

Run the same 600-step benchmark (FILia TESTING.md part K, KF5) on each candidate. It needs the
`v1-256` dataset. Each run takes ≈ 15–20 min of instance time, mostly boot, and costs
≈ US$0.10–0.30 on Spot (≈ US$0.80 for g7.2xlarge on-demand). All five candidates together cost
about US$1–2.

```bash
for t in g5.xlarge g6.xlarge g4dn.xlarge g6e.xlarge g7.2xlarge; do
  FDT_RUN_ID="bench-${t%%.*}" FDT_DATASET=v1-256 FDT_TRAIN_INSTANCE_TYPES="$t" FDT_TRAIN_MAX_HOURS=1 \
  FDT_TRAIN_ARGS="--epochs 1 --max-steps 600 --log-every 100 --no-export" aws/launch_train.sh
done
for r in bench-g5 bench-g6 bench-g4dn bench-g6e bench-g7; do
  aws/results.sh "$r" >/dev/null
  printf '%-11s %s\n' "$r" "$(grep img_per_s "results/$r/train_log.jsonl" | tail -1)"
done
aws/cleanup.sh                     # must report "no fdt instances running"
```

- The launches run one after another. Each `launch_train.sh` waits until its instance has
  finished. `FDT_TRAIN_MAX_HOURS=1` caps a stuck benchmark at one hour.
- `img_per_s` in the last line is the average over the 600 steps since the start of the epoch
  (warm-up included). Take it as the type's throughput.
- Per type: `hours = 400000 × 25 / img_per_s / 3600 + 0.25`; `US$ per run = hours × price per
  hour` (Spot: × 1.1). Prices: `aws ec2 describe-spot-price-history --instance-types <type>
  --product-descriptions Linux/UNIX --start-time $(date -u +%FT%T)`.
- The type with the lowest US$ per run (Spot, and on-demand if you use the fallback) goes first
  in its profile. A changed order is a one-line change in `apply_train_profile` in `aws/common.sh`.
- Expected: A10G ≈ 700 img/s (KF5). If the T4 run fails at once with a CUDA error, the PyPI
  torch build has no kernels for the T4 (sm_75, *unverified*); drop g4dn from `cheap`.

## Trainer options against overfitting (early stop, drop path, binary task)

Status: 2026-12-21. Tested locally on CPU (single process and 2-process gloo DDP); not yet used
on AWS.

Why: run `m6-stem1-e25` (EfficientNet-B0, `--stem-stride 1`, lr 1e-3 cosine, 1 warm-up epoch,
AdamW weight decay 1e-2, dropout 0.2, D4 augmentation) overfitted. Val AUC over epochs 1–8:
0.636, **0.701**, 0.681, 0.673, 0.649, 0.651, 0.606, 0.616, while the train loss fell from ≈ 0.66
to ≈ 0.44. Every epoch after the second was paid for without a better model.

| Flag | Default | Effect |
|---|---|---|
| `--early-stop-patience N` | `0` (off) | Stop when val AUC has not improved by `--early-stop-min-delta` for `N` epochs in a row. `best.pt` (best val AUC) is kept and the normal end runs: test metrics on `best.pt`, ONNX export, `metrics.json`, `DONE.json`, uploads. |
| `--early-stop-min-delta D` | `0.002` | Val AUC gain that counts as an improvement for the patience counter (`best.pt` still follows any gain). |
| `--drop-path P` | `0.0` (off) | Stochastic depth: timm `drop_path_rate`, rising linearly over the blocks up to `P`. |
| `--task binary\|multiclass` | `multiclass` | `binary`: cover vs. any stego (every method is class 1). |
| `--weight-decay`, `--dropout` | `1e-2`, `0.2` | Unchanged; candidates below. |

- **Early stop and Spot.** The patience counter and its reference value are stored in the
  checkpoint (`state.es_best`, `state.es_bad_epochs`), so a Spot relaunch continues the count. If
  the instance dies after the decision but before `DONE.json`, the relaunch does not train
  further; it only runs the end steps. Under DDP rank 0 decides (it has the gathered val
  metrics) and all ranks leave together. With the run above, patience 3 would have stopped after
  epoch 5 (saving 20 of 25 epochs, ≈ 2.5 h on g7e.2xlarge) and shipped the epoch-2 model.
- **Binary task, class balance.** The data has 1 cover : 3 stego. The loss is a **weighted
  cross-entropy** (no resampling, so the sample order and resume logic stay as they are): cover
  weight = n_stego / n_cover of the train split from `dataset.json` (3.0 for v1), stego 1.0, so
  both classes carry the same total weight. Multiclass keeps its weights (cover = number of
  methods, each method 1). The evaluation is unchanged: overall AUC, recall at FPR, P_E, and the
  per-method AUC (each method's samples scored against the covers). The ONNX model has
  `probs` `[N, 2]` (`cover`, `stego`) and `p_stego = 1 - probs[:, 0]`, as the model card's
  `classes` and `outputs` state. A checkpoint refuses to resume with the other `--task`.
- **Recorded settings.** `metrics.json` and `model_card.json` carry `task`, `training`/`settings`
  (task, lr, effective lr, lr scaling, warm-up epochs and steps, weight decay, dropout, drop
  path, label smoothing, class weights, patience, min delta) and `early_stop` (`stopped`, the
  epoch, planned epochs, best AUC). `DONE.json` has `early_stop` and `best_epoch`. Each epoch line
  in `train_log.jsonl` shows the patience counter when early stopping is on.

**Recommended candidates for dataset v2** *(not yet measured)*:

```bash
FDT_TRAIN_ARGS="--epochs 25 --stem-stride 1 --lr 1e-3 --early-stop-patience 3 \
  --drop-path 0.1 --weight-decay 0.05 --dropout 0.3" aws/launch_train.sh
```

Always set `--early-stop-patience 3` on paid runs (the cosine schedule still runs over all
`--epochs`, so a late improvement can still happen within the patience window). Compare
`--task binary` against multiclass on the same dataset before switching: FILia uses only
`p_stego`, so binary is the simpler target, but the per-method classes can act as extra
supervision.

### Diagnostic: BatchNorm and batch siblings (`--eval-only`)

Until 2026-12-21 training batches kept each cover next to its stego versions (same tile); fixed
since, see "Fixed by" below. BatchNorm normalises
with batch statistics in train mode, so a sample can "see" its siblings; in eval mode (running
statistics) that shortcut is gone. `--eval-only` (train/m6_diag.py) checks this on trained
checkpoints without training: it scores one fixed subset per split (whole cover groups, the same
samples in every mode, `--batch-size`, no augmentation) under **a** eval mode / grouped batches,
**b** BN batch statistics / grouped, **c** BN batch statistics / individually shuffled, **d** eval
mode / shuffled (= a). Only the BN layers switch; dropout and drop path stay off, weights and
running statistics do not change. Output: `diag-bn.json` and `diag-bn.md` (AUC overall and per
method, class-weighted loss, accuracy).

```bash
B=s3://$FDT_BUCKET/filia-detect/runs/m6-v2-stem1-r1
FDT_RUN_ID=diag-bn-v2 FDT_DATASET=v2-256 FDT_SKIP_BENCH=1 FDT_TRAIN_MAX_HOURS=1 \
  FDT_EXTEND_CAP_HOURS=0 FDT_TRAIN_INSTANCE_TYPES=g7.4xlarge \
  FDT_TRAIN_ARGS="--eval-only --eval-ckpt $B/best.pt,$B/ckpt/last.pt --eval-split train,val \
  --eval-samples 20000 --batch-size 64 --eval-out $B/diag" aws/launch_train.sh
```

Reading: b far above a and c on **train**, growing with the epochs → the network relies on its
batch siblings; a high on train but low on val → ordinary overfitting.

**Result 2026-12-21** (run `diag-bn-v2`, g7.4xlarge Spot, 9 min, ≈ US$0.09; checkpoints of
`m6-v2-stem1-r1`; train subset 19,968, val 9,984 samples; results in
`runs/m6-v2-stem1-r1/diag/`). AUC overall (class-weighted loss in brackets):

| ckpt | split | a eval/grouped | b BN-train/grouped | c BN-train/shuffled | d eval/shuffled |
|---|---|---|---|---|---|
| epoch 1 (`best.pt`) | train | 0.640 (1.72) | **0.833** (0.86) | 0.639 (1.25) | 0.640 |
| epoch 1 | val | 0.639 (1.75) | **0.828** (0.87) | 0.643 (1.25) | 0.639 |
| epoch 3 (`last.pt`) | train | 0.581 (4.82) | **0.987** (0.34) | 0.618 (1.64) | 0.581 |
| epoch 3 | val | 0.584 (4.99) | **0.988** (0.33) | 0.624 (1.65) | 0.584 |

**Confirmed: the network learns from its batch siblings through BatchNorm.** Only grouped batches
with batch statistics (b) score high, on unseen val data as well as train, and the gap grows from
epoch 1 to 3 (+0.19 → +0.41); the falling training loss is that shortcut (b's loss 0.34 ≈ the
logged train loss). In eval mode train and val are equally poor (0.58), so it is not ordinary
overfitting. The model compares each tile with its siblings in the batch, which a single image at
scan time cannot provide. Both runs on v1 and v2 (`m6-stem1-e25`, `m6-v2-stem1-r1`) were spoiled
by it; their val curves say nothing about data size or hyperparameters.

**Fixed by** shuffling the training samples individually across several shards
(`--shuffle-shards`, default **8**; 2026-12-21). Each epoch the shards are taken in the seeded
order, 8 at a time (a *shuffle window*, ≈ 16,000 samples on v2-256), and the samples of a window
are permuted as one (`m6_dist.window_order`, seeded by seed, epoch and window). Covers and their
stego versions stay together in the shards (splits, prep unchanged), but in training a batch of 64
holds on average ≈ 0.37 sibling pairs (random: 64·3/2·63/16,383) instead of ≈ 96, and never more
than 2 versions of one cover (`MAX_SIBLINGS`; a random permutation rarely puts 3 together, those
excess samples are swapped into other batches, deterministically). BatchNorm stays.

- Same code in both loaders: `ShardStream` (single GPU; reads the next window in the background
  while emitting the current one, ≈ 2 × 8 shards in memory, ≈ 4–6 GB at 256²) and
  `m6_dist.train_sequence` (multi-GPU / `--cache-dir`). The DDP guarantee holds: the union of the
  rank batches is the single-process batch of the global size (tested for 1–4 ranks and window
  sizes 1, 2, 8); the sibling limit applies to the global batch, so also to every rank's slice.
- Resume: `shards_done` counts the shards of completed windows; a checkpoint inside a window
  restarts that window (at most one window, ≈ 45 s of g7.4xlarge time, is seen twice). Older
  checkpoints with any `shards_done` are rounded down to a window. The multi-GPU path resumes
  exactly by `samples_done` as before.
- Every sample is seen once per epoch (class balance per epoch unchanged); validation and test keep
  their natural order (eval-mode BN, order does not matter).
- Recorded in `metrics.json`/`model_card.json` under `settings.sample_order`; the start-up log
  prints `order=samples shuffled across 8 shards`.
- Tests: `tests/test_m6_sample_order.py` (v2-256 shard layout: siblings per batch ≤ 2 and mean
  close to random, determinism, resume, ShardStream = multi-GPU sequence) and
  `tests/test_m6_multi_gpu.py`.
- Check on a GPU: after the fix, mode b (BN batch statistics, grouped) must score about the same as
  a (eval mode) on a checkpoint trained with the new order; see the result below.

## Long-run options: selection metric, EMA, PreciseBN, guards, payload head

Status: 2026-12-21. Tested locally on CPU (single process and 2-process gloo DDP, ONNX export);
first used on AWS by run `m6-v2-stem1-r3`. All defaults keep the earlier behaviour except the two
guards, which are cheap and always on. Background: the research report "M6 steganalysis training
best practices" (2026-12-21), top-5 item 1: select on a low-false-alarm metric, average the
weights, recompute BatchNorm statistics, and guard against the batch-sibling shortcut.

| Flag | Default | Effect |
|---|---|---|
| `--select-metric auc\|tpr_at_fpr_0.01\|tpr_at_fpr_0.001` | `auc` | Val metric (eval mode, as before) that picks `best.pt` and drives `--early-stop-patience`/`--early-stop-min-delta`. `tpr_at_fpr_X` = recall at false-alarm rate X (`recall_at_fpr_X` in the metrics); needs ≥ 1/X val covers, checked before training (v2-256: 39,951). A resume refuses a different metric. |
| `--ema-decay D` | `0` (off) | Exponential moving average of the weights **and** of the floating-point BN buffers (running mean/var; `num_batches_tracked` copied), updated after every optimiser step, decay `min(D, (1+step)/(10+step))`. Validation, `best.pt`, test and ONNX export use the EMA weights; the raw weights keep training. Stored in `last.pt` (`ema`), so Spot resumes continue it. |
| `--bn-recalib-batches N` | `0` (off) | PreciseBN before the final test/export: reset the BN statistics of the selected weights and recompute them as the plain average (`momentum=None`) over N batches of a fresh, individually shuffled training order (no augmentation, BN layers in train mode, dropout/drop path off, no weight update; DDP: averaged over ranks). Then val is scored again; the new statistics are kept unless val `--select-metric` drops (recorded in `metrics.json` → `bn_recalib`). |
| `--sibling-guard K` | `2` (= `MAX_SIBLINGS`) | Every training batch's sibling statistics come from the sampler (`ShardStream`: per batch in the reader thread; multi-GPU: `m6_dist.batch_siblings` per global batch, vectorised). A batch with more than K versions of one cover stops the run at once (`SIBLING GUARD`, exit code 1, no relaunch). The epoch record logs `siblings`: `max`, `pairs_mean`, `shared_mean`, `batches`. |
| `--bn-gap-samples N`, `--bn-gap-warn G` | `1024`, `0.05` | Per epoch, on a fixed val subset of whole cover groups in grouped order: AUC with BN batch statistics (train mode) minus AUC in eval mode (`train/m6_diag.py` modes b − a, raw training weights). Logged as `bn_gap` (`auc_eval`, `auc_bntrain_grouped`, `gap`); a gap above G prints a warning. A few seconds per epoch on the GPU; 0 = off. |
| `--payload-head` | off | Second output on the same pooled features: estimated payload in bpnzAC (see below). |
| `--payload-loss-weight W` | `0.2` | Weight of the payload loss next to the classification loss. |
| `--payload-bins E1,E2` | `0.15,0.3` | bpnzAC edges of the bins small / medium / large used in the reports and the model card. |

**EMA, not SWA.** Both average weights and both need correct BN statistics afterwards. SWA
(stochastic weight averaging) averages checkpoints from a constant or cyclic learning-rate tail
added after the main schedule, and its result exists only at the end. That fits neither our
cosine schedule nor early stopping and per-epoch checkpoint selection, and it would add epochs. An
EMA runs alongside the normal schedule, is available at every validation, and its checkpoint can
be selected and early-stopped like any other; it costs one parameter copy on the GPU and one
`_foreach_lerp_` per step. BN buffers: the EMA averages the running statistics too (as timm's
`ModelEmaV3`), which is a reasonable approximation during training; `--bn-recalib-batches`
replaces them with exact population statistics of the final weights before test and export
(PreciseBN, Wu & Johnson 2021). Decay 0.999 averages over ≈ 1,000 steps (≈ 4 % of a v2-256 epoch
at batch 64), so it smooths step noise without lagging the cosine schedule.

**Payload head.** The shards have always carried each sample's payload (`payload`, float32,
bpnzAC, 0 for covers; v2-256: J-UNIWARD and UERD 0.10–0.50, nsF5 0.05–0.30), so no dataset rebuild
is needed. With `--payload-head` the network is `PayloadNet` (state-dict keys `net.*` for the
timm model, `payload_head.*` for a zero-initialised linear layer on the pooled 1280-d features
after dropout). It predicts payload/0.1 with a Huber loss (β = 1) on every sample (covers have
target 0); total loss = cross-entropy + W × payload loss. The payload output is used for nothing
else (not for selection or `p_stego`). Val/test metrics get a `payload` block: MAE overall, on
covers (and the mean estimate on covers), on stego, per method and per true-payload bin;
Spearman rank correlation of estimate and truth on stego, overall and per method (does it rank
payload size?); share of stego samples estimated in the right bin and the bin confusion matrix.
The ONNX model gets a third output `payload_bpnzac` `[N]` (≥ 0); the model card's `payload`
section gives the bins, their quality on val/test and the note that estimates are unreliable at
small payloads and should be shown as bins, not numbers. A checkpoint refuses to resume with a
different `--payload-head` setting. `train/m6_diag.py` and `export/onnx_export.py --ckpt` read
both kinds of checkpoint.

Run `m6-v2-stem1-r3` (25 epochs, dataset v2-256, g7.4xlarge Spot; owner's per-run cap US$20, up
to US$50 only while the val AUC trend can reach ≥ 0.90; project total US$100):

```bash
FDT_RUN_ID=m6-v2-stem1-r3 FDT_DATASET=v2-256 FDT_TRAIN_INSTANCE_TYPES=g7.4xlarge \
  FDT_TRAIN_MAX_HOURS=30 FDT_EXTEND_CAP_HOURS=4 \
  FDT_TRAIN_ARGS="--epochs 25 --batch-size 64 --amp bf16 --ckpt-minutes 10 --log-every 200 \
  --stem-stride 1 --drop-path 0.1 --shuffle-shards 8 --early-stop-patience 4 \
  --select-metric tpr_at_fpr_0.001 --ema-decay 0.999 --bn-recalib-batches 200 \
  --payload-head --payload-loss-weight 0.2" aws/launch_train.sh
```

Tests: `tests/test_m6_long_run.py` (selection metric and its val-cover check, EMA of weights and
BN buffers, PreciseBN = average of the batch statistics, sibling statistics = counting on the real
order for both loaders, the guard stopping a run, the BN gap check leaving the model unchanged,
payload head/loss/metrics, end to end with resume and ONNX `payload_bpnzac`, and 2-process DDP).

## Multi-GPU training (p5en.48xlarge)

Status: 2026-12-18. Code tested locally (CPU, gloo, 2 processes); **not yet run on a
p5en.48xlarge**. Throughput figures for the H200 below are estimates until that test has run.

### Measured single-GPU throughput (2026-12-18, eu-north-1, dataset v1-256)

EfficientNet-B0, batch 64, bf16, `--stem-stride 1` unless marked; `img_per_s` from
`train_log.jsonl`.

| Instance | GPU | img/s `--stem-stride 1` | img/s `--stem-stride 2` | On-demand US$/h | Spot US$/h (lowest AZ, 2026-12-18) |
|---|---|---|---|---|---|
| g5.xlarge | A10G | 222 | ≈ 785 | 1.067 | 0.561 |
| g6e.xlarge | L40S | 327 | – | 1.974 | 0.958 |
| g7.2xlarge | RTX PRO 4500 Blackwell | 349 | – | 2.673 | 0.684 |
| g7e.2xlarge | RTX PRO 6000 Blackwell | 721 | – | 4.852 | 2.222 |
| g7.4xlarge, g7e.8xlarge, p5.4xlarge | (not benchmarked; p5.4xlarge had no Spot capacity in any AZ) | – | – | 3.227 / 7.600 / 7.362 | 0.603 / 0.760 / 3.584 |
| **p5en.48xlarge** | **8× H200 141 GB** | ≈ 8,000–10,000 total *(estimate)* | – | 67.727 | 13.728 (1a), 17.980 (1c) |

Best result so far: `--stem-stride 1 --lr 1e-3` (lr 3e-4 was worse), val AUC 0.672 after
2.5 epochs. A 25-epoch `stem1` run is 8.0M training samples: ≈ 3.1 h on g7e.2xlarge, ≈ 6.5–7 h
on g6e/g7, ≈ 10 h on g5 (plus validation and boot). Hence the 8-GPU path.

### How it works

- `train/run_train.sh` counts the GPUs (`nvidia-smi -L`). One GPU: the trainer runs exactly as
  before. More than one: `python -I -m torch.distributed.run --standalone --nproc_per_node=<GPUs>
  -m train.m6_jpeg_stego --cache-dir <NVMe>/unpacked/<dataset> ...` (DDP over NCCL, one process
  per GPU). `FDT_NPROC=1` forces the single-process path on a multi-GPU box.
- **Data.** Each sample is 128 KiB of int16 coefficients; 8 GPUs need ≈ 1.2 GB/s. zlib inflates
  only ≈ 1,600 samples/s per core (measured locally), so the ranks first unpack the 197 shards
  in parallel (each rank a share, CPUs ÷ 8 processes each) into uncompressed `.npy` files on the
  instance-store NVMe (≈ 52 GB for v1-256, once per instance, about a minute) and then
  memory-map them. The page cache keeps one copy for all ranks (2 TB RAM). A memory-mapped
  gather runs at ≈ 11,000 samples/s per thread; each rank uses `--loader-threads 3` threads that
  write into pinned memory, so the copy to the GPU is asynchronous.
- **Order.** The single-process sample order (shuffled shards; the samples of every 8 shards,
  `--shuffle-shards`, shuffled individually, see
  [Diagnostic: BatchNorm and batch siblings](#diagnostic-batchnorm-and-batch-siblings---eval-only))
  is cut into global batches of `batch-size × GPUs`; rank r trains on slice r. Every rank does the
  same number of steps; the union of the rank batches is the single-process batch of the global
  size (tested).
- **Batch and LR.** `--batch-size` is per GPU; the log prints `global_batch`. `--lr-scale linear`
  multiplies `--lr` by `global batch / --lr-base-batch` (default 64); `none` (the default) keeps
  `--lr` as given. Warm-up stays `--warmup-epochs` (1 epoch = 625 steps at global batch 512).
  BatchNorm statistics stay per GPU (64 samples, as on one GPU).
- **Rank 0** writes `train_log.jsonl` (now with `data_wait`, the share of time the loop waited
  for data, `data_wait_max` over all ranks, and `world_size`), checkpoints, uploads, computes the
  metrics and exports ONNX. Validation and test run on all ranks; the predictions are gathered
  in the original order, so `metrics.json` is computed exactly as on one GPU (tested against the
  single-process code with the same weights).
- **Stop and resume.** All ranks watch the stop file (Spot notice, `aws/control.sh stop`) and
  agree every `--sync-every` (10) steps, then rank 0 checkpoints and every rank exits; the trainer
  writes `INTERRUPTED`, so `run_train.sh` reports exit code 3 as before (torchrun itself says 1).
  Checkpoints hold the plain model (no `module.` prefix) and the global batch; a run resumes
  with any number of GPUs. With another global batch the step counter is rescaled, so the LR
  schedule continues at the same fraction of the run.
- **Heartbeat.** `fdt-agent` reports every GPU (index, utilisation, memory, temperature, power),
  a summary (`gpu_summary`: average/min utilisation, memory, power) and the world size;
  `aws/status.sh` prints a summary line and one line per GPU.

### Running it

```bash
FDT_DRY_RUN=1 FDT_PROFILE=multi aws/launch_train.sh   # resolved choice, worst case; no AWS call
FDT_PROFILE=multi FDT_RUN_ID=m6-stem1-8gpu FDT_DATASET=v1-256 \
FDT_TRAIN_ARGS="--epochs 25 --stem-stride 1 --batch-size 64 --lr 1e-3 --lr-scale linear --amp bf16 --ckpt-minutes 5" \
  nohup aws/launch_train.sh > /tmp/fdt-8gpu.log 2>&1 &
aws/status.sh m6-stem1-8gpu          # every 2 min: all 8 GPUs busy? data_wait small?
```

- **Recommended for 8 GPUs:** per-GPU batch 64 → global 512, `--lr-scale linear` (lr 1e-3 ×
  512/64 = 8e-3) with the existing 1-epoch warm-up. This is the usual rule, but 8e-3 is high for
  AdamW and is **not yet validated** against the single-GPU val AUC. If val AUC after 3 epochs lags
  the single-GPU run (0.672 after 2.5 epochs), use `--lr-scale none --lr 3e-3` (≈ square-root
  scaling). For a result directly comparable with single-GPU runs, `--lr-scale none` keeps
  lr 1e-3 at 8× fewer steps.
- `multi` is Spot only: `launch_train.sh` refuses `FDT_TRAIN_MARKET=on-demand` and
  `FDT_ONDEMAND_FALLBACK=1` for p5en.48xlarge (on-demand US$67.73/h). Hard stop 2 h, extension
  cap 1 h.
- The cost line printed before launch shows the strict worst case at the on-demand price
  (US$135 for 2 h) and the Spot hint (≈ US$27 for 2 h at US$13.73/h). A normal run ends long
  before the hard stop.
- Spot capacity for P types in Stockholm was scarce on 2026-12-18 (p5.4xlarge: none in any AZ).
  List subnets in all three AZs (`FDT_SUBNET_IDS`) and give up after three attempts rather than
  falling back to on-demand.

**Estimate for a 25-epoch `stem1` run** *(estimate, to be replaced by the first measurement)*:
8.0M training samples at ≈ 8,000–10,000 img/s ≈ 13–17 min, validation ≈ 1 min, boot +
`uv sync` + dataset sync + unpack ≈ 10–12 min: **≈ 0.4–0.5 h, ≈ US$5.5–7 on Spot in 1a**
(US$7–9 in 1c). The same run on one g7e.2xlarge (721 img/s) takes ≈ 3.3 h and ≈ US$7.5 on Spot:
the 8-GPU box costs about the same per run and is ≈ 7× faster.

### Quotas and permissions (owner)

- p5en.48xlarge uses **192 vCPUs** of "Running On-Demand P instances" (192 granted) and of
  "All P Spot Instance Requests" (384 granted): one instance at a time.
- The operator's IAM policy must list `p5en.48xlarge` among the allowed `ec2:InstanceType`
  values of its `ec2:RunInstances` statement. If a launch fails with `UnauthorizedOperation`, add
  it, e.g.

  ```json
  {"Effect": "Allow", "Action": "ec2:RunInstances",
   "Resource": "arn:aws:ec2:eu-north-1:<account-id>:instance/*",
   "Condition": {"StringEquals": {"ec2:InstanceType": ["p5en.48xlarge"]}}}
  ```

  (or add `"p5en.48xlarge"` to the existing list of instance types in that statement).

### First AWS test (not run yet, pending the owner's go)

Budget at most US$8: one Spot p5en.48xlarge, 1 epoch at `--stem-stride 1`, to measure total and
per-GPU img/s, GPU utilisation and `data_wait`:

```bash
FDT_PROFILE=multi FDT_RUN_ID=mgpu-test-1 FDT_DATASET=v1-256 \
FDT_TRAIN_MAX_HOURS=1 FDT_EXTEND_CAP_HOURS=0 FDT_ONDEMAND_FALLBACK=0 FDT_MAX_RELAUNCHES=2 \
FDT_TRAIN_ARGS="--epochs 1 --max-steps 1500 --stem-stride 1 --batch-size 64 --lr-scale linear --log-every 50 --ckpt-minutes 5" \
  nohup aws/launch_train.sh > /tmp/fdt-mgpu-test-1.log 2>&1 &
```

Watch it every 2 minutes (`aws/status.sh mgpu-test-1`); if GPUs idle, the heartbeat goes stale
or nothing progresses for 10 min: `aws/control.sh mgpu-test-1 stop`, then
`aws/cleanup.sh --terminate`. `FDT_MAX_RELAUNCHES=2` allows three launch attempts 5 min apart.
Expected ≈ 20–25 min of instance time (one epoch is 625 steps at
global batch 512, so `--max-steps 1500` does not bind) ≈ US$5–6 at US$13.73/h. Without Spot
capacity after 3 attempts (15 min): give up, no on-demand.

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
| + prep: c7a.16xlarge, well under 1 h for 100k covers (stego ≈ 5 min at 256²; download, tiles, shards, upload dominate) | + $0.5–1 | + $2–4 |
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
- **Fallback order** in `FDT_TRAIN_INSTANCE_TYPES`: `g5.xlarge g6.xlarge` (owner, 18 Dec 2026:
  the 2xlarge types left out, so that the worst case of one run, 12 h on-demand on g5.xlarge,
  US$12.80, stays under the US$15 per-run budget; the text below explains the earlier order).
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
| Prep, the same covers at 512² | stego ≈ 1.3 CPU-s per cover → 100k covers ≈ 36 CPU-h ≈ 35 min on 64 cores (before the 2026-12-21 heap fix; see [Prep throughput](#prep-throughput-stego)) |
| Shard size | ≈ 28 KB/sample at 256², ≈ 100 KB/sample at 512² (compressed int16 DCT) |
| Trainer, CPU, 1 epoch, synthetic + real shards | runs end to end, checkpoint/stop/resume, ONNX export; onnxruntime vs PyTorch max abs diff 6e-8 |
| M1 / M3 CPU demos | 33 s / 4 s on 4 vCPU |

## Sources (all accessed 2026-12-17, unless marked 2026-12-18)

**Added 2026-12-18 for "Choosing the instance type":**

- On-demand, eu-north-1, all types: AWS price list behind the EC2 pricing page,
  `b0.p.awsstatic.com/pricing/2.0/meteredUnitMaps/ec2/USD/current/ec2-ondemand-without-sec-sel/EU%20(Stockholm)/Linux/index.json`,
  publication date 2026-12-17T23:15:44Z.
- Spot per AZ, eu-north-1: DoiT `www.doit.com/compute/spot/eu-north-1/<type>` for g4dn.xlarge,
  g4dn.2xlarge, g5.xlarge, g6.xlarge, g6e.xlarge, g7.2xlarge, g7e.2xlarge (read 2026-12-18,
  undated pages). g5.2xlarge, g6.2xlarge and c7a.16xlarge are from the 2026-12-17 reading.
  AWS's `website.spot.ec2.aws.a2z.com/spot.js` was reachable but is stale (Last-Modified 2024),
  so it was not used.
- Interruption bands: AWS Spot Advisor data, `spot-bid-advisor.s3.amazonaws.com/spot-advisor-data.json`
  (HTTP Last-Modified 2026-03-20, so possibly old; it matches the DoiT bands). It has no entry for g7/g7e.
- G7: AWS "Amazon EC2 G7 instances" page and launch blog (GA June 2026): RTX PRO 4500 Blackwell
  Server Edition, 32 GB per GPU, "2.45× the memory bandwidth of G6" (another AWS note says
  2.67×). The absolute bandwidth (≈ 735–800 GB/s) is derived from that and is **unverified**.
  Vantage `instances.vantage.sh/aws/ec2/g7.2xlarge`: 8 vCPU / 32 GiB, smallest size is 2xlarge.
- T4, RTX PRO 6000 and H100 throughput and T4 support in the CUDA 13 PyPI torch build: the
  author's **estimates**, not measured.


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
- **CUDA driver.** `torch==2.16.0` from PyPI ships CUDA 13.2 libraries and needs an NVIDIA driver
  ≥ 580. The DLAMI of 2026-11 should have it. The trainer exits at once if CUDA is unavailable,
  and the box powers off. If it fails, pin an older torch or use the DLAMI's `/opt/pytorch` venv.
- **Pretrained weights** come from the Hugging Face Hub via timm at run time (outbound HTTPS
  needed). If that fails, pre-stage them into S3.
- **The box does not run FILia.** M1/M3 run on demo data or on JSONL you supply (written locally
  by `features/filia_features.py` with `filia dev features`).
- **Cover diversity.** Open Images is rescaled Flickr JPEG. Add own phone photos (licence `OWN`,
  `file://` URLs in a manifest) so the model does not learn "Flickr vs. not". Add more stego
  tools (steghide, F5, OutGuess) later as extra classes.
- **Spot interruptions:** the interruption band is above 20% for most G types in Stockholm and
  us-east-1. Checkpointing limits the loss,
  but the watcher must keep running on your laptop to relaunch.
