# FILia-detect-train: training plan

Status: draft, revised 2026-12-17. Owner: Matthias.

## Decisions (17 Dec 2026)

- Reuse existing open-source offline projects instead of duplicating them; FILia builds only
  the glue, explanations, rules and models.
- No size limit: features come from a structure-guided walk through the whole file; only time
  and memory are guarded.
- Compressed formats are in scope: unpacked streams are inspected again, entropy-coded image and
  video data is checked at bitstream level, with a dedicated model (M7) and, as a last resort,
  the sandbox (FILia stage 5), whose observations are features too.
- The tree model is the core of the ML work.
- Offline only, open source only, models optional.
- Audio is deferred: M5's audio part and audio training data wait until FILia supports audio.
- Scope is malicious media files. PDF is included, focused on active content (JavaScript,
  launch and submit actions, embedded files), which a normal PDF never has. Office and other
  document formats are out of scope.
- ClamAV is a possible optional engine for the future, not part of this plan.
- Containers (archives, compressed files) always get their own warning for separate
  investigation; the media inside is still checked. For training, the container warning is a
  rule, not a model target.

## Goal

Train small, reliable models that run **offline on a CPU** inside FILia and flag suspicious
**file names** and **media content** (photos, videos, audio), **including attack vectors that
did not exist when the model was trained**. The deterministic rules in FILia stay the primary
detector and always give the explanation. The models add:

1. tolerance for variants of known tricks that no rule matches exactly, and
2. a low-severity finding "unusual, not explained by a rule" for possibly new tricks.

## Hard requirements (Matthias, 2026-12-17)

1. **Offline, always.** FILia never opens a network connection to scan, score or explain: no
   cloud APIs, no telemetry, no downloading of rules, models or weights at runtime. Models are
   either compiled in (pinned SHA-256) or separate files the user places on disk. Network access
   happens only here, at training time (data collection, AWS), never in FILia.
2. **Everything works without the models.** The deterministic rules are the complete product.
   Every model in this plan (M1–M6) is an **optional add-on** behind a switch or cargo feature,
   and a scan without any model gives full rule coverage, explanations and exit codes.
3. **An add-on ships only if it proves a benefit.** Each one is evaluated against the rules alone
   (release gates below and [`CPU-INFERENCE-TEST-PLAN.md`](CPU-INFERENCE-TEST-PLAN.md)): it must
   find things the rules miss, at an acceptable false-alarm rate and CPU cost. If it doesn't,
   it is not shipped.
4. **A local LLM is optional too, and still to be evaluated.** It may become an opt-in extra
   (for example a "second opinion" or explanation for a short list of flagged files, with a
   model file the user supplies and runs locally). It must stay offline, off by default, and
   nothing may depend on it. Whether it is worth having is decided by an evaluation (see
   "Optional: local LLM" below), not assumed.
5. **We never redistribute third-party models or datasets.** Anything we did not create
   ourselves (pretrained weights, LLMs, other projects' detectors, datasets) is fetched by the
   **user**, with a bundle command they run themselves, from the original source and under the
   original licence. See "Third-party models: the user's bundle command" below.

Scope decision (Matthias, 2026-12-17): **we train on any information we can get**. The models are
not sold and the data is not monetised; the aim is a good, reliable model.

## What "reliable" means (release gates)

A model is released only if all of these hold on held-out data:

| Gate | Target |
|---|---|
| False alarms on real libraries (camera photos, phone videos, music, documents, source trees) | ≤ 10 per 100,000 files |
| Recall on known families (in-distribution) | ≥ 99% at that false-alarm rate |
| Recall on **left-out families** (leave-one-family-out) | ≥ 60% for names, ≥ 70% for structure |
| Recall on **time-split** test (trained on attacks published before 2024, tested on 2024–2026) | reported and tracked; target ≥ 50% |
| CPU cost inside FILia | ≤ 1 s extra per 100,000 names; ≤ 5% scan time for structure models |
| Determinism | same score on Linux, macOS and Windows (test vectors) |

The left-out and time-split numbers are the honest measure of "recognises new attack vectors".
The first experiments (research/filename-tricks/5-local-model.md) showed the main risk: a
character n-gram model caught 99.97% of known families but only 18% of a family it had never seen.
Most of this plan is about closing that gap.

## Model line-up

| ID | Input | Model | Size | Where it runs | Phase |
|---|---|---|---|---|---|
| M1 names | file name and path | character n-gram logistic regression + hand-made features (entropy, script mix, metacharacter counts, parser facts from brush-parser) → small gradient-boosted trees | < 1 MB | every file | 1 |
| M2 folder anomaly | a name vs its siblings | per-folder statistics (no training data needed) | none | every folder | 1 |
| M3 structure | `filia features` (schema 2): every signal of the checks as a count, sizes and trailing data, metadata/trailing/content regions (size, entropy, printable share), entropy profile through the whole file, format markers in the raw bytes (PDF objects/streams/actions, image/archive/executable/script signatures, first offset, distance from the end), name facts, and the files inside summed up (`inner.*`) | LightGBM trees, run in safe Rust (~150 lines) | 100–150 KB | every media file, PDF and archive | 2 |
| M4 metadata text | EXIF/XMP/IPTC/ID3/MP4 text fields | same n-gram model family as M1, trained on metadata | < 1 MB | media files with text metadata | 2 |
| M5 LSB stego | decoded PNG/BMP/TIFF pixels (audio later) | chi-square, RS and sample-pair statistics + trees | < 200 KB | opt-in (`--deep`) or flagged files | 3 |
| M6 JPEG stego | DCT coefficients | EfficientNet-B0 or smaller CNN, ONNX → tract | 4–16 MB, separate file | opt-in only, files the user picks | 4 |
| M7 compressed segments | per segment of entropy-coded or compressed data (JPEG scans, PNG IDAT, H.264/HEVC NAL units, deflate streams in ZIP/PDF): byte histogram, entropy windows, marker and table statistics, decode errors | trees first; a byte-level CNN only if trees can't separate the cases | < 1 MB (trees) | every compressed segment FILia walks | 2 |
| M8 sandbox verdicts | what real decoders did in FILia's sandbox: crashes, sanitizer reports, blocked execve/network/writes, time and memory | trees on observation features (combined with M3/M7) | < 200 KB | files run in the sandbox (opt-in, Linux) | 3 |

Not planned: AI-generated media detection (best detectors reach ~75% and drop to 18–30% on new
generators), unsupervised Isolation Forest on structure (2% recall at 1% false alarms in tests),
LLMs as the *primary* detector (1–5 names per second on CPU); an optional local LLM add-on is
evaluated separately, see below.

## Data

Because we train on everything we can get, the training set uses every source below. Licence
notes still matter for **how the weights are published** (see "Open decisions").

### Clean data (negatives)

| Source | Gives | Notes |
|---|---|---|
| Open Images v7 | millions of real photos with EXIF | main photo source |
| VISION (UNIFI) | 35k images and videos from 35 phones, WhatsApp/YouTube re-encodes | best real phone data; Motion Photos, HDR, Live Photos |
| ALASKA2, BOSSbase, BOWS2, IStego100K | stego benchmark covers | NC / no licence: training allowed under our scope decision |
| Wikimedia Commons | photos, PNG, SVG, audio, video | |
| Free Music Archive, LibriSpeech, Common Voice | MP3/ID3, FLAC, speech | deferred with audio support |
| Debian `Contents-*` files, distro package lists, GitHub tree listings, Common Crawl URL paths | hundreds of millions of real file names and paths | negatives for M1 |
| Fuzzing seed corpora and format test suites (libwebp, libjpeg-turbo, libpng, FFmpeg FATE samples, OSS-Fuzz) | strange but harmless files | "weird but benign" negatives, so the model does not equate oddness with malice |
| PDF and archive corpora (Common Crawl PDFs, GovDocs1 PDFs, archives of media files) | clean PDFs without active content, archives | negatives for PDF and container checks |
| Our own libraries (opt-in donors) | real-world names and structure features only, never content | feature vectors only, see "Privacy" |

### Attack data (positives)

| Source | Gives |
|---|---|
| The research catalogues in `research/` | ~300 mechanisms with examples and CVEs |
| Big List of Naughty Strings, SecLists, PayloadsAllTheThings, fuzzdb | attack strings for names and metadata |
| GTFOBins, LOLBAS, LOOBins | argument gadgets for option injection |
| Sigma rules, signature-base filename IOCs, MISP ransomware galaxy, Splunk lookups | real-world malicious names and ransomware notes |
| CVE proof-of-concept files (libwebp CVE-2023-4863, FORCEDENTRY, Stagefright, DNG CVEs, ExifTool, ImageTragick), Exploit-DB, GitHub PoC repos | real exploit structures |
| OSS-Fuzz and ClusterFuzz crash reproducers of image, video and document decoders | files that crash real decoders: positives for M7 and M8 |
| corkami/pocs, Mitra, truepolyglot, PolyConv numbers | polyglots |
| MalwareBazaar, VirusShare, VirusTotal Academic | real droppers and appended payloads |
| StegoAppDB, ALASKA2 stego, IStego100K stego | real and benchmark steganography |

### Generated data (labels for free)

A generator in this repo (`gen/`) produces positives with **many templates per family and every
parameter randomised**, because a model trained on one generator learns the generator, not the
concept:

- names: grammar-based generator over the catalogue (shell, cmd, PowerShell, option gadgets,
  Unicode tricks, extension tricks, WorstFit, prompt injection, secrets), with obfuscation layers
  (case, quoting, `${IFS}`, `$'\x..'`, base64, homoglyphs, invisible characters, mixed separators);
- media: payload appending after every end marker and inside every free-form box/chunk (also after
  benign Motion Photo trailers), metadata injection with exiftool and mutagen, polyglots with Mitra,
  size-field lies and mutations, stego with conseal (J-UNIWARD, UERD, nsF5, HILL, MiPOD), Aletheia,
  steghide, OpenStego, stegano (audio embedding deferred);
- compressed data: payloads placed inside deflate streams, JPEG scans and H.264 NAL units,
  corrupted Huffman and quantisation tables, mutated parameter sets (fuzzer-style mutation of
  clean files), so M7 learns "broken or carrying something" at bitstream level.

### M3: the deciding experiment

`train/m3_structure.py` measures whether the tree model beats the rules: **leave-one-family-out
recall at FPR 1e-4, minus the rules-only baseline**, on a CPU.

- Input: a corpus index (`{"path", "sha256", "label", "family", "group", "source", "license"}`
  per file, `path` relative to the index); features come from `filia features --no-config` through
  `features/filia_features.py`, with FILia's version and a hash of the column names per row.
  One row per file: FILia's line of the file itself, which sums up the files inside it.
- Splits are grouped, never random: each bad family is left out in turn; clean files are split
  into K folds by `group` (files from one source batch stay on one side), every clean file is
  scored by a model that did not see its group, and the threshold comes from those clean scores.
- Rules-only baseline on the same files: found when FILia reports any finding at medium or above
  on the file or on a file inside it. Reported: model recall, rules recall, uplift, files only
  the model finds, and recall with both running inside the same false-alarm budget.
- FPR 1e-4 needs at least 10,000 clean files (1e-3: 1,000); with fewer the report says so and
  gives no recall at that rate.
- The model does not see the rules' result by default (`--rule-features` adds it), so its own
  contribution is measured.

**First result (small scale, not a decision).** Shared corpus of docs/EVALUATION.md, 5,916 files
(384 bad in 25 families, 5,532 clean), FILia 0.2.0 at 96d1c96 (config-file CLI), release build:
leave-one-family-out model recall at FPR 1e-3 **2.3%** vs rules alone 60.4%, 0 files only the
model finds; known families (grouped 5-fold) 15.9%, AUC 0.88. FPR 1e-4 is not measurable with
5,532 clean files (needs ≥ 10,000). The rules alone are at 3.4% FPR on this clean set. The full
run (100k clean, 1e-4) is K6 in docs/EVALUATION.md §8; details in §5 there.

## Recognising new attack vectors

1. **Leave-one-family-out training and tests** for every family, so we optimise for generalisation,
   not memorisation.
2. **Time-split tests**: train on attacks published up to a cut-off date, test on everything later.
   Re-run on every release.
3. **Concept features over strings**: features describe *what happens* (a parser found a command
   substitution, a trailer holds an executable header, a field holds high-entropy text, a name
   renders differently from its bytes) rather than exact substrings. New tricks often reuse these
   concepts.
4. **Two-sided models**: a supervised "looks like an attack" score plus a one-class "unlike normal
   data for this format" score; a finding needs either a high attack score or a very unusual
   normal score with at least one concept feature set.
5. **Hard negatives**: fuzzing corpora and odd-but-benign real files, to keep "unusual" from
   meaning "bad".
6. **Adversarial rounds**: after each training run, a red-team script mutates missed positives and
   false negatives into new training data (coverage-guided, like a fuzzer).
7. **Feed of new attacks**: a scheduled job collects new CVE PoCs, Sigma rules and IOC lists, runs
   the current model on them, and records the recall before retraining. New misses become rules
   in FILia first, then training data.

## Pipeline

```
gen/ + data manifests ──► filia features --no-config (the SAME Rust code FILia ships)
                                   │
                                   ▼
                     features.parquet (versioned, hashed)
                                   │
        Python 3.13 + uv: scikit-learn, LightGBM, PyTorch (M6 only)
                                   │
           ┌───────────────────────┼─────────────────────────┐
           ▼                       ▼                         ▼
 trees → FILIAML binary   n-gram LR → FILIAML binary    CNN → ONNX → tract
 (include_bytes! in FILia)                              (separate model file)
```

- **No train/serve skew:** features are computed by FILia's own Rust extractor, exposed as a hidden
  `filia features` subcommand (run with `--no-config` and `--set` keys, so a stray `filia.toml`
  cannot change the features). Python never reimplements a feature.
- **Data is not stored in git.** The repo holds manifests (URL, SHA-256, licence, label) and
  download scripts. Raw data lives on a local disk or bucket.
- **Malware handling:** samples stay in password-protected archives, are processed only by the
  parser (never executed), and are never committed or shipped.
- **Reproducible:** fixed seeds, pinned versions, every model file has a model card
  (data, metrics, gates passed) and a SHA-256 that FILia pins.

### Compute

| Phase | Hardware | Time | Cost |
|---|---|---|---|
| M1–M4 training | laptop CPU | minutes per run; feature extraction a few hours per million files | none |
| Stego embedding for M6 | rented 32–64 vCPU box | 2–4 h | ~US$5–20 |
| M6 training | rented A100 / L40S | 4–6 GPU-h per run | ~US$15–40 per run, US$50–150 with tuning |
| Storage | 0.5–1 TB | | own disk |

Update 2026-12-17: the AWS set-up in `docs/AWS-TRAINING.md` splits the work into a CPU prep stage
(c7a.16xlarge Spot or a laptop: download, tiles, conseal stego, int16 DCT shards to S3) and a
pure-learning GPU stage in **eu-north-1 (Stockholm)**. The recommended GPU is a **g5.xlarge
(A10G) Spot**, with checkpoints to S3 and auto-resume. Estimates:
- about 4 GPU-h and US$2.5 per 256² run, about 16 GPU-h and US$10 per 512² run;
- about US$25–40 for a full tuning campaign on Spot (US$44–70 on-demand).

M1–M5 need no GPU. They run on a laptop CPU, or on the GPU instance after M6
(`FDT_EXTRA_MODELS`). All models must run efficiently on a normal CPU inside FILia; the test plan
for speed optimisations and their effect on detection quality is
[`CPU-INFERENCE-TEST-PLAN.md`](CPU-INFERENCE-TEST-PLAN.md).

## Third-party models: the user's bundle command

**Why.** Bundling another project's model inside FILia or a release download makes us a
redistributor: we would have to comply with (and may be barred by) its licence, e.g. NC/ND terms,
Llama/Gemma community licences, gated models, attribution and notice duties. If the user fetches
the model themselves from the original source, they accept its licence directly, and we only
ship a pointer (URL + SHA-256). The same command also solves offline use: the scanning machine
never needs internet access.

**What we ship vs. what the user fetches:**

| Item | Who provides it | How |
|---|---|---|
| FILia rules | us | compiled in |
| Our own models trained only on permissive + generated data (default builds of M1–M6) | us | compiled in or a release file, pinned SHA-256 |
| Third-party models: local LLM (e.g. Qwen/Granite GGUF), Magika, pretrained backbones, other projects' detectors | **user** | bundle command |
| Third-party YARA rule sets (`role = "yara-rules"`, same manifest fields) | **user** | bundle command |
| "Full builds" trained on NC/ND/no-licence data (ALASKA2, BOSSbase, …) | **user** | they run this repo's prep + train scripts themselves on data they download; we publish scripts and manifests, never those weights |
| Training datasets | **user** (or us, for our own training) | `prep/fetch.py` downloads from the original URLs per manifest; data is never committed or re-hosted |

**Flow (two machines, the scanner stays offline):**

```
online machine                                   offline scanning machine
filia models bundle [--only llm,magika] --out filia-models.tar
  1. reads the model manifest pinned in FILia     filia models install filia-models.tar
  2. shows each licence + URL, asks to accept       verifies every SHA-256 against the
     (or --accept-licences <ids> for scripts)       manifest compiled into FILia, unpacks
  3. downloads from the ORIGINAL source only        into the local model directory
  4. verifies SHA-256, writes the tar with
     the manifest, licence texts, acceptance log   filia scan ... (uses models if present,
                                                   full rule coverage if not)
```

- Same machine works too: `filia models bundle --install`.
- **The scanner never downloads anything**; a missing or hash-mismatched model just means that
  optional add-on is off (one Info line in the report), never an error.
- **Model manifest** (`models.toml`, in FILia, pinned into each release; entries reviewed here):

  ```toml
  [[model]]
  id         = "llm-qwen3-1.7b-q4"            # stable id, used by --only and in reports
  role       = "llm-explain"                 # which optional add-on uses it
  url        = "https://huggingface.co/<org>/<repo>/resolve/<commit>/<file>.gguf"  # original source, pinned revision
  sha256     = "…"
  bytes      = 1100000000
  licence    = "Apache-2.0"
  licence_url = "https://…/LICENSE"
  gated      = false                         # true: user must sign in at the source first; bundle prints how
  redistributable = true                     # informational; we still never re-host
  notes      = "optional; evaluated in docs/PLAN.md 'Optional: local LLM'"
  ```

- **Our training scripts follow the same rule.** Pretrained backbones (timm/Hugging Face) are
  downloaded by the user's training run, not by us; `aws/` and `prep/` only ever fetch from
  original sources listed in `data/*.toml`.
- Pretrained ImageNet weights used to initialise M6: check the weight licence before shipping a
  default build derived from them; if unclear, train the default build from scratch or let the
  user produce it.
- FILia has `filia models list | bundle | install` (FILia PR 8). The manifest lives in FILia at
  `crates/filia-models/models.toml` and is compiled into the binary; it is empty until entries
  pass review. **This repo owns the licence review**: an entry is added there only after its
  licence, source and SHA-256 are checked here. Test a candidate list first with
  `filia models bundle --manifest FILE`.
- Roles FILia uses: `yara-rules` (.yar or a ZIP of them, run by yara-x), `type-detection`
  (Magika, next), and for our models e.g. `tree-model`.

## Optional: local LLM (to be evaluated)

Status: idea, not committed. Research: `research/filename-tricks/5-local-model.md`.

- **Role:** opt-in "second opinion" and plain-language explanation for the top N findings that
  rules or models already flagged (N ≤ 200), e.g. `filia explain --llm <model.gguf> <path>`.
  Never screens a whole scan (too slow: ≈ 1–5 names per second on 4 cores) and never decides
  severity or exit codes.
- **Offline:** runs locally (llama.cpp or a pure-Rust runtime behind a cargo feature that is off
  by default); the user fetches the model with the bundle command (never bundled by us); no
  network access on the scanning machine. Permissive models only
  (Apache-2.0/MIT, e.g. Qwen or Granite), nothing FILia depends on.
- **Evaluation before any decision**, on the same held-out sets as the other models:
  1. Does it flag true attacks that rules + models missed (recall gain on left-out and
     time-split families)?
  2. Does it reduce false alarms when used as a second opinion (share of benign flagged files
     it correctly clears)?
  3. Are its explanations correct (manual review of ≥ 200 explanations; a confidently wrong
     explanation counts as a failure)?
  4. Is it deterministic enough (same answer across 5 runs and across OSes with fixed seed)?
  5. Cost: seconds per file, RAM, model size.
- **Ship as an optional add-on only if** it improves 1 or 2 measurably and passes 3 and 4.
  Otherwise drop it; FILia loses nothing.

## Privacy

Donated real-world data is limited to **feature vectors and file names that the donor approves**;
no file content leaves a donor's machine. FILia never sends data anywhere; donation is a manual
export (`filia features --export`) the user reviews.

## Repository layout (planned)

```
docs/         PLAN.md, model cards, decision records
research/     the research reports this plan is based on
data/         manifests only (*.toml: url, sha256, licence, label, family)
prep/         CPU stage: fetch + verify, cover tiles, stego (conseal), training shards
aws/          launch scripts for the CPU prep and GPU training instances
gen/          generators for positive samples (names, media, stego)
features/     wrapper over `filia features --no-config`, joined with a corpus index (JSONL)
train/        training scripts per model (m1_names.py, m3_structure.py, …)
eval/         detection matrix on the shared corpus (docs/EVALUATION.md), leave-one-family-out, time-split, false-alarm runs, reports
corpus/       evaluation corpus sources (sources.toml) and fetcher; writes <corpus>/index.jsonl
export/       converters to FILIAML and ONNX, test vectors
```

## Milestones

1. **M0 – foundations:** repo layout, data manifests for the first sources, name generator for the
   catalogue's families, `filia features` for names.
2. **M1 – names:** n-gram + feature model, leave-one-family-out and time-split reports, export to
   FILia, release gate check. Folder-anomaly score (M2) alongside.
3. **M2 – structure:** FILia's bounded media walkers and `filia features` for structure; payload,
   polyglot and metadata generators; M3 + M4; false-alarm run on VISION and real libraries.
4. **M3 – compressed segments (M7)** with FILia's bitstream walkers; **sandbox verdicts (M8)**
   once FILia's Linux sandbox runs; **LSB stego (M5)** for lossless images, opt-in.
5. **M4 – JPEG stego CNN (M6)**, opt-in, separate model file; needs a DCT-coefficient JPEG reader in
   safe Rust (1–2 weeks).
6. **Continuous:** monthly new-attack feed, adversarial rounds, retraining.

## Open decisions

- **Licence of the published weights.** Training on everything is our decision. But weights
  trained on NC, ND or no-licence data (ALASKA2, BOSSbase, IStego100K, corkami, some FMA tracks)
  can't safely go out under MIT/Apache inside FILia: an NC licence would also restrict FILia's
  commercial users, and whether weights are "derivatives" under ND is legally unclear.
  Recommended: publish two builds of each model:
  - a **default build** trained only on permissively licensed data plus generated data, bundled
    with FILia;
  - a **full build** trained on everything. We do **not** publish these weights: users who want
    it run this repo's scripts themselves on data they download (see "Third-party models: the
    user's bundle command").
  - Compare their metrics; if the full build is clearly better, decide then.
- **Kaggle ALASKA2 rules** were not readable during research; check before use.
- **Malware sources:** MalwareBazaar terms are fine for research; VirusShare and VirusTotal need
  an access request.
- **Where the data lives** (local disk vs a bucket) and who runs the GPU jobs. Proposal: one S3
  bucket in the training region, see `docs/AWS-TRAINING.md`.

## Sources

The research behind this plan is in `research/`:

- `research/filename-tricks/1-tool-exploits.md` – names that trigger exploits in specific tools
- `research/filename-tricks/2-os-fs-archive.md` – OS, file system and archive tricks
- `research/filename-tricks/3-open-rulesets.md` – reusable rulesets and their licences
- `research/filename-tricks/4-downstream-injection.md` – names attacking downstream consumers
- `research/filename-tricks/5-local-model.md` – CPU-only model options and the first experiment
- `research/media-content/1-model-training.md` – media content model training plan, datasets, costs
- `research/media-content/2-structural-checks.md` – deterministic media checks and Rust parsers

Items marked unverified in those reports still need checking before they are relied on.
