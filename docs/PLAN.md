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
| M3 structure | parsed container features: trailer size and type, metadata sizes, entropy per region, magic bytes found, segment/box/chunk counts, declared vs real sizes | LightGBM trees, run in safe Rust (~150 lines) | 100–150 KB | every media file (header + tail reads) | 2 |
| M4 metadata text | EXIF/XMP/IPTC/ID3/MP4 text fields | same n-gram model family as M1, trained on metadata | < 1 MB | media files with text metadata | 2 |
| M5 LSB stego | decoded PNG/BMP/TIFF pixels (audio later) | chi-square, RS and sample-pair statistics + trees | < 200 KB | opt-in (`--deep`) or flagged files | 3 |
| M6 JPEG stego | DCT coefficients | EfficientNet-B0 or smaller CNN, ONNX → tract | 4–16 MB, separate file | opt-in only, files the user picks | 4 |
| M7 compressed segments | per segment of entropy-coded or compressed data (JPEG scans, PNG IDAT, H.264/HEVC NAL units, deflate streams in ZIP/PDF): byte histogram, entropy windows, marker and table statistics, decode errors | trees first; a byte-level CNN only if trees can't separate the cases | < 1 MB (trees) | every compressed segment FILia walks | 2 |
| M8 sandbox verdicts | what real decoders did in FILia's sandbox: crashes, sanitizer reports, blocked execve/network/writes, time and memory | trees on observation features (combined with M3/M7) | < 200 KB | files run in the sandbox (opt-in, Linux) | 3 |

Not planned: AI-generated media detection (best detectors reach ~75% and drop to 18–30% on new
generators), unsupervised Isolation Forest on structure (2% recall at 1% false alarms in tests),
LLMs as detectors (1–5 names per second on CPU).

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
gen/ + data manifests ──► filia features --jsonl (the SAME Rust code FILia ships)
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
  `filia features --jsonl` subcommand. Python never reimplements a feature.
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

## Privacy

Donated real-world data is limited to **feature vectors and file names that the donor approves**;
no file content leaves a donor's machine. FILia never sends data anywhere; donation is a manual
export (`filia features --export`) the user reviews.

## Repository layout (planned)

```
docs/         PLAN.md, model cards, decision records
research/     the research reports this plan is based on
data/         manifests only (*.toml: url, sha256, licence, label, family)
gen/          generators for positive samples (names, media, stego)
features/     glue that calls `filia features` and writes parquet
train/        training scripts per model (m1_names.py, m3_structure.py, …)
eval/         leave-one-family-out, time-split, false-alarm runs, reports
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
  - a **full build** trained on everything, shipped as a separate optional model file under a
    non-commercial licence.
  - Compare their metrics; if the full build is clearly better, decide then.
- **Kaggle ALASKA2 rules** were not readable during research; check before use.
- **Malware sources:** MalwareBazaar terms are fine for research; VirusShare and VirusTotal need
  an access request.
- **Where the data lives** (local disk vs a bucket) and who runs the GPU jobs.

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
