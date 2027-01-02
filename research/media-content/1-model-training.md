# Media content: how best to train an anomaly/trick detection model (CPU-only inference)

Researched 2026-12-17. This builds on `../filename-tricks/5-local-model.md`, which recommends a small hashed n-gram classifier for names, written in safe Rust. It is meant to be read with `2-structural-checks.md` in this folder, the deterministic layer that every model here sits on top of.

FILia's constraints: offline and read-only; MIT OR Apache-2.0; `unsafe_code = "forbid"` in its own crates; about 300k files and 1 TB per scan. It reads the first 50 KB of every file and reads whole files only for duplicate candidates.

**How the sources were checked.** Licences and numbers were read on the primary page with WebFetch or `curl` of the raw licence/README on 2026-12-17. Items marked **(unverified)** were not re-read today. Crate versions come from the crates.io API on the same day. Experiment numbers were **measured here**, in Python on a 4-vCPU Xeon (AVX-512) container, using synthetic data. They show trends; they are not product-grade benchmarks.

---

## 1. Recommendation summary

1. **Most of the value is not in deep learning.** Five of the seven classes are best handled by **deterministic structural parsing** plus at most a **small gradient-boosted tree (GBT) model over parsed-structure features**:
   - appended/embedded payloads and polyglots (a)
   - malformed structures (b)
   - metadata payloads (c)
   - decompression bombs (e)
   - extension/type mismatch (f)

   The GBT runs in about 100–300 lines of safe Rust, weighs about 50–300 KB, takes about 10–50 µs per file, and needs **no ML runtime and no GPU**. Train it on a laptop CPU in minutes.
2. **Train first: "Structure-GBT".** This is one multi-format model (JPEG/PNG/GIF/WebP/MP4/MOV/RIFF/MP3/FLAC) over about 60–120 features taken from the walkers in file 2:
   - per-region size, entropy and printable ratio
   - magic bytes found in trailers and metadata
   - segment, box and chunk counts and lengths
   - EMBER-style byte and byte-entropy histograms of the trailer and metadata regions
   - "declared vs. actual" deltas

   Positives are free: append, embed and inject with scripts. Hard negatives come from real camera, phone and music files. Measured here on synthetic JPEG/PNG: **AUC 0.999, recall 97.8% at FPR 10⁻³**, with inference at about 3 µs per file in Python batch.
3. **Text in metadata goes through the name classifier from file 5**, retrained on metadata strings: EXIF/XMP/IPTC/ID3/PNG-text/MP4 `udta` values. The experiment showed that structure features alone do not generalise to *unseen text payloads*: recall on a held-out "script in comment" family fell to **6%**. A character n-gram model over the strings is the right tool for that. This makes one shared model architecture across names and metadata.
4. **Steganalysis (d) has two levels.**
   - **Default: cheap.**
     - Tool fingerprints (steghide/OutGuess/F5/OpenStego/mobile-app signatures, recompression at Q75) are deterministic rules.
     - A **SPAM/co-occurrence-feature + GBT** detector handles LSB in lossless images (PNG/BMP/TIFF) and 16-bit PCM audio (WAV/AIFF/FLAC). It costs about 1–2 ms per 192×192 to 512×512 tile on CPU. Measured here: **LSB replacement/matching at 0.4 bpp reached 95–97% accuracy on unseen sources**, and 83–86% at 0.1 bpp.
   - **Opt-in only:** a **JPEG-domain CNN** (EfficientNet-B0, or a small SRNet-class net) for J-UNIWARD/nsF5/UERD.
     - It needs the whole file decoded, which breaks the 50 KB budget.
     - It takes seconds per 12 MP photo on CPU (measured below).
     - It suffers from cover-source mismatch: Aletheia's own EfficientNet-B0 models fall from 0.76–0.92 to **0.50–0.70 accuracy on other image sources**, and its nsF5 model has **14.7–34% false positives on clean covers**.
     - It would produce thousands of false alarms per 100k real photos.
     - Ship it as a separate opt-in model file (`filia stego --deep`), never in the default scan.
     - Train it once on a rented GPU (about US$30–150; see §6).
5. **Unsupervised "unlike the others" detection is a weak signal.** An Isolation Forest on structure features, trained only on clean files, reached AUC 0.84 but only **2% recall at 1% FPR**. Use **per-library, per-device sibling comparison** instead, at Info level: "this JPEG's segment layout matches no other file from the same camera model in this tree". Treat it as an explanation aid, not a detector.
6. **AI-generated/deepfake detection (g): not worth it.**
   - A 2026 benchmark of 16 open detectors (23 variants, 291 generators) found the **best mean accuracy 75%**. Modern commercial generators (Flux Dev, Firefly v4, Midjourney v7) were detected at **18–30%**.
   - The models are large, and generalisation decays with every new generator.
   - Instead, report **C2PA/IPTC `digitalSourceType` provenance markers** deterministically.
7. **Rules stay rules.** Every class keeps the rule from file 2 as the explainer and decider. An ML score only (i) ranks, (ii) adds an Info/Low `ML-UNUSUAL-CONTENT` finding when no rule fired, and (iii) never changes the exit code. This is the same contract as file 5.

---

## 2. Per-class table

| Class | Best approach | Model type | Training data | Expected accuracy | CPU time / file | Size | Rule instead? |
|---|---|---|---|---|---|---|---|
| **(a) Appended/embedded payloads, polyglots** (ZIP/PE/script after EOI/IEND, MP4 `free`/`skip`/`mdat` holes, data past the RIFF size) | Deterministic walker finds the trailer or unknown region → **Structure-GBT** scores *what* the region is, separating benign vendor trailers (Pixel/Samsung motion photo, MPF, SEFT, zero padding) from payloads | GBT (LightGBM → hand-written safe-Rust tree walker) over about 60–120 parsed features + EMBER-style histograms of the region | Synthetic: clean covers × {ZIP, PE, ELF, script, encrypted blob, base64, PDF, HTA, LNK} × {append, inside a box/segment, after a benign trailer} (Mitra/truepolyglot-style generators). Hard negatives: real phone files with vendor trailers. | **Measured (synthetic JPEG/PNG):** AUC 0.999; recall 97.8% at FPR 10⁻³. Held-out *binary* families: 80–97%. Literature: PolyConv (byte CNN) F1 **99.20%** on 1.36M synthetic polyglots, vs ≤ 93.3% for file/binwalk/TrID/polyfile. | ≈ 10–50 µs of compute in Rust (estimate), plus **one tail read (T4/T64)**. That read is negligible on SSD and about 5–10 ms per file on HDD (≈ 25–50 min per 300k files) | 50–300 KB | **Yes, mostly.** "Executable/archive magic after EOI" is a Critical/High rule. The model adds value for **magic-less** payloads (encrypted, base64) and for separating them from benign trailers. |
| **(b) Malformed structures that exploit decoders** (libwebp CVE-2023-4863, FORCEDENTRY JBIG2-in-"GIF", Stagefright MP4, ImageIO, Quram, ID3 overflows) | **Deterministic validators**: VP8L Huffman table check, "PDF/JBIG2 with an image extension", box/atom size sanity, ID3 frame size vs tag size. GBT only as an extra "structurally implausible" score. | Rules; optional GBT anomaly score | CVE PoCs and fuzzer crash files are evaluation-only. They are too few and too idiosyncratic to train on: a model would learn the PoC, not the bug class. | Rules: exact on known signatures. A learned model on PoCs: no credible generalisation (no published evidence found). | µs | – | **Yes, rules.** An ML model would mostly flag fuzz-corpus weirdness that is harmless. |
| **(c) Payloads in metadata** (EXIF/XMP/IPTC/ID3/PNG text/MP4 `udta`: PHP webshell in COM, scripts, URLs, shell commands) | Extract all metadata strings (bounded), then run the **n-gram + feature classifier from file 5** retrained on metadata text, plus structure features (lengths, entropy, binary in text fields) in Structure-GBT | Hashed char 1–5-gram logistic regression + GBT | Payload text corpora (SecLists, PayloadsAllTheThings, BLNS: MIT) injected with exiftool/mutagen/Pillow. Negatives: real metadata from VISION, Open Images, Wikimedia, FMA. | **Measured:** structure features alone hit 100% on known families in metadata, but **6%** on a held-out text family (scripts), so the n-gram text model is needed. File 5 measured 99.97% on known families and 18–45% on unseen ones for names; expect similar here. | ≈ 5–20 µs per string set | 0.3–1 MB (shared with the name model) | **Partly.** `<?php`, `<script`, `/dev/tcp`, `powershell -enc`, URLs in COM/UserComment are rules. The model catches obfuscated variants. |
| **(d) Steganography: lossless images (LSB)** | SPAM-686-lite / SRM-subset co-occurrence features + GBT on 1–4 tiles; WS/SPA structural estimators (Aletheia) as rules | GBT on about 150–700 features | BOSSbase-like covers you are allowed to use (§3), plus your own LSBR/LSBM/OpenStego/stegano embeddings at 0.05–0.5 bpp | **Measured (unseen cover source, 192×192 tiles):** LSBR 0.4 bpp 95.3% accuracy (AUC 0.999); LSBM 0.4 bpp 97.1% (AUC 0.995); 0.1 bpp 83–86% (AUC 0.90–0.93). Aletheia EfficientNet-B0 on LSBM: 0.918 same-source, **0.58–0.61 cross-source**. | 1.5 ms per 192² tile (Python feature extraction); ≈ 0.3–1 ms in Rust (estimate). Needs a **full decode**, so only for duplicate candidates or `--deep`. | ≈ 100–500 KB | Partly. Tool signatures and the WS/SPA attack are rules. |
| **(d) Steganography: JPEG (J-UNIWARD, nsF5, UERD, steghide, OutGuess, F5)** | Tool fingerprints and calibration (rules), then an **opt-in CNN**: EfficientNet-B0 (ImageNet-pretrained) on DCT-decompressed luminance, or a small net (Yedroudj-Net 252k params / "Green Steganalyzer" 132k params) | CNN → ONNX → `tract-onnx` | Covers you own or can license, embedded with **conseal** (MPL-2.0; J-UNIWARD/UERD/nsF5/HILL simulators) and Aletheia simulators (MIT). Do **not** train shipped weights on ALASKA2 (CC BY-NC-ND). | ALASKA2 winners (B4–B7, Mish, ensembles): wAUC 0.93–0.94. Per method at QF 75/90/95 (B6): UERD 0.96, J-UNIWARD 0.89–0.90, J-MiPOD 0.87–0.98. Aletheia B0: steghide 0.945, OutGuess 0.999, nsF5 0.81, J-UNIWARD 0.76, **falling to 0.56–0.70 cross-source**. J-UNIWARD at 0.05 bpnzac ≈ undetectable (0.51–0.54). | **Measured:** an SRNet-like net (2.4M params, 30.8 GFLOP per 512² tile) took 308 ms single-thread / 107 ms with 4 threads in ONNX Runtime, about **5–14 s per 12 MP photo**. EfficientNet-B0 at 512² (≈ 2 GFLOP, scaled from 0.39 GFLOP at 224²) ≈ 30–60 ms per tile, **≈ 1.5–3 s per photo** (estimate; tract ≈ 1.5–3× slower than ORT, unverified). | B0: 16 MB fp32 / 4–5 MB int8; tract adds **+23.8 MB** to the binary (measured in file 5) | **Default: rules only.** The CNN is opt-in, a separate file, with DCI-style self-consistency checks. |
| **(d) Steganography: audio** (LSB in PCM, echo hiding, MP3Stego) | PCM: difference co-occurrence features + GBT, as for images. MP3/AAC: rules for tool fingerprints only. | GBT | LibriSpeech (CC BY 4.0), FMA (per-track CC), Common Voice; embed LSB/echo yourself | **Measured** (tiny corpus, 313 segments of 8192 samples): LSBR rate 0.5 → 84% accuracy (AUC 0.92); rate 0.1 → 57% (AUC 0.62). Literature numbers not verified today. | ≈ 0.1–0.5 ms per 8k-sample window | ≈ 100 KB | Mostly rules. Low expected yield; ship last. |
| **(e) Decompression bombs** | Declared dimensions × channels × depth vs file size; frame count × size (GIF/APNG/WebP anim); zlib/IDAT ratio; nested containers | **None** | – | Exact | µs (header only) | – | **Yes, only a rule.** A model adds nothing: the ratio *is* the decision. |
| **(f) Extension/type mismatch** | Magic sniffing + parser success (file 2). Optional **Magika** for text-ish and ambiguous files. | Rules; optional Magika (Apache-2.0, ≈ few MB, ≈ 5 ms per file per the README) | – | Magika README: ≈ 99% average precision/recall over 200+ types | ≈ 5 ms → ≈ 25 CPU-min per 300k files, so run it only on files that rules could not type | Magika 1.1.0 depends on `ort` 2.0.0-rc.12 (C++). **Magika 2.0.0-rc.1 (2026-12-04) moves to a tract runtime** (pure Rust). | **Yes, rules.** Magika is optional, behind a feature flag, once 2.0 is stable. |
| **(g) AI-generated / deepfake** | Report provenance metadata only (C2PA manifest, IPTC `digitalSourceType = trainedAlgorithmicMedia`, generator `Software` tags) | None | – | Best open detector: 75% mean accuracy; 18–30% on Flux/Firefly v4/Midjourney v7 (2026 benchmark, abstract) | – | 100 MB+ | **Rule (Info) only. Not worth a model.** |

---

## 3. Model families compared

| Family | Where it fits | Evidence | CPU cost | Verdict for FILia |
|---|---|---|---|---|
| **Byte-level CNN** (MalConv / MalConv2 / PolyConv) | Polyglots, appended payloads | PolyConv (modified MalConv: 16-byte windows, 512 kernels, no gating): F1 99.20% for binary polyglot detection, 99.47% for multi-label type ID, on 1.36M synthetic polyglots built from 13 formats; the authors' YARA rules got F1 90.15%. Dataset and code release not stated; the generator (Fazah) is not published. MalConv2 code: Apache-2.0 ✔. | MalConv-class: ≈ 1–20 ms per 1–2 MB input (estimate). Needs tract (+23.8 MB). | **Not first.** On synthetic data, structure features + GBT match it at µs cost (measured above). A byte CNN learns generator artefacts. Revisit only if Structure-GBT plateaus on real samples. |
| **Byte n-gram + GBT, EMBER-style** | Trailer and metadata regions | EMBER's format-agnostic feature groups (byte histogram, byte-entropy histogram, strings) carry over to *regions* of media files. EMBER code is **AGPL-3.0** ✔ (reimplement; don't copy). Its data files are MIT ✔. | µs | **Yes**, as a feature block inside Structure-GBT. |
| **Structure-feature model** (parsed segment/box/chunk stats, metadata lengths, per-region entropy) + GBT | (a), (c), (b) score | Measured above: AUC 0.999 synthetic. Hand-written tree inference. | µs | **Phase 1, core model.** |
| **Character n-gram text model** (file 5) | (c) metadata strings | File 5 (names): 99.97% recall on known families at FPR 10⁻³, 18% on unseen ones; hand-crafted features 45% on unseen | µs | **Phase 1**, shared with names. |
| **Steganalysis rich models** (SPAM, SRM, DCTR, GFR) + GBT or FLD ensemble | LSB / spatial, cheap JPEG | Measured: SPAM-lite + GBT 95–97% at 0.4 bpp cross-source. Aletheia ships SRM + ensemble models for grayscale. | ms per tile | **Phase 2**, lossless images and PCM audio. |
| **Steganalysis CNNs**: SRNet (≈ 4.8M params, unverified), Yedroudj-Net (252,459 params ✔), Zhu-Net (277k ✔), GBRAS-Net (167k ✔), Green Steganalyzer (132k params, 3.53 KFLOPs/pixel ✔), SiaStegNet, EfficientNet-B0…B7 (ALASKA2) | JPEG adaptive stego | BOSSbase 256², S-UNIWARD 0.4 bpp error rate: Yedroudj 22.6%, Zhu 15.5%, GS 13.6%. ALASKA2: wAUC 0.93–0.94 (ensembles). Cross-source: 0.50–0.70 (Aletheia). | 0.1–0.3 s per 512² tile (measured, SRNet-class); 1.5–14 s per photo | **Phase 3, opt-in.** Green-Steganalyzer-class models (≈ 50× fewer FLOPs per pixel than Yedroudj) are the CPU-friendly choice for spatial images. EfficientNet-B0 is the pragmatic JPEG choice. |
| **Audio steganalysis CNNs** (Chen et al. 2017 time-domain CNN for ±1 LSB, 40k speech clips) | PCM LSB | Abstract read: no numbers given | ms | Not needed. Feature + GBT is enough for LSB in PCM. |
| **Unsupervised** (Isolation Forest / autoencoder on structure features) | Novelty | **Measured:** Isolation Forest trained only on clean files: AUC 0.84, **recall 2% at FPR 10⁻²** | µs | **No** as a global detector. **Yes** as a *per-library sibling* comparison at Info level ("unlike the other 4,812 files from SM-G991B"). |
| **AI-image detectors** (CLIP/VFM-based) | (g) | Best of 23 variants: 75% mean; 18–30% on 2025–26 commercial generators | 50–500 ms per image | **No.** |

---

## 4. Datasets and licences

"Ship weights?" means: can weights trained on this data be distributed inside an MIT OR Apache-2.0 project? This is not legal advice. Training on CC BY data is widely treated as permitted with attribution. SA and NC are the risk flags.

| Dataset / source | What | Licence (✔ = read today) | Train? | Ship weights? | Notes |
|---|---|---|---|---|---|
| **ALASKA2** (Kaggle 2020) and ALASKA v1 | 75k colour 512² JPEG/RAW-derived covers + J-UNIWARD/UERD/J-MiPOD stego | Organisers' site: **CC BY-NC-ND** ✔. Commercial use forbidden without authorisation; no redistribution of derived material; "using the material to hide real data … strictly prohibited". Kaggle competition rules: page not readable here **(unverified)**. | Research only | **No.** Aletheia's EfficientNet models are trained on ALASKA2, so they inherit this question. **Don't bundle them.** | Benchmark for comparison only |
| **BOSSbase 1.01** | 10k grayscale 512² (raw-developed) | DDE download page states **no licence** ✔ | Evaluation, internal | **Unclear: avoid shipping** | Classic, but grayscale and downsampled; does not resemble phone JPEGs |
| **BOWS2** | 10k grayscale | Not checked **(unverified)** | Evaluation | Avoid | – |
| **IStego100K** | 208,104 images at 1024², J-UNIWARD/nsF5/UERD, QF 75–95, plus a different-source test set from phones | **No licence on the repo** ✔ (asks for citation). Images come from Unsplash, whose terms restrict datasets **(unverified)**. | Evaluation | **No** | Good *cross-source* test |
| **StegoAppDB** (Iowa State/CSAFE) | Photos from phones + output of real **mobile stego apps** | **No licence stated** on the download page ✔ (cite; contact owners) | Ask the owners | Ask | The only real-tool dataset; great for fingerprint rules |
| **VISION** (UNIFI) | 35k+ images and videos from 35 phones / 11 brands, plus WhatsApp/YouTube re-encodes | **CC BY-SA 4.0** ✔ | **Yes (negatives)** | Probably OK with attribution. SA could arguably attach to the weights, so keep it in evaluation if conservative. | The best **phone photo + phone video** clean set for structure FPs |
| **Open Images v7** | ≈ 9M Flickr photos (many with EXIF) | Images "listed as CC BY 2.0"; annotations CC BY 4.0 ✔; Google makes no warranty on per-image licences | **Yes** | Yes, with attribution (keep the per-image list) | Main clean photo source; also covers for self-made stego |
| **Wikimedia Commons** | Mixed photos, PNG, SVG, audio, video | Per-file (CC BY/BY-SA/PD) **(not re-read)** | Yes, filtering to CC0/PD/BY | Yes (BY/PD) | Not reachable from this sandbox |
| **Pexels / Unsplash** | Stock photos | Pexels ToS ✔: scraping "for machine learning purposes" and bulk copying **prohibited** | **No** | – | Avoid |
| **Free Music Archive (FMA)** | 106,574 tracks, 917 GiB, real ID3 tags | Code MIT, metadata CC BY 4.0 ✔. Audio is under each artist's chosen CC licence (many NC/ND); "meant for research purposes" ✔ | Yes (use the CC BY/CC0 subset for shipped models) | Yes for the BY/CC0 subset | Clean MP3/ID3 structure negatives |
| **LibriSpeech** | 1,000 h of read speech (FLAC) | **CC BY 4.0** ✔ | Yes | Yes | PCM audio covers |
| **Common Voice** | Speech (MP3) | CC0 **(unverified today)**; distribution moved to Mozilla Data Collective, access terms unverified | Yes | Likely | – |
| **Mitra** (Ange Albertini) | Polyglot/ambiguous file generator | **MIT** ✔ | Generator | Yes | Main polyglot positive generator |
| **corkami/pocs** | Hand-made polyglots and format PoCs | **No licence file** ✔ (README only) | Evaluation only | No | Golden test set; don't redistribute |
| **truepolyglot** | Polyglot generator (PDF/ZIP/PNG) | Not verified | Generator | Yes (outputs) | – |
| **PolyConv / Fazah dataset** (ORNL, 2024) | 1.36M polyglots | Fazah not released; dataset release not stated ✔ | – | – | Compare numbers only |
| **Fuzzing corpora**: libwebp, libjpeg-turbo, libpng test images; OSS-Fuzz seed corpora | Malformed/edge-case files | Project licences (BSD-3 / IJG+BSD / libpng): **unverified today**. ClusterFuzz backup corpora usually need project access **(unverified)**. | Evaluation + hard negatives | Not needed | Use as **"weird but benign"** negatives so the model doesn't equate oddness with malice |
| **CVE PoC files** (libwebp 2023-4863, Stagefright, ID3) | Known exploits | Mixed / none | Evaluation only (hash and structure) | No | Don't ship samples (file 2 says the same) |
| **MalwareBazaar / VirusShare / VirusTotal Academic** | Real malware, including some image/script droppers | MalwareBazaar: "fair use", commercial users may need a subscription ✔. VirusShare/VT: access agreements **(unverified)**. | Payload bytes for appending (PE/ELF/script) | Weights OK if only *statistics* are learned (unverified legal view) | Better: synthesise PE/ELF stubs. Real samples are for evaluation. |
| **SOREL-20M / EMBER** | PE only | EMBER code AGPL-3.0, data MIT ✔ | Payload-region features only | – | Not media |

**Bottom line on licences.** For weights you intend to **ship**, train only on Open Images, LibriSpeech, the FMA CC-BY/CC0 subset, Wikimedia PD/BY, your own photos, and synthetic positives. Keep ALASKA2, BOSSbase, IStego100K, StegoAppDB and corkami for **evaluation**. For VISION (CC BY-SA), decide whether it is evaluation-only.

---

## 5. Synthetic positives (labels for free)

| Class | Tool (licence) | Recipe |
|---|---|---|
| (a) append/embed | Python/Rust script; **Mitra** (MIT ✔) for real polyglots; truepolyglot | `cover ‖ payload` with payload ∈ {ZIP/JAR/APK, PE, ELF, Mach-O, PDF, HTA, LNK, script, AES blob, base64}. Positions: after EOI/IEND; inside APPn/COM/`tEXt`/`free`/`skip`/`uuid` boxes; inside RIFF `JUNK`/`LIST`; after an ID3v1 tag. Also **after a benign motion-photo trailer**. Include length-field tricks (RIFF/box size lying). |
| (c) metadata | **exiftool** (Perl, GPL/Artistic: outputs are not covered), mutagen (ID3), Pillow | Fill ImageDescription/UserComment/XPComment/Artist/XMP `dc:description`/IPTC Caption/ID3 COMM/TXXX/APIC description/MP4 `©cmt` with payload strings from SecLists/PayloadsAllTheThings, obfuscated (case, whitespace, base64, hex, `chr()` concatenation, UTF-16). |
| (d) image stego | **conseal** (MPL-2.0 ✔: 13 methods incl. J-UNIWARD, UERD, nsF5, HILL, S-UNIWARD, MiPOD; seeded; Rust backends). **Aletheia** simulators (MIT ✔). steghide (GPL), OutGuess, OpenStego (GPL), **stegano** (GPL-3.0 ✔), SteganoGAN (MIT ✔) | Payloads 0.05–0.5 bpp / bpnzac. Embed on covers from the *same* pipeline as negatives: same JPEG quality, same resize. Otherwise the model learns "recompressed" rather than "stego" (Aletheia excludes OutGuess from `auto` for this reason). |
| (d) audio stego | Own LSB/±1 embedding; echo hiding; steghide (WAV/AU); MP3Stego | Covers: LibriSpeech FLAC, FMA decoded to PCM |
| (e) bombs | Pillow/zlib | Huge declared dimensions over a tiny IDAT; GIF with 10⁵ frames; nested ZIP. Only for **rule** tests. |
| (b) malformed | Mutations of clean files (radamsa-style bit flips, size-field lies), plus public PoC structures | For **rule** tests and "weird-benign" negatives |

**Generator diversity matters more than volume.** File 5 found that a model "learns the generator, not the concept". The experiment here repeated the pattern: holding out one *text* family dropped recall to 6%. Use many templates per family, randomise every parameter, and **evaluate leave-one-family-out**.

---

## 6. Training pipeline

```
xtask gen-data  ──► Rust feature extractor (THE SAME crate the CLI uses) ──► features.parquet
                                                                             │
                Python: LightGBM 4.x (GBT), scikit-learn 1.10 (LR, calibration) ◄┘
                │
                ├─ export trees: LightGBM model.txt / JSON ──► xtask convert ──► FILIAML2 (little-endian arrays)
                ├─ export n-gram LR: f16/int8 weight vector ──► FILIAML2
                └─ (phase 3 only) PyTorch/timm EfficientNet-B0 or small CNN ──► ONNX (opset 17) ──► tract (NNEF, pre-optimised)
```

- **Features must be computed by the shipping Rust code**, not reimplemented in Python. This avoids train/serve skew. Expose `filia features --jsonl` (hidden subcommand), or call it from an `xtask`. (Done: `filia dev features`, FILia PR #51.)
- **Trees in safe Rust.** Store arrays `feature[i], threshold[i], left[i], right[i], leaf_value[i]`, about 200 trees × 31 leaves ≈ 12k nodes ≈ **100–150 KB**. The measured LightGBM text dump was 0.7 MB, but the binary form is far smaller. Evaluation is a loop over `f32` comparisons, deterministic across OSs if thresholds are kept as f32 and summed in fixed order. About 150 lines of code. **No dependency.** (`lightgbm3` 1.0.11 and `lightgbm` 0.2.3 bind the C++ library and are not needed. `gbdt` 0.1.3 was last released in 2024-01.)
- **Bundling.** Structure-GBT, metadata/name n-gram LR and the stego-GBT together are about 0.5–1.5 MB → **`include_bytes!` in the binary** with SHA-256 test vectors, plus an `--model <file>` override.
- **CNN (phase 3).** Use a separate downloadable file (EfficientNet-B0 int8 ≈ 4–5 MB, fp32 ≈ 16 MB) behind cargo feature `stego-cnn` with **`tract-onnx` 0.23.11** (MIT/Apache, pure Rust; **+23.8 MB** binary measured in file 5) or **`tract-nnef`** 0.23.11 for a smaller runtime. Alternatives: `rten` 0.28.0 (pure Rust, smaller; convert once), `candle-core` 0.11.1, `burn` 0.22.1 (ONNX imported at build time as Rust code). Avoid `ort` 2.0.0-rc.15: it is C++, fetches binaries at build time, and is still a release candidate. Never auto-download weights; pin SHA-256 (as in file 5).
- **I/O budget.**
  - Phase 1 models use H (first 50 KB), plus T4/T64 tail reads and positioned box-header reads that file 2's walkers already make.
  - Stego models need a **full decode**. Run them only on (i) duplicate candidates, which are already read in full, (ii) `--deep`, or (iii) files that rules or Structure-GBT already flagged.
  - Decoding the DCT for JPEG CNNs needs coefficient access. That means a small safe-Rust JPEG entropy decoder, or a crate that exposes coefficients (not verified which current crates do). **Budget 1–2 weeks** for that if phase 3 goes ahead.
- **Do you need a GPU?**
  - Phases 1–2 (GBT and LR): **no**. Training takes 1–10 min on a laptop. Feature extraction over about 1M files is I/O-bound, a few hours.
  - Phase 3 (JPEG CNN): **yes, a one-off rental is clearly better.** Assume about 100k Open-Images covers × 3–4 stego methods, 512² tiles, 20–30 epochs, and EfficientNet-B0 from ImageNet weights (transfer is "orders of magnitude faster" than training from scratch, per the ALASKA2 winners). That is ≈ 6–10M samples at ≈ 500 img/s on one A100 (estimate) → **≈ 4–6 GPU-h per model**. Stego embedding (conseal) on CPU: ≈ 0.3–1 s per image × 400k ≈ 40–110 CPU-h, so rent a 32–64 vCPU box for 2–4 h. RunPod on-demand prices (read today ✔): A100 80 GB $2.09–2.19/h, L40S $1.09/h, RTX 4090 $0.89/h, H100 $2.89–4.39/h. **Estimate per training run: about US$15–40. With 3–5 iterations and hyper-parameter search: about US$50–150.** Storage of 0.5–1 TB for covers and stego is extra.

---

## 7. Experiments run here (measured)

Scripts: `/tmp/mexp/exp1_struct.py`, `exp2_lsb.py`, `exp3_cnn_time.py` (ephemeral). Covers are random crops, resizes, qualities and subsampling of **13 photo seeds** found on this machine, so the cover diversity is far below real libraries. Treat the absolute numbers as optimistic.

**Exp 1 – Structure features + LightGBM (35 features, 200 trees), JPEG/PNG.**
- Data: 6,000 clean files in each of train and test; 35% of clean files carry a *benign* trailer (motion-photo-like MP4, Samsung SEFT-like, zero padding). Positives: 5 families × {append, metadata}.
- Results:
  - AUC **0.9991**; recall **98.3% at FPR 10⁻²**, **97.8% at FPR 10⁻³**. Training 0.3 s; inference 3.1 µs per file (Python batch).
  - Naive rule "any trailer or comment > 200 B": recall 91%, **26% false positives**. The FP rate is set by the benign-trailer share; real libraries with Pixel/Samsung motion photos behave this way. The allowlist rules in file 2 are therefore needed before any model.
  - Leave-one-family-out, appended region: ZIP 96.5%, PE 95%, encrypted blob 93%, script 82%, base64 80.5%. Metadata region: 100% for binary families, but **script-in-COM only 6%**, so text needs the n-gram model.
  - Isolation Forest (clean-only training): AUC 0.84, recall 2% at FPR 10⁻².
  - Note: building the synthetic set took 517 s, which is Python image encoding, not the model.

**Exp 2 – LSB detection with SPAM-lite (3×49 co-occurrences + 2 LSB-plane features) + LightGBM.** Covers are 192×192 grayscale crops. Train and test use *disjoint seed photos* (a small cross-source test).

| Method | Rate (bpp) | Accuracy | AUC | Recall at 1% FPR |
|---|---|---|---|---|
| LSB replacement | 0.1 | 0.830 | 0.932 | 0.725 |
| LSB replacement | 0.4 | 0.953 | 0.999 | 1.000 |
| LSB matching | 0.1 | 0.859 | 0.899 | 0.623 |
| LSB matching | 0.4 | 0.971 | 0.995 | 0.956 |

- Feature cost: 1.5–1.6 ms per tile (NumPy).
- Audio, 16-bit PCM, 313 windows of 8,192 samples: LSBR at rate 0.5 → 84% accuracy (AUC 0.92); at rate 0.1 → 57% (AUC 0.62).
- My quick SPA (sample-pair analysis) estimator implementation was faulty (AUC < 0.5) and is not reported. Use Aletheia's verified WS/SPA instead.
- Caveat: most seeds were decompressed JPEGs. LSB on JPEG-decompressed pixels is easier to detect than on true raw/PNG content.

**Exp 3 – CNN CPU cost (ONNX Runtime 1.32, random weights, SRNet-like topology, 2.37M params).**

| Tile | Threads | Time | GFLOP | Throughput |
|---|---|---|---|---|
| 256² | 1 | 90 ms | 7.7 | 85 GFLOP/s |
| 256² | 4 | 25 ms | 7.7 | – |
| 512² | 1 | 308 ms | 30.8 | – |
| 512² | 4 | 107 ms | 30.8 | – |

- A 12 MP photo is ≈ 46 tiles of 512² → **≈ 14 s single-thread, ≈ 5 s on 4 threads**. 300k photos would take ≈ 400 CPU-hours.
- Even a single 512² centre crop per photo (≈ 0.1–0.3 s) is ≈ 8–25 CPU-hours per 300k photos.
- This confirms that CNN steganalysis cannot be part of the default scan.

---

## 8. Evaluation plan

1. **Splits by source, never by row.**
   - Clean sets: (i) VISION phones, (ii) Open Images (Flickr cameras), (iii) FMA + LibriSpeech, (iv) developers' own libraries (opt-in, not published), (v) fuzz-corpus "weird benign" files.
   - Train on some sources and test on others. Report each source separately.
2. **Per-class metrics.** Precision, recall and PR-AUC per class and per family. **Leave-one-family-out recall**: the novel-trick proxy. **Leave-one-generator-out**: build positives with Mitra in training and with own scripts in testing, or the other way round.
3. **False alarms per 100k real files at the shipped threshold.** Gates:
   - Structure-GBT `ML-UNUSUAL-CONTENT` (Low): **≤ 10 per 100k** across camera photos, phone videos and music libraries. **≤ 1 per 100k** for anything above Low.
   - Stego-GBT (Info): ≤ 50 per 100k lossless images. CNN (opt-in): report only, no gate. Expect ≥ 1,000 per 100k without DCI.
   - Report the top 50 FPs by hand every release. Each becomes a fixed allowlist rule or a hard negative.
4. **Cover-source mismatch.**
   - Train on Open Images covers and test on VISION, BOSSbase, IStego100K's phone set and StegoAppDB (evaluation-only use).
   - Run a stratified sweep across JPEG quality, resize, and "WhatsApp/YouTube re-encode" (VISION has these).
   - Ship DCI-style self-consistency (Aletheia: embed again and compare the A/B models) for the CNN so it can say "model not reliable on this image".
5. **Adversarial robustness**, all as test sets:
   - payload placed after a *genuine* motion-photo MP4
   - payload hidden inside an MP4 `free` box with zeroed magic
   - XOR-encoded payload
   - payload split across many APPn segments
   - text payload in UTF-16 or base64
   - LSB at 0.05 bpp
   - steganography adapted to the detector, by gradient attack on the CNN; expect a near-total drop

   For tree models, also do a feature-space greedy attack: which single feature change flips the decision? Document the known blind spots honestly: low-rate adaptive stego is undetectable (J-UNIWARD at 0.05 bpnzac ≈ 51–54% in Aletheia).
6. **Determinism and performance.**
   - Bit-identical scores on Linux, macOS and Windows; test vectors in CI.
   - Throughput gate: phase 1 adds ≤ 2% to scan time on SSD.
   - Report the HDD cost of tail reads separately (≈ +25–50 min per 300k files; make tail reads share the duplicate-candidate read when possible).

---

## 9. Phased plan with cost

| Phase | What | Value | Effort | Compute cost | Ships |
|---|---|---|---|---|---|
| **0** | Evaluation harness: corpus manifests (licence per file), synthetic generators (§5), `filia features --jsonl` (now `filia dev features`), per-class / per-source / FP-per-100k reports | Prerequisite; also tests file 2's rules | 1 week | Laptop CPU; 1–2 TB disk for corpora | Nothing |
| **1** | **Structure-GBT** for (a)+(c)+(b)-score, plus the **metadata-string n-gram model** (shared with names, file 5). Hand-written safe-Rust inference, bundled (< 1.5 MB). Off by default (`--ml`); then Info/Low on by default once the FP gates hold. | Highest: catches magic-less appended blobs and obfuscated metadata payloads, and separates them from vendor trailers | 2–3 weeks | **CPU only**, minutes per training run; US$0 | Binary +≈ 1 MB, no new deps |
| **2** | **Stego-GBT** for lossless images (PNG/BMP/TIFF) and PCM audio (WAV/AIFF/FLAC) on duplicate candidates and `--deep`; deterministic **stego-tool fingerprint rules** (steghide/OutGuess/F5/OpenStego/mobile apps, from StegoAppDB study) | Medium: realistic amateur stego | 2 weeks (+1 week for audio) | CPU, ≈ 1–3 h per run | +≈ 0.5 MB |
| **3 (optional)** | **JPEG CNN** (EfficientNet-B0 or a Green-Steganalyzer-class small net) as a separate model file, `filia stego --deep`, `tract` behind feature `stego-cnn`, DCI self-check, plus a safe-Rust DCT coefficient reader | Low to medium: adaptive JPEG stego, high FP risk off-source | 3–5 weeks | **One-off GPU rental ≈ US$50–150** (A100 or L40S, ≈ 4–6 GPU-h per model × iterations) + ≈ US$10–30 of CPU for embedding | Binary +≈ 24 MB (feature-gated), model file 4–16 MB |
| **4 (optional)** | Per-library sibling anomaly ("unlike other files from this camera or encoder") on Structure-GBT features, Info only | Explanations; novelty hint | 1 week | – | – |
| **Not planned** | AI-generated/deepfake detection, video steganalysis, byte-CNN polyglot model, CVE-PoC-trained classifiers | Poor generalisation and cost | – | – | Provenance (C2PA/IPTC) rule only |

**Stays a deterministic rule (never ML):** decompression bombs (e); extension/type mismatch (f), with Magika as an optional fallback; known decoder-exploit signatures (b); executable or archive magic after EOI/IEND/last box (a, Critical/High); script and URL tokens in metadata (c, High); stego-tool fingerprints and LSB-replacement WS/SPA estimates (d); provenance markers (g). The models only rank and annotate, and every model finding names the rule-level facts it is based on: region, offset, length, entropy, matched magic.

---

## Sources

- ALASKA: [disclaimers / licence (CC BY-NC-ND)](https://alaska.utt.fr/disclaimers.html) ✔; [Kaggle competition rules](https://www.kaggle.com/competitions/alaska2-image-steganalysis/rules) (page body not readable); [Yousfi et al., ALASKA II winners' paper (revised)](https://janbutora.github.io/assets/pdfs/Alaska-2-Revised.pdf) ✔; [YassineYousfi/alaska LICENSE (DDE non-profit)](https://www.github.com/YassineYousfi/alaska) ✔.
- [DDE Binghamton downloads (BOSSbase, nsF5 simulator; no licence text)](https://dde.binghamton.edu/download/) ✔.
- Aletheia: [README](https://raw.githubusercontent.com/daniellerch/aletheia/master/README.md), README-MODELS (accuracy, cover-source-mismatch and false-positive tables), LICENSE.txt (MIT) ✔; [JOSS paper](https://joss.theoj.org/papers/10.21105/joss.05982).
- [Green Steganalyzer, arXiv 2306.04008 (tables: Xu/Yedroudj/Zhu/GBRAS/GS error rates, params, FLOPs)](https://arxiv.org/pdf/2306.04008) ✔; [Yedroudj-Net, arXiv 1803.00407](https://arxiv.org/pdf/1803.00407).
- [On the Abuse and Detection of Polyglot Files (PolyConv), arXiv 2407.01529](https://arxiv.org/html/2407.01529v1) ✔; [Toward the Detection of Polyglot Files, arXiv 2203.07561](https://arxiv.org/abs/2203.07561v4).
- [IStego100K repository](https://www.github.com/YangzlTHU/IStego100K) ✔; [StegoAppDB download info](https://forensicstats.org/?p=3297) ✔; [VISION README (CC BY-SA 4.0)](https://lesc.dinfo.unifi.it/VISION/README.txt) ✔.
- [Open Images v7 facts and licences](https://storage.googleapis.com/openimages/web/factsfigures_v7.html) ✔; [LibriSpeech (CC BY 4.0)](https://www.openslr.org/12) ✔; [FMA repository licences](https://github.com/mdeff/fma) ✔; [Pexels Terms of Service §8](https://pexels.com/terms-of-service) ✔; [MalwareBazaar FAQ](https://bazaar.abuse.ch/faq/) ✔; [Common Voice](https://github.com/common-voice/common-voice) (licence not re-read).
- Licences read from raw GitHub: corkami/mitra LICENSE (MIT) ✔; corkami/pocs (no licence file) ✔; FutureComputing4AI/MalConv2 (Apache-2.0) ✔; elastic/ember LICENSE.txt (AGPL-3.0 code, MIT data) ✔. PyPI: conseal (MPL-2.0), stegano (GPL-3.0+), steganogan (MIT), jpeglib (MPL-2.0), polyfile (Apache-2.0) ✔.
- [Magika README](https://github.com/google/magika) (≈ 99% average precision/recall, ≈ 5 ms per file, Apache-2.0) ✔; crates.io: `magika` 1.1.0 (depends on `ort` =2.0.0-rc.12) and 2.0.0-rc.1 (2026-12-04, depends on `magika-tract-runtime`) ✔.
- AI-image detection: [Out-of-the-box benchmark of open detectors, arXiv 2602.07814 (abstract)](https://arxiv.org/abs/2602.07814) ✔; [AIGIBench, arXiv 2505.12335 (abstract)](https://arxiv.org/abs/2505.12335) ✔.
- Audio: [Audio steganalysis with CNN (Chen et al. 2017, abstract)](https://archive.cps-vo.org/node/49628) ✔ (no numbers given); [Deep learning steganalysis review, arXiv 2308.04522](https://arxiv.org/html/2308.04522v3) (audio section not reached).
- GPU prices: [RunPod pricing](https://www.runpod.io/pricing) ✔ (2026-12-17).
- Crates (crates.io API, 2026-12-17): `tract-onnx`/`tract-nnef`/`tract-linalg` 0.23.11, `rten` 0.28.0, `ort` 2.0.0-rc.15, `candle-core` 0.11.1, `burn` 0.22.1 (0.23.0-pre.3), `fasttext` 0.8.1, `lightgbm3` 1.0.11, `lightgbm` 0.2.3 (2021), `gbdt` 0.1.3 (2024), `linfa` 0.9.0, `smartcore` 0.9.1, `safetensors` 0.8.0, `magika` 1.1.0 / 2.0.0-rc.1, `infer` 0.22.0, `image` 0.25.10, `ndarray` 0.17.2.
- Python versions used in the experiments: scikit-learn 1.10.0, LightGBM 4.7.0, Pillow 13.0.0, onnxruntime 1.32.0, onnx 1.23.2.
