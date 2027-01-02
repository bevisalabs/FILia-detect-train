# Evaluation corpus and per-component detection matrix

Status: first version, 2026-12-17. The review of 17 December asked for one shared corpus that
decides which of the directions being built at once (bitstream checks, YARA/ClamAV, sandbox,
tree model) stays. This document describes that corpus, how to fetch it, how to run the
matrix, and the first small-scale result.

- `corpus/sources.toml`: every source (URL, pinned commit or SHA-256, licence with evidence,
  bad/clean, family, enabled or not)
- `corpus/fetch.py`: downloads the sources, checks them, writes `<corpus>/index.jsonl`
- `gen/`: seeded, harmless generators for the synthetic bad families
- `eval/matrix.py`: runs FILia over the index and writes the detection matrix;
  `eval/components.py`: which component a rule id belongs to; `eval/yara_bundle.py`: builds a
  FILia model bundle with an openly licensed YARA rule set for the YARA bet;
  `eval/engines.py`: converts ClamAV and FILia sandbox results into extra-engine lines;
  `eval/stego_tools.py` + `tools/stego-gen/`: evaluation stego made with real tools (§9)
- `tests/`: `uv run --group dev pytest` (no network, about a second)

The corpus is **never committed, bundled into FILia or re-hosted**. The user fetches it.

## 1. The corpus

### Labels and the index

`<corpus>/index.jsonl` has one line per file:

```json
{"path": "gen-synthetic/pdf-javascript/doc-js-names-612.pdf", "sha256": "…", "label": 1,
 "family": "pdf-javascript", "group": "gen/pdf-javascript/names-tree-js",
 "source": "gen-synthetic", "license": "MIT OR Apache-2.0"}
```

- `path`: relative to the index's folder; `label`: 1 bad, 0 clean.
- `family`: the attack family of a bad file; `clean` for ordinary clean files and
  `clean-edgecase` for odd but benign ones (conformance and parser edge cases, "weird but
  benign" hard negatives).
- `group`: key for grouped splits (`<source>/<group>`): the generator template for synthetic
  files, the folder for repositories, the camera model for camera files
  (`mei-camera/jpg/Canon EOS 20D`), the photographer for Open Images, the package for PyPI.
  The tree-model training reads exactly these seven fields.

### Families

Bad families (generated ones marked *gen*; every generated sample is harmless: "programs"
are inert header stubs, scripts only echo a fixed string, URLs use `example.invalid`, zip
bombs stay at or below 300 MiB unpacked):

| Family | What | Sources |
|---|---|---|
| archive-traversal, archive-absolute | `../` and `..\` names, absolute and UNC paths in ZIP and tar | gen |
| archive-symlink, archive-symlink-chain, archive-hardlink | links leaving the folder, write-through links, chains where each link alone looks local, hard links | gen |
| zip-bomb | flat, many-member, nested and gzip bombs; one below FILia's threshold | gen |
| polyglot | JPEG/PNG/GIF/MP4 + ZIP (offsets fixed and not), PDF+ZIP, ZIP+PDF, JPEG+PDF, GIF/JS, PNG/HTML; corkami polyglots | gen, corkami-pocs |
| appended-payload | ELF/PE/Mach-O stubs, scripts, PHP, HTML, RAR, gzip after the image end, directly and behind junk bytes | gen |
| wrong-extension | PDF, SVG, MVG, DjVu, PostScript, ELF, PE, scripts, PHP, HTML, ZIP under photo extensions; PNG/GIF named .jpg/.png | gen |
| metadata-code, embedded-in-metadata | shell, Perl, PHP, script, event handlers, PowerShell in EXIF/COM/XMP/PNG tEXt/GIF comments; programs and archives inside metadata segments | gen |
| malformed-media | JPEG tables (zero quantiser, over-subscribed Huffman, > 256 codes, DC value 16, width 0, precision 13), scan data after the last block, size lies; PNG header, filter, acropalypse, data after zlib, CRC, damaged IDAT; H.264 SPS/PPS and avcC errors; MP4 bounds and nesting | gen |
| pdf-javascript, pdf-launch, pdf-embedded-file, pdf-action, pdf-xfa-richmedia, pdf-obfuscated-name, pdf-objstm-hidden | OpenAction/names-tree/page-AA JavaScript as string, hex string and (deflated) stream; Launch (/F, /Win); attachments; SubmitForm/ImportData/URI/GoToR; XFA, RichMedia; `#xx`-escaped keywords; actions only inside compressed object streams | gen (64 PDFs), corkami-pocs |
| pdf-exfiltration, pdf-shadow-content | EFAIL-style exfiltration PDFs; shadow/hidden content attacks | corkami-pocs |
| name-trick | `$(…)`, backticks, `;`, pipes, RTLO, zero-width, padding, option injection, newline, formula, Log4Shell, HTML, prompt injection, homoglyphs, device names, `${IFS}`, `$'…'`, double extension, ExifTool pipe, access key | gen |
| fuzz-crash-reproducer | crash and regression files of image decoders/parsers (OSS-Fuzz style) | image-rs-bad, libpng `testpngs/crashers`, mei-fuzz |
| collision-polyglot, cve-poc | hash-collision documents; the CVE-2023-4863 libwebp PoC | corkami-collisions, cve-2023-4863-poc |

The generator (`uv run python -I -m gen --out DIR`, seed 20261217) writes 210 files: 198 bad
in 21 families and 12 clean controls (the same writers producing well-formed files; FILia
must stay silent on them, and it does at medium and above).

### Sources and licences

Checked online on 2026-12-17 (the evidence is in `license_evidence` in `sources.toml`).
Only generated content and openly licensed sources are enabled by default, so that the default
corpus can be shared; anything with an unclear licence is off and says why. Turning a source on
with `--include` is always allowed for testing (a licence never blocks testing, FILia AGENTS
rule 11); never redistribute those files. They are listed in FILia's
[HOSTED-SERVICE-LICENCES.md](https://github.com/bevisalabs/FILia/blob/dev/docs/HOSTED-SERVICE-LICENCES.md).

| Source | Role | Files here | Licence | Default |
|---|---|---:|---|---|
| gen-synthetic | bad (+12 clean controls) | 210 | MIT OR Apache-2.0 (ours) | on |
| image-rs-bad (image-rs/image `tests/bad`, `tests/regression`) | bad | 28 | MIT OR Apache-2.0 | on |
| openimages-val (Open Images validation, `data/corpus-openimages-val.toml`) | clean | 2,500 | CC-BY-2.0, per image from the metadata CSV | on |
| pypi-archives (sdists and wheels, `data/corpus-pypi-archives.toml`) | clean | 282 | per archive, MIT/BSD/Apache-2.0/ISC/PSF only | on |
| format-corpus (openpreserve) | clean (+ edge cases) | 406 | CC0-1.0 | on |
| pngsuite (libpng `contrib/pngsuite`, `contrib/testpngs`) | clean; `crashers/` bad | 192 | PngSuite licence AND Libpng-2.0 | on |
| libjpeg-turbo-testimages | clean | 10 | IJG AND BSD-3-Clause | on |
| wuffs-testdata | clean (+ edge cases) | 188 | Apache-2.0 OR MIT | on |
| image-rs-images | clean | 456 | MIT OR Apache-2.0 | on |
| corkami-pocs | mixed: 51 bad, 182 edge cases | 233 | no licence for the repository (some files carry a "BSD Licence, Ange Albertini" header comment) | off |
| corkami-collisions | bad | 40 | no licence stated | off |
| cve-2023-4863-poc | bad | 2 | no licence stated | off |
| mei-fuzz (metadata-extractor-images `fuzzing/`, 40 of 5,843) | bad | 40 | custom "use however you wish" statement, not SPDX | off |
| mei-camera (metadata-extractor-images: real camera/phone JPEG, HEIC, MOV, MP4, RAW; file name = camera model) | clean | 483 | same custom statement | off |
| exif-samples | clean | 111 | only contributions are CC-BY-SA-4.0 | off |
| pdfjs-testpdfs (400 of pdf.js `test/pdfs`) | clean edge cases | 400 | per-file licence unknown | off |
| govdocs1-000 (GovDocs1 thread 000, PDFs and images) | clean | 335 | "freely redistributable to the best of our knowledge"; may contain malware | off |
| vision-unifi (VISION, 35 phones) | clean | – | CC-BY-SA-4.0 | off: **documented but unverified**, host not reachable from the build machine |
| malicious-pdf-sets (CIC-PDFMal2022, Contagio, MalwareBazaar) | bad | – | per dataset; real malware | off: not reachable here, needs a password-protected store |
| oss-fuzz-reproducers | bad | – | per project; no bulk download | off: documented only |

Every git source is pinned to a full commit id (fetched with `--depth 1 --filter=blob:none`,
hooks, LFS filters, symlinks and submodules off); every manifest item and the GovDocs1 ZIP
are pinned by SHA-256 (GovDocs1 also against its published SHA-1).

## 2. Fetching

```bash
uv sync --group dev
# default (openly licensed + generated): ~2 GB, a few minutes
uv run python -I -m corpus.fetch --corpus /home/user/corpus-data/corpus
# add sources with unclear licences for a local evaluation only
uv run python -I -m corpus.fetch --corpus /home/user/corpus-data/corpus \
    --include corkami-pocs corkami-collisions cve-2023-4863-poc mei-fuzz mei-camera \
              exif-samples pdfjs-testpdfs govdocs1-000
uv run python -I -m corpus.fetch --list           # the sources and why some are off
```

The corpus folder must be outside the repository (the fetcher refuses otherwise). Re-running
continues: finished sources are skipped (`--force` redoes one), downloads with the right hash
are kept, partial HTTP downloads resume. `--max-per-source N` gives a quick small corpus.

**The full clean set (~100,000 files).** The pieces scale independently:

- Open Images: `uv run python -I -m prep.openimages_manifest --subset train --n 60000
  --out data/corpus-openimages-train.toml --name corpus-openimages-train --work <untrusted dir>`
  and add a `manifest` source for it (≈ 18 GB; CC-BY-2.0 rows only).
- GovDocs1: add `zip-url` sources for more threads (`…/govdocs1/zipfiles/001.zip` …; about
  330 PDFs/images per thread of ~490 MB; take the SHA-1 from `zipfilelist-sha1.txt` and pin
  the SHA-256 with `--pin`). 30 threads give ≈ 10,000 PDFs. Off by default (licence, malware).
- VISION (the best phone data: native, WhatsApp and YouTube versions from 35 phones,
  CC-BY-SA-4.0): download `VISION_files.txt` from lesc.dinfo.unifi.it, build a manifest with
  SHA-256 per file (as `prep/openimages_manifest.py` does) and add a `manifest` source with
  `group = "dir"` so the phone model is the group.
- PyPI archives: `corpus/pypi_manifest.py --packages …` with a longer list (thousands of
  permissive packages are available).
- mei-camera: the whole repository is ~3,900 media files (set `include` wider).

## 3. Running the matrix

Build FILia into its own target folder, then:

```bash
# FILia with the command set of FILia PR #51 (`filia dev features --no-config --set …`), release build
(cd ../FILia && cargo build --release -p filia-cli); F=$PWD/../FILia/target/release/filia
uv run python -I -m eval.matrix --filia $F \
    --index /home/user/corpus-data/corpus/index.jsonl \
    --detect ../FILia/detect \
    --out /home/user/corpus-data/results/run3
# only the default-enabled sources
uv run python -I -m eval.matrix … --sources gen-synthetic image-rs-bad openimages-val pypi-archives \
    format-corpus pngsuite libjpeg-turbo-testimages wuffs-testdata image-rs-images --out …/run1-default
# with an openly licensed YARA rule set (ReversingLabs, MIT)
uv run python -I -m eval.yara_bundle --filia … --work /home/user/corpus-data/yara
uv run python -I -m eval.matrix … --models /home/user/corpus-data/yara/bundle-reversinglabs.tar \
    --models-manifest /home/user/corpus-data/yara/models-eval.toml --out …/run3-yara
# any other FILia setting (TOML value), e.g. content checks for every file, not only media
uv run python -I -m eval.matrix … --set 'inspect.scope="all"' --out …/run3-scope-all
```

It runs `filia dev features --no-config --set inspect.open_archives=true --set inspect.time_limit=120`
(`filia features` before FILia PR #51; that alias goes in FILia 0.3.0) in `--jobs` processes
(default: number of CPUs) on batches of files (large files first).
`--no-config` is always passed, so a `filia.toml` in the working folder cannot change the
results; the harness options map to FILia's configuration keys (`--rules` → `inspect.rules`,
`--models`/`--models-manifest` → `inspect.models`/`inspect.models_manifest`,
`--no-open-archives` → `inspect.open_archives=false`, `--time-limit` → `inspect.time_limit`), and
`--set KEY=VALUE` passes any other key. Rule severities come from
`filia rules list --no-config --set …` (same settings); the `severity` of every `dev features` line
is kept per file and checked against them (`severity_mismatches` in `matrix.json`, expected 0).
A failed batch is retried file by file so one crash costs one file, and results are appended to
`<out>/filia-results.jsonl`, so an interrupted run continues (changed files are inspected again).
`<out>/run-args.json` stamps the binary (path, size, modification time, `--version`) and the
arguments; a rebuilt FILia or other settings need a new `--out`. Output: `matrix.json`,
`matrix.md`, `files.jsonl` (per file: label, family, rules, components).

**Optional components: steganography.** The owner decided (17 December) that steganography
detection stays in scope: the stego model (M6, `train/m6_jpeg_stego.py`) is part of the model
bundle, but it is **optional and off by default in scans**, because it is slow. The matrix
treats it the same way: it is not one of the default components, and it is evaluated only when
enabled for a run — today with `--engine stego=stego-results.jsonl` (the model's verdicts run
outside FILia, one line per finding as below; component `stego`, stage `4-model (optional)`),
and once FILia runs the model itself, with the `--set` key that enables it. A stego run should
report its time per file next to its detections, since speed is why it is off by default.

**Extra engines** (ClamAV, the sandbox, a model run outside FILia) enter the same matrix with
`--engine NAME=results.jsonl`, one line per finding or per "inspected" mark:

```json
{"path": "gen-synthetic/polyglot/poly-jpg-zip.jpg", "rule": "Sanesecurity.Foxhole.Zip", "severity": "medium"}
{"sha256": "…", "rule": "sandbox:execve-blocked", "severity": "high", "component": "sandbox"}
{"path": "…", "inspected": true}
{"path": "…", "inspected": false, "why": "timeout"}
```

`eval/engines.py` converts ClamAV's `clamscan` output (`<path>: <sig> FOUND` → a finding,
`<path>: OK` → inspected) and the sandbox findings (FM-100…119) of a `filia scan` JSON result
with the sandbox on (`[sandbox] enabled = true`, or `filia scan --update RESULT`, formerly
`filia sandbox run`; commands in §8). The engine becomes a column
like FILia's components, with its own unique detections and false alarms.

## 4. Reading the numbers

- **Detection**: a finding of at least `--min-severity` (default **medium**) from that
  component on the file or on any file inside it (archive member, attachment, appended file).
  Low and info findings are listed per rule as "any severity" but do not count.
- **Components** (`eval/components.py`) come from the rule id: FILia-detect's category files
  give each category an id range, and each category belongs to one check of FILia's stages:
  `identify` (disguised, stage 1), `structure` (appended, structure, embedded), `bitstream`
  (FM-090…099), `containers`, `pdf` (stage 2), `text-rules` (code, file-name regexes),
  `names` (FN-*), `yara` (FM-080, stage 3), `tree-model` (stage 4, later), `sandbox` and other
  engines (extra results).
- **Unique detections**: bad files that this component detects and **no other component**
  does. This is the number that says what is lost if the component goes. A component with
  many detections but no unique ones is redundant on this corpus.
- **False alarms per 100k clean**: clean files with a detection, divided by the clean files,
  times 100,000. With a few thousand clean files one false alarm is already ~20 per 100k, so
  the table also gives a 95% upper bound (rule of three for zero, Wilson otherwise). The
  release gate in `docs/PLAN.md` is ≤ 10 per 100k; that can only be shown with ≥ 30,000 clean
  files of the relevant type.
- **Recall per family**: share of a family's bad files detected. Generated families are
  templates, so 100% means "every template", not "every attack"; real-world families
  (corkami, crash reproducers) say more about generalisation. Small families (n < 10) are
  anecdotes.
- **Clean ≠ harmless**: a PDF in GovDocs1 or the pdf.js tests can really carry JavaScript or
  attachments; FILia reports active content on purpose, so PDF "false alarms" are partly
  correct findings on benign files. Read them per rule and per source.
- **Not inspected**: files with no result from FILia (crash, timeout); FM-024 (stopped at a
  guard) and FM-066 (not fully checked) are counted separately as coverage gaps.

## 5. First result (small scale)

**Small scale only: 5,916 files, of which 5,532 clean** (4,021 from default-enabled sources) —
far below the 100,000 of the spec, so every false-alarm rate below has a wide interval. Bad set:
384 files (251 from default-enabled sources). Medium and above.

Two runs, same corpus index, same numbers:

- **run3 (current)**: FILia 0.2.0, branch `claude/project-thread-ji0w1j` at **96d1c96** (the
  config-file CLI), release build, FILia-detect c349d6f (filia-media 2026.12.3, filia-names
  2026.12.1); `filia features --no-config --set inspect.open_archives=true --set
  inspect.time_limit=120`. 5,916 files in 50 s on 4 cores. Every file got the same rules as in
  run1 (0 files differ), and the `severity` of every `features` line agrees with
  `filia rules list` (0 mismatches).
- run1: FILia 0.1.5, `origin/inspection-stages` at 0592d0d, same FILia-detect,
  `--open-archives --time-limit 120`; 32 s (73 s with the YARA set).

Not inspected: 0 files (no crash, no timeout); FM-024: 0; FM-066: 1 bad, 2 clean.

**What a default scan reports (content scope "media").** `filia features` (now `filia dev features`) checks the content of
every file, so the matrix measures FILia as with `inspect.scope = "all"`. For comparison,
`filia inspect --no-config --set inspect.open_archives=true --json` (now `filia scan … --json-lines`) over the same folder (default
scope "media": photos, videos, PDFs and archives recognised by extension *or* content, other
files by name only) detects **231 of 384 bad files and 185 of 5,532 clean files** (features:
232 and 189). The difference is 4 GovDocs1 PostScript files (FM-040, clean) and one RIFF crash
reproducer (`mei-fuzz`, FM-020/FM-023), checked by name only under the media scope. The
PyPI false alarms stay: archives are in scope and their members are checked by content.
Coverage per `inspect` (`coverage.level`): 98 indexed files only partly checked (85 clean,
13 bad), no file not inspected.

### All fetched sources (5,916 files: 384 bad, 5,532 clean)

| Component | Detections (bad) | Unique | Recall | False alarms | per 100k clean | 95% upper |
|---|---:|---:|---:|---:|---:|---:|
| pdf | 73 | 72 | 19% | 85 | 1,537 | 1,896 |
| structure | 68 | 58 | 18% | 23 | 416 | 623 |
| containers | 29 | 28 | 8% | 9 | 163 | 309 |
| text-rules | 26 | 11 | 7% | 83 | 1,500 | 1,856 |
| bitstream | 23 | 22 | 6% | 2 | 36 | 132 |
| names | 19 | 17 | 5% | 0 | 0 | 54 |
| identify | 11 | 7 | 3% | 2 | 36 | 132 |
| yara (ReversingLabs, 310 rule files) | 0 | 0 | 0% | 0 | 0 | 54 |
| **all FILia** | **232** | | **60%** | **189** | **3,416** | 3,928 |

### Default-enabled sources only (4,272 files: 251 bad, 4,021 clean)

| Component | Detections (bad) | Unique | Recall | False alarms | per 100k clean |
|---|---:|---:|---:|---:|---:|
| pdf | 62 | 61 | 25% | 31 | 771 |
| structure | 41 | 32 | 16% | 5 | 124 |
| containers | 29 | 28 | 12% | 7 | 174 |
| text-rules | 24 | 9 | 10% | 68 | 1,691 |
| names | 19 | 17 | 8% | 0 | 0 |
| bitstream | 16 | 16 | 6% | 0 | 0 |
| identify | 11 | 7 | 4% | 2 | 50 |
| **all FILia** | **186** | | **74%** | **102** | **2,537** |

### Recall per family (all sources, all FILia)

100%: archive-absolute (6), archive-hardlink (4), archive-symlink (6), name-trick (20),
pdf-launch (7), pdf-obfuscated-name (4), pdf-objstm-hidden (4), pdf-xfa-richmedia (2).
88% archive-traversal (8), 86% pdf-embedded-file (7), 85% wrong-extension (13), 75%
archive-symlink-chain (4), malformed-media (24), metadata-code (8), 73% pdf-javascript (60;
100% of the generated ones, 16 corkami JS PDFs missed), 67% appended-payload (18), 51%
fuzz-crash-reproducer (93), 50% pdf-action (4), 42% pdf-shadow-content (12), 40% zip-bomb (5),
38% polyglot (24), 18% collision-polyglot (40), 0% embedded-in-metadata (6), pdf-exfiltration
(3), cve-poc (2: the libwebp CVE-2023-4863 files; FILia has no WebP bitstream check).

### False alarms per clean source (medium and above)

- **Open Images (2,500 photos): 0 findings at any severity.** These are CVDF re-encodes, so
  they say little about camera originals.
- **Camera originals (mei-camera, 422 files after removing the repository's bug-report
  files): 15 files (3.6%)**: structure 9 (FM-020 length beyond data: Canon PowerShot S30,
  HP PhotoSmart C812, Canon EOS-1DS, Nokia 6.1 MP4, two GPS MOV/MP4 …), text-rules 7
  (FM-042 "PHP" in Olympus ORF and Nikon D300 TIFF, FM-011/FM-043 scripts in Kodak ProBack,
  Olympus C4040Z/C860L maker notes), bitstream 1.
- **PyPI archives (282): text-rules 62 (22%)**: FM-040/041/043 fire on ordinary source code
  inside opened archives (shell commands, `system(`, `<script>` in `.py`, `.js`, docs).
  Containers 4 (FM-063 path findings and an FM-062 bomb finding on real wheels/sdists),
  identify 2 (FM-004).
- **PDFs** (format-corpus, GovDocs1, pdf.js tests): pdf 84 files, mostly FM-078 encrypted (38),
  FM-070 JavaScript (28) and FM-073 attachments (23). These are real active content in benign
  documents; the medium/high severity is a policy choice, not a parser error.
- PngSuite/libpng, libjpeg-turbo, wuffs, image-rs conformance images: 0–6 files each.

### The bets

**Bitstream checks (FM-090…092).** Bad set: 23 files, **22 found by no other component**
(13 of 24 malformed-media, 6 collision-polyglots, 1 crash reproducer; FM-092 3 files).
Clean: **2 of 5,532** (36 per 100k, upper bound 132): one real camera JPEG (Samsung
SM-G950F Galaxy S8: "sequential scan with spectral range 0..0") and one corkami PNG test file
(first chunk not IHDR); FM-091 (low) fires on 2 clean files. On camera originals: 1 of 422.
Verdict so far: the checks add unique detections at a low false-alarm rate, but the Galaxy S8
case shows a real encoder writing a value the check rejects. Before a decision: fix or
downgrade that case, and measure on ≥ 30,000 camera originals (VISION + more mei-camera) to
show ≤ 10 per 100k.

**YARA.** ReversingLabs' MIT rule set (310 files, compiled by FILia's yara-x via
`filia models bundle --manifest`, now `filia bundle prepare --manifest`): **0 detections, 0 false alarms**, and 2.3× the scan time.
Malware-family signatures do not match crafted media attacks; this corpus has no real
malware. Not decidable here: it needs the real-malware sources (off by default) and other rule
sets (signature-base is DRL-1.1, YARA-Rules GPL-2.0: both may be tested; listed in FILia's
HOSTED-SERVICE-LICENCES.md). ClamAV was not
run (not installed here); its results enter through `--engine clamav=…`.

**Sandbox.** Not measurable yet: FILia has no stage 5. Its results enter through
`--engine sandbox=…`; the 46 crash reproducers and 33 collision polyglots no component detects
are the first place to look for unique sandbox detections.

**Tree model vs rules (M3).** `train.m3_structure` on the same index and FILia build (run3),
features from `filia features --no-config --set inspect.open_archives=true`, LightGBM, 200 trees,
clean files in 5 folds by group (2,884 clean groups), each of the 25 bad families left out in
turn:

| Split | Model recall at FPR 1e-3 | Rules recall (≥ medium) | Files only the model finds | AUC |
|---|---:|---:|---:|---:|
| leave-one-family-out (all 384 bad files) | **2.3%** | 60.4% | 0 | 0.71–1.00 per family |
| known families (grouped 5-fold) | 15.9% | 60.4% | 3 | 0.88 |

FPR 1e-4 is **not measurable** here (5,532 clean files; it needs ≥ 10,000): the script reports no
recall at 1e-4 (at zero observed false alarms the model finds 0.3% of the left-out families).
The rules themselves are at 3.4% FPR on these clean files (189 of 5,532), so "rules or model
within the same budget" is undefined at 1e-3. Reading: on unseen families the tree model ranks
bad files well (AUC ≥ 0.95 for 13 of 25 families) but cannot reach a usable false-alarm rate, and it
finds no file the rules miss. This says nothing yet about 1e-4 at full scale; it is the run the
KVM machine repeats on the 100k clean set (§8). Its findings will appear as component
`tree-model` (rule ids `ML-*`) once FILia runs it.

Note: 7 files (e.g. `mei-camera/jpg/LG G3.jpg`) carry an extra column
`signal.trailing:padding` that FILia emits only when it fires (the signal is missing from
FILia's `vocab::SIGNALS`; a debug build panics on it). `train.m3_structure` fills such signal
counts with 0 and records them as `filled_signal_columns`.

**Steganography (optional).** Not run: the stego model is optional and off by default in scans
(§3, "Optional components"); its results enter with `--engine stego=…` when evaluated.

### What the first run shows beyond the bets

- Unique detections are high for every component (each check covers its own families), so no
  component is redundant yet; `text-rules` has the fewest unique detections (11) and the most
  false alarms (83, mostly inside archives of source code).
- Programs appended **behind a few junk bytes** are only FM-013 (low); right after the end
  marker they are FM-010 (high). Programs and archives inside JPEG APP2 segments and private
  PNG chunks are not found at all (embedded-in-metadata 0/6).
- A ZIP appended to a PDF, a PDF appended to a JPEG and the GIF/JS polyglot get no medium
  finding. Nested and multi-member zip bombs (8 × 40 MiB, 8 × 35 MiB) stay below FILia's
  per-member threshold.
- **PDFs whose `%PDF-` header is not at byte 0 are not identified as PDF** (detected type
  empty, or HTML), so no PDF check runs: 16 of the 20 corkami JavaScript PDFs start with a
  comment line before `%PDF-1.4` (readers accept the header anywhere in the first 1,024 bytes)
  and get no finding at all, e.g. `pdf/js-eval.pdf` with an `/OpenAction` JavaScript in the
  trailer. This is the largest single miss in the PDF families and an easy target for an
  attacker.

## 6. Gaps in FILia's output found on the way

FILia was not changed by this work; these are what a harness has to work around. Status as of
FILia 96d1c96 (config-file CLI):

1. **Severity per line — fixed.** Every `filia dev features` line has `severity` (highest severity
   of the rules that fired on it); the matrix checks it against `filia rules list` (0
   mismatches). `filia inspect --json` (now `filia scan --json-lines`) exists (one line per file with findings: rule,
   severity, title, detail, offset). **Still open:** `features` has no detail or offset per
   finding, and `filia rules list` is text only (no JSON), so per-rule severities are parsed
   from text.
2. **No component, category or stage in any output — open.** The harness still maps rule ids to
   categories with FILia-detect's id ranges. (`inspect --json` lists the *stages that ran* per
   file in `coverage.stages`, not the stage of a finding.)
3. **All YARA rule sets collapse into FM-080 — open** for `features` (no detail text); in
   `inspect --json` the matching rule set is only in the free-text `detail`.
4. **Content scope — fixed in `inspect`/`scan`, open in `features`.** `inspect.scope = "media"`
   (default) now recognises photos, videos, PDFs and archives by content as well as by
   extension. `filia dev features` ignores `inspect.scope` and checks the content of every file, so
   the matrix measures FILia as with `scope = "all"`; §5 compares it with a default `inspect`
   run (231 vs 232 bad, 185 vs 189 clean detected).
5. **Per-file coverage — fixed in `inspect`, open in `features`.** `inspect --json` has a
   `coverage` field (`level` full / partial / name_only / none, the stages that ran, the
   content type) and a summary line. `features` lines have no coverage field, and `inspect`
   prints no line for a file that was fully checked and clean, so a harness still cannot tell
   "checked, clean" from "type not identified" (190 files here) from one output.
6. **Feature columns are not a fixed set — new.** A signal outside FILia's `vocab::SIGNALS`
   (`trailing:padding`, all-zero or all-0xFF data after the image end) gets a column only when
   it fires, so 7 files have 277 columns instead of 276; a **debug build panics** on these files
   (`signal trailing:padding is missing in vocab::SIGNALS`). `train.m3_structure` fills the
   missing count with 0; FILia should add the signal to its vocabulary.
7. **Single-threaded `features` — open**; the harness runs several processes (fine for 4 cores).
8. Archives are opened only with `inspect.open_archives = true` (off by default in FILia); the
   matrix sets it, so container results describe the opt-in configuration.
9. **Steganography is not run by FILia yet** (no configuration key); the optional stego model's
   results enter as an extra engine (§3).

## 7. Limits of this first run

- Clean set 5,532 files, not 100,000; no VISION; camera originals only 422 (custom-licence
  source, off by default). Every per-100k rate is ±several hundred.
- The bad set is mostly generated (198 of 384); real-world bad files come from sources with
  unclear licences (off by default). No real malware.
- Some "clean" sources contain parser regression files (labelled `clean-edgecase` where they
  could be recognised) and GovDocs1 can contain malware.

## 8. Tests to run on a KVM machine / at full scale

Everything above ran on a 4-core build machine without KVM, on 5,532 clean files. These runs
decide the bets; run them on a machine with KVM (for the sandbox's VM per run), ≥ 16 cores,
≥ 300 GB free disk. FILia must be able to scan **offline**: the runs below download only the
corpus (and once the sandbox image); FILia itself never fetches anything at scan time. The
corpus, results and features stay outside the repository and are never committed. Run Python
with `-I`; corpus files are untrusted data. Write the results into §5 (new subsection per run,
labelled with corpus size and FILia commit) and into FILia TESTING.md part KD.

Setup (repos side by side; `$C` corpus, `$R` results, both outside the repositories):

```bash
git clone https://github.com/mrwiora/filia-detect-train.git
git clone --recurse-submodules -b dev https://github.com/mrwiora/FILia.git
(cd FILia && cargo build --release -p filia-cli); F=$PWD/FILia/target/release/filia
cd filia-detect-train && uv sync --frozen --group dev --group cpu --group prep
C=/srv/filia-corpus; R=/srv/filia-results; W=/srv/filia-work; mkdir -p $C $R $W
git -C ../FILia log --oneline -1          # the FILia commit to put next to every number
```

**K1. Full corpus (~100,000 clean).** Default and local-evaluation sources first, then the large
clean pieces of §2. Additional sources go into a copy of `sources.toml` outside the repository
(`--sources`), so nothing with an unclear licence lands in git:

```bash
uv run python -I -m corpus.fetch --corpus $C --include corkami-pocs corkami-collisions \
    cve-2023-4863-poc mei-fuzz mei-camera exif-samples pdfjs-testpdfs govdocs1-000
# 60,000 Open Images train photos (CC-BY-2.0 rows only, ~18 GB); the manifest is written outside git
uv run python -I -m prep.openimages_manifest --subset train --n 60000 \
    --out $W/corpus-openimages-train.toml --name corpus-openimages-train --work $W/oi-untrusted
cp corpus/sources.toml $W/sources-full.toml
#   append to $W/sources-full.toml: a "manifest" source with manifest = "<absolute path of
#   $W/corpus-openimages-train.toml>" (copy the openimages-val entry, id openimages-train); zip-url sources govdocs1-001 … -030
#   (copy govdocs1-000, take each SHA-1 from zipfilelist-sha1.txt, leave sha256 empty and pass
#   --pin once); mei-camera with the include globs widened to the whole repository; VISION as a
#   manifest source with group = "dir" if lesc.dinfo.unifi.it is reachable (§2)
uv run python -I -m corpus.fetch --corpus $C --sources $W/sources-full.toml --pin \
    --include corkami-pocs corkami-collisions cve-2023-4863-poc mei-fuzz mei-camera exif-samples \
              pdfjs-testpdfs govdocs1-000 govdocs1-001 …   # every added id
jq -s 'group_by(.label) | map({label: .[0].label, n: length})' $C/index.jsonl
```

Expected: ≥ 100,000 clean files (≥ 30,000 camera originals or re-encodes for the bitstream bet,
≥ 10,000 PDFs), every file with a licence and a SHA-256 in `index.jsonl`.

**K2. Detection matrix (static FILia).** About 15–30 min on 16 cores.

```bash
uv run python -I -m eval.matrix --filia $F --index $C/index.jsonl --detect ../FILia/detect \
    --out $R/k2 --title "FILia detection matrix (full corpus, FILia <commit>)"
uv run python -I -m eval.matrix --filia $F --index $C/index.jsonl --detect ../FILia/detect \
    --sources <the default-enabled ids, §3> --out $R/k2-default
# what a default scan reports (content scope "media"; the matrix measures scope "all", §6.4)
# (`scan --json-lines` is the former `inspect --json`; no result file unless -o; paths may be absolute)
$F scan --no-config --set inspect.open_archives=true --set inspect.time_limit=120 --json-lines $C > $R/k2-inspect.jsonl
```

Decides: D1–D3 of TESTING.md. Per component: unique detections (none → removal candidate) and
false alarms per 100k with the 95% upper bound; the release gate is ≤ 10 per 100k, now
measurable. **Bitstream bet**: FM-090…092 on camera originals ≤ 10 per 100k → keep, else
downgrade or fix the encoder cases it hits. `severity_mismatches` in `matrix.json` must be 0.

**K3. YARA (optional third-party rule sets).**

```bash
uv run python -I -m eval.yara_bundle --filia $F --work $W/yara
uv run python -I -m eval.matrix --filia $F --index $C/index.jsonl --detect ../FILia/detect \
    --models $W/yara/bundle-reversinglabs.tar --models-manifest $W/yara/models-eval.toml --out $R/k3-yara
```

Decides: whether YARA has unique detections worth its scan time (report both). Needs real
malware (password-protected store, §1 "malicious-pdf-sets") to say anything; without it record
"not decidable".

**K4. ClamAV (extra engine).** Offline after `freshclam` once:

```bash
sudo apt-get install -y clamav && sudo freshclam
clamscan --no-summary -r --scan-archive=yes $C > $R/clamscan.txt
uv run python -I -m eval.engines clamav --corpus $C $R/clamscan.txt > $R/clamav.jsonl
uv run python -I -m eval.matrix --filia $F --index $C/index.jsonl --detect ../FILia/detect \
    --out $R/k2 --engine clamav=$R/clamav.jsonl          # reuses K2's cache
```

Decides: whether ClamAV finds anything FILia does not (unique detections) at an acceptable false
alarm rate — an input for recommending it next to FILia, not for bundling it.

**K5. Sandbox (needs KVM: Kata Containers, a VM per run).** On the bad set and a clean sample:

```bash
$F bundle check --no-config --set sandbox.enabled=true     # expect: engine found, runtime kata (VM per run)
$F bundle prepare --no-config --set sandbox.enabled=true   # once, online (builds the image); every run after is offline
$F scan --no-config --set inspect.enabled=true --set inspect.open_archives=true \
    --set sandbox.enabled=true --set 'sandbox.select="all"' -o $R/k5-scan.json $C/<bad + 5k clean sample>
uv run python -I -m eval.engines filia-sandbox --corpus $C --all-opened $R/k5-scan.json > $R/sandbox.jsonl
uv run python -I -m eval.matrix --filia $F --index $C/index.jsonl --detect ../FILia/detect \
    --out $R/k2 --engine sandbox=$R/sandbox.jsonl --engine clamav=$R/clamav.jsonl
```

Decides: D4 — sandbox findings (FM-100…119) on bad files the static stages miss (start with the
46 crash reproducers and 33 collision polyglots no component detects), and its false alarms on
clean files; time per file. Few unique detections → the sandbox stays an opt-in add-on.

**K6. M3 tree model at 1e-4.**

```bash
uv run --group cpu python -I -m train.m3_structure --index $C/index.jsonl --filia $F \
    --features-out $R/m3/features.jsonl --out $R/m3
```

Decides: D5 — leave-one-family-out model recall at FPR 1e-4 (now measurable with ≥ 10,000
clean) minus the rules' recall, files only the model finds, and "rules or model" within the
same budget. The model ships only if it beats the rules alone at 1e-4 on left-out families
(≥ 70 % target in PLAN.md); otherwise record "does not ship".

**K7. Steganography (optional component, off by default in scans).** Only if the stego model
(M6) has been trained (TESTING.md part F): score the photos of the corpus with it outside FILia,
write one engine line per flagged file (`{"path": …, "rule": "stego:<method>", "severity":
"medium"}`, plus `{"path": …, "inspected": true}` for every scored file), and add
`--engine stego=$R/stego.jsonl`. Report detections, false alarms per 100k **and seconds per
file**: it stays off by default; the numbers decide whether it is worth offering at all (D6).

## 9. Evaluation stego made with real tools (M6)

M6 trains on stego **simulated** by conseal (J-UNIWARD, UERD, nsF5 in `prep/stego.py`). People
use real programs, which leave other traces (Steghide swaps coefficient pairs, OutGuess corrects
the histogram, F5 and jsteg re-encode with their own encoders). `eval/stego_tools.py` runs those
programs on our own covers to measure M6 honestly and to give a baseline for later comparison.

**Status: evaluation only.** The output goes into the test split only; do not train shipped
weights on it without an owner decision (research report "JPEG steganography techniques
detection and test data", M4). The tools are used **only at data-preparation time, inside the
container**: they are never shipped with FILia, linked into it, vendored, or committed (no
binaries, no sources, no images, no messages in git). Running a GPL program to make data does
not put the data under the GPL.

### Tools

| Tool | Version (pin) | Licence | What it does | Matched cover |
|---|---|---|---|---|
| Steghide | 0.5.1 with Debian patches 0.5.1-15 (orig + debian tarballs, SHA-256) | GPL-2.0-or-later | swaps DCT coefficient pairs (graph matching), keeps first-order statistics; Rijndael-encrypted, zlib-compressed message | the cover (in place) |
| OutGuess | 0.4 (Debian orig tarball, SHA-256; Debian's `--with-generic-jconfig`) | BSD-4-Clause | LSBs on a key-driven random walk, then corrects the histogram; decodes and re-encodes at QF 75 | `djpeg \| cjpeg -quality 75` (reproduces OutGuess's re-encode; on a test photo the files differ only in the ~1,000 coefficients OutGuess changed) |
| F5 | Westfeld's Java code, `matthewgao/F5-steganography` @ d08b5f8 (SHA-256) | GPL-2.0 (+ IJG/Weeks encoder terms) | decrements absolute values with matrix encoding; decodes and re-encodes at QF 80 with its own encoder (file signature) | F5 without a message (same encoder) |
| JPHide/JPSeek | 0.3, `h3xx/jphs` @ 33a11e1 (SHA-256), statically linked to its bundled IJG jpeg-8a | GPL-3.0 | Blowfish-driven pseudo-random LSB changes; in place; changes several thousand coefficients even for a tiny message | the cover (in place) |
| jsteg | v1.1.0, `lukechampine/jsteg` (SHA-256; Go modules checked against `go.sum`) | MIT | sequential LSB of coefficients ∉ {0, 1}, luminance only; decodes and re-encodes at QF 75 | `jsteg-cover`: jsteg's encoder with no message (`tools/stego-gen/jsteg-cover.go`) |

Pins: base image by digest, apt packages from one `snapshot.debian.org` date, every source
archive by SHA-256 (the build fails on a mismatch); `/opt/stego/versions.tsv` in the image
and `summary.json` of every run record versions, licences, sources and the image id. Two
small changes to upstream code, both build-only: F5's encoder extends `java.awt.Canvas`
instead of `Frame` (a Frame needs a display; it only owns a `MediaTracker`), and F5's stale
demo `james/Jpeg.java` is not compiled.

Left out: **Aletheia's simulators** (its JPEG simulators duplicate conseal's; its Octave/Matlab
code is under separate licences and fetched at run time); **HILL, MiPOD, S-UNIWARD, WOW**
(spatial methods, not JPEG-domain; conseal's JPEG methods J-MiPOD, F5, EBS, LSB belong in
`prep/stego.py` instead); **OpenStego** and most app tools (write PNG); **PixelKnot** (Android
app; the F5 algorithm is covered by F5); **stegseek** (a Steghide cracker, not an embedder; it
could serve as an extra oracle later).

### How it runs

```bash
docker build -t fdt-stego-gen:2 tools/stego-gen     # a few minutes, ~440 MB, local only
```

For every cover and tool the generator draws a ratio from `--ratios` (default 0.01, 0.02,
0.05, 0.1, 0.2 bits per non-zero AC coefficient, all components; the unit `prep/stego.py`
uses), writes `ratio × nzAC / 8` random bytes and, where the tool takes one, a random
20-character passphrase. All of it derives from (`--seed`, cover id, tool); messages and
passphrases are not stored, the index keeps the passphrase's SHA-256, the message length and
the seed. Batches of covers run in containers with `--network=none`, the caller's non-root
uid (never root), read-only root, no capabilities, `no-new-privileges`, memory/CPU/pid limits
and `--timeout` seconds per tool run. Then every message is extracted again with the same tool
and passphrase and compared byte for byte (`--verify-fraction`, default 1.0). A file that does
not round-trip, a capacity error or a timeout goes to `failures.jsonl` and the run goes on.
OutGuess and JPHide refuse greyscale JPEGs (all `prep.covers` tiles are greyscale): reported as
`unsupported_greyscale`; they are exercised on the full-size colour photos. Output bytes are
reproducible except Steghide's (it draws from `/dev/urandom`); the index has every file's
SHA-256.

**Message kinds and key modes** (for the extraction prototype, [STEGO-EXTRACTION.md](STEGO-EXTRACTION.md)):
`--messages random,text,png,zip,openssl,gpg,aes-raw` draws one kind per cover and tool (plain
UTF-8 text, a small PNG or ZIP, the text encrypted with `openssl enc` (`Salted__` header), GPG
symmetric, or raw AES-CTR without any header; the encrypted kinds need `openssl`/`gpg` on the
host), and `--key-modes user,nokey,noenc` draws whether the tool gets a random passphrase, none
at all (its built-in default: Steghide's empty passphrase, OutGuess "Default key", F5 "abc123";
JPHide refuses an empty one and jsteg has none) or, for Steghide, a passphrase with `-e none`.
The defaults (`random`, `user`) reproduce earlier runs exactly. Every row records
`message_kind`, `key_mode` and the message's SHA-256 (`payload_sha256`), never the message.
The container image is `fdt-stego-gen:2` (`stego-run` gained the `embed-nokey`,
`extract-nokey` and `embed-noenc` actions; the tools are unchanged).

Two inputs, one per output directory:

- `--covers WORK`: the tiles `prep.covers` wrote (default `--splits test`, so nothing M6 saw).
- `--images RAW`: the full-size JPEGs `prep.fetch` downloaded. Their split is computed as
  `prep.covers` does, so pass the same `--prep-seed` and `--eval-only-families` as the prep run;
  only images whose tiles are in `--splits` are used. Real tools work on whole files, so this is
  the realistic case. `--crop 256` also cuts one 256 × 256 luminance window (same place in the
  cover, its stego files and matched covers) out of the DCT coefficients **without
  re-compression**, so the changes stay exact; windows with no changed coefficient are dropped
  (jsteg writes from the top left) and `changed_coefficients` is recorded per crop.

Output: `covers/<split>/<id>.jpg`, `covers/<split>/<id>~<tool>.jpg` (matched covers),
`stego/<tool>/<split>/<id>.jpg`, `covers.jsonl`, `stego.jsonl` (cover id, tool, tool version,
payload bytes, ratio, bpnzAC, passphrase SHA-256, seed, SHA-256, verified, seconds),
`failures.jsonl`, `summary.json` (per tool: ok, failures by kind, ok/failed per ratio). This is
the layout `prep.shards` reads; `--allow-incomplete` keeps covers on which some tool failed:

```bash
ROOT=/data/fdt; W=$ROOT/work/v1-256           # the prep run's work dir and raw dir
uv run --frozen --group prep python -I -m eval.stego_tools --covers $W --out $ROOT/eval/rt-tiles
uv run --frozen --group prep python -I -m prep.shards --work $ROOT/eval/rt-tiles \
    --out $ROOT/datasets/v1-256-realtools-tiles --allow-incomplete
uv run --frozen --group prep python -I -m eval.stego_tools --images $ROOT/untrusted/raw \
    --eval-only-families "$FDT_EVAL_ONLY_FAMILIES" --crop 256 --out $ROOT/eval/rt-full
uv run --frozen --group prep python -I -m prep.shards --work $ROOT/eval/rt-full/crops \
    --out $ROOT/datasets/v1-256-realtools-crops --allow-incomplete
```

Both datasets hold only the test split, with classes `cover` plus the tool names. M6's classes
differ, so score them as binary (stego = 1 − P(cover)), with each tool's stego against its
**matched** cover, at the release gate's false-alarm rate; an M6 scoring script for a foreign
dataset is still to be written. Throughput on the 10-vCPU test machine (`--jobs 4`): 24 tiles
× 5 tools in 33 s, 8 Open Images photos × 5 tools (with crops) in 20 s; F5's JVM start
(~1–3 s per call, three calls per file) dominates, so a few thousand covers take well under an
hour on a 32-vCPU prep instance.

First check (18 December, smoke tiles + 8 starter photos, all ratios, everything verified):
Steghide 24/24 tiles and 8/8 photos, F5 24/24 and 8/8, jsteg 21/24 and 6/8 (failures: 0.2
bpnzAC exceeds its capacity), JPHide 8/8 photos, OutGuess 5/8 photos (failures at 0.05–0.2:
OutGuess's capacity is only a few percent of the usable bits). No round-trip mismatches. These
are tooling checks, not results.
