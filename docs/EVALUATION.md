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
  FILia model bundle with an openly licensed YARA rule set for the YARA bet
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
Only generated content and openly licensed sources are enabled by default; anything with an
unclear licence is off and says why. Turning a source on with `--include` is for a local
evaluation on your own machine; never redistribute those files.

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
uv run python -I -m eval.matrix --filia /home/user/target-eval/release/filia \
    --index /home/user/corpus-data/corpus/index.jsonl \
    --detect <FILia-detect checkout at FILia's pinned commit> \
    --out /home/user/corpus-data/results/run1
# only the default-enabled sources
uv run python -I -m eval.matrix … --sources gen-synthetic image-rs-bad openimages-val pypi-archives \
    format-corpus pngsuite libjpeg-turbo-testimages wuffs-testdata image-rs-images --out …/run1-default
# with an openly licensed YARA rule set (ReversingLabs, MIT)
uv run python -I -m eval.yara_bundle --filia … --work /home/user/corpus-data/yara
uv run python -I -m eval.matrix … --models /home/user/corpus-data/yara/bundle-reversinglabs.tar \
    --models-manifest /home/user/corpus-data/yara/models-eval.toml --out …/run2-yara
```

It runs `filia features --jsonl --open-archives --time-limit 120` in `--jobs` processes
(default: number of CPUs) on batches of files (large files first), retries a failed batch file
by file so one crash costs one file, and appends results to `<out>/filia-results.jsonl`, so an
interrupted run continues (changed files are inspected again; another FILia or other arguments
need a new `--out`). Output: `matrix.json`, `matrix.md`, `files.jsonl` (per file: label,
family, rules, components).

**Extra engines** (ClamAV, the sandbox, a model run outside FILia) enter the same matrix with
`--engine NAME=results.jsonl`, one line per finding or per "inspected" mark:

```json
{"path": "gen-synthetic/polyglot/poly-jpg-zip.jpg", "rule": "Sanesecurity.Foxhole.Zip", "severity": "medium"}
{"sha256": "…", "rule": "sandbox:execve-blocked", "severity": "high", "component": "sandbox"}
{"path": "…", "inspected": true}
{"path": "…", "inspected": false, "why": "timeout"}
```

For ClamAV, `clamscan --no-summary -r <corpus>` output converts line by line
(`<path>: <sig> FOUND` → a finding, `<path>: OK` → inspected). The engine becomes a column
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

**Clean set: 5,532 files** (4,021 from default-enabled sources) — far below the 100,000 of
the spec, so every false-alarm rate below has a wide interval. Bad set: 384 files (251 from
default-enabled sources). FILia 0.1.5, `origin/inspection-stages` at 0592d0d with
FILia-detect c349d6f (filia-media 2026.12.3, filia-names 2026.12.1), `--open-archives
--time-limit 120`, medium and above. 5,916 files took 32 s on 4 cores (73 s with the YARA set).
Not inspected: 0 files (no crash, no timeout); FM-024: 0; FM-066: 1 bad, 2 clean.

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
`filia models bundle --manifest`): **0 detections, 0 false alarms**, and 2.3× the scan time.
Malware-family signatures do not match crafted media attacks; this corpus has no real
malware. Not decidable here: it needs the real-malware sources (off by default) and other rule
sets (signature-base is DRL-1.1, YARA-Rules GPL-2.0: licence review first). ClamAV was not
run (not installed here); its results enter through `--engine clamav=…`.

**Sandbox.** Not measurable yet: FILia has no stage 5. Its results enter through
`--engine sandbox=…`; the 46 crash reproducers and 33 collision polyglots no component detects
are the first place to look for unique sandbox detections.

**Tree model vs rules.** Handled separately; it trains on this index with grouped splits and
its findings will appear as component `tree-model` (rule ids `ML-*`).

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

FILia was not changed; these are what a harness has to work around.

1. **`filia features` has rule ids but no severity, detail or offset**; severities come from
   `filia rules`, which is text only (no JSON). `filia inspect` has no JSON output at all;
   `filia scan --inspect -o x.json` has JSON findings with severity but also runs the duplicate
   finder and inspects content only by extension.
2. **No component, category or stage in any output.** The harness maps rule ids to categories
   with FILia-detect's id ranges; a `category` (and `stage`) field per finding would remove
   that coupling.
3. **All YARA rule sets collapse into FM-080.** Which rule set and rule matched is only in the
   detail text, which `features` does not print, so per-rule-set value cannot be measured.
4. **`features` checks the content of every file**, while `scan`/`inspect` check content only
   for photo, video, PDF and archive extensions (unless `--all-files`). The matrix therefore
   measures FILia as with `--all-files`; there is no "inspected: yes/no" or scope field.
5. **No per-file "inspected" status** beyond a missing line: a file whose content type is not
   identified (190 here) is indistinguishable from one that was fully checked and clean.
6. **Single-threaded `features`**: the harness runs several processes; fine for 4 cores.
7. Archives are opened only with `--open-archives` (off by default in FILia); the matrix uses
   it, so container results describe the opt-in configuration.

## 7. Limits of this first run

- Clean set 5,532 files, not 100,000; no VISION; camera originals only 422 (custom-licence
  source, off by default). Every per-100k rate is ±several hundred.
- The bad set is mostly generated (198 of 384); real-world bad files come from sources with
  unclear licences (off by default). No real malware.
- Some "clean" sources contain parser regression files (labelled `clean-edgecase` where they
  could be recognised) and GovDocs1 can contain malware.
