# Stego extraction prototype: attribute → extract → characterise → show

Status: prototype in Python (`eval/extract/`), evaluation only, measured on ground truth made
with the real tools. Goal (owner, 21 Dec 2026): not only *detect* steganography, but say
**which tool**, **get the hidden bytes out where that is possible without the user's secret**,
say **whether they are encrypted** and **show them safely**. §9 is the design for the later
Rust port into FILia. Background: the M6 report (`reports/M6 explainability localisation and
payload.md`, §3 attribution, §4 meaning, §5 presentation) and
`docs/research/JPEG steganography techniques detection and test data.md` in FILia.

**Nothing here guesses passwords.** Only keyless formats (jsteg), Steghide's seed space (its
header is not encrypted) and the tools' documented built-in defaults (empty passphrase,
OutGuess's "Default key", F5's "abc123") are tried. Where a wordlist would help is listed in §8;
it needs an owner decision.

## 0. Short answer

Measured on 555 stego files made by the five real tools on 120 Open Images photos, plus the
120 clean photos and 316 matched covers (the same encoder without a message):

| tool | attribution | extraction without the user's secret | encryption verdict |
|---|---|---|---|
| **jsteg** | 105/105 (magic in the data; encoder fingerprint on every file) | **105/105 byte-exact** (keyless) | 105/105 correct |
| **Steghide** | **120/120** (seed found: proof; 2 by the full 2^32 search, 118 in a 2^26 window around the true seed to save CPU, §6) | header (presence, size, algorithm) **120/120** for any passphrase; content **79/79** when the passphrase was empty (43) or encryption off (36); 0/41 with a real passphrase + encryption (as expected) | Steghide layer 120/120 (encrypted or not, from the header); content 79/79 |
| **OutGuess** | 25/94 (only where its default key read structured content) | **25/30** with the built-in "Default key" (the 5 others: random/AES-CTR content, indistinguishable from noise); 0/64 with a user key | 25/25 |
| **F5** | 117/117 by encoder fingerprint (fake gd-jpeg comment); message proven in 28 | **28/36** with the built-in "abc123" (8 unstructured contents); 0/81 with a user key | 28/28 |
| **JPHide** | **0/119** (no rule separates it from clean files) | 0/119 (no default key: it refuses an empty passphrase) | — |

- **No false data claims:** 0 of 120 clean photos and 0 of 316 matched covers were reported as
  containing hidden data; 92 default-key outputs (48 from covers, 44 from files embedded with
  another key) were recognised as noise. The Steghide seed check found no false header in 2
  full 2^32 searches and 193 windows of 2^26 seeds on non-Steghide files (≈ 3 full spaces).
- **Characterisation:** 237/237 byte-exact extractions got the right verdict (plain text, known
  file type, `Salted__`/OpenPGP encrypted, or "probably encrypted" for random bytes and raw
  AES-CTR), and 700/700 freshly generated messages of 64 B – 8 KiB.
- **Cost:** everything but the Steghide search takes ~0.1 s per file (median). The full
  Steghide search took 145–150 s with 3 threads per file (≈ 7 CPU-minutes, ≈ 100 ns per seed
  and thread on this 2012 Xeon in a nested VM): opt-in only.
- **Not solved:** JPHide (needs its passphrase), OutGuess/F5/Steghide with a real passphrase
  (content); OutGuess attribution without content (its output is plain `cjpeg -quality 75`);
  F5's calibrated β does not separate F5 stego from F5-re-encoded covers on this data.

## 1. How to run it

```bash
uv sync --frozen --group prep --group dev
docker build -t fdt-stego-gen:2 tools/stego-gen        # tools + default-key sandbox (local only)
# optional, for the full Steghide seed search (no dependencies; cargo or the fdt-rust image):
(cd tools/steghide-seed && cargo build --release)
#   or: docker run --rm --network=none -v "$PWD/tools/steghide-seed":/src -w /src \
#         --user "$(id -u):$(id -g)" -e CARGO_HOME=/tmp/cargo fdt-rust:latest cargo build --release

# one or more files: verdict, reasons, extracted content (escaped preview + hex dump)
uv run --group prep python -I -m eval.extract.run --show --quarantine /data/quarantine \
    --steghide auto --threads 2 suspicious.jpg

# ground truth (eval/stego_tools.py, see docs/EVALUATION.md §9) and the measurement
uv run --group prep python -I -m eval.stego_tools --images RAW --splits train,val,test \
    --out GT --limit 120 --ratios 0.02,0.05,0.1 \
    --messages random,text,png,zip,openssl,gpg,aes-raw --key-modes user,nokey,noenc
uv run --group prep python -I -m eval.extract.evaluate --gt GT --out RESULT \
    --window-bits 26 --full-search 2 --procs 3
```

`run.py` options: `--steghide auto|always|never` (the full search costs minutes of CPU per
file; `auto` runs it only when the header structure fits Steghide's output), `--no-sandbox`
(skip the default-key attempts), `--json` (reports without content: extracted bytes are
replaced by their SHA-256 and size), `--quarantine DIR` (writes extracted bytes as
`<sha256>.bin`, mode 0600, directory 0700, with a JSON sidecar; never opened or executed).

## 2. Pipeline

| step | module | what it does |
|---|---|---|
| attribute | `jpegstruct.py`, `attribute.py` | parses the marker segments (never the image data) and matches encoder fingerprints; runs a statistic where the fingerprint makes it meaningful |
| extract | `jsteg.py` | keyless jsteg: LSBs of luminance AC coefficients with \|c\| ≥ 2, zig-zag, MCU order, the dummy MCU padding blocks included (`jpegdecode.py`, an own baseline decoder, because libjpeg readers drop those blocks) |
| extract | `steghide.py` + `tools/steghide-seed` | Steghide header for **any** passphrase via the 2^32 seed space; content when unencrypted; the empty passphrase directly |
| extract | `sandbox.py` | the tools' own extractors with their built-in default keys, in the locked-down `fdt-stego-gen:2` container (`--network=none`, non-root, read-only, no capabilities, limits, timeout) |
| characterise | `characterise.py` | size, entropy, uniformity test, magic table, encryption containers, bounded decompression, text detection, verdict |
| show | `characterise.show`, `run.render` | escaped/truncated text preview, hex dump, verdict, what was *not* checked |
| measure | `evaluate.py` | everything above on the ground truth; confusion matrix, extraction, verdicts, false hits |

Decision order (M6 report §5: lead with what is certain): **extracted content** (proof: jsteg
magic, a Steghide header, or a default-key extraction whose content has structure) → a
**Steghide header without content** (presence, size, encryption algorithm) → a **statistic**
→ an **encoder fingerprint** ("written by the tool's encoder"). "Hidden data extracted" is said
only when bytes came out with such a proof; high-entropy output of a default-key attempt is
reported as noise, because a wrong key produces exactly that.

Example (`run.py --show --steghide auto --threads 3` on a ground-truth file embedded with a
random passphrase and `-e none`; full 2^32 search, 2 min 25 s wall, 7 min CPU; hex dump cut):

```text
verdict: hidden data extracted  [tool: steghide, evidence: extraction]
  - Steghide/JPHide possible (in-place libjpeg rewrite)
  extraction: steghide via seed search (Steghide header (magic, version, sizes))
    header: {"seed": 3419524165, "algorithm": "none", "mode": "cbc", "encrypted": false,
             "plain_bytes": 3374, "embedded_bytes": 3375, "compressed": true,
             "checksum_ok": true, "file_name": "openimages-329f…-full.steghide.zip", ...}
    3308 bytes, verdict: known file type (ZIP archive), entropy 7.92 bits/byte
      first member: notes.txt
    --- hex dump ---
    00000000  50 4b 03 04 14 00 00 00 08 00 00 00 21 5c 98 36  |PK..........!\.6|
    ...
  not checked: passwords (no guessing: needs an owner decision)
```

A jsteg file with an `openssl enc` message gives `736 bytes, verdict: encrypted (OpenSSL enc
(salted))`; an F5 file embedded without `-p` gives the text with an escaped preview.

## 3. The tools without the user's secret (checked in each tool's source)

Sources: the pinned archives of `tools/stego-gen/Dockerfile` (SHA-256 verified).

- **jsteg** (lukechampine v1.1.0, MIT; `scan.go`, `writer.go`, `cmd/jsteg/main.go`): no key at
  all. Bits go LSB-first into the LSB of every luminance AC coefficient with |c| ≥ 2, in the
  order the encoder writes them. The `jsteg` command prepends `"jsteg"` + a 32-bit
  little-endian length, so a file is recognised with certainty (2^-40 by chance). The library
  (`jsteg.Hide`) writes no header; then only the raw LSB stream and the pair statistic remain.
- **Steghide** 0.5.1 (GPL-2.0-or-later; `Selector.cc`, `PseudoRandomSource.*`, `EmbData.cc`,
  `JpegFile.cc`, `JpegSampleValue.h`, `MCryptPP.cc`, `BitString.cc`). Read to document the
  format; the implementation here is our own, written from this description. stegseek
  (GPL-2.0) exploits the same seed weakness; it was not needed for the prototype, and it may be
  run or compared against at any time (licences never block, AGENTS rule 8):
  - samples = all non-zero DCT coefficients of all components (DC included), component → block
    row → block → coefficient in natural order; a sample's value is |c| mod 2;
  - seed = the four little-endian 32-bit words of MD5(passphrase) XORed (CVE-2021-27211: only
    2^32 seeds); LCG v ← 1367208549·v + 1 mod 2^32, draw = ⌊n·v/2^32⌋ in double precision
    (equal to the 64-bit integer product while n < 2^21); a lazy Fisher-Yates permutation;
  - each bit is the parity of three consecutive selected samples;
  - stream: magic 0x73688D (24 bits) | version 0 | algorithm (5 bits) | mode (3) | plain bits
    (32) | body; body = compressed flag [| uncompressed size (32) | zlib] | checksum flag
    [| CRC-32/BZIP2 (mhash's "CRC32") ] | file name, NUL-terminated | data; all LSB first;
  - the header is never encrypted. Defaults: rijndael-128 CBC (random IV in front of the
    ciphertext), zlib level 9, checksum on, **the original file name is stored**.
  - Without the passphrase: the seed search proves an embedding and gives size, algorithm and
    mode; with `-e none` it also gives the content, file name and checksum. With `-p ""` the
    seed is MD5("")'s and is tried directly; the content is then decrypted by running
    `steghide extract -p ""` in the sandbox (decrypting in-process would need an mcrypt-
    compatible Rijndael + mhash key derivation; not worth it for a prototype).
  - A plausible header is rare by chance: 24 + 1 bits must match, the algorithm must exist,
    the body must fit into the cover and the plain size must be ≡ 1 or 2 (mod 8) (it always
    is: 1 or 2 flag bits + whole bytes + optional 32-bit fields).
- **OutGuess** 0.4 (BSD-4-Clause; `outguess.c`): without `-k` the key is the string
  `"Default key"` (line 819). The key seeds RC4, which both selects coefficients and encrypts;
  the 32-bit header (16-bit seed, 16-bit length) is read through the same keyed stream. With the default key the
  tool's own `-r` extracts; with another key there is nothing to read (dictionary attack only).
  On a clean file the default key sometimes yields a "length" that fits (9 of about 100 clean
  q75 files here) and then random bytes: that is noise, so OutGuess output only counts when it has
  structure.
- **F5** (Westfeld, Java, GPL-2.0; `Embed.java`, `Extract.java`): `-p` defaults to
  `"abc123"` for both embedding and extraction. The password seeds Java's SHA1PRNG for the
  coefficient permutation and an XOR pad over the data. Same noise caveat as OutGuess. F5's
  encoder always writes the fake comment `CREATOR: gd-jpeg v1.0 (using IJG JPEG v62), quality
  = 80\n  ` (with two trailing spaces the real gd-jpeg does not write) and JFIF 1.00.
- **JPHide** 0.3 (GPL-3.0; `jphide.c` lines 310-336): **refuses an empty passphrase**
  ("Nothing done"); there is no default. Blowfish, keyed by the passphrase, encrypts the data
  and decides which coefficients are used along a fixed table of coefficient planes
  (`ltable.h`). Nothing can be read without the passphrase; only a wordlist would.

## 4. Attribution rules

Header fingerprints, measured on the ground truth (every file of each kind matched exactly):

| writer | fingerprint |
|---|---|
| jsteg (Go `image/jpeg`) | no APPn at all, one DQT segment with both tables, one DHT segment with the four standard tables, IJG q75, 4:2:0, no comment |
| F5 (Westfeld/Weeks encoder) | JFIF **1.00**, F5's fake gd-jpeg comment (with `"\n  "`), one DQT and one DHT segment, IJG q80 |
| OutGuess (bundled libjpeg 6b) | libjpeg defaults at q75: JFIF 1.01, density 0:1:1, two DQT, four DHT, standard tables, 4:2:0 — **identical to `cjpeg -quality 75`, the most common JPEG there is** |
| Steghide | the cover's quantisation tables and JFIF density, every other APPn (EXIF, ICC) dropped, **standard** Huffman tables (`optimize_coding` off), baseline |
| JPHide | like Steghide, but **optimised** Huffman tables (`optimize_coding = TRUE`, `jphide.c:396`) |

Re-encoding tools (jsteg, F5, OutGuess) leave their fingerprint on every file they write, with
or without a message, so the fingerprint says "written by this tool's encoder", not "contains
a message". In practice F5's and jsteg's encoders are used for nothing else, so the
fingerprint alone is strong evidence that the tool was used on the file; the matched covers
(the same encoder without a message) are therefore *expected* to be attributed to the tool, and
the tables keep them apart.

Statistics, run only where the fingerprint makes them meaningful:

- **jsteg pair test**: chi-square on the counts of |c| = 2k vs 2k+1 over prefixes of the
  carrier stream (1024 coefficients, 1 %, 3 %, 10 %; largest p kept). Threshold p > 0.05.
- **F5 calibrated β** (Fridrich, Goljan, Hogea 2002): decompress, crop 4 px, recompress with
  the same table, compare the histograms of the three lowest AC modes. Threshold β > 0.3.

Both thresholds were set on this ground truth (optimistic); see §7 for how weak β is here.

## 5. Characterisation

Verdicts: `plain text | known file type | compressed | encrypted | probably encrypted |
unknown | empty`.

- **encrypted** = a recognised container: OpenSSL `Salted__`, OpenPGP (a session-key packet
  with valid version/algorithm *followed by* an encrypted-data packet: checked over two packets
  so that random bytes do not pass), age (binary and armoured), PGP/PKCS#8 armour, ZIP with the
  encryption flag or AES method 99, RAR4 with encrypted headers, RAR5 encryption header,
  KeePass, LUKS. Base64- and hex-wrapped blobs are unwrapped and characterised again.
- **known file type**: a magic table (images, PDF, archives, media, SQLite, executables —
  never executed); 2–3-byte magics get extra field checks (PE header behind `MZ`, BMP reserved
  bytes, `#!/` + printable line, gzip method 8, `BZh[1-9]1AY&SY`, …).
- **compressed**: gzip, zlib, bzip2, xz (zstd/lz4 recognised by magic only), decompressed with
  a 16 MiB output limit (zip bombs), then characterised again (depth ≤ 3); raw deflate is
  accepted only if it inflates to text or a known file.
- **plain text**: UTF-8 (or UTF-16 with BOM / zero pattern) with ≥ 95 % printable characters,
  language-agnostic.
- **probably encrypted**: ≥ 64 bytes, no structure, byte distribution indistinguishable from
  uniform (chi-square p > 10⁻⁴). This is also what random data, raw cipher output (AES-CTR
  without header), headerless compressed data and the noise of a wrong key look like; the
  report says so and never treats it as proof.
- **unknown**: short or non-uniform without structure.

`show()` prints the verdict, the chain of containers, an escaped text preview (control
characters as `\x..`, at most 400 characters) and a hex dump of the first 128 bytes.

## 6. Results

Ground truth (built 21 Dec 2026 with `eval/stego_tools.py` and `fdt-stego-gen:2`): 120 Open Images photos (45 from the
local validation copy, 75 from the project bucket's `raw/openimages/`; about 0.7–1 MP,
1024 px on the long side; licences CC-BY-2.0, local evaluation only), all five tools, ratios
0.02/0.05/0.1 bpnzAC (96 B – 15.8 KB, median 1.55 KB), all seven message kinds (text 97,
openssl 91, aes-raw 79, zip 78, png 74, gpg 72, random 64) and three key modes. 555 stego files
(Steghide 120 = 41 user + 43 no key + 36 `-e none`; OutGuess 94 = 64 + 30 no key; F5 117 =
81 + 36 no key; JPHide 119; jsteg 105), every one verified by the tool's own extraction; 45
embeddings failed (capacity: OutGuess 26, jsteg 15, F5 3; one JPHide round trip). Plus the 120
clean photos and 316 matched covers (F5 117, jsteg 105, OutGuess 94).

The Steghide search ran over the full 2^32 seeds for 2 Steghide files and 2 clean photos, and
over a 2^26-seed window for the other files that the `auto` rule selects (around the true seed
for Steghide files - the evaluation regenerates the passphrase, an oracle the real tool does
not have; at a random place elsewhere). `auto` selected all 120 Steghide files, 7 of 120
clean photos, and the 188 OutGuess files and covers (same libjpeg layout). Run time of the
whole measurement: 31 min on the shared host (3 processes, `nice`).

#### Attribution (rows: truth, columns: tool reported)

| truth | n | none | steghide | outguess | f5 | jphide | jsteg |
|---|---|---|---|---|---|---|---|
| f5 | 117 | 0 | 0 | 0 | 117 | 0 | 0 |
| jphide | 119 | 119 | 0 | 0 | 0 | 0 | 0 |
| jsteg | 105 | 0 | 0 | 0 | 0 | 0 | 105 |
| outguess | 94 | 69 | 0 | 25 | 0 | 0 | 0 |
| steghide | 120 | 0 | 120 | 0 | 0 | 0 | 0 |
| clean | 120 | 120 | 0 | 0 | 0 | 0 | 0 |
| clean~f5 | 117 | 0 | 0 | 0 | 117 | 0 | 0 |
| clean~jsteg | 105 | 0 | 0 | 0 | 0 | 0 | 105 |
| clean~outguess | 94 | 94 | 0 | 0 | 0 | 0 | 0 |

#### Evidence behind the reported tool

| truth | extraction | statistics | encoder only | none | data claimed |
|---|---|---|---|---|---|
| f5 | 28 | 6 | 83 | 0 | 28 |
| jphide | 0 | 0 | 0 | 119 | 0 |
| jsteg | 105 | 0 | 0 | 0 | 105 |
| outguess | 25 | 0 | 0 | 69 | 25 |
| steghide | 120 | 0 | 0 | 0 | 120 |
| clean | 0 | 0 | 0 | 120 | 0 |
| clean~f5 | 0 | 4 | 113 | 0 | 0 |
| clean~jsteg | 0 | 1 | 104 | 0 | 0 |
| clean~outguess | 0 | 0 | 0 | 94 | 0 |

#### Per tool

| tool | files | attributed | by extraction | byte-exact extraction | exact (user key) | exact (no key / noenc) | Steghide header |
|---|---|---|---|---|---|---|---|
| f5 | 117 | 117 | 28 | 28 | 0/81 | 28/36 | - |
| jphide | 119 | 0 | 0 | 0 | 0/119 | 0/0 | - |
| jsteg | 105 | 105 | 105 | 105 | 105/105 | 0/0 | - |
| outguess | 94 | 25 | 25 | 25 | 0/64 | 25/30 | - |
| steghide | 120 | 120 | 120 | 79 | 0/41 | 79/79 | 120 |

#### Characterisation verdict on byte-exact extractions

| message kind | expected | n | accuracy | verdicts |
|---|---|---|---|---|
| aes-raw | probably encrypted | 19 | 1.0 | {'probably encrypted': 19} |
| gpg | encrypted | 35 | 1.0 | {'encrypted': 35} |
| openssl | encrypted | 46 | 1.0 | {'encrypted': 46} |
| png | known file type | 40 | 1.0 | {'known file type': 40} |
| random | probably encrypted | 26 | 1.0 | {'probably encrypted': 26} |
| text | plain text | 38 | 1.0 | {'plain text': 38} |
| zip | known file type | 33 | 1.0 | {'known file type': 33} |

#### Characterisation on generated messages (64 B - 8 KiB)

| kind | expected | accuracy | verdicts |
|---|---|---|---|
| random | probably encrypted | 1.0 | {'probably encrypted': 100} |
| text | plain text | 1.0 | {'plain text': 100} |
| png | known file type | 1.0 | {'known file type': 100} |
| zip | known file type | 1.0 | {'known file type': 100} |
| openssl | encrypted | 1.0 | {'encrypted': 100} |
| gpg | encrypted | 1.0 | {'encrypted': 100} |
| aes-raw | probably encrypted | 1.0 | {'probably encrypted': 100} |

Steghide encryption layer (truth vs header): {'truth_encrypted=True,header_encrypted=True': 84, 'truth_encrypted=False,header_encrypted=False': 36}
Steghide false hits: {'windows': 193, 'window_bits': 26, 'false_hits': 0, 'expected_per_file_full_space': 0.0}
Seed search seconds (median, n): {'window': (6.6, 311), 'full': (145.9, 4)}
Default-key outputs treated as noise: {'clean|outguess': 1, 'clean~f5|f5': 39, 'clean~outguess|outguess': 8, 'f5|f5': 32, 'outguess|outguess': 11, 'steghide|outguess': 1}

Reading the tables:

- "attributed" counts the tool named in the report, whatever the evidence; "by extraction"
  only where bytes or a Steghide header came out. Matched covers of jsteg and F5 are attributed
  to the tool by their encoder fingerprint (they *were* written by it) - with "no message found",
  never with a data claim. The "data claimed" column is the one that must be 0 on clean files.
- "exact" = the extracted bytes have the SHA-256 of the embedded message.
- The statistics are weak: the jsteg pair test fired on 1 of 105 jsteg covers and is not
  needed where the magic is present; F5's β fired on 6 of 117 F5 files and 4 of 117 F5 covers.


## 7. Limits of this measurement

- **One cover source**: 120 Open Images photos (Flickr-processed, no EXIF). Camera originals
  with EXIF, phone photos and other encoders change the fingerprint statistics (e.g. how many
  clean files look like libjpeg q75 or have standard Huffman tables, which decides the cost of
  `auto`). Run the measurement on more sources before trusting the rates.
- **Thresholds set on the same data** (jsteg pair test p > 0.05, F5 β > 0.3); with 105-117
  files per group the false-positive rates are only accurate to a few percent.
- **Steghide false hits**: 0 in ≈ 3 full seed spaces; the theory (25 bits + header checks)
  predicts well below 0.01 per file, but 0 of ~200 is not a measured 10⁻⁴.
- **Default-key noise**: OutGuess with its default key "reads" a plausible length and returns
  bytes on about one in ten clean libjpeg-q75 files, F5 on about a third of F5-encoded files. Only structured output
  counts (≥ 16 bytes, text, a known file or a container); a real default-key message that is
  itself random or raw-encrypted is therefore missed (5 OutGuess, 8 F5 here). A noise output
  that happens to look structured would be a false claim: 0 of 92 here, and 1 or fewer of 3,000
  random strings in the unit test.
- **Small messages** (96 B upwards here); jsteg messages too short to hold the 9-byte header
  are not handled, and the library form of jsteg (no header) gives only the LSB stream.
- **Not covered**: other tools (OpenStego, stegano apps, `jsteg` from Upham), recompressed or
  resized stego files (all extraction breaks), and the M6 heatmap combination (§9 only
  designs it).

## 8. Owner decisions needed

1. **Password guessing (wordlists)** - not implemented, needs your decision (M6 report §4:
   possibly an offence in some jurisdictions; bypasses protection on data that may be someone
   else's). Where it would apply:
   - Steghide (41 files here with a real passphrase): the seed search already gives the seed,
     so a wordlist is checked by hashing only (MD5 per word, then the known seed) - very fast;
     content then needs decryption (mcrypt Rijndael + mhash key derivation).
   - OutGuess (64), F5 (81), JPHide (119): each guess needs a trial extraction (RC4 / SHA1PRNG /
     Blowfish); stegbreak-style. JPHide has no other way at all.
2. **Seed search in FILia**: opt-in per file (minutes of CPU) as the M6 report proposes, or
   also offered as a batch job? Proposal: per file, cancellable, logged.
3. **Default-key attempts in FILia**: run the tools themselves (OutGuess, F5, `steghide
   extract -p ""`, and stegseek's seed search for Steghide) as separate programs in the
   `filia-sandbox` VM (Linux only), or port the extractors into Rust where in-process speed is
   worth it. Licences decide neither (AGENTS rule 8). They found content in 53 of 66
   default-key files here.
4. **Showing content**: proposal in §9 (only on request, never stored or uploaded, quarantine
   only on explicit save). File names that Steghide stores may identify people.

## 9. Port design for FILia (Rust)

Where each piece goes. FILia is not changed by this prototype; this is the plan for whoever
ports it (each step can land on its own).

| piece | FILia location | runs | cost per file | notes |
|---|---|---|---|---|
| header fingerprints (§4) | `filia-inspect/src/formats/jpeg_scan.rs` already parses DQT/DHT/SOF/APPn/COM; add a small `JpegFingerprint` (IJG quality, standard vs optimised Huffman, segment layout, JFIF version/density, comments) | in-process, always (media scope) | µs | pure header data, no new dependency |
| coefficient visitor | `jpeg_scan.rs` decodes every block already (Huffman only, constant memory); add an optional callback `fn block(comp, row, col, &[i16; 64] /* zig-zag */)` that also visits the dummy MCU padding blocks | in-process | the existing decode | jsteg needs the padding blocks; libjpeg-style readers drop them |
| new module `stego_extract` | `filia-inspect/src/stego_extract/{mod,jsteg,steghide,characterise}.rs` (or a new crate `filia-stego` if it grows) | in-process | see below | no `unsafe`, no allocation proportional to anything but the image |
| jsteg | collects the luminance \|c\| ≥ 2 LSBs from the visitor until magic + length are known, then exactly `9 + length` bytes, capped at the stream length and a configured limit | in-process, always | one pass | keyless; 2^-40 false hits |
| Steghide sample bitset | from the visitor: per component a (nonzero-mask, parity-mask) pair of `u64` per block (16 B/block, ≈ 4.5 MB for 12 MP), then the parity bitset in component → row → block → natural order (1 bit per sample) | in-process | one pass + O(n) | the empty passphrase seed is checked right away (µs) |
| Steghide seed search | port of `tools/steghide-seed` (already Rust, std only): 2^32 seeds, threads, exact permutation, then the full header/body decode | **opt-in only** (M6 report §4: "check whether this file contains Steghide data (~minutes CPU)"), on its own worker thread with a cancel flag and a progress bar; never in a bulk scan | ≈ 7 CPU-minutes per file on the 2012 Xeon test host (≈ 100 ns per seed and thread); a current desktop core is several times faster | logs that the user asked for it |
| characterisation (§5) | `stego_extract/characterise.rs`: own magic table (or the `infer` crate after a licence check), entropy, chi-square, OpenPGP two-packet check, ZIP/RAR flags, bounded inflate (`miniz_oxide`/`flate2` with an output cap, `bzip2`/`xz` only if their licences pass), UTF-8/UTF-16 text test | in-process | linear, bounded | never decodes media, never executes; nested files go to FILia's existing parsers (EXIF/metadata, platform markers) as bytes, in memory |
| default-key attempts (OutGuess "Default key", F5 "abc123", Steghide `-p ""` decryption) | first the tools themselves (OutGuess, F5, steghide; stegseek as a second Steghide oracle) as separate programs inside the `filia-sandbox` VM (Linux only); a Rust port (OutGuess: RC4 + its iterator; F5: Java SHA1PRNG + permutation + matrix decoding; Steghide: mcrypt Rijndael-128 CBC + mhash `KEYGEN_MCRYPT`) only where in-process speed matters. Licences do not decide (AGENTS rule 8); hosted-service notes in FILia's `docs/HOSTED-SERVICE-LICENCES.md` | sandbox or later in-process | ms–s | only *documented defaults*, never a list; output counts only with structure (§2) |
| JPHide | nothing without the passphrase | — | — | wordlist only (§8) |

Limits (all configurable, defaults): extracted bytes ≤ 64 MiB; decompressed ≤ 16 MiB, depth ≤ 3;
seed search ≤ 1 per user action, cancellable; text preview ≤ 400 characters; hex dump ≤ 256
bytes; no network, ever (the module has no I/O besides the file being scanned and, on request,
the quarantine folder).

How findings are shown (FILia UI and CLI; wording from the M6 report §5, in this order):

1. **Extracted content** (certain): "Hidden data extracted (jsteg, no password needed): 1,820
   bytes, plain text" → verdict line, container chain ("ZIP archive → notes.txt"), and a
   **"Show content" button**: escaped text preview / hex dump only after the click. File names
   stored by Steghide and any metadata inside are shown, but flagged as possibly personal.
2. **Steghide header without content**: "Steghide data present: 3,744 bytes, encrypted
   (Rijndael-128 CBC). FILia cannot read password-protected hidden data."
3. **Statistic** (uncertain): "Statistical traces of jsteg (p = …); nothing extracted", with
   the false-alarm rate once measured on a large clean corpus.
4. **Encoder fingerprint**: "Written by F5's encoder (used for hiding data); no message could
   be read without the password."
5. The M6 heatmap (tile scores) next to it, captioned as in the M6 report ("not a map of where
   data is hidden"); for jsteg the exact region is known (start of the scan up to the last
   used coefficient) and can be drawn as a box instead.
6. Always: "readable without password: yes / no / not tried", and what was **not** checked
   ("passwords: FILia does not guess passwords"; "Steghide check not run — start it (≈ minutes)").
   Never "hidden message found" unless bytes were extracted.

Privacy: extracted content may be personal or belong to someone else. It stays in memory, is
shown only on request, is never uploaded or sent anywhere (FILia is offline), is not written to
FILia's store or logs (only its SHA-256, size and verdict), and is saved only by an explicit
"Save to quarantine" (mode 0600, own folder, named by hash, `.bin`, no execute bit, never
opened by FILia). Reports exported from FILia carry the hash, not the content.

Tests to add in FILia (TESTING.md part K is in FILia and needs an entry): the Python ground
truth (`eval/stego_tools.py`) produces the fixtures; the Rust port must reproduce
`eval/extract/evaluate.py`'s tables on the same files (byte-exact extraction per tool,
verdicts, zero data claims on clean and matched covers).


## 10. Licences

Licences never block using or integrating a tool (AGENTS rule 8, FILia AGENTS rule 11); they
are recorded here and, where they matter for a hosted or paid service, in FILia's
[docs/HOSTED-SERVICE-LICENCES.md](https://github.com/bevisalabs/FILia/blob/dev/docs/HOSTED-SERVICE-LICENCES.md).

- Our code: AGPL-3.0-or-later; `tools/steghide-seed` has **no dependencies**.
- Steghide (GPL-2.0-or-later), F5 (GPL-2.0), JPHide (GPL-3.0) and OutGuess (BSD-4-Clause, with
  the advertising clause) are *run* inside the container to make evaluation data and for the
  default-key attempts. Their sources were read to document the formats (§3). The Steghide
  recovery is our own implementation of the published weakness; stegseek (GPL-2.0) was not
  needed for it and may be run as a comparison or as a second oracle.
- jsteg (MIT, with Go's BSD-3-Clause encoder): format implemented from its source.
- For FILia (§9): the default-key attempts can run the tools themselves in the sandbox VM, or
  use a Rust port of their extractors; either is fine under the licence rule. What a GPL or
  BSD-4 component means for a hosted or paid service is listed in HOSTED-SERVICE-LICENCES.md.
