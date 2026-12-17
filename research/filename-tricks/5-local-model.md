# 5 – Optional local ML/LLM component (CPU only, offline)

Researched 2026-12-17. Constraints assumed throughout: FILia is a read-only, offline Rust CLI under MIT OR Apache-2.0, with `unsafe_code = "forbid"` in its own crates. It must run on Linux, with macOS and Windows supported, and handle about 300,000 names per scan. Nothing may be loaded from the network at runtime.

**Sources and how they were checked.** Crate versions and licences come from the crates.io API and `cargo info` on the same day. Model licences were read on each model card or licence page with WebFetch; huggingface.co could not be reached with curl from this sandbox. Speed figures marked "≈" are estimates scaled from measured numbers, as explained under the model table. The figures in the "Experiment" section were measured here, in Python on a 4-vCPU container.

## Recommendation summary

1. **Don't ship an LLM as the primary detector.** A 0.6–1B model on a 4-core CPU manages only about 1–5 names per second, so 300k names would take roughly 17–80 hours. Its verdicts are also non-deterministic in practice, it needs a 0.25–1 GB weight file, and its "explanation" can be wrong in a confident tone. That conflicts with FILia's core promise: deterministic rules that explain themselves.
2. **Recommended: a small, self-trained classical model with no ML runtime.** It has two parts:
   - (a) a **hashed character n-gram linear classifier** (fastText-style or logistic regression), about 0.3–1 MB. It catches *obfuscated variants* of known families that slip past brittle regexes.
   - (b) an **unsupervised "unusual among its siblings" score**, a per-folder character n-gram language model plus feature outliers, which needs no labels.

   Inference is about 100 lines of safe Rust: hashing, a dot product and a sigmoid. Throughput is well over 10⁵ names per second, so a 300k scan adds about 1 s. The weights ship as one small file. It can be bundled or loaded with `--model <file>`.
3. **The model never explains and never decides.** The rules explain. The model can add only one finding: `ML-UNUSUAL` at Info or Low severity, worded "unusual name, not explained by any rule", listing the most surprising characters or n-grams and the nearest family. If a rule also fires, the rule's finding wins and the ML score is only an extra annotation.
4. **Optional phase 3: an LLM "second opinion" on demand**, for example `filia explain --llm model.gguf <path>`. It runs only on the top N names that are already flagged (N ≤ 200 by default) and uses llama.cpp through `llama-cpp-2` behind a cargo feature that is off by default. The user supplies the GGUF file. Use **Qwen3.5-0.8B or Qwen3-1.7B (Apache-2.0)** or **Granite 4.0 H 350M/1B (Apache-2.0)**. Avoid Gemma and Llama for anything shipped or for generating training data (see the licence notes).
5. **Experiment result that shapes the recommendation.** A classifier trained on known families is almost perfect on *those* families: recall 99.9% at a false-positive rate (FPR) of 10⁻³. On a **held-out (novel) family**, recall falls to 18% for character n-grams and 45% for hand-crafted features. An unsupervised character language model catches 47% of attacks at 1% FPR, which is about 1,000 flags per 100k files and too noisy unless it is restricted to folder context. So ML here mainly adds **robustness to variants plus a weak novelty signal**, not reliable discovery of new attack classes. Ship it only after the false-positive budget below is met.

## Existing models

The speed baseline is a measured llama.cpp Q4_K_M run on a 4-core AVX2 Xeon E-2176G: a 4B model reaches about 36 tok/s prompt processing and about 10 tok/s generation ([deemwar llama-cpu-benchmarks](https://deemwar-products.github.io/llama-cpu-benchmarks/article-engines)). Speed scales roughly with the inverse of active parameter count. Assumed workload per name: a cached system prompt, about 40 new tokens of name plus framing, a 1–3 token verdict, and about 40 tokens if an explanation is wanted.

| Model | Type | Params | Licence (verified where noted ✔) | Quantised size (≈) | CPU speed (4 cores, ≈) | Fit for FILia |
|---|---|---|---|---|---|---|
| Qwen3.5-0.8B (Feb 2026) | Generative, hybrid Gated-DeltaNet, 262k context | 0.8B LM (0.9B incl. vision) | Apache-2.0 ✔ | Q4_K_M ≈ 0.5–0.6 GB | pp ≈ 180 tok/s, tg ≈ 45 tok/s → ≈ 4 names/s verdict-only, ≈ 0.8 names/s with explanation | **Best licence and quality trade-off for an optional explainer.** Zero-shot knowledge of shell, injection and Unicode tricks is shallow at this size, so use a rich prompt that includes the rule hits. |
| Qwen3-0.6B / Qwen3-1.7B (2025) | Generative | 0.6B / 1.7B | Apache-2.0 (card tag; not re-read) | ≈ 0.4 GB / ≈ 1.1 GB | ≈ 5 / ≈ 2 names/s verdict-only | 1.7B gives noticeably better explanations. Widely supported in llama.cpp and candle. |
| Gemma 3 270M | Generative; intended for task fine-tuning | 0.27B (about 170M of it embeddings) | **Gemma Terms of Use ✔** (not OSI). Redistributors must pass on use restrictions, ship the Terms and a NOTICE. Google "reserves the right to restrict (remotely or otherwise) usage". **Models trained on Gemma outputs or synthetic data are "Model Derivatives".** Gated download. | ≈ 0.25 GB | ≈ 10 names/s | Fine-tuneable, but the licence would follow any model we derive from it. **Avoid.** |
| Gemma 3 1B / Gemma 4 E2B | Generative | 1B / 2.3B effective (5.1B with embeddings) | Gemma 3: Gemma ToU. **Gemma 4: Apache-2.0** per card metadata ✔ (the card still links a "gemma_4_license" file; read it before use). | ≈ 0.8 GB / ≈ 3 GB | ≈ 3 / ≈ 1 names/s | Gemma 4 E2B is the strongest model in the ≤ 2B class but is heavy on CPU. Possible "quality" option if the Apache-2.0 tag is confirmed. |
| Llama 3.2 1B Instruct | Generative | 1.23B | **Llama 3.2 Community Licence ✔**: "Built with Llama" notice, a copy of the agreement, a 700M-MAU clause, an AUP, and models built from its outputs must be named "Llama…". Gated (name and other details required). | ≈ 0.8 GB (Meta SpinQuant: 1.08 GB) | ≈ 3 names/s | Workable for users who download it themselves, but **do not bundle it and do not use it to make training data.** |
| SmolLM3-3B | Generative, 64k/128k context | 3B | Apache-2.0 ✔ | ≈ 1.9 GB | ≈ 1.5 names/s | Open recipe, but too slow on CPU for more than a handful of names. |
| Phi-4-mini-instruct | Generative | 3.8B | MIT ✔ | ≈ 2.5 GB | measured tg ≈ 10.6 tok/s → ≈ 1 name/s | Best small reasoning model in this list, but only for "explain these 20 names". |
| IBM Granite 4.0 H 350M / H 1B (Oct 2025) | Generative, hybrid Mamba2 | 0.34B / ≈ 1.5B | Apache-2.0 ✔ (350M card) | ≈ 0.25 GB / ≈ 0.9 GB | ≈ 10 / ≈ 3 names/s | Apache-2.0 and tiny, so a **good base to fine-tune** as a name classifier or explainer if an LLM is ever trained. |
| LiquidAI LFM2-350M (and LFM2.5) | Generative, hybrid conv | 0.35B | **"LFM Open License v1.0" (`other`) ✔ tag.** Full text not read; reportedly limits commercial use above a revenue threshold. | ≈ 0.23 GB | ≈ 10 names/s | Licence is not plain permissive. Avoid unless the text is reviewed. |
| Qwen2.5-Coder-0.5B / Foundation-Sec-8B | Code or security tuned | 0.5B / 8B | Apache-2.0 / (not checked) | 0.4 GB / 5 GB | ≈ 6 / ≈ 0.3 names/s | Coder knows shell syntax but not filename threats. 8B is too slow on CPU. |
| ProtectAI deberta-v3-base-prompt-injection-v2 | Classifier (binary) | 184M | Apache-2.0 ✔. **Repo archived, unmaintained.** English only. No jailbreak detection. FPs on system-prompt-like text. | ONNX fp32 ≈ 0.74 GB, int8 ≈ 0.2 GB | ≈ 150–300 names/s → 300k in ≈ 20–30 min | Covers one family only (prompt injection). Trained on prompts, not file names (`_`/`-` separators, extensions), so needs re-validation. **Only run on names the NL rule pre-filters.** |
| Llama Prompt Guard 2 22M / 86M | Classifier (benign/malicious) | 22M backbone (70.8M total) / 86M (≈ 280M total) | **Llama 4 Community Licence ✔** (Built with Llama, NOTICE, 700M MAU, AUP). Gated. | int8 ≈ 75 MB / ≈ 290 MB | 22M ≈ 1,000 names/s; 86M ≈ 250 names/s | Strong prompt-injection detector (English recall 88.7% / 97.5% at 1% FPR per card), but one family only, and the licence rules out bundling. Possible as a **user-supplied plug-in** for `prompt_inj`. |
| CyCraft CmdCaliper small/base/large | Command-line *embedding* (BERT) | 30M / 110M / 340M | **No licence stated ✔**, gated | 30–340M | ≈ 1,000 names/s (small) | Can't be used: no licence. The idea (similarity to known malicious command lines) is reusable in our own model. |
| Malicious-URL / phishing BERT classifiers (various HF repos) | Classifier | ≈ 66–110M | mixed / often unstated (not verified) | 60–400 MB | ≈ 500 names/s | URLs rarely fit in a name. Low fit. |

**Overall:** no existing model targets *file names*. LLMs are too slow to screen a whole scan and are only useful as an opt-in explainer for a shortlist. The two good prompt-injection classifiers cover a single family and are either unmaintained (ProtectAI) or carry a restrictive licence (Prompt Guard 2).

## Rust inference runtimes

Versions are from crates.io on 2026-12-17. Binary sizes are for stripped release builds. The tract figure was measured here: a 342 KB empty binary grew to **23.8 MB** with `tract-onnx` 0.23.11 (LTO thin), after a 3 m 50 s clean build on 4 cores.

| Crate | Latest | Licence | What it is | Cross-platform build | Binary impact | Fit |
|---|---|---|---|---|---|---|
| *(none: hand-written)* | – | ours | Hashed n-gram linear model or small tree ensemble, evaluated in about 100 lines of safe Rust | trivial | ≈ +20 KB | **Recommended for phases 1–2.** Deterministic, no `unsafe` dependencies, auditable. |
| `fasttext` | 0.8.1 (2026-11-05) | MIT | Pure-Rust loader and predictor for fastText `.bin`/`.ftz` | pure Rust | small (≈ 1 MB, estimate) | Lets us train with the upstream fastText CLI (MIT) and load quantised `.ftz` (≈ 0.2–1 MB). Good alternative to hand-written code. |
| `tract-onnx` (Sonos) | 0.23.11 (2026-11-27) | MIT OR Apache-2.0 | Pure-Rust ONNX/NNEF inference | pure Rust; Linux, macOS and Windows build easily | **+23 MB measured** (ONNX protobuf and all ops). `tract-nnef` with a pre-converted model is smaller. | Best choice if a small CNN or DeBERTa must run. CPU only, deterministic. |
| `rten` | 0.28.0 (2026-11-08) | MIT OR Apache-2.0 | Pure-Rust ONNX-derived runtime (`.rten` format) | pure Rust | a few MB (estimate) | Lighter alternative to tract. Models must be converted once. |
| `ort` (pykeio) | 2.0.0-rc.15 (2026-10-19), ONNX Runtime 1.31 | MIT OR Apache-2.0 (ORT itself: MIT) | Bindings to Microsoft ONNX Runtime | Default `download-binaries` fetches prebuilt ORT from pyke's CDN **at build time**. `load-dynamic` instead loads a user-supplied `onnxruntime` library. Still a release candidate. | +≈ 15–25 MB (shared library; estimate) | Fastest for transformer classifiers, but adds a C++ dependency, a supply-chain step at build time and rc API churn. Use only if a DeBERTa classifier is needed. |
| `candle-core` (+ `candle-transformers`) | 0.11.1 (2026-10-31) | MIT OR Apache-2.0 | Hugging Face's minimal ML framework; safetensors and GGUF, quantised LLMs | pure Rust (optional MKL/Accelerate) | +≈ 5–15 MB (estimate) | Can run Qwen3, Llama and Phi GGUF on CPU at roughly 0.5–0.8× llama.cpp speed (estimate). Good if the LLM explainer must stay pure Rust. |
| `burn` | 0.22.1 stable (0.23.0-pre.3) | MIT OR Apache-2.0 | Training and inference framework. ONNX is imported at *build time* as generated Rust code. `ndarray` CPU backend. | pure Rust | moderate | Lets us **train and infer in Rust**. More machinery than needed for a linear model. |
| `llama-cpp-2` | 0.1.161 (2026-11-03) | MIT OR Apache-2.0 (llama.cpp: MIT) | Bindings to llama.cpp (C/C++) | Needs CMake and a C++ compiler on all three OSs (MSVC works). CPU SIMD is detected per build. | +≈ 3–8 MB (estimate) | **Fastest CPU LLM inference.** Right choice for the optional phase-3 explainer, behind a cargo feature. |
| `mistralrs` | 0.8.1 (2026-04-02) | MIT | Full LLM server and library built on candle | pure Rust core, heavy dependency tree | large | Overkill for a CLI. Last release April 2026. |

Rules for all runtimes:
- Weights are **never downloaded by FILia**. The user places the file and passes `--model PATH`, or the config names it.
- FILia checks a SHA-256 pinned in the release notes and refuses mismatches unless `--model-unverified` is given.
- A < 2 MB classical model can be **bundled** with `include_bytes!`. LLM or transformer files (≥ 75 MB) are separate downloads documented in the README.
- FILia's own crates stay `unsafe`-free. The ML crates use `unsafe` internally; this is allowed because `forbid` covers only our crates. Note it in the docs.

## Experiment (measured, `/tmp`, Python with scikit-learn 1.10)

- **Negatives:** 80,000 names. 60,000 are real basenames from this Linux container (packages, Python, Rust registry, icons). 20,000 are synthetic "user-style" names (`IMG_1234 (2).jpg`, `Tom's Rechnung & café 🎉.pdf`, CJK and Cyrillic words, `$100`, `#tag`, `[1080p]`).
- **Positives:** 10,800 names, 600 per family across 18 families: shell substitution, option injection, RLO, invisible characters, homoglyphs, double extension, ExifTool trailing `|`, ImageMagick coders, Ghostscript `%pipe%`, WorstFit, prompt injection, secrets, traversal, `${jndi}` and SSTI, CSV formula, XSS, ANSI/OSC escapes, Unicode Tag characters.

| Model | Random 70/30 split: recall @ FPR 10⁻³ / 10⁻⁴ | Unseen-family recall @ FPR 10⁻³ (mean of 18 leave-one-out runs) | Train time | Inference |
|---|---|---|---|---|
| Char 1–4-gram, hashed 2¹⁸, logistic regression | **99.97% / 98.9%** (AUC 1.000) | **18%**. Range 0–73%: Ghostscript 73%, RLO 47%, shell 36%; option injection, invisible characters, homoglyphs, secrets and prompt injection all 0%. | 5 s | 36k names/s in Python; far faster in Rust. 1 MB dense f32, prunable to ≈ 0.3 MB. |
| 16 hand-crafted features (length, entropy, metachar count, script count, Cf/Cc/fullwidth counts, leading `-`, trailing space or pipe, runs of whitespace…) + gradient-boosted trees | 91.8% / 87.5% | **45%**. Invisible, Tag and RLO about 100%, template and CSV 100%, shell 79%; homoglyph, double extension, secrets and prompt injection about 0%. | 1 s | very fast |
| One-class char 4-gram LM, trained on negatives only | – | 47% @ FPR 10⁻² (≈ 1,000 FP per 100k); 14% @ 10⁻³ (XSS 79%, prompt injection 38–78%, Ghostscript 41–100%) | 0.4 s | 64k names/s in Python |

What the experiment shows:
- **The supervised n-gram model learns the generator, not the concept.** Its highest-scoring benign names were `id`, `reboot`, `ephemeral.js`, `zsh` and `rg.exe`: tokens that appeared inside the synthetic payloads. Real training needs diverse templates and hard negatives (real binary names, real `--help.txt` files, and so on).
- **Hand-crafted features generalise better to unseen families** (45% vs 18%) because they encode *mechanisms* (format characters, mixed scripts, metacharacter density) rather than strings. The best supervised model combines both kinds of input.
- **Novelty without labels is noisy.** A global character LM flags long prose-like names (test names such as `Running 'nvm use node --silent' doesn't print anything`) and rare vocabulary. Scoring **against the folder's siblings** instead of a global model should cut most of these, since a folder of test-case names all looks alike. That is the basis of the per-folder anomaly design below.
- These are synthetic numbers on a software-heavy corpus. Expect lower precision on real personal or corporate trees.

## Non-LLM approaches compared

| Approach | Expected value | Cost | Verdict |
|---|---|---|---|
| Hashed char n-gram linear model (logistic regression or fastText) | Catches obfuscated variants of known families, such as spacing, case, unicode-escaped, fullwidth and padded forms that a regex misses. Weak on new mechanisms. | ≤ 1 MB, > 10⁵ names/s, trains in seconds to minutes | **Yes (phase 2)** |
| Gradient-boosted trees on about 30–60 hand-crafted features (entropy, script mix, UTS #39 restriction level, Cf/Cc/Co counts, metachar classes, extension-chain depth, whitespace runs, digit/upper ratios, longest token, base64 or hex likelihood, "looks like a command" token count, n-gram LM surprise) | Best generalisation in the test, and features are explainable ("3 bidi controls, mixed Latin+Cyrillic"). | ≤ 200 KB (200 trees × 31 leaves), µs per name; evaluate the trees in safe Rust | **Yes (phase 2, combined with the n-gram score as a feature)** |
| Per-folder sibling anomaly: robust z-score of features plus character-LM surprise relative to the other names in the same directory, or the same extension within a subtree | Targets "names unlike their siblings", for example `invoice​.pdf .exe` among 400 `IMG_*.jpg`. Needs no labels and is robust to locale. | O(n) per folder, negligible | **Yes (phase 1, cheapest, label-free)** |
| Byte/char CNN or tiny transformer (≈ 0.5–2M params) | Somewhat better than n-grams at long-range structure | Needs tract or rten (+ several MB to 23 MB); training ≈ 10–30 min on CPU | Only if phase 2 plateaus |
| Fine-tuned small LLM (Granite 350M / Qwen 0.6B with LoRA) | Can explain | ≈ 0.25–0.4 GB, ≈ 5–10 names/s; LoRA training on CPU takes hours to days | No for screening. Maybe as the phase-3 explainer. |

## Training plan (for the phase-2 classifier)

**Data – positives (target ≥ 50k unique, ≥ 25 families)**
1. Seed examples from research files 1–4. Each table row has an example and a regex, giving about 150 seeds.
2. **Rule-guided generator** (Rust, in `xtask`). For every rule family, write 5–20 *templates* with slots: commands, payload verbs, extensions, separators, Unicode substitutions (confusables from UTS #39, fullwidth and best-fit maps from WorstFit, invisible and Tag characters), case changes, padding and positions. Template diversity is the main lever against the "learns the generator" effect seen above.
3. MIT-licensed corpora used as *payload text*: BLNS, SecLists (Fuzzing, Injections, Traversal), PayloadsAllTheThings. Keep only payloads that are valid name bytes on at least one OS, and apply OS-specific transforms (`/` → `／` or `∕` for NTFS and ext4 views).
4. Ransomware note and extension names from MISP galaxy (CC0/BSD-2) and Splunk lookups (Apache-2.0), as in file 3.
5. **No LLM-generated data from Gemma or Llama models.** Their licences extend to models derived from their outputs. If an LLM is used for paraphrasing prompt-injection names, use an Apache-2.0 or MIT model (Qwen, Granite, Phi).

**Data – negatives (target ≥ 2M unique names, the main FP control)**
- Debian `Contents-*` indexes (paths of every packaged file; DFSG content, used only as data) and Fedora or Arch file lists.
- GitHub tree listings from a few thousand popular repositories (paths only, through the API).
- Common Crawl URL path segments that end in a file extension (filtered to plausible names).
- Synthetic user-style names: camera, scanner and messenger patterns, multilingual words, dates, `(1)` and ` - Kopie` copy suffixes, emoji.
- Hard negatives: real binary and tool names (`id`, `sh`, `curl`), `--help.txt`, `README.md.bak`, `file.tar.gz`, `résumé.pdf`, CJK, RTL-language (Arabic/Hebrew) names *without* control characters, and names from test suites.
- Optionally, with consent: a local `filia scan --dump-names` of the developers' own trees, not published.

**Labelling.** Run the deterministic rule engine over everything.
- Positives are generator output; confirm each fires its intended rule, or log it as a "variant the rule misses", which is exactly where the model adds value.
- Negatives that fire a rule are reviewed by hand: either a true positive in the wild or a rule FP to fix.
- Add a third label, "benign but odd" (long prose names, hashes), so the model learns not to treat oddness as malice.

**Model.**
- Inputs: (i) hashed char 1–5-grams on three views (raw, NFKC + casefold, and "skeleton", i.e. the UTS #39 confusable skeleton) into 2¹⁸ buckets, and (ii) about 40 hand-crafted features.
- Model: logistic regression or fastText on (i). Then a gradient-boosted tree ensemble on (ii) plus the logistic-regression logit plus the sibling-anomaly score. Calibrate with isotonic regression on a held-out set.
- Multi-class head over families, used only to say "resembles: option injection", never as the explanation.

**Training cost.** Logistic regression or fastText on 2M names takes 1–5 min. The trees take 1–3 min. The whole pipeline is a 10-minute CPU job, reproducible and deterministic with fixed seeds, and runs in CI.

**Evaluation (gates for shipping).**
- **False positives per 100k real files at the shipped threshold:** ≤ 10 (`ML-UNUSUAL`, Low) on a held-out real-world set of ≥ 500k names from sources not used in training, split by source rather than by row.
- **Novel-family recall:** leave-one-family-out mean ≥ 50% at that threshold. Report each family separately.
- **Variant recall:** ≥ 95% on mutated versions of rule positives.
- Determinism: identical score bits on Linux, macOS and Windows (integer or fixed-order f32 arithmetic). Test vectors go in CI.
- Precision/recall curves and a confusion matrix per family are published with each model release.

**Export and size.**
- A custom little-endian file, magic `FILIAML1`: version, hash seed, n-gram orders, 2¹⁸ f16 or int8 weights (≈ 256–512 KB), tree arrays (≈ 100–200 KB), feature schema hash, and the SHA-256 of the training manifest.
- Alternatives: safetensors (the `safetensors` crate is pure Rust) or fastText `.ftz`. ONNX is not needed for linear or tree models.
- Target **< 1 MB total**, bundled by default. That is well under the 5 MB budget.

## How the model combines with the rules

```
name ─► rules (explain, severity) ──────────────────────────────┐
     └► features + n-gram score + sibling anomaly ─► calibrated p │
                                                                  ▼
 if any rule fired: report rule findings (+ "ml_score: 0.97" annotation only)
 elif p ≥ T_low and sibling-anomaly high: ML-UNUSUAL (Info/Low)
      "Unusual name, not explained by any rule. Most unusual parts: '‮', '$(…'.
       Resembles: option-injection (0.71). Review manually."
 else: nothing
 (phase 3, opt-in) top-N ML-UNUSUAL/High findings ─► local LLM with the rule
      hits and features in the prompt ─► "possible explanation (AI, unverified)"
```

- ML findings are off by default in phase 2's first release (`--ml`), then on by default at Info level once the FP gate holds on real trees.
- ML-only findings never set a non-zero exit code. Rule findings do.
- Every ML finding records the model hash and threshold, so a run can be reproduced.
- Feedback loop: any `ML-UNUSUAL` finding confirmed by users becomes a candidate *rule*. The model's role is to discover patterns; rules then turn them into explained findings.

## Phased plan

| Phase | Deliverable | Effort | Dependencies added |
|---|---|---|---|
| 0 | Name dump and evaluation harness (`xtask`): real-world negative corpus, rule-guided positive generator, per-family metrics, FP per 100k | 3–5 days | none in the shipped binary |
| 1 | **Sibling-anomaly score** (per-directory feature z-scores + char-trigram surprise vs. siblings). Emits `UNUSUAL-IN-FOLDER` at Info level behind `--anomaly`. | 2–3 days | none |
| 2 | **Bundled < 1 MB classifier** (hashed n-gram LR + GBT over features, safe-Rust inference, `FILIAML1` format), trained in CI and gated by the evaluation thresholds | 1–2 weeks | none (or `fasttext` 0.8.1) |
| 3 (optional) | `filia explain --llm <model.gguf>` for at most N flagged names. Cargo feature `llm` (off by default), using `llama-cpp-2` (or `candle` for pure Rust). Documented with Qwen3.5-0.8B / Qwen3-1.7B / Granite 4.0 (Apache-2.0) GGUFs that the user downloads; SHA-256 pinned. Output labelled "AI-generated, unverified". | 1–2 weeks | `llama-cpp-2` 0.1.161 (C++ build) |
| 3b (optional) | Plug-in slot for user-supplied ONNX classifiers (for example Prompt Guard 2, under the user's own Llama licence acceptance), run only on names the `prompt_inj` pre-filter passes | 3–5 days | `tract-onnx` (+≈ 23 MB) behind a feature flag |

Not recommended: bundling any Gemma or Llama weights, using Gemma or Llama to generate training data, screening all names with an LLM, or `ort` with `download-binaries` in release builds. The last fetches binaries at build time, the crate is still a release candidate and it adds a C++ runtime.

## Sources

- Model cards (read with WebFetch, 2026-12-17): [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B), [Gemma 4 E2B-it](https://huggingface.co/google/gemma-4-E2B-it), [Gemma 3 270M-it](https://huggingface.co/google/gemma-3-270m-it), [Gemma Terms of Use (modified 2026-04-01)](https://ai.google.dev/gemma/terms), [Llama 3.2 1B Instruct](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct), [Llama Prompt Guard 2 22M](https://huggingface.co/meta-llama/Llama-Prompt-Guard-2-22M), [ProtectAI deberta-v3-base-prompt-injection-v2](https://huggingface.co/protectai/deberta-v3-base-prompt-injection-v2), [Phi-4-mini-instruct](https://huggingface.co/microsoft/Phi-4-mini-instruct), [SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B), [Granite 4.0 H 350M](https://huggingface.co/ibm-granite/granite-4.0-h-350m), [LFM2-350M-GGUF README](https://huggingface.co/LiquidAI/LFM2-350M-GGUF/raw/main/README.md), [CmdCaliper-base](https://huggingface.co/CyCraftAI/CmdCaliper-base) ([paper](https://arxiv.org/abs/2411.01176)).
- CPU speed: [deemwar llama-cpu-benchmarks](https://deemwar-products.github.io/llama-cpu-benchmarks/article-engines). Context on 2026 small models: [Artificial Analysis on Qwen3.5 small models](https://artificialanalysis.ai/articles/qwen3-5-small-models), [IBM Granite 4.0 Nano blog](https://huggingface.co/blog/ibm-granite/granite-4-nano).
- Crates (crates.io API and `cargo info`, 2026-12-17): `candle-core`, `ort`, `tract-onnx`, `burn`, `llama-cpp-2`, `mistralrs`, `rten`, `fasttext`, `tokenizers`, `linfa`, `smartcore`.
- The experiment script is `/tmp/mlexp/exp.py`. It is ephemeral, not kept in the project.
