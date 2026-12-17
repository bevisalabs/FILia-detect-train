# filia-detect-train – Architecture and key decisions

This repository prepares data, trains and **evaluates** the optional models of
[FILia](https://github.com/mrwiora/FILia)'s inspection, and owns the licence review of every
third-party model or rule set a user may bundle. Nothing here runs inside FILia: FILia only
receives model files that passed the release gates, or a manifest entry (URL, SHA-256, licence)
for something the user fetches.

Details: [PLAN.md](PLAN.md) (plan, gates, data), [AWS-TRAINING.md](AWS-TRAINING.md) (GPU runbook),
[CPU-INFERENCE-TEST-PLAN.md](CPU-INFERENCE-TEST-PLAN.md), [../TESTING.md](../TESTING.md) (all
tests), [../AGENTS.md](../AGENTS.md). FILia's binding rules are in section 0 of
[FILia docs/ARCHITECTURE.md](https://github.com/mrwiora/FILia/blob/dev/docs/ARCHITECTURE.md).

## 1. Binding rules

| Rule | What it means here |
|---|---|
| **FILia runs offline (MUST)** | Network access happens only here, at training time. A model that FILia uses is either compiled in (our own, SHA-256 pinned) or a file the user installed with `filia models install`. Nothing a model needs may be fetched at scan time |
| **Models are optional** | The rules in FILia-detect are the complete product. A model adds at most a low "unusual, not explained by a rule" finding, never lowers or removes a rule finding, never changes the exit code |
| **Evaluated before adoption** | A model ships only if it passes the release gates (PLAN.md): it finds what the rules miss, on real data, at ≤ 10 false alarms per 100,000 clean files and an acceptable CPU cost. The comparison is always against the **rules-alone baseline** |
| **Never redistribute third-party models or data** | Pretrained weights, other projects' detectors, YARA sets and datasets are fetched by the user from the original source through `filia models bundle` (an uncompressed tar), installed with `filia models install` or used directly with `inspect.models`. We publish scripts and manifests, never those files |
| **Reuse open source** | conseal, jpeglib, LightGBM, scikit-learn, PyTorch/timm, ONNX; FILia's own Rust code computes the features |
| **No size limits / never skip compressed formats** | Features come from FILia's structure walk through the whole file, including opened containers and compressed streams (M7) |

## 2. Pipeline

```
data/*.toml manifests (URL, SHA-256, licence)      generators (names, payloads, stego)
            │ prep/fetch.py (original sources only)          │
            ▼                                                ▼
     raw files (never in git) ──► filia features (FILia's Rust code, JSON lines)
                                                │
                                                ▼
                      training: LightGBM / logistic regression (CPU), CNN (GPU, M6 only)
                                                │
                     evaluation: rules-alone baseline, leave-one-family-out, time split,
                     false alarms on real clean libraries, CPU cost (eval/)
                                                │  passes the gates?
                                                ▼
        own model → FILia (pinned SHA-256)       third-party → manifest entry after licence review
```

* **No train/serve skew:** features come from `filia features` (hidden FILia command, one JSON
  line per file and per file inside it). Python never reimplements a feature.
  `features/filia_features.py` still describes the command as missing and must be updated to call it.
* **Splits** group by source file and family, never random rows only.

## 3. Key decisions (17 Dec 2026)

| Decision | Detail |
|---|---|
| Scope | Malicious media plus PDF (active content); archives as containers. Office out of scope. Audio deferred (M5's audio part waits) |
| Core of the ML work | The tree model on structure features (M3) and the compressed-segment model (M7); names (M1) next |
| Steganography | Optional. The JPEG steganalysis CNN (M6) and LSB model (M5) are opt-in in the user's bundle and **off by default** on scans. The review ranked them last; evaluate a public tool (Aletheia) against M6 before spending more on it |
| Containers | Always get their own rule finding in FILia; for training the container warning is a rule, not a model target |
| Sandbox | FILia's sandbox observations (FM-100…119) can become features for M8 once the sandbox runs on the analysis machine |
| ClamAV | Possible optional external engine later, measured in the same evaluation matrix; not part of this plan |
| Local LLM | Optional, off by default, to be evaluated; never the primary detector |
| Compute | CPU models on any machine; M6 on AWS Spot GPU in eu-north-1 under a fixed budget (AGENT-TRAINING-INSTRUCTIONS.md) |
| Licence | AGPL-3.0-or-later for the code, like FILia (17 Dec 2026), so the owner can dual-license later and offer a hosted service; contributions only under [CLA.md](../CLA.md). The licence of trained weights is decided per build (next row) |
| Licences of weights | A default build on permissive and generated data may ship with FILia; a "full build" on NC/ND data is never published by us, users can train it themselves |

## 4. Status

* Working: data prep and M6 training pipeline with AWS scripts; M1 and M3 training on demo or
  JSONL data; ONNX export; CPU benchmark.
* Not done: the evaluation corpus and a detection matrix over rules, bitstream checks, YARA,
  sandbox and models (TESTING.md part D); `gen/`; M3 on real `filia features` output; recall at
  the release gate's false-alarm rate (1e-4, the scripts still report 1e-3); time-split tests.

## 5. Dependency licences and AGPL (checked 17 Dec 2026)

All Python dependencies are compatible with AGPL-3.0-or-later: numpy, scikit-learn, scipy, torch
(BSD-3-Clause), pillow (MIT-CMU), lightgbm, onnxruntime (MIT), timm, onnx, onnxscript, boto3,
pyarrow (Apache-2.0), conseal and jpeglib (MPL-2.0, which allows combination with the GNU
licences). None is copyleft beyond MPL's file-level terms, so dual licensing stays possible.
Datasets and third-party weights are not dependencies: they are never redistributed, and their
own licences decide what may happen with models trained on them (PLAN.md, "Open decisions").
