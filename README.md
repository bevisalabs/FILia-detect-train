# FILia-detect-train

Detection rules and model training for [FILia](https://github.com/mrwiora/FILia)'s offline
analysis of suspicious file names and media content.

- `docs/PLAN.md` – training plan for the optional CPU-only models
- `research/` – research reports the rules and plan are based on

FILia stays offline: it never downloads rules or models at runtime. It builds with a pinned copy
of the rules from this repository.
