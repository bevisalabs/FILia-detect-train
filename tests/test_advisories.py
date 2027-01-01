"""Guards for third-party advisories without a fixed release that were dismissed
because our code does not reach the vulnerable function. If a test here fails,
the dismissal no longer holds: re-open the Dependabot alert and read the report
in the FILia workspace (bugs/third-party/) before going on.

* GHSA-fhjh-xqqj-cjf5 / CVE-2026-92786 (lightgbm <= 4.7.0): a crafted *text
  model* causes out-of-bounds writes during SHAP prediction (``pred_contrib``).
  We only train models and predict with the in-memory booster; we never load a
  model from text or ask for feature contributions.
* GHSA-rr9w-vmjp-9cg9 / CVE-2026-137940 (pillow <= 13.0.0): ImageMath integer
  divide/modulo with INT32_MIN / -1 raises SIGFPE. We never use ImageMath.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PATTERNS = {
    "lightgbm SHAP / feature contributions (GHSA-fhjh-xqqj-cjf5)": re.compile(r"pred_contrib|predict_contrib"),
    "lightgbm model loaded from file or text (GHSA-fhjh-xqqj-cjf5)": re.compile(
        r"model_file\s*=|model_str\s*=|model_from_string|lgb\.Booster\(|lightgbm\.Booster\("),
    "pillow ImageMath (GHSA-rr9w-vmjp-9cg9)": re.compile(r"ImageMath|lambda_eval|unsafe_eval"),
}


def test_vulnerable_functions_are_not_used():
    hits = []
    for p in ROOT.rglob("*.py"):
        if ".venv" in p.parts or ".claude" in p.parts or p.name == "test_advisories.py":
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        for what, rx in PATTERNS.items():
            for m in rx.finditer(text):
                line = text.count("\n", 0, m.start()) + 1
                hits.append(f"{p.relative_to(ROOT)}:{line}: {what}")
    assert not hits, "a dismissed advisory may be reachable now:\n" + "\n".join(hits)
