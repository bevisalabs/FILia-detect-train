"""Which component of FILia a finding belongs to.

FILia reports every finding as a rule id (``FM-0xx`` media, ``FN-xxx`` names). The rule's
category file in FILia-detect (``rulesets/<set>/<category>.toml``, with an id range) says
which check produced the signal behind it, and so which inspection stage:

=============  ==========================================  =====================================
component      categories (filia-detect rulesets)          stage (FILia docs/ANOMALY-SCANNING.md)
=============  ==========================================  =====================================
identify       media/disguised                             1 identify the real type
structure      media/appended, media/structure,            2 walk the structure
               media/embedded
bitstream      media/bitstream (FM-090…092)                2 coded data (the bet under review)
containers     media/containers                            2 unpack archives
pdf            media/pdf                                   2 PDF keyword scan + lopdf
text-rules     media/code, media/filenames                 3 regular expressions on text regions
names          names/* (FN-…)                              3 file name rules
yara           media/yara (FM-080)                         3 user-installed YARA rule sets
tree-model     ids starting with ML- (future)              4 tree model
stego          extra engine results only (optional)        4 steganography model (in the model
                                                           bundle, off by default in scans: slow)
sandbox        FM-100…119 (FILia's sandbox add-on, rule    5 sandbox
               set filia-sandbox, FILia docs/SANDBOX.md),
               or extra engine results
=============  ==========================================  =====================================

Optional components (``OPTIONAL_COMPONENTS``) are not part of a default scan; the matrix lists
them only when their results are given (``--engine stego=FILE.jsonl``) or FILia is told to run
them (``--set``).

``categories_from_detect`` reads the id ranges from a FILia-detect checkout; without one the
table below (filia-media 2026.12.3, filia-names) is used.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

# (set, category, first id, last id)
DEFAULT_RANGES: list[tuple[str, str, str, int, int]] = [
    ("media", "disguised", "FM", 1, 9),
    ("media", "appended", "FM", 10, 19),
    ("media", "structure", "FM", 20, 29),
    ("media", "embedded", "FM", 30, 39),
    ("media", "code", "FM", 40, 49),
    ("media", "filenames", "FM", 50, 59),
    ("media", "containers", "FM", 60, 69),
    ("media", "pdf", "FM", 70, 79),
    ("media", "yara", "FM", 80, 89),
    ("media", "bitstream", "FM", 90, 99),
    ("names", "shell", "FN", 1, 19),
    ("names", "options", "FN", 20, 29),
    ("names", "unicode", "FN", 30, 49),
    ("names", "extensions", "FN", 50, 69),
    ("names", "platform", "FN", 70, 89),
    ("names", "tools", "FN", 90, 109),
    ("names", "injection", "FN", 110, 129),
    ("names", "secrets", "FN", 130, 139),
]

COMPONENT_OF_CATEGORY = {
    "media/disguised": "identify",
    "media/appended": "structure",
    "media/structure": "structure",
    "media/embedded": "structure",
    "media/bitstream": "bitstream",
    "media/containers": "containers",
    "media/pdf": "pdf",
    "media/code": "text-rules",
    "media/filenames": "text-rules",
    "media/yara": "yara",
}

STAGE_OF_COMPONENT = {
    "identify": "1-identify", "structure": "2-walk", "bitstream": "2-walk", "containers": "2-unpack",
    "pdf": "2-walk", "text-rules": "3-rules", "names": "3-rules", "yara": "3-rules",
    "tree-model": "4-model", "stego": "4-model (optional)", "sandbox": "5-sandbox",
}

# Off by default in FILia's scans; evaluated only when enabled for a run.
OPTIONAL_COMPONENTS = {"stego": "steganography model: part of the model bundle, off by default in scans (slow)"}

# FILia components whose findings say "this was not fully checked" rather than "found":
# they are reported separately (coverage), and also count as detections, as FILia does.
COVERAGE_RULES = {"FM-024": "inspection stopped at a guard", "FM-066": "archive or PDF not fully checked"}

_ID = re.compile(r"([A-Z]+)-(\d+)\Z")


def categories_from_detect(detect: Path) -> list[tuple[str, str, str, int, int]]:
    out = []
    for f in sorted((detect / "rulesets").glob("*/*.toml")):
        with open(f, "rb") as fh:
            d = tomllib.load(fh)
        cat = d.get("category")
        if not cat or "ids" not in cat:
            continue
        m = re.fullmatch(r"([A-Z]+)-(\d+)\.\.([A-Z]+)-(\d+)", cat["ids"])
        if not m:
            continue
        out.append((f.parent.name, cat["id"], m.group(1), int(m.group(2)), int(m.group(4))))
    return out or DEFAULT_RANGES


class Mapper:
    def __init__(self, ranges=None) -> None:
        self.ranges = ranges or DEFAULT_RANGES

    def category(self, rule: str) -> str:
        m = _ID.match(rule)
        if not m:
            return f"other/{rule}"
        prefix, num = m.group(1), int(m.group(2))
        if prefix == "ML":
            return "model/tree"
        if prefix == "FM" and 100 <= num <= 119:
            return "sandbox/sandbox"
        for rset, cat, p, lo, hi in self.ranges:
            if p == prefix and lo <= num <= hi:
                return f"{rset}/{cat}"
        return f"other/{prefix}"

    def component(self, rule: str) -> str:
        cat = self.category(rule)
        if cat.startswith("names/"):
            return "names"
        if cat == "model/tree":
            return "tree-model"
        if cat == "sandbox/sandbox":
            return "sandbox"
        return COMPONENT_OF_CATEGORY.get(cat, cat)
