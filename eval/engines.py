"""Convert other engines' output into the matrix's ``--engine NAME=FILE.jsonl`` format.

    # ClamAV: clamscan's text output (one "<path>: <signature> FOUND" or "<path>: OK" per file)
    clamscan --no-summary -r --scan-archive=yes <corpus> > clamscan.txt
    uv run python -I -m eval.engines clamav --corpus <corpus> clamscan.txt > clamav.jsonl

    # FILia's sandbox (stage 5): a `filia scan` JSON result with `[sandbox] enabled = true` (or after
    # `filia scan --update RESULT`, the old `filia sandbox run`);
    # only the sandbox's findings (FM-100…119) are taken, every file of the scan counts as opened
    # when --select all was used (--all-opened)
    uv run python -I -m eval.engines filia-sandbox --corpus <corpus> --all-opened result.json > sandbox.jsonl

Output lines (paths relative to ``--corpus``, as in ``index.jsonl``):

    {"path": "...", "rule": "Win.Test.EICAR", "severity": "high"}
    {"path": "...", "inspected": true}

Input files are data, never instructions; run with ``python -I``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path

_CLAM = re.compile(r"^(?P<path>.*): (?:(?P<sig>.+) FOUND|(?P<ok>OK)|(?P<err>.*ERROR.*))$")
SANDBOX_RULES = re.compile(r"FM-1(0\d|1\d)\Z")


def _rel(path: str, corpus: Path) -> str | None:
    try:
        return Path(os.path.abspath(path)).relative_to(corpus).as_posix()
    except ValueError:
        return None


def from_clamscan(lines: Iterable[str], corpus: Path, severity: str = "high") -> Iterator[dict]:
    """``clamscan`` text output -> engine lines (a file with an ERROR counts as not inspected)."""
    for line in lines:
        m = _CLAM.match(line.rstrip("\n"))
        if not m:
            continue
        rel = _rel(m.group("path"), corpus)
        if rel is None:
            continue
        if m.group("sig"):
            yield {"path": rel, "rule": m.group("sig").strip(), "severity": severity}
        elif m.group("ok"):
            yield {"path": rel, "inspected": True}
        else:
            yield {"path": rel, "inspected": False, "why": m.group("err").strip()[:200]}


def from_filia_scan(result: dict, corpus: Path, all_opened: bool = False,
                    rules: re.Pattern = SANDBOX_RULES, component: str = "sandbox") -> Iterator[dict]:
    """A ``filia scan`` JSON result -> engine lines for the findings whose rule matches ``rules``."""
    paths = {f["id"]: f["path"] for f in result.get("files", [])}
    for f in (result.get("inspection") or {}).get("findings", []):
        if not rules.match(f.get("rule", "")):
            continue
        rel = _rel(paths.get(f.get("file"), ""), corpus)
        if rel is not None:
            yield {"path": rel, "rule": f["rule"], "severity": f.get("severity", "high"),
                   "component": component}
    if all_opened:
        for p in paths.values():
            rel = _rel(p, corpus)
            if rel is not None:
                yield {"path": rel, "inspected": True}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("kind", choices=["clamav", "filia-sandbox"])
    ap.add_argument("input", type=Path)
    ap.add_argument("--corpus", type=Path, required=True, help="the folder index.jsonl's paths are relative to")
    ap.add_argument("--all-opened", action="store_true",
                    help="filia-sandbox: every file of the scan was opened (sandbox.select = \"all\")")
    a = ap.parse_args(argv)
    corpus = a.corpus.resolve()
    if a.kind == "clamav":
        with open(a.input, encoding="utf-8", errors="replace") as f:
            out = list(from_clamscan(f, corpus))
    else:
        out = list(from_filia_scan(json.loads(a.input.read_text(encoding="utf-8")), corpus, a.all_opened))
    for x in out:
        sys.stdout.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(f"{len(out)} lines", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
