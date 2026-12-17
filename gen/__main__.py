"""Write the synthetic corpus families to a folder and print/return their index rows.

    uv run python -I -m gen --out /home/user/corpus-data/corpus/gen-synthetic [--seed N] [--small]

Files land in ``<out>/<family>/<name>``; the rows (corpus/index.jsonl format, paths relative
to ``--root``, default the parent of ``--out``) go to ``<out>/rows.jsonl``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from gen import bad

LICENSE = "MIT OR Apache-2.0"  # generated here, same licence as this repository


def write(out: Path, root: Path, source: str = "gen-synthetic", seed: int = 20261217,
          small: bool = False, only: list[str] | None = None) -> list[dict]:
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    seen: set[Path] = set()
    for s in bad.generate(seed=seed, only=only, small=small):
        if "/" in s.name or "\0" in s.name or s.name in (".", ".."):
            raise ValueError(f"generated name {s.name!r} is not a single file name")
        folder = "clean-controls" if s.label == 0 else s.family
        p = out / folder / s.name
        if p in seen:
            raise ValueError(f"duplicate generated path {p}")
        seen.add(p)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(s.data)
        rows.append({
            "path": str(p.relative_to(root)),
            "sha256": hashlib.sha256(s.data).hexdigest(),
            "label": s.label,
            "family": s.family,
            "group": s.group,
            "source": source,
            "license": LICENSE,
        })
    with open(out / "rows.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--root", type=Path, help="index paths are relative to this (default: parent of --out)")
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--small", action="store_true", help="skip the zip bombs")
    ap.add_argument("--only", nargs="*", help=f"families: {', '.join(bad.FAMILIES)}")
    a = ap.parse_args(argv)
    rows = write(a.out.resolve(), (a.root or a.out.parent).resolve(), seed=a.seed, small=a.small, only=a.only)
    print(f"wrote {len(rows)} files ({sum(r['label'] for r in rows)} bad) to {a.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
