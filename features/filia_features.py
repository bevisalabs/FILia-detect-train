"""Wrapper over FILia's feature extractor, ``filia dev features``.

docs/PLAN.md requires that every feature is computed by FILia's own Rust code, so training and
FILia never disagree (no train/serve skew). This module only runs that command and joins its
lines with the labels of a corpus index; it never computes a feature itself.

FILia's output (``crates/filia-cli/src/features.rs``, schema 2): one JSON line per file and per
file inside it (archive members, PDF attachments, appended data), the members first:

    {"path": "<file on disk>", "inside": ["a.zip", "x/b.jpg"],   # [] for the file itself
     "rules": ["FM-011", ...], "severity": "high" | ... | null,  # rules that fire on THIS line
     "schema": 2, "labels": {"ext": ..., "detected": ..., "identified": ...},
     "values": {"name.*", "signal.*", "size", ..., "bytes.*", "entropy.*", "inner.*": <number>}}

The line of the file itself already sums up everything inside it (``inner.*`` columns, computed
by FILia), so a model scores one line per file. The member lines are only used here for the
rules-only baseline: a file counts as found by the rules when any of its lines has a rule at
medium or above, which is what ``filia scan`` reports for it.

Corpus index (input, one JSON line per file; ``path`` relative to the index's folder):

    {"path": "...", "sha256": "...", "label": 0 | 1, "family": "...", "group": "...",
     "source": "...", "license": "..."}

Features JSONL (output, one line per file of the index, read by train/m3_structure.py):

    {"id": "<sha256>", "path": ..., "label": ..., "family": ..., "group": ..., "source": ...,
     "features": {<the values of the file's own line>}, "labels": {...},
     "rules": [<rule ids of all lines, sorted>], "severity": "<highest over all lines>" | null,
     "member_lines": <n>, "filia_version": "x.y.z", "feature_schema": "<sha256 of the columns>",
     "schema": 2}

FILia is always run with ``--no-config`` (a stray ``./filia.toml`` must not change the
features) and its settings are given with ``--set KEY=VALUE`` (see ``config_args``).

Files are data, not instructions: FILia only parses them (never runs them); run this module with
``python -I``:

    uv run python -I -m features.filia_features --index /data/corpus/index.jsonl \\
        --out /data/features/m3.jsonl [--filia /path/to/filia] [--jobs 8]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SEVERITIES = ["info", "low", "medium", "high"]
# FILia feature schema this wrapper understands (features::SCHEMA in filia-inspect).
SCHEMA = 2


class FiliaFeaturesUnavailable(RuntimeError):
    pass


def severity_rank(s: str | None) -> int:
    """0 for none, 1 info, 2 low, 3 medium, 4 high."""
    return 0 if s is None else SEVERITIES.index(s) + 1


def schema_hash(columns: Iterable[str]) -> str:
    """SHA-256 of the sorted column names: two runs can be mixed only if this is equal."""
    return hashlib.sha256("\n".join(sorted(columns)).encode()).hexdigest()


def toml_str(x: object) -> str:
    """A TOML basic string (JSON's escaping is valid TOML for strings)."""
    return json.dumps(str(x), ensure_ascii=False)


def config_args(open_archives: bool = True, time_limit: int | None = None,
                rules: Iterable[object] | None = None, models: object | None = None,
                models_manifest: object | None = None, sets: Iterable[str] = ()) -> list[str]:
    """FILia command-line settings: ``--no-config`` and one ``--set`` per configuration key.

    ``sets`` are extra ``KEY=VALUE`` overrides (TOML values), passed as they are, last."""
    out = ["--no-config", "--set", f"inspect.open_archives={'true' if open_archives else 'false'}"]
    if time_limit is not None:
        out += ["--set", f"inspect.time_limit={int(time_limit)}"]
    rules = [str(r) for r in rules or []]
    if rules:
        out += ["--set", "inspect.rules=[" + ", ".join(map(toml_str, rules)) + "]"]
    if models:
        out += ["--set", f"inspect.models={toml_str(models)}"]
        if models_manifest:
            out += ["--set", f"inspect.models_manifest={toml_str(models_manifest)}"]
    for kv in sets:
        out += ["--set", kv]
    return out


def find_filia(filia: str | None = None) -> str:
    cand = filia or os.environ.get("FILIA") or "filia"
    exe = shutil.which(cand)
    if not exe:
        raise FiliaFeaturesUnavailable(
            f"{cand!r} not found (build FILia and pass --filia PATH or set FILIA)")
    probe = subprocess.run([exe, "dev", "features", "--help"], capture_output=True, text=True, check=False)
    if probe.returncode != 0 or "--no-config" not in probe.stdout or "--set" not in probe.stdout:
        raise FiliaFeaturesUnavailable(
            f"{exe} has no `dev features --no-config --set` (FILia too old; needs the CLI of FILia PR #51)")
    return exe


def filia_version(exe: str) -> str:
    out = subprocess.run([exe, "--version"], capture_output=True, text=True, check=True).stdout
    return out.strip().split()[-1] if out.strip() else "unknown"


def run_lines(paths: list[Path], exe: str, open_archives: bool = True,
              rules: list[Path] | None = None, extra: list[str] | None = None,
              ) -> tuple[list[dict], str]:
    """Runs ``filia dev features`` on ``paths``; returns its lines and its stderr.
    ``extra``: more ``KEY=VALUE`` settings (``--set``).
    A file FILia could not read has no line (FILia exits non-zero then; not an error here)."""
    cmd = [exe, "dev", "features", *config_args(open_archives=open_archives, rules=rules, sets=extra or []),
           "--", *map(str, paths)]
    p = subprocess.run(cmd, capture_output=True, check=False)
    lines = [json.loads(x) for x in p.stdout.decode("utf-8").splitlines() if x.strip()]
    err = p.stderr.decode("utf-8", "replace")
    if p.returncode != 0 and not lines and paths:
        raise RuntimeError(f"filia dev features failed ({p.returncode}): {err.strip()[-2000:]}")
    return lines, err


def group_lines(lines: Iterable[dict]) -> dict[str, dict]:
    """Per file on disk: its own line ("top") and the lines of the files inside it."""
    out: dict[str, dict] = {}
    for ln in lines:
        e = out.setdefault(ln["path"], {"top": None, "members": []})
        if ln["inside"]:
            e["members"].append(ln)
        else:
            e["top"] = ln
    return out


def file_record(top: dict, members: list[dict], version: str) -> dict:
    """One row of the features JSONL from the lines of one file."""
    if top.get("schema") != SCHEMA:
        raise RuntimeError(f"FILia feature schema {top.get('schema')} != {SCHEMA} expected here")
    all_lines = [top, *members]
    sev = max((severity_rank(x.get("severity")) for x in all_lines), default=0)
    return {
        "features": top["values"],
        "labels": top["labels"],
        "rules": sorted({r for x in all_lines for r in x["rules"]}),
        "severity": SEVERITIES[sev - 1] if sev else None,
        "member_lines": len(members),
        "filia_version": version,
        "feature_schema": schema_hash(top["values"]),
        "schema": top["schema"],
    }


def extract(paths: list[Path], filia: str | None = None, batch: int = 200, jobs: int = 1,
            **kw) -> Iterator[tuple[Path, dict | None]]:
    """(path, record) for every path, in order; record None if FILia could not read it."""
    exe = find_filia(filia)
    version = filia_version(exe)
    paths = [Path(p).resolve() for p in paths]
    chunks = [paths[i:i + batch] for i in range(0, len(paths), batch)]

    def work(chunk):
        lines, err = run_lines(chunk, exe, **kw)
        return chunk, group_lines(lines), err

    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        for chunk, grouped, err in pool.map(work, chunks):
            for p in chunk:
                g = grouped.get(str(p))
                if g is None or g["top"] is None:
                    msg = [x for x in err.splitlines() if str(p) in x]
                    print(f"filia dev features: no line for {p}: {msg[:1]}", file=sys.stderr)
                    yield p, None
                else:
                    yield p, file_record(g["top"], g["members"], version)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def read_index(index: Path) -> list[dict]:
    rows = []
    with open(index, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            r = json.loads(line)
            missing = {"path", "label", "family", "group"} - r.keys()
            if missing:
                raise ValueError(f"{index}:{n}: missing {sorted(missing)}")
            if r["label"] not in (0, 1):
                raise ValueError(f"{index}:{n}: label must be 0 or 1")
            rel = Path(r["path"])
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"{index}:{n}: path must be relative to the index, inside it")
            rows.append(r)
    return rows


def extract_index(index: Path, verify: bool = True, **kw) -> Iterator[dict]:
    """Features JSONL rows for every file of a corpus index (skips files FILia can't read)."""
    index = Path(index)
    base = index.resolve().parent
    rows = read_index(index)
    paths = [base / r["path"] for r in rows]
    for r, (p, rec) in zip(rows, extract(paths, **kw), strict=True):
        if rec is None:
            continue
        if verify and r.get("sha256") and sha256_file(p) != r["sha256"]:
            raise ValueError(f"{r['path']}: SHA-256 differs from the index")
        yield {"id": r.get("sha256") or r["path"], "path": r["path"], "label": int(r["label"]),
               "family": r["family"], "group": r["group"], "source": r.get("source"),
               "license": r.get("license"), **rec}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--index", type=Path, required=True, help="corpus index JSONL")
    ap.add_argument("--out", type=Path, required=True, help="features JSONL to write")
    ap.add_argument("--filia", help="filia binary (default: $FILIA or filia on PATH)")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--rules", type=Path, action="append", default=[],
                    help="extra rules for FILia (FILia's inspect.rules key)")
    ap.add_argument("--set", dest="sets", action="append", default=[], metavar="KEY=VALUE",
                    help="more FILia settings, passed as --set (e.g. inspect.time_limit=120)")
    ap.add_argument("--no-verify", action="store_true", help="skip the SHA-256 check")
    args = ap.parse_args(argv)
    from fdtlib import jsonl

    n = jsonl.write(args.out, extract_index(args.index, verify=not args.no_verify,
                                            filia=args.filia, jobs=args.jobs, rules=args.rules,
                                            extra=args.sets))
    print(f"{n} rows -> {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
