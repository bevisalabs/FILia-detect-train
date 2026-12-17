"""Read and check ``corpus/sources.toml``; path globbing and group keys shared by the fetcher."""

from __future__ import annotations

import random
import re
import tomllib
from functools import lru_cache
from pathlib import Path, PurePosixPath

KINDS = {"generated", "manifest", "git", "zip-url", "documented"}
GROUPS = {"source", "dir", "stem", "dir+stem", "attribution", "generator"}
DEFAULT = Path(__file__).with_name("sources.toml")


class SourceError(ValueError):
    pass


def load(path: str | Path = DEFAULT) -> list[dict]:
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    out, seen = [], set()
    for s in raw.get("source", []):
        sid = s.get("id", "")
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", sid):
            raise SourceError(f"bad source id {sid!r}")
        if sid in seen:
            raise SourceError(f"duplicate source id {sid}")
        seen.add(sid)
        kind = s.get("kind")
        if kind not in KINDS:
            raise SourceError(f"{sid}: unknown kind {kind!r}")
        for key in ("label", "family", "license", "license_evidence", "enabled"):
            if key not in s:
                raise SourceError(f"{sid}: missing {key}")
        if s["label"] not in (0, 1):
            raise SourceError(f"{sid}: label must be 0 or 1")
        if s.get("group", "source") not in GROUPS:
            raise SourceError(f"{sid}: unknown group strategy {s.get('group')!r}")
        unclear = s["license"].startswith("LicenseRef-unclear")
        if s["enabled"] and (unclear or kind == "documented"):
            raise SourceError(f"{sid}: a source with an unclear licence or no fetch must not be enabled")
        if not s["enabled"] and not s.get("disabled_reason"):
            raise SourceError(f"{sid}: disabled sources must say why (disabled_reason)")
        if kind == "git":
            if not s.get("url", "").startswith("https://") or not re.fullmatch(r"[0-9a-f]{40}", s.get("rev", "")):
                raise SourceError(f"{sid}: git sources need an https url and a full commit id as rev")
            if not s.get("include"):
                raise SourceError(f"{sid}: git sources need include globs")
        if kind == "zip-url":
            sha = s.get("sha256", "")
            if sha != "PIN-ME" and not re.fullmatch(r"[0-9a-f]{64}", sha):
                raise SourceError(f"{sid}: zip-url needs sha256 (or PIN-ME to pin on first use)")
        if kind == "manifest" and not s.get("manifest"):
            raise SourceError(f"{sid}: manifest sources need `manifest`")
        out.append(s)
    return out


@lru_cache(maxsize=1024)
def _glob_re(pattern: str) -> re.Pattern[str]:
    i, out = 0, []
    while i < len(pattern):
        c = pattern[i]
        if pattern.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
            continue
        if pattern.startswith("**", i):
            out.append(".*")
            i += 2
            continue
        if c == "*":
            out.append("[^/]*")
        elif c == "?":
            out.append("[^/]")
        else:
            out.append(re.escape(c))
        i += 1
    return re.compile("".join(out) + r"\Z", re.DOTALL)


def glob_match(path: str, pattern: str) -> bool:
    """Match a POSIX relative path against a glob: ``*`` stays inside a folder, ``**`` crosses
    folders, a pattern matches the whole path."""
    return _glob_re(pattern).match(path) is not None


def select(paths: list[str], src: dict) -> list[str]:
    inc, exc = src.get("include", ["**"]), src.get("exclude", [])
    chosen = sorted(p for p in paths if any(glob_match(p, g) for g in inc)
                    and not any(glob_match(p, g) for g in exc))
    cap = src.get("max_files")
    if cap and len(chosen) > cap:
        rng = random.Random(f"{src.get('seed', 0)}:{src['id']}")
        chosen = sorted(rng.sample(chosen, cap))
    return chosen


def label_family(path: str, src: dict) -> tuple[int, str]:
    for m in src.get("map", []):
        if glob_match(path, m["glob"]):
            return int(m.get("label", src["label"])), m.get("family", src["family"])
    return int(src["label"]), src["family"]


_NUMBERING = re.compile(r"\s*\(\d+\)$")


def group_of(path: str, src: dict, attribution: str = "") -> str:
    """The grouping key for grouped splits, prefixed with the source id."""
    how = src.get("group", "source")
    p = PurePosixPath(path)
    stem = _NUMBERING.sub("", p.stem) or p.stem
    if how == "dir":
        key = p.parts[0] if len(p.parts) > 1 else "."
    elif how == "stem":
        key = stem
    elif how == "dir+stem":
        key = f"{p.parts[0] if len(p.parts) > 1 else '.'}/{stem}"
    elif how == "attribution":
        key = (attribution.split(" - ")[0].split(" (")[0].strip() or "unknown")
        key = key.split(" ")[0] if attribution.endswith("(PyPI)") else key
    else:
        key = ""
    return f"{src['id']}/{key}" if key else src["id"]
