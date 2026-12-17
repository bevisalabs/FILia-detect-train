"""Fetch the evaluation corpus and write ``<corpus>/index.jsonl``.

Every enabled source of ``corpus/sources.toml`` is downloaded from its original location
into ``<corpus>/<source id>/`` (an untrusted folder: nothing there is executed or imported),
checked against its pinned commit or SHA-256, and listed in the index. Re-running continues
where it stopped: finished sources are skipped (``--force`` redoes them), downloaded files
with the right hash are kept.

    uv run python -I -m corpus.fetch --corpus /home/user/corpus-data/corpus
    uv run python -I -m corpus.fetch --corpus DIR --include mei-camera govdocs1-000 --pin
    uv run python -I -m corpus.fetch --list

Index line (one per file; the tree-model training reads exactly these fields):

    {"path": "<relative to the corpus folder>", "sha256": "...", "label": 0|1,
     "family": "<family or 'clean'>", "group": "<grouping key>", "source": "<source id>",
     "license": "<SPDX or LicenseRef>"}
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

from corpus import sources as S
from fdtlib import manifest as mf

REPO = Path(__file__).resolve().parent.parent
UA = {"User-Agent": "filia-detect-train-corpus/0.1"}
MAX_FILE = 1 << 30
MAX_MEMBER = 256 << 20
GIT_SAFE = [
    "-c", "core.hooksPath=/dev/null", "-c", "core.symlinks=false", "-c", "core.autocrlf=false",
    "-c", "protocol.file.allow=never", "-c", "protocol.ext.allow=never", "-c", "filter.lfs.smudge=",
    "-c", "filter.lfs.process=", "-c", "filter.lfs.required=false", "-c", "submodule.recurse=false",
    "-c", "gc.auto=0", "-c", "maintenance.auto=false",
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def sha256_file(p: Path) -> str:
    return mf.sha256_file(p)


def download(url: str, dest: Path, sha256: str | None = None, max_bytes: int = MAX_FILE) -> str:
    """Download to ``dest`` unless it is already there with the right hash; returns the hash.
    Resumes a partial ``.part`` file with an HTTP range request."""
    if dest.exists() and sha256 and sha256_file(dest) == sha256:
        return sha256
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    headers = dict(UA)
    if have:
        headers["Range"] = f"bytes={have}-"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as r:
        mode = "ab" if have and r.status == 206 else "wb"
        total = have if mode == "ab" else 0
        with open(part, mode) as f:
            while chunk := r.read(1 << 20):
                total += len(chunk)
                if total > max_bytes:
                    raise ValueError(f"{url}: larger than {max_bytes} bytes")
                f.write(chunk)
    got = sha256_file(part)
    if sha256 and got != sha256:
        part.unlink()
        raise ValueError(f"{url}: sha256 mismatch (expected {sha256}, got {got})")
    part.replace(dest)
    return got


def row(corpus: Path, f: Path, src: dict, rel_in_source: str, sha: str | None = None,
        attribution: str = "", license: str | None = None) -> dict:
    label, family = S.label_family(rel_in_source, src)
    return {
        "path": f.relative_to(corpus).as_posix(),
        "sha256": sha or sha256_file(f),
        "label": label,
        "family": family,
        "group": S.group_of(rel_in_source, src, attribution),
        "source": src["id"],
        "license": license or src["license"],
    }


# ------------------------------------------------------------------ kinds


def fetch_generated(src: dict, corpus: Path, args) -> list[dict]:
    from gen.__main__ import write

    return write(corpus / src["id"], corpus, source=src["id"], seed=int(src.get("seed", 20261217)),
                 small=args.small)


def _safe_name(name: str) -> str:
    name = PurePosixPath(urllib.parse.unquote(name)).name
    if not name or name in (".", "..") or "/" in name or "\\" in name or "\0" in name:
        raise ValueError(f"unsafe file name {name!r}")
    return name


def fetch_manifest(src: dict, corpus: Path, args) -> list[dict]:
    m = mf.load(REPO / src["manifest"])
    items = m.items
    cap = src.get("max_files") or args.max_per_source
    if cap and len(items) > cap:
        items = items[:cap]
    out_dir = corpus / src["id"]

    def one(it: mf.Item) -> dict:
        if not it.sha256:
            raise ValueError(f"{it.id}: manifest item without sha256")
        name = _safe_name(urllib.parse.urlparse(it.url).path)
        if src["id"].startswith("openimages"):
            name = f"{it.id}.jpg"
        dest = out_dir / name
        got = download(it.url, dest, it.sha256)
        lic = it.licence if src["license"] == "per-file" else src["license"]
        return row(corpus, dest, src, name, got, attribution=it.attribution, license=lic)

    rows, errors = [], 0
    with ThreadPoolExecutor(args.jobs) as ex:
        futs = [ex.submit(one, it) for it in items]
        for i, fu in enumerate(futs, 1):
            try:
                rows.append(fu.result())
            except Exception as e:  # noqa: BLE001 - keep going, report
                errors += 1
                log(f"  ERROR {src['id']}: {e}")
            if i % 500 == 0:
                log(f"  {src['id']}: {i}/{len(items)}")
    if errors:
        log(f"  {src['id']}: {errors} item(s) failed; re-run to retry")
    return rows


def _git(args: list[str], **kw) -> subprocess.CompletedProcess:
    env = dict(os.environ, GIT_LFS_SKIP_SMUDGE="1", GIT_TERMINAL_PROMPT="0")
    return subprocess.run(["git", *GIT_SAFE, *args], check=True, env=env, **kw)


def fetch_git(src: dict, corpus: Path, args) -> list[dict]:
    slug = src["url"].rstrip("/").split("github.com/")[-1].replace("/", "__")
    gitdir = corpus / ".git-cache" / f"{slug}.git"
    if not gitdir.exists():
        _git(["init", "-q", "--bare", str(gitdir)])
    rev = src["rev"]
    have = subprocess.run(["git", "--git-dir", str(gitdir), "cat-file", "-e", f"{rev}^{{commit}}"],
                          capture_output=True).returncode == 0
    if not have:
        log(f"  git fetch {src['url']} {rev[:10]}")
        _git(["--git-dir", str(gitdir), "fetch", "-q", "--depth", "1", "--filter=blob:none", src["url"], rev])
    listing = _git(["--git-dir", str(gitdir), "ls-tree", "-r", "-z", "--name-only", rev],
                   capture_output=True).stdout.decode("utf-8", "surrogateescape")
    paths = [p for p in listing.split("\0") if p]
    chosen = S.select(paths, src)
    if args.max_per_source and len(chosen) > args.max_per_source:
        chosen = chosen[: args.max_per_source]
    if not chosen:
        log(f"  {src['id']}: no file matches the include globs")
        return []
    work = corpus / src["id"]
    work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        spec = Path(td) / "paths"
        spec.write_bytes(b"\0".join(p.encode("utf-8", "surrogateescape") for p in chosen))
        env_index = Path(td) / "index"
        env = dict(os.environ, GIT_INDEX_FILE=str(env_index), GIT_LFS_SKIP_SMUDGE="1", GIT_TERMINAL_PROMPT="0")
        log(f"  {src['id']}: checkout {len(chosen)} files (blobs fetched on demand)")
        subprocess.run(["git", *GIT_SAFE, "-c", "core.bare=false", "--git-dir", str(gitdir), "--work-tree", str(work),
                        "checkout", "-q", rev, "--pathspec-from-file", str(spec), "--pathspec-file-nul"],
                       check=True, env=env)
    rows = []
    for p in chosen:
        f = work / p
        if f.is_file() and not f.is_symlink():
            rows.append(row(corpus, f, src, p))
    return rows


def _unsafe_member(name: str) -> bool:
    p = PurePosixPath(name.replace("\\", "/"))
    return name.startswith(("/", "\\")) or ".." in p.parts or ":" in name or "\0" in name


def fetch_zip_url(src: dict, corpus: Path, args) -> list[dict]:
    dl = corpus / ".downloads" / src["id"] / _safe_name(urllib.parse.urlparse(src["url"]).path)
    want = None if src["sha256"] == "PIN-ME" else src["sha256"]
    if want is None and not args.pin:
        raise ValueError(f"{src['id']}: sha256 not pinned yet; run with --pin and put the printed hash into sources.toml")
    log(f"  download {src['url']}")
    got = download(src["url"], dl, want, max_bytes=8 << 30)
    if want is None:
        log(f"  {src['id']}: PIN sha256 = {got}")
    if src.get("sha1"):
        h = hashlib.sha1()
        with open(dl, "rb") as f:
            while c := f.read(1 << 20):
                h.update(c)
        if h.hexdigest() != src["sha1"]:
            raise ValueError(f"{src['id']}: sha1 mismatch with the published list")
    work = corpus / src["id"]
    rows = []
    with zipfile.ZipFile(dl) as z:
        names = [i.filename for i in z.infolist() if not i.is_dir()]
        chosen = S.select([n for n in names if not _unsafe_member(n)], src)
        if args.max_per_source:
            chosen = chosen[: args.max_per_source]
        for n in chosen:
            info = z.getinfo(n)
            if info.file_size > MAX_MEMBER:
                continue
            dest = work / n
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists() or dest.stat().st_size != info.file_size:
                with z.open(info) as r, open(dest, "wb") as w:
                    shutil.copyfileobj(r, w)
            rows.append(row(corpus, dest, src, n))
    return rows


KINDS = {"generated": fetch_generated, "manifest": fetch_manifest, "git": fetch_git, "zip-url": fetch_zip_url}


# ------------------------------------------------------------------ main


def write_index(corpus: Path, ids: list[str]) -> Path:
    rows = []
    for sid in ids:
        st = corpus / ".state" / f"{sid}.rows.jsonl"
        if st.exists():
            with open(st, encoding="utf-8") as f:
                rows += [json.loads(line) for line in f if line.strip()]
    rows.sort(key=lambda r: r["path"])
    out = corpus / "index.jsonl"
    tmp = out.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({k: r[k] for k in ("path", "sha256", "label", "family", "group", "source", "license")},
                               ensure_ascii=False) + "\n")
    tmp.replace(out)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--corpus", type=Path, help="corpus folder (outside the repository)")
    ap.add_argument("--sources", type=Path, default=S.DEFAULT)
    ap.add_argument("--include", nargs="*", default=[], help="also fetch these disabled sources (local evaluation only)")
    ap.add_argument("--only", nargs="*", help="fetch only these sources (index still lists every finished one)")
    ap.add_argument("--force", action="store_true", help="redo finished sources")
    ap.add_argument("--pin", action="store_true", help="accept zip-url sources without a pinned sha256 and print it")
    ap.add_argument("--small", action="store_true", help="generator: skip the zip bombs")
    ap.add_argument("--max-per-source", type=int, default=0, help="cap files per source (quick runs)")
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--list", action="store_true", help="print the sources and exit")
    a = ap.parse_args(argv)

    srcs = S.load(a.sources)
    if a.list:
        for s in srcs:
            on = "on " if s["enabled"] else "off"
            print(f"{on} {s['id']:26} {s['kind']:10} label={s['label']} {s['license']:40} "
                  f"{'' if s['enabled'] else '(' + s['disabled_reason'] + ')'}")
        return 0
    if not a.corpus:
        ap.error("--corpus is required")
    corpus = a.corpus.resolve()
    if REPO in corpus.parents or corpus == REPO:
        ap.error("the corpus must live outside the repository")
    known = {s["id"] for s in srcs}
    for sid in a.include + (a.only or []):
        if sid not in known:
            ap.error(f"unknown source {sid}")
    wanted = [s for s in srcs if s["kind"] != "documented" and (s["enabled"] or s["id"] in a.include)]
    if a.only:
        wanted = [s for s in wanted if s["id"] in a.only]
    (corpus / ".state").mkdir(parents=True, exist_ok=True)
    failed = []
    for s in wanted:
        st = corpus / ".state" / f"{s['id']}.rows.jsonl"
        if st.exists() and not a.force:
            log(f"{s['id']}: done before, skipped (--force to redo)")
            continue
        log(f"{s['id']}: fetching ({s['kind']}, licence {s['license']})")
        try:
            rows = KINDS[s["kind"]](s, corpus, a)
        except Exception as e:  # noqa: BLE001 - one source failing must not stop the others
            log(f"{s['id']}: FAILED: {e}")
            failed.append(s["id"])
            continue
        tmp = st.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        tmp.replace(st)
        log(f"{s['id']}: {len(rows)} files ({sum(r['label'] for r in rows)} bad)")
    ids = [s["id"] for s in srcs if (corpus / ".state" / f"{s['id']}.rows.jsonl").exists()
           and (s["enabled"] or s["id"] in a.include or (a.only and s["id"] in a.only))]
    out = write_index(corpus, ids)
    n = sum(1 for _ in open(out, encoding="utf-8"))
    log(f"index: {out} ({n} files from {len(ids)} sources){'; failed: ' + ', '.join(failed) if failed else ''}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
