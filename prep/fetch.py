"""Download every item of one or more manifests and verify its SHA-256.

Files land in ``<raw>/<family>/<id><ext>`` (an untrusted directory; nothing is executed or
imported from it). Existing files with the right hash are skipped, so the step is resumable.
Writes ``<raw>/raw_index.jsonl`` for the next step.

Supported URL schemes: https://, s3:// (anonymous unless --s3-signed), file:// (own photos).

    uv run --group prep python -I -m prep.fetch data/covers-openimages-starter.toml --raw /data/raw
"""

from __future__ import annotations

import argparse
import shutil
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from fdtlib import jsonl
from fdtlib import manifest as mf

MAX_BYTES = 64 * 1024 * 1024
UA = {"User-Agent": "filia-detect-train-prep/0.1"}


def _download(url: str, dest: Path, s3_signed: bool) -> None:
    tmp = dest.with_name(dest.name + ".part")
    u = urllib.parse.urlparse(url)
    if u.scheme == "https":
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
            total = 0
            while chunk := r.read(1 << 20):
                total += len(chunk)
                if total > MAX_BYTES:
                    raise ValueError(f"{url}: exceeds {MAX_BYTES} bytes")
                f.write(chunk)
    elif u.scheme == "s3":
        import boto3
        from botocore import UNSIGNED
        from botocore.config import Config

        cfg = None if s3_signed else Config(signature_version=UNSIGNED)
        s3 = boto3.client("s3", config=cfg)
        head = s3.head_object(Bucket=u.netloc, Key=u.path.lstrip("/"))
        if head["ContentLength"] > MAX_BYTES:
            raise ValueError(f"{url}: exceeds {MAX_BYTES} bytes")
        s3.download_file(u.netloc, u.path.lstrip("/"), str(tmp))
    elif u.scheme == "file":
        shutil.copyfile(urllib.request.url2pathname(u.path), tmp)
    else:
        raise ValueError(f"unsupported URL scheme: {url}")
    tmp.replace(dest)


def fetch_item(item: mf.Item, raw: Path, s3_signed: bool, pin: bool) -> dict:
    ext = Path(urllib.parse.urlparse(item.url).path).suffix.lower()
    if not ext or len(ext) > 6 or not ext[1:].isalnum():
        ext = ".bin"
    if not item.id.replace("-", "").replace("_", "").isalnum():
        raise ValueError(f"unsafe item id {item.id!r}")
    dest = raw / item.family / f"{item.id}{ext}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not (dest.exists() and item.sha256 and mf.sha256_file(dest) == item.sha256):
        _download(item.url, dest, s3_signed)
    got = mf.sha256_file(dest)
    if item.sha256 and got != item.sha256:
        dest.unlink()
        raise ValueError(f"{item.id}: sha256 mismatch (expected {item.sha256}, got {got})")
    if not item.sha256 and not pin:
        dest.unlink()
        raise ValueError(f"{item.id}: manifest has no sha256; re-run with --pin to trust on first use")
    return {
        "id": item.id, "path": str(dest.relative_to(raw)), "sha256": got, "family": item.family,
        "licence": item.licence, "label": item.label,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("manifests", nargs="+", type=Path)
    ap.add_argument("--raw", type=Path, required=True, help="untrusted download directory")
    ap.add_argument("--jobs", type=int, default=32)
    ap.add_argument("--s3-signed", action="store_true", help="use AWS credentials for s3:// URLs")
    ap.add_argument("--pin", action="store_true", help="accept items without sha256 (TOFU)")
    ap.add_argument("--only-shippable", action="store_true",
                    help="skip manifests with ship_ok = false (default build)")
    args = ap.parse_args(argv)

    raw = args.raw.resolve()
    raw.mkdir(parents=True, exist_ok=True)
    items = []
    for p in args.manifests:
        m = mf.load(p)
        if args.only_shippable and not m.ship_ok:
            print(f"skip {p}: ship_ok = false", file=sys.stderr)
            continue
        items += m.items

    rows, errors = [], 0
    with ThreadPoolExecutor(args.jobs) as ex:
        futs = {ex.submit(fetch_item, it, raw, args.s3_signed, args.pin): it for it in items}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                rows.append(fut.result())
            except Exception as e:  # keep going; report at the end
                errors += 1
                print(f"ERROR {futs[fut].id}: {e}", file=sys.stderr)
            if i % 1000 == 0:
                print(f"{i}/{len(items)}", file=sys.stderr)
    rows.sort(key=lambda r: (r["family"], r["id"]))
    jsonl.write(raw / "raw_index.jsonl", rows)
    print(f"fetched {len(rows)} items, {errors} errors -> {raw / 'raw_index.jsonl'}", file=sys.stderr)
    return 1 if errors and not rows else 0


if __name__ == "__main__":
    raise SystemExit(main())
