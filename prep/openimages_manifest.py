"""Build a pinned cover manifest from Open Images (CC BY 2.0 subset).

Open Images publishes per-image metadata (licence, author, landing page) as CSV, and CVDF hosts
the images (rescaled to at most 1024 px on the long side) in the public S3 bucket
``open-images-dataset`` (anonymous access; key ``<subset>/<ImageID>.jpg``).

This script:
  1. downloads the metadata CSV into an *untrusted* directory,
  2. keeps rows whose licence is CC BY 2.0 (permissive, OK for the default build),
  3. samples N rows deterministically (seed),
  4. downloads each image once to pin its SHA-256 (trust on first use),
  5. writes ``data/<name>.toml``.

Run it with ``python -I`` (isolated mode), because it reads downloaded files:

    uv run --group prep python -I -m prep.openimages_manifest \
        --subset validation --n 64 --out data/covers-openimages-starter.toml \
        --work /tmp/fdt-untrusted/openimages

For the full training set use ``--subset train --n 100000`` (≈ 25 GB of images); run that on the
CPU prep instance, not on a laptop at home, so the downloads stay inside AWS.
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fdtlib import manifest as mf

CSV_URLS = {
    "validation": "https://storage.googleapis.com/openimages/2018_04/validation/validation-images-with-rotation.csv",
    "test": "https://storage.googleapis.com/openimages/2018_04/test/test-images-with-rotation.csv",
    # Only the boxable subset is in the CVDF bucket; the full 9 M-image list mostly gives 404s.
    "train": "https://storage.googleapis.com/openimages/2018_04/train/train-images-boxable-with-rotation.csv",
}
IMAGE_URL = "https://open-images-dataset.s3.amazonaws.com/{subset}/{image_id}.jpg"
LICENCE_MAP = {
    "https://creativecommons.org/licenses/by/2.0/": "CC-BY-2.0",
}
MAX_IMAGE_BYTES = 30 * 1024 * 1024
# The train split's metadata CSV is 3.35 GB (2018_04); the cap only guards against a runaway download.
MAX_CSV_BYTES = 6 * 1024**3
# Columns kept per row: the train CSV has ~9 M rows, full dicts would need ~10 GB of RAM.
KEEP = ("ImageID", "Author", "Title", "OriginalLandingURL")
UA = {"User-Agent": "filia-detect-train-prep/0.1"}


def fetch(url: str, dest: Path, max_bytes: int, tries: int = 5) -> None:
    """Download with retries: a DNS or connection hiccup must not end a 100k-image run."""
    for attempt in range(1, tries + 1):
        try:
            return _fetch_once(url, dest, max_bytes)
        except urllib.error.HTTPError as e:
            if e.code < 500 or attempt == tries:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == tries:
                raise
        time.sleep(2**attempt)


def _fetch_once(url: str, dest: Path, max_bytes: int) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
        total = 0
        while chunk := r.read(1 << 20):
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f"{url}: larger than {max_bytes} bytes")
            f.write(chunk)
    tmp.replace(dest)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--subset", choices=sorted(CSV_URLS), default="validation")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--work", type=Path, required=True, help="untrusted download directory")
    ap.add_argument("--jobs", type=int, default=16)
    args = ap.parse_args(argv)

    work = args.work.resolve()
    csv_path = work / f"{args.subset}-metadata.csv"
    if not csv_path.exists():
        print(f"downloading metadata CSV for {args.subset} ...", file=sys.stderr)
        fetch(CSV_URLS[args.subset], csv_path, max_bytes=MAX_CSV_BYTES)

    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            lic = LICENCE_MAP.get(row.get("License", ""))
            if lic and row.get("Subset", args.subset) == args.subset:
                rows.append(({k: row.get(k, "") for k in KEEP}, lic))
    rows.sort(key=lambda r: r[0]["ImageID"])
    random.Random(args.seed).shuffle(rows)
    # A few spare candidates, in the same fixed order: an image missing from the bucket is
    # skipped and the next one taken, so the result stays deterministic.
    rows = rows[: args.n + max(16, args.n // 50)]
    print(f"{len(rows)} CC BY 2.0 candidates for {args.n} items", file=sys.stderr)

    def pin(entry):
        row, lic = entry
        iid = row["ImageID"]
        if not all(c in "0123456789abcdef" for c in iid):
            raise ValueError(f"unexpected ImageID {iid!r}")
        url = IMAGE_URL.format(subset=args.subset, image_id=iid)
        dest = work / "images" / f"{iid}.jpg"
        if not dest.exists():
            try:
                fetch(url, dest, MAX_IMAGE_BYTES)
            except urllib.error.HTTPError as e:
                if e.code in (403, 404):
                    return None
                raise
        attribution = f"{row.get('Author', '')} - {row.get('Title', '')} - {row.get('OriginalLandingURL', '')}"
        return mf.Item(
            id=iid, url=url, sha256=mf.sha256_file(dest), licence=lic, label="clean",
            family="openimages", attribution=attribution,
        )

    with ThreadPoolExecutor(args.jobs) as ex:
        found = list(ex.map(pin, rows))
    items = [i for i in found if i is not None][: args.n]
    print(f"{found.count(None)} candidates missing in the bucket, skipped", file=sys.stderr)
    if len(items) < args.n:
        raise SystemExit(f"only {len(items)} of {args.n} images available")

    m = mf.Manifest(
        name=args.name or args.out.stem,
        family="openimages",
        kind="cover",
        ship_ok=True,
        description=(
            f"Open Images {args.subset} subset, CC BY 2.0 only, n={len(items)}, seed={args.seed}. "
            "Images from the CVDF bucket open-images-dataset (rescaled to <=1024 px). "
            "Attribution required when redistributing images; weights: see docs/PLAN.md."
        ),
        items=items,
    )
    mf.dump(m, args.out)
    print(f"wrote {args.out} ({len(items)} items)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
