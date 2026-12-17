"""Turn downloaded images into cover JPEG tiles and assign train/val/test splits by source.

For each source image (untrusted input, decoded with Pillow under size limits):
  * convert to luminance (8-bit grayscale),
  * downscale by a random factor (keeps camera noise statistics varied),
  * cut ``--tiles-per-image`` random ``--tile`` x ``--tile`` crops on the 8x8 grid,
  * compress each crop with libjpeg (via jpeglib) at a random quality from ``--qfs``,
  * re-encode once from DCT so covers and stego go through the same encoder path.

Splits are decided per *source image* (hash of its SHA-256), never per tile, so no source leaks
between train, val and test. Families in ``--eval-only-families`` (e.g. ALASKA2, BOSSbase, which
must not train shipped weights) all go to ``test``.

Run in isolated mode because it decodes downloaded files:

    uv run --group prep python -I -m prep.covers --raw /data/raw --out /data/work --tile 256
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from fdtlib import jsonl

SPLITS = (("train", 0.80), ("val", 0.90), ("test", 1.00))


def split_for(sha256: str, family: str, seed: int, eval_only: set[str]) -> str:
    if family in eval_only:
        return "test"
    h = hashlib.sha256(f"{seed}:{sha256}".encode()).digest()
    u = int.from_bytes(h[:8], "big") / 2**64
    for name, upper in SPLITS:
        if u < upper:
            return name
    return "test"


def _rng(*parts) -> np.random.Generator:
    h = hashlib.sha256(":".join(map(str, parts)).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "big"))


def make_tiles(job: tuple) -> list[dict]:
    row, raw, out, tile, k, qfs, seed, split = job
    import jpeglib
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = 80_000_000  # decompression-bomb guard
    src = raw / row["path"]
    rows = []
    try:
        with Image.open(src) as im:
            im.draft("L", (tile * 2, tile * 2))  # cheap JPEG downscale on decode
            g = im.convert("L")
            g.load()
    except Exception as e:
        print(f"skip {row['id']}: {e}", file=sys.stderr)
        return rows
    rng = _rng(seed, row["sha256"])
    w, h = g.size
    if min(w, h) < tile:
        return rows
    # random downscale so the short side lands in [tile, min(short, 2*tile)]
    short = min(w, h)
    target = int(rng.uniform(tile, max(tile, min(short, 2 * tile)) + 1))
    if target < short:
        f = target / short
        g = g.resize((max(tile, round(w * f)), max(tile, round(h * f))), Image.Resampling.LANCZOS)
    arr = np.asarray(g, dtype=np.uint8)
    H, W = arr.shape
    for t in range(k):
        cover_id = f"{row['family']}-{row['id']}-{t}"
        y0 = int(rng.integers(0, (H - tile) // 8 + 1)) * 8
        x0 = int(rng.integers(0, (W - tile) // 8 + 1)) * 8
        qf = int(rng.choice(qfs))
        dest = out / "covers" / split / f"{cover_id}.jpg"
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            crop = np.ascontiguousarray(arr[y0 : y0 + tile, x0 : x0 + tile])
            tmp = dest.with_name(dest.name + ".tmp.jpg")
            jpeglib.from_spatial(crop[..., None]).write_spatial(str(tmp), qt=qf)
            jpeglib.read_dct(str(tmp)).write_dct(str(tmp))  # same encoder path as stego
            tmp.replace(dest)
        rows.append({
            "cover_id": cover_id, "path": str(dest.relative_to(out)), "split": split, "qf": qf,
            "source_id": row["id"], "source_sha256": row["sha256"], "family": row["family"],
            "licence": row["licence"], "tile": tile,
        })
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--raw", type=Path, required=True, help="directory with raw_index.jsonl")
    ap.add_argument("--out", type=Path, required=True, help="work directory (trusted outputs)")
    ap.add_argument("--tile", type=int, default=256, choices=(256, 512))
    ap.add_argument("--tiles-per-image", type=int, default=1)
    ap.add_argument("--qfs", default="75,90,95", help="JPEG qualities to draw from")
    ap.add_argument("--eval-only-families", default="", help="comma list -> test split only")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args(argv)

    raw, out = args.raw.resolve(), args.out.resolve()
    qfs = [int(q) for q in args.qfs.split(",")]
    eval_only = {f for f in args.eval_only_families.split(",") if f}
    jobs = [
        (r, raw, out, args.tile, args.tiles_per_image, qfs, args.seed,
         split_for(r["sha256"], r["family"], args.seed, eval_only))
        for r in jsonl.read(raw / "raw_index.jsonl")
        if r.get("label", "clean") == "clean"
    ]
    rows = []
    with Pool(args.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(make_tiles, jobs, chunksize=16), 1):
            rows += res
            if i % 2000 == 0:
                print(f"{i}/{len(jobs)} sources", file=sys.stderr)
    rows.sort(key=lambda r: r["cover_id"])
    n = jsonl.write(out / "covers.jsonl", rows)
    by_split = {s: sum(r["split"] == s for r in rows) for s, _ in SPLITS}
    print(f"{n} cover tiles from {len(jobs)} sources: {by_split}", file=sys.stderr)
    return 0 if n else 1


if __name__ == "__main__":
    raise SystemExit(main())
