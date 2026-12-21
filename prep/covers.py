"""Turn downloaded images into cover JPEG tiles and assign train/val/test splits by source.

For each source image (untrusted input, decoded with Pillow under size limits):
  * convert to luminance (8-bit grayscale),
  * downscale by a random factor (keeps camera noise statistics varied); with several tiles per
    image the short side is kept at >= ceil(sqrt(k)) * tile so the tiles can be distinct,
  * cut ``--tiles-per-image`` random ``--tile`` x ``--tile`` crops on the 8x8 grid that overlap
    each other by at most ``--max-tile-overlap`` of a tile's area (never the same crop twice),
  * compress each crop with libjpeg (via jpeglib) at a random quality from ``--qfs``,
  * optionally (``--double-share``) double-compress: compress at QF1, decode to pixels and
    compress again at the final QF2 != QF1, as a photo re-saved by an editor or a platform is
    (QF1 from ``--qf1s``, default the same list as ``--qfs``),
  * re-encode once from DCT so covers and stego go through the same encoder path.

covers.jsonl records per tile: ``qf`` (final quality = QF2), ``qf1`` (first quality, or null for
single compression) and ``double``. Every random choice comes from the seed and the source's
SHA-256, so a re-run gives the same tiles bit for bit.

Splits are decided per *source image* (hash of its SHA-256), never per tile, so no source leaks
between train, val and test: all tiles of one photo land in the same split. Families in
``--eval-only-families`` (e.g. ALASKA2, BOSSbase, which must not train shipped weights) all go
to ``test``.

Run in isolated mode because it decodes downloaded files:

    uv run --group prep python -I -m prep.covers --raw /data/raw --out /data/work --tile 256
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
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


def parse_qfs(spec: str) -> list[int]:
    """``"75,90,95"`` -> [75, 90, 95]; ``"60-98"`` -> [60, 61, ..., 98]; both forms can be mixed."""
    out: list[int] = []
    for part in (p.strip() for p in spec.split(",")):
        if not part:
            continue
        if "-" in part:
            lo, hi = (int(x) for x in part.split("-", 1))
            if lo > hi:
                raise ValueError(f"empty quality range {part!r}")
            out += range(lo, hi + 1)
        else:
            out.append(int(part))
    if not out or any(not 1 <= q <= 100 for q in out):
        raise ValueError(f"JPEG qualities must be 1..100: {spec!r}")
    return sorted(set(out))


def _overlap(a: tuple[int, int], b: tuple[int, int], tile: int) -> float:
    """Shared area of two tile x tile crops at (y, x), as a fraction of one tile."""
    dy = max(0, tile - abs(a[0] - b[0]))
    dx = max(0, tile - abs(a[1] - b[1]))
    return dy * dx / (tile * tile)


def pick_crops(rng: np.random.Generator, H: int, W: int, tile: int, k: int,
               max_overlap: float, tries: int = 32, restarts: int = 64) -> list[tuple[int, int]]:
    """Up to ``k`` distinct crop origins on the 8x8 grid.

    The first crop is one random draw. Each further crop is the best of ``tries`` random draws
    (the one overlapping the crops kept so far least, which spreads the tiles over the photo); it
    is kept if that overlap is at most ``max_overlap``, otherwise the set is started again (an
    early crop in the middle can block the rest), up to ``restarts`` times. If that never
    works, the last set is completed with the least-overlapping draws, never repeating a crop
    exactly (an image too small for k distinct crops gives fewer). With k == 1 this draws
    exactly what the v1 code drew (one y, one x).
    """
    ny, nx = (H - tile) // 8 + 1, (W - tile) // 8 + 1

    def draw() -> tuple[int, int]:
        return int(rng.integers(0, ny)) * 8, int(rng.integers(0, nx)) * 8

    def worst(c, crops) -> float:
        return max((_overlap(c, o, tile) for o in crops), default=0.0)

    for _ in range(restarts):
        crops: list[tuple[int, int]] = []
        while len(crops) < k:
            c = draw() if not crops else min((draw() for _ in range(tries)),
                                             key=lambda c: worst(c, crops))
            if worst(c, crops) > max_overlap:
                break
            crops.append(c)
        if len(crops) == k:
            return crops
    while len(crops) < k:  # fallback: least overlap, distinct
        best = min((draw() for _ in range(tries)), key=lambda c: worst(c, crops))
        if worst(best, crops) >= 1.0:
            break
        crops.append(best)
    return crops


def encode_cover(crop: np.ndarray, dest: Path, qf: int, qf1: int | None) -> None:
    """Write ``crop`` (H, W uint8) as a grayscale JPEG at quality ``qf``; if ``qf1`` is given,
    compress at ``qf1`` first, decode to pixels and re-compress at ``qf`` (double compression)."""
    import jpeglib

    tmp = dest.with_name(dest.name + ".tmp.jpg")
    if qf1 is not None:
        jpeglib.from_spatial(crop[..., None]).write_spatial(str(tmp), qt=qf1)
        crop = np.ascontiguousarray(
            jpeglib.read_spatial(str(tmp), jpeglib.JCS_GRAYSCALE).spatial[..., 0])
    jpeglib.from_spatial(crop[..., None]).write_spatial(str(tmp), qt=qf)
    jpeglib.read_dct(str(tmp)).write_dct(str(tmp))  # same encoder path as stego
    tmp.replace(dest)


def compression_for(seed: int, cover_id: str, qf: int, double_share: float,
                    qf1s: list[int]) -> int | None:
    """QF1 for a double-compressed cover, or None for single compression. Drawn from its own
    random stream so single-compression datasets are unchanged by the option."""
    if double_share <= 0:
        return None
    r = _rng(seed, cover_id, "double")
    if r.random() >= double_share:
        return None
    choices = [q for q in qf1s if q != qf]
    return int(r.choice(choices)) if choices else None


def make_tiles(job: tuple) -> list[dict]:
    row, raw, out, tile, k, qfs, seed, split, opts = job
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = 80_000_000  # decompression-bomb guard
    src = raw / row["path"]
    rows = []
    # Short side needed so k tiles can sit side by side (1 tile: tile, 4 tiles: 2 * tile).
    need = tile * math.ceil(math.sqrt(k))
    try:
        with Image.open(src) as im:
            im.draft("L", (need * 2, need * 2))  # cheap JPEG downscale on decode
            g = im.convert("L")
            g.load()
    except Exception as e:
        print(f"skip {row['id']}: {e}", file=sys.stderr)
        return rows
    rng = _rng(seed, row["sha256"])
    w, h = g.size
    if min(w, h) < tile:
        return rows
    # random downscale so the short side lands in [need, min(short, 2*need)] (k=1: as in v1)
    short = min(w, h)
    lo = min(short, need)
    target = int(rng.uniform(lo, max(lo, min(short, 2 * need)) + 1))
    if target < short:
        f = target / short
        g = g.resize((max(tile, round(w * f)), max(tile, round(h * f))), Image.Resampling.LANCZOS)
    arr = np.asarray(g, dtype=np.uint8)
    H, W = arr.shape
    crops = pick_crops(rng, H, W, tile, k, opts["max_overlap"])
    for t, (y0, x0) in enumerate(crops):
        cover_id = f"{row['family']}-{row['id']}-{t}"
        qf = int(rng.choice(qfs))
        qf1 = compression_for(seed, cover_id, qf, opts["double_share"], opts["qf1s"])
        dest = out / "covers" / split / f"{cover_id}.jpg"
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            encode_cover(np.ascontiguousarray(arr[y0 : y0 + tile, x0 : x0 + tile]), dest, qf, qf1)
        rows.append({
            "cover_id": cover_id, "path": str(dest.relative_to(out)), "split": split, "qf": qf,
            "qf1": qf1, "double": qf1 is not None, "crop": [y0, x0],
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
    ap.add_argument("--qfs", default="75,90,95",
                    help="final JPEG qualities to draw from: list and/or ranges, e.g. 75,90,95 or 60-98")
    ap.add_argument("--double-share", type=float, default=0.0,
                    help="share of covers that are double-compressed (QF1 -> pixels -> QF2), 0..1")
    ap.add_argument("--qf1s", default="",
                    help="first-compression qualities for double compression (default: --qfs)")
    ap.add_argument("--max-tile-overlap", type=float, default=0.25,
                    help="max shared area between two tiles of one photo, as a fraction of a tile")
    ap.add_argument("--eval-only-families", default="", help="comma list -> test split only")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args(argv)

    raw, out = args.raw.resolve(), args.out.resolve()
    qfs = parse_qfs(args.qfs)
    if not 0.0 <= args.double_share <= 1.0:
        ap.error("--double-share must be in 0..1")
    if not 0.0 <= args.max_tile_overlap < 1.0:
        ap.error("--max-tile-overlap must be in [0, 1)")
    if args.tiles_per_image < 1:
        ap.error("--tiles-per-image must be >= 1")
    opts = {"double_share": args.double_share, "max_overlap": args.max_tile_overlap,
            "qf1s": parse_qfs(args.qf1s) if args.qf1s else qfs}
    eval_only = {f for f in args.eval_only_families.split(",") if f}
    jobs = [
        (r, raw, out, args.tile, args.tiles_per_image, qfs, args.seed,
         split_for(r["sha256"], r["family"], args.seed, eval_only), opts)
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
    n_double = sum(r["double"] for r in rows)
    sources_with_tiles = len({r["source_sha256"] for r in rows})
    (out / "covers_summary.json").write_text(json.dumps({
        "sources": len(jobs), "sources_without_tiles": len(jobs) - sources_with_tiles,
        "tiles": n, "tiles_per_image": args.tiles_per_image, "tile": args.tile,
        "qfs": qfs, "qf1s": opts["qf1s"], "double_share": args.double_share,
        "max_tile_overlap": args.max_tile_overlap, "seed": args.seed,
    }, indent=1))
    print(f"{n} cover tiles from {len(jobs)} sources: {by_split}; "
          f"{n_double} double-compressed, final QF {min(qfs)}-{max(qfs)}", file=sys.stderr)
    return 0 if n else 1


if __name__ == "__main__":
    raise SystemExit(main())
