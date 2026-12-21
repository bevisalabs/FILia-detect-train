"""Embed simulated steganography into every cover tile with conseal (CPU-heavy step).

For each cover and each method in ``--methods`` a stego JPEG is written with a random payload
drawn from the method's range (bits per non-zero AC coefficient, bpnzAC) and a seed derived from
(cover, method, --seed), so the run is reproducible and resumable (existing files are skipped).

Methods (conseal 2026.11): juniward, uerd, nsf5. More can be added in ``METHODS``.
This is the step that wants 32-64 vCPUs; see docs/AWS-TRAINING.md.

    uv run --group prep python -I -m prep.stego --work /data/work --methods juniward,uerd,nsf5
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

# name -> (default payload range in bpnzAC). Low end ~ hard, high end ~ easy.
METHODS = {
    "juniward": (0.1, 0.5),
    "uerd": (0.1, 0.5),
    "nsf5": (0.05, 0.3),
}


# Tiles with fewer non-zero AC coefficients (sky, flat colour) have no real embedding capacity:
# conseal fails on them or changes almost nothing, so the label would be meaningless. Skipped.
MIN_NZAC = 256


def _nzac(y: np.ndarray) -> int:
    """Non-zero AC coefficients of a (rows, cols, 8, 8) DCT array."""
    return int(np.count_nonzero(y)) - int(np.count_nonzero(y[..., 0, 0]))


def _seed(*parts) -> int:
    h = hashlib.sha256(":".join(map(str, parts)).encode()).digest()
    return int.from_bytes(h[:4], "big")


def embed(job: tuple) -> list[dict] | None:
    """Stego rows for one cover, or None if the tile has too little texture to embed in."""
    try:
        return _embed(job)
    except ValueError as e:  # conseal on degenerate tiles, e.g. "Expected non-zero AC coefficients"
        print(f"skip {job[0]['cover_id']}: {e}", file=sys.stderr)
        return None


def _embed(job: tuple) -> list[dict] | None:
    cover, work, methods, ranges, seed = job
    import conseal as cl
    import jpeglib

    src = work / cover["path"]
    rows = []
    jpeg = None
    for m in methods:
        lo, hi = ranges[m]
        s = _seed(seed, cover["cover_id"], m)
        alpha = float(np.random.default_rng(s).uniform(lo, hi))
        dest = work / "stego" / m / cover["split"] / f"{cover['cover_id']}.jpg"
        if not dest.exists():
            if jpeg is None:
                jpeg = jpeglib.read_dct(str(src))
                y0, qt = jpeg.Y.copy(), jpeg.qt[0]
                if _nzac(y0) < MIN_NZAC:
                    return None
            if m == "juniward":
                x0 = jpeglib.read_spatial(str(src), jpeglib.JCS_GRAYSCALE).spatial[..., 0]
                y1 = cl.juniward.simulate_single_channel(x0=x0, y0=y0, qt=qt, alpha=alpha, seed=s)
            elif m == "uerd":
                y1 = cl.uerd.simulate_single_channel(y0=y0, qt=qt, alpha=alpha, seed=s)
            elif m == "nsf5":
                y1 = cl.nsF5.simulate_single_channel(y0=y0, alpha=alpha, seed=s)
            else:
                raise ValueError(m)
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + ".tmp.jpg")
            jpeg.Y = y1.astype(np.int16)
            jpeg.write_dct(str(tmp))
            jpeg.Y = y0.copy()
            tmp.replace(dest)
        rows.append({
            "cover_id": cover["cover_id"], "method": m, "payload": round(alpha, 4),
            "path": str(dest.relative_to(work)), "split": cover["split"], "qf": cover["qf"],
            "qf1": cover.get("qf1"),
        })
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--work", type=Path, required=True, help="directory with covers.jsonl")
    ap.add_argument("--methods", default="juniward,uerd,nsf5")
    ap.add_argument("--payload", action="append", default=[],
                    help="override range, e.g. juniward=0.2:0.4 (repeatable)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args(argv)

    work = args.work.resolve()
    methods = [m for m in args.methods.split(",") if m]
    unknown = set(methods) - set(METHODS)
    if unknown:
        ap.error(f"unknown methods {sorted(unknown)}; known: {sorted(METHODS)}")
    ranges = dict(METHODS)
    for o in args.payload:
        name, rng = o.split("=")
        lo, hi = (float(x) for x in rng.split(":"))
        ranges[name] = (lo, hi)

    covers = list(jsonl.read(work / "covers.jsonl"))
    jobs = [(c, work, methods, ranges, args.seed) for c in covers]
    rows = []
    skipped = 0
    with Pool(args.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(embed, jobs, chunksize=8), 1):
            if res is None:
                skipped += 1
                continue
            rows += res
            if i % 1000 == 0:
                print(f"{i}/{len(jobs)} covers", file=sys.stderr)
    rows.sort(key=lambda r: (r["cover_id"], r["method"]))
    n = jsonl.write(work / "stego.jsonl", rows)
    print(f"{n} stego images for {len(covers)} covers x {methods}; "
          f"{skipped} covers skipped (fewer than {MIN_NZAC} non-zero AC coefficients)", file=sys.stderr)
    if skipped > len(covers) // 10:
        print("more than 10% of covers skipped: check the tiles", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
