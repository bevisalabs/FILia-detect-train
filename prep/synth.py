"""Synthetic "photos" for smoke tests (no download needed).

Writes smooth random images with noise as PNG plus a raw_index.jsonl in the same format as
prep.fetch, so the rest of the pipeline can run end to end on a laptop in a minute.

    uv run --group prep python -I -m prep.synth --raw /tmp/fdt-smoke/raw --n 24
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from fdtlib import jsonl
from fdtlib import manifest as mf


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    from PIL import Image, ImageFilter

    rng = np.random.default_rng(args.seed)
    d = args.raw / "synthetic"
    d.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(args.n):
        s = args.size
        low = rng.uniform(0, 255, (s // 32, s // 32, 3)).astype(np.uint8)
        img = Image.fromarray(low).resize((s, s), Image.Resampling.BICUBIC)
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.5, 3)))
        arr = np.asarray(img, dtype=np.float32) + rng.normal(0, rng.uniform(1, 6), (s, s, 3))
        p = d / f"syn{i:04d}.png"
        Image.fromarray(arr.clip(0, 255).astype(np.uint8)).save(p)
        rows.append({"id": f"syn{i:04d}", "path": str(p.relative_to(args.raw)),
                     "sha256": mf.sha256_file(p), "family": "synthetic", "licence": "OWN",
                     "label": "clean"})
    jsonl.write(args.raw / "raw_index.jsonl", rows)
    print(f"wrote {len(rows)} synthetic images to {d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
