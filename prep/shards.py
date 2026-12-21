"""Pack covers + stego into compact training shards (fdtlib/shards.py format) + dataset.json.

Reads only our own JPEGs (written by prep.covers / prep.stego). Covers and their stego versions
stay together in one shard. Train shards are shuffled at cover-group level; val/test are not.

    uv run --group prep python -I -m prep.shards --work /data/work --out /data/datasets/v1
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from fdtlib import jsonl
from fdtlib import manifest as mf
from fdtlib import shards as sh


def build_shard(job: tuple) -> dict:
    split, idx, groups, work, out, classes = job
    import jpeglib

    ys, qts, labels, payloads, qfs, cids = [], [], [], [], [], []
    counts: dict[str, int] = defaultdict(int)
    for cover, stegos in groups:
        for label_name, rec in [("cover", cover)] + [(s["method"], s) for s in stegos]:
            j = jpeglib.read_dct(str(work / rec["path"]))
            ys.append(j.Y.astype(np.int16))
            qts.append(j.qt[0].astype(np.uint16))
            labels.append(classes.index(label_name))
            payloads.append(rec.get("payload", 0.0))
            qfs.append(cover["qf"])
            cids.append(cover["cover_id"])
            counts[label_name] += 1
    rel = Path(split) / f"shard-{idx:05d}.npz"
    sh.write_shard(out / rel, {
        "y": np.stack(ys), "qt": np.stack(qts), "label": np.array(labels, np.uint8),
        "payload": np.array(payloads, np.float32), "qf": np.array(qfs, np.uint8),
        "cover_id": np.array(cids, dtype="<U64"),
    })
    return {"path": str(rel), "split": split, "n": len(ys),
            "sha256": mf.sha256_file(out / rel), "counts": dict(counts)}


def cover_summary(work: Path, kept: list[dict], skipped: int) -> dict:
    """QF / double-compression distribution of the covers in the dataset (+ prep.covers summary)."""
    def hist(values) -> dict[str, int]:
        return {str(k): v for k, v in sorted(Counter(values).items())}

    doubles = [c for c in kept if c.get("qf1") is not None]
    summary = {
        "n": len(kept),
        "skipped_incomplete_stego": skipped,
        "double": len(doubles),
        "single": len(kept) - len(doubles),
        "qf": hist(c["qf"] for c in kept),
        "qf_single": hist(c["qf"] for c in kept if c.get("qf1") is None),
        "qf_double": hist(c["qf"] for c in doubles),
        "qf1": hist(c["qf1"] for c in doubles),
        "qf1_below_qf2": sum(c["qf1"] < c["qf"] for c in doubles),
        "qf1_above_qf2": sum(c["qf1"] > c["qf"] for c in doubles),
        "per_split": hist(c["split"] for c in kept),
    }
    prep = work / "covers_summary.json"
    if prep.exists():
        summary["prep"] = json.loads(prep.read_text())
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="dataset version directory")
    ap.add_argument("--covers-per-shard", type=int, default=512,
                    help="cover groups per shard (x (1 + methods) samples)")
    ap.add_argument("--allow-incomplete", action="store_true",
                    help="keep covers that have only some of the methods (evaluation sets made "
                         "with real tools, eval/stego_tools.py, where a tool can fail on a cover)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args(argv)

    work, out = args.work.resolve(), args.out.resolve()
    covers = {c["cover_id"]: c for c in jsonl.read(work / "covers.jsonl")}
    stego = defaultdict(list)
    for s in jsonl.read(work / "stego.jsonl"):
        stego[s["cover_id"]].append(s)
    methods = sorted({s["method"] for v in stego.values() for s in v})
    classes = ["cover"] + methods

    by_split = defaultdict(list)
    skipped = 0
    for cid in sorted(covers):
        c = covers[cid]
        st = sorted(stego.get(cid, []), key=lambda s: s["method"])
        have = [s["method"] for s in st]
        if have != methods and not (args.allow_incomplete and len(set(have)) == len(have)):
            print(f"skip {cid}: incomplete stego set", file=sys.stderr)
            skipped += 1
            continue
        by_split[c["split"]].append((c, st))

    jobs = []
    for split, groups in sorted(by_split.items()):
        if split == "train":
            random.Random(args.seed).shuffle(groups)
        for i in range(0, len(groups), args.covers_per_shard):
            jobs.append((split, i // args.covers_per_shard, groups[i : i + args.covers_per_shard],
                         work, out, classes))
    with Pool(args.workers) as pool:
        infos = pool.map(build_shard, jobs, chunksize=1)

    tiles = {c["tile"] for c in covers.values()}
    if len(tiles) != 1:
        raise SystemExit(f"mixed tile sizes {tiles}; build one dataset per tile size")
    licences = sorted({c["licence"] for c in covers.values()})
    families = sorted({c["family"] for c in covers.values()})
    index = {
        "format_version": sh.FORMAT_VERSION,
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tile": tiles.pop(),
        "classes": classes,
        "families": families,
        "licences": licences,
        "ship_ok": all(lic in mf.PERMISSIVE_LICENCES for lic in licences),
        "splits": {s: sum(i["n"] for i in infos if i["split"] == s) for s in by_split},
        "class_counts": {s: {k: sum(i["counts"].get(k, 0) for i in infos if i["split"] == s)
                             for k in classes} for s in by_split},
        "covers": cover_summary(work, [g[0] for gs in by_split.values() for g in gs], skipped),
        "shards": sorted(infos, key=lambda i: i["path"]),
    }
    index["content_sha256"] = hashlib.sha256(
        json.dumps([(s["path"], s["sha256"]) for s in index["shards"]]).encode()
    ).hexdigest()
    # Per-cover compression history (QF1/QF2, double) for evaluating subgroups; not a shard field.
    meta = sorted(({k: c.get(k) for k in ("cover_id", "split", "qf", "qf1", "double", "source_id")}
                   for gs in by_split.values() for c, _ in gs), key=lambda r: r["cover_id"])
    with gzip.open(out / "covers.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in meta:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    (out / "dataset.json").write_text(json.dumps(index, indent=1))
    print(f"{len(infos)} shards, samples per split {index['splits']}, classes {classes}",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
