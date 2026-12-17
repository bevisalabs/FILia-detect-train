"""Training shard format (written by prep/, read by train/).

A dataset version is one directory::

    dataset.json                      # index: classes, tile size, shards with sha256 and counts
    train/shard-00000.npz ...
    val/shard-00000.npz ...
    test/shard-00000.npz ...

Each shard is ``np.savez_compressed`` with (n = samples in the shard):

    y        int16   (n, bh, bw, 8, 8)   quantised luminance DCT coefficients
    qt       uint16  (n, 8, 8)           luminance quantisation table
    label    uint8   (n,)                0 = cover, 1.. = index into dataset.json "classes"
    payload  float32 (n,)                embedding rate (bpnzAC), 0 for covers
    qf       uint8   (n,)                JPEG quality the cover was compressed with
    cover_id <U64    (n,)                groups a cover with its stego versions

Covers and their stego versions are always in the same split and the same shard, adjacent,
so a batch tends to contain pairs (helps steganalysis training, prevents leakage).
Shards hold only arrays (``allow_pickle=False`` on load).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FORMAT_VERSION = 1
FIELDS = ("y", "qt", "label", "payload", "qf", "cover_id")


@dataclass
class ShardInfo:
    path: str  # relative to the dataset dir
    split: str
    n: int
    sha256: str
    counts: dict[str, int]


def write_shard(path: Path, arrays: dict[str, np.ndarray]) -> None:
    missing = set(FIELDS) - set(arrays)
    if missing:
        raise ValueError(f"shard is missing fields {sorted(missing)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **{k: arrays[k] for k in FIELDS})
    tmp.replace(path)


def read_shard(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in FIELDS}


def load_index(dataset_dir: Path) -> dict:
    idx = json.loads((Path(dataset_dir) / "dataset.json").read_text())
    if idx.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"unsupported dataset format {idx.get('format_version')}")
    return idx


def shards_of(index: dict, split: str) -> list[dict]:
    return [s for s in index["shards"] if s["split"] == split]
