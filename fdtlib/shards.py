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

Covers and their stego versions are always in the same split and the same shard, adjacent
(prevents leakage between splits). Training does not keep them together: the trainer shuffles
the samples of several shards individually, because with siblings in one batch BatchNorm lets
the network compare a tile with its stego versions, which a single image at scan time cannot
offer (train/m6_dist.py ``window_order``).
Shards hold only arrays (``allow_pickle=False`` on load).

For multi-GPU training a shard can be *unpacked* once into a directory of uncompressed ``.npy``
files (one per field) and then memory-mapped: zlib inflates about 1,600 samples/s per core, a
memory-mapped gather from the page cache about 11,000 (measured 2026-12-18, 256² tiles), and
the pages are shared by every process on the machine.
"""

from __future__ import annotations

import json
import os
import shutil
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


def unpacked_dir(cache_dir: Path, info: dict) -> Path:
    """Where ``unpack_shard`` puts the shard described by a dataset.json entry (keyed by its hash,
    so a changed shard never reuses a stale copy)."""
    rel = Path(info["path"])
    return Path(cache_dir) / f"{rel.parent.name}-{rel.stem}-{info['sha256'][:16]}"


def unpack_shard(src: Path, dest: Path) -> Path:
    """Write the fields of ``src`` (.npz) as uncompressed ``dest/<field>.npy``. Idempotent and safe
    to run from several processes at once (atomic rename of a private temp directory)."""
    dest = Path(dest)
    if (dest / "DONE").exists():
        return dest
    tmp = dest.with_name(f"{dest.name}.tmp{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    d = read_shard(Path(src))
    for k in FIELDS:
        np.save(tmp / f"{k}.npy", d[k], allow_pickle=False)
    (tmp / "DONE").write_text("")
    try:
        tmp.rename(dest)
    except OSError:  # another process finished first
        shutil.rmtree(tmp, ignore_errors=True)
        if not (dest / "DONE").exists():
            raise
    return dest


def open_unpacked(dest: Path) -> dict[str, np.ndarray]:
    """Memory-map an unpacked shard (read-only)."""
    return {k: np.load(Path(dest) / f"{k}.npy", mmap_mode="r", allow_pickle=False) for k in FIELDS}
