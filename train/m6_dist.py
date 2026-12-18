"""Multi-GPU support for train/m6_jpeg_stego.py: process group, sample order, fast loader.

Used when the trainer runs under ``torchrun`` with more than one process (DDP), or with
``--cache-dir`` on a single GPU. The single-process path without ``--cache-dir`` does not touch
this module.

Data: every shard is unpacked once into uncompressed ``.npy`` files
(:func:`fdtlib.shards.unpack_shard`, the ranks share the work) and memory-mapped by every rank;
the page cache holds one copy for the whole machine. Batches are gathered from those maps by a
few threads per rank into pinned memory.

Order: :func:`train_sequence` reproduces the single-process ``ShardStream`` order exactly
(shuffled shard order, shuffled cover groups inside each shard, cover next to its stego
versions). The sequence is cut into *global* batches of ``batch_size × world`` samples; rank r
trains on slice r of every global batch. So with one process the batches are those of
``ShardStream``, and with N processes the union of the N rank batches is the single-process
batch of the global size: the same samples are seen, in the same order.
"""

from __future__ import annotations

import itertools
import os
import queue
import random
import threading
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from fdtlib import shards as sh


# --------------------------------------------------------------------------- process group
class Dist:
    """World/rank from the torchrun environment; every collective is a no-op for one process."""

    def __init__(self) -> None:
        self.world = int(os.environ.get("WORLD_SIZE", "1"))
        self.rank = int(os.environ.get("RANK", "0"))
        self.local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        self.enabled = self.world > 1
        self.main = self.rank == 0
        self.device = torch.device("cpu")
        self.backend = None

    def init(self, device: torch.device) -> None:
        self.device = device
        if not self.enabled:
            return
        self.backend = "nccl" if device.type == "cuda" else "gloo"
        if device.type == "cuda":
            torch.cuda.set_device(device)
        kw = {"device_id": device} if device.type == "cuda" else {}
        dist.init_process_group(self.backend, timeout=timedelta(minutes=30), **kw)

    def close(self) -> None:
        if self.enabled and dist.is_initialized():
            dist.destroy_process_group()

    def barrier(self) -> None:
        if self.enabled:
            if self.backend == "nccl":
                dist.barrier(device_ids=[self.device.index])
            else:
                dist.barrier()

    def _reduce(self, x: float, op) -> float:
        if not self.enabled:
            return x
        t = torch.tensor([float(x)], dtype=torch.float64, device=self.device)
        dist.all_reduce(t, op=op)
        return float(t.item())

    def any(self, flag: bool) -> bool:
        return self._reduce(1.0 if flag else 0.0, dist.ReduceOp.MAX) > 0

    def max(self, x: float) -> float:
        return self._reduce(x, dist.ReduceOp.MAX)

    def sum(self, x: float) -> float:
        return self._reduce(x, dist.ReduceOp.SUM)

    def gather_cat(self, arr: np.ndarray) -> np.ndarray:
        """Concatenate an array from every rank, in rank order (all ranks get the result)."""
        if not self.enabled:
            return arr
        parts: list = [None] * self.world
        dist.all_gather_object(parts, arr)
        return np.concatenate(parts)


def strip_module(state: dict) -> dict:
    """State dict without the DDP / torch.compile prefixes, so any world size can load it."""
    out = {}
    for k, v in state.items():
        while k.startswith(("module.", "_orig_mod.")):
            k = k.partition(".")[2]
        out[k] = v
    return out


# --------------------------------------------------------------------------- unpacked shards
def unpack_all(data_dir: Path, infos: list[dict], cache_dir: Path, jobs: int,
               rank: int = 0, world: int = 1) -> int:
    """Unpack the shards ``i % world == rank`` (each rank a share, in parallel processes).
    Returns how many were unpacked now (0 = all were cached)."""
    todo = [(Path(data_dir) / s["path"], sh.unpacked_dir(cache_dir, s))
            for i, s in enumerate(infos) if i % world == rank]
    todo = [(a, b) for a, b in todo if not (b / "DONE").exists()]
    if not todo:
        return 0
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    jobs = max(1, min(jobs, len(todo)))
    if jobs == 1:
        for a, b in todo:
            sh.unpack_shard(a, b)
    else:  # spawn: never fork a process that holds CUDA and S3 threads
        with ProcessPoolExecutor(jobs, mp_context=get_context("spawn")) as ex:
            list(ex.map(sh.unpack_shard, *zip(*todo, strict=True)))
    return len(todo)


class ShardSet:
    """The memory-mapped shards of one split plus their cover-group boundaries."""

    def __init__(self, cache_dir: Path, infos: list[dict]):
        self.data = [sh.open_unpacked(sh.unpacked_dir(cache_dir, s)) for s in infos]
        self.sizes = np.array([len(d["label"]) for d in self.data], dtype=np.int64)
        self.bounds = []
        for d in self.data:  # exactly as ShardStream: first occurrence of each cover_id
            _, start = np.unique(np.asarray(d["cover_id"]), return_index=True)
            self.bounds.append(np.sort(start).tolist() + [len(d["label"])])

    def __len__(self) -> int:
        return int(self.sizes.sum())


def shard_order(n_shards: int, seed: int, epoch: int) -> list[int]:
    order = list(range(n_shards))
    random.Random(seed * 100_003 + epoch).shuffle(order)
    return order


def train_sequence(ss: ShardSet, seed: int, epoch: int):
    """(shard index, row, position of the shard in this epoch's order) for every sample, in the
    order ``ShardStream(shuffle=True)`` emits them."""
    sids, rows, pos = [], [], []
    for k, s in enumerate(shard_order(len(ss.data), seed, epoch)):
        idx = np.arange(ss.sizes[s])
        groups = [idx[a:b] for a, b in itertools.pairwise(ss.bounds[s])]
        random.Random(hash((seed, epoch, k))).shuffle(groups)
        r = np.concatenate(groups) if groups else idx
        rows.append(r)
        sids.append(np.full(len(r), s, dtype=np.int64))
        pos.append(np.full(len(r), k, dtype=np.int64))
    if not rows:
        z = np.zeros(0, dtype=np.int64)
        return z, z, z
    return np.concatenate(sids), np.concatenate(rows), np.concatenate(pos)


def samples_before_shard(ss: ShardSet, seed: int, epoch: int, shards_done: int) -> int:
    """Samples in the first ``shards_done`` shards of this epoch's order (resume from a
    checkpoint written by the single-process path)."""
    order = shard_order(len(ss.data), seed, epoch)
    return int(ss.sizes[order[:shards_done]].sum())


def train_batches(seq, batch_size: int, world: int, rank: int, start_batch: int = 0):
    """This rank's slices of the global batches ``start_batch..``. Each item: (shard ids, rows,
    meta) with meta = samples_done (global, after this batch) and shards_done (ShardStream
    semantics: shards of the order before the one holding the batch's last sample)."""
    sids, rows, pos = seq
    g = batch_size * world
    for b in range(start_batch, len(sids) // g):
        a = b * g + rank * batch_size
        sl = slice(a, a + batch_size)
        yield sids[sl], rows[sl], {"samples_done": (b + 1) * g,
                                   "shards_done": int(pos[(b + 1) * g - 1])}


def eval_batches(ss: ShardSet, batch_size: int, world: int, rank: int):
    """Natural order (shard by shard), split into ``world`` contiguous chunks; every sample is
    evaluated once, the last batch may be short."""
    n = len(ss)
    sids = np.repeat(np.arange(len(ss.data)), ss.sizes)
    rows = np.concatenate([np.arange(k) for k in ss.sizes]) if n else np.zeros(0, np.int64)
    lo, hi = (n * rank) // world, (n * (rank + 1)) // world
    for a in range(lo, hi, batch_size):
        sl = slice(a, min(a + batch_size, hi))
        yield sids[sl], rows[sl], {}


def gather_batch(ss: ShardSet, sids: np.ndarray, rows: np.ndarray, pin: bool) -> dict:
    """Copy the samples into (optionally pinned) CPU tensors: y int16, qt float32, label int64."""
    n = len(sids)
    y0 = ss.data[int(sids[0])]["y"]
    y = torch.empty((n, *y0.shape[1:]), dtype=torch.int16, pin_memory=pin)
    qt = torch.empty((n, 8, 8), dtype=torch.float32, pin_memory=pin)
    label = torch.empty((n,), dtype=torch.int64, pin_memory=pin)
    yn, qn, ln = y.numpy(), qt.numpy(), label.numpy()
    cut = [0, *(np.flatnonzero(np.diff(sids)) + 1).tolist(), n]
    for a, b in itertools.pairwise(cut):
        d, r = ss.data[int(sids[a])], rows[a:b]
        if r[-1] - r[0] == b - a - 1 and (b - a == 1 or bool(np.all(np.diff(r) == 1))):
            yn[a:b] = d["y"][r[0]:r[-1] + 1]  # contiguous run: one sequential read
        else:
            np.take(d["y"], r, axis=0, out=yn[a:b])
        qn[a:b] = d["qt"][r]
        ln[a:b] = d["label"][r]
    return {"y": y, "qt": qt, "label": label}


class IndexedStream:
    """Batches from a ShardSet, gathered by ``threads`` background threads, yielded in order."""

    def __init__(self, ss: ShardSet, batches, threads: int = 2, prefetch: int = 4,
                 pin: bool = False):
        self.ss, self.pin = ss, pin
        self.items = list(batches)
        self.threads = max(1, min(threads, len(self.items) or 1))
        self.qs = [queue.Queue(max(1, prefetch)) for _ in range(self.threads)]
        self.stop = threading.Event()
        self.workers = [threading.Thread(target=self._run, args=(t,), daemon=True)
                        for t in range(self.threads)]
        for w in self.workers:
            w.start()

    def _put(self, q: queue.Queue, item) -> bool:
        while not self.stop.is_set():
            try:
                q.put(item, timeout=0.5)
                return True
            except queue.Full:
                continue
        return False

    def _run(self, t: int) -> None:
        q = self.qs[t]
        try:
            for i in range(t, len(self.items), self.threads):
                sids, rows, meta = self.items[i]
                if not self._put(q, {**gather_batch(self.ss, sids, rows, self.pin), **meta}):
                    return
        except Exception as e:  # surfaced in the consumer
            self._put(q, e)

    def __len__(self) -> int:
        return len(self.items)

    def __iter__(self) -> Iterator[dict]:
        try:
            for i in range(len(self.items)):
                item = self.qs[i % self.threads].get()
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            self.stop.set()
