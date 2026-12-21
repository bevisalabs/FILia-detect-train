"""Multi-GPU support for train/m6_jpeg_stego.py: process group, sample order, fast loader.

Used when the trainer runs under ``torchrun`` with more than one process (DDP), or with
``--cache-dir`` on a single GPU. The single-process path without ``--cache-dir`` does not touch
this module.

Data: every shard is unpacked once into uncompressed ``.npy`` files
(:func:`fdtlib.shards.unpack_shard`, the ranks share the work) and memory-mapped by every rank;
the page cache holds one copy for the whole machine. Batches are gathered from those maps by a
few threads per rank into pinned memory.

Order: :func:`train_sequence` reproduces the single-process ``ShardStream`` order exactly:
shuffled shard order, cut into windows of ``--shuffle-shards`` shards; the samples of each window
are shuffled individually (:func:`window_order`), so a batch almost never holds two versions of
the same cover (BatchNorm would otherwise let the network compare a tile with its stego siblings,
see docs/AWS-TRAINING.md, "Diagnostic: BatchNorm and batch siblings"). The sequence is cut into
*global* batches of ``batch_size × world`` samples; rank r trains on slice r of every global
batch. So with one process the batches are those of ``ShardStream``, and with N processes the
union of the N rank batches is the single-process batch of the global size: the same samples are
seen, in the same order.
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

    def mean_(self, t: torch.Tensor) -> torch.Tensor:
        """In-place average of a tensor (on this rank's device) over the ranks."""
        if self.enabled:
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
            t /= self.world
        return t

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
    """The memory-mapped shards of one split."""

    def __init__(self, cache_dir: Path, infos: list[dict]):
        self.data = [sh.open_unpacked(sh.unpacked_dir(cache_dir, s)) for s in infos]
        self.sizes = np.array([len(d["label"]) for d in self.data], dtype=np.int64)

    def __len__(self) -> int:
        return int(self.sizes.sum())


def shard_order(n_shards: int, seed: int, epoch: int) -> list[int]:
    order = list(range(n_shards))
    random.Random(seed * 100_003 + epoch).shuffle(order)
    return order


SHUFFLE_SHARDS = 8  # default shuffle window (--shuffle-shards): shards whose samples are mixed
MAX_SIBLINGS = 2  # at most this many versions of one cover in one (global) batch


def window_order(cover_ids: list[np.ndarray], seed: int, epoch: int, window: int,
                 batch: int = 0, offset: int = 0, max_siblings: int = MAX_SIBLINGS) -> np.ndarray:
    """Training order of one shuffle window: a permutation of the window's samples (the shards'
    samples concatenated in the given order), each sample placed individually.

    Seeded by (seed, epoch, window index) only. With ``batch`` > 0 the batches are the slices
    ``[(j·batch − offset), ((j+1)·batch − offset))`` of the window (``offset`` = samples of the
    current batch that came from earlier windows); a random permutation rarely puts three or four
    versions of a cover in one batch, and any cover with more than ``max_siblings`` samples in a
    batch has the excess swapped with random samples of other batches (seeded, so deterministic).
    Cover groups never span shards, so batches that straddle two windows obey the limit too.
    """
    cid = np.concatenate([np.asarray(c) for c in cover_ids]) if cover_ids else np.zeros(0, "U1")
    n = len(cid)
    rng = np.random.default_rng([int(seed), int(epoch), int(window)])
    perm = rng.permutation(n)
    if n and batch > 0 and max_siblings > 0:
        _, gid = np.unique(cid, return_inverse=True)
        _spread_siblings(perm, gid.ravel(), batch, offset, max_siblings, rng)
    return perm


def _spread_siblings(perm: np.ndarray, gid: np.ndarray, batch: int, offset: int,
                     max_siblings: int, rng: np.random.Generator) -> None:
    n = len(perm)
    chunk = ((np.arange(n) + offset) // batch).tolist()
    g = gid[perm].tolist()
    cnt: dict[tuple[int, int], int] = {}
    for key in zip(chunk, g, strict=True):
        cnt[key] = cnt.get(key, 0) + 1
    if max(cnt.values()) <= max_siblings or chunk[-1] == chunk[0]:
        return
    seen: dict[tuple[int, int], int] = {}
    excess = []
    for p, key in enumerate(zip(chunk, g, strict=True)):
        if cnt[key] > max_siblings:
            seen[key] = seen.get(key, 0) + 1
            if seen[key] > max_siblings:
                excess.append(p)
    for p in excess:
        for _ in range(10_000):
            q = int(rng.integers(n))
            cp, cq, gp, gq = chunk[p], chunk[q], g[p], g[q]
            if cp == cq or gp == gq or cnt.get((cq, gp), 0) >= max_siblings \
                    or cnt.get((cp, gq), 0) >= max_siblings:
                continue
            perm[p], perm[q] = perm[q], perm[p]
            g[p], g[q] = gq, gp
            cnt[(cp, gp)] -= 1
            cnt[(cq, gq)] -= 1
            cnt[(cq, gp)] = cnt.get((cq, gp), 0) + 1
            cnt[(cp, gq)] = cnt.get((cp, gq), 0) + 1
            break


def sibling_stats(cover_ids) -> tuple[int, int, int]:
    """One batch: (most versions of one cover, sibling pairs, samples that share their cover with
    another sample of the batch)."""
    _, c = np.unique(np.asarray(cover_ids), return_counts=True)
    if not len(c):
        return 0, 0, 0
    return int(c.max()), int((c * (c - 1) // 2).sum()), int(c[c > 1].sum())


def group_ids(ss: ShardSet) -> tuple[np.ndarray, np.ndarray]:
    """Integer cover-group id of every sample (flat, shard by shard) and each shard's offset into
    that array. Cover groups never span shards. Cached on the ShardSet."""
    if getattr(ss, "_gids", None) is None:
        parts, off = [], 0
        for d in ss.data:
            _, inv = np.unique(np.asarray(d["cover_id"]), return_inverse=True)
            inv = inv.ravel().astype(np.int64)
            parts.append(inv + off)
            off += int(inv.max()) + 1 if len(inv) else 0
        base = np.concatenate([[0], np.cumsum(ss.sizes)[:-1]]).astype(np.int64)
        ss._gids = (np.concatenate(parts) if parts else np.zeros(0, np.int64), base)
    return ss._gids


def batch_siblings(ss: ShardSet, seq, batch: int) -> np.ndarray:
    """Sibling statistics of every complete global batch of a training sequence
    (:func:`train_sequence`): array ``(n_batches, 3)`` with the columns of :func:`sibling_stats`.
    Vectorised; a fraction of a second for an epoch of v2-256."""
    sids, rows, _ = seq
    nb = len(sids) // batch if batch > 0 else 0
    out = np.zeros((nb, 3), np.int64)
    if nb == 0:
        return out
    gflat, base = group_ids(ss)
    n = nb * batch
    g = gflat[base[sids[:n]] + rows[:n]]
    span = int(gflat.max()) + 1
    key = (np.arange(n, dtype=np.int64) // batch) * span + g
    uniq, cnt = np.unique(key, return_counts=True)
    b = uniq // span
    np.maximum.at(out[:, 0], b, cnt)
    np.add.at(out[:, 1], b, cnt * (cnt - 1) // 2)
    np.add.at(out[:, 2], b, np.where(cnt > 1, cnt, 0))
    return out


def train_sequence(ss: ShardSet, seed: int, epoch: int, shuffle_shards: int = SHUFFLE_SHARDS,
                   batch: int = 0):
    """(shard index, row, shards of the order before this sample's window) for every sample, in
    the order ``ShardStream(shuffle=True, shuffle_shards=…)`` emits them with batch size
    ``batch`` (the global batch; it only decides where the sibling limit applies)."""
    k_win = max(1, int(shuffle_shards))
    order = shard_order(len(ss.data), seed, epoch)
    sids, rows, pos, total = [], [], [], 0
    for w, start in enumerate(range(0, len(order), k_win)):
        win = order[start:start + k_win]
        perm = window_order([ss.data[s]["cover_id"] for s in win], seed, epoch, w, batch,
                            total % batch if batch else 0)
        sid = np.concatenate([np.full(ss.sizes[s], s, dtype=np.int64) for s in win])
        row = np.concatenate([np.arange(ss.sizes[s], dtype=np.int64) for s in win])
        sids.append(sid[perm])
        rows.append(row[perm])
        pos.append(np.full(len(perm), start, dtype=np.int64))
        total += len(perm)
    if not rows:
        z = np.zeros(0, dtype=np.int64)
        return z, z, z
    return np.concatenate(sids), np.concatenate(rows), np.concatenate(pos)


def window_start(shards_done: int, shuffle_shards: int) -> int:
    """Shards to skip on resume: ``shards_done`` rounded down to a whole shuffle window."""
    k_win = max(1, int(shuffle_shards))
    return (int(shards_done) // k_win) * k_win


def samples_before_shard(ss: ShardSet, seed: int, epoch: int, shards_done: int,
                         shuffle_shards: int = SHUFFLE_SHARDS) -> int:
    """Samples in the shuffle windows before ``shards_done`` (rounded down to a window) of this
    epoch's order (resume from a checkpoint written by the single-process path)."""
    order = shard_order(len(ss.data), seed, epoch)
    return int(ss.sizes[order[:window_start(shards_done, shuffle_shards)]].sum())


def train_batches(seq, batch_size: int, world: int, rank: int, start_batch: int = 0):
    """This rank's slices of the global batches ``start_batch..``. Each item: (shard ids, rows,
    meta) with meta = samples_done (global, after this batch) and shards_done (ShardStream
    semantics: shards of the order before the shuffle window holding the batch's last
    sample)."""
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
    """Copy the samples into (optionally pinned) CPU tensors: y int16, qt float32, label int64,
    payload float32 (bpnzAC, 0 for covers)."""
    n = len(sids)
    y0 = ss.data[int(sids[0])]["y"]
    y = torch.empty((n, *y0.shape[1:]), dtype=torch.int16, pin_memory=pin)
    qt = torch.empty((n, 8, 8), dtype=torch.float32, pin_memory=pin)
    label = torch.empty((n,), dtype=torch.int64, pin_memory=pin)
    payload = torch.empty((n,), dtype=torch.float32, pin_memory=pin)
    yn, qn, ln, pn = y.numpy(), qt.numpy(), label.numpy(), payload.numpy()
    cut = [0, *(np.flatnonzero(np.diff(sids)) + 1).tolist(), n]
    for a, b in itertools.pairwise(cut):
        d, r = ss.data[int(sids[a])], rows[a:b]
        if r[-1] - r[0] == b - a - 1 and (b - a == 1 or bool(np.all(np.diff(r) == 1))):
            yn[a:b] = d["y"][r[0]:r[-1] + 1]  # contiguous run: one sequential read
        else:
            np.take(d["y"], r, axis=0, out=yn[a:b])
        qn[a:b] = d["qt"][r]
        ln[a:b] = d["label"][r]
        pn[a:b] = d["payload"][r]
    return {"y": y, "qt": qt, "label": label, "payload": payload}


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
