"""M6 training order: samples shuffled individually across several shards.

Before 2026-12-21 every batch kept a cover next to its three stego versions; through BatchNorm's
batch statistics the network learned to compare siblings (docs/AWS-TRAINING.md, "Diagnostic:
BatchNorm and batch siblings"). These tests check the fix on the real v2-256 shard layout
(2,048 samples per shard = 512 covers × 4 versions, adjacent): siblings per batch, determinism,
resume, and that ShardStream and the multi-GPU sequence agree.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("timm")

from fdtlib import manifest as mf  # noqa: E402
from fdtlib import shards as sh  # noqa: E402
from train import m6_dist as m6d  # noqa: E402
from train import m6_jpeg_stego as m6  # noqa: E402

CLASSES = ["cover", "juniward", "nsf5", "uerd"]
SHARD = 2048  # samples per shard in v2-256
N_SHARDS = 19  # not a multiple of the window: the last window is short
BATCH = 64


def make_realistic(root: Path) -> Path:
    """v2-256 layout with 8×8 tiles: each sample's y encodes its global index (to identify it)."""
    shards, gidx = [], 0
    for k in range(N_SHARDS):
        n = SHARD if k < N_SHARDS - 1 else 32 * 4  # a short last shard, as prep writes
        idx = np.arange(gidx, gidx + n)
        y = np.zeros((n, 1, 1, 8, 8), np.int16)
        y[:, 0, 0, 0, 0] = idx % 30_000
        y[:, 0, 0, 0, 1] = idx // 30_000
        label = np.tile(np.arange(4, dtype=np.uint8), n // 4)
        ids = np.repeat([f"s{k}c{i}" for i in range(n // 4)], 4)
        rel = f"train/shard-{k:05d}.npz"
        sh.write_shard(root / rel, {
            "y": y, "qt": np.ones((n, 8, 8), np.uint16), "label": label,
            "payload": np.zeros(n, np.float32), "qf": np.full(n, 90, np.uint8), "cover_id": ids})
        shards.append({"path": rel, "split": "train", "n": n, "sha256": mf.sha256_file(root / rel),
                       "counts": {c: n // 4 for c in CLASSES}})
        gidx += n
    index = {"format_version": sh.FORMAT_VERSION, "classes": CLASSES, "tile": 8,
             "families": ["synthetic"], "licences": ["CC0-1.0"], "ship_ok": True,
             "splits": {"train": gidx}, "shards": shards}
    index["content_sha256"] = hashlib.sha256(
        "".join(s["sha256"] for s in shards).encode()).hexdigest()
    (root / "dataset.json").write_text(json.dumps(index))
    return root


@pytest.fixture(scope="module")
def real(tmp_path_factory):
    root = make_realistic(tmp_path_factory.mktemp("real"))
    index = sh.load_index(root)
    infos = sh.shards_of(index, "train")
    cache = root.parent / (root.name + ".unpacked")
    m6d.unpack_all(root, infos, cache, jobs=1)
    return root, m6d.ShardSet(cache, infos), [root / s["path"] for s in infos]


def sample_ids(batch: dict) -> np.ndarray:
    y = np.asarray(batch["y"])
    return y[:, 0, 0, 0, 0].astype(np.int64) + 30_000 * y[:, 0, 0, 0, 1].astype(np.int64)


def cover_of(ss: m6d.ShardSet) -> np.ndarray:
    return np.concatenate([np.asarray(d["cover_id"]) for d in ss.data])


def siblings_per_batch(cover_ids: np.ndarray, bs: int) -> tuple[int, float]:
    """(max versions of one cover in a batch, mean sibling pairs per batch)."""
    worst, pairs = 0, []
    for a in range(0, len(cover_ids) - bs + 1, bs):
        c = Counter(cover_ids[a:a + bs].tolist()).values()
        worst = max(worst, max(c))
        pairs.append(sum(v * (v - 1) // 2 for v in c))
    return worst, float(np.mean(pairs))


def window_sizes(ss: m6d.ShardSet, seed: int, epoch: int) -> list[int]:
    order, k = m6d.shard_order(len(ss.data), seed, epoch), m6d.SHUFFLE_SHARDS
    return [int(ss.sizes[order[a:a + k]].sum()) for a in range(0, len(order), k)]


@pytest.mark.parametrize("epoch", [0, 1, 2])
def test_siblings_per_batch_realistic_layout(real, epoch):
    _, ss, paths = real
    batches = list(m6.ShardStream(paths, BATCH, shuffle=True, seed=1, epoch=epoch))
    ids = np.concatenate([sample_ids(b) for b in batches])
    assert len(ids) == len(np.unique(ids)) == (len(ss) // BATCH) * BATCH  # each sample once
    cover = cover_of(ss)[ids]
    worst, mean_pairs = siblings_per_batch(cover, BATCH)
    assert worst <= m6d.MAX_SIBLINGS
    # a uniform random permutation of a window of W samples puts each of the 3 siblings of a
    # sample in its batch with probability (BATCH-1)/(W-1): mean pairs ≈ BATCH·3/2·63/(W-1),
    # averaged over the windows (the last one is short) by their number of batches
    expected = float(np.mean([BATCH * 1.5 * (BATCH - 1) / (w - 1)
                              for w in window_sizes(ss, 1, epoch) for _ in range(w // BATCH)]))
    assert 0.8 * expected < mean_pairs < 1.25 * expected, (mean_pairs, expected)
    # the old order (cover groups adjacent) had 6 pairs per complete group: ~96 per batch
    assert mean_pairs < 1.0
    # class balance per epoch unchanged: every class equally often
    labels = np.concatenate([b["label"] for b in batches])
    counts = np.bincount(labels, minlength=4)
    assert counts.max() - counts.min() <= BATCH


def test_window_order_sibling_limit_is_enforced():
    # a window of 2 shards with tiny batches: a raw permutation often puts 3–4 versions together
    cids = [np.repeat([f"a{i}" for i in range(16)], 4), np.repeat([f"b{i}" for i in range(16)], 4)]
    for w in range(50):
        for offset in (0, 3):
            perm = m6d.window_order(cids, 1, 0, w, batch=16, offset=offset)
            assert sorted(perm.tolist()) == list(range(128))
            c = np.concatenate(cids)[perm]
            chunks = [c[: 16 - offset]] + [c[a:a + 16] for a in range(16 - offset, 128, 16)]
            assert max(max(Counter(x.tolist()).values()) for x in chunks) <= 2


def test_order_is_deterministic_and_seeded(real):
    _, ss, paths = real
    a = m6d.train_sequence(ss, 1, 0, batch=BATCH)
    b = m6d.train_sequence(ss, 1, 0, batch=BATCH)
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
    for other in (m6d.train_sequence(ss, 1, 1, batch=BATCH), m6d.train_sequence(ss, 2, 0,
                                                                                 batch=BATCH)):
        assert not np.array_equal(a[1], other[1])
    s1 = [sample_ids(x) for x in m6.ShardStream(paths, BATCH, True, seed=1, epoch=0)]
    s2 = [sample_ids(x) for x in m6.ShardStream(paths, BATCH, True, seed=1, epoch=0)]
    assert all(np.array_equal(x, y) for x, y in zip(s1, s2, strict=True))


def test_shardstream_equals_multi_gpu_sequence_realistic(real):
    _, ss, paths = real
    ref = list(m6.ShardStream(paths, BATCH, shuffle=True, seed=3, epoch=1))
    seq = m6d.train_sequence(ss, 3, 1, batch=BATCH)
    for world in (1, 2, 4):
        bs = BATCH // world
        ranks = [list(m6d.train_batches(seq, bs, world, r)) for r in range(world)]
        assert all(len(r) == len(ref) for r in ranks)
        for b in (0, 1, 255, 256, len(ref) // 2, len(ref) - 1):
            got = np.concatenate([sample_ids(m6d.gather_batch(ss, *ranks[r][b][:2], pin=False))
                                  for r in range(world)])
            assert np.array_equal(got, sample_ids(ref[b]))
            assert ranks[0][b][2]["shards_done"] == ref[b]["shards_done"]


def test_resume_skips_whole_windows(real):
    _, ss, paths = real
    k = m6d.SHUFFLE_SHARDS
    full = list(m6.ShardStream(paths, BATCH, shuffle=True, seed=1, epoch=0))
    first = window_sizes(ss, 1, 0)[0]
    per_window = first // BATCH  # every window is a whole number of batches here
    assert {b["shards_done"] for b in full} == set(range(0, N_SHARDS, k))
    assert all(b["shards_done"] == 0 for b in full[:per_window])
    assert full[per_window]["shards_done"] == k
    for skip in (k, k + 3):  # a checkpoint inside a window restarts that window
        late = list(m6.ShardStream(paths, BATCH, shuffle=True, seed=1, epoch=0, skip_shards=skip))
        assert len(late) == len(full) - per_window
        for a, b in zip(late, full[per_window:], strict=True):
            assert np.array_equal(sample_ids(a), sample_ids(b)) and a["shards_done"] == b[
                "shards_done"]
    pos = m6d.samples_before_shard(ss, 1, 0, k + 3)
    assert pos == first
    seq = m6d.train_sequence(ss, 1, 0, batch=BATCH)
    late = list(m6d.train_batches(seq, BATCH, 1, 0, start_batch=pos // BATCH))
    assert np.array_equal(
        sample_ids(m6d.gather_batch(ss, *late[0][:2], pin=False)), sample_ids(full[per_window]))


def test_shuffle_shards_flag():
    args = m6.parse_args(["--data", "x", "--run-dir", "y"])
    assert args.shuffle_shards == m6d.SHUFFLE_SHARDS == 8
    assert m6.parse_args(["--data", "x", "--run-dir", "y", "--shuffle-shards", "2"]).shuffle_shards == 2
    with pytest.raises(SystemExit):
        m6.parse_args(["--data", "x", "--run-dir", "y", "--shuffle-shards", "0"])
