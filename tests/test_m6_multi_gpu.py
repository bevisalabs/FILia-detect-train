"""Multi-GPU path of the M6 trainer (train/m6_dist.py), on CPU with the gloo backend.

The sample order is checked against the single-process ShardStream; the end-to-end test runs
``torchrun --nproc_per_node 2`` on a tiny synthetic dataset (32² tiles) and checks samples seen,
one checkpoint, resume with another world size, metrics equal to the single-process code and the
ONNX export.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")

from fdtlib import manifest as mf  # noqa: E402
from fdtlib import shards as sh  # noqa: E402
from train import m6_dist as m6d  # noqa: E402
from train import m6_jpeg_stego as m6  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CLASSES = ["cover", "juniward", "nsf5", "uerd"]


def make_dataset(root: Path, sizes: dict[str, list[int]], tile: int = 32, seed: int = 0) -> Path:
    """Synthetic shards in the prep/ format: groups of cover + 3 stego versions, adjacent.
    Stego samples get a small signal so the model has something to learn."""
    rng = np.random.default_rng(seed)
    shards, n_by_split, cid = [], {}, 0
    for split, ns in sizes.items():
        for k, n in enumerate(ns):
            assert n % 4 == 0
            b = tile // 8
            y = rng.laplace(0, 2, size=(n, b, b, 8, 8)).astype(np.int16)
            label = np.tile(np.arange(4, dtype=np.uint8), n // 4)
            y[label > 0, :, :, 7, 7] += 3
            ids = np.repeat([f"c{cid + i}" for i in range(n // 4)], 4)
            cid += n // 4
            rel = f"{split}/shard-{k:05d}.npz"
            sh.write_shard(root / rel, {
                "y": y, "qt": np.full((n, 8, 8), 2, np.uint16), "label": label,
                "payload": (label > 0).astype(np.float32) * 0.4,
                "qf": np.full(n, 90, np.uint8), "cover_id": ids})
            counts = {c: int((label == i).sum()) for i, c in enumerate(CLASSES)}
            shards.append({"path": rel, "split": split, "n": n,
                           "sha256": mf.sha256_file(root / rel), "counts": counts})
            n_by_split[split] = n_by_split.get(split, 0) + n
    index = {"format_version": sh.FORMAT_VERSION, "classes": CLASSES, "tile": tile,
             "families": ["synthetic"], "licences": ["CC0-1.0"], "ship_ok": True,
             "splits": n_by_split, "shards": shards}
    index["content_sha256"] = hashlib.sha256(
        "".join(s["sha256"] for s in shards).encode()).hexdigest()
    (root / "dataset.json").write_text(json.dumps(index))
    return root


@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    root = tmp_path_factory.mktemp("ds")
    return make_dataset(root, {"train": [24, 36, 20, 16], "val": [24], "test": [20, 12]})


def shard_set(ds: Path, split: str, cache: Path) -> m6d.ShardSet:
    index = sh.load_index(ds)
    infos = sh.shards_of(index, split)
    m6d.unpack_all(ds, infos, cache, jobs=1)
    return m6d.ShardSet(cache, infos)


# ------------------------------------------------------------------ unpacking
def test_unpack_matches_npz_and_is_idempotent(ds, tmp_path):
    info = sh.load_index(ds)["shards"][1]
    dest = sh.unpacked_dir(tmp_path, info)
    sh.unpack_shard(ds / info["path"], dest)
    first = (dest / "y.npy").stat().st_mtime_ns
    sh.unpack_shard(ds / info["path"], dest)  # cached: not rewritten
    assert (dest / "y.npy").stat().st_mtime_ns == first
    a, b = sh.read_shard(ds / info["path"]), sh.open_unpacked(dest)
    for k in sh.FIELDS:
        assert np.array_equal(a[k], b[k]), k
    assert isinstance(b["y"], np.memmap)
    assert not list(tmp_path.glob("*.tmp*"))


def test_unpack_all_parallel_shares(ds, tmp_path):
    infos = sh.load_index(ds)["shards"]
    n0 = m6d.unpack_all(ds, infos, tmp_path, jobs=2, rank=0, world=2)
    n1 = m6d.unpack_all(ds, infos, tmp_path, jobs=1, rank=1, world=2)
    assert n0 + n1 == len(infos)
    assert m6d.unpack_all(ds, infos, tmp_path, jobs=2) == 0


# ------------------------------------------------------------------ sample order
def shardstream_batches(ds, bs, epoch, skip=0, shuffle_shards=m6d.SHUFFLE_SHARDS):
    index = sh.load_index(ds)
    paths = [ds / s["path"] for s in sh.shards_of(index, "train")]
    return list(m6.ShardStream(paths, bs, shuffle=True, seed=7, epoch=epoch, skip_shards=skip,
                               shuffle_shards=shuffle_shards))


@pytest.mark.parametrize("shuffle_shards", [1, 2, 8])
@pytest.mark.parametrize("world", [1, 2, 3])
@pytest.mark.parametrize("epoch", [0, 1])
def test_global_batches_equal_single_process_batches(ds, tmp_path, world, epoch, shuffle_shards):
    ss = shard_set(ds, "train", tmp_path)
    bs = 4
    ref = shardstream_batches(ds, bs * world, epoch, shuffle_shards=shuffle_shards)
    seq = m6d.train_sequence(ss, seed=7, epoch=epoch, shuffle_shards=shuffle_shards,
                             batch=bs * world)
    ranks = [list(m6d.train_batches(seq, bs, world, r)) for r in range(world)]
    assert all(len(r) == len(ref) for r in ranks)  # equal steps on every rank
    assert len(ref) == len(ss) // (bs * world)
    for b, want in enumerate(ref):
        parts = [m6d.gather_batch(ss, *ranks[r][b][:2], pin=False) for r in range(world)]
        y = torch.cat([p["y"] for p in parts]).numpy()
        label = torch.cat([p["label"] for p in parts]).numpy()
        assert np.array_equal(y, want["y"]) and np.array_equal(label, want["label"])
        assert np.allclose(torch.cat([p["qt"] for p in parts]).numpy(), want["qt"])
        meta = ranks[0][b][2]
        assert meta["shards_done"] == want["shards_done"]
        assert meta["samples_done"] == (b + 1) * bs * world


def test_resume_positions(ds, tmp_path):
    ss = shard_set(ds, "train", tmp_path)
    seq = m6d.train_sequence(ss, seed=7, epoch=0, shuffle_shards=2, batch=8)
    full = list(m6d.train_batches(seq, 4, 2, 0))
    late = list(m6d.train_batches(seq, 4, 2, 0, start_batch=3))
    assert len(late) == len(full) - 3
    for a, b in zip(late, full[3:], strict=True):
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and a[2] == b[2]
    order = m6d.shard_order(4, 7, 0)
    assert m6d.samples_before_shard(ss, 7, 0, 2, 2) == int(ss.sizes[order[:2]].sum())
    assert m6d.samples_before_shard(ss, 7, 0, 3, 2) == int(ss.sizes[order[:2]].sum())
    assert m6d.samples_before_shard(ss, 7, 0, 3, 8) == 0  # rounded down to a whole window
    # the old path resumed after shards_done (window 2) emits exactly the later windows' samples
    ref = shardstream_batches(ds, 8, 0, skip=2, shuffle_shards=2)
    pos0 = m6d.samples_before_shard(ss, 7, 0, 2, 2)
    rest = len(ss) - pos0
    assert len(ref) == rest // 8 and all(b["shards_done"] >= 2 for b in ref)
    want = m6d.gather_batch(ss, seq[0][pos0:], seq[1][pos0:], False)
    got = np.concatenate([b["y"] for b in ref])
    key = lambda y: sorted(map(bytes, y.reshape(len(y), -1)))  # noqa: E731
    assert set(key(got)) <= set(key(want["y"].numpy()))


def test_eval_batches_cover_everything_once(ds, tmp_path):
    ss = shard_set(ds, "test", tmp_path)
    for world in (1, 2, 3):
        got = []
        for r in range(world):
            for sids, rows, _ in m6d.eval_batches(ss, 5, world, r):
                assert len(sids) <= 5
                got += list(zip(sids.tolist(), rows.tolist(), strict=True))
        assert got == [(s, i) for s in range(len(ss.data)) for i in range(ss.sizes[s])]


def test_indexed_stream_order_and_early_stop(ds, tmp_path):
    ss = shard_set(ds, "train", tmp_path)
    seq = m6d.train_sequence(ss, seed=1, epoch=0, batch=4)
    items = list(m6d.train_batches(seq, 4, 1, 0))
    got = [b["samples_done"] for b in m6d.IndexedStream(ss, items, threads=3, prefetch=1)]
    assert got == [m[2]["samples_done"] for m in items]
    stream = m6d.IndexedStream(ss, items, threads=2, prefetch=1)
    for _ in zip(range(2), stream, strict=False):
        pass
    assert stream.stop.is_set()


def test_strip_module():
    sd = {"module.conv.weight": 1, "_orig_mod.module.bn.bias": 2, "fc.weight": 3}
    assert m6d.strip_module(sd) == {"conv.weight": 1, "bn.bias": 2, "fc.weight": 3}


# ------------------------------------------------------------------ end to end (torchrun, gloo)
def trainer(args: list[str], nproc: int, tmp: Path) -> subprocess.CompletedProcess:
    env = {**os.environ, "OMP_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1"}
    env.pop("FDT_S3_RUN", None)
    if nproc > 1:
        cmd = [sys.executable, "-I", "-m", "torch.distributed.run", "--standalone",
               f"--nproc_per_node={nproc}", "-m", "train.m6_jpeg_stego"]
    else:
        cmd = [sys.executable, "-I", "-m", "train.m6_jpeg_stego"]
    return subprocess.run(cmd + args, cwd=REPO, env=env, capture_output=True, text=True,
                          timeout=900)


def steps(run: Path) -> list[dict]:
    return [r for r in map(json.loads, (run / "train_log.jsonl").read_text().splitlines())
            if "step" in r]


def test_ddp_two_processes_end_to_end(ds, tmp_path):
    common = ["--data", str(ds), "--epochs", "1", "--no-pretrained", "--device", "cpu",
              "--amp", "none", "--log-every", "1", "--no-verify-shards"]
    n_train = sh.load_index(ds)["splits"]["train"]

    # single process, original path, batch 8
    one = tmp_path / "one"
    r = trainer(common + ["--run-dir", str(one), "--batch-size", "8", "--no-export"], 1, tmp_path)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]

    # two processes, batch 4 each = global 8, linear LR scaling against base batch 4
    two = tmp_path / "two"
    cache = tmp_path / "cache"
    r = trainer(common + ["--run-dir", str(two), "--batch-size", "4", "--cache-dir", str(cache),
                          "--lr", "1e-3", "--lr-scale", "linear", "--lr-base-batch", "4"],
                2, tmp_path)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    assert "global_batch=8" in r.stdout and "lr=0.002" in r.stdout
    assert len(steps(one)) == len(steps(two)) == n_train // 8  # same samples seen in total
    assert all(s["world_size"] == 2 and "data_wait_max" in s for s in steps(two))
    assert sorted(p.name for p in two.iterdir() if p.suffix == ".pt") == ["best.pt", "last.pt"]
    assert not list(two.glob("*.tmp"))
    metrics = json.loads((two / "metrics.json").read_text())
    assert metrics["args"]["world_size"] == 2 and metrics["args"]["global_batch"] == 8
    assert metrics["args"]["lr_effective"] == pytest.approx(2e-3)
    assert set(metrics) == set(json.loads((one / "metrics.json").read_text()))
    assert (two / "model.onnx").exists() and (two / "DONE.json").exists()
    card = json.loads((two / "model_card.json").read_text())
    assert card["classes"] == CLASSES

    # metrics: gathered 2-process evaluation == single-process evaluate() with the same weights
    best = torch.load(two / "best.pt", map_location="cpu", weights_only=False)
    assert not any(k.startswith("module.") for k in best["model"])
    args = m6.parse_args(common + ["--run-dir", str(tmp_path / "x"), "--batch-size", "4"])
    model = m6.build_model(args, len(CLASSES)).to(memory_format=torch.channels_last)
    model.load_state_dict(best["model"])
    index = sh.load_index(ds)
    paths = [ds / s["path"] for s in sh.shards_of(index, "test")]
    # same thread count as the trainer processes (OMP_NUM_THREADS=1): a barely trained model
    # scores every sample within ~1e-6, where another CPU kernel split can flip the ranking
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        ref = m6.evaluate(model, paths, m6.GpuTransform(torch.device("cpu")), args, CLASSES,
                          None)
    finally:
        torch.set_num_threads(threads)
    assert ref.keys() == metrics["test"].keys()
    for k, v in ref.items():
        assert metrics["test"][k] == pytest.approx(v, abs=1e-6), k

    # interrupted with world size 2 (stop file), resumed with world size 1
    stop = tmp_path / "STOP"
    stop.touch()
    three = tmp_path / "three"
    r = trainer(common + ["--run-dir", str(three), "--batch-size", "4", "--cache-dir", str(cache),
                          "--stop-file", str(stop), "--sync-every", "2", "--no-export"],
                2, tmp_path)
    assert r.returncode != 0 and (three / "INTERRUPTED").exists(), r.stderr[-2000:]
    assert r.stdout.count("stop file found") == 1  # rank 0 reports and checkpoints once
    c = torch.load(three / "last.pt", map_location="cpu", weights_only=False)
    assert c["state"]["step"] == 2 and c["state"]["samples_done"] == 16
    assert c["args"]["world_size"] == 2
    stop.unlink()
    r = trainer(common + ["--run-dir", str(three), "--batch-size", "8", "--cache-dir", str(cache),
                          "--no-export"], 1, tmp_path)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    assert "checkpoint world size 2, now 1" in r.stdout
    assert not (three / "INTERRUPTED").exists()
    assert [s["step"] for s in steps(three)] == list(range(1, n_train // 8 + 1))
    assert json.loads((three / "metrics.json").read_text())["args"]["world_size"] == 1
