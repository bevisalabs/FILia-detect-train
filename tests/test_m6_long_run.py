"""M6 trainer additions for long runs (2026-12-21): checkpoint selection on a low-false-alarm
metric, weight EMA, BatchNorm recalibration (PreciseBN), the batch-sibling guard, the per-epoch
BN train/eval gap check and the payload-estimate head.

Unit tests on CPU, then end-to-end runs of the trainer on a tiny synthetic dataset (32² tiles,
payload varying per sample), single process and 2-process gloo DDP, with ONNX export.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")

from test_m6_multi_gpu import CLASSES, trainer  # noqa: E402

from fdtlib import manifest as mf  # noqa: E402
from fdtlib import shards as sh  # noqa: E402
from train import m6_dist as m6d  # noqa: E402
from train import m6_jpeg_stego as m6  # noqa: E402

BASE = ["--data", "x", "--run-dir", "y", "--no-pretrained"]


def make_payload_dataset(root: Path, sizes: dict[str, list[int]], tile: int = 32,
                         seed: int = 0) -> Path:
    """Like test_m6_multi_gpu.make_dataset, but each stego sample has its own payload
    (0.05–0.5 bpnzAC) and a signal that grows with it."""
    rng = np.random.default_rng(seed)
    shards, n_by_split, cid = [], {}, 0
    for split, ns in sizes.items():
        for k, n in enumerate(ns):
            b = tile // 8
            y = rng.laplace(0, 2, size=(n, b, b, 8, 8)).astype(np.int16)
            label = np.tile(np.arange(4, dtype=np.uint8), n // 4)
            payload = np.where(label > 0, rng.uniform(0.05, 0.5, n), 0).astype(np.float32)
            y[:, :, :, 7, 7] += np.round(payload * 12).astype(np.int16)[:, None, None]
            ids = np.repeat([f"c{cid + i}" for i in range(n // 4)], 4)
            cid += n // 4
            rel = f"{split}/shard-{k:05d}.npz"
            sh.write_shard(root / rel, {
                "y": y, "qt": np.full((n, 8, 8), 2, np.uint16), "label": label,
                "payload": payload, "qf": np.full(n, 90, np.uint8), "cover_id": ids})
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
    # val: 104 covers, enough for TPR at 1e-2 FPR
    return make_payload_dataset(tmp_path_factory.mktemp("pds"),
                                {"train": [48, 32, 40], "val": [208, 208], "test": [40]})


# ------------------------------------------------------------------ selection metric
def test_select_score_and_flag():
    val = {"auc": 0.8, "recall_at_fpr_0.01": 0.3, "recall_at_fpr_0.001": 0.1}
    assert m6.select_score(val, "auc") == 0.8
    assert m6.select_score(val, "tpr_at_fpr_0.01") == 0.3
    assert m6.select_score(val, "tpr_at_fpr_0.001") == 0.1
    assert np.isnan(m6.select_score({"auc": 0.8}, "tpr_at_fpr_0.001"))  # not measurable
    a = m6.parse_args(BASE)
    assert (a.select_metric, a.ema_decay, a.bn_recalib_batches, a.payload_head) == \
        ("auc", 0.0, 0, False)
    assert a.sibling_guard == m6d.MAX_SIBLINGS and a.bn_gap_samples > 0
    a = m6.parse_args(BASE + ["--select-metric", "tpr_at_fpr_0.001", "--ema-decay", "0.999",
                              "--bn-recalib-batches", "200", "--payload-head"])
    assert a.select_metric == "tpr_at_fpr_0.001" and a.ema_decay == 0.999
    with pytest.raises(SystemExit):
        m6.parse_args(BASE + ["--ema-decay", "1.0"])
    with pytest.raises(SystemExit):
        m6.parse_args(BASE + ["--payload-bins", "0.3,0.1"])


def test_check_select_metric_needs_enough_val_covers(ds):
    index = sh.load_index(ds)
    m6.check_select_metric(index, "auc")
    m6.check_select_metric(index, "tpr_at_fpr_0.01")  # 104 covers >= 100
    with pytest.raises(SystemExit, match="1000 val covers"):
        m6.check_select_metric(index, "tpr_at_fpr_0.001")


# ------------------------------------------------------------------ EMA
def bn_net():
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Conv2d(1, 4, 3), torch.nn.BatchNorm2d(4),
                               torch.nn.ReLU(), torch.nn.Dropout(0.5),
                               torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(),
                               torch.nn.Linear(4, 2))


def test_ema_averages_weights_and_bn_buffers():
    net = bn_net()
    ema = m6.WeightEMA(net, 0.9)
    assert ema.decay_at(0) == pytest.approx(0.1) and ema.decay_at(10_000) == 0.9
    assert not any(p.requires_grad for p in ema.module.parameters())
    w0 = net[0].weight.detach().clone()
    rm0 = net[1].running_mean.clone()
    with torch.no_grad():
        net[0].weight.add_(1.0)
    net.train()
    net(torch.randn(8, 1, 8, 8) + 3)  # moves the BN running stats and num_batches_tracked
    ema.update(10_000)  # decay 0.9
    assert torch.allclose(ema.module[0].weight, w0 + 0.1, atol=1e-6)
    assert torch.allclose(ema.module[1].running_mean,
                          0.9 * rm0 + 0.1 * net[1].running_mean, atol=1e-6)
    assert int(ema.module[1].num_batches_tracked) == int(net[1].num_batches_tracked) == 1
    # many updates with fixed weights converge to them
    for _ in range(200):
        ema.update(10_000)
    assert torch.allclose(ema.module[0].weight, net[0].weight, atol=1e-6)
    # state dict round trip
    other = m6.WeightEMA(bn_net(), 0.9)
    other.load_state_dict(ema.state_dict())
    assert torch.equal(other.module[0].weight, ema.module[0].weight)


# ------------------------------------------------------------------ BN recalibration
class Tf:
    """GpuTransform stand-in: the batch already holds images."""

    device = torch.device("cpu")

    def __call__(self, batch, augment):
        return batch["x"], batch["label"]


def test_bn_recalibrate_population_statistics():
    net = bn_net()
    gen = torch.Generator().manual_seed(1)
    batches = [{"x": torch.randn(16, 1, 8, 8, generator=gen) * 2 + 5,
                "label": torch.zeros(16, dtype=torch.long)} for _ in range(6)]
    w = {k: v.clone() for k, v in net.state_dict().items() if "running" not in k
         and "num_batches" not in k}
    used = m6.bn_recalibrate(net, iter(batches), 4, Tf(), None)
    assert used == 4
    # the plain average of the 4 batches' statistics (momentum None), first 4 batches only
    with torch.no_grad():
        feats = [net[0](b["x"]) for b in batches[:4]]
    mean = torch.stack([f.mean((0, 2, 3)) for f in feats]).mean(0)
    var = torch.stack([f.var((0, 2, 3), unbiased=True) for f in feats]).mean(0)
    assert torch.allclose(net[1].running_mean, mean, atol=1e-5)
    assert torch.allclose(net[1].running_var, var, atol=1e-4)
    assert net[1].momentum == 0.1 and not net.training  # restored, eval mode
    for k, v in w.items():  # no weight changed
        assert torch.equal(net.state_dict()[k], v), k
    assert m6.bn_recalibrate(net, iter(batches), 0, Tf(), None) == 0


# ------------------------------------------------------------------ sibling guard
def test_sibling_stats():
    assert m6d.sibling_stats(np.array(["a", "b", "c"])) == (1, 0, 0)
    assert m6d.sibling_stats(np.array(["a", "b", "a", "c", "c", "c"])) == (3, 4, 5)
    assert m6d.sibling_stats(np.array([], dtype="U1")) == (0, 0, 0)


def reference_siblings(cover: np.ndarray, bs: int) -> np.ndarray:
    rows = []
    for a in range(0, len(cover) - bs + 1, bs):
        c = np.array(list(Counter(cover[a:a + bs].tolist()).values()))
        rows.append((c.max(), (c * (c - 1) // 2).sum(), c[c > 1].sum()))
    return np.array(rows, np.int64)


@pytest.mark.parametrize("shuffle_shards", [1, 8])
def test_batch_siblings_match_counting(ds, tmp_path, shuffle_shards):
    index = sh.load_index(ds)
    infos = sh.shards_of(index, "train")
    m6d.unpack_all(ds, infos, tmp_path, jobs=1)
    ss = m6d.ShardSet(tmp_path, infos)
    bs = 8
    seq = m6d.train_sequence(ss, 3, 0, shuffle_shards, bs)
    cover = np.concatenate([np.asarray(d["cover_id"]) for d in ss.data])
    off = np.concatenate([[0], np.cumsum(ss.sizes)[:-1]])
    ref = reference_siblings(cover[off[seq[0]] + seq[1]], bs)
    got = m6d.batch_siblings(ss, seq, bs)
    assert np.array_equal(got, ref)
    assert got[:, 0].max() <= m6d.MAX_SIBLINGS
    # ShardStream (single GPU path) reports the same per batch
    paths = [ds / s["path"] for s in infos]
    sbs = [b["siblings"] for b in m6.ShardStream(paths, bs, shuffle=True, seed=3, epoch=0,
                                                 shuffle_shards=shuffle_shards)]
    assert np.array_equal(np.array(sbs, np.int64), ref)


def test_shardstream_close_stops_reader(ds):
    paths = [ds / s["path"] for s in sh.shards_of(sh.load_index(ds), "train")]
    st = m6.ShardStream(paths, 4, shuffle=True, seed=1, epoch=0, prefetch=1)
    it = iter(st)
    first = next(it)
    assert {"y", "qt", "label", "payload", "siblings", "shards_done"} <= set(first)
    assert "cover_id" not in first
    st.close()
    import time

    time.sleep(1.2)  # the reader notices within its 0.5 s put timeout
    assert st.q.qsize() <= 1


# ------------------------------------------------------------------ BN gap check
def test_bn_gap_check_leaves_model_unchanged(ds):
    args = m6.parse_args(["--data", str(ds), "--run-dir", "y", "--no-pretrained"])
    model = m6.build_model(args, 4).eval()
    index = sh.load_index(ds)
    paths = [ds / s["path"] for s in sh.shards_of(index, "val")]
    subset = m6.bn_gap_subset(paths, 64, 16, 1, index["splits"]["val"])
    assert len(subset[1]) == 64
    before = {k: v.clone() for k, v in model.state_dict().items()}
    res = m6.bn_gap_check(model, subset, 16, m6.GpuTransform(torch.device("cpu")), None)
    assert res["n"] == 64 and {"auc_eval", "auc_bntrain_grouped", "gap"} <= set(res)
    assert res["gap"] == pytest.approx(res["auc_bntrain_grouped"] - res["auc_eval"])
    for k, v in model.state_dict().items():
        assert torch.equal(v, before[k]), k
    assert not model.training


# ------------------------------------------------------------------ payload head
def test_payload_net_and_loss():
    args = m6.parse_args(BASE + ["--payload-head"])
    net = m6.build_model(args, 4).eval()
    assert isinstance(net, m6.PayloadNet)
    logits, pl = net(torch.randn(3, 1, 32, 32))
    assert logits.shape == (3, 4) and pl.shape == (3,)
    assert torch.equal(m6.payload_bpnzac(pl), torch.zeros(3))  # zero-initialised head
    assert m6.payload_bpnzac(torch.tensor([-1.0, 2.0])).tolist() == pytest.approx([0.0, 0.2])
    loss = m6.payload_loss(torch.tensor([1.0, 0.0]), torch.tensor([0.1, 0.0]))
    assert float(loss) == pytest.approx(0.0)
    assert m6.split_out(logits) == (logits, None)
    assert not isinstance(m6.build_model(m6.parse_args(BASE), 4), m6.PayloadNet)


def test_payload_metrics():
    lab = np.array([0, 1, 2, 3] * 30)
    rng = np.random.default_rng(0)
    true = np.where(lab > 0, rng.uniform(0.05, 0.5, len(lab)), 0.0)
    m = m6.payload_metrics(true, true, lab, CLASSES, [0.15, 0.3])
    assert m["mae"] == 0 and m["mae_stego"] == 0 and m["spearman_stego"] == pytest.approx(1.0)
    assert m["bin_accuracy_stego"] == 1.0 and m["mean_cover_estimate"] == 0
    assert m["n_bin_small"] + m["n_bin_medium"] + m["n_bin_large"] == 90
    conf = np.array(m["bin_confusion_stego"])
    assert conf.sum() == 90 and np.trace(conf) == 90
    assert {"mae_juniward", "spearman_nsf5", "mae_bin_large"} <= set(m)
    pred = true + 0.1 * (lab > 0)
    m = m6.payload_metrics(pred, true, lab, CLASSES, [0.15, 0.3])
    assert m["mae_stego"] == pytest.approx(0.1) and m["mae_cover"] == 0
    assert m["spearman_stego"] == pytest.approx(1.0) and m["bin_accuracy_stego"] < 1


# ------------------------------------------------------------------ end to end
COMMON = ["--no-pretrained", "--device", "cpu", "--amp", "none", "--log-every", "1",
          "--no-verify-shards", "--bn-gap-samples", "64"]
NEW = ["--select-metric", "tpr_at_fpr_0.01", "--ema-decay", "0.9", "--bn-recalib-batches", "3",
       "--payload-head", "--payload-loss-weight", "0.3", "--early-stop-patience", "4"]


def epochs_of(run: Path) -> list[dict]:
    return [r for r in map(json.loads, (run / "train_log.jsonl").read_text().splitlines())
            if "val" in r]


def check_epoch_record(r: dict):
    assert r["select"]["metric"] == "tpr_at_fpr_0.01" and "best" in r["select"]
    assert r["ema"] is True
    assert r["siblings"]["batches"] > 0 and r["siblings"]["max"] <= m6d.MAX_SIBLINGS
    assert {"pairs_mean", "shared_mean"} <= set(r["siblings"])
    p = r["val"]["payload"]
    assert {"mae", "mae_stego", "spearman_stego", "mae_bin_small", "mae_juniward",
            "bin_accuracy_stego"} <= set(p)
    assert "recall_at_fpr_0.01" in r["val"]


def test_end_to_end_single_process_with_resume(ds, tmp_path):
    from fdtlib.ort import load

    ort = load()

    run = tmp_path / "run"
    a = ["--data", str(ds), "--run-dir", str(run), "--batch-size", "8"] + COMMON + NEW
    r = trainer(a + ["--epochs", "1", "--no-export"], 1, tmp_path)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    assert "select_metric=tpr_at_fpr_0.01 ema_decay=0.9" in r.stdout
    c = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
    assert c["ema"] is not None and c["state"]["select_metric"] == "tpr_at_fpr_0.01"
    assert any(k.startswith("payload_head.") for k in c["model"])
    # resume to 2 epochs: the EMA comes from the checkpoint
    r = trainer(a + ["--epochs", "2"], 1, tmp_path)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    assert "has no EMA weights" not in r.stdout
    recs = epochs_of(run)
    assert [x["epoch"] for x in recs] == [0, 1]
    for x in recs:
        check_epoch_record(x)
        assert "bn_gap" in x and x["bn_gap"]["n"] == 64
        assert "train_loss_payload_mean" in x
    m = json.loads((run / "metrics.json").read_text())
    assert m["selection"]["metric"] == "tpr_at_fpr_0.01" and m["selection"]["ema"] is True
    assert m["bn_recalib"]["batches_used"] == 3 and isinstance(m["bn_recalib"]["kept"], bool)
    assert m["settings"]["ema_decay"] == 0.9 and m["settings"]["payload_head"] is True
    assert "payload" in m["test"] and "payload" in m["val"]
    best = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    assert best["ema"] is True and best["epoch"] == m["best_epoch"]
    card = json.loads((run / "model_card.json").read_text())
    assert card["outputs"]["payload_bpnzac"] == ["N"]
    assert card["payload"]["bins"]["names"] == ["small", "medium", "large"]
    assert "Unreliable at small payloads" in card["payload"]["note"]
    assert "payload_bpnzac" in card["check"]["onnxruntime_max_abs_diff_per_output"]
    sess = ort.InferenceSession(str(run / "model.onnx"), providers=["CPUExecutionProvider"])
    assert [o.name for o in sess.get_outputs()] == ["probs", "p_stego", "payload_bpnzac"]
    out = sess.run(None, {"coef": np.random.default_rng(0).normal(
        0, 20, (3, 4, 4, 8, 8)).astype(np.float32)})
    assert out[2].shape == (3,) and (out[2] >= 0).all()


def test_select_metric_refuses_resume_with_other_metric(ds, tmp_path):
    run = tmp_path / "run"
    a = ["--data", str(ds), "--run-dir", str(run), "--batch-size", "8", "--no-export",
         "--bn-gap-samples", "0"] + COMMON[:-2]
    r = trainer(a + ["--epochs", "1", "--max-steps", "2"], 1, tmp_path)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    (run / "DONE.json").unlink()
    r = trainer(a + ["--epochs", "2", "--select-metric", "tpr_at_fpr_0.01"], 1, tmp_path)
    assert r.returncode != 0 and "selects on auc" in (r.stdout + r.stderr)


def test_sibling_guard_fails_loudly(ds, tmp_path):
    # limit 1: any two versions of one cover in a batch stop the run (seeded order has some)
    r = trainer(["--data", str(ds), "--run-dir", str(tmp_path / "g"), "--batch-size", "16",
                 "--epochs", "1", "--sibling-guard", "1", "--no-export"] + COMMON, 1, tmp_path)
    assert r.returncode != 0
    assert "SIBLING GUARD" in r.stdout + r.stderr


def test_end_to_end_ddp_two_processes(ds, tmp_path):
    run = tmp_path / "ddp"
    a = ["--data", str(ds), "--run-dir", str(run), "--cache-dir", str(tmp_path / "c"),
         "--batch-size", "4", "--epochs", "2"] + COMMON + NEW
    r = trainer(a, 2, tmp_path)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    recs = epochs_of(run)
    assert [x["epoch"] for x in recs] == [0, 1]
    for x in recs:
        check_epoch_record(x)
    m = json.loads((run / "metrics.json").read_text())
    assert m["bn_recalib"]["batches_used"] == 3
    assert m["test"]["payload"]["n"] == sh.load_index(ds)["splits"]["test"]
    assert m["val"]["n"] == sh.load_index(ds)["splits"]["val"]
    card = json.loads((run / "model_card.json").read_text())
    assert card["outputs"]["payload_bpnzac"] == ["N"]
