"""M6 BatchNorm sibling diagnostic (``--eval-only``, train/m6_diag.py) on synthetic data, CPU."""

from __future__ import annotations

import argparse
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")

from test_m6_multi_gpu import make_dataset  # noqa: E402

from fdtlib import shards as sh  # noqa: E402
from train import m6_diag  # noqa: E402
from train import m6_jpeg_stego as m6  # noqa: E402


@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    root = tmp_path_factory.mktemp("ds")
    return make_dataset(root, {"train": [24, 36, 20, 16], "val": [24, 16], "test": [8]})


def tiny_model(epoch_key: str, path, ds):
    args = argparse.Namespace(model="efficientnet_b0", pretrained=False, dropout=0.2,
                              drop_path=0.1, stem_stride=1)
    torch.manual_seed(0)
    model = m6.build_model(args, 4)
    # non-trivial running statistics, so eval and train-mode BN differ
    for mod in model.modules():
        if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
            mod.running_mean.uniform_(-0.5, 0.5)
            mod.running_var.uniform_(0.5, 2.0)
    jargs = {"model": "efficientnet_b0", "stem_stride": 1, "dropout": 0.2, "drop_path": 0.1,
             "task": "multiclass"}
    if epoch_key == "best":
        torch.save({"model": model.state_dict(), "classes": sh.load_index(ds)["classes"],
                    "args": jargs, "epoch": 0}, path)
    else:
        torch.save({"model": {f"module.{k}": v for k, v in model.state_dict().items()},
                    "state": {"epoch": 3}, "args": jargs, "classes": None}, path)
    return model


def test_pick_subset_whole_groups_fixed(ds):
    paths = [ds / s["path"] for s in sh.shards_of(sh.load_index(ds), "train")]
    data, order = m6_diag.pick_subset(paths, 40, 8, 3, seed=5)
    assert len(order) == 40 and sorted(order.tolist()) == list(range(40))
    lab = data["label"][order]
    # 3 groups of 4 per shard -> 12 per shard; the grouped order runs 0,1,2,3 per cover
    assert lab[:36].tolist() == [0, 1, 2, 3] * 9
    again, order2 = m6_diag.pick_subset(paths, 40, 8, 3, seed=5)
    assert np.array_equal(order, order2) and np.array_equal(data["y"], again["y"])
    # few shards: the split size raises the groups taken per shard so n is reached
    val = [ds / s["path"] for s in sh.shards_of(sh.load_index(ds), "val")]
    assert len(m6_diag.pick_subset(val, 40, 8, 3, seed=5)[1]) == 24
    assert len(m6_diag.pick_subset(val, 40, 8, 3, seed=5, total=40)[1]) == 40


def test_bn_train_mode_leaves_buffers_and_dropout_alone(ds, tmp_path):
    model = tiny_model("best", tmp_path / "best.pt", ds)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    paths = [ds / s["path"] for s in sh.shards_of(sh.load_index(ds), "val")]
    data, order = m6_diag.pick_subset(paths, 32, 8, 100, seed=0)
    tf = m6.GpuTransform(torch.device("cpu"))
    pa, _ = m6_diag.score(model, data, order, 8, tf, None, bn_batch_stats=False)
    pb, _ = m6_diag.score(model, data, order, 8, tf, None, bn_batch_stats=True)
    pb2, _ = m6_diag.score(model, data, order, 8, tf, None, bn_batch_stats=True)
    assert not np.allclose(pa, pb)  # batch statistics are really used
    assert np.allclose(pb, pb2, atol=1e-6)  # deterministic: dropout / drop-path stay off
    for k, v in model.state_dict().items():
        assert torch.equal(v, before[k]), k
    assert not model.training


def test_eval_only_end_to_end(ds, tmp_path):
    tiny_model("best", tmp_path / "best.pt", ds)
    tiny_model("last", tmp_path / "last.pt", ds)
    run, out = tmp_path / "run", tmp_path / "out"
    rc = m6.main(["--data", str(ds), "--run-dir", str(run), "--device", "cpu", "--amp", "none",
                  "--batch-size", "8", "--eval-only",
                  "--eval-ckpt", f"{tmp_path / 'best.pt'},{tmp_path / 'last.pt'}",
                  "--eval-samples", "40", "--eval-groups-per-shard", "3",
                  "--eval-out", str(out)])
    assert rc == 0
    res = json.loads((out / "diag-bn.json").read_text())
    assert (out / "diag-bn.md").read_text().count("\n| ") == 1 + 2 * 2 * 4  # header + rows
    assert res["subset_sizes"] == {"train": 40, "val": 40}
    assert res["ckpts"]["best"]["epochs_completed"] == 1
    assert res["ckpts"]["last"]["epochs_completed"] == 3
    rows = {(r["ckpt"], r["split"], r["mode"]): r for r in res["rows"]}
    assert len(rows) == 16
    for ck in ("best", "last"):
        for split in ("train", "val"):
            a, d = rows[ck, split, "a_eval_grouped"], rows[ck, split, "d_eval_shuffled"]
            assert a["n"] == d["n"] == 40
            assert abs(a["auc"] - d["auc"]) < 1e-6 and abs(a["loss"] - d["loss"]) < 1e-4
            for c in ("juniward", "nsf5", "uerd"):
                assert f"auc_{c}" in rows[ck, split, "b_bntrain_grouped"]
    assert not (run / "DONE.json").exists()


def test_eval_only_needs_ckpt(ds, tmp_path):
    with pytest.raises(SystemExit):
        m6.parse_args(["--data", str(ds), "--run-dir", str(tmp_path), "--eval-only"])
