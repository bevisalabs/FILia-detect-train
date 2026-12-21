"""M6 trainer options: early stopping, stochastic depth (--drop-path) and the binary task.

Unit tests for the early-stop rule, label mapping, class weights and drop-path wiring; end-to-end
runs of the trainer on the tiny synthetic dataset of test_m6_multi_gpu (CPU), single process and
2-process gloo DDP, including early stopping across a resume.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")

from test_m6_multi_gpu import CLASSES, make_dataset, trainer  # noqa: E402

from fdtlib import shards as sh  # noqa: E402
from train import m6_jpeg_stego as m6  # noqa: E402


# ------------------------------------------------------------------ early-stop rule
def run_rule(scores, patience, min_delta=0.002, state=None):
    state = state if state is not None else {}
    stops = [m6.early_stop_update(state, s, patience, min_delta) for s in scores]
    return stops, state


def test_early_stop_m6_stem1_curve():
    # val AUC of run m6-stem1-e25, epochs 1-8: best at epoch 2
    curve = [0.636, 0.701, 0.681, 0.673, 0.649, 0.651, 0.606, 0.616]
    stops, state = run_rule(curve, patience=3)
    assert stops.index(True) == 4  # epoch 5 (index 4): three epochs without a gain since 0.701
    assert state["es_best"] == 0.701
    stops, _ = run_rule(curve, patience=1)
    assert stops.index(True) == 2


def test_early_stop_min_delta_and_nan():
    # +0.001 is below min_delta: not an improvement
    stops, state = run_rule([0.70, 0.701, 0.7015], patience=2, min_delta=0.002)
    assert stops == [False, False, True] and state["es_best"] == 0.70
    stops, state = run_rule([0.70, 0.703, 0.704, 0.7041], patience=2, min_delta=0.002)
    assert stops == [False, False, False, True] and state["es_best"] == 0.703
    stops, state = run_rule([float("nan"), 0.6], patience=2)
    assert stops == [False, False] and state["es_best"] == 0.6 and state["es_bad_epochs"] == 0


def test_early_stop_off_never_stops():
    stops, state = run_rule([0.7, 0.6, 0.5, 0.4], patience=0)
    assert not any(stops) and state["es_bad_epochs"] == 3


def test_early_stop_state_survives_checkpoint(tmp_path):
    curve = [0.636, 0.701, 0.681, 0.673, 0.649]
    _, state = run_rule(curve[:3], patience=3)  # interrupted after epoch 3
    torch.save({"state": state}, tmp_path / "last.pt")
    state = torch.load(tmp_path / "last.pt", weights_only=False)["state"]
    stops, state = run_rule(curve[3:], patience=3, state=state)
    assert stops == [False, True]
    assert stops == run_rule(curve, patience=3)[0][3:]


# ------------------------------------------------------------------ binary task
def test_binary_label_mapping():
    lab = torch.tensor([0, 1, 2, 3, 0, 3])
    assert m6.train_targets(lab, "binary").tolist() == [0, 1, 1, 1, 0, 1]
    assert m6.train_targets(lab, "multiclass").tolist() == lab.tolist()
    assert m6.model_classes("binary", CLASSES) == ["cover", "stego"]
    assert m6.model_classes("multiclass", CLASSES) == CLASSES


def test_class_weights():
    counts = {"cover": 100, "juniward": 100, "nsf5": 100, "uerd": 100}
    assert m6.class_weights("multiclass", CLASSES, counts) == [3.0, 1.0, 1.0, 1.0]
    assert m6.class_weights("binary", CLASSES, counts) == [3.0, 1.0]
    assert m6.class_weights("binary", CLASSES, {"cover": 50, "juniward": 100}) == [2.0, 1.0]
    assert m6.class_weights("binary", CLASSES, None) == [3.0, 1.0]
    # the weighted loss gives cover and stego the same total weight on a 1:3 batch
    w = torch.tensor(m6.class_weights("binary", CLASSES, counts))
    y = m6.train_targets(torch.tensor([0, 1, 2, 3]), "binary")
    assert float(w[y][y == 0].sum()) == float(w[y][y == 1].sum())


def test_binary_metrics_per_method():
    from fdtlib.metrics import detection_metrics

    lab = np.array([0, 1, 2, 3] * 4)
    p = np.where(lab == 0, 0.1, np.where(lab == 1, 0.9, 0.5)) + np.arange(16) * 1e-3
    m = detection_metrics(p, lab, CLASSES)
    assert m["auc"] == 1.0 and m["auc_juniward"] == 1.0 and m["auc_uerd"] == 1.0
    assert {"auc_juniward", "auc_nsf5", "auc_uerd"} <= set(m)


# ------------------------------------------------------------------ drop path
def drop_probs(model):
    from timm.layers import DropPath

    return [m.drop_prob for m in model.modules() if isinstance(m, DropPath)]


def test_drop_path_wiring():
    base = ["--data", "x", "--run-dir", "y", "--no-pretrained"]
    args = m6.parse_args(base + ["--drop-path", "0.1"])
    assert args.drop_path == 0.1
    probs = drop_probs(m6.build_model(args, 2))
    assert probs and max(probs) == pytest.approx(0.1, abs=0.02) and min(probs) >= 0
    off = m6.parse_args(base)
    assert off.drop_path == 0.0 and off.task == "multiclass" and off.early_stop_patience == 0
    assert all(p == 0 for p in drop_probs(m6.build_model(off, 4)))
    # stochastic in train mode, identity in eval mode
    m = m6.build_model(m6.parse_args(base + ["--drop-path", "0.5"]), 2)
    x = torch.randn(4, 1, 32, 32)
    m.eval()
    with torch.no_grad():
        assert torch.equal(m(x), m(x))


def test_old_checkpoint_args_without_drop_path():
    import argparse

    a = argparse.Namespace(model="efficientnet_b0", pretrained=False, dropout=0.2, stem_stride=2)
    assert all(p == 0 for p in drop_probs(m6.build_model(a, 4)))


# ------------------------------------------------------------------ end to end
@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    root = tmp_path_factory.mktemp("ds")
    return make_dataset(root, {"train": [24, 16], "val": [24], "test": [20]})


COMMON = ["--no-pretrained", "--device", "cpu", "--amp", "none", "--log-every", "1",
          "--no-verify-shards", "--batch-size", "8"]


def log_records(run: Path) -> list[dict]:
    return [json.loads(x) for x in (run / "train_log.jsonl").read_text().splitlines()]


def test_binary_early_stop_end_to_end_with_resume(ds, tmp_path):
    run = tmp_path / "run"
    # min-delta 1.0: no epoch after the first can improve, so patience 1 stops after epoch 2.
    es = ["--task", "binary", "--drop-path", "0.1", "--early-stop-patience", "1",
          "--early-stop-min-delta", "1.0"]
    a = ["--data", str(ds), "--run-dir", str(run)] + COMMON + es
    # first run: 1 epoch only (normal finish, sets the early-stop reference)
    r = trainer(a + ["--epochs", "1", "--no-export"], 1, tmp_path)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    m = json.loads((run / "metrics.json").read_text())
    assert m["early_stop"]["stopped"] is False and m["early_stop"]["epochs_run"] == 1
    c = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
    assert c["state"]["es_bad_epochs"] == 0 and c["state"]["es_best"] is not None
    # resume with more epochs: the reference survived, so epoch index 1 already stops
    r = trainer(a + ["--epochs", "6"], 1, tmp_path)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    assert "early stop after epoch 1" in r.stdout
    m = json.loads((run / "metrics.json").read_text())
    assert m["early_stop"]["stopped"] is True and m["early_stop"]["epoch"] == 1
    assert m["early_stop"]["epochs_planned"] == 6
    assert [h["epoch"] for h in m["history"]] == [0, 1]
    assert m["task"] == "binary" and m["model_classes"] == ["cover", "stego"]
    s = m["settings"]
    assert s["task"] == "binary" and s["drop_path"] == 0.1 and s["early_stop_patience"] == 1
    assert s["class_weights"] == [3.0, 1.0]
    assert {"weight_decay", "dropout", "lr", "lr_effective", "warmup_epochs",
            "warmup_steps"} <= set(s)
    assert {"auc", "auc_juniward", "auc_nsf5", "auc_uerd"} <= set(m["test"])
    done = json.loads((run / "DONE.json").read_text())
    assert done["early_stop"]["stopped"] is True and done["early_stop"]["epoch"] == 1
    card = json.loads((run / "model_card.json").read_text())
    assert card["classes"] == ["cover", "stego"] and card["outputs"]["probs"] == ["N", 2]
    assert card["task"] == "binary" and card["training"]["drop_path"] == 0.1
    assert card["early_stop"]["stopped"] is True
    assert (run / "model.onnx").exists()
    best = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    assert best["classes"] == ["cover", "stego"] and best["dataset_classes"] == CLASSES
    assert not math.isnan(m["test"]["auc"])
    # a resume after the decision does not train further
    r = trainer(a + ["--epochs", "6", "--no-export"], 1, tmp_path)
    assert r.returncode == 0 and "early stop already decided" in r.stdout
    assert [h["epoch"] for h in json.loads((run / "metrics.json").read_text())["history"]] == [0, 1]
    # the checkpoint refuses a different task
    r = trainer(["--data", str(ds), "--run-dir", str(run), "--epochs", "6"] + COMMON, 1, tmp_path)
    assert r.returncode != 0 and "--task binary" in (r.stdout + r.stderr)


def test_early_stop_ddp_two_processes(ds, tmp_path):
    run = tmp_path / "ddp"
    r = trainer(["--data", str(ds), "--run-dir", str(run), "--cache-dir", str(tmp_path / "c"),
                 "--epochs", "5", "--task", "binary", "--drop-path", "0.1",
                 "--early-stop-patience", "1", "--early-stop-min-delta", "1.0", "--no-export"]
                + COMMON[:-1] + ["4"], 2, tmp_path)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    assert r.stdout.count("early stop after epoch 1") == 1  # rank 0 reports
    m = json.loads((run / "metrics.json").read_text())
    assert m["early_stop"]["stopped"] and m["early_stop"]["epoch"] == 1
    assert m["args"]["world_size"] == 2 and m["model_classes"] == ["cover", "stego"]
    n_train = sh.load_index(ds)["splits"]["train"]
    steps = [x for x in log_records(run) if "step" in x]
    assert len(steps) == 2 * (n_train // 8)  # two epochs at global batch 8, then stopped


def test_defaults_unchanged_multiclass(ds, tmp_path):
    run = tmp_path / "mc"
    r = trainer(["--data", str(ds), "--run-dir", str(run), "--epochs", "2", "--no-export"]
                + COMMON, 1, tmp_path)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    m = json.loads((run / "metrics.json").read_text())
    assert m["task"] == "multiclass" and m["model_classes"] == CLASSES
    assert m["early_stop"] == {"enabled": False, "stopped": False, "epochs_run": 2}
    assert m["settings"]["class_weights"] == [3.0, 1.0, 1.0, 1.0]
    assert m["settings"]["drop_path"] == 0.0
