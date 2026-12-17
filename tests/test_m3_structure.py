"""M3 training and evaluation on synthetic rows: no data, no FILia needed."""

from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("lightgbm")

from train import m3_structure as m3  # noqa: E402


def test_demo_end_to_end(tmp_path):
    out = tmp_path / "run"
    assert m3.main(["--demo", "--demo-clean", "600", "--trees", "20", "--folds", "3",
                    "--threads", "1", "--out", str(out)]) == 0
    rep = json.loads((out / "m3_report.json").read_text())
    assert rep["data"]["clean"] == 600
    assert set(rep["families"]) == {"script-append", "zip-append", "blob-append", "nested-script"}
    # 600 clean files can't measure 1e-4 or 1e-3: said so, no recall given
    assert any("10000" in w for w in rep["warnings"])
    for fam in rep["families"].values():
        for key in ("fpr_0.0001", "fpr_0.001"):
            assert fam[key]["model_recall"] is None
            assert fam[key]["clean"] == 600 and not fam[key]["enough_clean"]
            assert 0 <= fam[key]["model_recall_at_zero_fp"] <= 1
    # the rules baseline comes from the rows' severities (medium or above)
    assert rep["families"]["script-append"]["rules_recall"] == 1.0
    assert rep["families"]["blob-append"]["rules_recall"] == 0.0
    assert (out / "m3_lightgbm.txt").exists()
    cols = json.loads((out / "m3_columns.json").read_text())
    assert cols["feature_schema"] == "demo" and "rules.severity" not in cols["columns"]


def test_group_folds_keep_groups_together_and_are_stable():
    groups = [f"g{i % 13}" for i in range(500)]
    f1 = m3.group_folds(groups, 5)
    f2 = m3.group_folds(list(reversed(groups)), 5)[::-1]
    assert (f1 == f2).all(), "independent of row order"
    for g in set(groups):
        assert len({f1[i] for i, x in enumerate(groups) if x == g}) == 1
    sizes = np.bincount(f1)
    assert len(sizes) == 5 and sizes.min() > 0
    assert m3.group_folds(["a", "a", "b"], 5).max() == 1, "no more folds than groups"


def test_at_fpr_threshold_uplift_and_combined():
    rng = np.random.default_rng(0)
    neg = rng.random(10_000)
    pos = np.r_[np.full(50, 2.0), np.full(50, 0.5)]  # half above every clean score
    rules_pos = np.r_[np.zeros(50, bool), np.ones(50, bool)]
    rules_neg = np.zeros(10_000, bool)
    r = m3.at_fpr(pos, neg, rules_pos, rules_neg, 1e-4)
    assert r["enough_clean"] and r["clean"] == 10_000
    assert r["model_recall"] == 0.5 and r["rules_recall"] == 0.5 and r["uplift"] == 0.0
    assert r["only_model"] == 50 and r["only_rules"] == 50
    assert r["rules_or_model_recall"] == 1.0
    # at most 1 of 10,000 clean files above the threshold
    assert (neg > r["threshold"]).sum() <= 1
    # rules that already use up the budget leave no room for the model
    rules_neg[:5] = True
    r = m3.at_fpr(pos, neg, rules_pos, rules_neg, 1e-4)
    assert r["rules_or_model_recall"] is None and "exceed" in r["note"]


def test_too_few_clean_files_give_no_recall():
    r = m3.at_fpr(np.ones(10), np.zeros(999), np.zeros(10, bool), np.zeros(999, bool), 1e-3)
    assert r["model_recall"] is None and r["model_recall_at_zero_fp"] == 1.0
    assert "1000" in r["note"]


def test_mixed_feature_schemas_are_refused():
    rows = m3.demo_rows(40, 1)
    rows[0]["feature_schema"] = "other"
    with pytest.raises(SystemExit):
        m3.check_rows(rows)


def test_signal_columns_missing_in_some_rows_are_filled():
    rows = m3.demo_rows(40, 1)[:6]
    for r in rows:
        r["feature_schema"] = "a"
    rows[0]["features"]["signal.trailing:padding"] = 1.0
    rows[0]["feature_schema"] = "b"
    meta = m3.check_rows(rows)
    assert meta["filled_signal_columns"] == ["signal.trailing:padding"]
    assert all(r["features"]["signal.trailing:padding"] == (1.0 if i == 0 else 0.0) for i, r in enumerate(rows))
    rows[1]["features"]["size.other"] = 1.0
    rows[1]["feature_schema"] = "c"
    with pytest.raises(SystemExit):
        m3.check_rows(rows)
