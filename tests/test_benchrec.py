"""fdtlib/benchrec.py: the benchmark records the launchers' gate checks (aws/bench_check.py)."""

from __future__ import annotations

import json

import pytest

from fdtlib import benchrec

BENCH = {"cpus": 64, "covers": 12000, "results": [
    {"variant": "baseline-w1", "workers": 64, "rc": 0, "covers": 12000, "covers_per_s": 36.9,
     "busy_pct": 99.1, "cpu_pct": {"user": 8.8, "system": 90.3, "idle": 0.9}},
    {"variant": "malloc", "workers": 40, "rc": 0, "covers": 12000, "covers_per_s": 330.3,
     "busy_pct": 62.0, "cpu_pct": {"user": 61.0, "system": 1.0, "idle": 38.0}},
]}


def test_prep_record_judges_the_real_runs_variant():
    r = benchrec.prep_record(BENCH, "c7a.16xlarge", "abc")
    assert r["verdict"] == "ok" and r["throughput"]["covers_per_s"] == 330.3
    assert r["busy_of_used_cpus_pct"] == 99.2  # 62 % of 64 CPUs = 99 % of the 40 used
    assert r["others"]["baseline-w1"] == 36.9
    bad = benchrec.prep_record(BENCH, "c7a.16xlarge", "abc", variant="baseline-w1")
    assert bad["verdict"] == "investigate" and "system time 90.3%" in bad["reasons"][0]
    with pytest.raises(ValueError):
        benchrec.prep_record({"cpus": 4, "results": []}, "t", "c")


def test_train_record(tmp_path):
    lines = [json.dumps({"step": s, "img_per_s": v, "data_wait": 0.01})
             for s, v in ((100, 200.0), (200, 700.0), (300, 710.0), (400, 705.0))]
    r = benchrec.train_record(["junk", *lines, '{"val": {"auc": 0.5}}'], [95.0, 97.0],
                              {"user": 20.0, "system": 3.0}, "g5.xlarge", "abc", "--epochs 1")
    assert r["verdict"] == "ok" and r["throughput"] == {"img_per_s": 707.5, "steps": 400}
    assert r["gpu_util_pct"] == 96.0
    starved = benchrec.train_record(lines, [40.0], {"system": 2.0}, "g5.xlarge", "abc", "")
    assert starved["verdict"] == "investigate" and "busy 40%" in starved["reasons"][0]
    assert benchrec.train_record(lines, [], {}, "g5.xlarge", "abc", "")["verdict"] == "investigate"


def test_cli_prep(tmp_path):
    (tmp_path / "b.json").write_text(json.dumps(BENCH))
    assert benchrec.main(["prep", "--bench", str(tmp_path / "b.json"), "--type", "c7a.16xlarge",
                          "--commit", "abc", "--out", str(tmp_path / "r.json")]) == 0
    rec = json.loads((tmp_path / "r.json").read_text())
    assert (rec["role"], rec["instance_type"], rec["commit"]) == ("prep", "c7a.16xlarge", "abc")
