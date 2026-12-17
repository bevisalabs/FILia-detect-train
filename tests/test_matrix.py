"""The matrix: component mapping, unique detections, false-alarm rates, extra engines, and the
FILia runner (against a stand-in script that speaks `filia features --jsonl`)."""

from __future__ import annotations

import json
import os
import stat
import sys

import pytest

from eval import matrix as M
from eval.components import Mapper

SEV = {"FM-001": ("high", ""), "FM-013": ("low", ""), "FM-012": ("medium", ""), "FM-060": ("low", ""),
       "FM-063": ("high", ""), "FM-070": ("high", ""), "FM-090": ("medium", ""), "FN-001": ("high", ""),
       "FM-080": ("medium", "")}


def test_mapper():
    m = Mapper()
    assert m.component("FM-001") == "identify"
    assert m.component("FM-012") == "structure"
    assert m.component("FM-090") == "bitstream"
    assert m.component("FM-063") == "containers"
    assert m.component("FM-070") == "pdf"
    assert m.component("FM-042") == "text-rules"
    assert m.component("FN-110") == "names"
    assert m.component("FM-080") == "yara"
    assert m.component("ML-001") == "tree-model"
    assert m.category("FN-075") == "names/platform"
    assert m.category("XX-1") == "other/XX"


def _index():
    rows = []
    for i in range(4):
        rows.append({"path": f"bad/b{i}", "sha256": f"{i:064d}", "label": 1, "family": "fa" if i < 2 else "fb",
                     "group": "g", "source": "gen", "license": "MIT"})
    for i in range(10):
        rows.append({"path": f"clean/c{i}", "sha256": f"{100 + i:064d}", "label": 0, "family": "clean",
                     "group": "g", "source": "cam" if i < 5 else "oi", "license": "CC0-1.0"})
    return rows


def _res(path, rules=(), inside=(), error=None):
    return {"path": path, "rules": list(rules), "inside_rules": list(inside), "labels": {"detected": "jpeg"},
            "error": error}


def test_build_matrix(tmp_path):
    idx = _index()
    root = tmp_path
    res = {
        str(root / "bad/b0"): _res(str(root / "bad/b0"), ["FM-001", "FM-090"]),
        str(root / "bad/b1"): _res(str(root / "bad/b1"), ["FM-090"]),
        str(root / "bad/b2"): _res(str(root / "bad/b2"), ["FM-060"], inside=["FM-063"]),
        str(root / "bad/b3"): _res(str(root / "bad/b3"), ["FM-013"]),  # low only: not a detection
        str(root / "clean/c0"): _res(str(root / "clean/c0"), ["FM-090"]),
        str(root / "clean/c6"): _res(str(root / "clean/c6"), [], error="crash"),
    }
    for i in range(10):
        res.setdefault(str(root / f"clean/c{i}"), _res(str(root / f"clean/c{i}")))
    m, per_file = M.build_matrix(idx, res, SEV, Mapper(), "medium", root)
    c = m["components"]
    assert c["bitstream"]["detections"] == 2 and c["bitstream"]["unique_detections"] == 1
    assert c["identify"]["unique_detections"] == 0
    assert c["containers"]["detections"] == 1 and c["containers"]["unique_detections"] == 1
    assert c["bitstream"]["false_alarms"] == 1
    assert c["bitstream"]["false_alarms_per_100k"] == pytest.approx(10_000)
    assert c["bitstream"]["false_alarms_per_source"]["cam"]["per_100k"] == pytest.approx(20_000)
    assert c["bitstream"]["recall_per_family"] == {"fa": 1.0, "fb": 0.0}
    assert m["all_filia"]["detections"] == 3
    assert m["missed_by_all"] == {"fb": 1}
    assert m["filia"]["not_inspected"] == 1
    assert "structure" not in c or c["structure"]["detections"] == 0  # FM-013 is low
    assert m["rules"]["FM-013"]["bad_any_severity"] == 1
    md = M.to_markdown(m, "t", {})
    assert "| bitstream |" in md and "all FILia" in md


def test_engine_results_enter_the_matrix(tmp_path):
    idx = _index()
    eng = tmp_path / "clam.jsonl"
    eng.write_text("\n".join(json.dumps(x) for x in [
        {"path": "bad/b3", "rule": "Test.Sig", "severity": "high"},
        {"sha256": f"{101:064d}", "rule": "Test.FP"},
        {"path": "clean/c2", "inspected": True},
        {"path": "clean/c3", "inspected": False, "why": "timeout"},
    ]) + "\n")
    by_path = {r["path"]: r for r in idx}
    by_sha = {}
    for r in idx:
        by_sha.setdefault(r["sha256"], []).append(r)
    engines = {"clamav": M.read_engine("clamav", eng, by_path, by_sha)}
    res = {str(tmp_path / r["path"]): _res(str(tmp_path / r["path"])) for r in idx}
    m, _ = M.build_matrix(idx, res, SEV, Mapper(), "medium", tmp_path, engines)
    c = m["components"]["clamav"]
    assert c["detections"] == 1 and c["unique_detections"] == 1 and c["false_alarms"] == 1
    assert c["stage"] == "extra engine"
    assert m["engines"]["clamav"]["not_inspected"] == 1
    assert m["all_engines"]["detections"] == 1 and m["all_filia"]["detections"] == 0


FAKE = r'''#!{py}
import json, sys, os
args = sys.argv[1:]
if args and args[0] == "rules":
    print("Rulesets: test")
    print("HIGH   FM-001  Disguised")
    print("MEDIUM FM-090  Tables")
    sys.exit(0)
out = args[args.index("-o") + 1]
files = args[args.index("--") + 1:]
with open(out, "w") as f:
    for p in files:
        if p.endswith("crash"):
            sys.exit(101)
        data = open(p, "rb").read()
        rules = ["FM-001"] if b"bad" in data else []
        if b"zip" in data:
            f.write(json.dumps({{"path": p, "inside": ["m.jpg"], "rules": ["FM-090"], "labels": {{}}}}) + "\n")
        f.write(json.dumps({{"path": p, "inside": [], "rules": rules, "labels": {{"detected": "jpeg"}}}}) + "\n")
'''


def test_run_filia_with_stand_in(tmp_path):
    exe = tmp_path / "fake-filia"
    exe.write_text(FAKE.format(py=sys.executable))
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    assert M.rule_severities(str(exe), []) == {"FM-001": ("high", "Disguised"), "FM-090": ("medium", "Tables")}
    files = []
    for i, content in enumerate([b"bad", b"ok", b"zip", b"ok"]):
        p = tmp_path / f"f{i}"
        p.write_bytes(content)
        files.append(str(p))
    crash = tmp_path / "x-crash"
    crash.write_bytes(b"ok")
    files.append(str(crash))
    cache = tmp_path / "cache.jsonl"
    res = M.run_filia(str(exe), files, cache, jobs=2, batch=2, extra=[], time_limit=10)
    assert res[files[0]]["rules"] == ["FM-001"]
    assert res[files[2]]["inside_rules"] == ["FM-090"]
    assert res[str(crash)]["error"] and not res[files[1]]["error"]
    # resumable: a second run reads the cache and runs nothing
    os.remove(exe)
    again = M.run_filia(str(exe), files, cache, jobs=2, batch=2, extra=[], time_limit=10)
    assert again.keys() == res.keys()
