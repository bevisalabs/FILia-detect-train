"""The matrix: component mapping, unique detections, false-alarm rates, extra engines, and the
FILia runner (against a stand-in script that speaks `filia dev features --no-config --set …`)."""

from __future__ import annotations

import json
import os
import stat
import sys

import pytest

from eval import matrix as M
from eval.components import OPTIONAL_COMPONENTS, Mapper
from features.filia_features import config_args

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
    assert m.component("FM-104") == "sandbox" and m.category("FM-104") == "sandbox/sandbox"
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
for old in ("--jsonl", "--open-archives", "--time-limit", "--rules", "--models"):
    if old in args:
        sys.exit("unexpected argument " + old)
if "--no-config" not in args:
    sys.exit("--no-config missing")
if args[:2] == ["rules", "list"]:
    print("Rulesets: test")
    print("HIGH   FM-001  Disguised")
    print("MEDIUM FM-090  Tables")
    sys.exit(0)
if args[:2] != ["dev", "features"]:
    sys.exit("expected `dev features` (the old `features` goes in FILia 0.3.0), got " + " ".join(args[:2]))
out = args[args.index("-o") + 1]
files = args[args.index("--") + 1:]
with open(out, "w") as f:
    for p in files:
        if p.endswith("crash"):
            sys.exit(101)
        data = open(p, "rb").read()
        rules = ["FM-001"] if b"bad" in data else []
        if b"zip" in data:
            f.write(json.dumps({{"path": p, "inside": ["m.jpg"], "rules": ["FM-090"], "severity": "medium",
                                "labels": {{}}}}) + "\n")
        f.write(json.dumps({{"path": p, "inside": [], "rules": rules, "severity": "high" if rules else None,
                            "labels": {{"detected": "jpeg"}}}}) + "\n")
'''


def test_run_filia_with_stand_in(tmp_path):
    exe = tmp_path / "fake-filia"
    exe.write_text(FAKE.format(py=sys.executable))
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    cfg = config_args(time_limit=10)
    assert M.rule_severities(str(exe), cfg) == {"FM-001": ("high", "Disguised"), "FM-090": ("medium", "Tables")}
    files = []
    for i, content in enumerate([b"bad", b"ok", b"zip", b"ok"]):
        p = tmp_path / f"f{i}"
        p.write_bytes(content)
        files.append(str(p))
    crash = tmp_path / "x-crash"
    crash.write_bytes(b"ok")
    files.append(str(crash))
    cache = tmp_path / "cache.jsonl"
    res = M.run_filia(str(exe), files, cache, jobs=2, batch=2, extra=cfg, time_limit=10)
    assert res[files[0]]["rules"] == ["FM-001"] and res[files[0]]["severity"] == "high"
    assert res[files[2]]["inside_rules"] == ["FM-090"] and res[files[2]]["severity"] == "medium"
    assert res[files[1]]["severity"] is None
    sev = M.rule_severities(str(exe), cfg)
    assert M.severity_mismatches(res, sev) == 0
    res[files[1]]["severity"] = "low"
    assert M.severity_mismatches(res, sev) == 1
    res[files[1]]["severity"] = None
    assert res[str(crash)]["error"] and not res[files[1]]["error"]
    # resumable: a second run reads the cache and runs nothing
    os.remove(exe)
    again = M.run_filia(str(exe), files, cache, jobs=2, batch=2, extra=cfg, time_limit=10)
    assert again.keys() == res.keys()


def test_config_args():
    a = config_args(time_limit=120, rules=["/x/detect", 'we"ird'], models="/b.tar", models_manifest="/m.toml",
                    sets=["inspect.scope=\"all\""])
    assert a[0] == "--no-config"
    sets = [a[i + 1] for i, x in enumerate(a) if x == "--set"]
    assert sets == ["inspect.open_archives=true", "inspect.time_limit=120",
                    'inspect.rules=["/x/detect", "we\\"ird"]', 'inspect.models="/b.tar"',
                    'inspect.models_manifest="/m.toml"', 'inspect.scope="all"']
    assert "inspect.open_archives=false" in config_args(open_archives=False)
    assert not any("models_manifest" in x for x in config_args(models_manifest="/m.toml"))


def test_optional_stego_engine(tmp_path):
    idx = [{"path": "a.jpg", "sha256": "1", "label": 1, "family": "stego", "group": "g", "source": "s",
            "license": "x"},
           {"path": "b.jpg", "sha256": "2", "label": 0, "family": "clean", "group": "g", "source": "s",
            "license": "x"}]
    eng = tmp_path / "stego.jsonl"
    eng.write_text(json.dumps({"path": "a.jpg", "rule": "stego:juniward", "severity": "medium"}) + "\n")
    by_path = {r["path"]: r for r in idx}
    by_sha = {r["sha256"]: [r] for r in idx}
    engines = {"stego": M.read_engine("stego", eng, by_path, by_sha)}
    res = {str(tmp_path / r["path"]): _res(str(tmp_path / r["path"])) for r in idx}
    m, _ = M.build_matrix(idx, res, SEV, Mapper(), "medium", tmp_path, engines)
    assert m["components"]["stego"]["stage"] == "4-model (optional)"
    assert m["components"]["stego"]["unique_detections"] == 1
    assert "stego" in OPTIONAL_COMPONENTS
