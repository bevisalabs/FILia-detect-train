"""The wrapper over `filia features --jsonl`. The end-to-end test needs a FILia build with
schema 2 (set FILIA=/path/to/filia); it is skipped without one."""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import zipfile

import pytest

from features import filia_features as ff


def line(path, inside=(), rules=(), severity=None, **values):
    return {"path": path, "inside": list(inside), "rules": list(rules), "severity": severity,
            "schema": ff.SCHEMA, "labels": {"ext": "zip"}, "values": values}


def test_member_lines_count_for_the_rules_baseline_only():
    lines = [line("/a.zip", ["x.jpg"], ["FM-011"], "high", size=5.0),
             line("/a.zip", ["y.jpg"], ["FM-013"], "low", size=6.0),
             line("/a.zip", rules=["FM-060"], severity="low", size=100.0, **{"inner.files": 2.0}),
             line("/b.jpg", size=7.0)]
    g = ff.group_lines(lines)
    rec = ff.file_record(g["/a.zip"]["top"], g["/a.zip"]["members"], "9.9.9")
    assert rec["features"] == {"size": 100.0, "inner.files": 2.0}, "the file's own line only"
    assert rec["severity"] == "high" and rec["rules"] == ["FM-011", "FM-013", "FM-060"]
    assert rec["member_lines"] == 2 and rec["filia_version"] == "9.9.9"
    assert rec["feature_schema"] == ff.schema_hash(["inner.files", "size"])
    b = ff.file_record(g["/b.jpg"]["top"], [], "9.9.9")
    assert b["severity"] is None and b["feature_schema"] != rec["feature_schema"]


def test_old_schema_is_refused():
    bad = line("/a")
    bad["schema"] = 1
    with pytest.raises(RuntimeError, match="schema"):
        ff.file_record(bad, [], "x")


def test_index_paths_must_stay_inside(tmp_path):
    idx = tmp_path / "index.jsonl"
    idx.write_text(json.dumps({"path": "../x", "label": 0, "family": "clean", "group": "g"}) + "\n")
    with pytest.raises(ValueError, match="inside"):
        ff.read_index(idx)
    idx.write_text(json.dumps({"path": "x", "label": 2, "family": "clean", "group": "g"}) + "\n")
    with pytest.raises(ValueError, match="label"):
        ff.read_index(idx)


def filia_or_skip() -> str:
    exe = os.environ.get("FILIA") or shutil.which("filia")
    if not exe:
        pytest.skip("no FILia build (set FILIA)")
    try:
        ff.find_filia(exe)
    except ff.FiliaFeaturesUnavailable as e:
        pytest.skip(str(e))
    return exe


def test_end_to_end_with_filia(tmp_path):
    exe = filia_or_skip()
    jpg = b"\xFF\xD8\xFF\xE0\0\x10JFIF\0\x01\x01\0\0\x01\0\x01\0\0\xFF\xD9"
    files = {"clean/a.jpg": jpg, "bad/b.jpg": jpg + b"<?php echo 1; ?>"}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("p/b.jpg", files["bad/b.jpg"])
    files["bad/c.zip"] = buf.getvalue()
    rows = []
    for rel, data in files.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes(data)
        rows.append({"path": rel, "sha256": hashlib.sha256(data).hexdigest(),
                     "label": int(rel.startswith("bad")), "family": rel.split("/")[0],
                     "group": rel, "source": "test", "license": "CC0-1.0"})
    idx = tmp_path / "index.jsonl"
    idx.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = {r["path"]: r for r in ff.extract_index(idx, filia=exe, jobs=2, batch=2)}
    assert set(out) == set(files)
    assert out["clean/a.jpg"]["severity"] is None
    assert out["bad/b.jpg"]["severity"] in ("medium", "high")
    z = out["bad/c.zip"]
    assert z["member_lines"] == 1 and z["severity"] in ("medium", "high")
    assert z["features"]["inner.files"] == 1.0 and z["features"]["bytes.php.open"] == 1.0
    assert len({r["feature_schema"] for r in out.values()}) == 1
    assert z["id"] == rows[2]["sha256"]
