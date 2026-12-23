"""Every onnxruntime import goes through fdtlib.ort.load(), which turns telemetry off."""

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_no_direct_onnxruntime_imports():
    bad = []
    for p in ROOT.rglob("*.py"):
        if ".venv" in p.parts or p.name in ("ort.py", "test_ort_telemetry.py") or ".claude" in p.parts:
            continue
        for node in ast.walk(ast.parse(p.read_text(), str(p))):
            if isinstance(node, ast.Import) and any(
                a.name.split(".")[0] == "onnxruntime" for a in node.names
            ):
                bad.append(f"{p.relative_to(ROOT)}:{node.lineno}")
    assert not bad, f"import onnxruntime via fdtlib.ort.load(): {bad}"


def test_load_switches_telemetry_off(monkeypatch):
    pytest.importorskip("onnxruntime")
    import onnxruntime

    called = []
    monkeypatch.setattr(
        onnxruntime, "disable_telemetry_events", lambda: called.append(1), raising=False
    )
    from fdtlib.ort import load

    assert load() is onnxruntime
    assert called == [1]
