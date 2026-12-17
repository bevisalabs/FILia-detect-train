"""Converters of other engines' output into the matrix's --engine format."""

from __future__ import annotations

from pathlib import Path

from eval import engines as E


def test_clamscan(tmp_path):
    c = tmp_path.resolve()
    lines = [f"{c}/a/x.jpg: Win.Test.EICAR_HDB-1 FOUND\n", f"{c}/b.png: OK\n",
             f"{c}/c.zip: Can't open file ERROR\n", "/elsewhere/d.jpg: OK\n", "noise\n"]
    out = list(E.from_clamscan(lines, c))
    assert out == [{"path": "a/x.jpg", "rule": "Win.Test.EICAR_HDB-1", "severity": "high"},
                   {"path": "b.png", "inspected": True},
                   {"path": "c.zip", "inspected": False, "why": "Can't open file ERROR"}]


def test_filia_scan_sandbox_findings():
    c = Path("/corpus")
    result = {"files": [{"id": 0, "path": "/corpus/a.zip"}, {"id": 1, "path": "/corpus/b.pdf"}],
              "inspection": {"findings": [{"file": 0, "rule": "FM-101", "severity": "high"},
                                          {"file": 1, "rule": "FM-070", "severity": "high"}]}}
    out = list(E.from_filia_scan(result, c, all_opened=True))
    assert out[0] == {"path": "a.zip", "rule": "FM-101", "severity": "high", "component": "sandbox"}
    assert {"path": "b.pdf", "inspected": True} in out and len(out) == 3
