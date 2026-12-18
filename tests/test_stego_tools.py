"""eval/stego_tools.py (real-tool evaluation stego) and prep.shards --allow-incomplete.

The container round trip runs only when the image is built (docker build -t fdt-stego-gen:1
tools/stego-gen); everything else needs only the prep group (jpeglib).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess

import numpy as np
import pytest

from eval import stego_tools as st
from fdtlib import jsonl

jpeglib = pytest.importorskip("jpeglib")


def _args(**kw):
    a = argparse.Namespace(seed=1, ratios=[0.05, 0.1], verify_fraction=0.5)
    a.__dict__.update(kw)
    return a


def _jpeg(path, y, qt=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    qt = np.full((1, 8, 8), 4, np.uint16) if qt is None else qt
    jpeglib.from_dct(Y=y.astype(np.int16), qt=qt).write_dct(str(path))


def _coeffs(rng, bh, bw):
    y = rng.integers(-6, 7, (bh, bw, 8, 8)).astype(np.int16)
    y[..., 4:, :] = 0  # some zeros, like a real image
    return y


def test_plan_is_reproducible_and_seeded():
    c = {"cover_id": "fam-x-0", "nzac": 8000}
    a = st.plan_cover(c, list(st.TOOLS), _args())
    b = st.plan_cover(c, list(st.TOOLS), _args())
    assert [(p["payload"], p["passphrase"], p["ratio"]) for p in a] == \
        [(p["payload"], p["passphrase"], p["ratio"]) for p in b]
    other = st.plan_cover(c, list(st.TOOLS), _args(seed=2))
    assert [p["payload"] for p in a] != [p["payload"] for p in other]
    for p in a:
        assert len(p["payload"]) == int(p["ratio"] * 8000 / 8)
        assert bool(p["passphrase"]) == st.TOOLS[p["tool"]].passphrase


def test_dct_stats_counts_nonzero_ac(tmp_path):
    y = np.zeros((2, 2, 8, 8), np.int16)
    y[..., 0, 0] = 5  # DC does not count
    y[0, 0, 1, 2] = 1
    y[1, 1, 7, 7] = -3
    _jpeg(tmp_path / "a.jpg", y)
    assert st.dct_stats(tmp_path / "a.jpg") == (2, 1)


def _work(tmp_path):
    """Two covers: A has stego for one of two methods, B for both."""
    rng = np.random.default_rng(0)
    w = tmp_path / "work"
    covers, stego = [], []
    for cid, methods in (("a", ["m1"]), ("b", ["m1", "m2"])):
        _jpeg(w / "covers/test" / f"{cid}.jpg", _coeffs(rng, 2, 2))
        covers.append({"cover_id": cid, "path": f"covers/test/{cid}.jpg", "split": "test",
                       "qf": 75, "tile": 16, "licence": "OWN", "family": "synthetic"})
        for m in methods:
            _jpeg(w / "stego" / m / f"{cid}.jpg", _coeffs(rng, 2, 2))
            stego.append({"cover_id": cid, "method": m, "path": f"stego/{m}/{cid}.jpg",
                          "payload": 0.1})
    jsonl.write(w / "covers.jsonl", covers)
    jsonl.write(w / "stego.jsonl", stego)
    return w


def test_shards_allow_incomplete(tmp_path):
    from prep import shards

    w = _work(tmp_path)
    assert shards.main(["--work", str(w), "--out", str(tmp_path / "strict"), "--workers", "1"]) == 0
    strict = json.loads((tmp_path / "strict/dataset.json").read_text())
    assert strict["splits"] == {"test": 3}  # only b (cover + 2 stego)
    assert shards.main(["--work", str(w), "--out", str(tmp_path / "all"), "--workers", "1",
                        "--allow-incomplete"]) == 0
    full = json.loads((tmp_path / "all/dataset.json").read_text())
    assert full["splits"] == {"test": 5}
    assert full["classes"] == ["cover", "m1", "m2"]


def test_crops_are_lossless_and_drop_unchanged(tmp_path):
    rng = np.random.default_rng(1)
    out = tmp_path / "out"
    cov = _coeffs(rng, 6, 7)
    _jpeg(out / "covers/test/c.jpg", cov)
    changed = cov.copy()
    changed[:, :, 1, 1] += 1  # changes everywhere: inside any window
    _jpeg(out / "stego/steghide/test/c.jpg", changed)
    _jpeg(out / "stego/jsteg/test/c.jpg", cov)  # identical: nothing to find in the crop
    _jpeg(out / "covers/test/c~jsteg.jpg", cov)
    row = {"cover_id": "c", "path": "covers/test/c.jpg", "split": "test", "qf": 0, "tile": 0,
           "kind": "full", "licence": "OWN", "family": "synthetic"}
    covers = [row, {**row, "cover_id": "c~jsteg", "path": "covers/test/c~jsteg.jpg",
                    "matched_tool": "jsteg"}]
    stego = [{"cover_id": "c", "original_cover_id": "c", "method": "steghide", "split": "test",
              "path": "stego/steghide/test/c.jpg", "kind": "full", "payload": 0.1},
             {"cover_id": "c~jsteg", "original_cover_id": "c", "method": "jsteg", "split": "test",
              "path": "stego/jsteg/test/c.jpg", "kind": "full", "payload": 0.1}]
    res = st.make_crops(out, covers, stego, 32, seed=1)
    assert res == {"covers": 1, "stego": 1, "dropped": {"no_change_in_crop:jsteg": 1}}
    (s,) = jsonl.read(out / "crops/stego.jsonl")
    assert s["changed_coefficients"] == 16  # 4x4 blocks, one change each
    by, bx = s["crop_at"]
    got = jpeglib.read_dct(str(out / "crops" / s["path"])).Y
    assert np.array_equal(got, changed[by : by + 4, bx : bx + 4])


def _have_image() -> bool:
    if not shutil.which("docker"):
        return False
    r = subprocess.run(["docker", "image", "inspect", st.IMAGE], capture_output=True)
    return r.returncode == 0


@pytest.mark.skipif(not _have_image(), reason=f"container image {st.IMAGE} not built")
def test_round_trip_in_container(tmp_path):
    """Every tool embeds and extracts on one colour and one greyscale cover."""
    raw = tmp_path / "raw"
    rng = np.random.default_rng(3)
    rows = []
    for name, chans in (("grey", 1), ("colour", 3)):
        img = (rng.normal(128, 40, (320, 384, chans))).clip(0, 255).astype(np.uint8)
        p = raw / "synthetic" / f"{name}.jpg"
        p.parent.mkdir(parents=True, exist_ok=True)
        jpeglib.from_spatial(img).write_spatial(str(p), qt=85)
        rows.append({"id": name, "path": f"synthetic/{name}.jpg", "sha256": "0" * 64,
                     "family": "synthetic", "licence": "OWN", "label": "clean"})
    jsonl.write(raw / "raw_index.jsonl", rows)
    out = tmp_path / "out"
    rc = st.main(["--images", str(raw), "--splits", "train,val,test", "--out", str(out),
                  "--ratios", "0.02", "--crop", "128", "--jobs", "2", "--batch", "1"])
    assert rc == 0
    summary = json.loads((out / "summary.json").read_text())["tools_summary"]
    for tool, s in summary.items():
        want = 1 if st.TOOLS[tool].colour_only else 2
        assert s["ok"] == want and s["verified"] == want, (tool, s)
    assert not any((out / ".staging").glob("*"))
