"""prep.covers options for dataset v2: several distinct tiles per photo, double compression,
wider quality range; prep.shards cover summary. Needs the prep group (jpeglib, pillow, conseal).
"""

from __future__ import annotations

import gzip
import json
from collections import defaultdict

import numpy as np
import pytest

from fdtlib import jsonl
from prep import covers as cv

jpeglib = pytest.importorskip("jpeglib")
pytest.importorskip("PIL")


def test_parse_qfs():
    assert cv.parse_qfs("75,90,95") == [75, 90, 95]
    assert cv.parse_qfs("60-63") == [60, 61, 62, 63]
    assert cv.parse_qfs("98, 60-61,60") == [60, 61, 98]
    for bad in ("", "0", "101", "90-80"):
        with pytest.raises(ValueError):
            cv.parse_qfs(bad)


@pytest.mark.parametrize("H,W", [(512, 512), (512, 683), (600, 900)])
def test_pick_crops_distinct_and_limited_overlap(H, W):
    for s in range(50):
        crops = cv.pick_crops(np.random.default_rng(s), H, W, 256, 4, 0.25)
        assert len(crops) == 4
        assert len(set(crops)) == 4
        for i, a in enumerate(crops):
            assert a[0] % 8 == 0 and a[1] % 8 == 0
            assert 0 <= a[0] <= H - 256 and 0 <= a[1] <= W - 256
            for b in crops[:i]:
                assert cv._overlap(a, b, 256) <= 0.25


def test_pick_crops_too_small_gives_fewer_but_distinct():
    assert cv.pick_crops(np.random.default_rng(0), 256, 256, 256, 4, 0.25) == [(0, 0)]
    crops = cv.pick_crops(np.random.default_rng(0), 256, 264, 256, 4, 0.25)
    assert sorted(crops) == [(0, 0), (0, 8)]


def test_pick_crops_single_tile_matches_v1_draws():
    a, b = np.random.default_rng(7), np.random.default_rng(7)
    (y, x), = cv.pick_crops(a, 600, 800, 256, 1, 0.25)
    assert (y, x) == (int(b.integers(0, (600 - 256) // 8 + 1)) * 8,
                      int(b.integers(0, (800 - 256) // 8 + 1)) * 8)


def test_double_compression_changes_cover(tmp_path):
    rng = np.random.default_rng(0)
    crop = np.clip(rng.normal(128, 40, (256, 256)), 0, 255).astype(np.uint8)
    cv.encode_cover(crop, tmp_path / "single.jpg", 90, None)
    cv.encode_cover(crop, tmp_path / "double.jpg", 90, 70)
    s, d = jpeglib.read_dct(str(tmp_path / "single.jpg")), jpeglib.read_dct(str(tmp_path / "double.jpg"))
    assert np.array_equal(s.qt[0], d.qt[0])  # final quality is the same
    assert not np.array_equal(s.Y, d.Y)       # but the coefficients carry the QF1 history


def _synth(raw, n=5):
    from prep import synth
    assert synth.main(["--raw", str(raw), "--n", str(n), "--size", "640"]) == 0


def _covers(raw, out, *extra):
    return cv.main(["--raw", str(raw), "--out", str(out), "--tile", "256", "--workers", "2",
                    "--tiles-per-image", "4", "--qfs", "60-98", "--double-share", "0.5",
                    *extra])


def test_covers_v2_tiles_splits_double_and_determinism(tmp_path):
    raw = tmp_path / "raw"
    _synth(raw)
    assert _covers(raw, tmp_path / "a") == 0
    rows = list(jsonl.read(tmp_path / "a" / "covers.jsonl"))
    assert len(rows) == 5 * 4

    by_src = defaultdict(list)
    for r in rows:
        by_src[r["source_sha256"]].append(r)
    for tiles in by_src.values():
        assert len(tiles) == 4
        assert len({t["split"] for t in tiles}) == 1                  # split per source photo
        assert len({tuple(t["crop"]) for t in tiles}) == 4            # distinct crops
        pix = [jpeglib.read_spatial(str(tmp_path / "a" / t["path"])).spatial for t in tiles]
        for i in range(4):
            for j in range(i):
                assert not np.array_equal(pix[i], pix[j])
                assert cv._overlap(tiles[i]["crop"], tiles[j]["crop"], 256) <= 0.25

    for r in rows:
        assert 60 <= r["qf"] <= 98
        assert r["double"] == (r["qf1"] is not None)
        if r["double"]:
            assert r["qf1"] != r["qf"] and 60 <= r["qf1"] <= 98
        # the file is really at the recorded final quality
        ref = jpeglib.from_spatial(np.zeros((8, 8, 1), np.uint8))
        ref.write_spatial(str(tmp_path / "ref.jpg"), qt=r["qf"])
        assert np.array_equal(jpeglib.read_dct(str(tmp_path / "a" / r["path"])).qt[0],
                              jpeglib.read_dct(str(tmp_path / "ref.jpg")).qt[0])
    n_double = sum(r["double"] for r in rows)
    assert 0 < n_double < len(rows)

    summary = json.loads((tmp_path / "a" / "covers_summary.json").read_text())
    assert summary["tiles"] == 20 and summary["double_share"] == 0.5 and summary["qfs"][0] == 60

    # determinism: same seed -> same rows and the same bytes; another seed -> different covers
    assert _covers(raw, tmp_path / "b") == 0
    assert (tmp_path / "a" / "covers.jsonl").read_bytes() == (tmp_path / "b" / "covers.jsonl").read_bytes()
    for r in rows:
        assert (tmp_path / "a" / r["path"]).read_bytes() == (tmp_path / "b" / r["path"]).read_bytes()
    assert _covers(raw, tmp_path / "c", "--seed", "2") == 0
    assert (tmp_path / "a" / "covers.jsonl").read_bytes() != (tmp_path / "c" / "covers.jsonl").read_bytes()


def test_single_compression_default_unchanged(tmp_path):
    raw = tmp_path / "raw"
    _synth(raw, 3)
    assert cv.main(["--raw", str(raw), "--out", str(tmp_path / "w"), "--workers", "1"]) == 0
    rows = list(jsonl.read(tmp_path / "w" / "covers.jsonl"))
    assert len(rows) == 3
    assert all(r["qf"] in (75, 90, 95) and r["qf1"] is None and not r["double"] for r in rows)


def test_stego_and_shards_carry_cover_summary(tmp_path):
    pytest.importorskip("conseal")
    from prep import shards, stego

    raw, work, out = tmp_path / "raw", tmp_path / "work", tmp_path / "ds"
    _synth(raw, 2)
    assert _covers(raw, work) == 0
    assert stego.main(["--work", str(work), "--workers", "2"]) == 0
    assert shards.main(["--work", str(work), "--out", str(out), "--workers", "2"]) == 0
    idx = json.loads((out / "dataset.json").read_text())
    c = idx["covers"]
    assert c["n"] + c["skipped_incomplete_stego"] == 8
    assert c["single"] + c["double"] == c["n"]
    assert sum(c["qf"].values()) == c["n"] and sum(c["qf1"].values()) == c["double"]
    assert c["qf1_below_qf2"] + c["qf1_above_qf2"] == c["double"]
    assert c["prep"]["tiles_per_image"] == 4
    for split, counts in idx["class_counts"].items():
        assert sum(counts.values()) == idx["splits"][split]
        assert len(set(counts.values())) == 1  # every cover has all its stego versions
    with gzip.open(out / "covers.jsonl.gz", "rt") as f:
        meta = [json.loads(line) for line in f]
    assert len(meta) == c["n"] and {"qf", "qf1", "double", "split"} <= set(meta[0])
