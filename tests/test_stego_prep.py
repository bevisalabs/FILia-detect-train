"""prep.stego: the malloc tuning (FDT_STEGO_MALLOPT) and the worker settings change speed only.

Every stego file must be byte-identical with tuning on or off, any worker count or chunk size,
and equal to what prep.stego wrote before the tuning existed (EXPECTED, computed with the dev
version of 2026-12-21 on the same synthetic covers).
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("conseal")
pytest.importorskip("jpeglib")

from prep import covers, stego, stego_bench, synth  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
N = 6
# tree hash (prep.stego_bench.tree_sha256) of the stego output for N synthetic covers, seed 1
EXPECTED = "3dee31c7683f84105568fa10aba21cf46761c3c324457c7d11ad193e41e3656d"


@pytest.fixture(scope="module")
def work(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("stego")
    assert synth.main(["--raw", str(d / "raw"), "--n", str(N), "--size", "320"]) == 0
    assert covers.main(["--raw", str(d / "raw"), "--out", str(d / "work"), "--tile", "256",
                        "--workers", "2"]) == 0
    return d / "work"


def _run(work: Path, mallopt: str, workers: int, chunk: int) -> str:
    for p in sorted((work / "stego").rglob("*.jpg"), reverse=True):
        p.unlink()
    env = {**os.environ, "FDT_STEGO_MALLOPT": mallopt,
           "PYTHONPATH": os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")])}
    subprocess.run([sys.executable, "-m", "prep.stego", "--work", str(work), "--workers",
                    str(workers), "--chunksize", str(chunk)], env=env, check=True, cwd=ROOT)
    return stego_bench.tree_sha256(work / "stego")


def test_default_workers(monkeypatch):
    monkeypatch.delenv("FDT_STEGO_WORKERS", raising=False)
    assert stego.default_workers() == max(1, (os.cpu_count() or 1) * 5 // 8)
    monkeypatch.setenv("FDT_STEGO_WORKERS", "7")
    assert stego.default_workers() == 7
    monkeypatch.setenv("FDT_STEGO_WORKERS", "0")
    assert stego.default_workers() == max(1, (os.cpu_count() or 1) * 5 // 8)


def test_tune_malloc_switch(monkeypatch):
    monkeypatch.setenv("FDT_STEGO_MALLOPT", "0")
    assert stego.tune_malloc() is False
    if sys.platform.startswith("linux") and os.confstr("CS_GNU_LIBC_VERSION"):
        monkeypatch.setenv("FDT_STEGO_MALLOPT", "1")
        assert stego.tune_malloc() is True


def test_output_identical_with_and_without_tuning(work):
    files = lambda: sorted(p.relative_to(work) for p in (work / "stego").rglob("*.jpg"))  # noqa: E731
    ref = _run(work, "0", 1, 8)
    n = len(files())
    assert n == 3 * N
    assert _run(work, "1", 2, 1) == ref
    assert _run(work, "1", 3, 8) == ref
    assert ref == EXPECTED, "stego output changed for the same seed"


def test_bench_variants():
    assert stego_bench.parse_variant("baseline-w1", 64) == ({"FDT_STEGO_MALLOPT": "0"}, 64, 8)
    assert stego_bench.parse_variant("malloc", 64)[1] == stego.default_workers()
    env, w, c = stego_bench.parse_variant("malloc-w0.5-c1-thp", 64)
    assert (w, c, env["FDT_STEGO_MALLOPT"], env["GLIBC_TUNABLES"]) == (32, 1, "1",
                                                                      "glibc.malloc.hugetlb=1")
    for v in stego_bench.DEFAULT_VARIANTS.split(","):
        stego_bench.parse_variant(v, 8)
    with pytest.raises(ValueError):
        stego_bench.parse_variant("malloc-x", 8)


def test_bench_helpers():
    a = [100, 0, 50, 800, 50, 0, 0, 0]
    b = [200, 0, 150, 1500, 150, 0, 0, 0]
    split = stego_bench.cpu_split(a, b)
    assert split["user"] == 10.0 and split["system"] == 10.0 and split["idle"] == 70.0
    assert stego_bench.proc_states().get("R", 0) >= 1  # this process
    assert hashlib.sha256(b"").hexdigest() == stego_bench.tree_sha256(Path("/nonexistent"))
