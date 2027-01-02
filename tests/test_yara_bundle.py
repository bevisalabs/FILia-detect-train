"""eval/yara_bundle.py takes the model part out of a `filia bundle prepare` bundle (no network)."""

from __future__ import annotations

import io
import tarfile

import pytest

from eval import yara_bundle as yb


def _tar(path, members):
    with tarfile.open(path, "w") as t:
        for name, data in members.items():
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            t.addfile(ti, io.BytesIO(data))


def test_extract_models_part(tmp_path):
    inner = b"model part bytes" * 1000
    b = tmp_path / "filia-bundle-0.2.0.tar"
    _tar(b, {"filia-bundle/BUNDLE.txt": b"x", "filia-bundle/SHA256SUMS": b"y",
             "filia-bundle/filia-models.tar": inner, "filia-bundle/manifest-extra.toml": b"z"})
    out = tmp_path / "bundle-reversinglabs.tar"
    yb.extract_models_part(b, out)
    assert out.read_bytes() == inner
    assert not out.with_suffix(".tar.part").exists()


def test_extract_models_part_missing(tmp_path):
    b = tmp_path / "filia-bundle-0.2.0.tar"
    _tar(b, {"filia-bundle/SHA256SUMS": b"y"})
    with pytest.raises(SystemExit):
        yb.extract_models_part(b, tmp_path / "out.tar")
