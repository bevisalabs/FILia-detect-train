"""sources.toml rules and the fetcher's helpers (no network)."""

from __future__ import annotations

import io
import json
import zipfile

import pytest

from corpus import fetch
from corpus import sources as S


def test_sources_file_is_valid():
    srcs = S.load()
    ids = {s["id"] for s in srcs}
    assert {"gen-synthetic", "openimages-val", "vision-unifi", "govdocs1-000"} <= ids
    for s in srcs:
        assert s["license"] and s["license_evidence"]
        if s["enabled"]:
            assert not s["license"].startswith("LicenseRef-unclear")
            assert s["kind"] != "documented"
    assert any(s["role"] == "bad" for s in srcs) and any(s["role"] == "clean" for s in srcs)


def test_unclear_licence_cannot_be_enabled(tmp_path):
    p = tmp_path / "s.toml"
    p.write_text('[[source]]\nid = "x"\nkind = "documented"\nlabel = 1\nfamily = "f"\n'
                 'license = "LicenseRef-unclear"\nlicense_evidence = "-"\nenabled = true\n')
    with pytest.raises(S.SourceError):
        S.load(p)


@pytest.mark.parametrize("path,pattern,ok", [
    ("a.jpg", "*.jpg", True), ("d/a.jpg", "*.jpg", False), ("d/a.jpg", "**/*.jpg", True),
    ("a.jpg", "**/*.jpg", True), ("d/e/a.jpg", "d/**", True), ("PE/x.exe", "PE/**", True),
    ("test/data/artificial-png/x.png", "test/data/artificial-*/**", True),
])
def test_glob(path, pattern, ok):
    assert S.glob_match(path, pattern) is ok


def test_select_sampling_is_deterministic():
    src = {"id": "x", "include": ["**/*.jpg"], "exclude": ["skip/**"], "max_files": 3, "seed": 1}
    paths = [f"d{i}/f.jpg" for i in range(10)] + ["skip/a.jpg", "b.txt"]
    a, b = S.select(paths, src), S.select(paths, src)
    assert a == b and len(a) == 3 and all(p.startswith("d") for p in a)


def test_groups_and_maps():
    src = {"id": "cam", "group": "dir+stem", "label": 0, "family": "clean",
           "map": [{"glob": "x/**", "label": 1, "family": "poly"}]}
    assert S.group_of("jpg/Canon EOS 20D (2).jpg", src) == "cam/jpg/Canon EOS 20D"
    assert S.group_of("jpg/Apple iPhone 6.jpg", src) == "cam/jpg/Apple iPhone 6"
    assert S.label_family("x/y.pdf", src) == (1, "poly")
    assert S.label_family("y.pdf", src) == (0, "clean")
    oi = {"id": "oi", "group": "attribution"}
    assert S.group_of("a.jpg", oi, "Jane Doe - Title - https://x") == "oi/Jane Doe"


def test_unsafe_zip_members():
    assert fetch._unsafe_member("../x") and fetch._unsafe_member("/etc/x") and fetch._unsafe_member("C:x")
    assert not fetch._unsafe_member("000/000001.pdf")


def test_zip_url_extracts_selected(tmp_path, monkeypatch):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("000/a.pdf", b"%PDF-1.4")
        z.writestr("000/b.doc", b"doc")
        z.writestr("../evil.pdf", b"x")
    data = buf.getvalue()
    import hashlib

    sha = hashlib.sha256(data).hexdigest()

    def fake_download(url, dest, sha256=None, max_bytes=0):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        return sha

    monkeypatch.setattr(fetch, "download", fake_download)
    src = {"id": "z", "url": "https://example.invalid/000.zip", "sha256": sha, "include": ["**/*.pdf"],
           "label": 0, "family": "clean", "license": "CC0-1.0", "group": "source"}

    class A:
        pin = False
        max_per_source = 0

    rows = fetch.fetch_zip_url(src, tmp_path, A())
    assert [r["path"] for r in rows] == ["z/000/a.pdf"]
    assert not (tmp_path / "evil.pdf").exists()


def test_write_index_keeps_exact_fields(tmp_path):
    st = tmp_path / ".state"
    st.mkdir()
    row = {"path": "a/b.jpg", "sha256": "0" * 64, "label": 0, "family": "clean", "group": "a",
           "source": "a", "license": "CC0-1.0", "extra": 1}
    (st / "a.rows.jsonl").write_text(json.dumps(row) + "\n")
    out = fetch.write_index(tmp_path, ["a"])
    got = json.loads(out.read_text())
    assert list(got) == ["path", "sha256", "label", "family", "group", "source", "license"]
