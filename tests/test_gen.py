"""Generators: deterministic, harmless, and the files are what they claim to be."""

from __future__ import annotations

import io
import re
import struct
import tarfile
import zipfile
import zlib

import pytest

from gen import bad
from gen import formats as F
from gen.__main__ import write


@pytest.fixture(scope="module")
def samples():
    return bad.generate(small=True)


def test_deterministic(samples):
    again = bad.generate(small=True)
    assert [(s.name, s.data) for s in samples] == [(s.name, s.data) for s in again]


def test_seed_changes_randomised_parts():
    a = {s.name: s.data for s in bad.generate(seed=1, only=["appended-payload"])}
    b = {s.name: s.data for s in bad.generate(seed=2, only=["appended-payload"])}
    assert a != b


def test_families_and_labels(samples):
    fams = {s.family for s in samples}
    for f in ["archive-traversal", "archive-symlink", "archive-symlink-chain", "archive-hardlink",
              "polyglot", "appended-payload", "wrong-extension", "metadata-code", "malformed-media",
              "pdf-javascript", "pdf-launch", "pdf-embedded-file", "pdf-objstm-hidden",
              "pdf-obfuscated-name", "name-trick", "clean"]:
        assert f in fams
    assert all(s.label == (0 if s.family == "clean" else 1) for s in samples)
    names = [(s.family, s.name) for s in samples]
    assert len(names) == len(set(names))
    assert all("/" not in s.name and s.name not in (".", "..") for s in samples)


def test_harmless(samples):
    for s in samples:
        assert len(s.data) < 1 << 20
        # no network address but the reserved example.invalid; no real shell download-and-run
        for host in re.findall(rb"https?://([A-Za-z0-9.-]+)", s.data):
            assert host.endswith(b"example.invalid") or host in (b"ns.adobe.com", b"www.w3.org"), (s.name, host)


def test_jpeg_structure():
    j = F.jpeg(32, 16)
    assert j[:2] == b"\xff\xd8" and j[-2:] == b"\xff\xd9"
    # walk the segments up to SOS
    pos, kinds = 2, []
    while True:
        assert j[pos] == 0xFF
        kind = j[pos + 1]
        length = struct.unpack(">H", j[pos + 2:pos + 4])[0]
        kinds.append(kind)
        pos += 2 + length
        if kind == 0xDA:
            break
    assert {0xE0, 0xDB, 0xC0, 0xC4, 0xDA} <= set(kinds)
    scan = j[pos:-2]
    assert scan and all(scan[i + 1] == 0 for i in range(len(scan) - 1) if scan[i] == 0xFF)


def test_png_crc_and_rows():
    p = F.png(8, 4)
    pos, chunks = 8, {}
    while pos < len(p):
        n = struct.unpack(">I", p[pos:pos + 4])[0]
        kind, data = p[pos + 4:pos + 8], p[pos + 8:pos + 8 + n]
        crc = struct.unpack(">I", p[pos + 8 + n:pos + 12 + n])[0]
        assert crc == zlib.crc32(kind + data) & 0xFFFFFFFF
        chunks[kind] = data
        pos += 12 + n
    assert len(zlib.decompress(chunks[b"IDAT"])) == 4 * (1 + 8 * 3)


def test_pdf_xref_offsets():
    doc = F.pdf([b"<< /Type /Catalog /Pages 2 0 R >>", *F.pdf_page_objects(2)])
    xref = int(doc.rsplit(b"startxref\n", 1)[1].split(b"\n")[0])
    assert doc[xref:xref + 4] == b"xref"
    entries = doc[xref:].split(b"\n")[3:7]
    for i, e in enumerate(entries, 1):
        off = int(e[:10])
        assert doc[off:].startswith(f"{i} 0 obj".encode())


def test_objstm_hides_the_action():
    doc = F.pdf_with_objstm([b"<< /Type /Catalog /OpenAction 5 0 R >>"], [b"<< /S /JavaScript /JS (x) >>"])
    assert b"/JavaScript" not in doc  # only visible after inflating the object stream
    streams = re.findall(rb"stream\n(.*?)\nendstream", doc, re.S)
    assert any(b"/JavaScript" in zlib.decompress(s) for s in streams)


def test_archives_keep_hostile_names():
    z = zipfile.ZipFile(io.BytesIO(F.zip_bytes([("../../x.txt", b"a"), ("l", b"/etc", {"symlink": True})])))
    assert z.namelist() == ["../../x.txt", "l"]
    assert (z.getinfo("l").external_attr >> 16) & 0o170000 == 0o120000
    t = tarfile.open(fileobj=io.BytesIO(F.tar_bytes([("a", "/etc/passwd", "sym"), ("b", "a", "hard")])))
    m = t.getmembers()
    assert m[0].issym() and m[0].linkname == "/etc/passwd" and m[1].islnk()


def test_polyglot_zip_offsets_are_consistent():
    j = F.jpeg(16, 16)
    data = F.zip_bytes([("p.txt", b"hello")], prefix=j)
    assert data.startswith(j)
    assert zipfile.ZipFile(io.BytesIO(data)).read("p.txt") == b"hello"


def test_mp4_boxes_nest():
    m = F.mp4()
    pos, kinds = 0, []
    while pos < len(m):
        size = struct.unpack(">I", m[pos:pos + 4])[0]
        kinds.append(m[pos + 4:pos + 8])
        pos += size
    assert kinds == [b"ftyp", b"moov", b"mdat"] and pos == len(m)
    assert b"avcC" in m


def test_bomb_ratio_small_member():
    z = F.zip_bomb_flat(8 << 20)
    info = zipfile.ZipFile(io.BytesIO(z)).infolist()[0]
    assert info.file_size == 8 << 20 and info.compress_size * 100 < info.file_size


def test_write_rows(tmp_path):
    rows = write(tmp_path / "gen", tmp_path, small=True, only=["polyglot", "clean-controls"])
    assert rows and set(rows[0]) == {"path", "sha256", "label", "family", "group", "source", "license"}
    for r in rows:
        assert (tmp_path / r["path"]).is_file()
        assert r["group"].startswith("gen/")
