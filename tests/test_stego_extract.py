"""eval/extract: attribution, keyless extraction, Steghide seed search, characterisation.

Runs on CPU with the prep group (jpeglib). The Rust seed-search helper and the stego-gen
container are optional: without them the numpy fallback searches small seed ranges and the
default-key attempts are skipped.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import os
import shutil
import stat
import struct
import zlib
from collections import Counter

import numpy as np
import pytest

from eval import stego_tools as st
from eval.extract import attribute as at
from eval.extract import characterise as ch
from eval.extract import jpegstruct as js
from eval.extract import jsteg
from eval.extract import run as runner
from eval.extract import steghide as sh

jpeglib = pytest.importorskip("jpeglib")


def _grey(path, y, q=4):
    path.parent.mkdir(parents=True, exist_ok=True)
    jpeglib.from_dct(Y=y.astype(np.int16), qt=np.full((1, 8, 8), q, np.uint16)).write_dct(str(path))


def _coeffs(seed, bh=24, bw=24):
    rng = np.random.default_rng(seed)
    y = rng.integers(-9, 10, (bh, bw, 8, 8)).astype(np.int16)
    y[..., 5:, :] = 0
    return y


# ----------------------------------------------------------------------------- Steghide


def _bits(value: int, n: int) -> list[int]:
    return [(value >> i) & 1 for i in range(n)]


def _bytes_bits(b: bytes) -> list[int]:
    return [int(x) for x in np.unpackbits(np.frombuffer(b, np.uint8), bitorder="little")]


def _steghide_stream(data: bytes, name: str, algo: int = 0, compress: bool = False) -> list[int]:
    """Bit stream as Steghide 0.5.1 builds it (format of docs/STEGO-EXTRACTION.md §3)."""
    compr = [1] + _bits(sh._crc32_mhash(data), 32) + _bytes_bits(name.encode() + b"\0" + data)
    if compress:
        raw = np.packbits(np.array(compr + [0] * (-len(compr) % 8), np.uint8), bitorder="little")
        plain = [1] + _bits(len(compr), 32) + _bytes_bits(zlib.compress(raw.tobytes(), 9))
    else:
        plain = [0] + compr
    head = _bits(sh.MAGIC, 24) + [0] + _bits(algo, 5) + _bits(1, 3) + _bits(len(plain), 32)
    if algo:  # stand-in ciphertext of the right size (the header is never encrypted)
        nb = sh.encrypted_bits(sh.ALGORITHMS[algo], "cbc", len(plain))
        plain = list(np.random.default_rng(0).integers(0, 2, nb))
    return head + plain


def _embed(y: np.ndarray, seed: int, bits: list[int]) -> np.ndarray:
    """Set each bit as the parity of 3 selected samples (|c| changes by one, never to 0)."""
    y = y.copy()
    flat = y.reshape(-1)  # grey: component -> row -> block -> coefficient, natural order
    nz = np.flatnonzero(flat)
    sel = sh.Selector(len(nz), seed)
    for b in bits:
        idx = [nz[i] for i in sel.take(3)]
        par = sum(abs(int(flat[i])) & 1 for i in idx) & 1
        if par != b:
            i = idx[0]
            v = int(flat[i])
            flat[i] = v + (1 if v > 0 else -1) if abs(v) == 1 else v - (1 if v > 0 else -1)
    return y


def test_seed_of_and_selector_regression():
    # from a real Steghide 0.5.1 embedding with passphrase "test" (302866 samples)
    assert sh.seed_of("test") == 3410122659
    assert sh.Selector(302866, 3410122659).take(6) == [82351, 180452, 25862, 146338, 218969, 26476]
    perm = sh.Selector(500, 7).take(500)
    assert sorted(perm) == list(range(500))


@pytest.mark.parametrize("compress", [False, True])
def test_steghide_unencrypted_content_without_passphrase(tmp_path, compress):
    secret = b"meet at the old bridge, 8 pm\n" * 3
    seed = sh.seed_of("correct horse")
    y = _embed(_coeffs(1), seed, _steghide_stream(secret, "note.txt", compress=compress))
    _grey(tmp_path / "s.jpg", y)
    par = sh.sample_parities(tmp_path / "s.jpg")
    e = sh.decode(par, seed)
    assert e is not None and not e.encrypted
    assert e.data == secret and e.file_name == "note.txt" and e.checksum_ok
    assert e.compressed is compress
    # found by searching the seed space (numpy fallback on a small window)
    found = sh.search(par, first=seed - 3000, last=seed + 3000)
    assert [f.seed for f in found] == [seed]
    assert sh.decode(sh.sample_parities(tmp_path / "s.jpg"), seed + 1) is None


def test_steghide_encrypted_header_only(tmp_path):
    seed = sh.seed_of("")
    y = _embed(_coeffs(2), seed, _steghide_stream(b"x" * 40, "a.bin", algo=2))
    _grey(tmp_path / "s.jpg", y)
    e = sh.decode(sh.sample_parities(tmp_path / "s.jpg"), seed)
    assert e.encrypted and e.algorithm == "rijndael-128" and e.mode == "cbc"
    assert e.data is None and e.plain_bits % 8 in (1, 2)
    assert e.body_bits == 128 + -(-e.plain_bits // 128) * 128  # IV + whole blocks


def test_clean_file_has_no_steghide_header(tmp_path):
    _grey(tmp_path / "c.jpg", _coeffs(3))
    par = sh.sample_parities(tmp_path / "c.jpg")
    assert sh.search(par, first=0, last=1 << 16) == []


def test_numpy_search_is_exact_on_small_covers():
    # small n: the first positions collide now and then; the fallback must still be exact
    par = np.random.default_rng(5).integers(0, 2, 3000).astype(np.uint8)
    got = sh._search_numpy(par, 0, 1 << 18)
    assert all(sh.magic_ok(par, s) for s in got)
    sample = range(0, 1 << 18, 61)
    assert {s for s in sample if sh.magic_ok(par, s)} <= set(got)


@pytest.mark.skipif(sh.find_binary() is None, reason="steghide-seed helper not built")
def test_rust_helper_matches_numpy():
    par = np.random.default_rng(6).integers(0, 2, 3000).astype(np.uint8)
    want = sh._search_numpy(par, 0, 1 << 19)
    assert sh.candidate_seeds(par, threads=2, first=0, last=1 << 19) == want


# ----------------------------------------------------------------------------- jsteg


def _jsteg_embed(y: np.ndarray, payload: bytes) -> np.ndarray:
    data = b"jsteg" + struct.pack("<I", len(payload)) + payload
    bits = _bytes_bits(data)
    y = y.copy()
    blocks = y.reshape(-1, 64)  # grey: raster order, natural order inside a block
    k = 0
    for b in blocks:
        for z in jsteg.ZIGZAG[1:]:
            v = int(b[z])
            if abs(v) >= 2 and k < len(bits):
                m = (abs(v) & ~1) | bits[k]
                b[z] = m if v > 0 else -m
                k += 1
    assert k == len(bits)
    return y


def test_jsteg_keyless_extraction(tmp_path):
    msg = "Grüße aus München\n".encode() * 4
    _grey(tmp_path / "j.jpg", _jsteg_embed(_coeffs(4), msg))
    r = jsteg.extract(tmp_path / "j.jpg")
    assert r["found"] and r["data"] == msg and r["declared_bytes"] == len(msg)
    _grey(tmp_path / "c.jpg", _coeffs(4))
    assert not jsteg.extract(tmp_path / "c.jpg")["found"]


def test_pipeline_reports_extracted_text(tmp_path):
    msg = b"the key is under the mat\n" * 3
    _grey(tmp_path / "j.jpg", _jsteg_embed(_coeffs(6), msg))
    _grey(tmp_path / "c.jpg", _coeffs(6))
    reps = runner.run([tmp_path / "j.jpg", tmp_path / "c.jpg"], steghide="never", use_sandbox=False)
    assert reps[0]["message"] == "hidden data extracted" and reps[0]["tool"] == "jsteg"
    assert reps[0]["extractions"][0]["characterisation"]["verdict"] == "plain text"
    assert "the key is under the mat" in runner.render(reps[0])
    assert reps[1]["message"] == "none found" and reps[1]["tool"] is None
    js_ = runner.strip(reps[0])
    assert js_["extractions"][0]["data"] == {"sha256": hashlib.sha256(msg).hexdigest(),
                                             "bytes": len(msg)}


# ----------------------------------------------------------------------------- attribution


def _seg(marker: int, body: bytes) -> bytes:
    return bytes([0xFF, marker]) + struct.pack(">H", len(body) + 2) + body


def _std_dht(tables=((0, 0), (1, 0), (0, 1), (1, 1))) -> bytes:
    out = b""
    for tc, th in tables:
        counts = js.STD_HUFF_COUNTS[(tc, th)]
        out += bytes([tc << 4 | th]) + bytes(counts) + bytes(sum(counts))
    return out


def _header(apps=b"", com=b"", one_dqt=True, q=75) -> bytes:
    lu, c = js.ijg_table(js.STD_LUMA, q), js.ijg_table(js.STD_CHROMA, q)
    dq = [bytes([0]) + bytes(int(v) for v in lu[js.ZIGZAG]), bytes([1]) + bytes(int(v) for v in c[js.ZIGZAG])]
    dqt = _seg(0xDB, dq[0] + dq[1]) if one_dqt else _seg(0xDB, dq[0]) + _seg(0xDB, dq[1])
    sof = _seg(0xC0, bytes([8, 0, 16, 0, 16, 3, 1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1]))
    dht = _seg(0xC4, _std_dht()) if one_dqt else b"".join(
        _seg(0xC4, _std_dht([t])) for t in ((0, 0), (1, 0), (0, 1), (1, 1)))
    sos = _seg(0xDA, bytes([3, 1, 0, 2, 0x11, 3, 0x11, 0, 63, 0]))
    return b"\xff\xd8" + apps + (_seg(0xFE, com) if com else b"") + dqt + sof + dht + sos + \
        b"\x00" * 8 + b"\xff\xd9"


def test_encoder_fingerprints():
    go = js.parse(_header())
    assert go.ijg_q == 75 and go.standard_huffman and go.sampling == "4:2:0"
    assert at.encoder_fingerprint(go)["candidates"] == ["jsteg"]
    jfif10 = _seg(0xE0, b"JFIF\x00\x01\x00\x00\x00\x01\x00\x01\x00\x00")
    f5 = js.parse(_header(apps=jfif10, com=at.F5_COMMENT, q=80))
    assert "f5" in at.encoder_fingerprint(f5)["candidates"]
    jfif11 = _seg(0xE0, b"JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00")
    lj = js.parse(_header(apps=jfif11, one_dqt=False))
    assert at.encoder_fingerprint(lj)["candidates"] == ["outguess"]
    lj90 = js.parse(_header(apps=jfif11, one_dqt=False, q=90))
    assert at.encoder_fingerprint(lj90)["candidates"] == ["in-place"]
    assert js.parse(b"GIF89a").error


def test_chi2_and_quality_helpers():
    assert abs(at.chi2_sf(100.0, 100) - 0.48) < 0.03
    assert at.chi2_sf(400.0, 100) < 1e-6
    assert js.ijg_quality(js.ijg_table(js.STD_LUMA, 83), js.ijg_table(js.STD_CHROMA, 83)) == 83
    assert js.ijg_quality(js.ijg_table(js.STD_LUMA, 83) + 1, None) is None


def test_jsteg_pair_test_reacts_to_lsb_replacement(tmp_path):
    rng = np.random.default_rng(9)
    y = np.round(rng.laplace(0, 3, (40, 40, 8, 8))).astype(np.int16)
    _grey(tmp_path / "c.jpg", y)
    _grey(tmp_path / "s.jpg", _jsteg_embed(y, rng.bytes(4000)))
    assert at.jsteg_pair_test(tmp_path / "c.jpg")["p"] < 0.01
    assert at.jsteg_pair_test(tmp_path / "s.jpg")["p"] > 0.05


# ----------------------------------------------------------------------------- characterise


@pytest.mark.parametrize("kind,verdict", [("random", "probably encrypted"), ("text", "plain text"),
                                          ("png", "known file type"), ("zip", "known file type")])
def test_characterise_generated_kinds(kind, verdict):
    data, _ = st.make_message(kind, np.random.default_rng(1), 2000)
    assert ch.characterise(data)["verdict"] == verdict


@pytest.mark.skipif(not shutil.which("openssl"), reason="openssl not installed")
@pytest.mark.parametrize("kind,verdict", [("openssl", "encrypted"), ("aes-raw", "probably encrypted")])
def test_characterise_openssl_kinds(kind, verdict):
    data, pw = st.make_message(kind, np.random.default_rng(2), 600)
    assert pw and ch.characterise(data)["verdict"] == verdict
    if kind == "openssl":
        assert data.startswith(b"Salted__")


@pytest.mark.skipif(not shutil.which("gpg"), reason="gpg not installed")
def test_characterise_gpg():
    data, _ = st.make_message("gpg", np.random.default_rng(3), 600)
    c = ch.characterise(data)
    assert c["verdict"] == "encrypted" and "OpenPGP" in c["container"]


def test_characterise_containers_and_wrapping():
    rnd = np.random.default_rng(4).bytes(300)
    assert ch.characterise(b"age-encryption.org/v1\n-> X25519 ...")["verdict"] == "encrypted"
    skesk = bytes([0x8C, 0x0D, 0x04, 0x09, 0x03, 0x08]) + rnd[:9] + bytes([0xD2, 0x40, 0x01]) + rnd[:63]
    assert ch.characterise(skesk)["container"].startswith("OpenPGP (symmetric-key")
    zip_enc = b"PK\x03\x04\x14\x00\x01\x00\x08\x00" + bytes(16) + b"\x05\x00\x00\x00a.txt" + rnd
    assert ch.characterise(zip_enc)["verdict"] == "encrypted"
    rar4 = b"Rar!\x1a\x07\x00" + bytes([0xCF, 0x90, 0x73, 0x80, 0x00]) + rnd
    assert ch.characterise(rar4)["verdict"] == "encrypted"
    b64 = base64.encodebytes(b"Salted__" + rnd[:120])
    c = ch.characterise(b64)
    assert c["verdict"] == "encrypted" and c["wrapping"] == "base64"
    gz = ch.characterise(gzip.compress(b"hello world, plain words\n" * 50))
    assert gz["verdict"] == "compressed" and gz["inner"]["verdict"] == "plain text"
    assert ch.characterise(b"")["verdict"] == "empty"
    assert ch.characterise(b"\x01\x02\x03")["verdict"] == "unknown"
    assert ch.characterise(b"\x7fELF" + rnd)["magic"]["category"] == "exec"


def test_random_bytes_rarely_look_structured():
    """Noise from a wrong key must not pass as a file, container or text."""
    rng = np.random.default_rng(11)
    hits = [ch.characterise(rng.bytes(int(n)))["verdict"]
            for n in rng.integers(16, 3000, 3000)]
    structured = sum(v in ("plain text", "known file type", "compressed", "encrypted") for v in hits)
    assert structured <= 1, Counter(hits)


def test_decompression_is_bounded():
    bomb = gzip.compress(bytes(ch.MAX_DECOMPRESSED * 2))
    c = ch.characterise(bomb)
    assert c["verdict"] == "compressed" and c["inner"]["size"] <= ch.MAX_DECOMPRESSED


def test_show_escapes_and_quarantine(tmp_path):
    data = b"line one\x1b[31m red\x07\n" + b"z" * 1000
    out = ch.show(data)
    assert "\x1b" not in out and "\\x1b" in out and "more characters" in out
    p = ch.quarantine(data, tmp_path / "q", {"tool": "jsteg"})
    assert p.read_bytes() == data and p.suffix == ".bin"
    assert stat.S_IMODE(os.stat(p).st_mode) == 0o600
    assert stat.S_IMODE(os.stat(tmp_path / "q").st_mode) == 0o700


# ----------------------------------------------------------------------------- generation


def _args(**kw):
    a = argparse.Namespace(seed=1, ratios=[0.05, 0.1], verify_fraction=1.0)
    a.__dict__.update(kw)
    return a


def test_plan_message_kinds_and_key_modes():
    c = {"cover_id": "fam-x-0", "nzac": 40000}
    base = st.plan_cover(c, list(st.TOOLS), _args())
    same = st.plan_cover(c, list(st.TOOLS), _args(messages=["random"], key_modes=["user"]))
    assert [(p["payload"], p["passphrase"]) for p in base] == \
        [(p["payload"], p["passphrase"]) for p in same]
    nokey = st.plan_cover(c, list(st.TOOLS), _args(messages=["text"], key_modes=["nokey"]))
    for p in nokey:
        assert p["kind"] == "text" and p["payload"].decode()
        want = "nokey" if p["tool"] in ("steghide", "outguess", "f5") else "user"
        assert p["key_mode"] == want
        assert (p["passphrase"] == "") == (want == "nokey" or not st.TOOLS[p["tool"]].passphrase)
    noenc = st.plan_cover(c, ["steghide", "f5"], _args(key_modes=["noenc"]))
    assert [p["key_mode"] for p in noenc] == ["noenc", "user"]
    files = st.plan_cover(c, ["steghide"], _args(messages=["png"]))[0]["payload"]
    assert files.startswith(b"\x89PNG") and ch.characterise(files)["verdict"] == "known file type"


@pytest.mark.skipif(not runner.sandbox.available(), reason="container image fdt-stego-gen:2 not built")
def test_container_default_keys_end_to_end(tmp_path):
    """Embed text without a user passphrase with the real tools, then read it back without
    any secret: jsteg keyless, Steghide empty passphrase, OutGuess and F5 defaults."""
    import json

    from fdtlib import jsonl

    raw = tmp_path / "raw"
    rng = np.random.default_rng(3)
    img = rng.normal(128, 40, (320, 384, 3)).clip(0, 255).astype(np.uint8)
    p = raw / "synthetic" / "colour.jpg"
    p.parent.mkdir(parents=True, exist_ok=True)
    jpeglib.from_spatial(img).write_spatial(str(p), qt=85)
    jsonl.write(raw / "raw_index.jsonl", [{"id": "colour", "path": "synthetic/colour.jpg",
                                           "sha256": "0" * 64, "family": "synthetic",
                                           "licence": "OWN", "label": "clean"}])
    out = tmp_path / "out"
    assert st.main(["--images", str(raw), "--splits", "train,val,test", "--out", str(out),
                    "--ratios", "0.02", "--messages", "text", "--key-modes", "nokey",
                    "--tools", "steghide,outguess,f5,jsteg", "--jobs", "1"]) == 0
    rows = [json.loads(x) for x in open(out / "stego.jsonl")]
    assert {r["key_mode"] for r in rows} == {"nokey", "user"}  # jsteg has no key
    reps = runner.run([out / r["path"] for r in rows], steghide="never")
    for r, rep in zip(rows, reps, strict=True):
        got = [x for x in rep["extractions"] if "data" in x]
        assert rep["tool"] == r["tool"] and got, (r["tool"], rep["message"])
        assert hashlib.sha256(got[0]["data"]).hexdigest() == r["payload_sha256"]
        assert got[0]["characterisation"]["verdict"] == "plain text"


@pytest.mark.parametrize("shape", [(64, 96), (77, 101)])
def test_own_decoder_matches_libjpeg(tmp_path, shape):
    from eval.extract import jpegdecode

    img = np.random.default_rng(12).normal(128, 50, (*shape, 3)).clip(0, 255).astype(np.uint8)
    p = tmp_path / "c.jpg"
    jpeglib.from_spatial(img).write_spatial(str(p), qt=80)
    j = jpeglib.read_dct(str(p))
    d = jpegdecode.decode(p.read_bytes())
    for mine, ref in zip(d["blocks"], (j.Y, j.Cb, j.Cr), strict=True):
        ref = np.asarray(ref)
        got = mine.reshape(mine.shape[0], mine.shape[1], 8, 8)[: ref.shape[0], : ref.shape[1]]
        assert np.array_equal(got, ref)
    # padded geometry: whole MCUs
    assert d["blocks"][0].shape[0] % 2 == 0 and d["blocks"][0].shape[1] % 2 == 0
