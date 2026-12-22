"""What are these bytes? Characterise extracted data without ever executing or opening it.

``characterise(data)`` returns a dict with size, entropy, a uniformity test, the detected file
type (magic table), known encryption containers, compression (decompressed safely with a size
limit, then characterised again), text detection and one ``verdict``:

    plain text | known file type | compressed | encrypted | probably encrypted | unknown | empty

``encrypted`` means a recognised container (OpenSSL ``Salted__``, OpenPGP, age, encrypted
ZIP/7z/RAR, PEM-armoured encrypted keys/messages); ``probably encrypted`` means high entropy
without any structure - indistinguishable from random bytes, from raw cipher output and from
the noise a stego extractor returns when the key is wrong, so it never proves a message on its
own. ``show(...)`` renders a safe preview (escaped, truncated text and a hex dump);
``quarantine(...)`` writes the bytes under their SHA-256 with no execute bit and a sidecar.
"""

from __future__ import annotations

import base64
import binascii
import bz2
import hashlib
import json
import lzma
import math
import os
import re
import zlib
from pathlib import Path

import numpy as np

MAX_DECOMPRESSED = 16 << 20  # never inflate beyond this (zip bombs)
MAX_DEPTH = 3
PREVIEW_CHARS = 400
HEX_BYTES = 128

# (offset, magic bytes, type name, category); category: file | compressed | encrypted | exec
MAGIC: list[tuple[int, bytes, str, str]] = [
    (0, b"Salted__", "OpenSSL enc (salted)", "encrypted"),
    (0, b"age-encryption.org/v1", "age", "encrypted"),
    (0, b"-----BEGIN AGE ENCRYPTED FILE-----", "age (armoured)", "encrypted"),
    (0, b"-----BEGIN PGP MESSAGE-----", "OpenPGP message (armoured)", "encrypted"),
    (0, b"-----BEGIN ENCRYPTED PRIVATE KEY-----", "PKCS#8 encrypted key (PEM)", "encrypted"),
    (0, b"-----BEGIN PGP PRIVATE KEY BLOCK-----", "OpenPGP private key", "file"),
    (0, b"-----BEGIN", "PEM", "file"),
    (0, b"\x89PNG\r\n\x1a\n", "PNG image", "file"),
    (0, b"\xff\xd8\xff", "JPEG image", "file"),
    (0, b"GIF87a", "GIF image", "file"),
    (0, b"GIF89a", "GIF image", "file"),
    (0, b"%PDF-", "PDF document", "file"),
    (0, b"PK\x03\x04", "ZIP archive", "file"),
    (0, b"PK\x05\x06", "ZIP archive (empty)", "file"),
    (0, b"7z\xbc\xaf\x27\x1c", "7z archive", "file"),
    (0, b"Rar!\x1a\x07\x01\x00", "RAR5 archive", "file"),
    (0, b"Rar!\x1a\x07\x00", "RAR4 archive", "file"),
    (0, b"\x1f\x8b", "gzip", "compressed"),
    (0, b"BZh", "bzip2", "compressed"),
    (0, b"\xfd7zXZ\x00", "xz", "compressed"),
    (0, b"\x28\xb5\x2f\xfd", "zstd", "compressed"),
    (0, b"\x04\x22\x4d\x18", "lz4 frame", "compressed"),
    (0, b"SQLite format 3\x00", "SQLite database", "file"),
    (0, b"\x7fELF", "ELF executable", "exec"),
    (0, b"MZ", "DOS/Windows executable", "exec"),
    (0, b"\xca\xfe\xba\xbe", "Mach-O universal / Java class", "exec"),
    (0, b"\xcf\xfa\xed\xfe", "Mach-O executable", "exec"),
    (0, b"#!", "script (shebang)", "exec"),
    (0, b"ID3", "MP3 audio", "file"),
    (0, b"OggS", "Ogg media", "file"),
    (0, b"fLaC", "FLAC audio", "file"),
    (8, b"WAVE", "WAV audio", "file"),
    (8, b"AVI ", "AVI video", "file"),
    (8, b"WEBP", "WebP image", "file"),
    (4, b"ftyp", "ISO media (MP4/MOV/HEIC)", "file"),
    (0, b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1", "OLE2 (MS Office) document", "file"),
    (0, b"{\\rtf", "RTF document", "file"),
    (0, b"BM", "BMP image", "file"),
    (0, b"II*\x00", "TIFF image", "file"),
    (0, b"MM\x00*", "TIFF image", "file"),
    (0, b"\x00asm", "WebAssembly", "exec"),
    (0, b"KDBX", "KeePass database", "encrypted"),
    (0, b"\x03\xd9\xa2\x9a", "KeePass database", "encrypted"),
    (0, b"LUKS\xba\xbe", "LUKS volume header", "encrypted"),
    (0, b"VeraCrypt", "VeraCrypt (text marker)", "encrypted"),
]
PGP_TAGS = {1: "public-key encrypted session key", 3: "symmetric-key encrypted session key",
            9: "symmetrically encrypted data", 18: "encrypted+integrity protected data",
            20: "AEAD encrypted data", 8: "compressed data", 11: "literal data"}
PGP_ENCRYPTED_TAGS = {1, 3, 9, 18, 20}


# ----------------------------------------------------------------------------- statistics


def entropy(data: bytes) -> float:
    if not data:
        return 0.0
    c = np.bincount(np.frombuffer(data, np.uint8), minlength=256).astype(np.float64)
    p = c[c > 0] / len(data)
    return float(-(p * np.log2(p)).sum())


def uniformity_p(data: bytes) -> float:
    """Chi-square test of uniform bytes (Wilson-Hilferty approximation, 255 dof).

    Random and encrypted data give a p-value spread over (0, 1); structured data gives ~0.
    """
    n = len(data)
    if n == 0:
        return 0.0
    c = np.bincount(np.frombuffer(data, np.uint8), minlength=256).astype(np.float64)
    e = n / 256
    chi = float(((c - e) ** 2 / e).sum())
    k = 255.0
    z = ((chi / k) ** (1 / 3) - (1 - 2 / (9 * k))) / math.sqrt(2 / (9 * k))
    return 0.5 * math.erfc(z / math.sqrt(2))


def expected_random_entropy(n: int) -> float:
    """E[H] of n uniform random bytes (Miller-Madow bias), bits/byte."""
    if n <= 0:
        return 0.0
    k = 256 * (1 - (1 - 1 / 256) ** n)  # expected number of distinct byte values
    return max(0.0, math.log2(min(n, 256)) - (k - 1) / (2 * n * math.log(2)))


# ----------------------------------------------------------------------------- structure


def _pgp_header(data: bytes, pos: int = 0) -> tuple[int, int, int | None] | None:
    """(tag, body offset, body length or None for partial lengths) of the packet at pos."""
    if pos + 2 > len(data) or not data[pos] & 0x80:
        return None
    b = data[pos]
    if b & 0x40:  # new format
        tag, l0 = b & 0x3F, data[pos + 1]
        if l0 < 192:
            return tag, pos + 2, l0
        if l0 < 224:
            if pos + 3 > len(data):
                return None
            return tag, pos + 3, ((l0 - 192) << 8) + data[pos + 2] + 192
        if l0 == 255:
            if pos + 6 > len(data):
                return None
            return tag, pos + 6, int.from_bytes(data[pos + 2 : pos + 6], "big")
        return tag, pos + 2, None  # partial body length
    tag, lt = (b >> 2) & 0x0F, b & 3
    s = {0: 1, 1: 2, 2: 4, 3: 0}[lt]
    if pos + 1 + s > len(data):
        return None
    return tag, pos + 1 + s, int.from_bytes(data[pos + 1 : pos + 1 + s], "big") if s else None


def _pgp(data: bytes) -> dict | None:
    """OpenPGP (RFC 9580) message, checked over two packets so random bytes do not pass.

    Encrypted: a session-key packet (tag 3 symmetric or 1 public-key) with a valid version and
    algorithm, then another session-key packet or the encrypted data (tag 9, 18 or 20).
    Unencrypted: a literal-data packet (tag 11) whose header fields fit.
    """
    first = _pgp_header(data)
    if first is None:
        return None
    tag, at, ln = first
    body = data[at:]
    if tag in (1, 3):
        if ln is None or at + ln > len(data) or ln < 4:
            return None
        if tag == 3 and not (body[0] in (4, 5, 6) and 1 <= body[1] <= 13):
            return None
        if tag == 1 and body[0] not in (3, 6):
            return None
        nxt = _pgp_header(data, at + ln)
        if nxt is None or nxt[0] not in (1, 3, 9, 18, 20):
            return None
        if nxt[0] == 18 and nxt[1] < len(data) and data[nxt[1]] not in (1, 2):
            return None
        return {"tag": tag, "packet": PGP_TAGS[tag], "encrypted": True,
                "next_packet": PGP_TAGS.get(nxt[0], str(nxt[0]))}
    if tag == 11 and ln is not None and at + ln <= len(data) and len(body) >= 6:
        fmt, nlen = chr(body[0]), body[1]
        if fmt in "btu8l1" and 2 + nlen + 4 <= ln:
            return {"tag": 11, "packet": PGP_TAGS[11], "encrypted": False}
    return None


def _zip_info(data: bytes) -> dict:
    """Encryption flag of the first local file header (bit 0; AES uses method 99)."""
    if len(data) < 30:
        return {}
    flags = int.from_bytes(data[6:8], "little")
    method = int.from_bytes(data[8:10], "little")
    nlen = int.from_bytes(data[26:28], "little")
    name = data[30 : 30 + nlen].decode("cp437", "replace")
    return {"encrypted": bool(flags & 1) or method == 99, "method": method, "first_name": name}


def _rar_info(data: bytes, v5: bool) -> dict:
    if v5:  # after the 8-byte signature: CRC32, vint size, vint type; type 4 = encryption header
        pos = 12
        for _ in range(2):  # skip header size, read type
            val, shift = 0, 0
            while pos < len(data):
                b = data[pos]
                pos += 1
                val |= (b & 0x7F) << shift
                shift += 7
                if not b & 0x80:
                    break
            htype = val
        return {"encrypted": htype == 4}
    flags = int.from_bytes(data[10:12], "little") if len(data) > 12 else 0
    return {"encrypted": bool(flags & 0x80)}  # MHD_PASSWORD: block headers encrypted


def _weak_magic_fails(name: str, data: bytes) -> bool:
    """Extra checks for magics of 2-3 bytes, which random bytes hit too often."""
    if name == "DOS/Windows executable":
        if len(data) < 64:
            return True
        pe = int.from_bytes(data[0x3C:0x40], "little")
        return data[pe : pe + 4] != b"PE\0\0"
    if name == "BMP image":
        return len(data) < 26 or data[6:10] != b"\0\0\0\0" or \
            int.from_bytes(data[10:14], "little") not in range(26, 1 << 20)
    if name == "script (shebang)":
        line = data[2:].split(b"\n", 1)[0]
        return not data.startswith(b"#!/") or len(line) > 200 or \
            not all(32 <= c < 127 for c in line)
    if name == "gzip":
        return len(data) < 10 or data[2] != 8
    if name == "bzip2":
        return data[3:4] not in [bytes([c]) for c in b"123456789"] or data[4:10] != b"1AY&SY"
    if name == "MP3 audio":
        return len(data) < 10 or data[3] > 4
    if name == "JPEG image":
        return len(data) < 4 or data[3] < 0xC0
    return False


def detect_magic(data: bytes) -> dict | None:
    for off, magic, name, cat in MAGIC:
        if data[off : off + len(magic)] == magic:
            if _weak_magic_fails(name, data):
                continue
            d = {"type": name, "category": cat}
            if name.startswith("ZIP"):
                d.update(_zip_info(data))
                if d.get("encrypted"):
                    d["category"] = "encrypted"
            elif name.startswith("RAR"):
                d.update(_rar_info(data, name.startswith("RAR5")))
                if d.get("encrypted"):
                    d["category"] = "encrypted"
            elif name.startswith("7z"):
                d["note"] = "7z may hide its headers when encrypted; not decided here"
            return d
    pgp = _pgp(data)
    if pgp:
        return {"type": f"OpenPGP ({pgp['packet']})", "category":
                "encrypted" if pgp["encrypted"] else "file", **pgp}
    if len(data) >= 2 and data[0] == 0x78 and (data[0] << 8 | data[1]) % 31 == 0:
        return {"type": "zlib stream", "category": "compressed"}
    return None


def _decompress(data: bytes, kind: str) -> bytes | None:
    try:
        if kind in ("gzip", "zlib stream"):
            d = zlib.decompressobj(16 + zlib.MAX_WBITS if kind == "gzip" else zlib.MAX_WBITS)
            out = d.decompress(data, MAX_DECOMPRESSED)
        elif kind == "bzip2":
            out = bz2.BZ2Decompressor().decompress(data, MAX_DECOMPRESSED)
        elif kind == "xz":
            out = lzma.LZMADecompressor().decompress(data, MAX_DECOMPRESSED)
        else:
            return None
    except (OSError, EOFError, ValueError, zlib.error, lzma.LZMAError):
        return None
    return out


def text_info(data: bytes) -> dict | None:
    """Encoding and printable ratio when the bytes read as text, else None."""
    if not data:
        return None
    for enc, cut in (("utf-8", 3), ("utf-16", 1)):
        if enc == "utf-16" and not (data[:2] in (b"\xff\xfe", b"\xfe\xff") or
                                    (len(data) >= 8 and data[1::2].count(0) > 0.8 * len(data) / 2)):
            continue
        for trim in range(cut + 1):  # a cut-off last character is fine
            try:
                s = data[: len(data) - trim].decode(enc)
                break
            except UnicodeDecodeError:
                s = None
        if s is None or not s:
            continue
        good = sum(ch.isprintable() or ch in "\t\r\n\f" for ch in s)
        ratio = good / len(s)
        if ratio >= 0.95:
            return {"encoding": enc, "printable_ratio": round(ratio, 4), "chars": len(s)}
    return None


_B64 = re.compile(rb"^[A-Za-z0-9+/=\r\n]+$")
_HEX = re.compile(rb"^[0-9A-Fa-f\r\n]+$")


def _unwrap_text(data: bytes) -> tuple[str, bytes] | None:
    """Base64 / hex encoded binary (common wrapping for encrypted blobs)."""
    s = data.strip()
    if len(s) < 24:
        return None
    if _HEX.match(s) and len(s.replace(b"\n", b"").replace(b"\r", b"")) % 2 == 0:
        try:
            return "hex", binascii.unhexlify(re.sub(rb"\s", b"", s))
        except binascii.Error:
            return None
    if _B64.match(s):
        try:
            return "base64", base64.b64decode(re.sub(rb"\s", b"", s), validate=True)
        except binascii.Error:
            return None
    return None


# ----------------------------------------------------------------------------- verdict


def characterise(data: bytes, depth: int = 0) -> dict:
    n = len(data)
    r: dict = {"size": n, "sha256": hashlib.sha256(data).hexdigest()}
    if n == 0:
        return {**r, "verdict": "empty"}
    r["entropy"] = round(entropy(data), 4)
    r["entropy_expected_random"] = round(expected_random_entropy(n), 4)
    r["uniformity_p"] = round(uniformity_p(data), 6)
    m = detect_magic(data)
    if m:
        r["magic"] = m
        if m["category"] == "encrypted":
            return {**r, "verdict": "encrypted", "container": m["type"]}
        if m["category"] == "compressed":
            inner = _decompress(data, m["type"])
            if inner is not None and depth < MAX_DEPTH:
                r["inner"] = characterise(inner, depth + 1)
                return {**r, "verdict": "compressed", "container": m["type"]}
            r["note"] = "compression magic, but it does not decompress"
        else:
            return {**r, "verdict": "known file type", "container": m["type"]}
    t = text_info(data)
    if t:
        r["text"] = t
        w = _unwrap_text(data)
        if w and depth < MAX_DEPTH:
            inner = characterise(w[1], depth + 1)
            if inner["verdict"] in ("encrypted", "known file type", "compressed"):
                return {**r, "wrapping": w[0], "inner": inner, "verdict": inner["verdict"],
                        "container": f"{w[0]}: {inner.get('container', '')}".strip(": ")}
        return {**r, "verdict": "plain text"}
    # raw compressed data without a header (deflate): try, it is cheap and bounded
    try:
        d = zlib.decompressobj(-zlib.MAX_WBITS)
        raw = d.decompress(data, MAX_DECOMPRESSED)
        if d.eof and len(raw) > n and depth < MAX_DEPTH:
            inner = characterise(raw, depth + 1)
            if inner["verdict"] in ("plain text", "known file type"):
                return {**r, "inner": inner, "verdict": "compressed", "container": "raw deflate"}
    except zlib.error:
        pass
    if n >= 64 and r["uniformity_p"] > 1e-4:
        return {**r, "verdict": "probably encrypted",
                "note": "high entropy, no structure: encrypted, random or noise"}
    if n < 64:
        return {**r, "verdict": "unknown", "note": "too short to judge"}
    return {**r, "verdict": "unknown"}


def is_structured(c: dict) -> bool:
    """True when the verdict rests on structure (not merely on high entropy)."""
    return c.get("verdict") in ("plain text", "known file type", "compressed", "encrypted")


# ----------------------------------------------------------------------------- show


def escape_text(s: str, limit: int = PREVIEW_CHARS) -> str:
    out = []
    for ch in s[:limit]:
        if ch in "\n\t":
            out.append(ch)
        elif ch.isprintable():
            out.append(ch)
        else:
            out.append(ch.encode("unicode_escape").decode("ascii"))
    more = len(s) - limit
    return "".join(out) + (f"\n... ({more} more characters)" if more > 0 else "")


def hexdump(data: bytes, limit: int = HEX_BYTES) -> str:
    lines = []
    for off in range(0, min(len(data), limit), 16):
        chunk = data[off : off + 16]
        hx = " ".join(f"{b:02x}" for b in chunk)
        asc = "".join(chr(b) if 32 <= b < 127 else "." for b in chunk)
        lines.append(f"{off:08x}  {hx:<47}  |{asc}|")
    if len(data) > limit:
        lines.append(f"... ({len(data) - limit} more bytes)")
    return "\n".join(lines)


def show(data: bytes, c: dict | None = None) -> str:
    """Human-readable, safe rendering: verdict, preview of text, hex dump. Never decodes media."""
    c = c or characterise(data)
    head = [f"{c['size']} bytes, verdict: {c['verdict']}"
            + (f" ({c['container']})" if c.get("container") else "")
            + f", entropy {c.get('entropy', 0):.2f} bits/byte"]
    if c.get("magic", {}).get("first_name"):
        head.append(f"  first member: {escape_text(c['magic']['first_name'], 120)}")
    inner = c.get("inner")
    while inner:
        head.append(f"  inside: {inner['size']} bytes, {inner['verdict']}"
                    + (f" ({inner['container']})" if inner.get("container") else ""))
        if inner["verdict"] == "plain text" and "text" in inner:
            break
        inner = inner.get("inner")
    text_src = None
    if c.get("verdict") == "plain text":
        text_src = data
    elif c.get("inner", {}).get("verdict") == "plain text" and c.get("container") in (
            "gzip", "zlib stream", "bzip2", "xz", "raw deflate"):
        text_src = _decompress(data, c["container"]) if c["container"] != "raw deflate" else \
            zlib.decompressobj(-zlib.MAX_WBITS).decompress(data, MAX_DECOMPRESSED)
    if text_src is not None:
        head.append("--- text preview (escaped, truncated) ---")
        head.append(escape_text(text_src.decode("utf-8", "replace")))
    head.append("--- hex dump ---")
    head.append(hexdump(data))
    return "\n".join(head)


def quarantine(data: bytes, folder: Path, meta: dict) -> Path:
    """Write extracted bytes as <sha256>.bin (mode 0600) plus <sha256>.json; never opened."""
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(folder, 0o700)
    h = hashlib.sha256(data).hexdigest()
    p = folder / f"{h}.bin"
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    (folder / f"{h}.json").write_text(json.dumps(meta, indent=1, default=str))
    os.chmod(folder / f"{h}.json", 0o600)
    return p
