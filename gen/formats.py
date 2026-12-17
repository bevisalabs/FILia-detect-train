"""Small, dependency-free writers for the file formats the generators need.

Everything here is deterministic: the same arguments give the same bytes on every machine
and Python version (no timestamps, no host names, no dictionary-order surprises). Nothing
here writes executable code; "program" headers are inert stubs (see ``elf_stub``).
"""

from __future__ import annotations

import gzip
import io
import struct
import tarfile
import zipfile
import zlib

# --------------------------------------------------------------------------- JPEG

# ITU T.81 Annex K, table K.3: the standard luminance DC table.
STD_DC_BITS = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0]
STD_DC_VALS = list(range(12))
# A small AC table: only EOB (0x00) and one more symbol, two codes of length 2.
MINI_AC_BITS = [0, 2] + [0] * 14
MINI_AC_VALS = [0x00, 0x01]


def _codes(bits: list[int], vals: list[int]) -> dict[int, tuple[int, int]]:
    """Canonical Huffman codes: symbol -> (code, length)."""
    out, code, k = {}, 0, 0
    for length in range(1, 17):
        for _ in range(bits[length - 1]):
            out[vals[k]] = (code, length)
            code += 1
            k += 1
        code <<= 1
    return out


class _BitWriter:
    def __init__(self) -> None:
        self.out = bytearray()
        self.acc = 0
        self.n = 0

    def put(self, code: int, length: int) -> None:
        for i in range(length - 1, -1, -1):
            self.acc = (self.acc << 1) | ((code >> i) & 1)
            self.n += 1
            if self.n == 8:
                self.out.append(self.acc)
                if self.acc == 0xFF:
                    self.out.append(0x00)  # byte stuffing
                self.acc = 0
                self.n = 0

    def flush(self) -> bytes:
        while self.n:
            self.put(1, 1)  # pad with 1 bits
        return bytes(self.out)


def seg(marker: int, payload: bytes) -> bytes:
    """A JPEG marker segment; the length field covers itself and the payload."""
    return struct.pack(">BBH", 0xFF, marker, len(payload) + 2) + payload


def exif_app1(description: str | bytes) -> bytes:
    """APP1 Exif with one IFD0 entry: ImageDescription (ASCII)."""
    text = description.encode("utf-8") if isinstance(description, str) else description
    text = text + b"\0"
    ifd_off = 8
    n = 1
    data_off = ifd_off + 2 + n * 12 + 4
    tiff = b"II*\0" + struct.pack("<I", ifd_off)
    tiff += struct.pack("<H", n)
    if len(text) <= 4:
        tiff += struct.pack("<HHI", 0x010E, 2, len(text)) + text.ljust(4, b"\0")
    else:
        tiff += struct.pack("<HHII", 0x010E, 2, len(text), data_off)
    tiff += struct.pack("<I", 0)
    if len(text) > 4:
        tiff += text
    return seg(0xE1, b"Exif\0\0" + tiff)


def jpeg(
    width: int = 32,
    height: int = 32,
    seed_dc: list[int] | None = None,
    quant: list[int] | None = None,
    dc_bits: list[int] | None = None,
    dc_vals: list[int] | None = None,
    ac_bits: list[int] | None = None,
    ac_vals: list[int] | None = None,
    extra_segments: bytes = b"",
    scan_suffix: bytes = b"",
    sof_width: int | None = None,
    sof_height: int | None = None,
    precision: int = 8,
    eoi: bool = True,
) -> bytes:
    """A baseline grayscale JPEG whose blocks carry only a DC value (flat 8x8 tiles).

    The coded data really decodes: every block is a DC difference and an EOB. The
    ``dc_*``/``ac_*``/``quant``/``sof_*`` arguments let the generators write tables and
    headers no encoder writes; the coding itself always uses the valid tables.
    """
    bw, bh = (width + 7) // 8, (height + 7) // 8
    nblocks = bw * bh
    dcs = seed_dc if seed_dc is not None else [((i * 37) % 21) - 10 for i in range(nblocks)]
    dc_codes = _codes(STD_DC_BITS, STD_DC_VALS)
    ac_codes = _codes(MINI_AC_BITS, MINI_AC_VALS)
    w = _BitWriter()
    prev = 0
    for i in range(nblocks):
        diff = dcs[i % len(dcs)] - prev
        prev += diff
        s = abs(diff).bit_length()
        code, length = dc_codes[s]
        w.put(code, length)
        if s:
            w.put(diff if diff > 0 else diff + (1 << s) - 1, s)
        code, length = ac_codes[0x00]  # EOB
        w.put(code, length)
    scan = w.flush()
    q = quant if quant is not None else [1 + (i % 16) for i in range(64)]
    dqt = seg(0xDB, bytes([0x00]) + bytes(q))
    sof = seg(
        0xC0,
        struct.pack(
            ">BHHB", precision, sof_height if sof_height is not None else height,
            sof_width if sof_width is not None else width, 1,
        ) + bytes([1, 0x11, 0]),
    )
    dht = seg(0xC4, bytes([0x00]) + bytes(dc_bits or STD_DC_BITS) + bytes(dc_vals or STD_DC_VALS))
    dht += seg(0xC4, bytes([0x10]) + bytes(ac_bits or MINI_AC_BITS) + bytes(ac_vals or MINI_AC_VALS))
    sos = seg(0xDA, bytes([1, 1, 0x00, 0, 63, 0]))
    app0 = seg(0xE0, b"JFIF\0" + bytes([1, 1, 0, 0, 1, 0, 1, 0, 0]))
    out = b"\xff\xd8" + app0 + extra_segments + dqt + sof + dht + sos + scan + scan_suffix
    if eoi:
        out += b"\xff\xd9"
    return out


# --------------------------------------------------------------------------- PNG


def png_chunk(kind: bytes, data: bytes, crc: int | None = None) -> bytes:
    c = zlib.crc32(kind + data) & 0xFFFFFFFF if crc is None else crc
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", c)


def png(
    width: int = 16,
    height: int = 16,
    seed: int = 0,
    bit_depth: int = 8,
    color_type: int = 2,
    ihdr_override: bytes | None = None,
    text: list[tuple[bytes, bytes]] | None = None,
    bad_text_crc: bool = False,
    filter_byte: int = 0,
    extra_rows: int = 0,
    after_zlib: bytes = b"",
    chunks_before_idat: bytes = b"",
    iend: bool = True,
) -> bytes:
    """An RGB (or gray) PNG with a deterministic gradient."""
    channels = {0: 1, 2: 3, 6: 4}.get(color_type, 3)
    rows = []
    for y in range(height + extra_rows):
        row = bytes(((x * 7 + y * 13 + seed * 31 + c * 5) & 0xFF)
                    for x in range(width) for c in range(channels))
        f = filter_byte if y == 0 else 0
        rows.append(bytes([f]) + row)
    raw = b"".join(rows)
    idat = zlib.compress(raw, 9) + after_zlib
    ihdr = ihdr_override or struct.pack(">IIBBBBB", width, height, bit_depth, color_type, 0, 0, 0)
    out = b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", ihdr)
    for k, v in text or []:
        data = k + b"\0" + v
        out += png_chunk(b"tEXt", data, crc=0x12345678 if bad_text_crc else None)
    out += chunks_before_idat
    out += png_chunk(b"IDAT", idat)
    if iend:
        out += png_chunk(b"IEND", b"")
    return out


# --------------------------------------------------------------------------- GIF


def gif(comment: bytes | None = None) -> bytes:
    """A 1x1 GIF89a, optionally with a comment extension."""
    out = b"GIF89a" + struct.pack("<HHBBB", 1, 1, 0x80, 0, 0) + b"\x00\x00\x00\xff\xff\xff"
    if comment is not None:
        out += b"\x21\xfe"
        for i in range(0, len(comment), 255):
            part = comment[i:i + 255]
            out += bytes([len(part)]) + part
        out += b"\x00"
    out += b"\x2c" + struct.pack("<HHHHB", 0, 0, 1, 1, 0)
    out += b"\x02\x02\x44\x01\x00"  # LZW min code size 2, one sub-block, terminator
    out += b"\x3b"
    return out


# --------------------------------------------------------------------------- PDF


def pdf(objects: list[bytes], root: int = 1, version: str = "1.7", trailer_extra: bytes = b"",
        header_comment: bytes = b"%\xe2\xe3\xcf\xd3\n") -> bytes:
    """A PDF with a classic cross-reference table. ``objects[i]`` is object ``i + 1``
    (without the ``n 0 obj``/``endobj`` wrapper)."""
    out = bytearray(f"%PDF-{version}\n".encode() + header_comment)
    offsets = []
    for i, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root {root} 0 R ".encode() + trailer_extra
    out += f">>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


def pdf_stream(dict_body: bytes, data: bytes, flate: bool = False) -> bytes:
    if flate:
        data = zlib.compress(data, 9)
        dict_body += b" /Filter /FlateDecode"
    return b"<< " + dict_body + b" /Length " + str(len(data)).encode() + b" >>\nstream\n" + data + b"\nendstream"


def pdf_page_objects(first: int, text: bytes = b"corpus test page") -> list[bytes]:
    """Catalog-independent page tree at objects first..first+2: Pages, Page, Contents."""
    content = b"BT /F1 12 Tf 72 720 Td (" + text + b") Tj ET"
    return [
        f"<< /Type /Pages /Kids [{first + 1} 0 R] /Count 1 >>".encode(),
        f"<< /Type /Page /Parent {first} 0 R /MediaBox [0 0 612 792] /Contents {first + 2} 0 R >>".encode(),
        pdf_stream(b"", content),
    ]


def pdf_with_objstm(plain: list[bytes], hidden: list[bytes], root: int = 1) -> bytes:
    """A PDF 1.5 file: ``plain`` objects (1..n) written normally, ``hidden`` objects
    (n+1..n+m) only inside a compressed object stream, indexed by a cross-reference stream."""
    n, m = len(plain), len(hidden)
    out = bytearray(b"%PDF-1.5\n%\xe2\xe3\xcf\xd3\n")
    entries: list[tuple[int, int, int]] = [(0, 0, 65535)]
    for i, body in enumerate(plain, 1):
        entries.append((1, len(out), 0))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    # object stream
    header, data = [], b""
    for k, body in enumerate(hidden):
        header.append(f"{n + 1 + k} {len(data)}")
        data += body + b"\n"
    head = (" ".join(header) + "\n").encode()
    objstm_num = n + m + 1
    for k in range(m):
        entries.append((2, objstm_num, k))
    entries.append((1, len(out), 0))
    out += f"{objstm_num} 0 obj\n".encode()
    out += pdf_stream(f"/Type /ObjStm /N {m} /First {len(head)}".encode(), head + data, flate=True)
    out += b"\nendobj\n"
    xref_num = objstm_num + 1
    entries.append((1, len(out), 0))
    rows = b"".join(struct.pack(">BIH", t, a, b) for t, a, b in entries)
    xref_off = len(out)
    out += f"{xref_num} 0 obj\n".encode()
    out += pdf_stream(
        f"/Type /XRef /Size {xref_num + 1} /W [1 4 2] /Root {root} 0 R".encode(), rows, flate=True)
    out += f"\nendobj\nstartxref\n{xref_off}\n%%EOF\n".encode()
    return bytes(out)


# --------------------------------------------------------------------------- MP4


def box(kind: bytes, payload: bytes, size: int | None = None) -> bytes:
    return struct.pack(">I", size if size is not None else len(payload) + 8) + kind + payload


def full_box(kind: bytes, version: int, flags: int, payload: bytes) -> bytes:
    return box(kind, struct.pack(">I", (version << 24) | flags) + payload)


# x264, 64x64, High profile (the vectors FILia's own tests use)
H264_SPS = bytes([0x67, 0x64, 0x00, 0x0A, 0xAC, 0xD9, 0x44, 0x26, 0xC0, 0x44, 0x00, 0x00, 0x03,
                  0x00, 0x04, 0x00, 0x00, 0x03, 0x00, 0x28, 0x3C, 0x48, 0x96, 0x58])
H264_PPS = bytes([0x68, 0xEB, 0xE3, 0xCB, 0x22, 0xC0])


def avcc(sps: bytes = H264_SPS, pps: bytes = H264_PPS, version: int = 1, length_byte: int = 0xFF) -> bytes:
    v = bytes([version, sps[1], sps[2], sps[3], length_byte, 0xE1])
    v += struct.pack(">H", len(sps)) + sps + b"\x01" + struct.pack(">H", len(pps)) + pps
    return v


def mp4(avcc_payload: bytes | None = None, mdat: bytes = b"\x00" * 64, extra_moov: bytes = b"",
        mdat_size: int | None = None, trailing: bytes = b"") -> bytes:
    """A minimal MP4 with one H.264 video track description (no real frames)."""
    ftyp = box(b"ftyp", b"isom" + struct.pack(">I", 512) + b"isomiso2avc1mp41")
    mvhd = full_box(b"mvhd", 0, 0, struct.pack(">IIII", 0, 0, 1000, 0) + struct.pack(">IH", 0x00010000, 0x0100)
                    + b"\0" * 10 + struct.pack(">9I", 0x00010000, 0, 0, 0, 0x00010000, 0, 0, 0, 0x40000000)
                    + b"\0" * 24 + struct.pack(">I", 2))
    tkhd = full_box(b"tkhd", 0, 3, struct.pack(">IIIII", 0, 0, 1, 0, 0) + b"\0" * 8 + struct.pack(">HHHH", 0, 0, 0, 0)
                    + struct.pack(">9I", 0x00010000, 0, 0, 0, 0x00010000, 0, 0, 0, 0x40000000)
                    + struct.pack(">II", 64 << 16, 64 << 16))
    mdhd = full_box(b"mdhd", 0, 0, struct.pack(">IIII", 0, 0, 1000, 0) + struct.pack(">HH", 0x55C4, 0))
    hdlr = full_box(b"hdlr", 0, 0, struct.pack(">I", 0) + b"vide" + b"\0" * 12 + b"VideoHandler\0")
    visual = (b"\0" * 6 + struct.pack(">H", 1) + b"\0" * 16 + struct.pack(">HH", 64, 64)
              + struct.pack(">II", 0x00480000, 0x00480000) + b"\0" * 4 + struct.pack(">H", 1)
              + b"\0" * 32 + struct.pack(">Hh", 0x18, -1))
    assert len(visual) == 78
    avc1 = box(b"avc1", visual + box(b"avcC", avcc_payload if avcc_payload is not None else avcc()))
    stsd = full_box(b"stsd", 0, 0, struct.pack(">I", 1) + avc1)
    stbl = box(b"stbl", stsd + full_box(b"stts", 0, 0, struct.pack(">I", 0))
               + full_box(b"stsc", 0, 0, struct.pack(">I", 0)) + full_box(b"stsz", 0, 0, struct.pack(">II", 0, 0))
               + full_box(b"stco", 0, 0, struct.pack(">I", 0)))
    dinf = box(b"dinf", full_box(b"dref", 0, 0, struct.pack(">I", 1) + full_box(b"url ", 0, 1, b"")))
    minf = box(b"minf", full_box(b"vmhd", 0, 1, b"\0" * 8) + dinf + stbl)
    mdia = box(b"mdia", mdhd + hdlr + minf)
    trak = box(b"trak", tkhd + mdia)
    moov = box(b"moov", mvhd + trak + extra_moov)
    return ftyp + moov + box(b"mdat", mdat, size=mdat_size) + trailing


# --------------------------------------------------------------------------- archives

ZIP_DATE = (2020, 1, 1, 0, 0, 0)


def zip_bytes(entries: list[tuple[str, bytes]] | list[tuple], prefix: bytes = b"",
              compression: int = zipfile.ZIP_DEFLATED) -> bytes:
    """A ZIP file. Entries: (name, data) or (name, data, {"symlink": True, "mode": 0o644}).

    Names are written exactly as given (``../x``, ``/etc/x``, backslashes): this is how
    the traversal samples are made. With ``prefix`` the archive is written after those
    bytes with offsets that count them (a self-consistent polyglot)."""
    buf = io.BytesIO()
    buf.write(prefix)
    with zipfile.ZipFile(buf, "a" if prefix else "w", compression=compression) as z:
        for e in entries:
            name, data = e[0], e[1]
            opts = e[2] if len(e) > 2 else {}
            zi = zipfile.ZipInfo(name, date_time=ZIP_DATE)
            zi.compress_type = compression
            zi.create_system = 3
            if opts.get("symlink"):
                zi.external_attr = (0o120777 << 16)
            else:
                zi.external_attr = (opts.get("mode", 0o644) | 0o100000) << 16
            # ZipInfo turns os.sep into "/" only; keep the name byte-exact otherwise
            zi.filename = name
            z.writestr(zi, data)
    return buf.getvalue()


def tar_bytes(entries: list[tuple], gz: bool = False) -> bytes:
    """A tar file. Entries: (name, data) for files, (name, target, "sym"|"hard") for links,
    (name, None, "dir") for folders. Deterministic headers (mtime 0, uid/gid 0)."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.GNU_FORMAT) as t:
        for e in entries:
            ti = tarfile.TarInfo(e[0])
            ti.mtime = 0
            ti.uid = ti.gid = 0
            ti.uname = ti.gname = ""
            kind = e[2] if len(e) > 2 else "file"
            if kind == "sym":
                ti.type = tarfile.SYMTYPE
                ti.linkname = e[1]
                t.addfile(ti)
            elif kind == "hard":
                ti.type = tarfile.LNKTYPE
                ti.linkname = e[1]
                t.addfile(ti)
            elif kind == "dir":
                ti.type = tarfile.DIRTYPE
                ti.mode = 0o755
                t.addfile(ti)
            else:
                ti.size = len(e[1])
                ti.mode = 0o644
                t.addfile(ti, io.BytesIO(e[1]))
    raw = buf.getvalue()
    return gzip_bytes(raw) if gz else raw


def gzip_bytes(data: bytes, name: str = "") -> bytes:
    buf = io.BytesIO()
    with gzip.GzipFile(filename=name, mode="wb", fileobj=buf, mtime=0, compresslevel=9) as g:
        g.write(data)
    return buf.getvalue()


def zip_bomb_flat(unpacked_bytes: int, members: int = 1) -> bytes:
    """A ZIP whose members are long runs of zeros, compressed by deflate (~1000:1).

    Streams the compression so the generator never holds the unpacked data."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for k in range(members):
            zi = zipfile.ZipInfo(f"zeros-{k:02d}.bin", date_time=ZIP_DATE)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o100644 << 16
            with z.open(zi, "w", force_zip64=unpacked_bytes > 0x7FFFFFFF) as f:
                chunk = b"\0" * (1 << 20)
                left = unpacked_bytes // members
                while left > 0:
                    f.write(chunk[: min(left, len(chunk))])
                    left -= len(chunk)
    return buf.getvalue()


def gzip_bomb(unpacked_bytes: int) -> bytes:
    comp = zlib.compressobj(9, zlib.DEFLATED, 31)
    out = bytearray()
    chunk = b"\0" * (1 << 20)
    left = unpacked_bytes
    while left > 0:
        out += comp.compress(chunk[: min(left, len(chunk))])
        left -= len(chunk)
    out += comp.flush()
    # fixed header: zlib's gzip wrapper writes mtime 0 and OS 3 (unix) already
    return bytes(out)


# --------------------------------------------------------------------------- inert "program" stubs


def elf_stub() -> bytes:
    """An ELF64 header with no program headers and no code: recognisable, does nothing."""
    e_ident = b"\x7fELF" + bytes([2, 1, 1, 0]) + b"\0" * 8
    return e_ident + struct.pack("<HHIQQQIHHHHHH", 2, 0x3E, 1, 0, 0, 0, 0, 64, 0, 0, 0, 0, 0)


def pe_stub() -> bytes:
    """An MZ/PE header with zero sections: recognisable, cannot run anything."""
    dos = bytearray(b"MZ" + b"\0" * 58 + struct.pack("<I", 64))
    pe = b"PE\0\0" + struct.pack("<HHIIIHH", 0x8664, 0, 0, 0, 0, 0, 0x0022)
    return bytes(dos) + pe


def macho_stub() -> bytes:
    return struct.pack("<IiiIIII", 0xFEEDFACF, 0x01000007, 3, 2, 0, 0, 0) + b"\0" * 4
