"""jsteg (lukechampine, v1.1.0) extraction: keyless and sequential.

jsteg hides each message bit in the least significant bit of a luminance AC coefficient with
|c| >= 2, in the order the encoder writes them (MCU by MCU, zig-zag inside a block), LSB of
each message byte first. The ``jsteg`` command prefixes the message with the 5-byte magic
"jsteg" and a 32-bit little-endian length. Everything is readable without any secret: a file
whose first bytes decode to that magic carries a jsteg message (2^-40 by chance).

The library itself (``jsteg.Hide``) has no header; for such files only the raw LSB stream is
available and its meaning must come from characterisation.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

MAGIC = b"jsteg"
ZIGZAG = np.array([  # zig-zag position -> natural (row-major) index
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27,
    20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63])


def luma_blocks_in_scan_order(path) -> np.ndarray:
    """Luminance blocks (N, 64, natural order) in the order a baseline encoder writes them,
    including the dummy blocks that pad the last MCU column/row (jsteg uses them too)."""
    import jpeglib

    j = jpeglib.read_dct(str(path))
    y = np.asarray(j.Y)
    samp = np.asarray(j.samp_factor)  # rows (v, h), jpeglib's order
    if j.Cb is None or len(samp) == 1:  # single-component scan: raster order, no padding
        return y.reshape(-1, 64)
    v, h = int(samp[0][0]), int(samp[0][1])
    vmax, hmax = int(samp[:, 0].max()), int(samp[:, 1].max())
    mcux, mcuy = -(-j.width // (8 * hmax)), -(-j.height // (8 * vmax))
    need_h, need_w = mcuy * v, mcux * h
    if y.shape[0] < need_h or y.shape[1] < need_w:
        # libjpeg readers drop the padding blocks: decode the scan ourselves
        from . import jpegdecode

        y = jpegdecode.decode(Path(path).read_bytes())["blocks"][0].reshape(need_h, need_w, 8, 8)
    y = y[:need_h, :need_w]
    # (mcuy, v, mcux, h, 8, 8) -> MCU row, MCU col, block row, block col
    return y.reshape(mcuy, v, mcux, h, 8, 8).transpose(0, 2, 1, 3, 4, 5).reshape(-1, 64)


def lsb_stream(path) -> np.ndarray:
    """All carrier bits (uint8 0/1) of a file, in jsteg's order."""
    blocks = luma_blocks_in_scan_order(path)
    ac = blocks[:, ZIGZAG[1:]].reshape(-1).astype(np.int32)
    ac = ac[np.abs(ac) >= 2]
    return (np.abs(ac) & 1).astype(np.uint8)


def to_bytes(bits: np.ndarray) -> bytes:
    n = len(bits) // 8 * 8
    return np.packbits(bits[:n], bitorder="little").tobytes()


def extract(path, max_bytes: int = 64 << 20) -> dict:
    """{'found': bool, 'data': bytes | None, 'declared': int | None, 'capacity': int, ...}"""
    bits = lsb_stream(path)
    cap = len(bits) // 8
    head = to_bytes(bits[: 9 * 8])
    res = {"tool": "jsteg", "capacity_bytes": cap, "found": False, "data": None,
           "declared_bytes": None, "header": "jsteg-cli"}
    if len(head) < 9 or head[:5] != MAGIC:
        return res
    n = int.from_bytes(head[5:9], "little")
    res["declared_bytes"] = n
    if n > cap - 9 or n > max_bytes:
        res["note"] = "magic present but the declared length exceeds the capacity"
        return res
    res["found"] = True
    res["data"] = to_bytes(bits[: (9 + n) * 8])[9:]
    return res
