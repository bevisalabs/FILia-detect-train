"""Minimal baseline (sequential Huffman) JPEG coefficient decoder, MCU padding included.

libjpeg-based readers hand back each component's blocks cropped to the image; an encoder
still codes the dummy blocks that fill the last MCU column and row, and jsteg hides message
bits there too. This decoder keeps them: it returns, per component, all blocks of the scan in
MCU-padded geometry, natural (row-major) coefficient order. Pure Python, about a second per
megapixel; only for files whose size is not a multiple of the MCU. Progressive and
arithmetic-coded files raise ``ValueError``.
"""

from __future__ import annotations

import numpy as np

from .jsteg import ZIGZAG


class _Huff:
    def __init__(self, counts: bytes, symbols: bytes):
        # 16-bit lookup: prefix -> (code length, symbol)
        self.table = [(0, 0)] * 65536
        code, k = 0, 0
        for length in range(1, 17):
            for _ in range(counts[length - 1]):
                if k >= len(symbols):
                    raise ValueError("bad Huffman table")
                sym = symbols[k]
                k += 1
                lo = code << (16 - length)
                hi = lo + (1 << (16 - length))
                if hi > 65536:
                    raise ValueError("over-subscribed Huffman table")
                entry = (length, sym)
                for i in range(lo, hi):
                    self.table[i] = entry
                code += 1
            code <<= 1


class _Bits:
    def __init__(self, data: bytes):
        self.d = data + b"\x00\x00\x00"
        self.p = 0

    def peek16(self) -> int:
        i = self.p >> 3
        d = self.d
        w = (d[i] << 16) | (d[i + 1] << 8) | d[i + 2]
        return (w >> (8 - (self.p & 7))) & 0xFFFF

    def get(self, n: int) -> int:
        if n == 0:
            return 0
        v = self.peek16() >> (16 - n)
        self.p += n
        return v


def _ceil(a: int, b: int) -> int:
    return -(-a // b)


def _extend(v: int, s: int) -> int:
    return v - (1 << s) + 1 if s and v < (1 << (s - 1)) else v


def decode(data: bytes) -> dict:
    """{'width', 'height', 'components': [(id, h, v)], 'blocks': [array (bh, bw, 64)]}."""
    pos, n = 2, len(data)
    if data[:2] != b"\xff\xd8":
        raise ValueError("not a JPEG")
    huff: dict[tuple[int, int], _Huff] = {}
    comps, restart = [], 0
    width = height = 0
    while pos + 4 <= n:
        if data[pos] != 0xFF:
            raise ValueError("marker expected")
        m = data[pos + 1]
        if m == 0xFF:
            pos += 1
            continue
        ln = int.from_bytes(data[pos + 2 : pos + 4], "big")
        seg = data[pos + 4 : pos + 2 + ln]
        if m == 0xC4:
            p = 0
            while p + 17 <= len(seg):
                tc, th = seg[p] >> 4, seg[p] & 15
                counts = seg[p + 1 : p + 17]
                cnt = sum(counts)
                huff[(tc, th)] = _Huff(counts, seg[p + 17 : p + 17 + cnt])
                p += 17 + cnt
        elif m in (0xC0, 0xC1):
            height = int.from_bytes(seg[1:3], "big")
            width = int.from_bytes(seg[3:5], "big")
            comps = [(seg[6 + 3 * i], seg[7 + 3 * i] >> 4, seg[7 + 3 * i] & 15)
                     for i in range(seg[5])]
        elif 0xC2 <= m <= 0xCF and m not in (0xC4, 0xC8, 0xCC):
            raise ValueError("only baseline/extended Huffman JPEG is supported")
        elif m == 0xDD:
            restart = int.from_bytes(seg[:2], "big")
        elif m == 0xDA:
            ns = seg[0]
            sel = [(seg[1 + 2 * i], seg[2 + 2 * i] >> 4, seg[2 + 2 * i] & 15) for i in range(ns)]
            return _scan(data, pos + 2 + ln, width, height, comps, sel, huff, restart)
        pos += 2 + ln
    raise ValueError("no scan")


def _scan(data, start, width, height, comps, sel, huff, restart) -> dict:
    hmax = max(c[1] for c in comps)
    vmax = max(c[2] for c in comps)
    ids = [c[0] for c in comps]
    # entropy-coded segments between RST markers, stuffing removed
    segs, cur, i, n = [], bytearray(), start, len(data)
    while i < n:
        b = data[i]
        if b == 0xFF and i + 1 < n:
            nb = data[i + 1]
            if nb == 0x00:
                cur.append(0xFF)
                i += 2
                continue
            if 0xD0 <= nb <= 0xD7:
                segs.append(bytes(cur))
                cur = bytearray()
                i += 2
                continue
            if nb == 0xFF:
                i += 1
                continue
            break
        cur.append(b)
        i += 1
    segs.append(bytes(cur))
    unz = ZIGZAG
    if len(sel) == 1:  # non-interleaved: component's own block grid, no padding
        ci = ids.index(sel[0][0])
        _, h, v = comps[ci]
        bw = _ceil(_ceil(width * h, hmax), 8)
        bh = _ceil(_ceil(height * v, vmax), 8)
        geo = [(ci, h, v, bh, bw)]
        order = [[(ci, r, c)] for r in range(bh) for c in range(bw)]
    else:
        mcux, mcuy = -(-width // (8 * hmax)), -(-height // (8 * vmax))
        geo, order = [], []
        for cid, _, _ in sel:
            ci = ids.index(cid)
            _, h, v = comps[ci]
            geo.append((ci, h, v, mcuy * v, mcux * h))
        for my in range(mcuy):
            for mx in range(mcux):
                mcu = []
                for ci, h, v, _, _ in geo:
                    for y in range(v):
                        for x in range(h):
                            mcu.append((ci, my * v + y, mx * h + x))
                order.append(mcu)
    out = {ci: np.zeros((bh, bw, 64), np.int16) for ci, _, _, bh, bw in geo}
    tabs = {ids.index(cid): (huff.get((0, td)), huff.get((1, ta))) for cid, td, ta in sel}
    pred = dict.fromkeys(out, 0)
    seg_i, bits = 0, _Bits(segs[0])
    for k, mcu in enumerate(order):
        if restart and k and k % restart == 0:
            seg_i += 1
            if seg_i >= len(segs):
                raise ValueError("missing restart segment")
            bits = _Bits(segs[seg_i])
            pred = dict.fromkeys(out, 0)
        for ci, r, c in mcu:
            dct, act = tabs[ci]
            if dct is None or act is None:
                raise ValueError("scan names an undefined Huffman table")
            blk = np.zeros(64, np.int32)
            ln, s = dct.table[bits.peek16()]
            if ln == 0:
                raise ValueError("bad DC code")
            bits.p += ln
            pred[ci] += _extend(bits.get(s), s)
            blk[0] = pred[ci]
            z = 1
            at = act.table
            while z < 64:
                ln, rs = at[bits.peek16()]
                if ln == 0:
                    raise ValueError("bad AC code")
                bits.p += ln
                run, s = rs >> 4, rs & 15
                if s == 0:
                    if run != 15:
                        break
                    z += 16
                    continue
                z += run
                if z > 63:
                    raise ValueError("coefficient past the end of the block")
                blk[unz[z]] = _extend(bits.get(s), s)
                z += 1
            out[ci][r, c] = blk
    return {"width": width, "height": height, "components": comps,
            "blocks": [out[ci] for ci, *_ in geo]}
