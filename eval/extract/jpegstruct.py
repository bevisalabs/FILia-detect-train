"""JPEG header structure for tool fingerprints: markers, tables, encoder traces.

Pure Python, reads only the marker segments up to the first SOS (never the image data).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

ZIGZAG = np.array([
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27,
    20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63])
# ITU T.81 Annex K example tables (natural order), the base of the IJG quality scaling
STD_LUMA = np.array([
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113,
    92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99])
STD_CHROMA = np.array([
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99] + [99] * 32)
# Annex K standard Huffman tables: (class, id) -> (counts[16], symbols)
STD_HUFF_COUNTS = {
    (0, 0): (0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0),
    (0, 1): (0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0),
    (1, 0): (0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7D),
    (1, 1): (0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77),
}
WEEKS_COMMENT = b"JPEG Encoder Copyright 1998, James R. Weeks and BioElectronic Media Systems Inc."


def ijg_table(base: np.ndarray, q: int) -> np.ndarray:
    s = 5000 // q if q < 50 else 200 - 2 * q
    return np.clip((base * s + 50) // 100, 1, 255)


def ijg_quality(qt_luma: np.ndarray, qt_chroma: np.ndarray | None) -> int | None:
    """The IJG quality whose standard scaled tables equal these exactly, else None."""
    for q in range(1, 101):
        if np.array_equal(ijg_table(STD_LUMA, q), qt_luma) and (
                qt_chroma is None or np.array_equal(ijg_table(STD_CHROMA, q), qt_chroma)):
            return q
    return None


def estimate_quality(qt_luma: np.ndarray) -> int:
    """Closest IJG quality by mean squared table difference (for non-IJG tables)."""
    best = min(range(1, 101), key=lambda q: float(((ijg_table(STD_LUMA, q) - qt_luma) ** 2).mean()))
    return best


@dataclass
class JpegHeader:
    markers: list[str] = field(default_factory=list)  # in file order, e.g. ["APP0", "DQT", ...]
    app: dict[str, list[bytes]] = field(default_factory=dict)  # APPn identifiers (first 16 B)
    comments: list[bytes] = field(default_factory=list)
    jfif_version: tuple[int, int] | None = None
    jfif_density: tuple[int, int, int] | None = None
    qt: dict[int, np.ndarray] = field(default_factory=dict)  # natural order
    dqt_segments: int = 0
    dht_segments: int = 0
    huff: dict[tuple[int, int], tuple[int, ...]] = field(default_factory=dict)
    sof: str | None = None
    width: int = 0
    height: int = 0
    components: list[tuple[int, int, int, int]] = field(default_factory=list)  # id, h, v, tq
    restart_interval: int = 0
    trailing_bytes: int = 0  # after EOI
    error: str | None = None

    @property
    def sampling(self) -> str:
        if len(self.components) == 1:
            return "grey"
        if not self.components:
            return "?"
        h, v = self.components[0][1], self.components[0][2]
        return {(1, 1): "4:4:4", (2, 1): "4:2:2", (2, 2): "4:2:0", (1, 2): "4:4:0"}.get((h, v), f"{h}x{v}")

    @property
    def standard_huffman(self) -> bool | None:
        if not self.huff:
            return None
        return all(self.huff.get(k) == v for k, v in STD_HUFF_COUNTS.items()
                   if k in self.huff) and len(self.huff) >= (2 if len(self.components) == 1 else 4)

    @property
    def ijg_q(self) -> int | None:
        if 0 not in self.qt:
            return None
        return ijg_quality(self.qt[0], self.qt.get(1) if len(self.components) > 1 else None)


def parse(data: bytes) -> JpegHeader:
    h = JpegHeader()
    if data[:2] != b"\xff\xd8":
        h.error = "not a JPEG"
        return h
    pos = 2
    n = len(data)
    while pos + 4 <= n:
        if data[pos] != 0xFF:
            h.error = f"marker expected at {pos}"
            return h
        m = data[pos + 1]
        if m == 0xFF:
            pos += 1
            continue
        if m in (0xD8, 0x01) or 0xD0 <= m <= 0xD7:
            pos += 2
            continue
        ln = int.from_bytes(data[pos + 2 : pos + 4], "big")
        seg = data[pos + 4 : pos + 2 + ln]
        name = _name(m)
        h.markers.append(name)
        if 0xE0 <= m <= 0xEF:
            h.app.setdefault(name, []).append(seg[:16])
            if m == 0xE0 and seg[:5] == b"JFIF\x00" and len(seg) >= 12:
                h.jfif_version = (seg[5], seg[6])
                h.jfif_density = (seg[7], int.from_bytes(seg[8:10], "big"),
                                  int.from_bytes(seg[10:12], "big"))
        elif m == 0xFE:
            h.comments.append(seg)
        elif m == 0xDB:
            h.dqt_segments += 1
            p = 0
            while p < len(seg):
                pq, tq = seg[p] >> 4, seg[p] & 15
                size = 128 if pq else 64
                vals = np.frombuffer(seg[p + 1 : p + 1 + size], ">u2" if pq else np.uint8).astype(int)
                if len(vals) < 64:
                    break
                nat = np.zeros(64, int)
                nat[ZIGZAG] = vals
                h.qt[tq] = nat
                p += 1 + size
        elif m == 0xC4:
            h.dht_segments += 1
            p = 0
            while p + 17 <= len(seg):
                tc, th = seg[p] >> 4, seg[p] & 15
                counts = tuple(seg[p + 1 : p + 17])
                h.huff[(tc, th)] = counts
                p += 17 + sum(counts)
        elif m in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            h.sof = name
            h.height = int.from_bytes(seg[1:3], "big")
            h.width = int.from_bytes(seg[3:5], "big")
            for i in range(seg[5]):
                c = seg[6 + 3 * i : 9 + 3 * i]
                h.components.append((c[0], c[1] >> 4, c[1] & 15, c[2]))
        elif m == 0xDD:
            h.restart_interval = int.from_bytes(seg[:2], "big")
        elif m == 0xDA:
            eoi = data.rfind(b"\xff\xd9")
            h.trailing_bytes = max(0, n - (eoi + 2)) if eoi > pos else 0
            return h
        pos += 2 + ln
    return h


def _name(m: int) -> str:
    if 0xE0 <= m <= 0xEF:
        return f"APP{m - 0xE0}"
    return {0xDB: "DQT", 0xC4: "DHT", 0xC0: "SOF0", 0xC1: "SOF1", 0xC2: "SOF2", 0xDA: "SOS",
            0xDD: "DRI", 0xFE: "COM", 0xCC: "DAC"}.get(m, f"M{m:02X}")
