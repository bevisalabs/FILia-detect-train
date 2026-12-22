"""Rule-based attribution of JPEG steganography tools: which program made (or touched) a file.

Two kinds of evidence, kept apart in the result:

* ``encoder``: header fingerprints of the program that wrote the file (tables, markers,
  comments). Tools that re-encode (jsteg, F5, OutGuess) leave their encoder's fingerprint on
  every file they write - with or without a message - so a fingerprint alone says "written by
  the same encoder as tool X", never "has a message".
* ``statistics``: tests that react to the embedding itself, run only where the encoder
  fingerprint makes them meaningful: jsteg's LSB-pair (chi-square) signature and F5's
  histogram shrinkage against a calibrated estimate (Fridrich, Goljan, Hogea 2002).

``attribute()`` combines them into ``tool`` (or ``None``), ``confidence`` and ``reasons``.
Proof by extraction (jsteg magic, a Steghide seed, a default-key message with structure) is
added by eval/extract/run.py and always outranks these rules.
"""

from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path

import numpy as np

from . import jpegstruct as js

F5_COMMENT = b"CREATOR: gd-jpeg v1.0 (using IJG JPEG v62), quality = 80\n  "
GD_COMMENT = b"CREATOR: gd-jpeg v1.0 (using IJG JPEG v62), quality = "
# decision thresholds (set on the ground truth of docs/STEGO-EXTRACTION.md, see there)
JSTEG_CHI_P = 0.05    # p-value of the pair test on a prefix of the LSB stream
F5_BETA = 0.3        # calibrated share of modified coefficients (weak, see docs)


def chi2_sf(x: float, k: int) -> float:
    """Survival function of chi-square with k dof (Wilson-Hilferty)."""
    if k <= 0:
        return 1.0
    z = ((x / k) ** (1 / 3) - (1 - 2 / (9 * k))) / math.sqrt(2 / (9 * k))
    return 0.5 * math.erfc(z / math.sqrt(2))


# ----------------------------------------------------------------------------- encoders


def encoder_fingerprint(h: js.JpegHeader) -> dict:
    """Which known writer produced these headers (several can match), with reasons."""
    out = {"candidates": [], "reasons": [], "ijg_quality": h.ijg_q, "sampling": h.sampling,
           "standard_huffman": h.standard_huffman, "jfif": h.jfif_version,
           "app_markers": sorted(h.app), "comments": [c[:80].decode("latin-1") for c in h.comments]}
    if h.error:
        out["reasons"].append(h.error)
        return out
    apps = set(h.app)
    if not apps and h.dqt_segments == 1 and h.dht_segments == 1 and h.standard_huffman and \
            h.sof == "SOF0" and not h.comments:
        out["candidates"].append("jsteg")
        out["reasons"].append("Go image/jpeg encoder layout (no APP0, one DQT and one DHT "
                              f"segment, standard tables, IJG q{h.ijg_q}); jsteg writes it")
    if F5_COMMENT in h.comments or (h.jfif_version == (1, 0) and h.dqt_segments == 1 and
                                    any(c.startswith(GD_COMMENT) for c in h.comments)):
        out["candidates"].append("f5")
        out["reasons"].append("F5's JPEG encoder (Westfeld/Weeks): fake gd-jpeg comment"
                              + (" with F5's trailing '\\n  '" if F5_COMMENT in h.comments else "")
                              + f", JFIF 1.00, single DQT/DHT segments, q{h.ijg_q}")
    if h.ijg_q == 75 and h.standard_huffman and h.sampling in ("4:2:0", "grey") and \
            h.jfif_version == (1, 1) and apps == {"APP0"} and not h.comments and \
            h.dqt_segments >= 2 - (h.sampling == "grey") and h.jfif_density == (0, 1, 1):
        out["candidates"].append("outguess")
        out["reasons"].append("libjpeg defaults at quality 75 (OutGuess's output, but also "
                              "the most common JPEG there is)")
    if apps <= {"APP0"} and h.jfif_version == (1, 1) and h.dqt_segments >= 1 and \
            "outguess" not in out["candidates"] and h.sof == "SOF0":
        # Steghide and JPHide rewrite the coefficients in place with libjpeg: the cover's
        # tables stay, every APPn but JFIF goes; Steghide writes the standard Huffman tables,
        # JPHide optimised ones
        out["candidates"].append("in-place")
        out["reasons"].append("libjpeg coefficient rewrite (only JFIF kept, baseline): "
                              "consistent with Steghide/JPHide - and with many clean files")
    return out


# ----------------------------------------------------------------------------- statistics


def _pair_p(seg: np.ndarray) -> tuple[float, int]:
    hist = np.bincount(np.minimum(seg, 512), minlength=514)
    stat, dof = 0.0, 0
    for k in range(1, 64):
        a, b = hist[2 * k], hist[2 * k + 1]
        e = (a + b) / 2
        if e >= 5:
            stat += (a - e) ** 2 / e + (b - e) ** 2 / e
            dof += 1
    return chi2_sf(stat, max(1, dof - 1)), dof


def jsteg_pair_test(path, windows=(1024, 0.01, 0.03, 0.1)) -> dict:
    """Chi-square pair test on the first part of jsteg's carrier stream.

    jsteg replaces the LSBs of luminance AC coefficients with |c| >= 2 sequentially from the
    start: inside the message the counts of |c| = 2k and 2k+1 become equal. p near 1 means
    "equalised" (message), near 0 "natural". The message length is unknown, so several
    prefixes are tested (a count or a fraction of the stream) and the largest p is kept.
    """
    from . import jsteg as jstegx

    blocks = jstegx.luma_blocks_in_scan_order(path)
    ac = np.abs(blocks[:, jstegx.ZIGZAG[1:]].reshape(-1).astype(np.int64))
    ac = ac[ac >= 2]
    best = (0.0, 0, 0)
    for w in windows:
        n = int(w) if w >= 1 else int(len(ac) * w)
        if n < 512 or n > len(ac):
            continue
        p, dof = _pair_p(ac[:n])
        if p >= best[0]:
            best = (p, n, dof)
    return {"p": round(best[0], 6), "coefficients": best[1], "dof": best[2]}


def _hist01(y: np.ndarray, modes=((0, 1), (1, 0), (1, 1))) -> np.ndarray:
    out = []
    for r, c in modes:
        v = np.abs(y[:, :, r, c].astype(np.int64)).reshape(-1)
        out.append(np.bincount(np.minimum(v, 3), minlength=4)[:3])
    return np.array(out, dtype=np.float64)


def f5_beta(path) -> dict:
    """Fridrich-Goljan-Hogea estimate of the share of coefficients F5 modified.

    Calibration: decompress, crop 4 pixels from top and left, recompress with the same
    luminance table; the cropped image's low-frequency histograms estimate the cover's.
    """
    import jpeglib

    j = jpeglib.read_dct(str(path))
    qt = np.asarray(j.qt[0])
    stego = _hist01(np.asarray(j.Y))
    sp = jpeglib.read_spatial(str(path), out_color_space=jpeglib.JCS_GRAYSCALE)
    g = np.asarray(sp.spatial)[4:, 4:]
    fd, tmp = tempfile.mkstemp(suffix=".jpg")
    os.close(fd)
    try:
        im = jpeglib.from_spatial(np.ascontiguousarray(g.reshape(g.shape[0], g.shape[1], 1)))
        im.jpeg_color_space = jpeglib.JCS_GRAYSCALE
        im.write_spatial(tmp, qt=qt[None].astype(np.uint16))
        cal = _hist01(np.asarray(jpeglib.read_dct(tmp).Y))
    finally:
        Path(tmp).unlink(missing_ok=True)
    # scale the calibrated histogram to the stego image's block count
    cal *= stego.sum(axis=1, keepdims=True) / np.maximum(cal.sum(axis=1, keepdims=True), 1)
    betas = []
    for H, h in zip(stego, cal, strict=True):
        den = h[1] ** 2 + (h[2] - h[1]) ** 2
        if den > 0:
            betas.append((h[1] * (H[0] - h[0]) + (H[1] - h[1]) * (h[2] - h[1])) / den)
    beta = float(np.mean(betas)) if betas else 0.0
    return {"beta": round(beta, 4), "per_mode": [round(float(b), 4) for b in betas]}


# ----------------------------------------------------------------------------- combine


def attribute(path, stats: bool = True) -> dict:
    """Tool attribution from structure and statistics (no extraction)."""
    p = Path(path)
    h = js.parse(p.read_bytes())
    enc = encoder_fingerprint(h)
    res = {"encoder": enc, "statistics": {}, "tool": None, "confidence": 0.0, "reasons": []}
    if h.error:
        res["reasons"].append(h.error)
        return res
    cands = enc["candidates"]
    if stats and "jsteg" in cands:
        t = jsteg_pair_test(p)
        res["statistics"]["jsteg_pair_test"] = t
        if t["p"] > JSTEG_CHI_P:
            res.update(tool="jsteg", confidence=0.9)
            res["reasons"].append(f"jsteg LSB pairs equalised at the start (p={t['p']})")
        else:
            res["reasons"].append(f"jsteg encoder; LSB pairs look natural (p={t['p']}): "
                                  "no statistical evidence of a message at the start")
    if stats and "f5" in cands:
        b = f5_beta(p)
        res["statistics"]["f5_beta"] = b
        if b["beta"] > F5_BETA:
            res.update(tool="f5", confidence=min(0.95, 0.6 + b["beta"]))
            res["reasons"].append(f"F5 shrinkage: calibrated beta {b['beta']}")
        else:
            res["reasons"].append(f"F5 encoder; calibrated beta {b['beta']} (not above {F5_BETA}: "
                                  "no statistical evidence either way)")
    if res["tool"] is None:
        if "outguess" in cands:
            res["reasons"].append("OutGuess possible (libjpeg q75 defaults); no statistic here")
        if "in-place" in cands:
            res["reasons"].append("Steghide/JPHide possible (in-place libjpeg rewrite)")
    return res
