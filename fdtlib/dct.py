"""JPEG 8x8 DCT maths shared by prep (NumPy) and train/export (PyTorch).

Layout convention (same as jpeglib): quantised luminance coefficients ``Y`` have shape
``(H/8, W/8, 8, 8)`` and dtype int16; the quantisation table ``qt`` has shape ``(8, 8)``.

The model never sees rounded pixels: it gets the *non-rounded* inverse DCT of the dequantised
coefficients ("DCT-decompressed luminance", as used by the ALASKA2 winners), divided by
``SPATIAL_SCALE``. Doing that on the GPU is one batched 8x8 matmul, so the shards only hold the
compact int16 coefficients and the GPU box does no JPEG work at all.
"""

from __future__ import annotations

import math

import numpy as np

SPATIAL_SCALE = 64.0


def dct_matrix() -> np.ndarray:
    """Orthonormal 8x8 DCT-II matrix D, so that block = D.T @ coef @ D."""
    d = np.zeros((8, 8), dtype=np.float64)
    for k in range(8):
        c = math.sqrt(1 / 8) if k == 0 else math.sqrt(2 / 8)
        for n in range(8):
            d[k, n] = c * math.cos((2 * n + 1) * k * math.pi / 16)
    return d


def idct_blocks_np(y: np.ndarray, qt: np.ndarray) -> np.ndarray:
    """(bh, bw, 8, 8) quantised coefs + (8, 8) table -> (8*bh, 8*bw) float32, no rounding,
    level shift removed (values roughly in [-128, 128))."""
    d = dct_matrix()
    c = y.astype(np.float64) * qt.astype(np.float64)
    blocks = d.T @ c @ d
    bh, bw = y.shape[:2]
    return blocks.transpose(0, 2, 1, 3).reshape(bh * 8, bw * 8).astype(np.float32)


def idct_blocks_torch(coef, d=None):
    """Torch version. ``coef``: dequantised coefficients (..., bh, bw, 8, 8) float.
    Returns (..., 1, 8*bh, 8*bw) float, scaled by 1/SPATIAL_SCALE.

    Uses only MatMul/Transpose/Reshape so it exports cleanly to ONNX and runs in tract.
    """
    import torch

    if d is None:
        d = torch.as_tensor(dct_matrix(), dtype=coef.dtype, device=coef.device)
    blocks = d.transpose(0, 1) @ coef @ d
    *lead, bh, bw, _, _ = blocks.shape
    x = blocks.permute(*range(len(lead)), len(lead), len(lead) + 2, len(lead) + 1, len(lead) + 3)
    x = x.reshape(*lead, 1, bh * 8, bw * 8)
    return x / SPATIAL_SCALE
