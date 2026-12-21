"""Export the M6 CNN to ONNX for FILia (tract-onnx), with the inverse DCT inside the graph.

ONNX interface (what FILia's safe-Rust JPEG coefficient reader has to produce):

    input  "coef"    float32 [N, H/8, W/8, 8, 8]   dequantised luminance DCT coefficients
                                                  (quantised coefficient * quant table entry)
    output "probs"   float32 [N, C]                softmax over the model classes (cover first):
                                                  the dataset classes, or [cover, stego] for a
                                                  model trained with --task binary
    output "p_stego" float32 [N]                   1 - probs[:, 0]

The IDCT is plain MatMul/Transpose/Reshape so tract runs it; FILia never has to reimplement
the model's preprocessing (no train/serve skew).

Stand-alone use (re-export a checkpoint on any CPU machine):
    uv run --group train --group export python -I -m export.onnx_export \
        --ckpt run/best.pt --out run/model.onnx
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from fdtlib import dct

OPSET = 18


class StegoONNX(torch.nn.Module):
    def __init__(self, net: torch.nn.Module):
        super().__init__()
        self.net = net
        self.register_buffer("d", torch.as_tensor(dct.dct_matrix(), dtype=torch.float32))

    def forward(self, coef: torch.Tensor):
        x = dct.idct_blocks_torch(coef, self.d)
        probs = self.net(x).softmax(-1)
        return probs, 1 - probs[:, 0]


def export_onnx(net, classes, tile, out: Path, extra: dict | None = None) -> dict:
    wrapper = StegoONNX(net).eval()
    b = tile // 8
    example = torch.randn(2, b, b, 8, 8) * 20
    kwargs = dict(input_names=["coef"], output_names=["probs", "p_stego"], opset_version=OPSET)
    try:  # dynamo exporter (default in current torch)
        torch.onnx.export(wrapper, (example,), str(out), dynamo=True,
                          dynamic_shapes={"coef": {0: torch.export.Dim("batch", min=1, max=1024)}},
                          external_data=False, **kwargs)
    except Exception as e:  # fall back to the TorchScript exporter if available
        print(f"dynamo export failed ({e}); trying legacy exporter", file=sys.stderr)
        torch.onnx.export(wrapper, (example,), str(out), dynamo=False,
                          dynamic_axes={"coef": {0: "batch"}, "probs": {0: "batch"},
                                        "p_stego": {0: "batch"}}, **kwargs)
    with torch.no_grad():
        ref = wrapper(example)[1].numpy()
    check = verify(out, example.numpy(), ref)
    data = out.read_bytes()
    return {
        "file": out.name, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data),
        "opset": OPSET, "classes": classes, "tile": tile,
        "input": {"name": "coef", "shape": ["N", b, b, 8, 8], "dtype": "float32",
                  "meaning": "dequantised luminance DCT coefficients, jpeglib block layout"},
        "outputs": {"probs": ["N", len(classes)], "p_stego": ["N"]},
        "check": check, **(extra or {}),
    }


def verify(path: Path, x: np.ndarray, ref: np.ndarray) -> dict:
    import onnx

    onnx.checker.check_model(str(path))
    try:
        import onnxruntime as ort
    except ImportError:
        return {"onnx_checker": "ok", "onnxruntime": "not installed"}
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    got = sess.run(["p_stego"], {"coef": x.astype(np.float32)})[0]
    err = float(np.abs(got - ref).max())
    if err > 1e-3:
        raise RuntimeError(f"ONNX output differs from PyTorch by {err}")
    return {"onnx_checker": "ok", "onnxruntime_max_abs_diff": err}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tile", type=int, default=None)
    args = ap.parse_args(argv)
    from train.m6_jpeg_stego import build_model

    c = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    a = argparse.Namespace(**c["args"])
    a.pretrained = False
    net = build_model(a, len(c["classes"]))
    net.load_state_dict(c["model"])
    tile = args.tile or c.get("tile") or 256
    card = export_onnx(net.eval(), c["classes"], tile, args.out)
    args.out.with_suffix(".card.json").write_text(json.dumps(card, indent=1))
    print(json.dumps(card, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
