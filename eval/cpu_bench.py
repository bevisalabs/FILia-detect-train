"""CPU inference benchmark for exported M6 models: speed AND detection quality, side by side.

FILia runs the models on ordinary CPUs, so every optimisation (int8 quantisation, a smaller
architecture, a distilled student, fewer tiles per photo, ...) is judged here on two axes at once:

  * speed     latency per tile (p50/p95) at batch 1 and batch N, tiles/s, 1..N threads,
              estimated seconds per 12 MP photo, model size, peak RSS;
  * quality   AUC, P_E, recall at 1% / 0.1% false alarms, AUC per stego method on the
              dataset's test split (the same metrics as training, fdtlib.metrics).

The first model given is the reference. Every other variant is compared against it and gets a
PASS/FAIL against the acceptance rules of docs/CPU-INFERENCE-TEST-PLAN.md.

    uv run --group export python -I -m eval.cpu_bench \
        --model results/m6-b0-256-r1/model.onnx --data /data/datasets/v1-256 \
        --quantize dynamic static --threads 1 4 --out results/bench-r1

Extra variants (e.g. a distilled student exported by export/onnx_export.py) are added with more
``--model`` arguments. Runs on onnxruntime's CPU provider; tract (what FILia ships) is measured
by FILia's own Rust bench, with the same test vectors (see the test plan).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import statistics
import time
from pathlib import Path

import numpy as np

from fdtlib import shards as sh
from fdtlib.metrics import detection_metrics

PHOTO_MP = 12.0  # a typical phone photo, 4000 x 3000

# Acceptance rules for an optimised variant vs the reference (docs/CPU-INFERENCE-TEST-PLAN.md §4).
MAX_AUC_DROP = 0.005
MAX_RECALL_DROP = 0.01  # absolute, at FPR 1e-3 (falls back to 1e-2 if the test set is too small)
MIN_SPEEDUP = 1.3


# --------------------------------------------------------------------------- data
def load_split(dataset: Path, split: str, max_samples: int) -> tuple[np.ndarray, np.ndarray, list, int]:
    idx = sh.load_index(dataset)
    xs, ls, n = [], [], 0
    for s in sh.shards_of(idx, split):
        d = sh.read_shard(dataset / s["path"])
        coef = d["y"].astype(np.float32) * d["qt"].astype(np.float32)[:, None, None]
        xs.append(coef)
        ls.append(d["label"].astype(np.int64))
        n += len(coef)
        if max_samples and n >= max_samples:
            break
    if not xs:
        raise SystemExit(f"no {split} shards in {dataset}")
    x, y = np.concatenate(xs), np.concatenate(ls)
    if max_samples:
        x, y = x[:max_samples], y[:max_samples]
    return x, y, idx["classes"], idx["tile"]


class _Calib:
    """Calibration reader for static int8 quantisation (val split, never test)."""

    def __init__(self, x: np.ndarray, batch: int = 8):
        self.it = iter([{"coef": x[i : i + batch]} for i in range(0, len(x), batch)])

    def get_next(self):
        return next(self.it, None)


# --------------------------------------------------------------------------- variants
def quantize(model: Path, mode: str, calib: np.ndarray | None, out_dir: Path) -> Path:
    from fdtlib.ort import load

    load()  # telemetry off before the quantization tools import onnxruntime
    from onnxruntime.quantization import QuantFormat, QuantType, quantize_dynamic, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    pre = out_dir / f"{model.stem}.pre.onnx"
    quant_pre_process(str(model), str(pre))
    out = out_dir / f"{model.stem}.int8-{mode}.onnx"
    if mode == "dynamic":
        quantize_dynamic(str(pre), str(out), weight_type=QuantType.QInt8)
    elif mode == "static":
        if calib is None:
            raise SystemExit("static quantisation needs a val split for calibration")
        quantize_static(str(pre), str(out), _Calib(calib), quant_format=QuantFormat.QDQ,
                        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                        per_channel=True)
    else:
        raise ValueError(mode)
    pre.unlink(missing_ok=True)
    return out


# --------------------------------------------------------------------------- measuring
def session(path: Path, threads: int):
    from fdtlib.ort import load

    ort = load()
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def time_it(sess, x: np.ndarray, batch: int, repeats: int, warmup: int = 3) -> dict:
    xb = np.ascontiguousarray(x[:batch])
    for _ in range(warmup):
        sess.run(["p_stego"], {"coef": xb})
    t = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        sess.run(["p_stego"], {"coef": xb})
        t.append((time.perf_counter() - t0) / batch)
    t.sort()
    return {"batch": batch, "ms_per_tile_p50": 1e3 * statistics.median(t),
            "ms_per_tile_p95": 1e3 * t[min(len(t) - 1, int(0.95 * len(t)))],
            "tiles_per_s": 1 / statistics.median(t)}


def score(sess, x: np.ndarray, batch: int = 32) -> np.ndarray:
    return np.concatenate([sess.run(["p_stego"], {"coef": x[i : i + batch]})[0]
                           for i in range(0, len(x), batch)])


def bench_variant(path: Path, x, y, classes, tile, threads, batches, repeats) -> dict:
    tiles_per_photo = PHOTO_MP * 1e6 / (tile * tile)
    r = {"model": path.name, "bytes": path.stat().st_size, "speed": []}
    for th in threads:
        sess = session(path, th)
        for b in batches:
            s = time_it(sess, x, b, repeats)
            s["threads"] = th
            s["s_per_12mp_photo_all_tiles"] = s["ms_per_tile_p50"] * tiles_per_photo / 1e3
            r["speed"].append(s)
    sess = session(path, max(threads))
    r["quality"] = detection_metrics(score(sess, x), y, classes)
    r["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return r


def _recall_key(q: dict) -> str | None:
    for k in ("recall_at_fpr_0.001", "recall_at_fpr_0.01"):
        if k in q:
            return k
    return None


def compare(ref: dict, v: dict) -> dict:
    def best(r, th):  # p50 at batch 1 with the most threads, the interactive case
        c = [s for s in r["speed"] if s["threads"] == th and s["batch"] == 1] or r["speed"]
        return c[0]["ms_per_tile_p50"]

    th = max(s["threads"] for s in ref["speed"])
    speedup = best(ref, th) / best(v, th)
    d_auc = v["quality"]["auc"] - ref["quality"]["auc"]
    k = _recall_key(ref["quality"])
    d_rec = (v["quality"].get(k, 0) - ref["quality"][k]) if k else None
    ok = d_auc >= -MAX_AUC_DROP and (d_rec is None or d_rec >= -MAX_RECALL_DROP)
    return {"speedup_vs_ref": speedup, "auc_delta": d_auc, "recall_key": k, "recall_delta": d_rec,
            "size_ratio": v["bytes"] / ref["bytes"],
            "verdict": "PASS" if ok and speedup >= MIN_SPEEDUP else
                       ("QUALITY-OK, TOO SLOW" if ok else "FAIL (quality)")}


def markdown(rep: dict) -> str:
    lines = [f"# CPU benchmark ({rep['host']['cpu']}, {rep['host']['cores']} cores)", "",
             f"Test samples: {rep['n_test']}; tile {rep['tile']}²; "
             f"{rep['tiles_per_photo']:.0f} tiles per 12 MP photo.", "",
             "| Model | Size | Threads | Batch | ms/tile p50 | p95 | tiles/s | s per photo (all tiles) |",
             "|---|---|---|---|---|---|---|---|"]
    for v in rep["variants"]:
        for s in v["speed"]:
            lines.append(f"| {v['model']} | {v['bytes'] / 1e6:.1f} MB | {s['threads']} | {s['batch']} | "
                         f"{s['ms_per_tile_p50']:.1f} | {s['ms_per_tile_p95']:.1f} | "
                         f"{s['tiles_per_s']:.0f} | {s['s_per_12mp_photo_all_tiles']:.2f} |")
    lines += ["", "| Model | AUC | P_E | recall @1e-2 | recall @1e-3 | vs reference |", "|---|---|---|---|---|---|"]
    for v in rep["variants"]:
        q, c = v["quality"], v.get("vs_reference")
        cmp_ = (f"{c['speedup_vs_ref']:.2f}× faster, ΔAUC {c['auc_delta']:+.4f}, {c['verdict']}"
                if c else "reference")
        lines.append(f"| {v['model']} | {q['auc']:.4f} | {q['p_e']:.4f} | "
                     f"{q.get('recall_at_fpr_0.01', float('nan')):.3f} | "
                     f"{q.get('recall_at_fpr_0.001', float('nan')):.3f} | {cmp_} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model", type=Path, action="append", required=True,
                    help="ONNX model; the first is the reference (repeat for more variants)")
    ap.add_argument("--data", type=Path, required=True, help="dataset dir with dataset.json")
    ap.add_argument("--split", default="test")
    ap.add_argument("--max-samples", type=int, default=20000)
    ap.add_argument("--quantize", nargs="*", default=[], choices=("dynamic", "static"),
                    help="also build int8 variants of the reference model")
    ap.add_argument("--threads", type=int, nargs="+", default=[1, os.cpu_count() or 1])
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--repeats", type=int, default=30)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    x, y, classes, tile = load_split(args.data, args.split, args.max_samples)
    models = list(args.model)
    if args.quantize:
        calib = load_split(args.data, "val", 512)[0] if "static" in args.quantize else None
        for mode in args.quantize:
            models.append(quantize(args.model[0], mode, calib, args.out))

    rep = {"host": {"cpu": platform.processor() or platform.machine(), "cores": os.cpu_count(),
                    "python": platform.python_version()},
           "n_test": int(len(y)), "tile": tile, "tiles_per_photo": PHOTO_MP * 1e6 / tile**2,
           "variants": []}
    for m in models:
        print(f"benchmarking {m.name} ...", flush=True)
        v = bench_variant(m, x, y, classes, tile, args.threads, args.batches, args.repeats)
        if rep["variants"]:
            v["vs_reference"] = compare(rep["variants"][0], v)
        rep["variants"].append(v)

    (args.out / "cpu_bench.json").write_text(json.dumps(rep, indent=1))
    md = markdown(rep)
    (args.out / "cpu_bench.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
