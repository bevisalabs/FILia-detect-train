"""M3 – media structure model: LightGBM trees over FILia structure features. CPU only.

Takes minutes on a laptop; no GPU. Exports LightGBM's text model (to be converted to the
FILIAML tree format by export/, planned) plus a leave-one-family-out report.

Input JSONL rows: {"features": {...}, "label": 0|1, "family": "..."} produced by
``filia features --jsonl --kind structure`` (features/filia_features.py; not in FILia yet).
``--demo`` generates synthetic rows with a plausible feature layout.

    uv run --group cpu python -I -m train.m3_structure --demo --out runs/m3-demo
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from fdtlib import jsonl
from fdtlib.metrics import auc, recall_at_fpr

FEATURES = ["trailer_len_log2", "trailer_entropy", "trailer_printable", "trailer_has_magic",
            "meta_len_log2", "meta_entropy", "meta_printable", "segments", "unknown_boxes",
            "declared_minus_actual", "is_png", "is_jpeg", "is_mp4"]


def demo_rows(n: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    rows = []

    def row(fam, label, f):
        rows.append({"family": fam, "label": label, "features": dict(zip(FEATURES, map(float, f), strict=True))})

    for _ in range(n):  # clean, incl. benign motion-photo trailers
        trailer = rng.random() < 0.35
        fmt = rng.integers(0, 3)
        row("clean", 0, [rng.normal(18, 2) if trailer else 0, rng.uniform(6, 7.6) if trailer else 0,
                         rng.uniform(0, .2) if trailer else 0, 0, rng.normal(10, 2), rng.uniform(3, 6),
                         rng.uniform(.5, 1), rng.integers(5, 20), rng.integers(0, 2), 0,
                         fmt == 0, fmt == 1, fmt == 2])
    fams = {"zip-append": (12, 7.9, .1, 1), "script-append": (10, 5, .95, 0),
            "blob-append": (14, 7.99, .02, 0), "base64-append": (13, 6, 1.0, 0)}
    for fam, (ln, ent, pr, magic) in fams.items():
        for _ in range(n // 10):
            fmt = rng.integers(0, 3)
            row(fam, 1, [rng.normal(ln, 2), rng.normal(ent, .1), rng.normal(pr, .03), magic,
                         rng.normal(10, 2), rng.uniform(3, 6), rng.uniform(.5, 1),
                         rng.integers(5, 20), rng.integers(0, 3), rng.integers(0, 2) * 512,
                         fmt == 0, fmt == 1, fmt == 2])
    return rows


def to_xy(rows):
    names = sorted({k for r in rows for k in r["features"]})
    x = np.array([[r["features"].get(k, np.nan) for k in names] for r in rows], dtype=np.float32)
    return x, np.array([r["label"] for r in rows]), names


def fit(rows, seed):
    import lightgbm as lgb

    x, y, names = to_xy(rows)
    m = lgb.LGBMClassifier(n_estimators=200, num_leaves=31, learning_rate=0.05,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                           random_state=seed, deterministic=True, verbose=-1)
    m.fit(x, y, feature_name=names)
    return m


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--data", type=Path)
    g.add_argument("--demo", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args(argv)
    t0 = time.time()
    rows = demo_rows(20000, args.seed) if args.demo else list(jsonl.read(args.data))
    rng = np.random.default_rng(args.seed)
    idx = rng.permutation(len(rows))
    cut = int(0.8 * len(rows))
    train = [rows[i] for i in idx[:cut]]
    test = [rows[i] for i in idx[cut:]]
    m = fit(train, args.seed)
    xt, yt, _ = to_xy(test)
    s = m.booster_.predict(xt)
    report = {"n": len(rows), "in_distribution": {"auc": auc(s, yt),
              "recall_at_fpr_1e-3": recall_at_fpr(s, yt, 1e-3)}, "lofo": {}}
    for fam in sorted({r["family"] for r in rows if r["label"] == 1}):
        m2 = fit([r for r in train if r["family"] != fam], args.seed)
        te = [r for r in test if r["label"] == 0 or r["family"] == fam]
        x2, y2, _ = to_xy(te)
        report["lofo"][fam] = {"recall_at_fpr_1e-3":
                               recall_at_fpr(m2.booster_.predict(x2), y2, 1e-3)}
    report["seconds"] = round(time.time() - t0, 1)
    args.out.mkdir(parents=True, exist_ok=True)
    m.booster_.save_model(str(args.out / "m3_lightgbm.txt"))
    (args.out / "m3_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
