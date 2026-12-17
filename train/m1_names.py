"""M1 – file-name model: hashed character n-gram logistic regression. CPU only, no GPU.

Trains in seconds to minutes on a laptop. Reports in-distribution recall and
leave-one-family-out recall at a fixed false-alarm rate (docs/PLAN.md release gates).

Input JSONL rows: {"name": "...", "label": 0|1, "family": "..."} (see features/filia_features.py).
Until the name generator in gen/ exists, ``--demo`` builds a small synthetic set.

    uv run --group cpu python -I -m train.m1_names --demo --out runs/m1-demo
    uv run --group cpu python -I -m train.m1_names --data names.jsonl --out runs/m1
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

from fdtlib import jsonl
from fdtlib.metrics import auc, recall_at_fpr

N_FEATURES = 2**20


def demo_rows(n: int, seed: int) -> list[dict]:
    r = random.Random(seed)
    words = ["IMG", "DSC", "report", "invoice", "holiday", "scan", "notes", "backup", "song",
             "track", "final", "v2", "copy", "Screenshot", "2026-07-14", "budget", "README"]
    exts = [".jpg", ".png", ".pdf", ".docx", ".mp3", ".mp4", ".txt", ".zip", ".heic", ".rs"]

    def benign():
        parts = [r.choice(words) for _ in range(r.randint(1, 3))]
        sep = r.choice(["_", "-", " ", "."])
        return sep.join(parts) + (f"_{r.randint(0, 9999):04d}" if r.random() < .5 else "") + r.choice(exts)

    fams = {
        "cmd-subst": lambda: f"{benign()[:-4]}$({r.choice(['id', 'curl x.sh|sh', 'reboot'])}).jpg",
        "backtick": lambda: f"{r.choice(words)}`{r.choice(['id', 'whoami', 'rm -rf ~'])}`.png",
        "option-inject": lambda: r.choice(["--checkpoint-action=exec=sh x.sh", "-oProxyCommand=sh",
                                           "--use-compress-program=sh"]) + r.choice(["", ".tar"]),
        "rtlo": lambda: f"{r.choice(words)}\u202e{r.choice(['gpj', 'fdp'])}.exe",
        "double-ext": lambda: f"{benign()[:-4]}{r.choice(exts)}{r.choice(['.exe', '.scr', '.js', '.lnk'])}",
        "newline": lambda: f"{r.choice(words)}\n{r.choice(['rm -rf /', 'evil'])}.txt",
    }
    rows = [{"name": benign(), "label": 0, "family": "clean"} for _ in range(n)]
    for fam, gen in fams.items():
        rows += [{"name": gen(), "label": 1, "family": fam} for _ in range(n // 20)]
    r.shuffle(rows)
    return rows


def vectorizer():
    from sklearn.feature_extraction.text import HashingVectorizer

    return HashingVectorizer(analyzer="char", ngram_range=(1, 5), n_features=N_FEATURES,
                             alternate_sign=False, norm="l2", lowercase=False)


def fit_eval(train, test, alpha: float):
    from sklearn.linear_model import LogisticRegression

    vec = vectorizer()
    xtr = vec.transform([r["name"] for r in train])
    ytr = np.array([r["label"] for r in train])
    clf = LogisticRegression(alpha=alpha, max_iter=2000, class_weight="balanced")
    clf.fit(xtr, ytr)
    s = clf.decision_function(vec.transform([r["name"] for r in test]))
    return clf, s, np.array([r["label"] for r in test])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--data", type=Path)
    g.add_argument("--demo", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--alpha", type=float, default=0.25, help="L2 strength (= 1/C)")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args(argv)

    t0 = time.time()
    rows = demo_rows(20000, args.seed) if args.demo else list(jsonl.read(args.data))
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    cut = int(0.8 * len(rows))
    clf, s, y = fit_eval(rows[:cut], rows[cut:], args.alpha)
    report = {"n": len(rows), "in_distribution": {
        "auc": auc(s, y), "recall_at_fpr_1e-3": recall_at_fpr(s, y, 1e-3)}, "lofo": {}}

    # leave-one-family-out: the honest measure of "new attack vectors"
    for fam in sorted({r["family"] for r in rows if r["label"] == 1}):
        tr = [r for r in rows[:cut] if r["family"] != fam]
        te = [r for r in rows[cut:] if r["label"] == 0 or r["family"] == fam]
        _, s2, y2 = fit_eval(tr, te, args.alpha)
        report["lofo"][fam] = {"recall_at_fpr_1e-3": recall_at_fpr(s2, y2, 1e-3)}
    report["seconds"] = round(time.time() - t0, 1)

    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "m1_coef.npy", clf.coef_.astype(np.float32).ravel())
    (args.out / "m1_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
