"""M3 – structure model: LightGBM trees over FILia's own features. CPU only.

Answers the deciding question for M3: does a tree model find files the rules miss, on attack
families it has never seen, at a false-alarm rate a user accepts?

Input (one of):
  --index  corpus index JSONL ({"path", "sha256", "label", "family", "group", "source",
           "license"} per file); features are extracted with ``filia dev features --no-config
           --set inspect.open_archives=true`` through features/filia_features.py (``--features-out`` keeps them for the next run);
  --features  a features JSONL written by features/filia_features.py;
  --demo   synthetic rows in the same layout (a wiring test, no FILia or data needed).

Evaluation (all splits grouped, nothing random):
  * leave-one-family-out (LOFO): for every bad family F, models never see F. Clean files are
    split into K folds by their "group" (files from one source batch stay together); for each
    fold k a model is trained on the other bad families + the other clean folds. Every clean file
    is scored once, by the model that did not see its group (pooled out-of-fold scores), and the
    threshold for a false-positive rate (FPR) is taken from those pooled clean scores. F's files
    are scored by the mean of the K models.
  * known families: K folds by "group" over all files (bad and clean), for comparison.
  * rules-only baseline on the same files: a file counts as found by the rules when FILia
    reports any finding at medium or above on it or on any file inside it (from the same
    ``filia dev features`` run: its "severity").
  * uplift = model recall − rules recall at the target FPR; "only model" = bad files the model
    flags that the rules do not; "rules or model" = recall when both run, with the model's
    threshold chosen so that the false alarms of both together stay within the target.

Recall is reported at FPR 1e-4 (the plan's target) and 1e-3. Measuring 1e-4 needs at least 10,000
clean files, 1e-3 at least 1,000; with fewer, that recall is null and the report says so (and gives
the recall at zero observed false alarms instead, which is optimistic).

    uv run --group cpu python -I -m train.m3_structure --demo --out runs/m3-demo
    uv run --group cpu python -I -m train.m3_structure --index /data/corpus/index.jsonl \\
        --filia /path/to/filia --features-out runs/m3/features.jsonl --out runs/m3
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
import zlib
from pathlib import Path

import numpy as np

from fdtlib import jsonl
from fdtlib.metrics import auc

FPRS = (1e-4, 1e-3)
RULES_MIN = 3  # severity rank of "medium" (features.filia_features.severity_rank)
SEVERITY_RANK = {None: 0, "info": 1, "low": 2, "medium": 3, "high": 4}


# ---------------------------------------------------------------- data

def demo_rows(n_clean: int, seed: int) -> list[dict]:
    """Synthetic rows in the features-JSONL layout (a subset of FILia's columns). Only for
    testing the wiring: the numbers say nothing about real files."""
    rng = np.random.default_rng(seed)
    cols = ["size", "log2_size", "trailing", "trailing_frac", "entropy.mean", "entropy.max",
            "trailing_region.max_entropy", "trailing_region.frac_printable", "signal.trailing:script",
            "signal.trailing:archive", "signal.trailing:unknown", "bytes.php.open",
            "bytes.zip.local", "bytes.pdf.header", "bytes.pdf.javascript", "inner.files",
            "inner.signal.trailing:script", "type_matches_ext", "members"]
    rows = []

    def row(fam, label, group, sev, **v):
        f = dict.fromkeys(cols, 0.0)
        size = float(rng.lognormal(11, 1.5))
        f.update({"size": size, "log2_size": math.log2(size + 1), "type_matches_ext": 1.0,
                  "entropy.mean": float(rng.uniform(7.0, 7.95)), "entropy.max": 7.99})
        f.update({k: float(x) for k, x in v.items()})
        rows.append({"id": f"{fam}-{len(rows)}", "label": label, "family": fam, "group": group,
                     "features": f, "severity": sev, "rules": [], "filia_version": "demo",
                     "feature_schema": "demo"})

    for i in range(n_clean):
        g = f"clean-{i // 50}"
        if rng.random() < 0.2:  # benign trailers (motion photos, padding)
            t = float(rng.lognormal(9, 2))
            row("clean", 0, g, "low" if rng.random() < .3 else None, trailing=t,
                **{"signal.trailing:unknown": 1, "trailing_region.max_entropy": rng.uniform(0, 7.99),
                   "trailing_region.frac_printable": rng.uniform(0, .3)})
        else:
            row("clean", 0, g, None)
    n = max(20, n_clean // 20)
    for i in range(n):
        row("script-append", 1, f"s-{i // 10}", "high", trailing=rng.uniform(30, 4000),
            **{"signal.trailing:script": 1, "bytes.php.open": 1,
               "trailing_region.frac_printable": rng.uniform(.9, 1)})
        row("zip-append", 1, f"z-{i // 10}", "medium", trailing=rng.uniform(200, 1e5),
            **{"signal.trailing:archive": 1, "bytes.zip.local": rng.integers(1, 5),
               "trailing_region.max_entropy": rng.uniform(7, 8)})
        row("blob-append", 1, f"b-{i // 10}", "low", trailing=rng.uniform(5e3, 1e6),
            **{"signal.trailing:unknown": 1, "trailing_region.max_entropy": rng.uniform(7.9, 8),
               "trailing_region.frac_printable": rng.uniform(.3, .4)})
        row("nested-script", 1, f"n-{i // 10}", "high" if rng.random() < .5 else None,
            members=rng.integers(1, 5), **{"inner.files": rng.integers(1, 5),
                                           "inner.signal.trailing:script": 1, "bytes.php.open": 1})
    return rows


def load_rows(args) -> list[dict]:
    if args.demo:
        return demo_rows(args.demo_clean, args.seed)
    if args.features:
        return list(jsonl.read(args.features))
    from features import filia_features

    rows = list(filia_features.extract_index(args.index, verify=not args.no_verify,
                                             filia=args.filia, jobs=args.jobs))
    if args.features_out:
        jsonl.write(args.features_out, rows)
    return rows


_SIGNAL_COL = re.compile(r"(inner\.)?signal\.[\w:-]+\Z")


def check_rows(rows: list[dict]) -> dict:
    if not rows:
        raise SystemExit("no rows")
    schemas = {r.get("feature_schema") for r in rows}
    versions = {r.get("filia_version") for r in rows}
    if len(schemas) != 1:
        # FILia 0.2.0 (96d1c96) emits a signal column only for signals outside its vocabulary
        # when they fire (e.g. "signal.trailing:padding"), so the column set varies per file.
        # A signal column is a count: missing means 0. Anything else still needs a re-extract.
        union = set().union(*(r["features"] for r in rows))
        common = set.intersection(*(set(r["features"]) for r in rows))
        extra = union - common
        if not extra or not all(_SIGNAL_COL.match(c) for c in extra):
            raise SystemExit(f"rows come from {len(schemas)} different feature schemas: re-extract")
        print(f"warning: {len(schemas)} feature schemas differ only in signal counts "
              f"{sorted(extra)}; missing ones are set to 0", file=sys.stderr)
        for r in rows:
            for c in extra:
                r["features"].setdefault(c, 0.0)
        from features.filia_features import schema_hash

        return {"feature_schema": schema_hash(union), "filia_versions": sorted(map(str, versions)),
                "filled_signal_columns": sorted(extra)}
    return {"feature_schema": schemas.pop(), "filia_versions": sorted(map(str, versions))}


def matrix(rows: list[dict], names: list[str], rule_features: bool) -> np.ndarray:
    x = np.array([[r["features"].get(k, np.nan) for k in names] for r in rows], dtype=np.float32)
    if rule_features:
        sev = np.array([[SEVERITY_RANK[r.get("severity")]] for r in rows], dtype=np.float32)
        x = np.hstack([x, sev])
    return x


def fold_of(key: str, k: int) -> int:
    """Stable fold for a group (crc32, not Python's salted hash)."""
    return zlib.crc32(key.encode()) % k


def group_folds(groups: list[str], k: int) -> np.ndarray:
    """K folds by group, balanced by size (largest groups first into the smallest fold);
    ties broken by a stable hash so the result does not depend on row order."""
    sizes: dict[str, int] = {}
    for g in groups:
        sizes[g] = sizes.get(g, 0) + 1
    k = max(1, min(k, len(sizes)))
    load = [0] * k
    where = {}
    for g in sorted(sizes, key=lambda g: (-sizes[g], fold_of(g, 1 << 30), g)):
        f = min(range(k), key=lambda i: (load[i], i))
        where[g] = f
        load[f] += sizes[g]
    return np.array([where[g] for g in groups])


# ---------------------------------------------------------------- model

def fit(x: np.ndarray, y: np.ndarray, args):
    import lightgbm as lgb

    m = lgb.LGBMClassifier(n_estimators=args.trees, num_leaves=31, learning_rate=0.05,
                           min_child_samples=10, subsample=0.8, subsample_freq=1,
                           colsample_bytree=0.8, random_state=args.seed, deterministic=True,
                           n_jobs=args.threads, verbose=-1)
    m.fit(x, y)
    return m


def score(m, x: np.ndarray) -> np.ndarray:
    return m.booster_.predict(x)


# ---------------------------------------------------------------- metrics

def threshold_at(neg: np.ndarray, fpr: float) -> float | None:
    """Score above which at most fpr of the negatives lie; None if too few negatives."""
    if len(neg) < round(1 / fpr):
        return None
    s = np.sort(neg)
    return float(s[int(math.ceil((1 - fpr) * len(s))) - 1])


def at_fpr(pos: np.ndarray, neg: np.ndarray, rules_pos: np.ndarray, rules_neg: np.ndarray,
           fpr: float) -> dict:
    """Model vs rules for one target FPR. pos/neg: model scores; rules_*: found by rules."""
    out: dict = {"target_fpr": fpr, "clean": int(len(neg)), "enough_clean": len(neg) >= round(1 / fpr)}
    thr = threshold_at(neg, fpr)
    rules_recall = float(rules_pos.mean()) if len(pos) else float("nan")
    rules_fp = int(rules_neg.sum())
    out["rules_recall"] = rules_recall
    out["rules_false_alarms"] = rules_fp
    out["rules_fpr"] = rules_fp / len(neg) if len(neg) else float("nan")
    if thr is None:
        out["note"] = (f"only {len(neg)} clean files: FPR {fpr:g} needs >= {round(1 / fpr)}; "
                       "recall at zero observed false alarms given instead (optimistic)")
        thr0 = float(neg.max()) if len(neg) else 0.0
        out["model_recall"] = None
        out["model_recall_at_zero_fp"] = float((pos > thr0).mean()) if len(pos) else float("nan")
        hit = pos > thr0
    else:
        hit = pos > thr
        out["model_recall"] = float(hit.mean()) if len(pos) else float("nan")
        out["uplift"] = out["model_recall"] - rules_recall
        out["threshold"] = thr
    out["only_model"] = int((hit & ~rules_pos).sum())
    out["only_rules"] = int((~hit & rules_pos).sum())
    # both together: the model may add at most (budget - rules' own false alarms) false alarms,
    # counted among clean files the rules leave alone
    budget = math.floor(fpr * len(neg)) - rules_fp
    if thr is not None and budget >= 0:
        free = np.sort(neg[~rules_neg])
        t2 = float(free[len(free) - budget - 1]) if budget < len(free) else -np.inf
        both = rules_pos | (pos > t2)
        out["rules_or_model_recall"] = float(both.mean()) if len(pos) else float("nan")
    elif thr is not None:
        out["rules_or_model_recall"] = None
        out["note"] = f"the rules alone already exceed FPR {fpr:g} on these clean files"
    return out


# ---------------------------------------------------------------- evaluation

def evaluate(rows: list[dict], args) -> dict:
    names = sorted({k for r in rows for k in r["features"]})
    x = matrix(rows, names, args.rule_features)
    y = np.array([int(r["label"]) for r in rows])
    fam = np.array([r["family"] for r in rows])
    groups = [str(r["group"]) for r in rows]
    rules = np.array([SEVERITY_RANK[r.get("severity")] >= RULES_MIN for r in rows])
    ids = [str(r.get("id", r.get("path", i))) for i, r in enumerate(rows)]
    clean = np.where(y == 0)[0]
    bad_fams = sorted(set(fam[y == 1]))
    k = args.folds
    cfold = np.full(len(rows), -1)
    cfold[clean] = group_folds([groups[i] for i in clean], k)
    k_clean = int(cfold[clean].max()) + 1 if len(clean) else 0

    report: dict = {"families": {}, "warnings": []}
    n_clean = len(clean)
    if n_clean < 10_000:
        report["warnings"].append(
            f"{n_clean} clean files: FPR 1e-4 needs >= 10000 clean files to mean anything; "
            "recall at 1e-4 is not reported")
    if k_clean < 2:
        report["warnings"].append("fewer than 2 clean groups: no grouped split possible")
        return report

    pooled_pos, pooled_neg_rows = [], []
    for f in bad_fams:
        held = np.where(fam == f)[0]
        others = np.where((y == 1) & (fam != f))[0]
        if len(others) == 0:
            report["warnings"].append(f"{f}: no other bad family to train on, skipped")
            continue
        neg_scores = np.zeros(len(rows))
        pos_scores = np.zeros(len(held))
        for fold in range(k_clean):
            tr = np.concatenate([others, clean[cfold[clean] != fold]])
            m = fit(x[tr], y[tr], args)
            te = clean[cfold[clean] == fold]
            neg_scores[te] = score(m, x[te])
            pos_scores += score(m, x[held]) / k_clean
        neg = neg_scores[clean]
        res = {"files": int(len(held)), "rules_recall": float(rules[held].mean()),
               "auc": auc(np.concatenate([neg, pos_scores]),
                          np.r_[np.zeros(len(neg)), np.ones(len(held))])}
        for fpr in FPRS:
            r = at_fpr(pos_scores, neg, rules[held], rules[clean], fpr)
            thr = r.get("threshold", float(neg.max()))
            only = [ids[i] for i, s in zip(held, pos_scores, strict=True)
                    if s > thr and not rules[i]]
            r["only_model_examples"] = only[: args.examples]
            res[f"fpr_{fpr:g}"] = r
        report["families"][f] = res
        pooled_pos.append((held, pos_scores))
        pooled_neg_rows.append(neg)
        print(f"  LOFO {f:<20} files {len(held):>6}  rules {res['rules_recall']:.3f}  "
              + "  ".join(_fmt(res[f'fpr_{p:g}']) for p in FPRS), file=sys.stderr)

    # all left-out families together: each family's files scored by its own LOFO models,
    # the threshold from the clean scores of each family's models (averaged recall per FPR)
    if report["families"]:
        summ = {}
        for fpr in FPRS:
            key = f"fpr_{fpr:g}"
            fams = report["families"].values()
            w = np.array([v["files"] for v in fams], dtype=float)

            def wmean(name, fams=fams, key=key, w=w):
                vals = [v[key].get(name) for v in fams]
                if any(v is None for v in vals):
                    return None
                return float(np.average(vals, weights=w))

            summ[key] = {"model_recall": wmean("model_recall"),
                         "model_recall_at_zero_fp": wmean("model_recall_at_zero_fp"),
                         "rules_recall": wmean("rules_recall"),
                         "rules_or_model_recall": wmean("rules_or_model_recall"),
                         "only_model": int(sum(v[key]["only_model"] for v in fams)),
                         "only_rules": int(sum(v[key]["only_rules"] for v in fams))}
            if summ[key]["model_recall"] is not None:
                summ[key]["uplift"] = summ[key]["model_recall"] - summ[key]["rules_recall"]
        report["lofo_all_families"] = summ
    report["rules_clean_false_alarms"] = int(rules[clean].sum())
    report["rules_fpr"] = float(rules[clean].mean())
    report["known_families"] = known_families(x, y, groups, rules, args)
    report["columns"] = names + (["rules.severity"] if args.rule_features else [])
    return report


def known_families(x, y, groups, rules, args) -> dict:
    """K-fold by group over all files: recall on families the model has seen."""
    folds = group_folds(groups, args.folds)
    k = int(folds.max()) + 1
    if k < 2:
        return {"note": "fewer than 2 groups"}
    s = np.zeros(len(y))
    for fold in range(k):
        tr, te = folds != fold, folds == fold
        if len(set(y[tr])) < 2:
            return {"note": "a fold has one class only"}
        s[te] = score(fit(x[tr], y[tr], args), x[te])
    out = {"auc": auc(s, y)}
    for fpr in FPRS:
        out[f"fpr_{fpr:g}"] = at_fpr(s[y == 1], s[y == 0], rules[y == 1], rules[y == 0], fpr)
    return out


def _fmt(r: dict) -> str:
    fpr = r["target_fpr"]
    if r["model_recall"] is None:
        return f"@{fpr:g}: n/a (zero-FP recall {r['model_recall_at_zero_fp']:.3f})"
    return f"@{fpr:g}: model {r['model_recall']:.3f} uplift {r['uplift']:+.3f} only-model {r['only_model']}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--index", type=Path, help="corpus index JSONL (features via FILia)")
    g.add_argument("--features", "--data", type=Path, dest="features",
                   help="features JSONL from features/filia_features.py")
    g.add_argument("--demo", action="store_true", help="synthetic rows (wiring test)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--filia", help="filia binary for --index (default: $FILIA or PATH)")
    ap.add_argument("--jobs", type=int, default=4, help="parallel `filia dev features` runs")
    ap.add_argument("--no-verify", action="store_true", help="skip the SHA-256 check (--index)")
    ap.add_argument("--features-out", type=Path, help="keep the extracted features (--index)")
    ap.add_argument("--folds", type=int, default=5, help="group folds of the clean files")
    ap.add_argument("--trees", type=int, default=200)
    ap.add_argument("--threads", type=int, default=0, help="LightGBM threads (0: all)")
    ap.add_argument("--rule-features", action="store_true",
                    help="also give the model the rules' highest severity (default: off, so "
                         "the model is measured on its own against the rules)")
    ap.add_argument("--examples", type=int, default=20, help="'only model' ids listed per family")
    ap.add_argument("--demo-clean", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args(argv)
    t0 = time.time()
    rows = load_rows(args)
    meta = check_rows(rows)
    y = np.array([int(r["label"]) for r in rows])
    report = {"data": {"files": len(rows), "clean": int((y == 0).sum()), "bad": int((y == 1).sum()),
                       "clean_groups": len({r["group"] for r in rows if r["label"] == 0}),
                       "bad_families": {f: int(sum(1 for r in rows if r["label"] == 1 and r["family"] == f))
                                        for f in sorted({r["family"] for r in rows if r["label"] == 1})},
                       **meta},
              "settings": {"folds": args.folds, "trees": args.trees, "seed": args.seed,
                           "rule_features": args.rule_features, "rules_found": "severity >= medium"}}
    print(f"M3: {len(rows)} files, {report['data']['clean']} clean", file=sys.stderr)
    report.update(evaluate(rows, args))
    names = report.get("columns") or sorted({k for r in rows for k in r["features"]})
    final = fit(matrix(rows, [c for c in names if c != "rules.severity"], args.rule_features), y, args)
    args.out.mkdir(parents=True, exist_ok=True)
    final.booster_.save_model(str(args.out / "m3_lightgbm.txt"))
    (args.out / "m3_columns.json").write_text(json.dumps(
        {"columns": names, "feature_schema": meta["feature_schema"],
         "filia_versions": meta["filia_versions"]}, indent=1))
    report["seconds"] = round(time.time() - t0, 1)
    (args.out / "m3_report.json").write_text(json.dumps(report, indent=1))
    for w in report["warnings"]:
        print(f"WARNING: {w}", file=sys.stderr)
    print(json.dumps({k: report[k] for k in ("data", "lofo_all_families", "warnings",
                                             "rules_fpr") if k in report}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
