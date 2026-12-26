"""Measure the extraction prototype on a ground-truth set made by eval/stego_tools.py.

    uv run --group prep python -I -m eval.extract.evaluate --gt GT_DIR --out RESULT_DIR \\
        [--window-bits 26] [--full-search 3] [--procs 3]

The Steghide seed search costs minutes of CPU per file over all 2^32 seeds. For the
measurement it runs over a window of 2^window-bits seeds: around the true seed for Steghide
files (the evaluation regenerates the passphrase from the generation seed: an oracle the real
tool does not have), at a random place for every other file the ``auto`` rule selects. The
false-hit rate per file is then extrapolated to the full space. ``--full-search N`` runs the
real full search on N Steghide files and N clean covers, for timing and as an end-to-end check.

Writes RESULT_DIR/reports.jsonl (one report per file, content replaced by hashes),
RESULT_DIR/metrics.json and RESULT_DIR/tables.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from eval import stego_tools as st

from . import attribute as at
from . import characterise as ch
from . import run as runner
from . import sandbox
from . import steghide as sh

EXPECTED = {"random": "probably encrypted", "aes-raw": "probably encrypted",
            "text": "plain text", "png": "known file type", "zip": "known file type",
            "openssl": "encrypted", "gpg": "encrypted"}
PRED_COLS = ["none", "steghide", "outguess", "f5", "jphide", "jsteg"]


def passphrase_of(row: dict, ratios: list[float]) -> str:
    """Regenerate the passphrase stego_tools drew (evaluation oracle only)."""
    if row.get("key_mode") == "nokey":
        return ""
    rng = st._rng(row["seed"], row["original_cover_id"], row["tool"])
    ratio = float(rng.choice(ratios))
    nbytes = max(1, int(ratio * row["nzac"] / 8))
    if row.get("message_kind", "random") == "random":
        rng.bytes(nbytes)
    pw = "".join(rng.choice(st.ALNUM, 20))
    if hashlib.sha256(pw.encode()).hexdigest() != row.get("passphrase_sha256"):
        raise ValueError(f"passphrase regeneration failed for {row['cover_id']}/{row['tool']}")
    return pw


def _window(center: int, bits: int) -> tuple[int, int]:
    half = 1 << (bits - 1)
    first = min(max(0, center - half), 0xFFFFFFFF - 2 * half + 1)
    return first, first + 2 * half - 1


def _one(job: tuple) -> dict:
    path, seed_range, defaults, mode = job
    rep = runner.analyse(Path(path), steghide=mode, threads=1, seed_range=seed_range,
                         defaults=defaults)
    return runner.strip(rep) | {"_data_sha": [hashlib.sha256(x["data"]).hexdigest()
                                              for x in rep["extractions"] if "data" in x]}


def characterisation_bench(n_per_kind: int, sizes=(64, 256, 1024, 8192)) -> dict:
    """Verdict accuracy of characterise() on freshly generated messages of every kind."""
    out = {}
    for kind in st.MESSAGE_KINDS:
        ok, tot, conf = 0, 0, Counter()
        for i in range(n_per_kind):
            size = sizes[i % len(sizes)]
            data, _ = st.make_message(kind, st._rng("bench", kind, i), size)
            v = ch.characterise(data)["verdict"]
            conf[v] += 1
            ok += v == EXPECTED[kind]
            tot += 1
        out[kind] = {"accuracy": round(ok / tot, 3), "n": tot, "verdicts": dict(conf)}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--gt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--window-bits", type=int, default=26)
    ap.add_argument("--full-search", type=int, default=0)
    ap.add_argument("--full-threads", type=int, default=2)
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="at most N files per group (0: all)")
    ap.add_argument("--bench", type=int, default=40, help="messages per kind for the "
                    "characterisation benchmark (0: skip)")
    args = ap.parse_args(argv)
    gt, out = args.gt.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    summary = json.loads((gt / "summary.json").read_text())
    ratios = [float(r) for r in summary["args"]["ratios"]]

    files: list[dict] = []  # path, truth group, tool, row
    per_group = Counter()
    for c in (json.loads(x) for x in open(gt / "covers.jsonl")):
        g = f"clean~{c['matched_tool']}" if c.get("matched_tool") else "clean"
        if args.limit and per_group[g] >= args.limit:
            continue
        per_group[g] += 1
        files.append({"path": str(gt / c["path"]), "group": g, "tool": None, "row": c})
    for s in (json.loads(x) for x in open(gt / "stego.jsonl")):
        g = s["tool"]
        if args.limit and per_group[g] >= args.limit:
            continue
        per_group[g] += 1
        files.append({"path": str(gt / s["path"]), "group": g, "tool": s["tool"], "row": s})

    # seed windows (auto rule decides which files get a search)
    full_left = {"steghide": args.full_search, "clean": args.full_search}
    for f in files:
        p = Path(f["path"])
        a = at.attribute(p, stats=False)
        f["auto_search"] = runner._steghide_wanted("auto", a)
        rng = None
        if f["auto_search"]:
            if f["tool"] == "steghide":
                center = sh.seed_of(passphrase_of(f["row"], ratios))
            else:
                center = int.from_bytes(hashlib.sha256(f["path"].encode()).digest()[:4], "big")
            rng = _window(center, args.window_bits)
            key = "steghide" if f["tool"] == "steghide" else ("clean" if f["group"] == "clean" else None)
            if key and full_left[key] > 0:
                full_left[key] -= 1
                f["full"] = True
                rng = None
        f["range"] = rng
        empty = False
        try:
            e = sh.decode(sh.sample_parities(p), sh.seed_of(""))
            empty = bool(e and e.encrypted)
        except Exception:
            pass
        f["sandbox_tools"] = runner.default_jobs(p, a, empty)

    # sandbox pass (default keys), in chunks
    t0 = time.time()
    sjobs = [(t, Path(f["path"]), i) for i, f in enumerate(files) for t in f["sandbox_tools"]]
    defaults: dict[int, dict] = defaultdict(dict)
    if sandbox.available():
        for k in range(0, len(sjobs), 60):
            chunk = sjobs[k : k + 60]
            res = sandbox.extract_defaults([(t, p) for t, p, _ in chunk])
            for j, (t, _, i) in enumerate(chunk):
                defaults[i][t] = res.get(j, {"status": "not_run", "data": None})
            print(f"sandbox {k + len(chunk)}/{len(sjobs)} ({time.time() - t0:.0f} s)",
                  file=sys.stderr, flush=True)
    else:
        print("sandbox image missing: default-key attempts skipped", file=sys.stderr)

    # full searches first, one at a time with more threads
    reports: list[dict | None] = [None] * len(files)
    for i, f in enumerate(files):
        if f.get("full"):
            ts = time.time()
            rep = runner.analyse(Path(f["path"]), steghide="always", threads=args.full_threads,
                                 defaults=defaults.get(i))
            reports[i] = runner.strip(rep) | {"_data_sha": [
                hashlib.sha256(x["data"]).hexdigest() for x in rep["extractions"] if "data" in x]}
            print(f"full search {Path(f['path']).name}: {time.time() - ts:.0f} s, "
                  f"{rep['message']}", file=sys.stderr, flush=True)
    todo = [(i, (f["path"], f["range"], defaults.get(i), "always" if f["range"] else "never"))
            for i, f in enumerate(files) if reports[i] is None]
    with ProcessPoolExecutor(max_workers=args.procs) as pool:
        for n, (i, rep) in enumerate(zip([i for i, _ in todo],
                                         pool.map(_one, [j for _, j in todo], chunksize=4), strict=True), 1):
            reports[i] = rep
            if n % 50 == 0:
                print(f"analysed {n}/{len(todo)} ({time.time() - t0:.0f} s)", file=sys.stderr,
                      flush=True)

    with open(out / "reports.jsonl", "w") as fo:
        for f, r in zip(files, reports, strict=True):
            fo.write(json.dumps({"truth": {"group": f["group"], "tool": f["tool"],
                                           "kind": f["row"].get("message_kind"),
                                           "key_mode": f["row"].get("key_mode"),
                                           "payload_ratio": f["row"].get("payload_ratio")},
                                 "search": "full" if f.get("full") else
                                 ("window" if f["range"] else "none"), **r}) + "\n")
    metrics = compute_metrics(files, reports, args.window_bits)
    if args.bench:
        metrics["characterisation_bench"] = characterisation_bench(args.bench)
    metrics["seconds"] = round(time.time() - t0)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    (out / "tables.md").write_text(tables(metrics))
    print(tables(metrics))
    return 0


def compute_metrics(files: list[dict], reports: list[dict], window_bits: int) -> dict:
    groups = sorted({f["group"] for f in files}, key=lambda g: (g.startswith("clean"), g))
    conf = {g: Counter() for g in groups}
    evid = {g: Counter() for g in groups}
    per_tool = defaultdict(lambda: Counter())
    verdicts = defaultdict(Counter)
    steghide_layer = Counter()
    noise = Counter()
    claimed = Counter()
    false_hits_window, windows = 0, 0
    search_seconds = {"window": [], "full": []}
    for f, r in zip(files, reports, strict=True):
        g = f["group"]
        conf[g][r["tool"] or "none"] += 1
        claimed[g] += r["message"].startswith("hidden data")
        evid[g][r["evidence"] or "none"] += 1
        for n in r.get("noise", []):
            noise[(g, n["tool"])] += 1
        s = r.get("steghide_search")
        if s:
            search_seconds["full" if f.get("full") else "window"].append(s["seconds"])
        steg_items = [x for x in r["extractions"] if x["tool"] == "steghide"]
        if f["range"] is not None and f["tool"] != "steghide":
            windows += 1
            false_hits_window += sum(1 for x in steg_items if x["method"] == "seed search")
        if f["tool"] is None:
            continue
        t = f["tool"]
        row = f["row"]
        pt = per_tool[t]
        pt["files"] += 1
        pt[f"key:{row['key_mode']}"] += 1
        pt["attributed"] += r["tool"] == t
        pt["attributed_by_extraction"] += r["tool"] == t and r["evidence"] == "extraction"
        exact = row["payload_sha256"] in r.get("_data_sha", [])
        pt["extracted_exact"] += exact
        pt[f"extracted_exact:{row['key_mode']}"] += exact
        if t == "steghide" and steg_items:
            h = steg_items[0]["header"]
            pt["steghide_header_found"] += 1
            want_enc = row["key_mode"] != "noenc"
            steghide_layer[(want_enc, h["encrypted"])] += 1
        if exact:
            x = next(x for x in r["extractions"] if x.get("data", {}).get("sha256") ==
                     row["payload_sha256"])
            v = x["characterisation"]["verdict"]
            verdicts[row["message_kind"]][v] += 1
    out = {
        "groups": groups,
        "confusion": {g: dict(conf[g]) for g in groups},
        "evidence": {g: dict(evid[g]) for g in groups},
        "data_claimed": dict(claimed),
        "per_tool": {t: dict(c) for t, c in sorted(per_tool.items())},
        "verdict_on_extracted": {k: dict(v) for k, v in sorted(verdicts.items())},
        "verdict_accuracy_on_extracted": {
            k: round(v[EXPECTED[k]] / max(1, sum(v.values())), 3) for k, v in sorted(verdicts.items())},
        "steghide_encryption_layer": {f"truth_encrypted={a},header_encrypted={b}": n
                                      for (a, b), n in steghide_layer.items()},
        "noise_outputs": {f"{g}|{t}": n for (g, t), n in sorted(noise.items())},
        "steghide_false_hits": {"windows": windows, "window_bits": window_bits,
                                "false_hits": false_hits_window,
                                "expected_per_file_full_space": round(
                                    false_hits_window / max(1, windows) * 2 ** (32 - window_bits), 4)},
        "search_seconds": {k: (round(float(np.median(v)), 1) if v else None, len(v))
                           for k, v in search_seconds.items()},
        "auto_search_files": sum(1 for f in files if f["range"] is not None or f.get("full")),
    }
    return out


def tables(m: dict) -> str:
    lines = ["### Attribution (rows: truth, columns: tool reported)", "",
             "| truth | n | " + " | ".join(PRED_COLS) + " |",
             "|---|---|" + "---|" * len(PRED_COLS)]
    for g in m["groups"]:
        c = m["confusion"][g]
        n = sum(c.values())
        lines.append(f"| {g} | {n} | " + " | ".join(str(c.get(k, 0)) for k in PRED_COLS) + " |")
    lines += ["", "### Evidence behind the reported tool", "",
              "| truth | extraction | statistics | encoder only | none | data claimed |",
              "|---|---|---|---|---|---|"]
    for g in m["groups"]:
        e = m["evidence"][g]
        lines.append(f"| {g} | {e.get('extraction', 0)} | {e.get('statistics', 0)} | "
                     f"{e.get('encoder', 0)} | {e.get('none', 0)} | {m['data_claimed'].get(g, 0)} |")
    lines += ["", "### Per tool", "",
              "| tool | files | attributed | by extraction | byte-exact extraction | "
              "exact (user key) | exact (no key / noenc) | Steghide header |",
              "|---|---|---|---|---|---|---|---|"]
    for t, c in m["per_tool"].items():
        u = f"{c.get('extracted_exact:user', 0)}/{c.get('key:user', 0)}"
        nk = sum(c.get(f"extracted_exact:{k}", 0) for k in ("nokey", "noenc"))
        nkn = sum(c.get(f"key:{k}", 0) for k in ("nokey", "noenc"))
        lines.append(f"| {t} | {c['files']} | {c['attributed']} | {c['attributed_by_extraction']} "
                     f"| {c['extracted_exact']} | {u} | {nk}/{nkn} | "
                     f"{c.get('steghide_header_found', '-')} |")
    lines += ["", "### Characterisation verdict on byte-exact extractions", "",
              "| message kind | expected | n | accuracy | verdicts |", "|---|---|---|---|---|"]
    for k, v in m["verdict_on_extracted"].items():
        lines.append(f"| {k} | {EXPECTED[k]} | {sum(v.values())} | "
                     f"{m['verdict_accuracy_on_extracted'][k]} | {v} |")
    if "characterisation_bench" in m:
        lines += ["", "### Characterisation on generated messages (64 B - 8 KiB)", "",
                  "| kind | expected | accuracy | verdicts |", "|---|---|---|---|"]
        for k, v in m["characterisation_bench"].items():
            lines.append(f"| {k} | {EXPECTED[k]} | {v['accuracy']} | {v['verdicts']} |")
    lines += ["", f"Steghide encryption layer (truth vs header): {m['steghide_encryption_layer']}",
              f"Steghide false hits: {m['steghide_false_hits']}",
              f"Seed search seconds (median, n): {m['search_seconds']}",
              f"Default-key outputs treated as noise: {m['noise_outputs']}"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
