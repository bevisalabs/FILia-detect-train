"""Detection matrix: what each FILia component (and any extra engine) adds on the shared corpus.

Runs ``filia dev features --no-config --set …`` over every file of ``corpus/index.jsonl`` (several processes
at once), maps every rule that fires on a file or on anything inside it to a component
(eval/components.py), and writes:

- ``matrix.json``: per component (and per rule set category and per rule): detections on the
  bad set, unique detections (no other component detects the file), recall per family,
  false alarms per 100,000 clean files (overall and per clean source), files not inspected;
- ``matrix.md``: the same as readable tables, plus the bets under review (bitstream rules on
  camera media, YARA/ClamAV, sandbox);
- ``files.jsonl``: per file, its label, family and the rules/components that fired.

A detection is a finding of at least ``--min-severity`` (default medium) on the file or on
any file inside it. The severity of each rule comes from ``filia rules list`` (the loaded rule
sets); the ``severity`` field of every ``filia dev features`` line (highest severity of the rules
that fired on it) is kept per file and checked against it.

FILia always runs with ``--no-config`` (a stray ``./filia.toml`` must not change results); the
harness options become ``--set`` keys (``--time-limit`` -> ``inspect.time_limit``, ``--rules`` ->
``inspect.rules``, ``--models``/``--models-manifest`` -> ``inspect.models``/``models_manifest``,
archives opened unless ``--no-open-archives``); ``--set KEY=VALUE`` passes any other key.

Optional components that are off by default in FILia's scans (steganography: a slow model in the
model bundle, enabled only on request) are evaluated only when asked for: their results enter
with ``--engine stego=FILE.jsonl`` (component ``stego``), or, once FILia runs them itself, with
the ``--set`` key that turns them on.

Extra engines (ClamAV, the sandbox, a model run outside FILia) enter the same matrix with
``--engine NAME=FILE.jsonl``; each line is one finding or one "inspected" mark:

    {"path": "<index path>" | "sha256": "...", "rule": "Win.Test.EICAR", "severity": "high"}
    {"path": "...", "inspected": true}             # inspected, nothing found
    {"path": "...", "inspected": false, "why": "timeout"}

``rule`` defaults to the engine name, ``severity`` to high, ``component`` to the engine name.

    uv run python -I -m eval.matrix --filia /home/user/target-int/release/filia \\
        --index /home/user/corpus-data/corpus/index.jsonl --out /home/user/corpus-data/results/run1
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from eval.components import COVERAGE_RULES, STAGE_OF_COMPONENT, Mapper, categories_from_detect
from features.filia_features import config_args

SEVERITIES = {"info": 0, "low": 1, "medium": 2, "high": 3}
PER = 100_000


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


# ------------------------------------------------------------------ inputs


def read_index(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                for k in ("path", "sha256", "label", "family", "group", "source", "license"):
                    if k not in r:
                        raise ValueError(f"{path}: line without {k}: {line[:200]}")
                rows.append(r)
    return rows


_RULE_LINE = re.compile(r"^\s*(HIGH|MEDIUM|LOW|INFO)\s+([A-Z]+-\d+)\s+(.*)$")


def rule_severities(filia: str, config: list[str]) -> dict[str, tuple[str, str]]:
    """Rule id -> (severity, title), as ``filia rules list`` lists the loaded rule sets.
    ``config``: the same ``--no-config --set …`` arguments as the features run."""
    cmd = [filia, "rules", "list", *config]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True,
                         env=dict(os.environ, NO_COLOR="1")).stdout
    sev = {}
    for line in out.splitlines():
        m = _RULE_LINE.match(re.sub(r"\x1b\[[0-9;]*m", "", line))
        if m:
            sev[m.group(2)] = (m.group(1).lower(), m.group(3).strip())
    if not sev:
        raise RuntimeError("`filia rules list` listed no rules")
    return sev


# ------------------------------------------------------------------ running FILia


def _run_batch(filia: str, files: list[str], extra: list[str], timeout: int) -> tuple[list[dict], dict[str, str]]:
    """Runs one ``filia dev features`` process; returns its lines and per-file problems."""
    with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as tf:
        out = tf.name
    try:
        cmd = [filia, "dev", "features", *extra, "-o", out, "--", *files]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                           errors="replace")
        lines = []
        with open(out, encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    lines.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        problems = {}
        tops = {x["path"] for x in lines if not x.get("inside")}
        for fpath in files:
            if fpath not in tops:
                problems[fpath] = f"no result (exit {p.returncode}): {p.stderr.strip()[-300:]}"
        return lines, problems
    except subprocess.TimeoutExpired:
        return [], {f: f"batch timeout after {timeout}s" for f in files}
    finally:
        try:
            os.unlink(out)
        except OSError:
            pass


def run_filia(filia: str, files: list[str], cache: Path, jobs: int, batch: int, extra: list[str],
              time_limit: int) -> dict[str, dict]:
    """Per absolute path: {"rules": set, "inside_rules": set, "labels": dict, "severity": str|None,
    "error": str|None} ("severity": highest ``severity`` of the file's lines and those inside it).

    Completed results are appended to ``cache`` (JSONL), so an interrupted run resumes."""
    def stamp(p: str) -> list[int]:
        st = os.stat(p)
        return [st.st_size, st.st_mtime_ns]

    done: dict[str, dict] = {}
    if cache.exists():
        with open(cache, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                # a file changed since (regenerated, re-fetched) is inspected again
                if os.path.exists(r["path"]) and r.get("stamp") == stamp(r["path"]):
                    done[r["path"]] = r
    todo = [f for f in files if f not in done]
    log(f"filia: {len(files) - len(todo)} cached, {len(todo)} to inspect with {jobs} processes")
    # big files alone, small ones together: keeps the processes busy evenly
    todo.sort(key=lambda p: -os.path.getsize(p))
    batches, cur, cur_bytes = [], [], 0
    for f in todo:
        cur.append(f)
        cur_bytes += os.path.getsize(f)
        if len(cur) >= batch or cur_bytes > 256 << 20:
            batches.append(cur)
            cur, cur_bytes = [], 0
    if cur:
        batches.append(cur)
    timeout = max(600, time_limit * 4) if time_limit else 3600

    def summarise(lines: list[dict], problems: dict[str, str], fl: list[str]) -> list[dict]:
        per = {f: {"path": f, "rules": set(), "inside_rules": set(), "labels": {}, "inside": 0,
                   "severity": None, "error": problems.get(f)} for f in fl}
        for x in lines:
            r = per.get(x["path"])
            if r is None:
                continue
            s = x.get("severity")
            if s in SEVERITIES and (r["severity"] is None or SEVERITIES[s] > SEVERITIES[r["severity"]]):
                r["severity"] = s
            if x.get("inside"):
                r["inside_rules"].update(x.get("rules", []))
                r["inside"] += 1
            else:
                r["rules"].update(x.get("rules", []))
                r["labels"] = x.get("labels", {})
        return [{**r, "rules": sorted(r["rules"]), "inside_rules": sorted(r["inside_rules"]), "stamp": stamp(r["path"])}
                for r in per.values()]

    t0, n = time.time(), 0
    with open(cache, "a", encoding="utf-8") as out, ThreadPoolExecutor(jobs) as ex:
        futs = {ex.submit(_run_batch, filia, b, extra, timeout): b for b in batches}
        for fu in as_completed(futs):
            b = futs[fu]
            lines, problems = fu.result()
            if problems and len(b) > 1:
                # one bad file must not cost the whole batch: retry the failed ones alone
                again = [f for f in b if f in problems]
                for f in again:
                    ln, pr = _run_batch(filia, [f], extra, timeout)
                    lines += ln
                    problems.pop(f, None)
                    problems.update(pr)
            for r in summarise(lines, problems, b):
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
                done[r["path"]] = r
            out.flush()
            n += len(b)
            if n % 1000 < len(b) or n == len(todo):
                rate = n / max(1e-9, time.time() - t0)
                log(f"filia: {n}/{len(todo)} files ({rate:.0f}/s)")
    return done


def yara_active(filia: str, extra: list[str], files: list[str]) -> bool:
    """Whether this FILia, with these arguments, runs YARA rule sets (it says so on stderr)."""
    probe = next((f for f in files if os.path.isfile(f)), None)
    if probe is None:
        return False
    p = subprocess.run([filia, "dev", "features", *extra, "-o", os.devnull, "--", probe],
                       capture_output=True, text=True, errors="replace")
    return "YARA: rule sets" in p.stderr


def severity_mismatches(results: dict[str, dict], sev: dict[str, tuple[str, str]]) -> int:
    """Files whose highest line ``severity`` (from ``filia dev features``) differs from the highest
    severity of their rules as ``filia rules list`` gives it (should be 0)."""
    n = 0
    for r in results.values():
        if r.get("error") or "severity" not in r:
            continue
        ranks = [SEVERITIES[sev[x][0]] for x in set(r["rules"]) | set(r["inside_rules"]) if x in sev]
        want = max(ranks) if ranks else None
        got = SEVERITIES.get(r["severity"]) if r["severity"] else None
        n += want != got
    return n


# ------------------------------------------------------------------ extra engines


def read_engine(name: str, path: Path, by_path: dict[str, dict], by_sha: dict[str, list[dict]]):
    """Findings and inspected marks of an extra engine, keyed by index path."""
    hits: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    inspected: dict[str, bool] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            x = json.loads(line)
            if "path" in x:
                keys = [x["path"]] if x["path"] in by_path else []
            else:
                keys = [r["path"] for r in by_sha.get(x.get("sha256", ""), [])]
            for k in keys:
                if "inspected" in x and "rule" not in x:
                    inspected[k] = bool(x["inspected"])
                    continue
                inspected.setdefault(k, True)
                hits[k].append((x.get("component", name), x.get("rule", name),
                                str(x.get("severity", "high")).lower()))
    return hits, inspected


# ------------------------------------------------------------------ the matrix


def _rate(n: int, d: int) -> float | None:
    return None if d == 0 else n / d


def build_matrix(index: list[dict], results: dict[str, dict], sev: dict[str, tuple[str, str]],
                 mapper: Mapper, min_sev: str, corpus: Path,
                 engines: dict[str, tuple[dict, dict]] | None = None,
                 active: list[str] | None = None) -> tuple[dict, list[dict]]:
    """``active``: components that ran (listed with zeros when nothing fired)."""
    engines = engines or {}
    active = list(active or []) + list(engines)
    thr = SEVERITIES[min_sev]
    files = []
    for r in index:
        res = results.get(str(corpus / r["path"]))
        hits = []  # (component, category, rule, severity)
        error = None
        if res is None:
            error = "not run"
        else:
            error = res.get("error")
            for rule in sorted(set(res["rules"]) | set(res["inside_rules"])):
                s = sev.get(rule, ("unknown", ""))[0]
                hits.append((mapper.component(rule), mapper.category(rule), rule, s))
        eng_state = {}
        for name, (ehits, insp) in engines.items():
            eng_state[name] = insp.get(r["path"])
            for comp, rule, s in ehits.get(r["path"], []):
                hits.append((comp, f"engine/{name}", rule, s))
        files.append({**r, "hits": hits, "error": error, "engines": eng_state,
                      "detected_type": (res or {}).get("labels", {}).get("detected", "")})

    bad = [f for f in files if f["label"] == 1]
    clean = [f for f in files if f["label"] == 0]
    fam_total = Counter(f["family"] for f in bad)

    def level(key_index: int) -> dict:
        """Matrix at one level: 0 component, 1 category, 2 rule."""
        det: dict[str, set] = defaultdict(set)  # key -> paths with a hit >= thr
        det_any: dict[str, set] = defaultdict(set)  # any severity
        per_file: dict[str, set] = {}
        for f in files:
            keys = set()
            for h in f["hits"]:
                det_any[h[key_index]].add(f["path"])
                if SEVERITIES.get(h[3], 3) >= thr:
                    det[h[key_index]].add(f["path"])
                    keys.add(h[key_index])
            per_file[f["path"]] = keys
        out = {}
        for k in sorted(set(det) | set(det_any) | (set(active) if key_index == 0 else set())):
            bad_hits = [f for f in bad if f["path"] in det[k]]
            uniq = [f for f in bad_hits if per_file[f["path"]] == {k}]
            clean_hits = [f for f in clean if f["path"] in det[k]]
            fam = Counter(f["family"] for f in bad_hits)
            src_fa = Counter(f["source"] for f in clean_hits)
            src_tot = Counter(f["source"] for f in clean)
            out[k] = {
                "detections": len(bad_hits),
                "unique_detections": len(uniq),
                "unique_families": dict(Counter(f["family"] for f in uniq)),
                "recall": _rate(len(bad_hits), len(bad)),
                "recall_per_family": {fm: _rate(fam.get(fm, 0), n) for fm, n in sorted(fam_total.items())},
                "false_alarms": len(clean_hits),
                "false_alarms_per_100k": None if not clean else len(clean_hits) / len(clean) * PER,
                "false_alarms_per_source": {s: {"files": src_fa[s], "of": src_tot[s],
                                                "per_100k": src_fa[s] / src_tot[s] * PER}
                                            for s in sorted(src_fa)},
                "false_alarm_groups": dict(Counter(f["group"] for f in clean_hits).most_common(20)),
                "false_alarm_examples": [f["path"] for f in clean_hits[:10]],
                "detected_families": dict(sorted(fam.items())),
                "bad_any_severity": sum(1 for f in bad if f["path"] in det_any[k]),
                "clean_any_severity": sum(1 for f in clean if f["path"] in det_any[k]),
            }
            if key_index == 0:
                out[k]["stage"] = STAGE_OF_COMPONENT.get(k, "extra engine" if k in engines else "?")
        return out

    def union(pred) -> dict:
        hit = {f["path"] for f in files if any(SEVERITIES.get(h[3], 3) >= thr and pred(h) for h in f["hits"])}
        fam = Counter(f["family"] for f in bad if f["path"] in hit)
        fa = sum(1 for f in clean if f["path"] in hit)
        return {
            "detections": len([f for f in bad if f["path"] in hit]),
            "recall": _rate(len([f for f in bad if f["path"] in hit]), len(bad)),
            "recall_per_family": {fm: _rate(fam.get(fm, 0), n) for fm, n in sorted(fam_total.items())},
            "false_alarms": fa,
            "false_alarms_per_100k": None if not clean else fa / len(clean) * PER,
        }

    filia_comps = lambda h: not h[1].startswith("engine/")  # noqa: E731
    not_inspected = [f for f in files if f["error"]]
    m = {
        "min_severity": min_sev,
        "active_components": sorted(set(active)),
        "corpus": {
            "files": len(files), "bad": len(bad), "clean": len(clean),
            "bad_families": dict(sorted(fam_total.items())),
            "clean_sources": dict(sorted(Counter(f["source"] for f in clean).items())),
            "bad_sources": dict(sorted(Counter(f["source"] for f in bad).items())),
        },
        "filia": {
            "not_inspected": len(not_inspected),
            "not_inspected_examples": [{"path": f["path"], "why": f["error"]} for f in not_inspected[:20]],
            "type_not_identified": sum(1 for f in files if not f["error"] and not f["detected_type"]),
            "coverage_findings": {rid: {"why": why,
                                        "bad": sum(1 for f in bad if any(h[2] == rid for h in f["hits"])),
                                        "clean": sum(1 for f in clean if any(h[2] == rid for h in f["hits"]))}
                                  for rid, why in COVERAGE_RULES.items()},
        },
        "engines": {name: {"inspected": sum(1 for f in files if f["engines"].get(name) is True),
                           "not_inspected": sum(1 for f in files if f["engines"].get(name) is False),
                           "no_record": sum(1 for f in files if f["engines"].get(name) is None)}
                    for name in engines},
        "all_filia": union(filia_comps),
        "all_engines": union(lambda h: True),
        "missed_by_all": sorted({f["family"] for f in bad} - set()),  # filled below
        "components": level(0),
        "categories": level(1),
        "rules": level(2),
    }
    missed = Counter(f["family"] for f in bad
                     if not any(SEVERITIES.get(h[3], 3) >= thr for h in f["hits"]))
    m["missed_by_all"] = dict(sorted(missed.items()))
    m["missed_examples"] = [f["path"] for f in bad
                            if not any(SEVERITIES.get(h[3], 3) >= thr for h in f["hits"])][:40]
    per_file = [{"path": f["path"], "label": f["label"], "family": f["family"], "source": f["source"],
                 "group": f["group"], "error": f["error"], "detected_type": f["detected_type"],
                 "rules": sorted({h[2] for h in f["hits"]}),
                 "components": sorted({h[0] for h in f["hits"] if SEVERITIES.get(h[3], 3) >= thr})}
                for f in files]
    return m, per_file


# ------------------------------------------------------------------ markdown


def _pct(x: float | None) -> str:
    return "–" if x is None else f"{100 * x:.0f}%"


def _fa(x: float | None) -> str:
    return "–" if x is None else (f"{x:,.0f}" if x >= 10 else f"{x:.1f}")


def _ci_upper_per_100k(k: int, n: int) -> str:
    """Rough 95% upper bound per 100k (rule of three for k = 0, Wilson otherwise)."""
    if n == 0:
        return "–"
    if k == 0:
        return f"{3 / n * PER:,.0f}"
    z = 1.96
    p = k / n
    hi = (p + z * z / (2 * n) + z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)
    return f"{hi * PER:,.0f}"


BITSTREAM_RULES = ("FM-090", "FM-091", "FM-092")


def bets_markdown(m: dict) -> list[str]:
    """The decisions the corpus is meant to settle (docs/EVALUATION.md, "The bets")."""
    c, comps, rules = m["corpus"], m["components"], m["rules"]
    L = ["## The bets", ""]
    L.append("### Bitstream checks (FM-090…092): hits on the bad set vs false alarms on real media")
    L.append("")
    L.append("| Rule | Bad files | Unique (component level) | Families hit | Clean files (any sev.) | Clean sources | Clean groups (e.g. camera model) |")
    L.append("|---|---:|---:|---|---:|---|---|")
    for rid in BITSTREAM_RULES:
        v = rules.get(rid)
        if not v:
            L.append(f"| {rid} | 0 | 0 | – | 0 | – | – |")
            continue
        fams = ", ".join(f"{k} {n}" for k, n in v["detected_families"].items()) or "–"
        srcs = ", ".join(f"{k} {x['files']}/{x['of']}" for k, x in v["false_alarms_per_source"].items()) or "–"
        groups = ", ".join(v["false_alarm_groups"]) or "–"
        L.append(f"| {rid} | {v['detections']} | {v['unique_detections']} | {fams} | {v['clean_any_severity']} | {srcs} | {groups} |")
    b = comps.get("bitstream")
    if b:
        L.append("")
        L.append(f"Component total: {b['detections']} bad files, {b['unique_detections']} found by no other component; "
                 f"{b['false_alarms']} of {c['clean']:,} clean files ({_fa(b['false_alarms_per_100k'])} per 100k, "
                 f"95% upper bound {_ci_upper_per_100k(b['false_alarms'], c['clean'])}).")
    L.append("")
    L.append("### YARA / ClamAV, sandbox, tree model, steganography")
    L.append("")
    for comp, what in [("yara", "YARA rule sets (FM-080)"), ("clamav", "ClamAV (extra engine)"),
                       ("sandbox", "sandbox (extra engine)"), ("tree-model", "tree model"),
                       ("stego", "steganography model (optional, off by default in scans)")]:
        v = comps.get(comp)
        if v:
            L.append(f"- {what}: {v['detections']} bad files, **{v['unique_detections']} unique**, "
                     f"{v['false_alarms']} false alarms ({_fa(v['false_alarms_per_100k'])} per 100k).")
        else:
            L.append(f"- {what}: not measured in this run (no results for this component).")
    L.append("")
    return L


def to_markdown(m: dict, title: str, run_info: dict) -> str:
    c = m["corpus"]
    L = [f"# {title}", ""]
    L.append(f"Corpus: **{c['files']:,} files**, {c['bad']:,} bad, **{c['clean']:,} clean**. "
             f"Detection = finding of at least **{m['min_severity']}** on the file or anything inside it.")
    for k, v in run_info.items():
        L.append(f"- {k}: {v}")
    L.append("")
    L.append("## Components")
    L.append("")
    L.append("| Component | Stage | Detections (bad) | Unique | Recall | False alarms (clean) | per 100k clean | 95% upper per 100k |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|")
    comps = sorted(m["components"].items(), key=lambda kv: (-kv[1]["detections"], kv[0]))
    for k, v in comps:
        L.append(f"| {k} | {v.get('stage', '')} | {v['detections']} | {v['unique_detections']} | {_pct(v['recall'])} | "
                 f"{v['false_alarms']} | {_fa(v['false_alarms_per_100k'])} | {_ci_upper_per_100k(v['false_alarms'], c['clean'])} |")
    a = m["all_filia"]
    L.append(f"| **all FILia** | | **{a['detections']}** | | **{_pct(a['recall'])}** | **{a['false_alarms']}** | "
             f"**{_fa(a['false_alarms_per_100k'])}** | {_ci_upper_per_100k(a['false_alarms'], c['clean'])} |")
    if m["engines"]:
        a = m["all_engines"]
        L.append(f"| **FILia + engines** | | **{a['detections']}** | | **{_pct(a['recall'])}** | **{a['false_alarms']}** | "
                 f"**{_fa(a['false_alarms_per_100k'])}** | |")
    L.append("")
    f = m["filia"]
    L.append(f"Not inspected by FILia (no result, crash or timeout): **{f['not_inspected']}**; "
             f"content type not identified: {f['type_not_identified']}.")
    if f.get("severity_mismatches"):
        L.append(f"- files whose `filia dev features` line severity differs from `filia rules list`: "
                 f"{f['severity_mismatches']}")
    for rid, v in f["coverage_findings"].items():
        L.append(f"- {rid} ({v['why']}): {v['bad']} bad, {v['clean']} clean files")
    for name, v in m["engines"].items():
        L.append(f"- engine {name}: {v['inspected']} inspected, {v['not_inspected']} not inspected, "
                 f"{v['no_record']} without a record")
    L.append("")
    # recall per family
    fams = list(c["bad_families"])
    cols = [k for k, _ in comps if m["components"][k]["detections"] > 0]
    L.append("## Recall per family")
    L.append("")
    L.append("| Family | n | " + " | ".join(cols) + " | all FILia |")
    L.append("|---|---:|" + "---:|" * (len(cols) + 1))
    for fm in fams:
        row = [_pct(m["components"][k]["recall_per_family"].get(fm)) for k in cols]
        L.append(f"| {fm} | {c['bad_families'][fm]} | " + " | ".join(row) + f" | {_pct(m['all_filia']['recall_per_family'].get(fm))} |")
    L.append("")
    if m["missed_by_all"]:
        L.append("Bad files no component detects: " + ", ".join(f"{k} {v}" for k, v in m["missed_by_all"].items()) + ".")
        L.append("")
    # false alarms by clean source
    L.append("## False alarms per clean source")
    L.append("")
    srcs = list(c["clean_sources"])
    fa_cols = [k for k, _ in comps if m["components"][k]["false_alarms"] > 0]
    L.append("| Clean source | files | " + " | ".join(fa_cols) + " |")
    L.append("|---|---:|" + "---:|" * len(fa_cols))
    for s in srcs:
        row = []
        for k in fa_cols:
            v = m["components"][k]["false_alarms_per_source"].get(s)
            row.append("0" if not v else f"{v['files']} ({_fa(v['per_100k'])}/100k)")
        L.append(f"| {s} | {c['clean_sources'][s]} | " + " | ".join(row) + " |")
    L.append("")
    L += bets_markdown(m)
    # rules
    L.append("## Rules (medium and above count; low/info shown as 'any severity')")
    L.append("")
    L.append("| Rule | Category | Bad files | Unique | Clean files | per 100k clean | Bad (any sev.) | Clean (any sev.) |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|")
    cat_of = run_info.get("_cat_of", {})
    for k, v in sorted(m["rules"].items()):
        L.append(f"| {k} | {cat_of.get(k, '')} | {v['detections']} | {v['unique_detections']} | {v['false_alarms']} | "
                 f"{_fa(v['false_alarms_per_100k'])} | {v['bad_any_severity']} | {v['clean_any_severity']} |")
    L.append("")
    return "\n".join(L)


# ------------------------------------------------------------------ main


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--filia", help="path to the FILia binary (omit with --reuse to only rebuild the matrix)")
    ap.add_argument("--index", type=Path, required=True)
    ap.add_argument("--corpus", type=Path, help="folder the index paths are relative to (default: the index's folder)")
    ap.add_argument("--out", type=Path, required=True, help="results folder (outside the repository)")
    ap.add_argument("--rules", action="append", default=[], help="more rules: FILia's inspect.rules (repeatable)")
    ap.add_argument("--detect", type=Path, help="FILia-detect checkout: read the category id ranges from it")
    ap.add_argument("--models", help="model bundle or folder: FILia's inspect.models (YARA rule sets, models)")
    ap.add_argument("--models-manifest", help="FILia's inspect.models_manifest (with --models)")
    ap.add_argument("--no-open-archives", action="store_true", help="inspect.open_archives=false")
    ap.add_argument("--time-limit", type=int, default=120, help="FILia's inspect.time_limit per file (s)")
    ap.add_argument("--set", dest="sets", action="append", default=[], metavar="KEY=VALUE",
                    help="any other FILia setting, passed as --set (e.g. to enable an optional component)")
    ap.add_argument("--min-severity", default="medium", choices=list(SEVERITIES))
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2)))
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--engine", action="append", default=[], metavar="NAME=FILE.jsonl")
    ap.add_argument("--sources", nargs="*", help="only these index sources")
    ap.add_argument("--title", default="FILia detection matrix")
    a = ap.parse_args(argv)

    corpus = (a.corpus or a.index.parent).resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    index = read_index(a.index)
    if a.sources:
        index = [r for r in index if r["source"] in a.sources]
    cache = a.out / "filia-results.jsonl"
    extra = config_args(open_archives=not a.no_open_archives, time_limit=a.time_limit, rules=a.rules,
                        models=a.models, models_manifest=a.models_manifest, sets=a.sets)
    if not a.filia:
        ap.error("--filia is required")
    # the cache holds FILia's results for this binary (path, size, mtime, version) and these
    # arguments only; a rebuilt binary or other settings need a new --out
    stamp = a.out / "run-args.json"
    fst = os.stat(a.filia)
    version = subprocess.run([a.filia, "--version"], capture_output=True, text=True).stdout.strip()
    want = {"filia": os.path.realpath(a.filia), "filia_binary": [fst.st_size, fst.st_mtime_ns],
            "filia_version": version, "args": extra}
    if stamp.exists() and json.loads(stamp.read_text()) != want and cache.exists():
        ap.error(f"{a.out} holds results of another FILia or other arguments; use a new --out")
    stamp.write_text(json.dumps(want))
    sev = rule_severities(a.filia, extra)
    files = [str(corpus / r["path"]) for r in index]
    missing = [f for f in files if not os.path.isfile(f)]
    if missing:
        log(f"{len(missing)} indexed files are missing on disk, e.g. {missing[:3]}")
    t0 = time.time()
    results = run_filia(a.filia, [f for f in files if os.path.isfile(f)], cache, a.jobs, a.batch, extra, a.time_limit)
    elapsed = time.time() - t0
    mapper = Mapper(categories_from_detect(a.detect) if a.detect else None)
    by_path = {r["path"]: r for r in index}
    by_sha: dict[str, list[dict]] = defaultdict(list)
    for r in index:
        by_sha[r["sha256"]].append(r)
    engines = {}
    for spec in a.engine:
        name, _, p = spec.partition("=")
        engines[name] = read_engine(name, Path(p), by_path, by_sha)
    active = ["identify", "structure", "bitstream", "containers", "pdf", "text-rules", "names"]
    if yara_active(a.filia, extra, files):
        active.append("yara")
    m, per_file = build_matrix(index, results, sev, mapper, a.min_severity, corpus, engines, active)
    m["filia"]["severity_mismatches"] = severity_mismatches(results, sev)
    if m["filia"]["severity_mismatches"]:
        log(f"{m['filia']['severity_mismatches']} files: line severity differs from `filia rules list`")
    m["run"] = {"filia": version, "filia_path": a.filia, "args": extra, "jobs": a.jobs,
                "seconds_this_run": round(elapsed), "index": str(a.index),
                "date": time.strftime("%Y-%m-%d")}
    (a.out / "matrix.json").write_text(json.dumps(m, indent=1, ensure_ascii=False), encoding="utf-8")
    with open(a.out / "files.jsonl", "w", encoding="utf-8") as fo:
        for r in per_file:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    cat_of = {rid: mapper.category(rid) for rid in m["rules"]}
    info = {"FILia": version, "arguments": " ".join(extra), "date": m["run"]["date"], "_cat_of": cat_of}
    md = to_markdown(m, a.title, {k: v for k, v in info.items() if not k.startswith("_")} | {"_cat_of": cat_of})
    md = "\n".join(line for line in md.splitlines() if not line.startswith("- _cat_of"))
    (a.out / "matrix.md").write_text(md + "\n", encoding="utf-8")
    log(f"wrote {a.out / 'matrix.json'} and {a.out / 'matrix.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
