"""Benchmark records: the proof that a full run's settings were benchmarked first.

Every benchmark run (prep: FDT_STEGO_BENCH, train: FDT_BENCH=1 or a small --max-steps) writes
one record to s3://$FDT_BUCKET/$FDT_PREFIX/bench/<role>/<instance-type>/<commit>.json.
aws/launch_prep.sh and aws/launch_train.sh refuse a full run unless a fresh record with verdict
"ok" exists for the same instance type and code commit (aws/bench_check.py; owner rule of
2026-12-21, docs/AGENT-TRAINING-INSTRUCTIONS.md §0).

    python -I -m fdtlib.benchrec prep --bench bench.json --type c7a.16xlarge --commit abc --out r.json
    python -I -m fdtlib.benchrec train --train-log train_log.jsonl --gpu-samples gpu.txt \\
        --cpu0 "1 2 3 ..." --cpu1 "..." --type g5.xlarge --commit abc --args "..." --out r.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

CPU_FIELDS = ("user", "nice", "system", "idle", "iowait", "irq", "softirq", "steal")
SYSTEM_MAX_PCT = 20.0  # more kernel time than this: investigate before a full run
BUSY_MIN_PCT = 70.0    # CPUs the job uses (prep) or GPU (train) less busy than this: investigate


def cpu_split(a: list[int], b: list[int]) -> dict:
    d = [max(y - x, 0) for x, y in zip(a, b, strict=False)]
    tot = sum(d) or 1
    return {k: round(100 * v / tot, 1) for k, v in zip(CPU_FIELDS, d, strict=False)}


def verdict(*, system_pct: float | None, busy_pct: float | None) -> tuple[str, list[str]]:
    """("ok" | "investigate", reasons). busy_pct is of what the job is meant to keep busy."""
    why = []
    if system_pct is not None and system_pct > SYSTEM_MAX_PCT:
        why.append(f"system time {system_pct:g}% > {SYSTEM_MAX_PCT:g}%")
    if busy_pct is not None and busy_pct < BUSY_MIN_PCT:
        why.append(f"busy {busy_pct:g}% < {BUSY_MIN_PCT:g}%")
    return ("investigate" if why else "ok"), why


def _base(role: str, itype: str, commit: str) -> dict:
    return {"v": 1, "role": role, "instance_type": itype, "commit": commit,
            "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def prep_record(bench: dict, itype: str, commit: str, variant: str = "malloc") -> dict:
    """Record from prep.stego_bench's bench.json; judged on the variant the real run uses."""
    r = next((x for x in bench["results"] if x["variant"] == variant), None)
    if r is None:
        raise ValueError(f"variant {variant!r} (the real run's settings) was not benchmarked")
    cpus = bench.get("cpus") or 1
    # stego uses `workers` of the CPUs on purpose: judge how busy those are
    busy_used = round(min(100.0, r["busy_pct"] * cpus / max(r["workers"], 1)), 1)
    v, why = verdict(system_pct=r["cpu_pct"]["system"], busy_pct=busy_used)
    if r.get("rc") != 0:
        v, why = "investigate", [*why, f"stego exit code {r.get('rc')}"]
    return {**_base("prep", itype, commit), "verdict": v, "reasons": why,
            "throughput": {"covers_per_s": r["covers_per_s"], "covers": r["covers"]},
            "workers": r["workers"], "cpus": cpus, "cpu_pct": r["cpu_pct"],
            "busy_of_used_cpus_pct": busy_used,
            "others": {x["variant"]: x["covers_per_s"] for x in bench["results"]}}


def train_record(log_lines: list[str], gpu_samples: list[float], cpu_pct: dict, itype: str,
                 commit: str, args: str) -> dict:
    recs = []
    for ln in log_lines:
        try:
            d = json.loads(ln)
        except ValueError:
            continue
        if isinstance(d, dict) and "img_per_s" in d:
            recs.append(d)
    if not recs:
        raise ValueError("no training records with img_per_s")
    late = recs[len(recs) // 2:]  # skip warm-up
    gpu = round(statistics.fmean(gpu_samples), 1) if gpu_samples else None
    v, why = verdict(system_pct=cpu_pct.get("system"), busy_pct=gpu)
    if gpu is None:
        v, why = "investigate", [*why, "no GPU utilisation samples"]
    return {**_base("train", itype, commit), "verdict": v, "reasons": why,
            "throughput": {"img_per_s": round(statistics.median(r["img_per_s"] for r in late), 1),
                           "steps": late[-1].get("step")},
            "data_wait": round(statistics.fmean(r.get("data_wait", 0.0) for r in late), 4),
            "gpu_util_pct": gpu, "cpu_pct": cpu_pct, "args": args}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("role", choices=("prep", "train"))
    ap.add_argument("--type", required=True)
    ap.add_argument("--commit", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bench", type=Path, help="prep: bench.json of prep.stego_bench")
    ap.add_argument("--train-log", type=Path)
    ap.add_argument("--gpu-samples", type=Path, help="train: one utilisation %% per line")
    ap.add_argument("--cpu0", default="", help="train: /proc/stat cpu line numbers, start")
    ap.add_argument("--cpu1", default="", help="... and end")
    ap.add_argument("--args", default="")
    a = ap.parse_args(argv)
    if a.role == "prep":
        rec = prep_record(json.loads(a.bench.read_text()), a.type, a.commit)
    else:
        samples = []
        if a.gpu_samples and a.gpu_samples.exists():
            for ln in a.gpu_samples.read_text().splitlines():
                try:
                    samples.append(float(ln.split(",")[0]))
                except ValueError:
                    pass
        c0, c1 = ([int(x) for x in s.split()] for s in (a.cpu0, a.cpu1))
        rec = train_record(a.train_log.read_text().splitlines(), samples,
                           cpu_split(c0, c1) if c0 and c1 else {}, a.type, a.commit, a.args)
    a.out.write_text(json.dumps(rec, indent=1))
    print(f"benchmark record: {rec['verdict']} {rec['throughput']} {'; '.join(rec['reasons'])}",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
