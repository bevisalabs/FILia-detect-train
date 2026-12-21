"""Benchmark prep.stego variants on the same covers (FDT_STEGO_BENCH in prep/run_prep.sh).

Runs ``python -I -m prep.stego`` once per variant on a work directory that already has
covers.jsonl, deleting the stego output in between, and records per variant: wall time,
covers/s, user/system CPU seconds and page faults of all workers, the machine-wide CPU split
from /proc/stat, the mean number of running (R) and blocked (D) processes, and a SHA-256 over
every stego file (all variants must produce the same bytes). Writes bench.json and bench.md.

    uv run --group prep python -I -m prep.stego_bench --work /data/work --out /data/bench
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from fdtlib import jsonl

CPU_FIELDS = ("user", "nice", "system", "idle", "iowait", "irq", "softirq", "steal")
# A variant name is "baseline" (FDT_STEGO_MALLOPT=0) or "malloc" (the default tuning), then
# optional parts joined by "-": w<x> workers = x times the CPU count (default: prep.stego's
# default, 5/8 of the CPUs), c<n> chunk size
# (default 8), thp (glibc.malloc.hugetlb=1: transparent huge pages for the heap), 1thread
# (OMP/OpenBLAS/MKL threads = 1). Example: malloc-w0.5-thp.
DEFAULT_VARIANTS = "baseline-w1,malloc-w1,malloc"


def parse_variant(name: str, cpus: int) -> tuple[dict, int, int]:
    """name -> (extra env, workers, chunksize); ValueError for an unknown part."""
    base, *parts = name.split("-")
    if base not in ("baseline", "malloc"):
        raise ValueError(f"{name}: must start with baseline or malloc")
    env = {"FDT_STEGO_MALLOPT": "0" if base == "baseline" else "1"}
    mul, chunk = None, 8
    for part in parts:
        if part == "thp":
            env["GLIBC_TUNABLES"] = "glibc.malloc.hugetlb=1"
        elif part == "1thread":
            env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        elif part[:1] == "w":
            mul = float(part[1:])
        elif part[:1] == "c":
            chunk = int(part[1:])
        else:
            raise ValueError(f"{name}: unknown part {part!r}")
    if mul is None:
        from prep.stego import default_workers
        return env, default_workers(), chunk
    return env, max(1, round(cpus * mul)), chunk


def cpu_times() -> list[int]:
    with open("/proc/stat") as f:
        return [int(x) for x in f.readline().split()[1:1 + len(CPU_FIELDS)]]


def cpu_split(a: list[int], b: list[int]) -> dict:
    d = [y - x for x, y in zip(a, b, strict=True)]
    tot = sum(d) or 1
    return {k: round(100 * v / tot, 1) for k, v in zip(CPU_FIELDS, d, strict=True)}


def proc_states() -> dict:
    out: dict[str, int] = {}
    for p in Path("/proc").iterdir():
        if p.name.isdigit():
            try:
                st = (p / "stat").read_text().rsplit(")", 1)[1].split()[0]
            except (OSError, IndexError):
                continue
            out[st] = out.get(st, 0) + 1
    return out


def tree_sha256(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(root.rglob("*.jpg")):
        h.update(str(p.relative_to(root)).encode() + b"\0" + hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def run_variant(name: str, work: Path, methods: str) -> dict:
    env_extra, workers, chunk = parse_variant(name, os.cpu_count() or 1)
    shutil.rmtree(work / "stego", ignore_errors=True)
    (work / "stego.jsonl").unlink(missing_ok=True)
    cmd = [sys.executable, "-I", "-m", "prep.stego", "--work", str(work), "--methods", methods,
           "--workers", str(workers), "--chunksize", str(chunk)]
    samples: list[dict] = []
    done = threading.Event()

    def sample() -> None:
        while not done.wait(2.0):
            samples.append(proc_states())

    r0, c0, t0 = resource.getrusage(resource.RUSAGE_CHILDREN), cpu_times(), time.monotonic()
    th = threading.Thread(target=sample, daemon=True)
    th.start()
    rc = subprocess.run(cmd, env={**os.environ, **env_extra}).returncode
    wall = time.monotonic() - t0
    done.set()
    th.join()
    c1, r1 = cpu_times(), resource.getrusage(resource.RUSAGE_CHILDREN)
    covers = sum(1 for _ in jsonl.read(work / "covers.jsonl"))
    n = len(samples) or 1
    res = {
        "variant": name, "env": env_extra, "workers": workers, "chunksize": chunk, "rc": rc,
        "covers": covers, "wall_s": round(wall, 1), "covers_per_s": round(covers / wall, 2),
        "user_s": round(r1.ru_utime - r0.ru_utime, 1), "sys_s": round(r1.ru_stime - r0.ru_stime, 1),
        "minflt": r1.ru_minflt - r0.ru_minflt, "majflt": r1.ru_majflt - r0.ru_majflt,
        "cpu_pct": cpu_split(c0, c1),
        "procs_mean": {s: round(sum(x.get(s, 0) for x in samples) / n, 1) for s in "RDS"},
        "stego_sha256": tree_sha256(work / "stego") if rc == 0 else None,
    }
    res["busy_pct"] = round(100 - res["cpu_pct"]["idle"] - res["cpu_pct"]["iowait"], 1)
    print(json.dumps(res), file=sys.stderr, flush=True)
    return res


def markdown(results: list[dict], meta: dict) -> str:
    lines = [f"# stego benchmark {meta['time']}", "",
             f"{meta['cpus']} CPUs, {meta['covers']} covers, methods {meta['methods']}", "",
             "| variant | workers | chunk | wall s | covers/s | busy % | user % | sys % | "
             "iowait % | steal % | user s | sys s | minor faults | R | D | output |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    ref = results[0]["stego_sha256"] if results else None
    for r in results:
        c = r["cpu_pct"]
        same = "same" if r["stego_sha256"] == ref else "DIFFERENT"
        lines.append(f"| {r['variant']} | {r['workers']} | {r['chunksize']} | {r['wall_s']} | "
                     f"{r['covers_per_s']} | {r['busy_pct']} | {c['user']} | {c['system']} | "
                     f"{c['iowait']} | {c['steal']} | {r['user_s']} | {r['sys_s']} | "
                     f"{r['minflt']} | {r['procs_mean']['R']} | {r['procs_mean']['D']} | {same} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--work", type=Path, required=True, help="directory with covers.jsonl")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--methods", default="juniward,uerd,nsf5")
    ap.add_argument("--variants", default=DEFAULT_VARIANTS,
                    help="comma list of variant names (see parse_variant)")
    args = ap.parse_args(argv)
    names = [v for v in args.variants.split(",") if v]
    for v in names:
        try:
            parse_variant(v, 1)
        except ValueError as e:
            ap.error(str(e))
    args.out.mkdir(parents=True, exist_ok=True)
    meta = {"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "cpus": os.cpu_count(),
            "covers": sum(1 for _ in jsonl.read(args.work / "covers.jsonl")),
            "methods": args.methods}
    results = []
    for name in names:
        results.append(run_variant(name, args.work.resolve(), args.methods))
        (args.out / "bench.json").write_text(json.dumps({**meta, "results": results}, indent=1))
        (args.out / "bench.md").write_text(markdown(results, meta))
    print(markdown(results, meta), file=sys.stderr)
    hashes = {r["stego_sha256"] for r in results}
    if len(hashes) != 1 or None in hashes:
        print("variants differ in output or failed", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
