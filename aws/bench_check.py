#!/usr/bin/env python3
"""Benchmark gate for full runs (owner rule of 2026-12-21; docs/AGENT-TRAINING-INSTRUCTIONS.md §0).

Called by aws/common.sh require_bench with a directory holding the records fetched from
s3://.../bench/<role>/<type>/<commit>.json (file name <type>.json). Prints each type's benchmark
to stderr and the accepted types (fresh, same commit and type, verdict "ok") to stdout.
Exit code 1 if no type is accepted. Standard library only (runs on the operator's machine).

    python3 -I aws/bench_check.py --role prep --commit abc --dir /tmp/b c7a.16xlarge c6i.16xlarge
"""

from __future__ import annotations

import argparse
import calendar
import json
import sys
import time
from pathlib import Path


def check(rec: dict | None, *, role: str, itype: str, commit: str, max_age_days: float,
          now: float) -> tuple[bool, str]:
    if rec is None:
        return False, "no benchmark for this type and commit"
    if rec.get("role") != role or rec.get("instance_type") != itype or rec.get("commit") != commit:
        return False, (f"record is for {rec.get('role')}/{rec.get('instance_type')}/"
                       f"{rec.get('commit')}, not {role}/{itype}/{commit}")
    try:
        t = calendar.timegm(time.strptime(rec["time"], "%Y-%m-%dT%H:%M:%SZ"))
    except (KeyError, ValueError):
        return False, "record has no valid time"
    age = (now - t) / 86400
    if age > max_age_days:
        return False, f"benchmark is {age:.1f} days old (max {max_age_days:g})"
    desc = (f"{rec['time']}: {rec.get('throughput')}, cpu {rec.get('cpu_pct')}"
            + (f", gpu {rec['gpu_util_pct']}%" if rec.get("gpu_util_pct") is not None else "")
            + (f", args '{rec['args']}'" if rec.get("args") else ""))
    if rec.get("verdict") != "ok":
        return False, f"verdict {rec.get('verdict')} ({'; '.join(rec.get('reasons') or [])}) - {desc}"
    return True, desc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--role", required=True, choices=("prep", "train"))
    ap.add_argument("--commit", required=True)
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--max-age-days", type=float, default=7)
    ap.add_argument("types", nargs="+")
    a = ap.parse_args(argv)
    ok = []
    for t in a.types:
        p = a.dir / f"{t}.json"
        try:
            rec = json.loads(p.read_text()) if p.exists() else None
        except ValueError:
            rec = {}
        good, msg = check(rec, role=a.role, itype=t, commit=a.commit,
                          max_age_days=a.max_age_days, now=time.time())
        print(f"benchmark {a.role} {t} @ {a.commit}: {'OK' if good else 'MISSING/NOT OK'} - {msg}",
              file=sys.stderr)
        if good:
            ok.append(t)
    print(" ".join(ok))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
