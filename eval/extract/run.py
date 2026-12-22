"""Attribute -> extract -> characterise -> show, for JPEG files (prototype, eval only).

    uv run --group prep python -I -m eval.extract.run FILE.jpg [...] \\
        [--steghide auto|always|never] [--threads 2] [--quarantine DIR] [--show] [--json OUT]

Per file: header fingerprints and statistics (attribute.py), keyless jsteg extraction, the
Steghide seed search (header for any passphrase, content when unencrypted; the empty
passphrase is tried directly), the tools' built-in default keys in the sandbox container, and a
characterisation of every byte string that came out. Nothing guesses passwords.

Wording rule (docs/STEGO-EXTRACTION.md §6): "hidden data extracted" only when bytes were
extracted with proof of a real embedding (jsteg magic, a Steghide header, or a default-key
extraction whose content has structure). High-entropy output of a default-key attempt is
reported as noise.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

from . import attribute as at
from . import characterise as ch
from . import jsteg, sandbox
from . import steghide as sh

TOOLS = ("steghide", "outguess", "f5", "jphide", "jsteg")
MIN_DEFAULT_KEY_BYTES = 16


def _steghide_wanted(mode: str, attribution: dict) -> bool:
    if mode == "always":
        return True
    if mode == "never":
        return False
    enc = attribution["encoder"]
    # Steghide output: JFIF only, the cover's tables, standard Huffman tables, baseline
    return bool({"in-place", "outguess"} & set(enc["candidates"])) and \
        enc.get("standard_huffman") is True


def analyse(path: Path, *, steghide: str = "auto", threads: int = 1,
            seed_range: tuple[int, int] | None = None, defaults: dict | None = None,
            stats: bool = True) -> dict:
    """Everything except the sandbox runs here; ``defaults`` holds sandbox results (by tool)."""
    t0 = time.time()
    data = path.read_bytes()
    rep: dict = {"file": str(path), "sha256": hashlib.sha256(data).hexdigest(),
                 "extractions": [], "tool": None, "evidence": None, "message": "none found",
                 "not_checked": []}
    a = at.attribute(path, stats=stats)
    rep["attribution"] = a
    if a["encoder"].get("reasons") and not a["encoder"]["candidates"] and \
            "not a JPEG" in a["encoder"]["reasons"][0]:
        rep["message"] = "not a JPEG"
        return rep

    # 1. jsteg: keyless, always cheap
    try:
        j = jsteg.extract(path)
    except Exception as e:  # unreadable coefficients
        j = {"found": False, "error": str(e)}
    if j.get("found"):
        rep["extractions"].append({"tool": "jsteg", "method": "keyless (magic + length)",
                                   "proof": "jsteg magic", "data": j["data"]})

    # 2. Steghide: empty passphrase directly, then the seed space
    par = None
    try:
        par = sh.sample_parities(path)
    except Exception as e:
        rep["steghide_error"] = str(e)
    found: list[sh.Embedding] = []
    if par is not None and len(par) > 3 * sh.HEADER_BITS:
        empty = sh.decode(par, sh.seed_of(""))
        if empty is not None:
            found.append(empty)
        if _steghide_wanted(steghide, a):
            first, last = seed_range or (0, 0xFFFFFFFF)
            ts = time.time()
            found += [e for e in sh.search(par, threads=threads, first=first, last=last)
                      if e.seed not in {f.seed for f in found}]
            rep["steghide_search"] = {"seeds": last - first + 1,
                                      "seconds": round(time.time() - ts, 1)}
        else:
            rep["not_checked"].append("Steghide seed search (" + (
                "not requested)" if steghide == "never" else "structure does not fit Steghide)"))
    for e in found:
        item = {"tool": "steghide", "method": "seed search" if e.seed != sh.seed_of("") else
                "empty passphrase", "proof": "Steghide header (magic, version, sizes)",
                "header": e.summary()}
        if e.data is not None:
            item["data"] = e.data
        elif e.encrypted and e.seed == sh.seed_of("") and defaults and \
                defaults.get("steghide", {}).get("data") is not None:
            item["data"] = defaults["steghide"]["data"]
            item["method"] = "empty passphrase (decrypted by steghide in the sandbox)"
        rep["extractions"].append(item)

    # 3. built-in default keys (sandbox results passed in)
    for tool in ("outguess", "f5"):
        r = (defaults or {}).get(tool)
        if r is None:
            continue
        if r.get("data") is None:
            rep.setdefault("default_key_attempts", {})[tool] = r["status"]
            continue
        c = ch.characterise(r["data"])
        rep.setdefault("default_key_attempts", {})[tool] = "output"
        # random output passes a structure test now and then on short strings: demand length
        if ch.is_structured(c) and len(r["data"]) >= MIN_DEFAULT_KEY_BYTES:
            rep["extractions"].append({"tool": tool, "method": "built-in default key",
                                       "proof": "content has structure", "data": r["data"],
                                       "declared": r.get("declared")})
        else:
            rep.setdefault("noise", []).append({"tool": tool, "bytes": len(r["data"]),
                                                "verdict": c["verdict"]})

    # characterise everything that came out
    for x in rep["extractions"]:
        if "data" in x:
            x["characterisation"] = ch.characterise(x["data"])

    # decision
    best = next((x for x in rep["extractions"] if "data" in x), None) or \
        (rep["extractions"][0] if rep["extractions"] else None)
    if best:
        rep["tool"] = best["tool"]
        rep["evidence"] = "extraction"
        if "data" in best:
            rep["message"] = "hidden data extracted"
        else:
            h = best["header"]
            rep["message"] = (f"hidden data present: {h['embedded_bytes']} bytes, encrypted "
                              f"({h['algorithm']}-{h['mode']}); not readable without the "
                              "passphrase")
    elif a["tool"]:
        rep.update(tool=a["tool"], evidence="statistics",
                   message="statistical traces of an embedding; nothing extracted")
    else:
        cands = a["encoder"]["candidates"]
        if "f5" in cands or "jsteg" in cands:
            rep.update(tool="f5" if "f5" in cands else "jsteg", evidence="encoder",
                       message="written by this tool's encoder; no message found")
    rep["not_checked"].append("passwords (no guessing: needs an owner decision)")
    rep["seconds"] = round(time.time() - t0, 2)
    return rep


def default_jobs(path: Path, attribution: dict, par_empty_encrypted: bool) -> list[str]:
    cands = set(attribution["encoder"]["candidates"])
    tools = []
    if "outguess" in cands:
        tools.append("outguess")
    if "f5" in cands:
        tools.append("f5")
    if par_empty_encrypted:
        tools.append("steghide")
    return tools


def run(paths: list[Path], *, steghide: str = "auto", threads: int = 1, use_sandbox: bool = True,
        seed_ranges: dict | None = None, stats: bool = True, work: Path | None = None) -> list[dict]:
    pre = []
    jobs: list[tuple[str, Path]] = []
    for p in paths:
        a = at.attribute(p, stats=False)
        empty_enc = False
        try:
            e = sh.decode(sh.sample_parities(p), sh.seed_of(""))
            empty_enc = bool(e and e.encrypted)
        except Exception:
            pass
        tools = default_jobs(p, a, empty_enc) if use_sandbox else []
        pre.append([(t, len(jobs) + i) for i, t in enumerate(tools)])
        jobs += [(t, p) for t in tools]
    res = sandbox.extract_defaults(jobs, work=work) if jobs else {}
    out = []
    for p, idx in zip(paths, pre, strict=True):
        d = {t: res.get(i, {"status": "not_run", "data": None}) for t, i in idx}
        out.append(analyse(p, steghide=steghide, threads=threads,
                           seed_range=(seed_ranges or {}).get(str(p)), defaults=d, stats=stats))
    return out


def render(rep: dict) -> str:
    lines = [f"== {rep['file']}"]
    lines.append(f"verdict: {rep['message']}" + (f"  [tool: {rep['tool']}, evidence: "
                                                   f"{rep['evidence']}]" if rep["tool"] else ""))
    for r in rep["attribution"]["reasons"] + rep["attribution"]["encoder"]["reasons"]:
        lines.append(f"  - {r}")
    for x in rep["extractions"]:
        lines.append(f"  extraction: {x['tool']} via {x['method']} ({x['proof']})")
        if "header" in x:
            lines.append(f"    header: {json.dumps(x['header'])}")
        if "data" in x:
            lines.append("    " + ch.show(x["data"], x["characterisation"]).replace("\n", "\n    "))
    for n in rep.get("noise", []):
        lines.append(f"  default-key attempt {n['tool']}: {n['bytes']} bytes of {n['verdict']} "
                     "data, no structure -> treated as noise (key does not fit)")
    lines.append("  not checked: " + "; ".join(rep["not_checked"]))
    return "\n".join(lines)


def strip(rep: dict) -> dict:
    """JSON-safe report: extracted bytes replaced by their hash and size."""
    r = json.loads(json.dumps(rep, default=lambda o: None if isinstance(o, bytes) else str(o)))
    for x, orig in zip(r["extractions"], rep["extractions"], strict=True):
        if "data" in orig:
            x["data"] = {"sha256": hashlib.sha256(orig["data"]).hexdigest(),
                         "bytes": len(orig["data"])}
    return r


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--steghide", choices=("auto", "always", "never"), default="auto",
                    help="full 2^32 seed search (minutes of CPU per file)")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--no-sandbox", action="store_true", help="skip the default-key attempts")
    ap.add_argument("--quarantine", type=Path, help="write extracted bytes here (mode 0600)")
    ap.add_argument("--show", action="store_true", help="print previews of extracted content")
    ap.add_argument("--json", type=Path, help="write the reports (without content) as JSONL")
    args = ap.parse_args(argv)
    reps = run(args.files, steghide=args.steghide, threads=args.threads,
               use_sandbox=not args.no_sandbox and sandbox.available())
    for r in reps:
        if args.quarantine:
            for x in r["extractions"]:
                if "data" in x:
                    x["quarantined"] = str(ch.quarantine(x["data"], args.quarantine, {
                        "source_sha256": r["sha256"], "tool": x["tool"], "method": x["method"],
                        "verdict": x["characterisation"]["verdict"]}))
        if args.show:
            print(render(r))
        else:
            print(f"{r['file']}: {r['message']}" + (f" [{r['tool']}, {r['evidence']}]"
                                                     if r["tool"] else ""))
    if args.json:
        with open(args.json, "w") as f:
            for r in reps:
                f.write(json.dumps(strip(r)) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
