"""Evaluation stego made with REAL tools (Steghide, OutGuess, F5, JPHide, jsteg), for M6.

M6 trains on stego *simulated* by conseal (prep/stego.py). People use real programs, which leave
other traces. This script runs those programs on our own covers to build an evaluation-only set.
The tools live in a container (tools/stego-gen/Dockerfile, built locally, never shipped or
committed); every batch runs with --network=none, as a non-root user, read-only root, no
capabilities, memory/CPU/pid limits and a timeout per file.

Input (one per run; use two --out directories for both):
  --covers WORK   cover tiles as prep.covers writes them (WORK/covers.jsonl + covers/<split>/),
                  filtered by --splits (default: test, so nothing M6 trained on is reused);
  --images RAW    full-size JPEGs in the prep.fetch layout (RAW/raw_index.jsonl). The split of
                  each image is computed exactly as prep.covers does (--prep-seed,
                  --eval-only-families), so only images whose tiles are in --splits are used.

For every cover and tool: one message of random bytes, size = ratio x nzAC / 8 bytes, where
nzAC is the number of non-zero AC DCT coefficients of the cover (all components) and the ratio
is drawn from --ratios (so ``payload`` is in bpnzAC, the unit prep.stego uses), plus a random
passphrase where the tool takes one. Everything derives from (--seed, cover id, tool): a re-run
gives the same messages and passphrases. Neither is stored; the index keeps the passphrase's
SHA-256, the message length and the seed.

Tools that decode and re-encode (OutGuess at QF 75, F5 at QF 80, jsteg at QF 75) get a
**matched cover**: the same cover through the same decoder/encoder without a message, stored as
cover ``<cover_id>~<tool>``. Without it a detector could score the double compression, not the
message. Steghide and JPHide change the cover's coefficients in place, so the cover itself is
the match. OutGuess and JPHide refuse greyscale JPEGs (prep.covers tiles are greyscale); that
is reported as ``unsupported_greyscale``, and they are exercised on the full-size colour images.

Round trip: for --verify-fraction of the files (default all) the message is extracted with the
same tool and passphrase and compared byte for byte; a file that fails is dropped and reported.
Failures (capacity too small, timeouts, ...) go to failures.jsonl; the run goes on.

Output (--out), in the layout prep.shards reads (covers.jsonl, stego.jsonl, covers/, stego/):

    covers/<split>/<cover_id>.jpg            the cover (a copy)
    covers/<split>/<cover_id>~<tool>.jpg     matched cover of a re-encoding tool
    stego/<tool>/<split>/<cover_id>.jpg      stego file
    covers.jsonl, stego.jsonl, failures.jsonl, summary.json
    crops/...                                with --crop N: the same, as N x N luminance crops

``--crop N`` cuts one N x N luminance window (8x8-grid aligned, same place in a cover, its
stego files and matched covers) out of the DCT coefficients **without re-compression**, so the
tool's changes survive exactly. Crops without any changed coefficient are dropped (jsteg writes
sequentially from the top left, so small messages can miss the window). The tile inputs and
the crops can be packed into an evaluation-only dataset (test split only):

    uv run --group prep python -I -m prep.shards --work OUT --out DATASET --allow-incomplete

Example (see docs/EVALUATION.md §9):

    docker build -t fdt-stego-gen:1 tools/stego-gen
    uv run --group prep python -I -m eval.stego_tools --covers /data/work/v1-256 \\
        --out /data/eval/realtools-tiles
    uv run --group prep python -I -m eval.stego_tools --images /data/untrusted/raw \\
        --crop 256 --out /data/eval/realtools-full     # shards from .../realtools-full/crops
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from fdtlib import jsonl
from fdtlib import manifest as mf

IMAGE = "fdt-stego-gen:1"
ALNUM = np.array(list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"))


@dataclass(frozen=True)
class Tool:
    reencodes: bool  # decodes the cover and writes a new JPEG -> matched cover needed
    passphrase: bool
    colour_only: bool  # refuses 1-component (greyscale) JPEGs
    quality: int  # JPEG quality of the tool's own encoder (0: keeps the cover's tables)


TOOLS = {
    "steghide": Tool(reencodes=False, passphrase=True, colour_only=False, quality=0),
    "outguess": Tool(reencodes=True, passphrase=True, colour_only=True, quality=75),
    "f5": Tool(reencodes=True, passphrase=True, colour_only=False, quality=80),
    "jphide": Tool(reencodes=False, passphrase=True, colour_only=True, quality=0),
    "jsteg": Tool(reencodes=True, passphrase=False, colour_only=False, quality=75),
}
# message bits per non-zero AC coefficient; the upper values exceed some tools' capacity on
# purpose (reported as failures: that is the tool's real limit, not an error of the run)
RATIOS = (0.01, 0.02, 0.05, 0.1, 0.2)


def _rng(*parts) -> np.random.Generator:
    h = hashlib.sha256(":".join(map(str, parts)).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "big"))


def _u(*parts) -> float:
    h = hashlib.sha256(":".join(map(str, parts)).encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64


def dct_stats(path: Path) -> tuple[int, int]:
    """(non-zero AC coefficients over all components, number of components)."""
    import jpeglib

    j = jpeglib.read_dct(str(path))
    nz, comps = 0, 0
    for ch in (j.Y, j.Cb, j.Cr):
        if ch is None:
            continue
        comps += 1
        nz += int(np.count_nonzero(ch)) - int(np.count_nonzero(ch[..., 0, 0]))
    return nz, comps


# ----------------------------------------------------------------------------- inputs


def load_tiles(work: Path, splits: set[str]) -> list[dict]:
    rows = []
    for c in jsonl.read(work / "covers.jsonl"):
        if c["split"] in splits:
            rows.append({**c, "src": str(work / c["path"]), "kind": "tile"})
    return rows


def load_images(raw: Path, splits: set[str], prep_seed: int, eval_only: set[str]) -> list[dict]:
    from prep.covers import split_for

    rows = []
    for r in jsonl.read(raw / "raw_index.jsonl"):
        if r.get("label", "clean") != "clean":
            continue
        src = raw / r["path"]
        with open(src, "rb") as f:
            if f.read(3) != b"\xff\xd8\xff":
                continue  # not a JPEG (e.g. prep.synth PNGs)
        split = split_for(r["sha256"], r["family"], prep_seed, eval_only)
        if split not in splits:
            continue
        rows.append({
            "cover_id": f"{r['family']}-{r['id']}-full", "src": str(src), "split": split,
            "qf": 0, "source_id": r["id"], "source_sha256": r["sha256"], "family": r["family"],
            "licence": r["licence"], "tile": 0, "kind": "full",
        })
    return rows


# ----------------------------------------------------------------------------- planning


def plan_cover(c: dict, tools: list[str], args) -> list[dict]:
    """One plan per (cover, tool): message, passphrase, verification flag."""
    plans = []
    for t in tools:
        rng = _rng(args.seed, c["cover_id"], t)
        ratio = float(rng.choice(args.ratios))
        nbytes = max(1, int(ratio * c["nzac"] / 8))
        payload = rng.bytes(nbytes)
        pw = "".join(rng.choice(ALNUM, 20)) if TOOLS[t].passphrase else ""
        plans.append({
            "tool": t, "ratio": ratio, "payload": payload, "passphrase": pw,
            "verify": _u(args.seed, c["cover_id"], t, "verify") < args.verify_fraction,
        })
    return plans


def _docker_user(job: Path) -> str:
    uid, gid = os.getuid(), os.getgid()
    if uid == 0:  # never run the tools as root
        job.chmod(0o777)
        return "10001:10001"
    return f"{uid}:{gid}"


def run_container(args, covers_dir: Path, job: Path, n_jobs: int) -> None:
    cmd = [
        "docker", "run", "--rm", "--network=none", f"--user={_docker_user(job)}",
        "--read-only", "--tmpfs=/tmp:rw,size=256m", "--cap-drop=ALL",
        "--security-opt=no-new-privileges", f"--memory={args.memory}",
        f"--memory-swap={args.memory}", f"--cpus={args.cpus}", "--pids-limit=256",
        "-e", f"STEGO_TIMEOUT={args.timeout}",
        "-v", f"{covers_dir}:/covers:ro", "-v", f"{job}:/job",
        args.image, "/job/jobs.tsv", "/job/results.tsv",
    ]
    subprocess.run(cmd, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                   timeout=(args.timeout + 10) * max(1, n_jobs) + 120)


def run_batch(batch: list[dict], args, out: Path, meta: dict) -> tuple[list, list, list]:
    """Run every tool on a batch of covers in one container. Returns (covers, stego, failures)."""
    bid = hashlib.sha256(batch[0]["cover_id"].encode()).hexdigest()[:12]
    job = out / ".staging" / bid
    shutil.rmtree(job, ignore_errors=True)
    job.mkdir(parents=True)
    lines, todo = [], []
    cover_rows, stego_rows, failures = [], [], []
    for c in batch:
        cin = f"/covers/{c['split']}/{c['cover_id']}.jpg"
        cover_rows.append(c["row"])
        for p in c["plans"]:
            t, tool = p["tool"], TOOLS[p["tool"]]
            base = {
                "cover_id": c["cover_id"], "tool": t, "tool_version": meta["versions"].get(t, ""),
                "payload_ratio": p["ratio"], "payload_bytes": len(p["payload"]),
                "passphrase_sha256": hashlib.sha256(p["passphrase"].encode()).hexdigest()
                if p["passphrase"] else None,
                "seed": args.seed, "split": c["split"],
            }
            if tool.colour_only and c["components"] == 1:
                failures.append({**base, "action": "embed", "status": "unsupported_greyscale",
                                 "message": f"{t} refuses 1-component JPEGs"})
                continue
            stem = f"{c['cover_id']}.{t}"
            (job / f"{stem}.bin").write_bytes(p["payload"])
            pw = p["passphrase"] or "-"
            if tool.reencodes:
                lines.append(f"{stem}.c\tcover\t{t}\t{cin}\t/job/{stem}.cover.jpg\t-\t-")
            lines.append(f"{stem}.e\tembed\t{t}\t{cin}\t/job/{stem}.jpg\t/job/{stem}.bin\t{pw}")
            if p["verify"]:
                lines.append(f"{stem}.x\textract\t{t}\t/job/{stem}.jpg\t/job/{stem}.out\t-\t{pw}")
            todo.append((c, p, base, stem))
    (job / "jobs.tsv").write_text("".join(x + "\n" for x in lines))
    if lines:
        run_container(args, out / "covers", job, len(lines))
    res = {}
    if (job / "results.tsv").exists():
        for ln in (job / "results.tsv").read_text().splitlines():
            f = (ln.split("\t") + [""] * 5)[:5]
            res[f[0]] = {"status": f[1], "rc": f[2], "seconds": float(f[3] or 0), "message": f[4]}
    missing = {"status": "not_run", "seconds": 0.0, "message": "container gave no result"}

    for c, p, base, stem in todo:
        t, tool = p["tool"], TOOLS[p["tool"]]
        group = f"{c['cover_id']}~{t}" if tool.reencodes else c["cover_id"]
        e = res.get(f"{stem}.e", missing)
        steps = ([("cover", res.get(f"{stem}.c", missing))] if tool.reencodes else []) + \
            [("embed", e)]
        bad = next(((a, r) for a, r in steps if r["status"] != "ok"), None)
        verified = None
        if bad is None and p["verify"]:
            x = res.get(f"{stem}.x", missing)
            got = job / f"{stem}.out"
            if x["status"] != "ok" or not got.exists():
                bad = ("extract", x)
            elif got.read_bytes() != p["payload"]:
                bad = ("extract", {**x, "status": "verify_mismatch",
                                   "message": f"extracted {got.stat().st_size} bytes differ"})
            else:
                verified = True
        if bad:
            failures.append({**base, "action": bad[0], "status": bad[1]["status"],
                             "message": bad[1].get("message", "")})
            continue
        dest = out / "stego" / t / c["split"] / f"{c['cover_id']}.jpg"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(job / f"{stem}.jpg", dest)
        cover_sha = c["row"]["sha256"]
        qf = tool.quality or c["row"]["qf"]
        if tool.reencodes:
            mc = out / "covers" / c["split"] / f"{group}.jpg"
            shutil.move(job / f"{stem}.cover.jpg", mc)
            cover_sha = mf.sha256_file(mc)
            cover_rows.append({**c["row"], "cover_id": group, "path": str(mc.relative_to(out)),
                               "qf": qf, "sha256": cover_sha, "matched_tool": t,
                               "original_cover_id": c["cover_id"]})
        stego_rows.append({
            **base, "cover_id": group, "original_cover_id": c["cover_id"], "method": t,
            "payload": round(len(p["payload"]) * 8 / max(1, c["nzac"]), 5),
            "nzac": c["nzac"], "path": str(dest.relative_to(out)), "qf": qf,
            "sha256": mf.sha256_file(dest), "cover_sha256": cover_sha, "verified": verified,
            "seconds": e["seconds"], "kind": c["kind"], "image_id": meta["image_id"],
        })
    shutil.rmtree(job, ignore_errors=True)  # messages, passphrases, extracted files
    return cover_rows, stego_rows, failures


# ----------------------------------------------------------------------------- crops


def make_crops(out: Path, covers: list[dict], stego: list[dict], size: int, seed: int) -> dict:
    """Lossless N x N luminance crops of full-size covers, matched covers and stego files."""
    import jpeglib

    cdir = out / "crops"
    by_id = {c["cover_id"]: c for c in covers}
    nb = size // 8
    crop_covers, crop_stego, dropped = {}, [], Counter()
    pos: dict[str, tuple[int, int] | None] = {}

    def window(orig_id: str) -> tuple[int, int] | None:
        if orig_id not in pos:
            y = jpeglib.read_dct(str(out / by_id[orig_id]["path"])).Y
            bh, bw = y.shape[:2]
            if bh < nb or bw < nb:
                pos[orig_id] = None
            else:
                r = _rng(seed, orig_id, "crop")
                pos[orig_id] = (int(r.integers(0, bh - nb + 1)), int(r.integers(0, bw - nb + 1)))
        return pos[orig_id]

    def cut(path: Path, at: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        j = jpeglib.read_dct(str(path))
        y = j.Y[at[0] : at[0] + nb, at[1] : at[1] + nb]
        return np.ascontiguousarray(y), j.qt[0].copy()

    def write(y: np.ndarray, qt: np.ndarray, dest: Path) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        jpeglib.from_dct(Y=y.astype(np.int16), qt=qt[None].astype(np.uint16)).write_dct(str(dest))

    for s in stego:
        if s.get("kind") != "full":
            continue
        orig = s["original_cover_id"]
        at = window(orig)
        if at is None:
            dropped["image_smaller_than_crop"] += 1
            continue
        group = s["cover_id"]
        crow = by_id[group]
        ycov, qcov = cut(out / crow["path"], at)
        yst, qst = cut(out / s["path"], at)
        if ycov.shape != yst.shape or not np.array_equal(qcov, qst):
            dropped["grid_or_table_mismatch"] += 1
            continue
        changed = int(np.count_nonzero(ycov != yst))
        if changed == 0:
            dropped[f"no_change_in_crop:{s['method']}"] += 1
            continue
        if group not in crop_covers:
            dest = cdir / "covers" / crow["split"] / f"{group}.jpg"
            write(ycov, qcov, dest)
            crop_covers[group] = {**crow, "path": str(dest.relative_to(cdir)), "tile": size,
                                  "sha256": mf.sha256_file(dest), "crop_at": list(at)}
        dest = cdir / "stego" / s["method"] / s["split"] / f"{group.split('~')[0]}.jpg"
        write(yst, qst, dest)
        nzac = int(np.count_nonzero(ycov)) - int(np.count_nonzero(ycov[..., 0, 0]))
        crop_stego.append({**s, "path": str(dest.relative_to(cdir)), "crop_at": list(at),
                           "changed_coefficients": changed, "crop_nzac": nzac,
                           "crop_change_rate": round(changed / max(1, nzac), 5),
                           "sha256": mf.sha256_file(dest)})
    # every full-size cover is a negative, also when all its tools failed
    for c in covers:
        if c.get("kind") == "full" and "matched_tool" not in c and c["cover_id"] not in crop_covers:
            at = window(c["cover_id"])
            if at is None:
                continue
            y, q = cut(out / c["path"], at)
            dest = cdir / "covers" / c["split"] / f"{c['cover_id']}.jpg"
            write(y, q, dest)
            crop_covers[c["cover_id"]] = {**c, "path": str(dest.relative_to(cdir)), "tile": size,
                                          "sha256": mf.sha256_file(dest), "crop_at": list(at)}
    jsonl.write(cdir / "covers.jsonl", sorted(crop_covers.values(), key=lambda r: r["cover_id"]))
    jsonl.write(cdir / "stego.jsonl", sorted(crop_stego, key=lambda r: (r["cover_id"], r["method"])))
    return {"covers": len(crop_covers), "stego": len(crop_stego), "dropped": dict(dropped)}


# ----------------------------------------------------------------------------- main


def tool_meta(image: str) -> dict:
    iid = subprocess.run(["docker", "image", "inspect", "-f", "{{.Id}}", image], check=True,
                         capture_output=True, text=True).stdout.strip()
    tsv = subprocess.run(["docker", "run", "--rm", "--network=none", image, "versions"],
                         check=True, capture_output=True, text=True).stdout
    rows = [ln.split("\t") for ln in tsv.splitlines()[1:] if ln.strip()]
    return {"image_id": iid, "versions": {r[0]: r[1] for r in rows},
            "licences": {r[0]: r[2] for r in rows}, "sources": {r[0]: r[3] for r in rows},
            "source_sha256": {r[0]: r[4] for r in rows}}


def summarise(stego: list[dict], failures: list[dict], tools: list[str]) -> dict:
    out = {}
    for t in tools:
        ok = [s for s in stego if s["tool"] == t]
        bad = [f for f in failures if f["tool"] == t]
        by_ratio = defaultdict(lambda: [0, 0])
        for s in ok:
            by_ratio[s["payload_ratio"]][0] += 1
        for f in bad:
            by_ratio[f["payload_ratio"]][1] += 1
        out[t] = {
            "ok": len(ok), "failed": len(bad),
            "failures": dict(Counter(f"{f['action']}:{f['status']}" for f in bad)),
            "verified": sum(s["verified"] is True for s in ok),
            "verify_mismatch": sum(f["status"] == "verify_mismatch" for f in bad),
            "ok_failed_by_ratio": {str(k): v for k, v in sorted(by_ratio.items())},
            "mean_embed_seconds": round(float(np.mean([s["seconds"] for s in ok])), 3) if ok else None,
        }
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--covers", type=Path, help="prep.covers work dir (covers.jsonl + covers/)")
    ap.add_argument("--images", type=Path, help="prep.fetch raw dir with raw_index.jsonl")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--splits", default="test", help="comma list of splits to use (default test)")
    ap.add_argument("--prep-seed", type=int, default=1, help="prep.covers --seed (for --images)")
    ap.add_argument("--eval-only-families", default="", help="as prep.covers (for --images)")
    ap.add_argument("--tools", default=",".join(TOOLS))
    ap.add_argument("--ratios", default=",".join(map(str, RATIOS)), help="bpnzAC values to draw from")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="at most N covers (0: all)")
    ap.add_argument("--verify-fraction", type=float, default=1.0)
    ap.add_argument("--crop", type=int, default=0, help="also write N x N luminance crops of --images")
    ap.add_argument("--image", default=IMAGE, help="container image (tools/stego-gen)")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                    help="containers in parallel")
    ap.add_argument("--batch", type=int, default=32, help="covers per container")
    ap.add_argument("--timeout", type=int, default=60, help="seconds per tool run")
    ap.add_argument("--memory", default="1g")
    ap.add_argument("--cpus", default="1")
    ap.add_argument("--force", action="store_true", help="overwrite an existing --out")
    args = ap.parse_args(argv)

    if bool(args.covers) == bool(args.images):
        ap.error("give either --covers or --images (one kind per --out)")
    tools = [t for t in args.tools.split(",") if t]
    if unknown := set(tools) - set(TOOLS):
        ap.error(f"unknown tools {sorted(unknown)}; known: {sorted(TOOLS)}")
    args.ratios = [float(r) for r in args.ratios.split(",")]
    if args.crop and (args.crop % 8 or not args.images):
        ap.error("--crop needs --images and a multiple of 8")
    out = args.out.resolve()
    if (out / "stego.jsonl").exists() and not args.force:
        ap.error(f"{out} already holds a run; use --force or another --out")
    if args.force:
        for d in ("covers", "stego", "crops", ".staging"):
            shutil.rmtree(out / d, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)

    splits = {s for s in args.splits.split(",") if s}
    if args.covers:
        inputs = load_tiles(args.covers.resolve(), splits)
    else:
        eval_only = {f for f in args.eval_only_families.split(",") if f}
        inputs = load_images(args.images.resolve(), splits, args.prep_seed, eval_only)
    inputs = inputs[: args.limit or None]
    meta = tool_meta(args.image)
    print(f"{len(inputs)} covers, tools {tools}, image {meta['image_id'][:19]}", file=sys.stderr)

    # copy covers into OUT (the container reads them read-only from there), count nzAC
    covers = []
    for c in inputs:
        dest = out / "covers" / c["split"] / f"{c['cover_id']}.jpg"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(c["src"], dest)
        try:
            nzac, comps = dct_stats(dest)
        except Exception as e:  # unreadable input: skip, never fail the run
            print(f"skip {c['cover_id']}: {e}", file=sys.stderr)
            dest.unlink()
            continue
        row = {k: v for k, v in c.items() if k not in ("src", "path")}
        row.update(path=str(dest.relative_to(out)), sha256=mf.sha256_file(dest), nzac=nzac,
                   components=comps)
        c = {**c, "nzac": nzac, "components": comps, "row": row}
        c["plans"] = plan_cover(c, tools, args)
        covers.append(c)

    batches = [covers[i : i + args.batch] for i in range(0, len(covers), args.batch)]
    all_covers, all_stego, all_fail = [], [], []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for i, (cr, sr, fr) in enumerate(pool.map(lambda b: run_batch(b, args, out, meta),
                                                  batches), 1):
            all_covers += cr
            all_stego += sr
            all_fail += fr
            print(f"batch {i}/{len(batches)}: {len(all_stego)} stego, {len(all_fail)} failures, "
                  f"{time.time() - t0:.0f} s", file=sys.stderr)
    shutil.rmtree(out / ".staging", ignore_errors=True)

    all_covers.sort(key=lambda r: r["cover_id"])
    all_stego.sort(key=lambda r: (r["cover_id"], r["method"]))
    jsonl.write(out / "covers.jsonl", all_covers)
    jsonl.write(out / "stego.jsonl", all_stego)
    jsonl.write(out / "failures.jsonl", all_fail)
    summary = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "tools": meta, "covers": len(covers), "tools_summary": summarise(all_stego, all_fail, tools),
        "eval_only": True,
        "note": "evaluation data made with third-party tools; never train shipped weights on it "
                "without an owner decision, never redistribute",
    }
    if args.crop:
        summary["crops"] = make_crops(out, all_covers, all_stego, args.crop, args.seed)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))

    print(f"{'tool':10} {'ok':>5} {'fail':>5} {'verified':>8}  failures", file=sys.stderr)
    for t, s in summary["tools_summary"].items():
        print(f"{t:10} {s['ok']:5d} {s['failed']:5d} {s['verified']:8d}  {s['failures']}",
              file=sys.stderr)
    if args.crop:
        print(f"crops: {summary['crops']}", file=sys.stderr)
    return 0 if all_stego else 1


if __name__ == "__main__":
    raise SystemExit(main())
