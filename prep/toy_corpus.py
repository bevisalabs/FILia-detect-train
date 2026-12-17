"""A small labelled corpus for developing M3, in the corpus index format.

Benign images, PDFs and archives made with Pillow, zipfile and tarfile, plus harmless anomalies
(appended scripts/archives/blobs, wrong extensions, path traversal names, polyglots, PDF
actions, anomalies nested in archives). Nothing in it runs or does harm; the "payloads" are
inert strings. Write it OUTSIDE the repository (data is never committed):

    uv run --group prep python -I -m prep.toy_corpus --out /home/user/tree-data --clean 3000

Index: ``<out>/index.jsonl``, one line per file:
{"path", "sha256", "label", "family", "group", "source", "license"}. ``group`` ties files made
from the same base (same generator batch) so grouped splits keep them on one side.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import tarfile
import zipfile
from pathlib import Path

PHP = b"<?php echo 'toy payload, inert'; ?>\n"
HTML = b"<html><script>console.log('toy payload, inert')</script></html>\n"
SH = b"#!/bin/sh\necho toy payload, inert\n"
ELF = b"\x7fELF\x02\x01\x01" + b"\0" * 57  # header only, not a program


def image(r: random.Random, fmt: str) -> bytes:
    from PIL import Image

    w, h = r.randint(16, 160), r.randint(16, 160)
    img = Image.new("RGB", (w, h), tuple(r.randrange(256) for _ in range(3)))
    px = img.load()
    for _ in range(r.randint(10, 400)):
        px[r.randrange(w), r.randrange(h)] = tuple(r.randrange(256) for _ in range(3))
    buf = io.BytesIO()
    kw = {"quality": r.randint(50, 95)} if fmt == "JPEG" else {}
    if fmt == "JPEG" and r.random() < 0.3:
        exif = Image.Exif()
        exif[0x010E] = r.choice(["Holiday", "Garden", "IMG description", "Scan"])
        exif[0x0110] = r.choice(["Pixel 7", "iPhone 13", "EOS 80D"])
        kw["exif"] = exif.tobytes()
    img.save(buf, fmt, **kw)
    return buf.getvalue()


def pdf(r: random.Random, extra: str = "") -> bytes:
    text = " ".join(r.choice(["alpha", "beta", "report", "page", "total", "2026"])
                    for _ in range(r.randint(3, 30)))
    content = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objs = [
        f"<< /Type /Catalog /Pages 2 0 R {extra} >>".encode(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>",
        b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n" + content
        + b"\nendstream",
    ]
    if r.random() < 0.3:
        objs[2] = objs[2][:-2] + b" /Annots [<< /Subtype /Link /A << /S /URI /URI (https://example.org) >> >>] >>"
    out = bytearray(b"%PDF-1.4\n")
    offs = []
    for i, o in enumerate(objs, 1):
        offs.append(len(out))
        out += f"{i} 0 obj\n".encode() + o + b"\nendobj\n"
    x = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for o in offs:
        out += f"{o:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{x}\n%%EOF\n".encode()
    return bytes(out)


def zip_of(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for n, d in files.items():
            z.writestr(n, d)
    return buf.getvalue()


def tgz_of(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for n, d in files.items():
            ti = tarfile.TarInfo(n)
            ti.size = len(d)
            ti.mtime = 1_700_000_000
            t.addfile(ti, io.BytesIO(d))
    return buf.getvalue()


def any_image(r):
    fmt, ext = r.choice([("JPEG", "jpg"), ("PNG", "png"), ("GIF", "gif")])
    return image(r, fmt), ext


def clean(r: random.Random, kind: str) -> tuple[bytes, str]:
    if kind == "jpeg":
        return image(r, "JPEG"), "jpg"
    if kind == "png":
        return image(r, "PNG"), "png"
    if kind == "gif":
        return image(r, "GIF"), "gif"
    if kind == "pdf":
        return pdf(r), "pdf"
    if kind == "zip":
        return zip_of({f"photos/IMG_{i:04d}.{e}": d for i, (d, e) in
                       enumerate(any_image(r) for _ in range(r.randint(1, 4)))}), "zip"
    if kind == "tgz":
        return tgz_of({f"scan/{i}.pdf": pdf(r) for i in range(r.randint(1, 3))}), "tar.gz"
    if kind == "padded":  # some cameras pad JPEGs with zeros: benign
        return image(r, "JPEG") + b"\0" * r.randint(16, 4096), "jpg"
    raise ValueError(kind)


CLEAN_KINDS = ["jpeg", "png", "gif", "pdf", "zip", "tgz", "padded"]


def bad(r: random.Random, fam: str) -> tuple[bytes, str]:
    img, ext = any_image(r)
    if fam == "append-script":
        return img + r.choice([PHP, HTML, SH]), ext
    if fam == "append-zip":
        return img + zip_of({"readme.txt": b"toy"}), ext
    if fam == "append-exe":
        return img + ELF + bytes(r.randrange(256) for _ in range(r.randint(64, 2048))), ext
    if fam == "append-blob":  # high-entropy data after the image
        return img + bytes(r.randrange(256) for _ in range(r.randint(2048, 32768))), ext
    if fam == "wrong-ext":
        return r.choice([pdf(r), HTML * 3, SH * 2]), r.choice(["jpg", "png", "gif"])
    if fam == "polyglot-pdf":  # an image with a PDF after it, or a PDF with an archive after it
        return (img + pdf(r), ext) if r.random() < .5 else (pdf(r) + zip_of({"a.txt": b"x"}), "pdf")
    if fam == "zip-traversal":
        return zip_of({r.choice(["../../etc/toy.txt", "../evil.jpg", "/abs/toy.jpg"]): img}), "zip"
    if fam == "pdf-action":
        return pdf(r, r.choice(["/OpenAction << /S /JavaScript /JS (app.alert\\(1\\)) >>",
                                "/OpenAction << /S /Launch /F (calc.exe) >>",
                                "/AA << /O << /S /JavaScript /JS (void 0) >> >>"])), "pdf"
    if fam == "nested-append":  # an image with a script after it, inside an archive
        inner = img + PHP
        return (zip_of({f"pics/{r.randint(0, 999)}.{ext}": inner}), "zip") if r.random() < .5 \
            else (tgz_of({f"pics/x.{ext}": inner}), "tar.gz")
    raise ValueError(fam)


BAD_FAMILIES = ["append-script", "append-zip", "append-exe", "append-blob", "wrong-ext",
                "polyglot-pdf", "zip-traversal", "pdf-action", "nested-append"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--clean", type=int, default=3000)
    ap.add_argument("--per-family", type=int, default=60)
    ap.add_argument("--group-size", type=int, default=20, help="files per group")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args(argv)
    r = random.Random(args.seed)
    rows = []

    def put(data: bytes, ext: str, label: int, fam: str, group: str, i: int):
        rel = Path("bad" if label else "clean") / fam / f"{i:06d}.{ext}"
        p = args.out / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        rows.append({"path": str(rel), "sha256": hashlib.sha256(data).hexdigest(), "label": label,
                     "family": fam, "group": group, "source": "toy-generator",
                     "license": "CC0-1.0"})

    for i in range(args.clean):
        kind = CLEAN_KINDS[i % len(CLEAN_KINDS)]
        put(*clean(r, kind), 0, "clean", f"{kind}-{i // (args.group_size * len(CLEAN_KINDS))}", i)
    for fam in BAD_FAMILIES:
        for i in range(args.per_family):
            put(*bad(r, fam), 1, fam, f"{fam}-{i // args.group_size}", i)
    with open(args.out / "index.jsonl", "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    print(f"{len(rows)} files -> {args.out / 'index.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
