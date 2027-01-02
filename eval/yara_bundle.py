"""Build a FILia model bundle with an openly licensed YARA rule set, for the YARA bet.

The rule set is fetched from its original repository at a pinned commit, its ``.yara``
files are packed into a ZIP with fixed timestamps (so the SHA-256 is reproducible), a model
manifest (FILia's ``models.toml`` format, role ``yara-rules``) is written for it, and
``filia bundle prepare --manifest`` turns both into an installation bundle; its model part
(``filia-models.tar``) is taken out as ``bundle-RULESET.tar``, which
``eval.matrix --models BUNDLE --models-manifest MANIFEST`` uses without installing anything
(``inspect.models`` takes the model part, not the whole installation bundle).

    uv run python -I -m eval.yara_bundle --filia /home/user/target-int/release/filia \\
        --work /home/user/corpus-data/yara

Default rule set: ReversingLabs YARA rules (MIT, github.com/reversinglabs/reversinglabs-yara-rules).
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

from corpus import fetch as cf

RULESETS = {
    "reversinglabs": {
        "url": "https://github.com/reversinglabs/reversinglabs-yara-rules",
        "rev": "e0a0be54aa1e11ccfd6854e4f19e9476f328fd84",
        "include": ["yara/**/*.yara", "yara/**/*.yar"],
        "licence": "MIT",
        "licence_url": "https://github.com/reversinglabs/reversinglabs-yara-rules/blob/e0a0be54aa1e11ccfd6854e4f19e9476f328fd84/LICENSE",
    },
}


def extract_models_part(installation_bundle: Path, out: Path) -> None:
    """Writes the model part (``filia-bundle/filia-models.tar``) of a ``filia bundle prepare``
    bundle to ``out``; that part is what ``inspect.models`` uses without installing."""
    with tarfile.open(installation_bundle) as t:
        member = next((m for m in t.getmembers()
                       if m.isfile() and m.name.rsplit("/", 1)[-1] == "filia-models.tar"), None)
        if member is None:
            raise SystemExit(f"{installation_bundle}: no filia-models.tar inside")
        src = t.extractfile(member)
        assert src is not None
        tmp = out.with_suffix(".tar.part")
        with open(tmp, "wb") as dst:
            while chunk := src.read(1 << 20):
                dst.write(chunk)
        tmp.replace(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--filia", required=True)
    ap.add_argument("--work", type=Path, required=True, help="folder outside the repository")
    ap.add_argument("--ruleset", default="reversinglabs", choices=sorted(RULESETS))
    a = ap.parse_args(argv)
    rs = RULESETS[a.ruleset]
    work = a.work.resolve()
    work.mkdir(parents=True, exist_ok=True)

    class Args:
        max_per_source = 0

    src = {"id": f"yara-{a.ruleset}", "url": rs["url"], "rev": rs["rev"], "include": rs["include"],
           "label": 0, "family": "-", "license": rs["licence"], "group": "source"}
    rows = cf.fetch_git(src, work, Args())
    files = sorted(work / r["path"] for r in rows)
    zpath = work / f"{a.ruleset}-yara-{rs['rev'][:12]}.zip"
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for f in files:
            zi = zipfile.ZipInfo(f.relative_to(work / src["id"]).as_posix(), date_time=(2020, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(zi, f.read_bytes())
    data = zpath.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    entry_id = f"yara-{a.ruleset}"
    manifest = work / "models-eval.toml"
    manifest.write_text(
        "# Evaluation-only model manifest written by eval/yara_bundle.py\n"
        "[[model]]\n"
        f'id = "{entry_id}"\nrole = "yara-rules"\n'
        f'url = "{rs["url"]}/archive/{rs["rev"]}/{zpath.name}"\n'
        f'sha256 = "{sha}"\nbytes = {len(data)}\n'
        f'licence = "{rs["licence"]}"\nlicence_url = "{rs["licence_url"]}"\n'
        "gated = false\nredistributable = true\n"
        f'notes = "{len(files)} rule files at {rs["rev"]}, zipped by eval/yara_bundle.py"\n',
        encoding="utf-8")
    bundle = work / f"bundle-{a.ruleset}.tar"
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        subprocess.run([a.filia, "bundle", "prepare", "--no-config", "--skip-sandbox", "--manifest", str(manifest),
                        "--only", entry_id, "--from-file", f"{entry_id}={zpath}",
                        "--accept-licences", entry_id, "--out", tmp], check=True)
        extract_models_part(next(Path(tmp).glob("filia-bundle-*.tar")), bundle)
    print(f"bundle: {bundle}\nmanifest: {manifest}\nrule files: {len(files)}, sha256 {sha}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
