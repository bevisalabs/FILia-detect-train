"""Build a pinned manifest of real, clean archives from PyPI (sdists .tar.gz and wheels .zip).

For each package the latest release's sdist and one wheel are taken, with the SHA-256 that
PyPI publishes. Only packages whose metadata names a permissive licence are kept (licence
expression or trove classifier: MIT, BSD, Apache-2.0, ISC, PSF); the licence of each file is
recorded. Nothing is downloaded except the JSON metadata.

    uv run python -I -m corpus.pypi_manifest --out data/corpus-pypi-archives.toml
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

from fdtlib import manifest as mf

PACKAGES = """
requests urllib3 idna certifi charset-normalizer six python-dateutil pytz attrs packaging
setuptools wheel pip click jinja2 markupsafe itsdangerous flask werkzeug pyyaml toml tomli
tomlkit colorama tqdm rich pygments typing-extensions pydantic annotated-types sniffio anyio
h11 httpx httpcore pluggy iniconfig pytest coverage filelock platformdirs virtualenv
distlib zipp importlib-metadata more-itertools decorator wrapt cachetools pyasn1 rsa
oauthlib requests-oauthlib jmespath s3transfer botocore boto3 docutils babel alabaster
imagesize snowballstemmer sphinx pyparsing cycler kiwisolver fonttools pillow numpy
networkx sympy mpmath scipy pandas tzdata openpyxl et-xmlfile xlrd lxml soupsieve
beautifulsoup4 html5lib webencodings bleach defusedxml markdown mistune tabulate
prettytable wcwidth prompt-toolkit sqlparse sqlalchemy greenlet psutil pexpect ptyprocess
tornado pyzmq traitlets jedi parso asttokens executing pure-eval stack-data ipython
matplotlib-inline isort black mypy-extensions pathspec flake8 pycodestyle pyflakes
mccabe pylint astroid tomli-w msgpack cffi pycparser cryptography pynacl bcrypt paramiko
invoke fabric gunicorn uvicorn starlette fastapi websockets aiohttp yarl multidict frozenlist
aiosignal async-timeout redis celery kombu vine amqp billiard python-dotenv jsonschema
referencing rpds-py jsonpointer
""".split()

PERMISSIVE = {
    "MIT": "MIT", "MIT License": "MIT", "BSD License": "BSD-3-Clause", "BSD": "BSD-3-Clause",
    "BSD-3-Clause": "BSD-3-Clause", "BSD-2-Clause": "BSD-2-Clause", "Apache-2.0": "Apache-2.0",
    "Apache Software License": "Apache-2.0", "Apache 2.0": "Apache-2.0", "ISC": "ISC",
    "ISC License (ISCL)": "ISC", "Python Software Foundation License": "PSF-2.0", "PSF-2.0": "PSF-2.0",
}


def licence_of(info: dict) -> str | None:
    expr = (info.get("license_expression") or "").strip()
    if expr:
        parts = [p.strip("() ") for p in expr.replace(" AND ", " OR ").split(" OR ")]
        if parts and all(p in PERMISSIVE for p in parts):
            return expr
        return None
    for c in info.get("classifiers") or []:
        if c.startswith("License :: OSI Approved :: "):
            name = c.rsplit(" :: ", 1)[1]
            if name in PERMISSIVE:
                return PERMISSIVE[name]
    lic = (info.get("license") or "").strip()
    return PERMISSIVE.get(lic)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--packages", nargs="*", default=PACKAGES)
    a = ap.parse_args(argv)
    items, skipped = [], []
    for name in a.packages:
        req = urllib.request.Request(f"https://pypi.org/pypi/{name}/json",
                                     headers={"User-Agent": "filia-detect-train-corpus/0.1"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                meta = json.load(r)
        except Exception as e:  # noqa: BLE001 - report and go on
            skipped.append(f"{name}: {e}")
            continue
        lic = licence_of(meta["info"])
        if not lic:
            skipped.append(f"{name}: licence not permissive or unclear")
            continue
        version = meta["info"]["version"]
        files = meta.get("urls") or []
        picks = [f for f in files if f["packagetype"] == "sdist" and f["filename"].endswith(".tar.gz")][:1]
        wheels = [f for f in files if f["packagetype"] == "bdist_wheel"]
        wheels.sort(key=lambda f: (not f["filename"].endswith("-none-any.whl"), f["filename"]))
        picks += wheels[:1]
        for f in picks:
            if f["size"] > 32 << 20:
                continue
            ident = f["filename"].replace("+", "_")
            items.append(mf.Item(
                id="".join(c if c.isalnum() or c in "-_." else "_" for c in ident),
                url=f["url"], sha256=f["digests"]["sha256"], licence=lic, label="clean",
                family="pypi", attribution=f"{name} {version} (PyPI)"))
    m = mf.Manifest(name=a.out.stem, family="pypi", kind="archive", ship_ok=False,
                    description="Real archives (sdists and wheels) of permissively licensed PyPI packages; "
                                "clean negatives for FILia's archive checks. Pinned by PyPI's SHA-256.",
                    items=items)
    mf.dump(m, a.out)
    print(f"wrote {a.out}: {len(items)} archives; skipped {len(skipped)}", file=sys.stderr)
    for s in skipped:
        print(f"  skip {s}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
