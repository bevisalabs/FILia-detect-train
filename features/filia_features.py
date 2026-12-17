"""Interface to FILia's feature extractor (``filia features --jsonl``) - PLACEHOLDER.

docs/PLAN.md requires that every feature for M1-M5 is computed by FILia's own Rust code, so
training and FILia never disagree (no train/serve skew). That subcommand does not exist in FILia
yet. Until it does, this module only defines the contract and fails loudly; the CPU training
scripts (train/m1_names.py, train/m3_structure.py) accept the same JSONL from a file and have a
``--demo`` mode with synthetic rows.

Contract (one JSON object per line, UTF-8):

    {"id": "<stable id>", "family": "<attack family or 'clean'>", "label": 0 | 1,
     "name": "<file name, M1 only>",
     "features": {"<feature name>": <number>, ...},     # M3/M4/M5, names fixed per FILia version
     "filia_version": "x.y.z", "feature_schema": "<sha256 of the feature name list>"}

Planned call (FILia side, to be implemented):

    filia features --jsonl --kind names|structure|metadata --label 1 --family zip-append <paths>

This runs on the CPU prep machine, never on the GPU box.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path


class FiliaFeaturesUnavailable(RuntimeError):
    pass


def extract(paths: list[Path], kind: str, label: int, family: str,
            filia: str = "filia") -> Iterator[dict]:
    exe = shutil.which(filia)
    if not exe:
        raise FiliaFeaturesUnavailable(f"{filia!r} not found on PATH")
    probe = subprocess.run([exe, "features", "--help"], capture_output=True, text=True, check=False)
    if probe.returncode != 0:
        raise FiliaFeaturesUnavailable(
            "this FILia build has no `features` subcommand yet (see docs/PLAN.md, milestone M0)")
    cmd = [exe, "features", "--jsonl", "--kind", kind, "--label", str(label), "--family", family,
           "--", *map(str, paths)]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as p:
        assert p.stdout is not None
        for line in p.stdout:
            yield json.loads(line)
        if p.wait() != 0:
            raise RuntimeError(f"filia features failed with exit code {p.returncode}")
