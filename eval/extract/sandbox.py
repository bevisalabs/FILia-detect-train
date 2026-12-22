"""Run the tools' own extractors with their built-in default keys, inside the stego-gen
container (tools/stego-gen: --network=none, non-root, read-only root, no capabilities,
memory/CPU/pid limits, a timeout per file). Used for the defaults only, never for guessing.

    OutGuess  ``outguess -r``            (key "Default key")
    F5        ``Extract`` without ``-p``  (password "abc123")
    Steghide  ``steghide extract -p ""`` (empty passphrase; needed to decrypt)
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

IMAGE = "fdt-stego-gen:2"
MAX_OUTPUT = 64 << 20


def available(image: str = IMAGE) -> bool:
    if not shutil.which("docker"):
        return False
    return subprocess.run(["docker", "image", "inspect", image], capture_output=True).returncode == 0


def extract_defaults(jobs: list[tuple[str, Path]], image: str = IMAGE, timeout: int = 60,
                     memory: str = "1g", work: Path | None = None) -> dict[int, dict]:
    """jobs: (tool, file). Returns {job index: {"status", "data", "message", "declared"}}."""
    if not jobs:
        return {}
    tmp = Path(tempfile.mkdtemp(prefix="fdt-x-", dir=work))
    try:
        os.chmod(tmp, 0o777 if os.getuid() == 0 else 0o700)
        lines = []
        for i, (tool, f) in enumerate(jobs):
            shutil.copyfile(f, tmp / f"in{i}.jpg")
            lines.append(f"j{i}\textract-nokey\t{tool}\t/job/in{i}.jpg\t/job/out{i}.bin\t-\t-")
        (tmp / "jobs.tsv").write_text("".join(x + "\n" for x in lines))
        user = "10001:10001" if os.getuid() == 0 else f"{os.getuid()}:{os.getgid()}"
        cmd = ["docker", "run", "--rm", "--network=none", f"--user={user}", "--read-only",
               "--tmpfs=/tmp:rw,size=256m", "--cap-drop=ALL", "--security-opt=no-new-privileges",
               f"--memory={memory}", f"--memory-swap={memory}", "--cpus=1", "--pids-limit=256",
               "-e", f"STEGO_TIMEOUT={timeout}", "-v", f"{tmp}:/job", image,
               "/job/jobs.tsv", "/job/results.tsv"]
        subprocess.run(cmd, check=False, capture_output=True,
                       timeout=(timeout + 10) * len(jobs) + 120)
        out: dict[int, dict] = {}
        res = tmp / "results.tsv"
        rows = res.read_text().splitlines() if res.exists() else []
        for ln in rows:
            f = (ln.split("\t") + [""] * 5)[:5]
            i = int(f[0][1:])
            o = tmp / f"out{i}.bin"
            data = None
            if f[1] == "ok" and o.exists() and o.stat().st_size <= MAX_OUTPUT:
                data = o.read_bytes()
            m = re.search(r"Length of embedded file: (\d+)|len: (\d+)", f[4])
            declared = int(next(g for g in m.groups() if g)) if m else None
            out[i] = {"status": f[1], "data": data, "message": f[4][:300], "declared": declared}
        return out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
