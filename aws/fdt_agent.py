#!/usr/bin/env python3
"""fdt-agent: heartbeat and remote control for filia-detect-train instances.

Runs on the EC2 instance as the transient systemd unit ``fdt-agent``, started by the bootstrap
(aws/instance-prelude.sh). Standard library only: it runs on the system python3 (cloud-init
needs one) before uv or the project code exist.

Every FDT_AGENT_INTERVAL seconds (default 60) it
  * reads  s3://$FDT_BUCKET/$FDT_PREFIX/control/<run-id>.json and applies it:
      "action": "stop"            graceful stop (checkpoint, upload logs, power off)
      "extend_max_hours": H       power off H hours after the original deadline (0..cap)
  * writes s3://$FDT_BUCKET/$FDT_PREFIX/status/<run-id>/<instance-id>.json (the heartbeat).
On SIGTERM (power-off) it writes a final heartbeat and uploads its log. One small GET and one
small PUT per minute; no inbound connection is needed for any of it.
"""

from __future__ import annotations

import calendar
import hashlib
import hmac
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

STATE_DIR = Path(os.environ.get("FDT_STATE_DIR", "/var/lib/fdt"))
BOOT_LOG = Path("/var/log/fdt-bootstrap.log")
AGENT_LOG = Path("/var/log/fdt-agent.log")
SCHEDULED = Path("/run/systemd/shutdown/scheduled")
JOB_RE = r"python[0-9.]* .*-m (prep|train)\."  # also torchrun and its workers (-u -m train.)
RUNNER_RE = r"(prep/run_prep|train/run_train)\.sh"
STEP_RE = re.compile(r"\] ((?:\d/5|selftest)\b.*)")
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def env(key: str, default: str = "") -> str:
    return os.environ.get(key, default) or default


def num(value, default: float = 0.0) -> float:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


def iso(t: float | None) -> str | None:
    return None if t is None else time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))


def log(msg: str, boot: bool = False) -> None:
    line = f"[fdt-agent {iso(time.time())}] {msg}"
    print(line, flush=True)
    for p in (AGENT_LOG, BOOT_LOG) if boot else (AGENT_LOG,):
        try:
            with open(p, "a") as f:
                f.write(line + "\n")
        except OSError:
            pass


def run(cmd: list[str], timeout: float = 30, data: bytes | None = None):
    try:
        return subprocess.run(cmd, input=data, capture_output=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None


# ------------------------------------------------------------------ instance metadata (IMDSv2)
def imds(path: str) -> str:
    base = "http://169.254.169.254/latest/"
    try:
        req = urllib.request.Request(base + "api/token", method="PUT",
                                     headers={"X-aws-ec2-metadata-token-ttl-seconds": "60"})
        tok = urllib.request.urlopen(req, timeout=2).read().decode()
        req = urllib.request.Request(base + "meta-data/" + path,
                                     headers={"X-aws-ec2-metadata-token": tok})
        return urllib.request.urlopen(req, timeout=2).read().decode().strip()
    except Exception:
        return ""


# ------------------------------------------------------------------ S3: signed HTTPS, AWS CLI as fallback
# The agent signs its few S3 requests itself (SigV4, instance-role credentials from IMDS, kept in
# memory only, never logged), so it works before the AWS CLI is installed and while the system
# shuts down (a snap-installed CLI may already be gone then). The CLI is the fallback.
def sigv4_headers(method: str, host: str, path: str, region: str, body: bytes,
                  akid: str, secret: str, token: str | None, amzdate: str,
                  extra: dict | None = None) -> dict:
    """Headers (incl. Authorization) for an S3 request without a query string."""
    payload = hashlib.sha256(body).hexdigest()
    h = {"host": host, "x-amz-content-sha256": payload, "x-amz-date": amzdate,
         **{k.lower(): v for k, v in (extra or {}).items()}}
    if token:
        h["x-amz-security-token"] = token
    names = sorted(h)
    signed = ";".join(names)
    canon = "\n".join([method, path, "", *(f"{k}:{h[k].strip()}" for k in names), "",
                       signed, payload])
    scope = f"{amzdate[:8]}/{region}/s3/aws4_request"
    sts = "\n".join(["AWS4-HMAC-SHA256", amzdate, scope,
                     hashlib.sha256(canon.encode()).hexdigest()])
    k = ("AWS4" + secret).encode()
    for part in (amzdate[:8], region, "s3", "aws4_request"):
        k = hmac.new(k, part.encode(), hashlib.sha256).digest()
    sig = hmac.new(k, sts.encode(), hashlib.sha256).hexdigest()
    h["authorization"] = (f"AWS4-HMAC-SHA256 Credential={akid}/{scope}, "
                          f"SignedHeaders={signed}, Signature={sig}")
    return h


_creds: dict = {}


def role_creds() -> tuple[str, str, str] | None:
    if _creds.get("exp", 0) - time.time() < 600:
        role = imds("iam/security-credentials/").splitlines()
        try:
            d = json.loads(imds("iam/security-credentials/" + role[0])) if role else {}
            exp = calendar.timegm(time.strptime(d["Expiration"], "%Y-%m-%dT%H:%M:%SZ"))
            _creds.update(k=(d["AccessKeyId"], d["SecretAccessKey"], d["Token"]), exp=exp)
        except (KeyError, ValueError, IndexError):
            return None
    return _creds.get("k")


def s3_http(method: str, key: str, body: bytes = b"", ctype: str | None = None):
    """Returns the body (GET), b"" (PUT), None for a missing object; raises on other errors."""
    c = role_creds()
    if not c:
        raise OSError("no instance-role credentials")
    bucket, region = env("FDT_BUCKET"), env("AWS_REGION", env("AWS_DEFAULT_REGION", "eu-north-1"))
    path = "/" + urllib.parse.quote(f"{env('FDT_PREFIX', 'filia-detect')}/{key}", safe="/-_.~")
    host = f"{bucket}.s3.{region}.amazonaws.com"
    if "." in bucket:  # dotted names break virtual-host TLS: path style
        host, path = f"s3.{region}.amazonaws.com", f"/{bucket}{path}"
    h = sigv4_headers(method, host, path, region, body, *c,
                      time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()),
                      {"content-type": ctype} if ctype else None)
    h.pop("host")
    req = urllib.request.Request(f"https://{host}{path}", data=body if method == "PUT" else None,
                                 method=method, headers=h)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.read()
    except urllib.error.HTTPError as e:
        if e.code == 404 and method == "GET":
            return None
        raise


def aws_cli() -> str | None:
    return shutil.which("aws", path=env("PATH") + ":/snap/bin:/usr/local/bin")


def s3_uri(key: str) -> str:
    return f"s3://{env('FDT_BUCKET')}/{env('FDT_PREFIX', 'filia-detect')}/{key}"


_warned: set = set()


def _http_failed(what: str, err: Exception) -> None:
    if what not in _warned:  # once per kind; the message never contains credentials
        _warned.add(what)
        log(f"WARNING: S3 {what} over HTTPS failed ({type(err).__name__}: {str(err)[:120]}); "
            "using the AWS CLI")


def s3_put(key: str, data: bytes, ctype: str = "application/json") -> bool:
    try:
        s3_http("PUT", key, data, ctype)
        return True
    except Exception as e:
        _http_failed("PUT", e)
    a = aws_cli()
    r = a and run([a, "s3", "cp", "--only-show-errors", "--content-type", ctype, "-",
                   s3_uri(key)], timeout=60, data=data)
    return bool(r) and r.returncode == 0


def s3_get(key: str) -> bytes | None:
    try:
        return s3_http("GET", key)
    except Exception as e:
        _http_failed("GET", e)
    a = aws_cli()
    r = a and run([a, "s3", "cp", "--only-show-errors", s3_uri(key), "-"], timeout=60)
    return r.stdout if r and r.returncode == 0 else None


# ------------------------------------------------------------------ pure helpers (unit-tested)
def parse_control(raw: bytes | None) -> dict:
    """Control object -> normalised dict. Unknown or broken content means 'keep running'."""
    try:
        d = json.loads(raw or b"{}")
    except ValueError:
        d = {}
    if not isinstance(d, dict):
        d = {}
    return {"action": "stop" if d.get("action") == "stop" else "run",
            "extend_max_hours": num(d.get("extend_max_hours")),
            "pause_relaunch": d.get("pause_relaunch") is True}


def plan_deadline(base: float, extend_h: float, cap_h: float, now: float) -> float:
    """Shutdown time for an extension of extend_h hours past base, clamped to [0, cap_h], and
    never earlier than 10 minutes from now (so lowering an extension cannot kill a run at once)."""
    ext = min(max(extend_h, 0.0), max(cap_h, 0.0))
    return max(base + ext * 3600, now + 600)


def tail_lines(path: Path, n: int, max_bytes: int = 65536) -> list[str]:
    try:
        with open(path, "rb") as f:
            f.seek(max(0, f.seek(0, 2) - max_bytes))
            data = f.read()
    except OSError:
        return []
    return [ANSI_RE.sub("", ln)[:300] for ln in data.decode("utf-8", "replace").splitlines()][-n:]


def read_kv(path: Path) -> dict:
    out: dict[str, str] = {}
    try:
        for ln in path.read_text().splitlines():
            k, sep, v = ln.partition("=")
            if sep and re.fullmatch(r"[A-Z_][A-Z0-9_]*", k):
                out[k] = v
    except OSError:
        pass
    return out


def progress(job: dict) -> dict:
    """Step from the prep/train log, epoch/step/loss from train_log.jsonl, last log lines."""
    lines = tail_lines(Path(job["FDT_JOB_LOG"]), 60) if job.get("FDT_JOB_LOG") else []
    lines = lines or tail_lines(BOOT_LOG, 60)
    out: dict = {"log_tail": lines[-8:]}
    for ln in reversed(lines):
        m = STEP_RE.search(ln)
        if m:
            out["step"] = m.group(1)[:200]
            break
    if job.get("FDT_TRAIN_LOG"):
        for ln in reversed(tail_lines(Path(job["FDT_TRAIN_LOG"]), 50)):
            try:
                rec = json.loads(ln)
            except ValueError:
                continue
            if "val" in rec and "val" not in out:
                out["val"] = {"epoch": rec.get("epoch"), **{k: rec["val"].get(k) for k in
                              ("auc", "acc", "loss") if k in rec["val"]}}
            if "step" in rec and "train" not in out:
                out["train"] = {k: rec.get(k) for k in ("epoch", "step", "loss", "img_per_s")}
                out["train"].update({k: rec[k] for k in ("data_wait", "data_wait_max",
                                                         "world_size") if k in rec})
            if "val" in out and "train" in out:
                break
    return out


def scheduled_shutdown() -> float | None:
    for k, v in read_kv(SCHEDULED).items():
        if k == "USEC" and v.isdigit():
            return int(v) / 1e6
    return None


# ------------------------------------------------------------------ system state
CPU_FIELDS = ("user", "nice", "system", "idle", "iowait", "irq", "softirq", "steal")
_cpu_prev: list = []


def cpu_split(prev: list[int], cur: list[int]) -> dict:
    """% of CPU time per /proc/stat field between two samples (all CPUs together)."""
    d = [max(b - a, 0) for a, b in zip(prev, cur, strict=False)]
    tot = sum(d)
    return {k: round(100 * v / tot, 1) for k, v in zip(CPU_FIELDS, d, strict=False)} if tot else {}


def proc_states(proc: Path = Path("/proc")) -> dict:
    """Number of processes per state (R running, D blocked in the kernel, S sleeping, ...)."""
    out: dict[str, int] = {}
    for p in proc.iterdir():
        try:
            st = (p / "stat").read_text().rsplit(")", 1)[1].split()[0] if p.name.isdigit() else ""
        except (OSError, IndexError):
            continue
        if st:
            out[st] = out.get(st, 0) + 1
    return out


def system() -> dict:
    out: dict = {"cpus": os.cpu_count(), "load": [round(x, 2) for x in os.getloadavg()]}
    try:  # CPU split since the last heartbeat, and process states right now
        with open("/proc/stat") as f:
            cur = [int(x) for x in f.readline().split()[1:1 + len(CPU_FIELDS)]]
        if _cpu_prev:
            out["cpu_pct"] = cpu_split(_cpu_prev, cur)
        _cpu_prev[:] = cur
        out["procs"] = proc_states()
    except (OSError, ValueError):
        pass
    mem = {k: num(v.split()[0]) for k, v in
           (ln.split(":", 1) for ln in Path("/proc/meminfo").read_text().splitlines()
            if ln.startswith(("MemTotal:", "MemAvailable:")))}
    tot, avail = mem.get("MemTotal", 0), mem.get("MemAvailable", 0)
    if tot:
        out["mem_used_pct"] = round(100 * (1 - avail / tot), 1)
    disks = []
    for m in ("/", "/mnt/fdt", "/opt/dlami/nvme"):
        if m == "/" or os.path.ismount(m):
            s = os.statvfs(m)
            total = s.f_blocks * s.f_frsize
            free = s.f_bavail * s.f_frsize
            disks.append({"mount": m, "used_pct": round(100 * (1 - free / max(total, 1)), 1),
                          "avail_gb": round(free / 1e9, 1)})
    out["disk"] = disks
    if shutil.which("nvidia-smi"):
        r = run(["nvidia-smi", "--query-gpu=" + ",".join(GPU_QUERY), "--format=csv,noheader,nounits"],
                timeout=15)
        if r and r.returncode == 0:
            out.update(parse_gpus(r.stdout.decode()))
    return out


GPU_QUERY = ("index", "utilization.gpu", "memory.used", "memory.total", "temperature.gpu",
             "power.draw", "name")
GPU_KEYS = ("index", "util_pct", "mem_used_mb", "mem_total_mb", "temp_c", "power_w")


def parse_gpus(text: str) -> dict:
    """nvidia-smi CSV (GPU_QUERY order, every GPU) -> {"gpu": [...], "gpu_name", "gpu_summary"}."""
    gpus, names = [], []
    for ln in text.splitlines():
        parts = [x.strip() for x in ln.split(",")]
        if len(parts) < len(GPU_QUERY):
            continue
        g = dict(zip(GPU_KEYS, (num(x) for x in parts[:len(GPU_KEYS)]), strict=True))
        g["index"] = int(g["index"])
        gpus.append(g)
        names.append(",".join(parts[len(GPU_KEYS):]))
    if not gpus:
        return {}
    util = [g["util_pct"] for g in gpus]
    return {"gpu": gpus, "gpu_name": names[0] if len(set(names)) == 1 else names,
            "gpu_summary": {"count": len(gpus), "util_avg": round(sum(util) / len(util), 1),
                            "util_min": min(util), "util_max": max(util),
                            "mem_used_mb": sum(g["mem_used_mb"] for g in gpus),
                            "mem_total_mb": sum(g["mem_total_mb"] for g in gpus),
                            "power_w": round(sum(g["power_w"] for g in gpus), 1)}}


def host_keys() -> list[str]:
    keys = []
    for p in sorted(Path("/etc/ssh").glob("ssh_host_*_key.pub")):
        try:
            parts = p.read_text().split()
        except OSError:
            continue
        if len(parts) >= 2:
            keys.append(f"{parts[0]} {parts[1]}")
    return keys


# ------------------------------------------------------------------ the agent
class Agent:
    def __init__(self) -> None:
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        self.state_file = STATE_DIR / "agent-state.json"
        try:
            self.st = json.loads(self.state_file.read_text())
        except (OSError, ValueError):
            self.st = {}
        self.run_id = env("FDT_RUN_ID", "unknown")
        self.role = env("FDT_ROLE", "unknown")
        self.iid = imds("instance-id") or "unknown"
        self.meta = {"type": imds("instance-type"),
                     "az": imds("placement/availability-zone"),
                     "market": "spot" if imds("instance-life-cycle") == "spot" else "on-demand"}
        self.max_h = num(env("FDT_MAX_HOURS"), 8)
        self.cap_h = num(env("FDT_EXTEND_CAP_HOURS"), 6)
        default_grace = 15 if self.role == "train" else 2
        self.grace_min = num(env("FDT_STOP_GRACE_MIN"), default_grace)
        self.interval = num(env("FDT_AGENT_INTERVAL"), 60)
        self.boot = time.time() - num(Path("/proc/uptime").read_text().split()[0])
        if "base_deadline" not in self.st:  # first start: the bootstrap's `shutdown -h +N`
            self.st["base_deadline"] = scheduled_shutdown() or self.boot + self.max_h * 3600
            self.st["extend_h"] = 0.0
        self.term = threading.Event()
        self.warned_no_aws = False
        self.save()

    def save(self) -> None:
        tmp = self.state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.st))
        tmp.replace(self.state_file)

    # -------------------------------------------------- control
    def apply(self, ctl: dict, now: float) -> None:
        ext = min(max(ctl["extend_max_hours"], 0.0), self.cap_h)
        if ext != self.st.get("extend_h") and not self.st.get("stop_t0"):
            target = plan_deadline(self.st["base_deadline"], ext, self.cap_h, now)
            mins = max(1, math.ceil((target - now) / 60))
            r = run(["shutdown", "-h", f"+{mins}", "fdt max runtime reached"])
            if r and r.returncode == 0:
                log(f"deadline moved: extension {ext:g} h (cap {self.cap_h:g} h), "
                    f"power-off at {iso(now + mins * 60)}", boot=True)
                self.st["extend_h"] = ext
                self.save()
            else:
                log("ERROR: could not reschedule the shutdown")
        if ctl["action"] == "stop" or self.st.get("stop_t0"):
            self.stop(now)

    def stop(self, now: float) -> None:
        job = read_kv(STATE_DIR / "job.env")
        if not self.st.get("stop_t0"):
            self.st["stop_t0"] = now
            self.save()
            log(f"stop requested via control/{self.run_id}.json: asking the job to finish "
                f"(grace {self.grace_min:g} min)", boot=True)
        (STATE_DIR / "stop-requested").touch()
        if job.get("FDT_STOP_FILE"):  # the trainer checkpoints and exits when this appears
            try:
                Path(job["FDT_STOP_FILE"]).touch()
            except OSError:
                pass
        waited = now - self.st["stop_t0"]
        runner = run(["pgrep", "-f", RUNNER_RE])
        if waited > 60 and runner is not None and runner.returncode == 1:
            self.power_off("no job running")
        elif waited > self.grace_min * 60 and not self.st.get("killed_t"):
            log("grace period over: sending SIGTERM to the job", boot=True)
            run(["pkill", "-TERM", "-f", JOB_RE])
            self.st["killed_t"] = now
            self.save()
        elif self.st.get("killed_t") and now - self.st["killed_t"] > 180:
            self.power_off("job did not exit after SIGTERM")

    def power_off(self, why: str) -> None:
        log(f"powering off ({why})", boot=True)
        self.heartbeat(final=True, phase="stopped")
        self.upload_logs()
        run(["shutdown", "-h", "now"])
        self.term.wait(600)

    # -------------------------------------------------- heartbeat
    def heartbeat(self, final: bool = False, phase: str | None = None) -> None:
        now = time.time()
        job = read_kv(STATE_DIR / "job.env")
        try:
            phase = phase or (STATE_DIR / "phase").read_text().strip()
        except OSError:
            phase = phase or "boot"
        hb = {
            "v": 1, "run_id": self.run_id, "instance_id": self.iid, "role": self.role,
            **self.meta, "time": iso(now), "boot": iso(self.boot),
            "uptime_s": int(now - self.boot), "phase": phase, "final": final,
            "deadline": iso(scheduled_shutdown()),
            "base_deadline": iso(self.st["base_deadline"]),
            "extend_max_hours": self.st.get("extend_h", 0.0), "extend_cap_hours": self.cap_h,
            "stop_requested": bool(self.st.get("stop_t0")),
            "exit_code": job.get("FDT_EXIT_CODE"),
            "world_size": int(num(job.get("FDT_WORLD_SIZE"), 0)) or None,
            "ssh_host_keys": host_keys(),
            **system(), **progress(job),
        }
        data = json.dumps(hb, separators=(",", ":")).encode()
        if not s3_put(f"status/{self.run_id}/{self.iid}.json", data):
            if not self.warned_no_aws:
                log("WARNING: heartbeat upload failed (retrying every interval)")
                self.warned_no_aws = True

    def upload_logs(self) -> None:
        dest = f"runs/{self.run_id}/logs" if self.role == "train" else f"logs/{self.run_id}"
        stamp = int(time.time())
        for p in (AGENT_LOG, BOOT_LOG):
            try:
                with open(p, "rb") as f:
                    f.seek(max(0, f.seek(0, 2) - (8 << 20)))  # last 8 MB
                    data = f.read()
            except OSError:
                continue
            s3_put(f"{dest}/{p.stem}-{self.iid}-{stamp}.log", data, "text/plain")

    def loop(self) -> None:
        log(f"started: run {self.run_id}, role {self.role}, {self.iid} {self.meta}, "
            f"deadline {iso(scheduled_shutdown())}, extension cap {self.cap_h:g} h", boot=True)
        while not self.term.is_set():
            now = time.time()
            raw = s3_get(f"control/{self.run_id}.json")
            if raw is not None or self.st.get("stop_t0"):
                self.apply(parse_control(raw), now)
            self.heartbeat()
            self.term.wait(self.interval)
        self.heartbeat(final=True, phase="shutdown")
        self.upload_logs()
        log("final heartbeat written")


def main(argv: list[str]) -> int:
    if argv[1:] != ["run"]:
        print(__doc__)
        return 2
    agent = Agent()
    signal.signal(signal.SIGTERM, lambda *_: agent.term.set())
    signal.signal(signal.SIGINT, lambda *_: agent.term.set())
    agent.loop()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
