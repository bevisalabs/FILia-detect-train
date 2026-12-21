"""Instance access: fdt-agent helpers, user-data assembly and the dry runs of the aws/ scripts.

No AWS API is called: every script runs with FDT_DRY_RUN=1 and an `aws` stub on PATH that fails
the test if it is invoked.
"""

from __future__ import annotations

import base64
import datetime
import gzip
import importlib.util
import json
import os
import re
import subprocess
from pathlib import Path
from unittest import mock

import pytest

REPO = Path(__file__).resolve().parents[1]
AWS = REPO / "aws"

spec = importlib.util.spec_from_file_location("fdt_agent", AWS / "fdt_agent.py")
agent = importlib.util.module_from_spec(spec)
spec.loader.exec_module(agent)


# ------------------------------------------------------------------ agent: pure helpers
def test_parse_control_defaults_to_run():
    assert agent.parse_control(None) == {"action": "run", "extend_max_hours": 0.0,
                                         "pause_relaunch": False}
    assert agent.parse_control(b"not json")["action"] == "run"
    assert agent.parse_control(b"[1, 2]")["action"] == "run"
    assert agent.parse_control(b'{"action": "STOP"}')["action"] == "run"  # exact word only


def test_parse_control_fields():
    c = agent.parse_control(json.dumps({"action": "stop", "extend_max_hours": "2.5",
                                        "pause_relaunch": True}).encode())
    assert c == {"action": "stop", "extend_max_hours": 2.5, "pause_relaunch": True}
    assert agent.parse_control(b'{"extend_max_hours": "nan"}')["extend_max_hours"] == 0.0
    assert agent.parse_control(b'{"pause_relaunch": "yes"}')["pause_relaunch"] is False


def test_plan_deadline_clamps_to_cap_and_never_now():
    base, now = 10_000.0, 1_000.0
    assert agent.plan_deadline(base, 2, 6, now) == base + 2 * 3600
    assert agent.plan_deadline(base, 99, 6, now) == base + 6 * 3600
    assert agent.plan_deadline(base, -5, 6, now) == base
    # the original deadline already passed: lowering the extension leaves 10 minutes
    assert agent.plan_deadline(base, 0, 6, base + 50) == base + 50 + 600


def test_progress_prep_step_and_tail(tmp_path):
    log = tmp_path / "prep.log"
    log.write_text("".join(f"[run_prep 10:00:0{i}] line {i}\n" for i in range(5))
                   + "[run_prep 10:01:00] 3/5 stego embedding (CPU heavy)\n"
                   + "\x1b[31mcolour\x1b[0m\n")
    p = agent.progress({"FDT_JOB_LOG": str(log)})
    assert p["step"] == "3/5 stego embedding (CPU heavy)"
    assert p["log_tail"][-1] == "colour"
    assert len(p["log_tail"]) == 7


def test_progress_train_log(tmp_path):
    tl = tmp_path / "train_log.jsonl"
    recs = [{"t": 1, "epoch": 0, "step": 10, "loss": 0.7, "lr": 1e-3, "img_per_s": 900},
            {"t": 2, "epoch": 0, "val": {"auc": 0.61, "acc": 0.5}, "epoch_s": 100},
            {"t": 3, "epoch": 1, "step": 20, "loss": 0.6, "lr": 1e-3, "img_per_s": 950}]
    tl.write_text("\n".join(json.dumps(r) for r in recs) + "\n{broken\n")
    p = agent.progress({"FDT_TRAIN_LOG": str(tl), "FDT_JOB_LOG": str(tmp_path / "missing")})
    assert p["train"] == {"epoch": 1, "step": 20, "loss": 0.6, "img_per_s": 950}
    assert p["val"] == {"epoch": 0, "auc": 0.61, "acc": 0.5}


def test_progress_train_log_multi_gpu_fields(tmp_path):
    tl = tmp_path / "train_log.jsonl"
    tl.write_text(json.dumps({"t": 1, "epoch": 0, "step": 50, "loss": 1.2, "lr": 1e-3,
                              "img_per_s": 9100.0, "data_wait": 0.01, "data_wait_max": 0.03,
                              "world_size": 8}) + "\n")
    p = agent.progress({"FDT_TRAIN_LOG": str(tl)})
    assert p["train"]["world_size"] == 8 and p["train"]["data_wait_max"] == 0.03


def test_parse_gpus_reports_every_gpu():
    rows = "".join(f"{i}, {90 + i}, {40000 + i}, 143771, 50, 600.5, NVIDIA H200\n" for i in range(8))
    d = agent.parse_gpus(rows + "garbage\n")
    assert [g["index"] for g in d["gpu"]] == list(range(8))
    assert d["gpu_name"] == "NVIDIA H200"
    sm = d["gpu_summary"]
    assert sm["count"] == 8 and sm["util_min"] == 90 and sm["util_max"] == 97
    assert sm["util_avg"] == 93.5 and sm["mem_total_mb"] == 8 * 143771
    assert agent.parse_gpus("") == {}
    one = agent.parse_gpus("0, 12, 100, 24000, 40, [N/A], NVIDIA A10G\n")
    assert one["gpu"][0]["power_w"] == 0.0 and one["gpu_summary"]["count"] == 1


def test_job_regex_matches_torchrun_and_workers():
    for c in ["uv run --frozen --no-sync python -I -m train.m6_jpeg_stego --data d",
              "/opt/fdt/.venv/bin/python -I -m torch.distributed.run --standalone "
              "--nproc_per_node 8 -m train.m6_jpeg_stego --data d",
              "/opt/fdt/.venv/bin/python3.13 -u -m train.m6_jpeg_stego --data d",
              "python -I -m prep.covers"]:
        assert re.search(agent.JOB_RE, c), c
    assert not re.search(agent.JOB_RE, "bash train/run_train.sh")


def test_read_kv_last_wins_and_ignores_junk(tmp_path):
    f = tmp_path / "job.env"
    f.write_text("FDT_JOB_LOG=/a\nnot a pair\nlower=x\nFDT_JOB_LOG=/b=c\n")
    assert agent.read_kv(f) == {"FDT_JOB_LOG": "/b=c"}
    assert agent.read_kv(tmp_path / "missing") == {}


def test_sigv4_matches_aws_documentation_example():
    # "Example: GET Object", AWS Signature Version 4 for Amazon S3 (sig-v4-header-based-auth)
    h = agent.sigv4_headers(
        "GET", "examplebucket.s3.amazonaws.com", "/test.txt", "us-east-1", b"",
        "AKIAIOSFODNN7EXAMPLE", "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY", None,
        "20130524T000000Z", {"Range": "bytes=0-9"})
    assert h["authorization"].endswith(
        "SignedHeaders=host;range;x-amz-content-sha256;x-amz-date, "
        "Signature=f0e8bdb87c964420e857bd35b5d6ed310bd44f0170aba48dd91039c6036bdb41")


def test_sigv4_matches_botocore_put_with_session_token():
    botocore = pytest.importorskip("botocore")
    from botocore.auth import S3SigV4Auth
    from botocore.awsrequest import AWSRequest
    from botocore.credentials import Credentials

    body = b'{"v":1}'
    host = "bucket-x.s3.eu-north-1.amazonaws.com"
    path = "/filia-detect/status/run-1/i-0abc.json"
    mine = agent.sigv4_headers("PUT", host, path, "eu-north-1", body, "AKIDEXAMPLE",
                               "secretEXAMPLE", "tokenEXAMPLE", "20261218T120000Z",
                               {"content-type": "application/json"})
    req = AWSRequest("PUT", f"https://{host}{path}", data=body,
                     headers={"Content-Type": "application/json"})
    auth = S3SigV4Auth(Credentials("AKIDEXAMPLE", "secretEXAMPLE", "tokenEXAMPLE"),
                       "s3", "eu-north-1")
    fixed = datetime.datetime(2026, 12, 18, 12, 0, 0)
    with mock.patch("botocore.auth.get_current_datetime", return_value=fixed):
        auth.add_auth(req)
    assert botocore.__version__
    assert mine["authorization"] == req.headers["Authorization"]


# ------------------------------------------------------------------ shell side (no AWS calls)
@pytest.fixture
def sh_env(tmp_path):
    stub = tmp_path / "bin"
    stub.mkdir()
    (stub / "aws").write_text("#!/bin/sh\necho 'aws stub called' >&2\nexit 99\n")
    (stub / "aws").chmod(0o755)
    home = tmp_path / "home"
    home.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("FDT_", "AWS_"))}
    env.update(PATH=f"{stub}:{env['PATH']}", HOME=str(home), FDT_DRY_RUN="1",
               FDT_CONFIG=str(AWS / "config.env.example"))
    return env


def bash(script: str, env: dict) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", "-c", script], env=env, cwd=REPO, capture_output=True,
                          text=True, timeout=60)


@pytest.mark.parametrize("role", ["prep", "train"])
def test_user_data_fits_and_embeds_agent(role, sh_env, tmp_path):
    pub = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITestKeyOnly fdt-operator"
    r = bash(f"""source aws/common.sh
        export FDT_BUCKET=b FDT_PREFIX=p FDT_RUN_ID=r1 FDT_ROLE={role} FDT_MAX_HOURS=8
        export FDT_SSH_PUBKEY='{pub}'
        make_user_data aws/bootstrap-{role}.sh FDT_BUCKET FDT_PREFIX FDT_RUN_ID FDT_ROLE \
          FDT_MAX_HOURS FDT_SSH_PUBKEY""", sh_env)
    assert r.returncode == 0, r.stderr
    ud = Path(r.stdout.strip()).read_text()
    assert len(ud.encode()) < 14500  # EC2 limit 16 KB; leave room for real values
    assert ud.startswith("#!/bin/bash\n") and ud.count("#!/bin/bash") == 1
    m = re.search(r"^FDT_AGENT_B64='([A-Za-z0-9+/=]+)'$", ud, re.M)
    assert m
    code = gzip.decompress(base64.b64decode(m.group(1))).decode()
    compile(code, "fdt_agent.py", "exec")
    assert "def sigv4_headers(" in code and "class Agent" in code
    # prelude functions are defined before the bootstrap calls them
    assert ud.index("fdt_access_setup() {") < ud.index("\nfdt_access_setup\n")
    assert "export FDT_SSH_PUBKEY=" in ud and "PRIVATE KEY" not in ud
    assert bash(f"bash -n {r.stdout.strip()}", sh_env).returncode == 0


def test_prelude_never_aborts_bootstrap(sh_env, tmp_path):
    """fdt_access_setup fails everywhere outside an instance, but must not trip the ERR trap."""
    r = bash(f"""set -Eeuo pipefail
        trap 'echo ERR-TRAP; exit 7' ERR
        systemd-run() {{ echo SYSTEMD-RUN-CALLED; return 1; }}
        FDT_AGENT_B64=x; FDT_SSH_PUBKEY=x
        source aws/instance-prelude.sh
        FDT_STATE={tmp_path}/no/such/dir/../../x; FDT_USER=no-such-user-fdt
        fdt_access_setup
        echo reached""", sh_env)
    assert "ERR-TRAP" not in r.stdout and "reached" in r.stdout, r.stdout + r.stderr


@pytest.mark.parametrize("cmd", [
    "aws/launch_prep.sh",
    "aws/launch_train.sh",
    "aws/status.sh",
    "aws/status.sh some-run",
    "aws/ssh.sh i-0123456789abcdef0 -- uname -a",
    "aws/logs.sh some-run --follow",
    "aws/control.sh some-run stop",
    "aws/control.sh some-run extend 2",
    "aws/control.sh i-0123456789abcdef0 pause-relaunch",
])
def test_dry_runs_call_no_aws(cmd, sh_env):
    r = bash(cmd, sh_env)
    assert r.returncode == 0, r.stderr
    assert "aws stub called" not in r.stderr
    assert "dry run" in r.stderr + r.stdout


def test_multi_profile_is_spot_only(sh_env):
    r = bash("FDT_PROFILE=multi aws/launch_train.sh", sh_env)
    assert r.returncode == 0, r.stderr
    assert "types: p5en.48xlarge; market spot; on-demand fallback 0; max 2 h" in r.stderr
    assert "extension cap 1 h" in r.stderr and "Spot only" in r.stderr
    for bad in ("FDT_ONDEMAND_FALLBACK=1", "FDT_TRAIN_MARKET=on-demand"):
        r = bash(f"{bad} FDT_PROFILE=multi aws/launch_train.sh", sh_env)
        assert r.returncode != 0 and "Spot only" in r.stderr, bad
    r = bash("FDT_TRAIN_INSTANCE_TYPES=p5en.48xlarge FDT_ONDEMAND_FALLBACK=0 "
             "FDT_TRAIN_MAX_HOURS=1 aws/launch_train.sh", sh_env)
    assert r.returncode == 0 and "US$67.73" in r.stderr, r.stderr


def test_control_dry_run_object(sh_env):
    r = bash("aws/control.sh run-1 extend 2.5", sh_env)
    obj = json.loads(r.stdout.strip().splitlines()[-1])
    assert obj["extend_max_hours"] == 2.5 and obj["action"] == "run"
    assert bash("aws/control.sh run-1 extend 99", sh_env).returncode != 0
    assert bash("aws/control.sh 'bad id' stop", sh_env).returncode != 0
    assert bash("aws/control.sh run-1 explode", sh_env).returncode != 0


def test_console_host_keys_parsing(sh_env, tmp_path):
    console = ("[   11.9] cloud-init[1129]: [bootstrap] phase boot\r\n"
               "[   11.9] cloud-init[1129]: -----BEGIN SSH HOST KEY KEYS-----\r\n"
               "[   11.9] cloud-init[1129]: ecdsa-sha2-nistp256 AAAAE2VjZHNh=\r\n"
               "[   11.9] cloud-init[1129]: ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIJBS\r\n"
               "[   11.9] cloud-init[1129]: -----END SSH HOST KEY KEYS-----\r\n"
               "ssh-ed25519 AAAAoutsideTheBlock\n")
    (tmp_path / "console.txt").write_text(console)
    stub = Path(sh_env["PATH"].split(":")[0]) / "aws"
    stub.write_text(f"#!/bin/sh\ncat {tmp_path / 'console.txt'}\n")
    r = bash("source aws/common.sh; console_host_keys i-0123456789abcdef0", sh_env)
    assert r.stdout.split("\n")[:2] == ["ecdsa-sha2-nistp256 AAAAE2VjZHNh=",
                                        "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIJBS"]
    assert "outside" not in r.stdout


def test_heartbeat_cpu_split_and_proc_states(tmp_path):
    split = agent.cpu_split([0] * 8, [60, 0, 30, 0, 0, 0, 0, 10])
    assert split == {"user": 60.0, "nice": 0.0, "system": 30.0, "idle": 0.0, "iowait": 0.0,
                     "irq": 0.0, "softirq": 0.0, "steal": 10.0}
    assert agent.cpu_split([5] * 8, [5] * 8) == {}
    for pid, st in (("1", "S"), ("22", "R"), ("23", "D"), ("24", "R")):
        (tmp_path / pid).mkdir()
        (tmp_path / pid / "stat").write_text(f"{pid} (python3 -m x) {st} 1 2 3\n")
    (tmp_path / "self").mkdir()
    assert agent.proc_states(tmp_path) == {"S": 1, "R": 2, "D": 1}
    assert "cpu_pct" in (agent.system() | agent.system())  # second sample has a delta
