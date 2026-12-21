#!/usr/bin/env bash
# What are the fdt instances doing? One block per instance: state, type, market, AZ, uptime,
# cost so far, SSH reachability, CloudWatch CPU/network, the heartbeat written by fdt-agent
# (phase, step, epoch, deadline, disk, GPU, last log lines) and the run's control object.
# Falls back to the serial console when there is no heartbeat yet.
#
#   aws/status.sh                  # all live fdt instances
#   aws/status.sh RUN_ID           # the instances of one run (also ones that ended in the last hour)
#   aws/status.sh i-0123456789abcdef0
#
# Read-only. FDT_DRY_RUN=1 prints what would be queried and calls no AWS API.
set -Eeuo pipefail
# shellcheck source=aws/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
load_config

target="${1:-}"
[[ -z "$target" ]] || check_target "$target"
if [[ "${FDT_DRY_RUN:-0}" == 1 ]]; then
  log "dry run: would describe ${target:-all live fdt} instances, read status/ and control/ under ${S3_BASE}/, spot prices, CloudWatch CPU/network"
  exit 0
fi

states="$FDT_LIVE_STATES"
[[ -n "$target" ]] && states="$FDT_LIVE_STATES,terminated,stopped"
rows="$(fdt_instances "$target" "$states")"
if [[ -z "$rows" ]]; then
  log "no fdt instances${target:+ for ${target}}"
  if [[ -n "$target" && ! "$target" =~ ^i- ]] && ctl="$(control_get "$target")" && [[ -n "$ctl" ]]; then
    log "control/${target}.json: $ctl"
  fi
  exit 0
fi
if grep -qP '^[^\t]*\t[^\t]*\t[^\t]*\trunning\t' <<< "$rows"; then check_ssh_rule || true; fi

od_prices="$(for t in "${!FDT_OD_PRICE[@]}"; do printf '%s=%s ' "$t" "${FDT_OD_PRICE[$t]}"; done)"
now="$(date -u +%FT%TZ)"
since="$(date -u -d '-20 min' +%FT%TZ)"

while IFS=$'\t' read -r id run role state type lifecycle az launched ip sgs; do
  [[ -n "$id" ]] || continue
  [[ "$ip" == None ]] && ip=""
  market=on-demand; [[ "$lifecycle" == spot ]] && market=spot
  prices=""
  if [[ "$market" == spot ]]; then
    prices="$(aws ec2 describe-spot-price-history --instance-types "$type" --availability-zone "$az" \
      --product-descriptions Linux/UNIX --start-time "$launched" --end-time "$now" \
      --query 'SpotPriceHistory[].[Timestamp,SpotPrice]' --output text 2>/dev/null || true)"
  fi
  ssh_state="-"
  if [[ "$state" == running && -n "$ip" ]]; then
    if port22_open "$ip"; then ssh_state="port 22 open ($ip): aws/ssh.sh $id"
    else ssh_state="port 22 not reachable ($ip; security groups $sgs)"; fi
  fi
  cw=""
  if [[ "$state" == running ]]; then
    for m in CPUUtilization:Average NetworkIn:Sum NetworkOut:Sum; do
      cw+="${m%%:*}=$(aws cloudwatch get-metric-statistics --namespace AWS/EC2 --metric-name "${m%%:*}" \
        --dimensions "Name=InstanceId,Value=$id" --start-time "$since" --end-time "$now" --period 300 \
        --statistics "${m##*:}" --query "sort_by(Datapoints,&Timestamp)[-1].${m##*:}" --output text 2>/dev/null || echo None) "
    done
  fi
  hb="$(aws s3 cp --only-show-errors "${S3_BASE}/status/${run}/${id}.json" - 2>/dev/null || true)"
  ctl="$(control_get "$run")"
  console=""
  if [[ -z "$hb" ]]; then
    console="$( { aws ec2 get-console-output --instance-id "$id" --latest --query Output --output text 2>/dev/null \
      || aws ec2 get-console-output --instance-id "$id" --query Output --output text 2>/dev/null || true; } \
      | tr -d '\r' | grep -E 'bootstrap|run_prep|run_train|fdt-agent|cloud-init' | tail -n 8)"
  fi
  ID="$id" RUN="$run" ROLE="$role" STATE="$state" TYPE="$type" MARKET="$market" AZ="$az" \
  LAUNCHED="$launched" PRICES="$prices" OD_PRICES="$od_prices" SSH_STATE="$ssh_state" CW="$cw" \
  HB="$hb" CTL="$ctl" CONSOLE="$console" python3 -I - <<'PY'
import json, os
from datetime import UTC, datetime

def ts(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00")) if s else None

E = os.environ
now = datetime.now(UTC)
launched = ts(E["LAUNCHED"])
try:
    hb = json.loads(E["HB"]) if E["HB"] else None
except ValueError:
    hb = None
end = now if E["STATE"] in ("running", "pending", "stopping", "shutting-down") else (
    ts(hb["time"]) if hb and hb.get("time") else None)
hours = (end - launched).total_seconds() / 3600 if end and launched else None

# cost: time-weighted Spot price history, or the on-demand table in aws/common.sh
cost, rate = None, None
if hours is not None and E["MARKET"] == "spot":
    pts = sorted((ts(t), float(p)) for t, p in
                 (ln.split("\t") for ln in E["PRICES"].splitlines() if "\t" in ln))
    if pts:
        total = 0.0
        for i, (t, p) in enumerate(pts):
            nxt = pts[i + 1][0] if i + 1 < len(pts) else end
            a, b = max(t, launched) if i else launched, min(nxt, end)
            if b > a:
                total += p * (b - a).total_seconds() / 3600
        cost, rate = total, pts[-1][1]
elif hours is not None:
    od = dict(kv.split("=") for kv in E["OD_PRICES"].split())
    if E["TYPE"] in od:
        rate = float(od[E["TYPE"]]); cost = rate * hours

def hm(h):
    return "-" if h is None else f"{int(h)}:{int(h * 60) % 60:02d} h"

c = "n/a" if cost is None else f"~US${cost:.2f} (now {rate:.4f}/h)"
print(f"\n{E['ID']}  run {E['RUN']}  role {E['ROLE']}  {E['STATE']}  {E['TYPE']} {E['MARKET']} "
      f"{E['AZ']}  up {hm(hours)}  cost {c}")
print(f"  ssh        {E['SSH_STATE']}")
if E["CW"]:
    cw = dict(kv.split("=", 1) for kv in E["CW"].split())
    f = lambda k, d=1: "-" if cw.get(k) in (None, "None") else float(cw[k]) / d  # noqa: E731
    cpu, rx, tx = f("CPUUtilization"), f("NetworkIn", 1e6), f("NetworkOut", 1e6)
    fmt = lambda v, u: "-" if v == "-" else f"{v:.1f}{u}"  # noqa: E731
    print(f"  cloudwatch CPU {fmt(cpu, '%')} (5-min avg), net in {fmt(rx, ' MB')} / out "
          f"{fmt(tx, ' MB')} per 5 min (basic monitoring lags ~5-10 min)")
if hb:
    age = (now - ts(hb["time"])).total_seconds()
    flag = "" if age < 180 or hb.get("final") else "  <-- STALE (agent or instance not reporting)"
    print(f"  heartbeat  {int(age)} s old{' (FINAL)' if hb.get('final') else ''}{flag}: "
          f"phase {hb.get('phase')}, step {hb.get('step', '-')}"
          + (f", exit code {hb['exit_code']}" if hb.get("exit_code") not in (None, "") else ""))
    print(f"  deadline   {hb.get('deadline') or '-'} (original {hb.get('base_deadline')}, "
          f"extension {hb.get('extend_max_hours', 0):g}/{hb.get('extend_cap_hours', 0):g} h)"
          + ("  STOP REQUESTED" if hb.get("stop_requested") else ""))
    disk = ", ".join(f"{d['mount']} {d['used_pct']}% ({d['avail_gb']} GB free)"
                     for d in hb.get("disk", []))
    print(f"  system     load {hb.get('load')} on {hb.get('cpus')} CPUs, mem "
          f"{hb.get('mem_used_pct', '-')}%, disk {disk}")
    cp, pr = hb.get("cpu_pct") or {}, hb.get("procs") or {}
    if cp or pr:
        print("  cpu        " + ", ".join(f"{k} {cp[k]:g}%" for k in ("user", "system", "iowait",
              "steal", "idle") if k in cp) + f"; procs R {pr.get('R', 0)}, D {pr.get('D', 0)}")
    gpus = hb.get("gpu") or []
    if hb.get("world_size") or len(gpus) > 1:
        sm = hb.get("gpu_summary") or {}
        name = hb.get("gpu_name")
        name = name if isinstance(name, str) else "mixed"
        print(f"  gpus       {len(gpus)} x {name or '?'}, world size {hb.get('world_size') or '-'}: "
              f"util avg {sm.get('util_avg', 0):.0f}% (min {sm.get('util_min', 0):.0f}%), mem "
              f"{sm.get('mem_used_mb', 0) / 1024:.0f}/{sm.get('mem_total_mb', 0) / 1024:.0f} GB, "
              f"{sm.get('power_w', 0):.0f} W")
    for g in gpus:
        idx = g.get("index")
        print(f"  gpu{'' if idx is None else idx:<7} {g.get('util_pct'):.0f}% util, "
              f"{g.get('mem_used_mb'):.0f}/{g.get('mem_total_mb'):.0f} MB, {g.get('temp_c'):.0f} C"
              + (f", {g['power_w']:.0f} W" if g.get("power_w") else ""))
    if hb.get("train"):
        print(f"  train      {hb['train']}")
    if hb.get("val"):
        print(f"  val        {hb['val']}")
    for ln in hb.get("log_tail") or []:
        print(f"   | {ln}")
else:
    print("  heartbeat  none yet (agent starts ~1 min after boot); serial console:")
    for ln in E["CONSOLE"].splitlines():
        print(f"   | {ln[:200]}")
try:
    ctl = json.loads(E["CTL"]) if E["CTL"] else None
except ValueError:
    ctl = None
if ctl:
    print(f"  control    action {ctl.get('action')}, extend {ctl.get('extend_max_hours', 0)} h, "
          f"pause_relaunch {ctl.get('pause_relaunch')} (updated {ctl.get('updated')} by "
          f"{ctl.get('by')})")
PY
done <<< "$rows"
