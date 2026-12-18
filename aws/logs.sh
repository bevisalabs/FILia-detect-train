#!/usr/bin/env bash
# Show what an fdt instance is doing: tails of the bootstrap, job (prep/train) and agent logs,
# the last training records, nvidia-smi, df, load. Uses SSH (aws/ssh.sh); if port 22 is not
# reachable it falls back to the heartbeat in S3 and the serial console.
#
#   aws/logs.sh TARGET                 # snapshot (40 lines per log)
#   aws/logs.sh TARGET --lines 200
#   aws/logs.sh TARGET --follow        # tail -F of the job log (Ctrl-C to stop)
#
# TARGET = instance id or run id. FDT_DRY_RUN=1 prints what would run and calls no AWS API.
set -Eeuo pipefail
# shellcheck source=aws/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
load_config

[[ $# -ge 1 ]] || { sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
target="$1"; shift
follow=0 lines=40
while [[ $# -gt 0 ]]; do
  case "$1" in
    --follow|-f) follow=1 ;;
    --lines|-n) lines="${2:?}"; shift ;;
    *) die "unknown option $1" ;;
  esac
  shift
done
[[ "$lines" =~ ^[0-9]+$ ]] || die "--lines needs a number"
check_target "$target"
if [[ "${FDT_DRY_RUN:-0}" == 1 ]]; then
  log "dry run: would ssh to '$target' and show the last $lines lines of the bootstrap/job/agent logs$( ((follow)) && echo ', then follow the job log')"
  exit 0
fi
resolve_one "$target"

# Runs on the instance (bash, as ubuntu). Paths come from /var/lib/fdt/job.env (written by the job).
# shellcheck disable=SC2016
remote='
n=$1; follow=$2
job=$(grep -s "^FDT_JOB_LOG=" /var/lib/fdt/job.env | tail -n1 | cut -d= -f2-)
tl=$(grep -s "^FDT_TRAIN_LOG=" /var/lib/fdt/job.env | tail -n1 | cut -d= -f2-)
if [ "$follow" = 1 ]; then exec tail -n "$n" -F "${job:-/var/log/fdt-bootstrap.log}"; fi
sec() { printf "\n===== %s =====\n" "$1"; }
sec "uptime / phase"; uptime; echo "phase: $(cat /var/lib/fdt/phase 2>/dev/null)"
[ -f /var/lib/fdt/stop-requested ] && echo "STOP REQUESTED"
systemctl --no-pager -n 0 status fdt-agent 2>/dev/null | sed -n 1,3p
sec "/var/log/fdt-bootstrap.log"; sudo tail -n "$n" /var/log/fdt-bootstrap.log
if [ -n "$job" ]; then sec "$job"; tail -n "$n" "$job"; fi
if [ -n "$tl" ] && [ -f "$tl" ]; then sec "$tl (last 5)"; tail -n 5 "$tl"; fi
sec "/var/log/fdt-agent.log"; sudo tail -n 10 /var/log/fdt-agent.log
if command -v nvidia-smi >/dev/null; then sec nvidia-smi; nvidia-smi; fi
sec "df -h"; df -h -x tmpfs -x devtmpfs -x squashfs -x overlay
sec "top (5)"; top -b -n1 -o %CPU | sed -n "7,12p"
'
if port22_open "$INST_IP" && [[ -f "$FDT_SSH_KEY" ]]; then
  ssh_cmd
  ((follow)) && log "following the job log of $INST_ID (Ctrl-C to stop)"
  exec "${SSH_CMD[@]}" -- bash -c "$(printf '%q' "$remote")" logs "$lines" "$follow"
fi

log "SSH to $INST_ID not possible (port 22 closed or no key); showing heartbeat and serial console"
check_ssh_rule || true
((follow)) && log "--follow needs SSH; showing a snapshot instead"
aws s3 cp --only-show-errors "${S3_BASE}/status/${INST_RUN}/${INST_ID}.json" - 2>/dev/null \
  | python3 -I -c '
import json, sys
try:
    hb = json.load(sys.stdin)
except ValueError:
    sys.exit("no heartbeat yet")
t, ph, st = hb.get("time"), hb.get("phase"), hb.get("step", "-")
print(f"heartbeat {t}: phase {ph}, step {st}")
for ln in hb.get("log_tail") or []:
    print("  " + ln)' || true
printf '\n===== serial console (last %s lines) =====\n' "$lines"
{ aws ec2 get-console-output --instance-id "$INST_ID" --latest --query Output --output text 2>/dev/null \
  || aws ec2 get-console-output --instance-id "$INST_ID" --query Output --output text; } | tr -d '\r' | tail -n "$lines"
