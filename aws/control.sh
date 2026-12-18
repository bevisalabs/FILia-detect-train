#!/usr/bin/env bash
# Change a running job without logging in: writes s3://$FDT_BUCKET/$FDT_PREFIX/control/<run-id>.json,
# which fdt-agent on every instance of the run reads once a minute (aws/fdt_agent.py).
#
#   aws/control.sh TARGET show              # current control object
#   aws/control.sh TARGET stop              # graceful: checkpoint (train) / end before the next
#                                           # step (prep), upload logs, power off; no relaunch
#   aws/control.sh TARGET extend HOURS      # power off HOURS later than the original deadline
#                                           # (absolute, 0..FDT_EXTEND_CAP_HOURS; 0 = original)
#   aws/control.sh TARGET pause-relaunch    # the launcher's watcher does not relaunch after a
#   aws/control.sh TARGET resume-relaunch   #   Spot interruption until resumed
#   aws/control.sh TARGET run               # withdraw a stop that has not taken effect yet
#
# TARGET = run id (tag fdt-run) or instance id. The instance acts within about a minute; check
# with aws/status.sh TARGET. FDT_DRY_RUN=1 prints the new object and writes nothing.
set -Eeuo pipefail
# shellcheck source=aws/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
load_config

[[ $# -ge 2 ]] || { sed -n '2,17p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
target="$1" cmd="$2" hours="${3:-}"
check_target "$target"
cap="${FDT_EXTEND_CAP_HOURS:-6}"
case "$cmd" in
  show|stop|run|pause-relaunch|resume-relaunch) ;;
  extend)
    [[ "$hours" =~ ^[0-9]+([.][0-9]+)?$ ]] || die "extend needs HOURS (a number)"
    awk -v h="$hours" -v c="$cap" 'BEGIN{exit !(h>c)}' && die "extend ${hours} h exceeds the cap FDT_EXTEND_CAP_HOURS=${cap}"
    ;;
  *) die "unknown command '$cmd' (show|stop|extend HOURS|pause-relaunch|resume-relaunch|run)" ;;
esac

if [[ "$target" =~ ^i- ]]; then
  if [[ "${FDT_DRY_RUN:-0}" == 1 ]]; then run="<run of $target>"
  else
    run="$(fdt_instances "$target" | cut -f2)"
    [[ -n "$run" && "$run" != None ]] || die "$target is not an fdt instance"
  fi
else
  run="$target"
fi

if [[ "${FDT_DRY_RUN:-0}" == 1 ]]; then cur=""; else cur="$(control_get "$run")"; fi
if [[ "$cmd" == show ]]; then
  [[ -n "$cur" ]] || die "no control object for run $run ($(control_uri "$run"))"
  printf '%s\n' "$cur"; exit 0
fi
new="$(python3 -I -c '
import json, sys, time
cur, cmd, hours = sys.argv[1], sys.argv[2], sys.argv[3]
try:
    d = json.loads(cur or "{}")
except ValueError:
    d = {}
if not isinstance(d, dict):
    d = {}
d.setdefault("v", 1); d.setdefault("action", "run")
d.setdefault("extend_max_hours", 0); d.setdefault("pause_relaunch", False)
if cmd == "stop": d["action"] = "stop"
elif cmd == "run": d["action"] = "run"
elif cmd == "extend": d["extend_max_hours"] = float(hours)
elif cmd == "pause-relaunch": d["pause_relaunch"] = True
elif cmd == "resume-relaunch": d["pause_relaunch"] = False
d["updated"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()); d["by"] = "control.sh " + cmd
print(json.dumps(d))' "$cur" "$cmd" "$hours")"

if [[ "${FDT_DRY_RUN:-0}" == 1 ]]; then
  log "dry run: would write $(control_uri "$run"):"; printf '%s\n' "$new"; exit 0
fi
control_put "$run" "$new"
log "run $run: $cmd${hours:+ $hours} written to $(control_uri "$run")"
case "$cmd" in
  stop) log "instances act within ~1 min; train checkpoints first (aws/status.sh $run shows stop_requested, then final)" ;;
  run)  log "a stop already being carried out (stop_requested in the heartbeat) cannot be withdrawn" ;;
  extend) log "new deadline shows in the heartbeat within ~1 min (aws/status.sh $run); the instance clamps to the cap it was launched with" ;;
esac
