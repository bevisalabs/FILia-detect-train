#!/usr/bin/env bash
# SSH into a running fdt instance (user ubuntu, passwordless sudo), or run one command there.
#
#   aws/ssh.sh TARGET                      # interactive shell
#   aws/ssh.sh TARGET -- COMMAND...        # one command; exit code is the remote one
#   aws/ssh.sh TARGET -- sudo journalctl -u fdt-agent -n 50
#
# TARGET = instance id or run id (tag fdt-run; must match one running instance).
# Needs: the key from aws/ssh-key.sh (present before launch), FDT_SECURITY_GROUP_ID allowing
# port 22 from this machine. Host keys are pinned per instance from the serial console
# (~/.cache/fdt/known_hosts/<instance-id>); an unknown or changed key is refused.
# FDT_DRY_RUN=1 prints what would run and calls no AWS API.
set -Eeuo pipefail
# shellcheck source=aws/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
load_config

[[ $# -ge 1 ]] || { sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
target="$1"; shift
[[ "${1:-}" == -- ]] && shift
check_target "$target"
if [[ "${FDT_DRY_RUN:-0}" == 1 ]]; then
  log "dry run: would resolve '$target', pin its host keys and run: ssh -i $FDT_SSH_KEY ubuntu@<ip> ${*:-(interactive shell)}"
  exit 0
fi
resolve_one "$target"
if ! port22_open "$INST_IP"; then
  check_ssh_rule || true
  die "port 22 on $INST_ID ($INST_IP) is not reachable; use aws/status.sh $target (heartbeat) and aws/control.sh instead"
fi
ssh_cmd
if [[ $# -eq 0 ]]; then
  log "connecting to $INST_ID ($INST_RUN, $INST_ROLE, $INST_IP)"
  exec "${SSH_CMD[@]}"
fi
exec "${SSH_CMD[@]}" -- "$@"
