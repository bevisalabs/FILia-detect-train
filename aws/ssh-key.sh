#!/usr/bin/env bash
# Create the operator's SSH key for the fdt instances once (idempotent). The private key stays
# on this machine; only the public key goes into each instance's user data (aws/common.sh).
#
#   aws/ssh-key.sh                 # ~/.ssh/fdt_ed25519 (no passphrase: scripts use it unattended)
#   aws/ssh-key.sh --passphrase    # ask for a passphrase (then load it into ssh-agent yourself)
#   FDT_SSH_KEY=/path/key aws/ssh-key.sh
set -Eeuo pipefail
# shellcheck source=aws/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

if [[ -f "$FDT_SSH_KEY" ]]; then
  log "key exists: $FDT_SSH_KEY"
else
  mkdir -p "$(dirname "$FDT_SSH_KEY")" && chmod 700 "$(dirname "$FDT_SSH_KEY")"
  if [[ "${1:-}" == --passphrase ]]; then
    ssh-keygen -q -t ed25519 -C "fdt-operator" -f "$FDT_SSH_KEY"
  else
    ssh-keygen -q -t ed25519 -C "fdt-operator" -N "" -f "$FDT_SSH_KEY"
  fi
  log "created $FDT_SSH_KEY (never commit it, never upload it)"
fi
[[ -f "${FDT_SSH_KEY}.pub" ]] || ssh-keygen -y -f "$FDT_SSH_KEY" > "${FDT_SSH_KEY}.pub"
log "public key (goes into new instances' user data):"
cat "${FDT_SSH_KEY}.pub"
log "instances launched before this key existed do not have it"
