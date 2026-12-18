#!/bin/bash
# Shared part of the EC2 user data, placed by aws/common.sh make_user_data between the
# `export FDT_...` header and bootstrap-prep.sh / bootstrap-train.sh. Defines functions only.
# FDT_AGENT_B64 (gzip+base64 of aws/fdt_agent.py) is set by make_user_data just above.
# shellcheck disable=SC2154  # FDT_* come from the user-data header

FDT_STATE=/var/lib/fdt
FDT_USER=ubuntu   # Canonical Ubuntu and the Ubuntu Deep Learning AMIs both use "ubuntu"

# Record the bootstrap phase for the heartbeat (boot, setup, deps, prep, train).
fdt_phase() {
  echo "$1" > "$FDT_STATE/phase" 2>/dev/null || true
  echo "[bootstrap] $(date -u +%H:%M:%S) phase $1"
}

# State dir shared by the bootstrap (root), the job (ubuntu) and fdt-agent (root).
fdt_state_init() {
  install -d -m 0755 -o "$FDT_USER" -g "$FDT_USER" "$FDT_STATE"
  : > "$FDT_STATE/job.env"
  chown "$FDT_USER:$FDT_USER" "$FDT_STATE/job.env"
  fdt_phase boot
}

# Operator's SSH public key (from ~/.ssh/fdt_ed25519.pub, see aws/ssh-key.sh). The private key
# never leaves the operator's machine. Inbound port 22 is opened only by FDT_SECURITY_GROUP_ID.
fdt_ssh_authorize() {
  [[ -n "${FDT_SSH_PUBKEY:-}" ]] || { echo "[bootstrap] no FDT_SSH_PUBKEY: no SSH access"; return 0; }
  local home dir
  home="$(getent passwd "$FDT_USER" | cut -d: -f6)"
  [[ -n "$home" ]] || { echo "[bootstrap] WARNING: user $FDT_USER missing, no SSH key installed"; return 0; }
  dir="$home/.ssh"
  install -d -m 0700 -o "$FDT_USER" -g "$FDT_USER" "$dir"
  touch "$dir/authorized_keys"
  grep -qxF "$FDT_SSH_PUBKEY" "$dir/authorized_keys" || printf '%s\n' "$FDT_SSH_PUBKEY" >> "$dir/authorized_keys"
  chown "$FDT_USER:$FDT_USER" "$dir/authorized_keys"
  chmod 0600 "$dir/authorized_keys"
  echo "[bootstrap] operator SSH key installed for $FDT_USER (${FDT_SSH_PUBKEY:0:20}...)"
}

# Print the SSH host keys to the serial console (this output goes there via cloud-init) in
# cloud-init's own format. cloud-init prints them only after the user-data script has finished,
# i.e. after the whole job; aws/ssh.sh reads them with ec2 get-console-output to pin them.
fdt_publish_host_keys() {
  local f
  echo "-----BEGIN SSH HOST KEY KEYS-----"
  for f in /etc/ssh/ssh_host_*_key.pub; do [[ -f "$f" ]] && cut -d' ' -f1-2 "$f"; done
  echo "-----END SSH HOST KEY KEYS-----"
}

# Heartbeat + control agent as a systemd unit: survives the bootstrap, restarts on failure,
# is stopped (and writes its final heartbeat) before the network goes down at power-off.
fdt_agent_start() {
  local v envs=()
  mkdir -p /usr/local/lib/fdt || return 1
  base64 -d <<< "$FDT_AGENT_B64" | gunzip > /usr/local/lib/fdt/fdt_agent.py || return 1
  for v in FDT_BUCKET FDT_PREFIX FDT_RUN_ID FDT_ROLE FDT_MAX_HOURS FDT_EXTEND_CAP_HOURS \
           FDT_STOP_GRACE_MIN FDT_AGENT_INTERVAL AWS_REGION AWS_DEFAULT_REGION; do
    envs+=(-E "$v=${!v-}")
  done
  systemd-run --unit fdt-agent --description "fdt heartbeat and control" \
    -p Restart=always -p RestartSec=15 -p TimeoutStopSec=90 \
    -p After=network-online.target -p Wants=network-online.target \
    -E PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/snap/bin "${envs[@]}" \
    /usr/bin/python3 -I /usr/local/lib/fdt/fdt_agent.py run \
    && echo "[bootstrap] fdt-agent started (heartbeat: s3://${FDT_BUCKET}/${FDT_PREFIX}/status/${FDT_RUN_ID}/)"
}

fdt_access_setup() {
  fdt_state_init || echo "[bootstrap] WARNING: state dir setup failed"
  fdt_ssh_authorize || echo "[bootstrap] WARNING: SSH key setup failed"
  fdt_publish_host_keys || echo "[bootstrap] WARNING: could not print the SSH host keys"
  fdt_agent_start || echo "[bootstrap] WARNING: fdt-agent did not start (no heartbeat/control)"
}
