#!/usr/bin/env bash
# Shared helpers for the aws/*.sh scripts. Source it; don't run it.
# shellcheck disable=SC2034  # variables are used by the scripts that source this file

AWS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$AWS_DIR/.." && pwd)"

log() { printf '[%(%H:%M:%S)T] %s\n' -1 "$*" >&2; }
die() { log "ERROR: $*"; exit 1; }

# Names of variables the caller set in the environment (before load_config); see apply_train_profile.
declare -A FDT_FROM_ENV=()
for _v in FDT_TRAIN_INSTANCE_TYPES FDT_TRAIN_MAX_HOURS FDT_ONDEMAND_FALLBACK; do
  [[ -n "${!_v+x}" ]] && FDT_FROM_ENV[$_v]=1
done
unset _v

load_config() {
  local cfg="${FDT_CONFIG:-$AWS_DIR/config.env}"
  if [[ "${FDT_DRY_RUN:-0}" == 1 && ! -f "$cfg" && -z "${FDT_CONFIG:-}" ]]; then
    cfg="$AWS_DIR/config.env.example"   # a dry run works in a fresh checkout
  fi
  [[ -f "$cfg" ]] || die "missing $cfg (copy aws/config.env.example)"
  # env vars set by the caller win over the file
  local line key
  while IFS= read -r line || [[ -n "$line" ]]; do
    line="${line%%#*}"
    [[ "$line" =~ ^[[:space:]]*([A-Z_][A-Z0-9_]*)= ]] || continue
    key="${BASH_REMATCH[1]}"
    if [[ -z "${!key+x}" ]]; then
      eval "export $line"
    fi
  done < "$cfg"
  : "${AWS_REGION:?}" "${FDT_BUCKET:?}" "${FDT_PREFIX:?}"
  if [[ "${FDT_DRY_RUN:-0}" == 1 ]]; then S3_BASE="s3://${FDT_BUCKET}/${FDT_PREFIX}"; return 0; fi
  [[ "$FDT_BUCKET" != change-me* ]] || die "set FDT_BUCKET in $cfg"
  export AWS_REGION AWS_DEFAULT_REGION="$AWS_REGION"
  S3_BASE="s3://${FDT_BUCKET}/${FDT_PREFIX}"
  command -v aws >/dev/null || die "AWS CLI v2 not found"
}

s3_exists() { aws s3 ls "$1" >/dev/null 2>&1; }

# Package the committed code (not the working tree, not data) and upload it once per commit.
upload_code() {
  local sha key tgz
  sha="$(git -C "$REPO_DIR" rev-parse --short=12 HEAD)"
  if [[ -n "$(git -C "$REPO_DIR" status --porcelain --untracked-files=no)" ]]; then
    log "WARNING: uncommitted changes are NOT shipped; the instance runs commit $sha"
  fi
  key="${S3_BASE}/code/${sha}.tar.gz"
  if ! s3_exists "$key"; then
    tgz="$(mktemp --suffix=.tar.gz)"
    git -C "$REPO_DIR" archive --format=tar.gz -o "$tgz" HEAD
    aws s3 cp --only-show-errors "$tgz" "$key"
    rm -f "$tgz"
  fi
  CODE_URI="$key"
}

resolve_ami() {  # $1 = SSM parameter name
  aws ssm get-parameter --name "$1" --query Parameter.Value --output text
}

# Write user-data: an env header (values shell-quoted) followed by a static bootstrap script.
make_user_data() {  # $1 = bootstrap file, rest = VAR names to export
  local boot="$1"; shift
  local out v
  out="$(mktemp)"
  {
    echo "#!/bin/bash"
    for v in "$@"; do printf 'export %s=%q\n' "$v" "${!v-}"; done
    tail -n +2 "$boot"
  } > "$out"
  (( $(wc -c < "$out") < 16000 )) || die "user-data too large"
  echo "$out"
}

# Try each instance type x subnet until one launches. Prints the instance id.
# Args: role market ami root_gb user_data_file types...
launch_one() {
  local role="$1" market="$2" ami="$3" root_gb="$4" ud="$5"; shift 5
  local types=("$@") subnets=() t s out root_dev
  read -r -a subnets <<< "${FDT_SUBNET_IDS:-}"
  [[ ${#subnets[@]} -gt 0 ]] || subnets=("")
  root_dev="$(aws ec2 describe-images --image-ids "$ami" --query 'Images[0].RootDeviceName' --output text)"
  local common=(
    --image-id "$ami" --count 1
    --iam-instance-profile "Name=${FDT_ROLE_NAME}"
    --user-data "file://${ud}"
    --instance-initiated-shutdown-behavior terminate
    --metadata-options "HttpTokens=required,HttpEndpoint=enabled,HttpPutResponseHopLimit=2"
    --block-device-mappings "DeviceName=${root_dev},Ebs={VolumeSize=${root_gb},VolumeType=gp3,DeleteOnTermination=true}"
    --tag-specifications
    "ResourceType=instance,Tags=[{Key=Name,Value=fdt-${role}-${FDT_RUN_ID}},{Key=fdt-role,Value=${role}},{Key=fdt-run,Value=${FDT_RUN_ID}}]"
    "ResourceType=volume,Tags=[{Key=fdt-role,Value=${role}},{Key=fdt-run,Value=${FDT_RUN_ID}}]"
    --query 'Instances[0].InstanceId' --output text
  )
  [[ -n "${FDT_SECURITY_GROUP_ID:-}" ]] && common+=(--security-group-ids "$FDT_SECURITY_GROUP_ID")
  [[ -n "${FDT_KEY_NAME:-}" ]] && common+=(--key-name "$FDT_KEY_NAME")
  if [[ "$market" == spot ]]; then
    common+=(--instance-market-options
      'MarketType=spot,SpotOptions={SpotInstanceType=one-time,InstanceInterruptionBehavior=terminate}')
  fi
  for t in "${types[@]}"; do
    for s in "${subnets[@]}"; do
      local extra=()
      [[ -n "$s" ]] && extra=(--subnet-id "$s")
      if out="$(aws ec2 run-instances --instance-type "$t" "${extra[@]}" "${common[@]}" 2>&1)"; then
        log "launched $out ($t, $market${s:+, $s})"
        echo "$out"
        return 0
      fi
      log "no luck with $t/$market${s:+/$s}: $(tail -n1 <<< "$out")"
    done
  done
  return 1
}

# Launch, then (FDT_WATCH=1) wait; relaunch after Spot interruptions until done_uri exists.
# Args: role ami_ssm root_gb max_hours bootstrap done_uri types_string market env_vars...
launch_and_watch() {
  local role="$1" ami_ssm="$2" root_gb="$3" max_hours="$4" boot="$5" done_uri="$6"
  local types_s="$7" market="$8"; shift 8
  local env_vars=("$@") types ami ud id attempt=0 spot_tries=0 state reason
  read -r -a types <<< "$types_s"
  ami="$(resolve_ami "$ami_ssm")" || die "cannot resolve AMI from $ami_ssm"
  log "AMI $ami ($ami_ssm)"
  FDT_MAX_HOURS="$max_hours"
  ud="$(make_user_data "$boot" "${env_vars[@]}" FDT_MAX_HOURS)"
  while :; do
    if s3_exists "$done_uri"; then log "done marker present: $done_uri"; return 0; fi
    (( attempt <= ${FDT_MAX_RELAUNCHES:-6} )) || die "too many relaunches"
    local m="$market"
    if [[ "$m" == spot && "${FDT_ONDEMAND_FALLBACK:-0}" == 1 ]] \
       && (( spot_tries >= ${FDT_SPOT_ATTEMPTS:-4} )); then
      log "falling back to on-demand after $spot_tries Spot attempts"
      m=on-demand
    fi
    [[ "$m" == spot ]] && spot_tries=$((spot_tries + 1))
    if ! id="$(launch_one "$role" "$m" "$ami" "$root_gb" "$ud" "${types[@]}")"; then
      if [[ "$m" == spot && "${FDT_ONDEMAND_FALLBACK:-0}" == 1 ]]; then
        spot_tries=${FDT_SPOT_ATTEMPTS:-4}; continue
      fi
      log "no capacity; retrying in 5 min"; sleep 300; attempt=$((attempt + 1)); continue
    fi
    attempt=$((attempt + 1))
    LAUNCHED_ID="$id"
    if [[ "${FDT_WATCH:-1}" != 1 ]]; then
      log "not watching (FDT_WATCH=0). Instance $id; it powers off by itself when done or after ${max_hours} h."
      return 0
    fi
    log "watching $id (Ctrl-C detaches; the instance keeps running and stops itself)"
    while :; do
      sleep 60
      state="$(aws ec2 describe-instances --instance-ids "$id" \
        --query 'Reservations[0].Instances[0].State.Name' --output text 2>/dev/null || echo unknown)"
      [[ "$state" == terminated || "$state" == shutting-down ]] && break
      log "$id: $state"
    done
    sleep 20
    reason="$(aws ec2 describe-instances --instance-ids "$id" \
      --query 'Reservations[0].Instances[0].StateReason.Code' --output text 2>/dev/null || echo unknown)"
    log "$id ended: $reason"
    if s3_exists "$done_uri"; then log "finished: $done_uri"; return 0; fi
    if [[ "$reason" == Server.SpotInstanceTermination ]]; then
      log "Spot interruption - relaunching; work resumes from the last checkpoint"
      continue
    fi
    die "instance stopped without done marker (reason $reason). See ${S3_BASE}/logs/ and runs/*/logs/"
  done
}

# ---------------------------------------------------------------- GPU training profiles
# FDT_PROFILE=cheap|default|fast picks the GPU types, the on-demand fallback and the hard stop in
# one setting (docs/AWS-TRAINING.md, "Choosing the instance type"). Empty = no profile: the values
# from aws/config.env are used unchanged. A variable set in the caller's environment always wins
# over the profile; the profile wins over aws/config.env. Training arguments (batch size, AMP)
# are the same for every profile, so runs stay comparable.
#
# eu-north-1 on-demand USD/h from the AWS price list published 2026-12-17. Used only for the
# worst-case line below; re-check before relying on it.
declare -A FDT_OD_PRICE=(
  [g4dn.xlarge]=0.558 [g4dn.2xlarge]=0.798 [g5.xlarge]=1.067 [g5.2xlarge]=1.285
  [g6.xlarge]=0.854 [g6.2xlarge]=1.037 [g6e.xlarge]=1.974 [g6e.2xlarge]=2.378 [g7.2xlarge]=2.673
)

apply_train_profile() {
  local types hours fallback
  case "${FDT_PROFILE:-}" in
    "") return 0 ;;
    default) types="g5.xlarge g6.xlarge g6.2xlarge g5.2xlarge"; hours=12; fallback=1 ;;
    cheap)   types="g6.xlarge g4dn.xlarge g6.2xlarge g4dn.2xlarge"; hours=14; fallback=0 ;;
    fast)    types="g6e.xlarge g7.2xlarge"; hours=5; fallback=1 ;;
    *) die "unknown FDT_PROFILE '${FDT_PROFILE}' (use cheap, default or fast)" ;;
  esac
  [[ -n "${FDT_FROM_ENV[FDT_TRAIN_INSTANCE_TYPES]:-}" ]] || FDT_TRAIN_INSTANCE_TYPES="$types"
  [[ -n "${FDT_FROM_ENV[FDT_TRAIN_MAX_HOURS]:-}" ]] || FDT_TRAIN_MAX_HOURS="$hours"
  [[ -n "${FDT_FROM_ENV[FDT_ONDEMAND_FALLBACK]:-}" ]] || FDT_ONDEMAND_FALLBACK="$fallback"
  export FDT_TRAIN_INSTANCE_TYPES FDT_TRAIN_MAX_HOURS FDT_ONDEMAND_FALLBACK
}

# Upper bound for one instance: every hour up to the hard stop at the dearest on-demand type of
# the list. Warns when that exceeds FDT_RUN_BUDGET_USD (default 15, the per-run budget). A
# relaunch after a Spot interruption starts a new instance with a new hard stop.
check_train_budget() {
  local t p max=0 unknown=""
  for t in $FDT_TRAIN_INSTANCE_TYPES; do
    p="${FDT_OD_PRICE[$t]:-}"
    if [[ -z "$p" ]]; then unknown+=" $t"; continue; fi
    awk -v a="$p" -v b="$max" 'BEGIN{exit !(a>b)}' && max="$p"
  done
  local worst
  worst="$(awk -v p="$max" -v h="${FDT_TRAIN_MAX_HOURS:-12}" 'BEGIN{printf "%.2f", p*h}')"
  log "worst case per instance: US\$${worst} (${FDT_TRAIN_MAX_HOURS:-12} h at US\$${max}/h on-demand)${unknown:+; no price for:$unknown}"
  if awk -v w="$worst" -v b="${FDT_RUN_BUDGET_USD:-15}" 'BEGIN{exit !(w>b)}'; then
    log "WARNING: worst case exceeds the per-run budget of US\$${FDT_RUN_BUDGET_USD:-15}; a normal 256² run costs far less (see docs/AWS-TRAINING.md), but watch it"
  fi
}
