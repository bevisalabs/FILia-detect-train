#!/usr/bin/env bash
# Shared helpers for the aws/*.sh scripts. Source it; don't run it.
# shellcheck disable=SC2034  # variables are used by the scripts that source this file

AWS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$AWS_DIR/.." && pwd)"

log() { printf '[%(%H:%M:%S)T] %s\n' -1 "$*" >&2; }
die() { log "ERROR: $*"; exit 1; }

# Names of variables the caller set in the environment (before load_config); see apply_train_profile.
declare -A FDT_FROM_ENV=()
for _v in FDT_TRAIN_INSTANCE_TYPES FDT_TRAIN_MAX_HOURS FDT_ONDEMAND_FALLBACK FDT_EXTEND_CAP_HOURS; do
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
  CODE_SHA="$sha"
}

# Benchmark gate (owner rule 2026-12-21, docs/AGENT-TRAINING-INSTRUCTIONS.md §0): a full run
# starts only on instance types with a fresh benchmark record (verdict ok) for the shipped commit,
# written by the benchmark mode (prep: FDT_STEGO_BENCH, train: FDT_BENCH=1) to
# s3://.../bench/<role>/<type>/<commit>.json. Narrows the types variable to those types.
# Args: role, name of the variable with the instance types. FDT_SKIP_BENCH=1: owner's explicit OK only.
require_bench() {
  local role="$1" var="$2" sha dir t ok
  sha="$(git -C "$REPO_DIR" rev-parse --short=12 HEAD)"
  if [[ "${FDT_SKIP_BENCH:-0}" == 1 ]]; then
    log "!!!!!!!! WARNING: FDT_SKIP_BENCH=1 - full ${role} run WITHOUT a benchmark of commit ${sha} on ${!var}."
    log "!!!!!!!! Allowed only with the owner's explicit OK (docs/AGENT-TRAINING-INSTRUCTIONS.md §0)."
    return 0
  fi
  dir="$(mktemp -d)"
  for t in ${!var}; do
    aws s3 cp --only-show-errors "${S3_BASE}/bench/${role}/${t}/${sha}.json" "$dir/$t.json" >/dev/null 2>&1 || true
  done
  # shellcheck disable=SC2086  # the types list is word-split on purpose
  if ! ok="$(python3 -I "$AWS_DIR/bench_check.py" --role "$role" --commit "$sha" --dir "$dir" \
      --max-age-days "${FDT_BENCH_MAX_AGE_DAYS:-7}" ${!var})"; then
    rm -rf "$dir"
    die "no fresh benchmark with verdict ok for commit ${sha} on ${!var}: run the benchmark first (prep: FDT_STEGO_BENCH=..., train: FDT_BENCH=1; docs/AWS-TRAINING.md, 'Benchmark before every full run')"
  fi
  rm -rf "$dir"
  if [[ "$ok" != "${!var}" ]]; then log "benchmark gate: launching only on the benchmarked types: ${ok}"; fi
  printf -v "$var" '%s' "$ok"
  export "${var?}"
}

# A training benchmark: FDT_BENCH=1, or FDT_TRAIN_ARGS with --max-steps of at most 2000
is_train_bench() {
  [[ "${FDT_BENCH:-0}" == 1 ]] && return 0
  [[ " ${FDT_TRAIN_ARGS:-} " =~ \ --max-steps[=\ ]+([0-9]+)\  ]] && (( BASH_REMATCH[1] > 0 && BASH_REMATCH[1] <= 2000 ))
}

# IMDSv2 instance type, for the benchmark record written on the instance
imds_instance_type() {
  local tok
  tok="$(curl -s -m 2 -X PUT http://169.254.169.254/latest/api/token \
    -H 'X-aws-ec2-metadata-token-ttl-seconds: 60')" || return 1
  curl -s -m 2 -H "X-aws-ec2-metadata-token: $tok" http://169.254.169.254/latest/meta-data/instance-type
}

resolve_ami() {  # $1 = SSM parameter name
  aws ssm get-parameter --name "$1" --query Parameter.Value --output text
}

# aws/fdt_agent.py without comments and docstrings (same code; keeps the user data small).
agent_payload() {
  python3 -I -c '
import ast, sys
t = ast.parse(open(sys.argv[1]).read())
for n in ast.walk(t):
    b = getattr(n, "body", None)
    if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef)) and b \
            and isinstance(b[0], ast.Expr) and isinstance(b[0].value, ast.Constant) \
            and isinstance(b[0].value.value, str):
        n.body = b[1:] or [ast.Pass()]
print(ast.unparse(t))' "$AWS_DIR/fdt_agent.py"
}

# Write user-data: an env header (values shell-quoted), the heartbeat/control agent
# (aws/fdt_agent.py, gzip+base64), the shared prelude (aws/instance-prelude.sh: SSH key, agent
# start) and the static bootstrap script. EC2 accepts at most 16 KB.
make_user_data() {  # $1 = bootstrap file, rest = VAR names to export
  local boot="$1"; shift
  local out v
  out="$(mktemp)"
  {
    echo "#!/bin/bash"
    for v in "$@"; do printf 'export %s=%q\n' "$v" "${!v-}"; done
    printf "FDT_AGENT_B64='%s'\n" "$(agent_payload | gzip -9n | base64 -w0)"
    tail -n +2 "$AWS_DIR/instance-prelude.sh" | grep -vE '^[[:space:]]*#'
    tail -n +2 "$boot"
  } > "$out"
  (( $(wc -c < "$out") < 16000 )) || die "user-data too large ($(wc -c < "$out") bytes)"
  echo "$out"
}

# ---------------------------------------------------------------- access: SSH key, control object
FDT_SSH_KEY="${FDT_SSH_KEY:-$HOME/.ssh/fdt_ed25519}"   # private key, created by aws/ssh-key.sh
FDT_KNOWN_HOSTS_DIR="${FDT_KNOWN_HOSTS_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/fdt/known_hosts}"

# Export FDT_SSH_PUBKEY (the operator's public key, put into authorized_keys by the bootstrap).
load_ssh_pubkey() {
  FDT_SSH_PUBKEY=""
  if [[ -f "${FDT_SSH_KEY}.pub" ]]; then
    FDT_SSH_PUBKEY="$(head -n1 "${FDT_SSH_KEY}.pub")"
    [[ "$FDT_SSH_PUBKEY" =~ ^ssh-ed25519\ [A-Za-z0-9+/=]+(\ .*)?$ ]] \
      || die "${FDT_SSH_KEY}.pub is not an ed25519 public key"
  else
    log "no ${FDT_SSH_KEY}.pub: instances get no SSH key (create one with aws/ssh-key.sh)"
  fi
  [[ -n "${FDT_SECURITY_GROUP_ID:-}" ]] \
    || log "FDT_SECURITY_GROUP_ID is empty: port 22 stays closed; heartbeat and control still work (docs/AWS-TRAINING.md, 'Watching and controlling a run')"
  export FDT_SSH_PUBKEY
}

control_uri() { echo "${S3_BASE}/control/$1.json"; }
control_get() { aws s3 cp --only-show-errors "$(control_uri "$1")" - 2>/dev/null || true; }
# $1 = control JSON (may be empty), $2 = field; prints the value (booleans as true/false)
control_field() {
  python3 -I -c 'import json, sys
try:
    d = json.loads(sys.argv[1] or "{}")
except ValueError:
    d = {}
v = d.get(sys.argv[2], "") if isinstance(d, dict) else ""
print(str(v).lower() if isinstance(v, bool) else v)' "$1" "$2"
}
# $1 = run id, $2 = JSON object written as the control object
control_put() {
  printf '%s\n' "$2" | aws s3 cp --only-show-errors --content-type application/json - "$(control_uri "$1")"
}
control_reset() {  # a fresh launch starts with "run", no extension, relaunch allowed
  control_put "$1" "{\"v\":1,\"action\":\"run\",\"extend_max_hours\":0,\"pause_relaunch\":false,\"updated\":\"$(date -u +%FT%TZ)\",\"by\":\"launcher\"}"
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
  FDT_ROLE="$role"
  FDT_EXTEND_CAP_HOURS="${FDT_EXTEND_CAP_HOURS:-6}"
  load_ssh_pubkey
  ud="$(make_user_data "$boot" "${env_vars[@]}" FDT_MAX_HOURS FDT_ROLE FDT_EXTEND_CAP_HOURS \
    FDT_STOP_GRACE_MIN FDT_SSH_PUBKEY)"
  control_reset "$FDT_RUN_ID" || die "cannot write $(control_uri "$FDT_RUN_ID")"
  log "control: aws/control.sh ${FDT_RUN_ID} stop|extend H|pause-relaunch; status: aws/status.sh ${FDT_RUN_ID}"
  while :; do
    if s3_exists "$done_uri"; then log "done marker present: $done_uri"; return 0; fi
    local ctl
    ctl="$(control_get "$FDT_RUN_ID")"
    if [[ "$(control_field "$ctl" action)" == stop ]]; then
      log "stopped on request (control/${FDT_RUN_ID}.json); not launching"; return 0
    fi
    if (( attempt > 0 )) && [[ "$(control_field "$ctl" pause_relaunch)" == true ]]; then
      log "relaunch paused (aws/control.sh ${FDT_RUN_ID} resume-relaunch to continue)"
      sleep 60; continue
    fi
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
      # pin the SSH host keys while they are still at the top of the serial console
      if [[ -n "$FDT_SSH_PUBKEY" && ! -s "$FDT_KNOWN_HOSTS_DIR/$id" ]]; then
        fdt_known_hosts "$id" "$FDT_RUN_ID" 1 >/dev/null 2>&1 || true
      fi
    done
    sleep 20
    reason="$(aws ec2 describe-instances --instance-ids "$id" \
      --query 'Reservations[0].Instances[0].StateReason.Code' --output text 2>/dev/null || echo unknown)"
    log "$id ended: $reason"
    if s3_exists "$done_uri"; then log "finished: $done_uri"; return 0; fi
    if [[ "$(control_field "$(control_get "$FDT_RUN_ID")" action)" == stop ]]; then
      log "stopped on request (aws/control.sh); logs: ${S3_BASE}/logs/ (prep: prep-<dataset>-*.log, ${FDT_RUN_ID}/) or ${S3_BASE}/runs/${FDT_RUN_ID}/logs/ (train)"
      return 0
    fi
    if [[ "$reason" == Server.SpotInstanceTermination ]]; then
      log "Spot interruption - relaunching; work resumes from the last checkpoint"
      continue
    fi
    die "instance stopped without done marker (reason $reason). See ${S3_BASE}/logs/ and runs/*/logs/"
  done
}

# ---------------------------------------------------------------- GPU training profiles
# FDT_PROFILE=cheap|default|fast|multi picks the GPU types, the on-demand fallback and the hard stop
# in one setting (docs/AWS-TRAINING.md, "Choosing the instance type"; multi = one p5en.48xlarge,
# 8x H200, Spot only, "Multi-GPU training"). Empty = no profile: the values
# from aws/config.env are used unchanged. A variable set in the caller's environment always wins
# over the profile; the profile wins over aws/config.env. Training arguments (batch size, AMP)
# are the same for every profile, so runs stay comparable.
#
# eu-north-1 on-demand USD/h from the AWS price list published 2026-12-17. Used only for the
# worst-case line below; re-check before relying on it.
declare -A FDT_OD_PRICE=(
  [g4dn.xlarge]=0.558 [g4dn.2xlarge]=0.798 [g5.xlarge]=1.067 [g5.2xlarge]=1.285
  [g6.xlarge]=0.854 [g6.2xlarge]=1.037 [g6e.xlarge]=1.974 [g6e.2xlarge]=2.378 [g7.2xlarge]=2.673
  [g7.4xlarge]=3.227 [g7e.2xlarge]=4.852 [g7e.8xlarge]=7.600 [p5.4xlarge]=7.362
  [p5en.48xlarge]=67.727
)
# Lowest Spot price seen in eu-north-1 on 2026-12-18 (describe-spot-price-history); a hint only.
declare -A FDT_SPOT_HINT=(
  [g5.xlarge]=0.561 [g6e.xlarge]=0.958 [g7.2xlarge]=0.684 [g7.4xlarge]=0.603
  [g7e.2xlarge]=2.222 [g7e.8xlarge]=0.760 [p5.4xlarge]=3.584 [p5en.48xlarge]=13.728
)
# Types with more than one GPU (train/run_train.sh then starts torchrun). Only p5en.48xlarge is
# allowed (docs/AGENT-TRAINING-INSTRUCTIONS.md §0.5), and only on Spot.
FDT_MULTI_GPU_TYPES="p5en.48xlarge"

apply_train_profile() {
  local types hours fallback
  case "${FDT_PROFILE:-}" in
    "") return 0 ;;
    default) types="g5.xlarge g6.xlarge"; hours=12; fallback=1 ;;
    cheap)   types="g6.xlarge g4dn.xlarge g6.2xlarge g4dn.2xlarge"; hours=14; fallback=0 ;;
    fast)    types="g6e.xlarge g7.2xlarge"; hours=5; fallback=1 ;;
    multi)   types="p5en.48xlarge"; hours=2; fallback=0
             # an extension costs ~US$14-68 per hour here: at most 1 h unless set explicitly
             [[ -n "${FDT_FROM_ENV[FDT_EXTEND_CAP_HOURS]:-}" ]] || FDT_EXTEND_CAP_HOURS=1
             export FDT_EXTEND_CAP_HOURS ;;
    *) die "unknown FDT_PROFILE '${FDT_PROFILE}' (use cheap, default, fast or multi)" ;;
  esac
  [[ -n "${FDT_FROM_ENV[FDT_TRAIN_INSTANCE_TYPES]:-}" ]] || FDT_TRAIN_INSTANCE_TYPES="$types"
  [[ -n "${FDT_FROM_ENV[FDT_TRAIN_MAX_HOURS]:-}" ]] || FDT_TRAIN_MAX_HOURS="$hours"
  [[ -n "${FDT_FROM_ENV[FDT_ONDEMAND_FALLBACK]:-}" ]] || FDT_ONDEMAND_FALLBACK="$fallback"
  export FDT_TRAIN_INSTANCE_TYPES FDT_TRAIN_MAX_HOURS FDT_ONDEMAND_FALLBACK
}

# Multi-GPU types run on Spot only (on-demand p5en.48xlarge is US$67.73/h).
check_multi_gpu_market() {
  local t
  for t in $FDT_TRAIN_INSTANCE_TYPES; do
    [[ " $FDT_MULTI_GPU_TYPES " == *" $t "* ]] || continue
    [[ "${FDT_TRAIN_MARKET:-spot}" == spot ]] || die "$t is Spot only (FDT_TRAIN_MARKET=${FDT_TRAIN_MARKET})"
    [[ "${FDT_ONDEMAND_FALLBACK:-0}" == 0 ]] || die "$t is Spot only: set FDT_ONDEMAND_FALLBACK=0 (or FDT_PROFILE=multi)"
  done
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
  log "with the largest extension (aws/control.sh extend, cap FDT_EXTEND_CAP_HOURS=${FDT_EXTEND_CAP_HOURS:-6} h): US\$$(awk -v p="$max" -v h="${FDT_TRAIN_MAX_HOURS:-12}" -v e="${FDT_EXTEND_CAP_HOURS:-6}" 'BEGIN{printf "%.2f", p*(h+e)}')"
  if [[ "${FDT_TRAIN_MARKET:-spot}" == spot && "${FDT_ONDEMAND_FALLBACK:-0}" == 0 ]]; then
    local hint="" sp
    for t in $FDT_TRAIN_INSTANCE_TYPES; do
      sp="${FDT_SPOT_HINT[$t]:-}"
      [[ -n "$sp" ]] && hint+=" $t US\$${sp}/h -> US\$$(awk -v p="$sp" -v h="${FDT_TRAIN_MAX_HOURS:-12}" 'BEGIN{printf "%.2f", p*h}') for ${FDT_TRAIN_MAX_HOURS:-12} h;"
    done
    [[ -n "$hint" ]] && log "Spot only; lowest Spot price seen 2026-12-18 (a hint, check describe-spot-price-history):${hint}"
  fi
  if awk -v w="$worst" -v b="${FDT_RUN_BUDGET_USD:-15}" 'BEGIN{exit !(w>b)}'; then
    log "WARNING: worst case exceeds the per-run budget of US\$${FDT_RUN_BUDGET_USD:-15}; a normal 256² run costs far less (see docs/AWS-TRAINING.md), but watch it"
  fi
}

# ---------------------------------------------------------------- operator access (status, ssh, logs)
# TARGET is an instance id (i-...) or a run id (tag fdt-run). Only instances tagged fdt-role are
# ever returned, so these scripts cannot touch anything else in the account.
FDT_LIVE_STATES="pending,running,stopping,shutting-down"

check_target() {
  [[ "$1" =~ ^[A-Za-z0-9._-]+$ ]] || die "bad target '$1' (instance id or run id)"
}

# One tab-separated line per instance:
#   id run role state type lifecycle az launch-time public-ip security-groups
# $1 = instance id | run id | "" (all live fdt instances); $2 = states for a run id (default: live)
fdt_instances() {
  local target="${1:-}" states="${2:-$FDT_LIVE_STATES}" args=() filters=("Name=tag-key,Values=fdt-role")
  if [[ "$target" =~ ^i-[0-9a-f]{8,17}$ ]]; then
    args=(--instance-ids "$target")
  else
    filters+=("Name=instance-state-name,Values=${states}")
    [[ -n "$target" ]] && filters+=("Name=tag:fdt-run,Values=${target}")
  fi
  # shellcheck disable=SC2016  # backticks are JMESPath literals, not shell
  aws ec2 describe-instances "${args[@]}" --filters "${filters[@]}" --output text --query \
    'Reservations[].Instances[].[InstanceId, Tags[?Key==`fdt-run`]|[0].Value, Tags[?Key==`fdt-role`]|[0].Value, State.Name, InstanceType, InstanceLifecycle, Placement.AvailabilityZone, LaunchTime, PublicIpAddress, join(`,`, SecurityGroups[].GroupId)]'
}

# Resolve TARGET to exactly one running instance: sets INST_ID INST_RUN INST_ROLE INST_IP.
resolve_one() {
  local rows n
  check_target "$1"
  rows="$(fdt_instances "$1" running | awk -F'\t' '$4 == "running"')"
  n="$(grep -c . <<< "$rows" || true)"
  (( n > 0 )) || die "no running fdt instance for '$1' (aws/status.sh lists them)"
  (( n == 1 )) || die "'$1' matches $n running instances; pass an instance id:"$'\n'"$(cut -f1-4 <<< "$rows")"
  IFS=$'\t' read -r INST_ID INST_RUN INST_ROLE _ _ _ _ _ INST_IP _ <<< "$rows"
  [[ "$INST_IP" != None ]] || INST_IP=""
}

# Host keys printed by cloud-init on the serial console (-----BEGIN SSH HOST KEY KEYS-----).
console_host_keys() {
  { aws ec2 get-console-output --instance-id "$1" --latest --query Output --output text 2>/dev/null
    aws ec2 get-console-output --instance-id "$1" --query Output --output text 2>/dev/null
  } | tr -d '\r' \
    | sed -n '/-----BEGIN SSH HOST KEY KEYS-----/,/-----END SSH HOST KEY KEYS-----/p' \
    | grep -oE '(ssh-ed25519|ecdsa-sha2-nistp[0-9]+|ssh-rsa) [A-Za-z0-9+/=]+' | sort -u
}

# Host keys from the instance's heartbeat (written with the instance role; second source).
heartbeat_host_keys() {  # $1 = instance id, $2 = run id
  aws s3 cp --only-show-errors "${S3_BASE}/status/$2/$1.json" - 2>/dev/null | python3 -I -c '
import json, re, sys
try:
    keys = json.load(sys.stdin).get("ssh_host_keys") or []
except ValueError:
    keys = []
for k in keys:
    if re.fullmatch(r"(ssh-ed25519|ecdsa-sha2-nistp[0-9]+|ssh-rsa) [A-Za-z0-9+/=]+", k):
        print(k)'
}

# Per-instance known_hosts under $FDT_KNOWN_HOSTS_DIR, filled from the serial console (cloud-init),
# falling back to the heartbeat. Waits and retries; never accepts an unknown key blindly.
# $1 = instance id, $2 = run id, $3 = tries (30 s apart, default 10). Prints the file path.
fdt_known_hosts() {
  local id="$1" run="$2" tries="${3:-10}" kh keys="" src i
  kh="$FDT_KNOWN_HOSTS_DIR/$id"
  if [[ -s "$kh" ]]; then echo "$kh"; return 0; fi
  mkdir -p "$FDT_KNOWN_HOSTS_DIR" && chmod 700 "$FDT_KNOWN_HOSTS_DIR"
  for (( i = 1; i <= tries; i++ )); do
    src=console; keys="$(console_host_keys "$id")"
    if [[ -z "$keys" ]]; then src=heartbeat; keys="$(heartbeat_host_keys "$id" "$run")"; fi
    [[ -n "$keys" ]] && break
    (( i < tries )) || break
    log "host keys of $id not published yet (console, heartbeat); retrying in 30 s ($i/$tries)"
    sleep 30
  done
  [[ -n "$keys" ]] || { log "no host keys for $id: refusing to connect"; return 1; }
  awk -v h="$id" '{print h, $1, $2}' <<< "$keys" > "$kh.tmp" && mv "$kh.tmp" "$kh"
  log "host keys of $id from the $src saved to $kh"
  echo "$kh"
}

# ssh options for INST_ID/INST_IP (resolve_one first). Sets SSH_CMD (array).
ssh_cmd() {
  local kh
  [[ -f "$FDT_SSH_KEY" ]] || die "no SSH key $FDT_SSH_KEY (run aws/ssh-key.sh, then launch again)"
  [[ -n "$INST_IP" ]] || die "$INST_ID has no public IP"
  kh="$(fdt_known_hosts "$INST_ID" "$INST_RUN" "${FDT_HOSTKEY_TRIES:-10}")" || exit 1
  SSH_CMD=(ssh -i "$FDT_SSH_KEY" -o IdentitiesOnly=yes -o IdentityAgent=none
    -o PasswordAuthentication=no -o KbdInteractiveAuthentication=no
    -o HostKeyAlias="$INST_ID" -o UserKnownHostsFile="$kh" -o GlobalKnownHostsFile=/dev/null
    -o StrictHostKeyChecking=yes -o ConnectTimeout=10 -o ServerAliveInterval=30
    -o ServerAliveCountMax=4 -o LogLevel=ERROR "ubuntu@${INST_IP}")
}

port22_open() { timeout 5 bash -c "exec 3<>/dev/tcp/$1/22" 2>/dev/null; }

operator_ip() { curl -fsS -m 5 https://checkip.amazonaws.com 2>/dev/null | tr -d '[:space:]'; }

# Warn when FDT_SECURITY_GROUP_ID does not allow port 22 from this machine's public IP.
check_ssh_rule() {
  local ip cidrs
  if [[ -z "${FDT_SECURITY_GROUP_ID:-}" ]]; then
    log "SSH: FDT_SECURITY_GROUP_ID not set, port 22 is closed (owner setup: docs/AWS-TRAINING.md, 'Watching and controlling a run')"
    return 1
  fi
  ip="$(operator_ip)" || true
  [[ -n "$ip" ]] || { log "SSH: could not determine this machine's public IP"; return 1; }
  # shellcheck disable=SC2016
  cidrs="$(aws ec2 describe-security-groups --group-ids "$FDT_SECURITY_GROUP_ID" --output text \
    --query 'SecurityGroups[0].IpPermissions[?IpProtocol==`tcp` && FromPort<=`22` && ToPort>=`22`].IpRanges[].CidrIp' 2>/dev/null)" \
    || { log "SSH: cannot read security group $FDT_SECURITY_GROUP_ID"; return 1; }
  if grep -qw -- "${ip}/32" <<< "$cidrs"; then
    log "SSH: $FDT_SECURITY_GROUP_ID allows port 22 from this machine (${ip}/32)"
  else
    log "WARNING: $FDT_SECURITY_GROUP_ID allows port 22 only from [${cidrs//$'\t'/ }], not from this machine (${ip}/32); owner: aws/ssh-allow-ip.sh"
    return 1
  fi
}
