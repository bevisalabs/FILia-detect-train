#!/usr/bin/env bash
# Point the SSH rule of FDT_SECURITY_GROUP_ID at this machine's current public IP (/32): adds
# tcp/22 from <ip>/32 and removes every other tcp/22 rule of that group. Needs
# ec2:AuthorizeSecurityGroupIngress and ec2:RevokeSecurityGroupIngress on that one group (the
# owner has them; the operator only if granted, see docs/AWS-TRAINING.md).
#
#   aws/ssh-allow-ip.sh            # FDT_DRY_RUN=1: print the change, call no write API
set -Eeuo pipefail
# shellcheck source=aws/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
load_config

sg="${FDT_SECURITY_GROUP_ID:?set FDT_SECURITY_GROUP_ID in aws/config.env}"
ip="$(operator_ip)"
[[ "$ip" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]] || die "could not determine this machine's public IPv4 address"
if [[ "${FDT_DRY_RUN:-0}" == 1 ]]; then
  log "dry run: would allow tcp/22 from ${ip}/32 in $sg and revoke its other tcp/22 rules"; exit 0
fi
# shellcheck disable=SC2016
old="$(aws ec2 describe-security-groups --group-ids "$sg" --output text \
  --query 'SecurityGroups[0].IpPermissions[?IpProtocol==`tcp` && FromPort==`22` && ToPort==`22`].IpRanges[].CidrIp')"
if ! grep -qw -- "${ip}/32" <<< "$old"; then
  aws ec2 authorize-security-group-ingress --group-id "$sg" --ip-permissions \
    "IpProtocol=tcp,FromPort=22,ToPort=22,IpRanges=[{CidrIp=${ip}/32,Description=fdt-operator}]" >/dev/null
  log "allowed tcp/22 from ${ip}/32 in $sg"
fi
for c in $old; do
  [[ "$c" == "${ip}/32" ]] && continue
  aws ec2 revoke-security-group-ingress --group-id "$sg" --ip-permissions \
    "IpProtocol=tcp,FromPort=22,ToPort=22,IpRanges=[{CidrIp=${c}}]" >/dev/null
  log "revoked tcp/22 from $c"
done
check_ssh_rule
