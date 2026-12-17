#!/usr/bin/env bash
# One-time setup (idempotent): S3 bucket, IAM role + instance profile scoped to the bucket
# prefix, and a check of the EC2 vCPU quotas for G-family (GPU) and standard instances.
#
#   cp aws/config.env.example aws/config.env && $EDITOR aws/config.env
#   aws/setup_account.sh
set -Eeuo pipefail
# shellcheck source=aws/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
load_config

# ------------------------------------------------------------------ bucket
if aws s3api head-bucket --bucket "$FDT_BUCKET" 2>/dev/null; then
  log "bucket $FDT_BUCKET exists"
else
  log "creating bucket $FDT_BUCKET in $AWS_REGION"
  if [[ "$AWS_REGION" == us-east-1 ]]; then
    aws s3api create-bucket --bucket "$FDT_BUCKET" >/dev/null
  else
    aws s3api create-bucket --bucket "$FDT_BUCKET" \
      --create-bucket-configuration "LocationConstraint=$AWS_REGION" >/dev/null
  fi
fi
loc="$(aws s3api get-bucket-location --bucket "$FDT_BUCKET" --query LocationConstraint --output text)"
[[ "$loc" == None || "$loc" == null ]] && loc=us-east-1
[[ "$loc" == "$AWS_REGION" ]] || die "bucket is in $loc but AWS_REGION=$AWS_REGION (cross-region transfer costs money)"
aws s3api put-public-access-block --bucket "$FDT_BUCKET" --public-access-block-configuration \
  BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
aws s3api put-bucket-encryption --bucket "$FDT_BUCKET" --server-side-encryption-configuration \
  '{"Rules":[{"ApplyServerSideEncryptionByDefault":{"SSEAlgorithm":"AES256"}}]}'
aws s3api put-bucket-lifecycle-configuration --bucket "$FDT_BUCKET" --lifecycle-configuration "{
  \"Rules\":[{\"ID\":\"fdt-abort-mpu\",\"Status\":\"Enabled\",\"Filter\":{\"Prefix\":\"${FDT_PREFIX}/\"},
  \"AbortIncompleteMultipartUpload\":{\"DaysAfterInitiation\":3}}]}"
log "bucket: public access blocked, SSE-S3, incomplete uploads expire after 3 days"

# ------------------------------------------------------------------ IAM role for the instances
policy="$(sed -e "s|__BUCKET__|${FDT_BUCKET}|g" -e "s|__PREFIX__|${FDT_PREFIX}|g" \
  "$AWS_DIR/iam/s3-policy.json")"
if ! aws iam get-role --role-name "$FDT_ROLE_NAME" >/dev/null 2>&1; then
  log "creating IAM role $FDT_ROLE_NAME"
  aws iam create-role --role-name "$FDT_ROLE_NAME" \
    --assume-role-policy-document "file://$AWS_DIR/iam/trust-ec2.json" \
    --description "filia-detect-train EC2 instances: S3 access to one bucket prefix only" >/dev/null
fi
aws iam put-role-policy --role-name "$FDT_ROLE_NAME" --policy-name fdt-s3-prefix \
  --policy-document "$policy"
if [[ "${FDT_ENABLE_SSM:-1}" == 1 ]]; then
  aws iam attach-role-policy --role-name "$FDT_ROLE_NAME" \
    --policy-arn arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore
fi
if ! aws iam get-instance-profile --instance-profile-name "$FDT_ROLE_NAME" >/dev/null 2>&1; then
  aws iam create-instance-profile --instance-profile-name "$FDT_ROLE_NAME" >/dev/null
  aws iam add-role-to-instance-profile --instance-profile-name "$FDT_ROLE_NAME" \
    --role-name "$FDT_ROLE_NAME"
  log "instance profile created (IAM needs ~10 s to propagate before the first launch)"
fi
log "IAM role/instance profile $FDT_ROLE_NAME ready (s3 access: ${FDT_BUCKET}/${FDT_PREFIX}/*)"

# ------------------------------------------------------------------ quotas
log "EC2 vCPU quotas in $AWS_REGION (a g6.xlarge needs 4 G-vCPUs, a c7a.16xlarge 64 standard vCPUs):"
aws service-quotas list-service-quotas --service-code ec2 \
  --query "Quotas[?contains(QuotaName,'G and VT') || QuotaName=='Running On-Demand Standard (A, C, D, H, I, M, R, T, Z) instances' || QuotaName=='All Standard (A, C, D, H, I, M, R, T, Z) Spot Instance Requests'].[QuotaCode,QuotaName,Value]" \
  --output table || log "could not read quotas (needs servicequotas:ListServiceQuotas)"
cat >&2 <<EOF

New accounts often have 0 vCPUs for G instances (both Spot and On-Demand). If the values above
are below 8, request an increase (takes minutes to a few days), for example:

  aws service-quotas request-service-quota-increase --service-code ec2 \\
      --quota-code <QuotaCode of 'All G and VT Spot Instance Requests'> --desired-value 8
  aws service-quotas request-service-quota-increase --service-code ec2 \\
      --quota-code <QuotaCode of 'Running On-Demand G and VT instances'> --desired-value 8

For the prep stage, 'All Standard ... Spot Instance Requests' must be >= 64.
EOF
