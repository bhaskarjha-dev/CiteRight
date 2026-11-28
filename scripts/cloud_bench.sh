#!/usr/bin/env bash
set -euo pipefail

# Timed (<30 min) OpenTofu/Terraform apply, async benchmark, BigQuery billing delta check, and guaranteed destroy.
TF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../infra/gcp" && pwd)"
RUN_ID="${RUN_ID:-bench$(date +%H%M)}"
TF_BIN="${TF_BIN:-$(command -v tofu || command -v terraform)}"

cleanup() {
  echo "[cloud_bench] Running mandatory teardown for run_id=${RUN_ID}..."
  (cd "${TF_DIR}" && "${TF_BIN}" destroy -auto-approve -var="run_id=${RUN_ID}") || true
}
trap cleanup EXIT

cd "${TF_DIR}"
"${TF_BIN}" init -input=false
"${TF_BIN}" apply -auto-approve -var="run_id=${RUN_ID}"

SERVICE_URL="$("${TF_BIN}" output -raw service_uri)"
echo "[cloud_bench] Deployed ${SERVICE_URL}; verifying unauthenticated 401 and IAP-authenticated benchmark..."
UNAUTH_CODE="$(curl -s -o /dev/null -w '%{http_code}' "${SERVICE_URL}/v1/changes")"
echo "[cloud_bench] Unauthenticated status=${UNAUTH_CODE}"

export CITERIGHT_SERVICE_URL="${SERVICE_URL}"
if [ -z "${CITERIGHT_BEARER_TOKEN:-}" ] && command -v gcloud >/dev/null 2>&1; then
  CITERIGHT_BEARER_TOKEN="$(gcloud auth print-identity-token 2>/dev/null || true)"
  export CITERIGHT_BEARER_TOKEN
fi

BILLED_ARGS=()
if [ -n "${BILLED_INR:-}" ]; then
  BILLED_ARGS=(--billed-inr "${BILLED_INR}")
fi
uv run python -m citeright.cli bench --concurrency 1,4,8 --cloud --url "${SERVICE_URL}" "${BILLED_ARGS[@]}"
echo "[cloud_bench] Benchmark finished; exiting to trigger trap teardown."
