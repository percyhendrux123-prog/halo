#!/usr/bin/env bash
# HF Jobs launch recipe for Gemma-4 26B-A4B Operator Loop SFT (smoke run)
# Usage: bash operator_loop/launch/hf_jobs_smoke.sh
# Requires: HF_TOKEN with write access to the target namespace, HF Jobs credit (150 credits pending)

set -euo pipefail

# --- Config ---
CONFIG_PATH="operator_loop/configs/sft-gemma4-operator.yaml"
JOB_NAME="gemma4-operator-sft-smoke-$(date +%s)"
NAMESPACE="${HF_NAMESPACE:-percyhendrux123-prog}"   # change if needed
GPU_TYPE="H100"                                    # H100 80GB x8 for EP=8
GPU_COUNT=8
TIMEOUT_HOURS=1                                     # smoke run: short

# --- Smoke overrides ---
SMOKE_OVERRIDES=(
  --max_steps=10
  --report_to=none
  --save_steps=5
  --eval_steps=5
  --logging_steps=1
  --output_dir=/tmp/checkpoints/gemma4-operator-smoke
)

# --- Pre-flight ---
if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "ERROR: HF_TOKEN not set. Export your HF token with write access."
  exit 1
fi

if ! command -v hf &> /dev/null; then
  echo "Installing huggingface_hub[cli]..."
  pip install -q "huggingface_hub[cli]"
fi

echo "=== HF Jobs Smoke Run ==="
echo "Job name: $JOB_NAME"
echo "Namespace: $NAMESPACE"
echo "GPU: $GPU_TYPE x$GPU_COUNT"
echo "Config: $CONFIG_PATH"
echo "Overrides: ${SMOKE_OVERRIDES[*]}"
echo ""

# --- Submit job ---
# Note: HF Jobs CLI syntax may vary; this follows the documented pattern as of 2026-12
hf jobs submit \
  --name "$JOB_NAME" \
  --namespace "$NAMESPACE" \
  --gpu-type "$GPU_TYPE" \
  --gpu-count "$GPU_COUNT" \
  --timeout "$TIMEOUT_HOURS"h \
  --env HF_TOKEN="$HF_TOKEN" \
  --env REPORT_TO=none \
  --command "cd /repo && git fetch origin && git checkout -q \${GIT_COMMIT:-HEAD} && torchrun --nproc_per_node=$GPU_COUNT scripts/training/sft.py $CONFIG_PATH ${SMOKE_OVERRIDES[*]}" \
  --repo "whitecircle/halo" \
  --revision "competition"

echo ""
echo "Job submitted. Track with: hf jobs logs $JOB_NAME --namespace $NAMESPACE"
echo "Expected cost: ~$0 (within 150 HF credits). Stop condition: max_steps=10 reached or error."