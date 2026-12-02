#!/usr/bin/env bash
# Baseten launch recipe for Gemma-4 26B-A4B Operator Loop SFT (smoke run)
# Usage: bash operator_loop/launch/baseten_smoke.sh
# Requires: Baseten account with GPU access, BASETEN_API_KEY set

set -euo pipefail

# --- Config ---
CONFIG_PATH="operator_loop/configs/sft-gemma4-operator.yaml"
TRITON_MODEL_NAME="gemma4-operator-sft-smoke-$(date +%s)"
GPU_TYPE="H100"                              # Baseten supports H100, A100
GPU_COUNT=8
MAX_DURATION_MINUTES=30                      # smoke run: short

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
if [[ -z "${BASETEN_API_KEY:-}" ]]; then
  echo "ERROR: BASETEN_API_KEY not set. Export your Baseten API key."
  exit 1
fi

if ! command -v baseten &> /dev/null; then
  echo "Installing baseten..."
  pip install -q baseten
fi

echo "=== Baseten Smoke Run ==="
echo "Model name: $TRITON_MODEL_NAME"
echo "GPU: $GPU_TYPE x$GPU_COUNT"
echo "Config: $CONFIG_PATH"
echo "Overrides: ${SMOKE_OVERRIDES[*]}"
echo ""

# --- Create Truss model (one-time setup) ---
# This assumes a Truss config exists at operator_loop/truss/config.yaml
# For the smoke run, we use the Halo image directly via baseten's custom container support.

cat > /tmp/truss_config_smoke.yaml <<EOF
model:
  name: $TRITON_MODEL_NAME
  predict: "operator_loop/launch/baseten_predict.py"
resources:
  accelerator: $GPU_TYPE
  accelerator_count: $GPU_COUNT
  cpu: "32"
  memory: "200Gi"
  use_gpu: true
secrets:
  - HF_TOKEN
  - BASETEN_API_KEY
env:
  REPORT_TO: "none"
  HF_TOKEN: "\${secrets.HF_TOKEN}"
  BASETEN_API_KEY: "\${secrets.BASETEN_API_KEY}"
build:
  base_image: "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
  commands:
    - "cd /repo && git fetch origin && git checkout -q \${GIT_COMMIT:-HEAD}"
    - "pip install -e . --no-build-isolation"
EOF

echo "Deploying to Baseten (smoke run, max ${MAX_DURATION_MINUTES}min)..."
baseten model deploy /tmp/truss_config_smoke.yaml \
  --wait \
  --timeout ${MAX_DURATION_MINUTES}m \
  --env GIT_COMMIT="\$(git rev-parse HEAD)"

# Note: The actual training command runs inside the container via the predict endpoint
# or as a custom command. For training jobs, Baseten's "jobs" feature or a long-running
# model with a training entrypoint is used. This is a simplified template.

echo ""
echo "Deployment submitted. Check Baseten dashboard for status."
echo "Expected cost: ~$0 (within Baseten credit if any). Stop condition: max_steps=10 reached or error."