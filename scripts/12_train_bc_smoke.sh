#!/bin/bash
#
# 12_train_bc_smoke.sh
# Train Behavior Cloning policy from recorded expert traces (smoke test).
#

set -euo pipefail

PROJECT_ROOT="/mnt/afs/orbit_wars"
PYTHON="/mnt/afs/conda_envs/cci_env/bin/python"
LOG_DIR="${PROJECT_ROOT}/logs"
CHECKPOINT_DIR="${PROJECT_ROOT}/checkpoints/bc"
DATA_DIR="${PROJECT_ROOT}/data/traces"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="${LOG_DIR}/train_bc_${TIMESTAMP}.log"

echo "=== Behavior Cloning Training (Smoke) ==="
echo "Timestamp: $(date)"
echo "Log:       ${LOG_FILE}"
echo ""

mkdir -p "${LOG_DIR}"
mkdir -p "${CHECKPOINT_DIR}"

# ---- check prerequisites ----
if [ ! -f "${PYTHON}" ]; then
    echo "FATAL: Python not found at ${PYTHON}" >&2
    exit 1
fi

# Find transitions file
TRANSITIONS_FILE="${DATA_DIR}/baseline_vs_random/transitions.jsonl"
if [ ! -f "${TRANSITIONS_FILE}" ]; then
    echo "Looking for transitions files..."
    TRANSITIONS_FILE=$(find "${DATA_DIR}" -name "transitions.jsonl" 2>/dev/null | head -1)
fi

if [ -z "${TRANSITIONS_FILE}" ] || [ ! -f "${TRANSITIONS_FILE}" ]; then
    echo "FATAL: No transitions.jsonl found. Run 10_record_expert_traces.sh first." >&2
    exit 1
fi

echo "Using transitions: ${TRANSITIONS_FILE}"
echo ""

# ---- Train BC ----
echo "=== Training BC policy ==="
set +e
"${PYTHON}" -u -m src.imitation.train_bc \
    --transitions "${TRANSITIONS_FILE}" \
    --output_dir "${CHECKPOINT_DIR}" \
    --epochs 30 \
    --batch_size 64 \
    --lr 0.001 \
    --hidden_size 128 \
    >> "${LOG_FILE}" 2>&1
EXIT_CODE=$?
set -e

if [ ${EXIT_CODE} -ne 0 ]; then
    echo ""
    echo "FATAL: BC training failed (exit code ${EXIT_CODE})." >&2
    echo "--- last 30 lines ---" >&2
    tail -30 "${LOG_FILE}" >&2
    exit 1
fi

echo ""
echo "=== BC training complete ==="
echo "Log:        ${LOG_FILE}"
echo "Checkpoint: ${CHECKPOINT_DIR}/"
ls -la "${CHECKPOINT_DIR}/" 2>/dev/null

# Show quick results
grep "Best val_acc" "${LOG_FILE}" 2>/dev/null || true
