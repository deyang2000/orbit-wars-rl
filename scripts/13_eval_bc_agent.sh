#!/bin/bash
#
# 13_eval_bc_agent.sh
# Evaluate BC agent against opponent.
# Usage: bash scripts/13_eval_bc_agent.sh <episodes> <seed>
#

set -euo pipefail

PROJECT_ROOT="/mnt/afs/orbit_wars"
PYTHON="/mnt/afs/conda_envs/cci_env/bin/python"
LOG_DIR="${PROJECT_ROOT}/logs"
CHECKPOINT_DIR="${PROJECT_ROOT}/checkpoints/bc"

EPISODES="${1:-10}"
SEED="${2:-42}"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="${LOG_DIR}/eval_bc_${TIMESTAMP}.log"

echo "=== BC Agent Evaluation ==="
echo "Timestamp: $(date)"
echo "Episodes:  ${EPISODES}"
echo "Seed:      ${SEED}"
echo "Log:       ${LOG_FILE}"
echo ""

mkdir -p "${LOG_DIR}"

# ---- check prerequisites ----
if [ ! -f "${PYTHON}" ]; then
    echo "FATAL: Python not found at ${PYTHON}" >&2
    exit 1
fi

CHECKPOINT="${CHECKPOINT_DIR}/bc_best.pt"
if [ ! -f "${CHECKPOINT}" ]; then
    CHECKPOINT="${CHECKPOINT_DIR}/bc_last.pt"
fi

if [ ! -f "${CHECKPOINT}" ]; then
    echo "FATAL: No BC checkpoint found. Run 12_train_bc_smoke.sh first." >&2
    exit 1
fi

echo "Using checkpoint: ${CHECKPOINT}"
echo ""

# ---- Eval: BC vs random ----
echo "=== Match 1: BC (P0) vs random (P1) ==="
set +e
"${PYTHON}" -u -m src.imitation.eval_bc \
    --checkpoint "${CHECKPOINT}" \
    --episodes "${EPISODES}" \
    --seed "${SEED}" \
    --opponent random \
    --output_dir "${PROJECT_ROOT}/results/traces/bc_eval" \
    >> "${LOG_FILE}" 2>&1
EXIT1=$?
set -e

if [ ${EXIT1} -ne 0 ]; then
    echo "WARNING: BC vs random failed (exit code ${EXIT1})" >&2
    tail -20 "${LOG_FILE}" >&2
fi

echo ""
echo "=== BC evaluation complete ==="
echo "Log:     ${LOG_FILE}"
echo "Results: ${PROJECT_ROOT}/results/traces/bc_eval/"
