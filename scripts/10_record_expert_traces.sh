#!/bin/bash
#
# 10_record_expert_traces.sh
# Record expert traces: run agent pairs and record per-step transitions.
# Usage: bash scripts/10_record_expert_traces.sh <episodes> <seed>
#

set -euo pipefail

PROJECT_ROOT="/mnt/afs/orbit_wars"
PYTHON="/mnt/afs/conda_envs/cci_env/bin/python"
LOG_DIR="${PROJECT_ROOT}/logs"
DATA_DIR="${PROJECT_ROOT}/data/traces"

EPISODES="${1:-20}"
SEED="${2:-42}"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="${LOG_DIR}/record_traces_${TIMESTAMP}.log"

echo "=== Orbit Wars Expert Trace Recording ==="
echo "Timestamp: $(date)"
echo "Episodes:  ${EPISODES}"
echo "Seed:      ${SEED}"
echo "Log:       ${LOG_FILE}"
echo ""

mkdir -p "${LOG_DIR}"
mkdir -p "${DATA_DIR}"

# ---- check prerequisites ----
if [ ! -f "${PYTHON}" ]; then
    echo "FATAL: Python not found at ${PYTHON}" >&2
    exit 1
fi

if ! "${PYTHON}" -c "import kaggle_environments" 2>/dev/null; then
    echo "FATAL: kaggle_environments is not installed." >&2
    exit 1
fi

# ---- Match 1: structured_baseline vs random ----
echo "=== Match 1: structured_baseline (P0) vs random (P1) ==="
set +e
"${PYTHON}" -u -m src.traces.record_matches \
    --agent_a structured_baseline \
    --agent_b random \
    --episodes "${EPISODES}" \
    --seed "${SEED}" \
    --output_dir "${DATA_DIR}/baseline_vs_random" \
    >> "${LOG_FILE}" 2>&1
EXIT1=$?
set -e

if [ ${EXIT1} -ne 0 ]; then
    echo "WARNING: Match 1 failed (exit code ${EXIT1}), continuing..." >&2
fi

# ---- Match 2: random vs structured_baseline (swapped) ----
echo "=== Match 2: random (P0) vs structured_baseline (P1) ==="
set +e
"${PYTHON}" -u -m src.traces.record_matches \
    --agent_a random \
    --agent_b structured_baseline \
    --episodes "${EPISODES}" \
    --seed "$((SEED + 1000))" \
    --output_dir "${DATA_DIR}/random_vs_baseline" \
    >> "${LOG_FILE}" 2>&1
EXIT2=$?
set -e

if [ ${EXIT2} -ne 0 ]; then
    echo "WARNING: Match 2 failed (exit code ${EXIT2}), continuing..." >&2
fi

# ---- Match 3: ppo vs random (if checkpoint exists) ----
PPO_CHECKPOINT="${PROJECT_ROOT}/checkpoints/orbit_wars_ppo/ckpt_last.pt"
if [ -f "${PPO_CHECKPOINT}" ]; then
    echo "=== Match 3: ppo (P0) vs random (P1) ==="
    set +e
    PPO_CHECKPOINT="${PPO_CHECKPOINT}" "${PYTHON}" -u -m src.traces.record_matches \
        --agent_a ppo \
        --agent_b random \
        --episodes "${EPISODES}" \
        --seed "$((SEED + 2000))" \
        --output_dir "${DATA_DIR}/ppo_vs_random" \
        >> "${LOG_FILE}" 2>&1
    EXIT3=$?
    set -e
    if [ ${EXIT3} -ne 0 ]; then
        echo "WARNING: Match 3 failed (exit code ${EXIT3}), continuing..." >&2
    fi
else
    echo "=== Match 3: SKIP (no PPO checkpoint at ${PPO_CHECKPOINT}) ==="
fi

echo ""
echo "=== Trace recording complete ==="
echo "Log:  ${LOG_FILE}"
echo "Data: ${DATA_DIR}/"
echo ""
echo "Recorded directories:"
ls -d "${DATA_DIR}"/*/ 2>/dev/null || echo "  (none)"
