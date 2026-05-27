#!/bin/bash
#
# 05_diagnose_ppo_policy.sh
# Run PPO policy diagnostics: trained vs random-init,
# measure action distribution, invalid rates, fallback usage.
#
# Usage:
#   bash 05_diagnose_ppo_policy.sh [EPISODES] [MODE]
#
# Modes:
#   full      — trained vs random + structured_baseline (default)
#   trained   — trained vs random only
#   random    — random-init vs random only
#   compare   — trained vs random AND random-init vs random (side by side)
#   fallback  — trained vs random WITH structured baseline fallback
#

set -euo pipefail

PROJECT_ROOT="/mnt/afs/orbit_wars"
PYTHON="/mnt/afs/conda_envs/cci_env/bin/python"
SRC_DIR="${PROJECT_ROOT}/src"
CONFIG="${PROJECT_ROOT}/src/rl/configs/default.yaml"
CHECKPOINT="${PROJECT_ROOT}/checkpoints/orbit_wars_ppo/ckpt_last.pt"
RESULTS_DIR="${PROJECT_ROOT}/results/diagnostics"
LOG_DIR="${PROJECT_ROOT}/logs"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

EPISODES="${1:-50}"
MODE="${2:-full}"

LOG_FILE="${LOG_DIR}/diagnose_ppo_${TIMESTAMP}.log"

echo "=== Orbit Wars PPO Policy Diagnostics ==="
echo "Timestamp:  $(date)"
echo "Project:    ${PROJECT_ROOT}"
echo "Episodes:   ${EPISODES}"
echo "Mode:       ${MODE}"
echo "Log:        ${LOG_FILE}"
echo ""

# ---- check prerequisites ----
if [ ! -f "${PYTHON}" ]; then
    echo "FATAL: Python not found at ${PYTHON}" >&2
    exit 1
fi

if [ ! -f "${CONFIG}" ]; then
    echo "FATAL: Config not found at ${CONFIG}" >&2
    exit 1
fi

mkdir -p "${RESULTS_DIR}"
mkdir -p "${LOG_DIR}"

# ---- verify imports ----
"${PYTHON}" -c "
import sys
sys.path.insert(0, '${PROJECT_ROOT}')
sys.path.insert(0, '${SRC_DIR}')
from rl.diagnose_policy import run_diagnostics
print('Diagnostic module OK')
" 2>&1

echo ""

run_diag() {
    local label="$1"
    local checkpoint_flag="$2"
    local opponents="$3"
    local extra_flags="$4"

    echo "=== ${label} ==="
    echo ""

    set +e
    "${PYTHON}" -c "
import sys, json
sys.path.insert(0, '${PROJECT_ROOT}')
sys.path.insert(0, '${SRC_DIR}')

from rl.diagnose_policy import run_diagnostics

summary = run_diagnostics(
    config_path='${CONFIG}',
    checkpoint_path=${checkpoint_flag},
    opponents='${opponents}'.split(','),
    episodes_per_opponent=${EPISODES},
    seed_base=200,
    device_name='auto',
    use_random_init=$([ "${checkpoint_flag}" = "None" ] && echo "True" || echo "False"),
    use_baseline_fallback=${extra_flags},
    output_dir='${RESULTS_DIR}',
)
" 2>&1
    local exit_code=$?
    set -e

    if [ ${exit_code} -ne 0 ]; then
        echo "FATAL: ${label} failed (exit code ${exit_code})" >&2
        return 1
    fi
    echo ""
}

# ---- run diagnostics by mode ----

case "${MODE}" in
    full)
        # Trained PPO vs random + structured_baseline
        run_diag "trained_ppo" "'${CHECKPOINT}'" "random,structured_baseline" "False"
        ;;
    trained)
        run_diag "trained_ppo" "'${CHECKPOINT}'" "random" "False"
        ;;
    random)
        run_diag "random_init" "None" "random" "False"
        ;;
    compare)
        # Side-by-side: trained vs random-init
        run_diag "trained_ppo" "'${CHECKPOINT}'" "random" "False"
        run_diag "random_init" "None" "random" "False"

        # Print comparison
        echo ""
        echo "=== Comparison ==="
        for label in trained_ppo random_init; do
            summary_file="${RESULTS_DIR}/diag_summary_${label}.json"
            if [ -f "${summary_file}" ]; then
                echo "--- ${label} ---"
                "${PYTHON}" -c "
import json
with open('${summary_file}') as f:
    s = json.load(f)
for opp, data in s.get('per_opponent', {}).items():
    print(f\"  vs {opp}: win_rate={data['win_rate']:.2%}  invalid_rate={data['avg_invalid_rate']:.2%}  \")
    ad = data['action_distribution']
    print(f\"    actions: expand={ad['expand']:.2%} attack={ad['attack']:.2%} reinforce={ad['reinforce']:.2%} no_op={ad['no_op']:.2%} invalid={ad['invalid']:.2%}\")
"
            fi
        done
        ;;
    fallback)
        run_diag "trained_ppo_fallback" "'${CHECKPOINT}'" "random" "True"
        ;;
    *)
        echo "FATAL: Unknown mode '${MODE}'. Valid: full, trained, random, compare, fallback" >&2
        exit 1
        ;;
esac

echo ""
echo "=== Diagnostics Complete ==="
echo "Results: ${RESULTS_DIR}/"
ls -la "${RESULTS_DIR}/"diag_* 2>/dev/null || true
echo "Log:     ${LOG_FILE}"
