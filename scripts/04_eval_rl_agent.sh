#!/bin/bash
#
# 04_eval_rl_agent.sh
# Evaluate a trained PPO agent against random and structured_baseline.
#
# Usage:
#   bash 04_eval_rl_agent.sh [EPISODES] [SEED] [CHECKPOINT]
#

set -euo pipefail

PROJECT_ROOT="/mnt/afs/orbit_wars"
PYTHON="/mnt/afs/conda_envs/cci_env/bin/python"
SRC_DIR="${PROJECT_ROOT}/src"
CONFIG="${PROJECT_ROOT}/src/rl/configs/default.yaml"
RESULTS_DIR="${PROJECT_ROOT}/results"
REPLAY_DIR="${PROJECT_ROOT}/replays"
LOG_DIR="${PROJECT_ROOT}/logs"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

EPISODES="${1:-10}"
SEED_BASE="${2:-100}"
CHECKPOINT="${3:-${PROJECT_ROOT}/checkpoints/orbit_wars_ppo/ckpt_last.pt}"

LOG_FILE="${LOG_DIR}/eval_rl_${TIMESTAMP}.log"

echo "=== Orbit Wars RL Agent Evaluation ==="
echo "Timestamp:  $(date)"
echo "Project:    ${PROJECT_ROOT}"
echo "Python:     ${PYTHON}"
echo "Episodes:   ${EPISODES}"
echo "Seed base:  ${SEED_BASE}"
echo "Checkpoint: ${CHECKPOINT}"
echo "Log:        ${LOG_FILE}"
echo ""

# ---- check prerequisites ----
if [ ! -f "${PYTHON}" ]; then
    echo "FATAL: Python not found at ${PYTHON}" >&2
    exit 1
fi

if [ ! -f "${CHECKPOINT}" ]; then
    echo "FATAL: Checkpoint not found at ${CHECKPOINT}" >&2
    echo "  Train a model first: bash ${PROJECT_ROOT}/scripts/03_train_ppo_smoke.sh" >&2
    exit 1
fi

if [ ! -f "${CONFIG}" ]; then
    echo "FATAL: Config not found at ${CONFIG}" >&2
    exit 1
fi

mkdir -p "${RESULTS_DIR}"
mkdir -p "${REPLAY_DIR}"
mkdir -p "${LOG_DIR}"

# ---- eval vs random ----
echo "[1/${EPISODES}] PPO vs Random ..."
echo ""

set +e
"${PYTHON}" -c "
import sys
sys.path.insert(0, '${PROJECT_ROOT}')
sys.path.insert(0, '${SRC_DIR}')

from rl.eval import run_eval

results = run_eval(
    config_path='${CONFIG}',
    checkpoint_path='${CHECKPOINT}',
    opponent_name='random',
    episodes=${EPISODES},
    seed_base=${SEED_BASE},
    deterministic=True,
    output_csv='${RESULTS_DIR}/rl_eval_random_${TIMESTAMP}.csv',
    save_replay=False,
)
" 2>&1 | tee -a "${LOG_FILE}"

EVAL1_EXIT=${PIPESTATUS[0]}
set -e

if [ ${EVAL1_EXIT} -ne 0 ]; then
    echo "FATAL: Eval vs random failed." >&2
    exit 1
fi

echo ""

# ---- eval vs structured baseline ----
echo "[2/${EPISODES}] PPO vs Structured Baseline ..."
echo ""

set +e
"${PYTHON}" -c "
import sys
sys.path.insert(0, '${PROJECT_ROOT}')
sys.path.insert(0, '${SRC_DIR}')

from rl.eval import run_eval

results = run_eval(
    config_path='${CONFIG}',
    checkpoint_path='${CHECKPOINT}',
    opponent_name='structured_baseline',
    episodes=${EPISODES},
    seed_base=$(( ${SEED_BASE} + 100 )),
    deterministic=True,
    output_csv='${RESULTS_DIR}/rl_eval_structured_${TIMESTAMP}.csv',
    save_replay=True,
    replay_dir='${REPLAY_DIR}',
)
" 2>&1 | tee -a "${LOG_FILE}"

EVAL2_EXIT=${PIPESTATUS[0]}
set -e

if [ ${EVAL2_EXIT} -ne 0 ]; then
    echo "FATAL: Eval vs structured_baseline failed." >&2
    exit 1
fi

echo ""
echo "=== Evaluation Complete ==="
echo "Log:     ${LOG_FILE}"
echo "Results: ${RESULTS_DIR}/"
ls -la "${RESULTS_DIR}/rl_eval_"*"_${TIMESTAMP}.csv" 2>/dev/null || true
