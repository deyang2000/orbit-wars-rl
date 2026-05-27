#!/bin/bash
# ============================================================================
# Orbit Wars — Agent Zoo Smoke Test
# ============================================================================
# Runs each zoo agent vs random_agent for N games.
# Output: results/agent_zoo/smoke_test.csv
#
# Usage:
#   bash scripts/08_smoke_test_agent_zoo.sh
#   SMOKE_N_GAMES=5 bash scripts/08_smoke_test_agent_zoo.sh
# ============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
CONDA_ENV="/mnt/afs/conda_envs/cci_env"

export PATH="${CONDA_ENV}/bin:$PATH"
export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/src:${PROJECT_ROOT}/agents:${PYTHONPATH:-}"

SMOKE_N_GAMES="${SMOKE_N_GAMES:-3}"
RESULTS_DIR="${PROJECT_ROOT}/results/agent_zoo"
mkdir -p "${RESULTS_DIR}"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="${PROJECT_ROOT}/logs/smoke_test_zoo_${TIMESTAMP}.log"

echo "==============================================" | tee "$LOG_FILE"
echo "Agent Zoo Smoke Test" | tee -a "$LOG_FILE"
echo "==============================================" | tee -a "$LOG_FILE"
echo "Games per agent: ${SMOKE_N_GAMES}" | tee -a "$LOG_FILE"
echo "Results dir:     ${RESULTS_DIR}" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"

export SMOKE_N_GAMES

python3 "${PROJECT_ROOT}/src/league/smoke_test_zoo.py" 2>&1 | tee -a "$LOG_FILE"

echo "" | tee -a "$LOG_FILE"
echo "Smoke test complete. Results: ${RESULTS_DIR}/smoke_test.csv" | tee -a "$LOG_FILE"
