#!/bin/bash
# ============================================================================
# Orbit Wars — Agent League Round-Robin
# ============================================================================
# Runs round-robin matches between all configured agents.
# Output:
#   results/league/match_results.csv
#   results/league/winrate_matrix.csv
#   results/league/elo_ratings.csv
#   results/league/league_summary.md
#
# Usage:
#   bash scripts/09_run_agent_league.sh
#   LEAGUE_GAMES=10 bash scripts/09_run_agent_league.sh   # faster smoke league
# ============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
CONDA_ENV="/mnt/afs/conda_envs/cci_env"

export PATH="${CONDA_ENV}/bin:$PATH"
export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/src:${PROJECT_ROOT}/agents:${PYTHONPATH:-}"

LEAGUE_GAMES="${LEAGUE_GAMES:-20}"
RESULTS_DIR="${PROJECT_ROOT}/results/league"
mkdir -p "${RESULTS_DIR}"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="${PROJECT_ROOT}/logs/league_${TIMESTAMP}.log"

echo "==============================================" | tee "$LOG_FILE"
echo "Agent League Round-Robin" | tee -a "$LOG_FILE"
echo "==============================================" | tee -a "$LOG_FILE"
echo "Games per pair: ${LEAGUE_GAMES}" | tee -a "$LOG_FILE"
echo "Results dir:    ${RESULTS_DIR}" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"

# Run league via Python
python3 "${PROJECT_ROOT}/src/league/run_league.py" 2>&1 | tee -a "$LOG_FILE"

echo "" | tee -a "$LOG_FILE"
echo "==============================================" | tee -a "$LOG_FILE"
echo "League complete!" | tee -a "$LOG_FILE"
echo "  Match results:  ${RESULTS_DIR}/match_results.csv" | tee -a "$LOG_FILE"
echo "  Winrate matrix: ${RESULTS_DIR}/winrate_matrix.csv" | tee -a "$LOG_FILE"
echo "  ELO ratings:    ${RESULTS_DIR}/elo_ratings.csv" | tee -a "$LOG_FILE"
echo "  Summary:        ${RESULTS_DIR}/league_summary.md" | tee -a "$LOG_FILE"
echo "==============================================" | tee -a "$LOG_FILE"
