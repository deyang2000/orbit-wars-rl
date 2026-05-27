#!/bin/bash
#
# 19_eval_single_gpu_sprint_league.sh
# Run sprint league evaluating all agents including trained BC models.
#
set -euo pipefail

PROJECT_ROOT="/mnt/afs/orbit_wars"
PYTHON="/mnt/afs/conda_envs/cci_env/bin/python"
RUN_DIR="${1:-/mnt/afs/orbit_wars/runs/single_gpu_sprint_latest}"

JOBS_DIR="${RUN_DIR}/jobs"
EVAL_DIR="${RUN_DIR}/eval/league"
mkdir -p "${EVAL_DIR}"

GAMES="${SPRINT_LEAGUE_GAMES:-8}"

echo "=== Single-GPU Sprint — Phase 5: Sprint League ==="
echo "Games per pair: ${GAMES}"
echo ""

# Build agent list from available jobs + zoo agents
AGENT_LIST="random_agent structured_baseline_agent zoo.robust_agent zoo.heuristic_agent zoo.ow_proto_agent"

# Add BC agents if checkpoints exist
for bc_name in bc_robust bc_heuristic bc_top2 bc_top3; do
    CKPT="${JOBS_DIR}/${bc_name}/bc_best.pt"
    if [ -f "${CKPT}" ]; then
        AGENT_LIST="${AGENT_LIST} ${bc_name}_agent"
        echo "  Adding: ${bc_name}_agent (checkpoint found)"
    else
        echo "  Skip:   ${bc_name}_agent (no checkpoint)"
    fi
done

# Add selector (always available - deterministic)
AGENT_LIST="${AGENT_LIST} selector_agent"
echo "  Adding: selector_agent"

# Add PPO if checkpoint exists
PPO_CKPT="${JOBS_DIR}/ppo_sprint/ckpt_last.pt"
if [ -f "${PPO_CKPT}" ]; then
    AGENT_LIST="${AGENT_LIST} ppo_sprint_agent"
    echo "  Adding: ppo_sprint_agent (checkpoint found)"
else
    echo "  Skip:   ppo_sprint_agent (no checkpoint)"
fi

# Build YAML config for the league
CONFIG_YAML="${EVAL_DIR}/sprint_league_config.yaml"
cat > "${CONFIG_YAML}" << YAMLEOF
games_per_pair: ${GAMES}
agents:
YAMLEOF

for agent in ${AGENT_LIST}; do
    echo "  - ${agent}" >> "${CONFIG_YAML}"
done

cat >> "${CONFIG_YAML}" << YAMLEOF
match:
  games_per_pair: ${GAMES}
  seeds: [42, 123, 456, 789, 1011, 1213, 1415, 1617, 1819, 2021,
          2223, 2425, 2627, 2829, 3031, 3233, 3435, 3637, 3839, 4041]
output:
  match_results: ${EVAL_DIR}/match_results.csv
  winrate_matrix: ${EVAL_DIR}/winrate_matrix.csv
  elo_ratings: ${EVAL_DIR}/elo_ratings.csv
  league_summary: ${EVAL_DIR}/league_summary.md
  replay_dir: ${EVAL_DIR}/replays
YAMLEOF

echo ""
echo "Agent list: ${AGENT_LIST}"
echo "Config: ${CONFIG_YAML}"
echo ""

# Run league
LEAGUE_CONFIG="${CONFIG_YAML}" \
    LEAGUE_GAMES="${GAMES}" \
    LEAGUE_OUT_DIR="${EVAL_DIR}" \
    LEAGUE_RESUME=0 \
    SAVE_REPLAY=0 \
    "${PYTHON}" -u "${PROJECT_ROOT}/src/league/run_league.py"

echo ""
echo "=== Phase 5 complete ==="
echo "Results: ${EVAL_DIR}/league_summary.md"

# Show rankings if available
if [ -f "${EVAL_DIR}/league_summary.md" ]; then
    echo ""
    grep -A 20 "ELO Rankings" "${EVAL_DIR}/league_summary.md" | head -25
fi
