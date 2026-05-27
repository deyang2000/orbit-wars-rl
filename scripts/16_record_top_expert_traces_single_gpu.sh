#!/bin/bash
#
# 16_record_top_expert_traces_single_gpu.sh
# Record expert traces from top zoo agents for single-GPU sprint.
# Usage: bash scripts/16_record_top_expert_traces_single_gpu.sh
#
set -euo pipefail

PROJECT_ROOT="/mnt/afs/orbit_wars"
PYTHON="/mnt/afs/conda_envs/cci_env/bin/python"
RUN_DIR="${1:-/mnt/afs/orbit_wars/runs/single_gpu_sprint_latest}"

EPISODES="${SPRINT_EPISODES:-8}"
SEED="${SPRINT_SEED:-42}"

TRACE_DIR="${RUN_DIR}/traces"
mkdir -p "${TRACE_DIR}"

echo "=== Single-GPU Sprint — Phase 1: Record Expert Traces ==="
echo "Run dir:  ${RUN_DIR}"
echo "Episodes: ${EPISODES}"
echo "Seed:     ${SEED}"
echo ""

if [ ! -f "${PYTHON}" ]; then
    echo "FATAL: Python not found at ${PYTHON}" >&2
    exit 1
fi

# Matchups: agent_a vs agent_b
# Format: "agent_a_name agent_b_name output_subdir"
MATCHUPS=(
    "robust heuristic        robust_vs_heuristic"
    "heuristic robust        heuristic_vs_robust"
    "robust ow_proto         robust_vs_ow_proto"
    "heuristic ow_proto      heuristic_vs_ow_proto"
    "robust structured_baseline     robust_vs_baseline"
    "heuristic structured_baseline  heuristic_vs_baseline"
)

TOTAL=$(( ${#MATCHUPS[@]} ))
DONE=0
FAILED=0

for matchup in "${MATCHUPS[@]}"; do
    read -r agent_a agent_b subdir <<< "$matchup"
    DONE=$((DONE + 1))

    echo ""
    echo "=== [${DONE}/${TOTAL}] ${agent_a} vs ${agent_b} ==="

    OUTPUT_DIR="${TRACE_DIR}/${subdir}"
    mkdir -p "${OUTPUT_DIR}"

    set +e
    "${PYTHON}" -u -m src.traces.record_matches \
        --agent_a "${agent_a}" \
        --agent_b "${agent_b}" \
        --episodes "${EPISODES}" \
        --seed "${SEED}" \
        --output_dir "${OUTPUT_DIR}" \
        > "${OUTPUT_DIR}/record.log" 2>&1
    EXIT_CODE=$?
    set -e

    if [ ${EXIT_CODE} -ne 0 ]; then
        echo "  FAILED (exit ${EXIT_CODE})"
        FAILED=$((FAILED + 1))
        tail -5 "${OUTPUT_DIR}/record.log"
    else
        echo "  OK"
        # Show summary
        if [ -f "${OUTPUT_DIR}/summary.json" ]; then
            grep -E '"total_transitions"|"win_rate_a"|"completed"' "${OUTPUT_DIR}/summary.json"
        fi
    fi

    SEED=$((SEED + 100))
done

echo ""
echo "=== Phase 1 complete: ${DONE} matchups, ${FAILED} failed ==="

# Write status
cat > "${TRACE_DIR}/status.json" << STATUSEOF
{
    "phase": "1_traces",
    "completed_at": "$(date -Iseconds)",
    "total_matchups": ${TOTAL},
    "failed": ${FAILED},
    "episodes_per_matchup": ${EPISODES}
}
STATUSEOF
echo "Status: ${TRACE_DIR}/status.json"
