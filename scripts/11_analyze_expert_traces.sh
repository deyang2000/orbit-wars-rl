#!/bin/bash
#
# 11_analyze_expert_traces.sh
# Analyze recorded traces and generate statistics report.
#

set -euo pipefail

PROJECT_ROOT="/mnt/afs/orbit_wars"
PYTHON="/mnt/afs/conda_envs/cci_env/bin/python"
LOG_DIR="${PROJECT_ROOT}/logs"
DATA_DIR="${PROJECT_ROOT}/data/traces"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="${LOG_DIR}/analyze_traces_${TIMESTAMP}.log"

echo "=== Orbit Wars Trace Analysis ==="
echo "Timestamp: $(date)"
echo "Data:      ${DATA_DIR}"
echo "Log:       ${LOG_FILE}"
echo ""

mkdir -p "${LOG_DIR}"

# ---- check prerequisites ----
if [ ! -f "${PYTHON}" ]; then
    echo "FATAL: Python not found at ${PYTHON}" >&2
    exit 1
fi

# ---- Analyze each trace directory ----
set +e
for TRACE_DIR in "${DATA_DIR}"/*/; do
    [ -d "${TRACE_DIR}" ] || continue
    DIRNAME=$(basename "${TRACE_DIR}")
    echo "=== Analyzing: ${DIRNAME} ==="

    "${PYTHON}" -u -m src.traces.analyze_traces \
        --data_dir "${TRACE_DIR}" \
        --output_dir "${PROJECT_ROOT}/results/traces/${DIRNAME}" \
        >> "${LOG_FILE}" 2>&1
done
set -e

# ---- Merge all stats ----
echo ""
echo "=== Merging all trace stats ==="
mkdir -p "${PROJECT_ROOT}/results/traces"

set +e
"${PYTHON}" -u -c "
import json, os, glob
from collections import defaultdict

results_dir = '${PROJECT_ROOT}/results/traces'
all_stats = {}
for stats_file in sorted(glob.glob(f'{results_dir}/*/trace_stats.json')):
    dirname = os.path.basename(os.path.dirname(stats_file))
    with open(stats_file) as f:
        all_stats[dirname] = json.load(f)

# Merge win rates
merged_agent_wins = defaultdict(int)
merged_agent_games = defaultdict(int)
merged_action_dist = defaultdict(lambda: defaultdict(int))
total_transitions = 0

for dirname, stats in all_stats.items():
    for agent, wins in stats.get('agent_wins', {}).items():
        merged_agent_wins[agent] += wins
    for agent, games in stats.get('agent_games', {}).items():
        merged_agent_games[agent] += games
    for ac, counts in stats.get('action_distribution', {}).items():
        for agent, n in counts.items():
            merged_action_dist[ac][agent] += n
    total_transitions += stats.get('num_transitions', 0)

merged = {
    'total_transitions': total_transitions,
    'num_trace_dirs': len(all_stats),
    'trace_dirs': sorted(all_stats.keys()),
    'merged_wins': dict(merged_agent_wins),
    'merged_games': dict(merged_agent_games),
    'merged_win_rates': {a: round(merged_agent_wins[a] / max(merged_agent_games[a], 1), 4) for a in merged_agent_wins},
    'merged_action_distribution': {ac: dict(counts) for ac, counts in merged_action_dist.items()},
}

with open(f'{results_dir}/merged_stats.json', 'w') as f:
    json.dump(merged, f, indent=2)
    f.write('\n')

print(json.dumps(merged, indent=2))
" >> "${LOG_FILE}" 2>&1
EXIT_MERGE=$?
set -e

echo ""
echo "=== Trace analysis complete ==="
echo "Log:     ${LOG_FILE}"
echo "Results: ${PROJECT_ROOT}/results/traces/"
echo ""
echo "Reports:"
find "${PROJECT_ROOT}/results/traces" -name "trace_summary.md" 2>/dev/null || echo "  (none)"

if [ ${EXIT_MERGE} -ne 0 ]; then
    echo "WARNING: Merge step had issues (exit ${EXIT_MERGE}), but analysis is done."
fi
