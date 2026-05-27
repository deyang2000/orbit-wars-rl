#!/bin/bash
#
# 02_run_baseline_match.sh
# Run structured baseline agent against random agent for N episodes,
# collect win-rate, average reward, and per-episode replay files.
#

set -euo pipefail

PROJECT_ROOT="/mnt/afs/orbit_wars"
PYTHON="/mnt/afs/conda_envs/cci_env/bin/python"
LOG_DIR="${PROJECT_ROOT}/logs"
REPLAY_DIR="${PROJECT_ROOT}/replays"
AGENTS_DIR="${PROJECT_ROOT}/agents"
BASELINE_AGENT="${AGENTS_DIR}/structured_baseline_agent.py"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

EPISODES="${1:-10}"   # default 10 episodes, override with first argument
SEED_BASE="${2:-42}"  # default seed base

LOG_FILE="${LOG_DIR}/baseline_match_${TIMESTAMP}.log"
SUMMARY_FILE="${LOG_DIR}/baseline_match_${TIMESTAMP}_summary.json"

echo "=== Orbit Wars Baseline Match ==="
echo "Timestamp:  $(date)"
echo "Project:    ${PROJECT_ROOT}"
echo "Python:     ${PYTHON}"
echo "Episodes:   ${EPISODES}"
echo "Seed base:  ${SEED_BASE}"
echo "Log:        ${LOG_FILE}"
echo "Summary:    ${SUMMARY_FILE}"
echo ""

# ---- check prerequisites ----
if [ ! -f "${PYTHON}" ]; then
    echo "FATAL: Python not found at ${PYTHON}" >&2
    exit 1
fi

if ! "${PYTHON}" -c "import kaggle_environments" 2>/dev/null; then
    echo "FATAL: kaggle_environments is not installed." >&2
    exit 1
fi

if [ ! -f "${BASELINE_AGENT}" ]; then
    echo "FATAL: Baseline agent not found at ${BASELINE_AGENT}" >&2
    echo "  Expected: ${BASELINE_AGENT}" >&2
    exit 1
fi

mkdir -p "${LOG_DIR}"
mkdir -p "${REPLAY_DIR}"

# ---- verify agent can be imported ----
echo "[0] Verifying agent import ..."
if ! "${PYTHON}" -c "
import sys; sys.path.insert(0, '${AGENTS_DIR}')
from structured_baseline_agent import agent
print('Agent import OK')
" 2>&1; then
    echo "FATAL: Failed to import structured_baseline_agent" >&2
    exit 1
fi
echo "Agent import OK"
echo ""

# ---- run matches ----
echo "[1] Running ${EPISODES} episodes: baseline (P0) vs random (P1) ..."
echo ""

set +e
"${PYTHON}" -c "
import json, sys, time, os
from kaggle_environments import make

sys.path.insert(0, '${AGENTS_DIR}')
from structured_baseline_agent import agent

episodes = int('${EPISODES}')
seed_base = int('${SEED_BASE}')
results = []

for ep in range(episodes):
    seed = seed_base + ep
    t0 = time.time()
    env = make('orbit_wars', configuration={'seed': seed, 'episodeSteps': 500}, debug=True)
    try:
        env.run([agent, 'random'])
        elapsed = time.time() - t0

        final = env.steps[-1]
        p0 = final[0]
        p1 = final[1]
        outcome = 'win' if p0.reward > p1.reward else ('loss' if p0.reward < p1.reward else 'draw')

        ep_result = {
            'episode': ep,
            'seed': seed,
            'steps': len(env.steps) - 1,
            'elapsed_sec': round(elapsed, 2),
            'p0_reward': int(p0.reward) if p0.reward is not None else 0,
            'p1_reward': int(p1.reward) if p1.reward is not None else 0,
            'outcome': outcome,
        }
        results.append(ep_result)

        # save replay
        replay_path = os.path.join('${REPLAY_DIR}', f'baseline_ep{ep:03d}_seed{seed}.json')
        with open(replay_path, 'w') as f:
            json.dump(env.toJSON(), f)

        print(f\"  ep {ep:3d}  seed={seed:4d}  {outcome:4s}  \" +
              f\"p0={ep_result['p0_reward']:6d}  p1={ep_result['p1_reward']:6d}  \" +
              f\"steps={ep_result['steps']:3d}  time={elapsed:.1f}s\")
    except Exception as e:
        print(f'  ep {ep:3d}  seed={seed:4d}  ERROR: {e}', file=sys.stderr)
        results.append({'episode': ep, 'seed': seed, 'error': str(e)})

# summary
wins = sum(1 for r in results if r.get('outcome') == 'win')
losses = sum(1 for r in results if r.get('outcome') == 'loss')
draws = sum(1 for r in results if r.get('outcome') == 'draw')
errors = sum(1 for r in results if 'error' in r)
valid = [r for r in results if 'error' not in r]
avg_reward = sum(r['p0_reward'] for r in valid) / len(valid) if valid else 0.0
total_time = sum(r.get('elapsed_sec', 0) for r in results)

summary = {
    'timestamp': '${TIMESTAMP}',
    'total_episodes': episodes,
    'completed': len(valid),
    'errors': errors,
    'wins': wins,
    'losses': losses,
    'draws': draws,
    'win_rate': round(wins / len(valid), 4) if valid else 0.0,
    'avg_p0_reward': round(avg_reward, 1),
    'total_time_sec': round(total_time, 1),
}

with open('${SUMMARY_FILE}', 'w') as f:
    json.dump(summary, f, indent=2)
    f.write('\n')

print('')
print(json.dumps(summary, indent=2))
print('SUCCESS', file=sys.stderr)
" > "${LOG_FILE}" 2>&1

EXIT_CODE=$?
set -e

if [ ${EXIT_CODE} -ne 0 ]; then
    echo ""
    echo "FATAL: Baseline match failed (exit code ${EXIT_CODE})." >&2
    echo "  See full log: ${LOG_FILE}" >&2
    echo "--- last 30 lines ---" >&2
    tail -30 "${LOG_FILE}" >&2
    exit 1
fi

echo ""
echo "=== Baseline match complete ==="
echo "Log:     ${LOG_FILE}"
echo "Summary: ${SUMMARY_FILE}"
echo "Replays: ${REPLAY_DIR}/"
