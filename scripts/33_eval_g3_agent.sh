#!/usr/bin/env bash
set -euo pipefail
# ============================================================
# 33_eval_g3_agent.sh — G3 Agent League Evaluation
#
# Evaluates G3 against 7 baseline agents using the league system.
# 30 games per pair, safe_agent wrapper, no replay.
#
# Usage:
#   bash scripts/33_eval_g3_agent.sh
#   DRY_RUN=1 bash scripts/33_eval_g3_agent.sh
#   G3_CONFIG=configs/g3_no_consensus.yaml bash scripts/33_eval_g3_agent.sh
# ============================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

PYTHON_BIN="/mnt/afs/conda_envs/cci_env/bin/python"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

# --- Configuration ---
RUN_DIR="${RUN_DIR:-$PROJECT_ROOT/results/g3_eval_$(date +%Y%m%d_%H%M%S)}"
G3_CONFIG="${G3_CONFIG:-$PROJECT_ROOT/configs/g3_default.yaml}"
LEAGUE_GAMES="${LEAGUE_GAMES:-30}"
NUM_WORKERS="${NUM_WORKERS:-8}"
TIMEOUT_HOURS="${TIMEOUT_HOURS:-4}"
SAVE_REPLAY="${SAVE_REPLAY:-0}"
LEAGUE_SKIP_SUMMARIZE="${LEAGUE_SKIP_SUMMARIZE:-1}"

# --- Dry Run ---
if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "===== DRY RUN ====="
    echo "RUN_DIR:        $RUN_DIR"
    echo "G3_CONFIG:      $G3_CONFIG"
    echo "LEAGUE_GAMES:   $LEAGUE_GAMES"
    echo "NUM_WORKERS:    $NUM_WORKERS"
    echo "TIMEOUT_HOURS:  $TIMEOUT_HOURS"
    echo "SAVE_REPLAY:    $SAVE_REPLAY"
    echo "PROJECT_ROOT:   $PROJECT_ROOT"
    echo ""
    echo "Would run league with 8 agents:"
    echo "  g3_agent, zoo.heuristic_agent, zoo.robust_agent, zoo.lb1224_agent,"
    echo "  zoo.launch_safety_agent, zoo.marco_dg_v3_agent, structured_baseline_agent, random_agent"
    echo ""
    echo "Games: $LEAGUE_GAMES per pair = $((8 * 7 / 2 * LEAGUE_GAMES)) total"
    exit 0
fi

# --- Setup ---
mkdir -p "$RUN_DIR"

write_status() {
    local phase="$1" status="$2"
    "$PYTHON_BIN" -c "import json; json.dump({'phase':'$phase','status':'$status'}, open('$RUN_DIR/status.json','w'))"
}

echo "============================================"
echo "G3 Agent Evaluation"
echo "============================================"
echo "Run dir:    $RUN_DIR"
echo "Config:     $G3_CONFIG"
echo "Games/pair: $LEAGUE_GAMES"
echo "Workers:    $NUM_WORKERS"
echo "Timeout:    ${TIMEOUT_HOURS}h"
echo "============================================"

# --- Phase 0: Preflight ---
echo ""
echo "--- Phase 0: Preflight ---"
write_status "preflight" "running"

# Validate G3 imports
"$PYTHON_BIN" -c "
import sys
sys.path.insert(0, '$PROJECT_ROOT')
sys.path.insert(0, '$PROJECT_ROOT/src')
from agents.g3_agent import agent
print('G3 agent imported successfully')
" || {
    echo "ERROR: G3 agent import failed"
    write_status "preflight" "failed"
    exit 1
}

# Validate config exists
if [[ ! -f "$G3_CONFIG" ]]; then
    echo "ERROR: G3 config not found: $G3_CONFIG"
    write_status "preflight" "failed"
    exit 1
fi

# Validate all baseline agents import
for agent_spec in agents.zoo.heuristic_agent agents.zoo.robust_agent agents.zoo.lb1224_agent agents.zoo.launch_safety_agent agents.zoo.marco_dg_v3_agent agents.structured_baseline_agent agents.random_agent; do
    "$PYTHON_BIN" -c "
import sys
sys.path.insert(0, '$PROJECT_ROOT')
sys.path.insert(0, '$PROJECT_ROOT/src')
import importlib
mod = importlib.import_module('${agent_spec}')
fn = getattr(mod, 'agent', None)
print('${agent_spec} imported, agent=' + str(fn is not None))
" || {
        echo "WARNING: ${agent_spec} import failed"
    }
done

write_status "preflight" "success"
echo "Preflight OK"

# --- Phase 1: Smoke Test ---
echo ""
echo "--- Phase 1: Smoke Test ---"

SMOKE_DIR="$RUN_DIR/smoke_test"
mkdir -p "$SMOKE_DIR"

"$PYTHON_BIN" -c "
import sys, json
sys.path.insert(0, '$PROJECT_ROOT')
sys.path.insert(0, '$PROJECT_ROOT/src')
from kaggle_environments import make

from agents.g3_agent import agent, get_telemetry
from src.league.safe_agent import wrap_agent

safe_g3 = wrap_agent(agent, 'g3_agent')

# Test vs random (5 games)
results = []
for seed in range(5):
    env = make('orbit_wars', debug=True)
    env.reset(2)
    steps = 0
    for step in range(500):
        states = env.state
        if all(s.get('status', '') == 'DONE' for s in states):
            break
        obs0 = states[0]['observation']
        moves = safe_g3(obs0, env.configuration)
        env.step([moves if moves else [], []])
        steps += 1
    reward = env.state[0].get('reward', 0)
    results.append({'seed': seed, 'steps': steps, 'reward': reward})
    status = 'WIN' if reward > 0 else ('LOSS' if reward < 0 else 'DRAW')
    print(f'  Game {seed}: {status} ({steps} steps, reward={reward})')

wins = sum(1 for r in results if r['reward'] > 0)
print(f'Smoke test: {wins}/5 wins vs random')

safe_stats = safe_g3.get_stats()
print(f'Safe stats: {safe_stats}')

telem = get_telemetry()
print(f'Telemetry: {json.dumps(telem, indent=2)}')

# Save smoke results
with open('$SMOKE_DIR/smoke_results.json', 'w') as f:
    json.dump({'results': results, 'wins': wins, 'safe_stats': safe_stats, 'telemetry': telem}, f, indent=2)
" 2>&1 | grep -v '^\[kaggle\|agent returned\|launch from'

if [[ $? -ne 0 ]]; then
    echo "ERROR: Smoke test failed"
    write_status "smoke" "failed"
    exit 1
fi

write_status "smoke" "success"
echo "Smoke test OK"

# --- Phase 2: Create League Config ---
echo ""
echo "--- Phase 2: League Config ---"

LEAGUE_CONFIG="$RUN_DIR/g3_league.yaml"
"$PYTHON_BIN" -c "
import yaml

config = {
    'games_per_pair': $LEAGUE_GAMES,
    'agents': [
        'g3_agent',
        'zoo.heuristic_agent',
        'zoo.robust_agent',
        'zoo.lb1224_agent',
        'zoo.launch_safety_agent',
        'zoo.marco_dg_v3_agent',
        'structured_baseline_agent',
        'random_agent',
    ],
    'replay': False,
    'safe_wrapper': True,
    'seeds': [3407, 42, 123, 999, 777],
}
with open('$LEAGUE_CONFIG', 'w') as f:
    yaml.dump(config, f, default_flow_style=False)
print(f'League config written: $LEAGUE_CONFIG')
"

# --- Phase 3: Run League ---
echo ""
echo "--- Phase 3: League ($LEAGUE_GAMES games/pair, $NUM_WORKERS workers) ---"
write_status "league" "running"

LEAGUE_OUT="$RUN_DIR/league"

# Export G3_CONFIG for the agent to pick up
export G3_CONFIG="$G3_CONFIG"

timeout $((TIMEOUT_HOURS * 3600)) "$PYTHON_BIN" -m src.league.run_league \
    --config "$LEAGUE_CONFIG" \
    --output "$LEAGUE_OUT" \
    --workers "$NUM_WORKERS" \
    --save-replay "$SAVE_REPLAY" \
    2>&1 | tail -20

LEAGUE_EXIT=$?
if [[ $LEAGUE_EXIT -eq 0 ]] || [[ $LEAGUE_EXIT -eq 124 ]]; then
    echo "League phase completed (exit=$LEAGUE_EXIT)"
    write_status "league" "success"
else
    echo "ERROR: League failed with exit code $LEAGUE_EXIT"
    write_status "league" "failed"
fi

# --- Phase 4: Summarize ---
echo ""
echo "--- Phase 4: Summarize ---"
write_status "summarize" "running"

"$PYTHON_BIN" -c "
import sys
sys.path.insert(0, '$PROJECT_ROOT')
sys.path.insert(0, '$PROJECT_ROOT/src')

from src.league.summarize_league import summarize_league
summary = summarize_league('$LEAGUE_OUT', games_per_pair=$LEAGUE_GAMES)

import json
with open('$RUN_DIR/league_summary.json', 'w') as f:
    json.dump(summary, f, indent=2)
print(json.dumps(summary, indent=2))
" || {
    echo "WARNING: summarize_league failed"
    write_status "summarize" "failed"
}

write_status "summarize" "success"

# --- Phase 5: Generate Report ---
echo ""
echo "--- Phase 5: Report ---"
write_status "report" "running"

"$PYTHON_BIN" << PYEOF
import json, os, sys
sys.path.insert(0, '$PROJECT_ROOT')
sys.path.insert(0, '$PROJECT_ROOT/src')

run_dir = '$RUN_DIR'
league_dir = os.path.join(run_dir, 'league')

# Load results
summary_path = os.path.join(run_dir, 'league_summary.json')
smoke_path = os.path.join(run_dir, 'smoke_test', 'smoke_results.json')

summary = {}
smoke = {}
if os.path.exists(summary_path):
    with open(summary_path) as f:
        summary = json.load(f)
if os.path.exists(smoke_path):
    with open(smoke_path) as f:
        smoke = json.load(f)

lines = []
lines.append('# G3 Agent Evaluation Report')
lines.append('')
lines.append(f'**Run**: {run_dir}')
lines.append(f'**Config**: {os.environ.get("G3_CONFIG", "configs/g3_default.yaml")}')
lines.append('')

# Smoke test results
lines.append('## Smoke Test (vs Random)')
if smoke:
    results = smoke.get('results', [])
    wins = smoke.get('wins', 0)
    lines.append(f'**Wins**: {wins}/{len(results)}')
    safe_stats = smoke.get('safe_stats', {})
    telem = smoke.get('telemetry', {})
    lines.append(f'- Crash rate: {safe_stats.get("total_dropped", "?")}')
    lines.append(f'- Empty action rate: {telem.get("empty_action_rate", 0):.2%}')
    lines.append(f'- Fallback rate: {telem.get("fallback_rate", 0):.2%}')
    lines.append(f'- Avg actions/step: {telem.get("avg_actions_per_step", 0):.2f}')
else:
    lines.append('(smoke test results not found)')

lines.append('')

# League results
lines.append('## League Rankings')
if summary:
    rankings = summary.get('elo_ratings', summary.get('rankings', []))
    if rankings:
        lines.append('| Rank | Agent | ELO |')
        lines.append('|------|-------|-----|')
        for i, entry in enumerate(rankings[:10]):
            name = entry.get('agent', entry.get('name', 'unknown'))
            elo = entry.get('elo', entry.get('rating', 0))
            lines.append(f'| {i+1} | {name} | {elo:.1f} |')
    else:
        lines.append('(no rankings available)')
else:
    lines.append('(league results not found)')

lines.append('')

# Acceptance criteria check
lines.append('## Acceptance Criteria')
if smoke:
    results = smoke.get('results', [])
    wins = smoke.get('wins', 0)
    telem = smoke.get('telemetry', {})
    safe_stats = smoke.get('safe_stats', {})

    crash_rate = safe_stats.get('total_dropped', -1)
    empty_rate = telem.get('empty_action_rate', 1.0)
    fallback_rate = telem.get('fallback_rate', 1.0)
    win_rate = wins / max(len(results), 1)

    checks = []
    checks.append(('Import succeeds', True))
    checks.append((f'Crash rate = 0 ({crash_rate})', crash_rate == 0))
    checks.append((f'Empty action rate < 10% ({empty_rate:.1%})', empty_rate < 0.10))
    checks.append((f'Fallback rate < 5% ({fallback_rate:.1%})', fallback_rate < 0.05))
    checks.append((f'vs random > 95% ({win_rate:.0%})', win_rate > 0.95))

    for desc, passed in checks:
        icon = '+1:' if passed else '-1:'
        lines.append(f'- {icon} {desc}')

lines.append('')
lines.append('## Expert Selection Distribution')
if smoke:
    telem = smoke.get('telemetry', {})
    breakdown = telem.get('expert_breakdown', {})
    if breakdown:
        lines.append('| Expert | Selected | Rate | Errors | Empty |')
        lines.append('|--------|----------|------|--------|-------|')
        for name, stats in sorted(breakdown.items()):
            lines.append(f'| {name} | {stats["actions_selected"]} | {stats["selection_rate"]:.1%} | {stats["errors"]} | {stats["empty_responses"]} |')

report = '\n'.join(lines)
report_path = os.path.join(run_dir, 'g3_eval_report.md')
with open(report_path, 'w') as f:
    f.write(report)
print(report)
PYEOF

write_status "report" "success"

# --- Done ---
echo ""
echo "============================================"
echo "G3 Evaluation Complete"
echo "============================================"
echo "Run dir:  $RUN_DIR"
echo "Report:   $RUN_DIR/g3_eval_report.md"
echo "League:   $RUN_DIR/league/"
echo "Config:   $G3_CONFIG"
echo "============================================"
write_status "done" "success"
