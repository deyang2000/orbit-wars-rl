#!/bin/bash
#
# 24_overnight_8gpu_selector_sweep.sh
# 8-GPU overnight launcher for selector sweep, league, expert traces,
# expert-id PPO training, and aggregation.
#
# Designed to run INSIDE an 8-GPU container, NOT on a single-GPU instance.
# Each GPU runs an independent job with its own output directory.
#
# Usage:
#   bash scripts/24_overnight_8gpu_selector_sweep.sh
#
# Env vars:
#   OVERNIGHT_DRY_RUN              — set to 1 to print plan without launching
#   OVERNIGHT_TIMEOUT_HOURS        — per-job timeout in hours (default: 8)
#   OVERNIGHT_PPO_TIMEOUT_HOURS    — PPO job timeout in hours (default: 7)
#   OVERNIGHT_SKIP_PPO             — set to 1 to skip GPU4/5/6 PPO training
#   OVERNIGHT_SKIP_TRACES          — set to 1 to skip GPU3 trace recording
#   PPO_EXPERT_ID_MAX_UPDATES      — max PPO updates (default: 2000)
#
set -euo pipefail

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT="/mnt/afs/orbit_wars"
ENV_DIR="/mnt/afs/conda_envs/cci_env"
PYTHON="${ENV_DIR}/bin/python"
RUN_ROOT="/mnt/afs/orbit_wars/runs/overnight_8gpu_selector_$(date +%Y%m%d_%H%M%S)"
TIMEOUT_HOURS="${OVERNIGHT_TIMEOUT_HOURS:-8}"
TIMEOUT_SEC=$((TIMEOUT_HOURS * 3600))
PPO_TIMEOUT_HOURS="${OVERNIGHT_PPO_TIMEOUT_HOURS:-7}"
PPO_TIMEOUT_SEC=$((PPO_TIMEOUT_HOURS * 3600))
PPO_MAX_UPDATES="${PPO_EXPERT_ID_MAX_UPDATES:-2000}"

DRY_RUN="${OVERNIGHT_DRY_RUN:-0}"

# ---------------------------------------------------------------------------
# Dry-run: print plan and exit
# ---------------------------------------------------------------------------
if [ "${DRY_RUN}" = "1" ]; then
    echo "=============================================="
    echo "  DRY RUN — no jobs will be launched"
    echo "=============================================="
    echo ""
    echo "Run root:        ${RUN_ROOT}"
    echo "Create run dir:  mkdir -p ${RUN_ROOT}/jobs"
    echo "Timeout general: ${TIMEOUT_HOURS}h (${TIMEOUT_SEC}s)"
    echo "Timeout PPO:     ${PPO_TIMEOUT_HOURS}h (${PPO_TIMEOUT_SEC}s)"
    echo "PPO max updates: ${PPO_MAX_UPDATES}"
    echo ""
    echo "--- Per-GPU Commands ---"
    echo ""
    echo "[GPU0] selector_threshold_search"
    echo "  Command:  ${PYTHON} -u scripts/24a_selector_threshold_search.py"
    echo "            --output_dir ${RUN_ROOT}/jobs/gpu0_selector_threshold_search"
    echo "            --games_per_opponent 6 --base_seed 4200"
    echo "  Log:      ${RUN_ROOT}/jobs/gpu0_selector_threshold_search/run.log"
    echo "  Status:   ${RUN_ROOT}/jobs/gpu0_selector_threshold_search/status.json"
    echo "  Outputs:  ${RUN_ROOT}/jobs/gpu0_selector_threshold_search/threshold_search_results.csv"
    echo "            ${RUN_ROOT}/jobs/gpu0_selector_threshold_search/best_selector_config.json"
    echo ""
    echo "[GPU1] selector_ablation_league"
    echo "  Command:  cd ${PROJECT_ROOT} && LEAGUE_CONFIG=<yaml> LEAGUE_GAMES=30"
    echo "            LEAGUE_OUT_DIR=${RUN_ROOT}/jobs/gpu1_selector_ablation_league"
    echo "            LEAGUE_RESUME=0 SAVE_REPLAY=0"
    echo "            ${PYTHON} -u src/league/run_league.py"
    echo "  Agents:   7 selector variants + 3 baselines, 30 games/pair"
    echo "  Log:      ${RUN_ROOT}/jobs/gpu1_selector_ablation_league/run.log"
    echo "  Status:   ${RUN_ROOT}/jobs/gpu1_selector_ablation_league/status.json"
    echo "  Outputs:  match_results.csv, winrate_matrix.csv, elo_ratings.csv, league_summary.md"
    echo ""
    echo "[GPU2] top5_high_confidence_league"
    echo "  Command:  cd ${PROJECT_ROOT} && LEAGUE_CONFIG=<yaml> LEAGUE_GAMES=100"
    echo "            LEAGUE_OUT_DIR=${RUN_ROOT}/jobs/gpu2_top5_high_confidence"
    echo "            LEAGUE_RESUME=0 SAVE_REPLAY=0"
    echo "            ${PYTHON} -u src/league/run_league.py"
    echo "  Agents:   zoo.robust_agent, zoo.heuristic_agent, selector_agent,"
    echo "            zoo.ow_proto_agent, structured_baseline_agent"
    echo "  Games:    100 per pair"
    echo "  Log:      ${RUN_ROOT}/jobs/gpu2_top5_high_confidence/run.log"
    echo "  Status:   ${RUN_ROOT}/jobs/gpu2_top5_high_confidence/status.json"
    echo "  Outputs:  match_results.csv, winrate_matrix.csv, elo_ratings.csv,"
    echo "            league_summary.md, confidence_summary.md"
    echo ""
    echo "[GPU3] expert_traces"
    echo "  Command:  6 matchups x 50 episodes each, winner/loser weighted merge"
    echo "  Matchups: robust:heuristic, heuristic:robust, robust:ow_proto,"
    echo "            heuristic:ow_proto, selector:robust, selector:heuristic"
    echo "  Log:      ${RUN_ROOT}/jobs/gpu3_expert_traces/run.log"
    echo "  Status:   ${RUN_ROOT}/jobs/gpu3_expert_traces/status.json"
    echo "  Outputs:  <pair_dir>/transitions.jsonl, merged_traces.jsonl, trace_summary.md"
    if [ "${OVERNIGHT_SKIP_TRACES:-0}" = "1" ]; then
        echo "  ** SKIPPED: OVERNIGHT_SKIP_TRACES=1"
    fi
    echo ""
    for gpu in 4 5 6; do
        case $gpu in
            4) gpu_label="seed0"   ; seed=0 ; lr=1.0 ; ent=1.0 ;;
            5) gpu_label="seed1"   ; seed=1 ; lr=1.0 ; ent=1.0 ;;
            6) gpu_label="conservative" ; seed=2 ; lr=0.5 ; ent=2.0 ;;
        esac
        echo "[GPU${gpu}] ppo_expert_id_${gpu_label}"
        echo "  Command:  ${PYTHON} -u -m src.rl.train_expert_id_ppo"
        echo "            --output_dir ${RUN_ROOT}/jobs/gpu${gpu}_ppo_expert_id_${gpu_label}"
        echo "            --seed ${seed} --lr_scale ${lr} --ent_scale ${ent}"
        echo "            --total_updates ${PPO_MAX_UPDATES}"
        echo "            --checkpoint_every 100 --eval_every 200"
        echo "            --log_file ${RUN_ROOT}/jobs/gpu${gpu}_ppo_expert_id_${gpu_label}/train.log"
        echo "  Timeout:  ${PPO_TIMEOUT_HOURS}h"
        echo "  Log:      ${RUN_ROOT}/jobs/gpu${gpu}_ppo_expert_id_${gpu_label}/run.log"
        echo "  Status:   ${RUN_ROOT}/jobs/gpu${gpu}_ppo_expert_id_${gpu_label}/status.json"
        echo "  Outputs:  checkpoints/expert_id_ppo/expert_id_seed${seed}/ckpt_last.pt"
        if [ "${OVERNIGHT_SKIP_PPO:-0}" = "1" ]; then
            echo "  ** SKIPPED: OVERNIGHT_SKIP_PPO=1"
        fi
        echo ""
    done
    echo "[GPU7] aggregation"
    echo "  Command:  ${PYTHON} -u scripts/24b_overnight_aggregation.py"
    echo "            --run_root ${RUN_ROOT}"
    echo "            --poll_interval 600 --max_polls 44 --initial_sleep 600"
    echo "  Behavior: polls GPU0-6 every 10min, max 7.5h total"
    echo "            generates FINAL dashboard if all done, PARTIAL otherwise"
    echo "  Log:      ${RUN_ROOT}/jobs/gpu7_aggregation/run.log"
    echo "  Status:   ${RUN_ROOT}/jobs/gpu7_aggregation/status.json"
    echo "  Outputs:  overnight_dashboard.html, overnight_summary.md, visualizations/*.png"
    echo ""
    echo "--- Files that would be created ---"
    echo "  ${RUN_ROOT}/env_snapshot.txt"
    echo "  ${RUN_ROOT}/pids.txt"
    echo "  ${RUN_ROOT}/final_status.tsv"
    echo "  ${RUN_ROOT}/overnight_dashboard.html"
    echo "  ${RUN_ROOT}/overnight_summary.md"
    echo "  ${RUN_ROOT}/visualizations/ (elo_bar.png, winrate_matrix.png, ...)"
    echo ""
    echo "Dry run complete. Set OVERNIGHT_DRY_RUN=0 (or unset) to launch."
    exit 0
fi

# ===========================================================================
# PRECEDING: REAL EXECUTION BELOW
# ===========================================================================

echo "=== Overnight 8-GPU Selector Sweep ==="
echo "Run root:   ${RUN_ROOT}"
echo "Timeout:    ${TIMEOUT_HOURS}h per job (PPO: ${PPO_TIMEOUT_HOURS}h)"
echo "PPO max updates: ${PPO_MAX_UPDATES}"
echo "Started:    $(date -Iseconds)"
echo ""

# ---------------------------------------------------------------------------
# Create run directory
# ---------------------------------------------------------------------------
mkdir -p "${RUN_ROOT}"
JOBS_DIR="${RUN_ROOT}/jobs"
mkdir -p "${JOBS_DIR}"

PID_FILE="${RUN_ROOT}/pids.txt"
ENV_FILE="${RUN_ROOT}/env_snapshot.txt"
FINAL_TSV="${RUN_ROOT}/final_status.tsv"
PREFLIGHT_FAILED="${RUN_ROOT}/preflight_failed.txt"
:> "${PID_FILE}"

# ===========================================================================
# Pre-flight checks (failures are FATAL)
# ===========================================================================
echo "=== Pre-flight checks ==="
preflight_ok=true

# 1. nvidia-smi — must see >= 8 GPUs
echo -n "  nvidia-smi: "
if command -v nvidia-smi &>/dev/null; then
    gpu_count=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l)
    if [ "${gpu_count}" -ge 8 ]; then
        echo "OK (${gpu_count} GPUs detected)"
    else
        echo "FAILED — found ${gpu_count} GPU(s), need >= 8"
        preflight_ok=false
    fi
else
    echo "FAILED — nvidia-smi not found"
    preflight_ok=false
fi

# 2. torch import
echo -n "  torch import: "
if "${PYTHON}" -c "import torch; print(f'ok cuda={torch.cuda.is_available()}')" 2>/dev/null; then
    echo "OK"
else
    echo "FAILED"
    preflight_ok=false
fi

# 3. py_compile key scripts
py_compile_files=(
    "scripts/24a_selector_threshold_search.py"
    "scripts/24b_overnight_aggregation.py"
    "agents/selector_variants.py"
    "agents/ppo_expert_selector_agent.py"
    "src/rl/expert_selector_env.py"
    "src/rl/train_expert_id_ppo.py"
)
for f in "${py_compile_files[@]}"; do
    echo -n "  py_compile ${f}: "
    fpath="${PROJECT_ROOT}/${f}"
    if [ ! -f "${fpath}" ]; then
        echo "FAILED — file not found"
        preflight_ok=false
    elif "${PYTHON}" -m py_compile "${fpath}" 2>/dev/null; then
        echo "OK"
    else
        echo "FAILED — syntax error"
        preflight_ok=false
    fi
done

# 4. /mnt/afs/orbit_wars writable
echo -n "  project root writable: "
if [ -w "${PROJECT_ROOT}" ]; then
    echo "OK"
else
    echo "FAILED"
    preflight_ok=false
fi

# 5. zoo agents importable
echo -n "  zoo agents import: "
if "${PYTHON}" -c "
import sys
sys.path.insert(0, '${PROJECT_ROOT}')
sys.path.insert(0, '${PROJECT_ROOT}/agents')
from agents.zoo.robust_agent import agent as _r
from agents.zoo.heuristic_agent import agent as _h
from agents.zoo.ow_proto_agent import agent as _o
print('ok')
" 2>/dev/null; then
    echo "OK"
else
    echo "FAILED"
    preflight_ok=false
fi

if [ "${preflight_ok}" = false ]; then
    echo ""
    echo "=== PREFLIGHT FAILED ==="
    echo "Check ${PREFLIGHT_FAILED} for details"
    {
        echo "Preflight failed at $(date -Iseconds)"
        echo "Hostname: $(hostname)"
        echo ""
        echo "--- nvidia-smi ---"
        nvidia-smi 2>&1 || echo "(nvidia-smi not available)"
        echo ""
        echo "--- python ---"
        "${PYTHON}" -V 2>&1 || echo "(python not found)"
    } > "${PREFLIGHT_FAILED}"
    exit 1
fi
echo "  All preflight checks passed."
echo ""

# ===========================================================================
# Helpers: status.json with full fields
# ===========================================================================

# write_status  <job_dir> <status> <gpu_id> <job_name> <start_time> [error_message]
write_status() {
    local job_dir="$1"
    local status="$2"
    local gpu_id="$3"
    local job_name="$4"
    local start_time="$5"
    local error_msg="${6:-}"
    local end_time
    end_time=$(date -Iseconds)

    mkdir -p "${job_dir}"
    "${PYTHON}" -c "
import json, sys
json.dump({
    'job_name': sys.argv[1],
    'gpu_id': sys.argv[2],
    'status': sys.argv[3],
    'start_time': sys.argv[4],
    'end_time': sys.argv[5],
    'log_path': sys.argv[6],
    'output_dir': sys.argv[7],
    'command': sys.argv[8],
    'error_message': sys.argv[9],
}, open(sys.argv[10], 'w'), indent=2)
" "${job_name}" "${gpu_id}" "${status}" "${start_time}" "${end_time}" \
  "${job_dir}/run.log" "${job_dir}" "${CMD_SNAPSHOT:-}" "${error_msg}" \
  "${job_dir}/status.json"
}

# launch_job  <gpu_id> <job_name> <command...>
# Runs the command in background with timeout. All output goes to
#   ${JOBS_DIR}/gpu<id>_<job_name>/
launch_job() {
    local gpu_id="$1"
    local job_name="$2"
    local job_timeout_sec="$3"
    shift 3

    local job_dir="${JOBS_DIR}/gpu${gpu_id}_${job_name}"
    local start_time
    start_time=$(date -Iseconds)
    mkdir -p "${job_dir}"

    # Capture command string for status.json (escape for JSON)
    export CMD_SNAPSHOT="$*"
    write_status "${job_dir}" "running" "${gpu_id}" "${job_name}" "${start_time}" ""

    (
        export CUDA_VISIBLE_DEVICES="${gpu_id}"

        timeout "${job_timeout_sec}" bash -lc "$*" \
            > "${job_dir}/run.log" 2>&1
        local exit_code=$?

        if [ ${exit_code} -eq 0 ]; then
            write_status "${job_dir}" "success" "${gpu_id}" "${job_name}" "${start_time}" ""
        elif [ ${exit_code} -eq 124 ]; then
            write_status "${job_dir}" "timeout" "${gpu_id}" "${job_name}" "${start_time}" \
                "killed after timeout (${job_timeout_sec}s)"
        else
            local err_tail
            err_tail=$(tail -3 "${job_dir}/run.log" 2>/dev/null | tr '\n' ' ' | sed 's/"/\\"/g')
            write_status "${job_dir}" "failed" "${gpu_id}" "${job_name}" "${start_time}" \
                "exit=${exit_code}: ${err_tail}"
        fi

        echo "[gpu${gpu_id}] ${job_name} exit=${exit_code}" >&2
    ) &
    local pid=$!
    echo "${pid} ${gpu_id} ${job_name}" >> "${PID_FILE}"
    echo "  [gpu${gpu_id}] ${job_name}  pid=${pid}  dir=${job_dir}"
}

# skip_job  <gpu_id> <job_name> <reason>
skip_job() {
    local gpu_id="$1"
    local job_name="$2"
    local reason="$3"
    local job_dir="${JOBS_DIR}/gpu${gpu_id}_${job_name}"
    local start_time
    start_time=$(date -Iseconds)
    export CMD_SNAPSHOT="(skipped: ${reason})"
    write_status "${job_dir}" "skipped" "${gpu_id}" "${job_name}" "${start_time}" "${reason}"
    echo "  [gpu${gpu_id}] ${job_name}  SKIPPED: ${reason}"
}

# ---------------------------------------------------------------------------
# Record environment snapshot
# ---------------------------------------------------------------------------
echo "=== Recording environment snapshot ==="
{
    echo "=== OVERNIGHT 8-GPU SELECTOR SWEEP ==="
    echo "Timestamp: $(date -Iseconds)"
    echo "Hostname:  $(hostname)"
    echo ""
    echo "--- date ---"
    date
    echo ""
    echo "--- free -h ---"
    free -h
    echo ""
    echo "--- nvidia-smi ---"
    nvidia-smi 2>/dev/null || echo "(nvidia-smi not available)"
    echo ""
    echo "--- python ---"
    "${PYTHON}" -V 2>&1 || echo "(python not found)"
    echo ""
    echo "--- torch ---"
    "${PYTHON}" -c "import torch; print(f'version={torch.__version__} cuda={torch.cuda.is_available()} devices={torch.cuda.device_count()}')" 2>&1 || echo "(torch check failed)"
    echo ""
    echo "--- project state ---"
    echo "PROJECT_ROOT=${PROJECT_ROOT}"
    echo "RUN_ROOT=${RUN_ROOT}"
    echo "PPO_MAX_UPDATES=${PPO_MAX_UPDATES}"
    echo "TIMEOUT_HOURS=${TIMEOUT_HOURS}"
    echo "PPO_TIMEOUT_HOURS=${PPO_TIMEOUT_HOURS}"
} > "${ENV_FILE}" 2>&1
echo "  Snapshot: ${ENV_FILE}"

# ===========================================================================
# GPU0: selector_threshold_search
# ===========================================================================
echo ""
echo "=== GPU0: selector_threshold_search ==="
THRESHOLD_SCRIPT="${PROJECT_ROOT}/scripts/24a_selector_threshold_search.py"
GPU0_DIR="${JOBS_DIR}/gpu0_selector_threshold_search"

if [ -f "${THRESHOLD_SCRIPT}" ]; then
    launch_job 0 "selector_threshold_search" "${TIMEOUT_SEC}" \
        "${PYTHON}" -u "${THRESHOLD_SCRIPT}" \
            --output_dir "${GPU0_DIR}" \
            --games_per_opponent 6 \
            --base_seed 4200
else
    skip_job 0 "selector_threshold_search" "script 24a_selector_threshold_search.py not found"
fi

# ===========================================================================
# GPU1: selector_ablation_league
# ===========================================================================
echo ""
echo "=== GPU1: selector_ablation_league ==="
VARIANTS_MODULE="${PROJECT_ROOT}/agents/selector_variants.py"
GPU1_DIR="${JOBS_DIR}/gpu1_selector_ablation_league"

if [ -f "${VARIANTS_MODULE}" ]; then
    launch_job 1 "selector_ablation_league" "${TIMEOUT_SEC}" \
        bash -lc "
            cd '${PROJECT_ROOT}'
            JOB_DIR='${GPU1_DIR}'
            mkdir -p \"\${JOB_DIR}\"

            CONFIG_YAML=\"\${JOB_DIR}/ablation_config.yaml\"
            cat > \"\${CONFIG_YAML}\" << 'YEOF'
games_per_pair: 30
agents:
  - selector_full
  - selector_no_ow_proto
  - selector_no_heuristic
  - selector_no_robust
  - selector_robust_only
  - selector_heuristic_only
  - selector_robust_heuristic_only
  - structured_baseline_agent
  - zoo.heuristic_agent
  - zoo.robust_agent
match:
  seeds: [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000,
          1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800, 1900, 2000,
          2100, 2200, 2300, 2400, 2500, 2600, 2700, 2800, 2900, 3000]
output:
  match_results: \${JOB_DIR}/match_results.csv
  winrate_matrix: \${JOB_DIR}/winrate_matrix.csv
  elo_ratings: \${JOB_DIR}/elo_ratings.csv
  league_summary: \${JOB_DIR}/league_summary.md
YEOF

            LEAGUE_CONFIG=\"\${CONFIG_YAML}\" \
                LEAGUE_GAMES=30 \
                LEAGUE_OUT_DIR=\"\${JOB_DIR}\" \
                LEAGUE_RESUME=0 \
                SAVE_REPLAY=0 \
                '${PYTHON}' -u '${PROJECT_ROOT}/src/league/run_league.py'
        "
else
    skip_job 1 "selector_ablation_league" "agents/selector_variants.py not found"
fi

# ===========================================================================
# GPU2: top5_high_confidence_league
# ===========================================================================
echo ""
echo "=== GPU2: top5_high_confidence_league ==="
GPU2_DIR="${JOBS_DIR}/gpu2_top5_high_confidence"

launch_job 2 "top5_high_confidence" "${TIMEOUT_SEC}" \
    bash -lc "
        cd '${PROJECT_ROOT}'
        JOB_DIR='${GPU2_DIR}'
        mkdir -p \"\${JOB_DIR}\"

        CONFIG_YAML=\"\${JOB_DIR}/top5_config.yaml\"
        cat > \"\${CONFIG_YAML}\" << 'YEOF'
games_per_pair: 100
agents:
  - zoo.robust_agent
  - zoo.heuristic_agent
  - selector_agent
  - zoo.ow_proto_agent
  - structured_baseline_agent
match:
  seeds: [5001,5002,5003,5004,5005,5006,5007,5008,5009,5010,
          5011,5012,5013,5014,5015,5016,5017,5018,5019,5020,
          5021,5022,5023,5024,5025,5026,5027,5028,5029,5030,
          5031,5032,5033,5034,5035,5036,5037,5038,5039,5040,
          5041,5042,5043,5044,5045,5046,5047,5048,5049,5050,
          5051,5052,5053,5054,5055,5056,5057,5058,5059,5060,
          5061,5062,5063,5064,5065,5066,5067,5068,5069,5070,
          5071,5072,5073,5074,5075,5076,5077,5078,5079,5080,
          5081,5082,5083,5084,5085,5086,5087,5088,5089,5090,
          5091,5092,5093,5094,5095,5096,5097,5098,5099,5100]
output:
  match_results: \${JOB_DIR}/match_results.csv
  winrate_matrix: \${JOB_DIR}/winrate_matrix.csv
  elo_ratings: \${JOB_DIR}/elo_ratings.csv
  league_summary: \${JOB_DIR}/league_summary.md
YEOF

        LEAGUE_CONFIG=\"\${CONFIG_YAML}\" \
            LEAGUE_GAMES=100 \
            LEAGUE_OUT_DIR=\"\${JOB_DIR}\" \
            LEAGUE_RESUME=0 \
            SAVE_REPLAY=0 \
            '${PYTHON}' -u '${PROJECT_ROOT}/src/league/run_league.py'

        # Generate confidence summary
        '${PYTHON}' -u - << 'PYEOF'
import csv, sys
from pathlib import Path
from collections import defaultdict

job_dir = Path('${GPU2_DIR}')
csv_path = job_dir / 'match_results.csv'
if not csv_path.exists():
    print('No match results to summarize')
    sys.exit(0)

results = []
with open(csv_path) as f:
    for row in csv.DictReader(f):
        results.append(row)

agents = sorted(set(r['agent_a'] for r in results) | set(r['agent_b'] for r in results))

pairs = defaultdict(lambda: {'wins_a': 0, 'wins_b': 0, 'draws': 0, 'total': 0})
for r in results:
    a, b = r['agent_a'], r['agent_b']
    key = (a, b) if a < b else (b, a)
    pairs[key]['total'] += 1
    w = r['winner']
    if w == 'agent_a':
        pairs[key]['wins_a' if a == r['agent_a'] else 'wins_b'] += 1
    elif w == 'agent_b':
        pairs[key]['wins_b' if b == r['agent_b'] else 'wins_a'] += 1
    else:
        pairs[key]['draws'] += 1

md = job_dir / 'confidence_summary.md'
with open(md, 'w') as f:
    f.write('# Top-5 High-Confidence League Summary\n\n')
    f.write(f'**Games per pair**: 100\n')
    f.write(f'**Total games**: {len(results)}\n')
    f.write(f'**Agents**: {len(agents)}\n\n')
    f.write('## Pairwise Results\n\n')
    f.write('| Matchup | Agent A Wins | Agent B Wins | Draws | Win Rate A |\n')
    f.write('|---------|-------------|-------------|-------|------------|\n')
    for (a, b), stats in sorted(pairs.items()):
        total = max(stats['total'], 1)
        wr_a = stats['wins_a'] / total * 100
        f.write(f'| {a} vs {b} | {stats[\"wins_a\"]} | {stats[\"wins_b\"]} | {stats[\"draws\"]} | {wr_a:.1f}% |\n')

print(f'Confidence summary: {md}')
PYEOF
    "
echo "  GPU2 job launched"

# ===========================================================================
# GPU3: expert_trace_for_selector
# ===========================================================================
echo ""
echo "=== GPU3: expert_trace_for_selector ==="
GPU3_DIR="${JOBS_DIR}/gpu3_expert_traces"
TRACE_SCRIPT="${PROJECT_ROOT}/src/traces/record_matches.py"

if [ "${OVERNIGHT_SKIP_TRACES:-0}" = "1" ]; then
    skip_job 3 "expert_traces" "OVERNIGHT_SKIP_TRACES=1"
elif [ -f "${TRACE_SCRIPT}" ]; then
    launch_job 3 "expert_traces" "${TIMEOUT_SEC}" \
        bash -lc "
            cd '${PROJECT_ROOT}'
            JOB_DIR='${GPU3_DIR}'
            mkdir -p \"\${JOB_DIR}\"
            TRACE_SCRIPT='${TRACE_SCRIPT}'
            PYTHON='${PYTHON}'

            matchups=(
                'robust:heuristic'
                'heuristic:robust'
                'robust:ow_proto'
                'heuristic:ow_proto'
                'selector:robust'
                'selector:heuristic'
            )

            for pair in \"\${matchups[@]}\"; do
                agent_a=\"\${pair%%:*}\"
                agent_b=\"\${pair##*:}\"
                pair_dir=\"\${JOB_DIR}/\${agent_a}_vs_\${agent_b}\"
                mkdir -p \"\${pair_dir}\"

                echo \"=== Recording: \${agent_a} vs \${agent_b} ===\"
                \${PYTHON} -u \"\${TRACE_SCRIPT}\" \
                    --agent_a \"\${agent_a}\" \
                    --agent_b \"\${agent_b}\" \
                    --episodes 50 \
                    --seed 7000 \
                    --output_dir \"\${pair_dir}\" \
                    --save-raw-observation \
                    || echo \"WARNING: \${agent_a} vs \${agent_b} had errors, continuing...\"
            done

            # Merge traces with winner/loser weighting
            echo '=== Merging traces with weighting ==='
            \${PYTHON} -u - << 'PYEOF'
import json, sys
from pathlib import Path
from collections import defaultdict

job_dir = Path('${GPU3_DIR}')
merged_all = []
summary_parts = []
winner_weight = 1.0
loser_weight = 0.2

for pair_dir in sorted(job_dir.iterdir()):
    if not pair_dir.is_dir():
        continue
    trans_file = pair_dir / 'transitions.jsonl'
    summary_file = pair_dir / 'summary.json'
    if not trans_file.exists():
        continue

    agent_a = ''
    agent_b = ''
    if summary_file.exists():
        with open(summary_file) as f:
            s = json.load(f)
            agent_a = s.get('agent_a', '')
            agent_b = s.get('agent_b', '')
            wins_a = s.get('wins_a', 0)
            wins_b = s.get('wins_b', 0)
            summary_parts.append(f'- {agent_a} vs {agent_b}: {wins_a}-{wins_b} ({s.get(\"draws\",0)} draws)')

    transitions = []
    with open(trans_file) as f:
        for line in f:
            line = line.strip()
            if line:
                transitions.append(json.loads(line))

    weighted = []
    for t in transitions:
        t_agent = t.get('agent_name', '')
        if t_agent == agent_a:
            w = winner_weight if wins_a >= wins_b else loser_weight
        elif t_agent == agent_b:
            w = winner_weight if wins_b >= wins_a else loser_weight
        else:
            w = 0.5
        for _ in range(int(w * 10)):
            weighted.append(t)
    merged_all.extend(weighted)

merged_path = job_dir / 'merged_traces.jsonl'
with open(merged_path, 'w') as f:
    for t in merged_all:
        f.write(json.dumps(t) + '\n')

summary_path = job_dir / 'trace_summary.md'
with open(summary_path, 'w') as f:
    f.write('# Expert Trace Summary\n\n')
    f.write(f'**Total merged transitions**: {len(merged_all)}\n')
    f.write(f'**Weighting**: winner={winner_weight}, loser={loser_weight}\n\n')
    f.write('## Matchup Results\n\n')
    for part in summary_parts:
        f.write(part + '\n')

print(f'Merged: {len(merged_all)} transitions -> {merged_path}')
print(f'Summary: {summary_path}')
PYEOF
        "
else
    skip_job 3 "expert_traces" "src/traces/record_matches.py not found"
fi

# ===========================================================================
# GPU4/5/6: PPO Expert-ID training
# ===========================================================================
EXPERT_PPO_SCRIPT="${PROJECT_ROOT}/src/rl/train_expert_id_ppo.py"

ppo_launch() {
    local gpu_id="$1"
    local label="$2"
    local seed="$3"
    local lr_scale="$4"
    local ent_scale="$5"

    echo ""
    echo "=== GPU${gpu_id}: ppo_expert_id_${label} ==="
    local job_dir="${JOBS_DIR}/gpu${gpu_id}_ppo_expert_id_${label}"

    if [ "${OVERNIGHT_SKIP_PPO:-0}" = "1" ]; then
        skip_job "${gpu_id}" "ppo_expert_id_${label}" "OVERNIGHT_SKIP_PPO=1"
    elif [ -f "${EXPERT_PPO_SCRIPT}" ]; then
        launch_job "${gpu_id}" "ppo_expert_id_${label}" "${PPO_TIMEOUT_SEC}" \
            "${PYTHON}" -u -m src.rl.train_expert_id_ppo \
                --output_dir "${job_dir}" \
                --seed "${seed}" \
                --lr_scale "${lr_scale}" \
                --ent_scale "${ent_scale}" \
                --total_updates "${PPO_MAX_UPDATES}" \
                --checkpoint_every 100 \
                --eval_every 200 \
                --log_file "${job_dir}/train.log"
    else
        skip_job "${gpu_id}" "ppo_expert_id_${label}" "src/rl/train_expert_id_ppo.py not found"
    fi
}

ppo_launch 4 "seed0" 0 1.0 1.0
ppo_launch 5 "seed1" 1 1.0 1.0
ppo_launch 6 "conservative" 2 0.5 2.0

# ===========================================================================
# GPU7: aggregation (polling style)
# ===========================================================================
echo ""
echo "=== GPU7: aggregation ==="
GPU7_DIR="${JOBS_DIR}/gpu7_aggregation"
VIZ_DIR="${RUN_ROOT}/visualizations"
AGG_SCRIPT="${PROJECT_ROOT}/scripts/24b_overnight_aggregation.py"

if [ -f "${AGG_SCRIPT}" ]; then
    launch_job 7 "aggregation" "${TIMEOUT_SEC}" \
        "${PYTHON}" -u "${AGG_SCRIPT}" \
            --run_root "${RUN_ROOT}" \
            --poll_interval 600 \
            --max_polls 44 \
            --initial_sleep 600
else
    skip_job 7 "aggregation" "scripts/24b_overnight_aggregation.py not found"
fi

# ---------------------------------------------------------------------------
# All jobs launched — wait for completion
# ---------------------------------------------------------------------------
echo ""
echo "=== All 8 jobs launched ==="
echo "Waiting for all jobs to finish..."
echo "PID file: ${PID_FILE}"
echo "Run root: ${RUN_ROOT}"
echo ""

wait

# ---------------------------------------------------------------------------
# Final status aggregation
# ---------------------------------------------------------------------------
echo ""
echo "=== Final Status ==="
echo "job,gpu,status" > "${FINAL_TSV}"

for pid_dir in "${JOBS_DIR}"/gpu*_*; do
    [ -d "${pid_dir}" ] || continue
    job_name=$(basename "${pid_dir}")
    gpu_id=$(echo "${job_name}" | grep -oP 'gpu\d+' || echo "?")
    status_file="${pid_dir}/status.json"
    if [ -f "${status_file}" ]; then
        status=$("${PYTHON}" -c "import json; print(json.load(open('${status_file}')).get('status','unknown'))" 2>/dev/null || echo "parse_error")
    else
        status="no_status"
    fi
    echo "${job_name},${gpu_id},${status}" | tee -a "${FINAL_TSV}"
done

echo ""
echo "=== Overnight sweep complete ==="
echo "Run root: ${RUN_ROOT}"
echo "Dashboard: ${RUN_ROOT}/overnight_dashboard.html"
echo "Summary:   ${RUN_ROOT}/overnight_summary.md"
echo "Status:    ${FINAL_TSV}"
