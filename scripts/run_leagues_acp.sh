#!/bin/bash
# ============================================================================
# Orbit Wars — ACP Parallel League Runner
# ============================================================================
# Launches sharded league workers in parallel for faster execution.
# After all workers finish, merges results and generates summaries.
#
# Usage (submit to ACP):
#   bash scripts/run_leagues_acp.sh
#
# Or customize:
#   NUM_WORKERS=8 RUN_DIR=runs/my_run bash scripts/run_leagues_acp.sh
#
# Environment variables:
#   NUM_WORKERS        — number of parallel workers (default: 8)
#   RUN_DIR            — output directory (default: runs/acp_leagues_<timestamp>)
#   PYTHON_BIN         — Python binary (default: /mnt/afs/conda_envs/cci_env/bin/python)
#   LEAGUE_1_CONFIG    — config for first league (default: configs/resource_integration_league.yaml)
#   LEAGUE_2_CONFIG    — config for second league (default: configs/selector_v2_league.yaml)
#   GAMES_PER_PAIR_1   — override games_per_pair for league 1
#   GAMES_PER_PAIR_2   — override games_per_pair for league 2
#   SAVE_REPLAY        — save replay HTML (default: 0)
# ============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

# ---- Config ----
NUM_WORKERS="${NUM_WORKERS:-8}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
RUN_DIR="${RUN_DIR:-runs/acp_leagues_$TIMESTAMP}"
PYTHON_BIN="${PYTHON_BIN:-/mnt/afs/conda_envs/cci_env/bin/python}"

LEAGUE_1_CONFIG="${LEAGUE_1_CONFIG:-configs/resource_integration_league.yaml}"
LEAGUE_2_CONFIG="${LEAGUE_2_CONFIG:-configs/selector_v2_league.yaml}"
LEAGUE_1_NAME="$(basename "$LEAGUE_1_CONFIG" .yaml)"
LEAGUE_2_NAME="$(basename "$LEAGUE_2_CONFIG" .yaml)"

GAMES_PER_PAIR_1="${GAMES_PER_PAIR_1:-}"
GAMES_PER_PAIR_2="${GAMES_PER_PAIR_2:-}"
SAVE_REPLAY="${SAVE_REPLAY:-0}"

echo "============================================"
echo "Orbit Wars — ACP Parallel League Runner"
echo "============================================"
echo "Project:    $PROJECT_ROOT"
echo "Python:     $PYTHON_BIN"
echo "Workers:    $NUM_WORKERS"
echo "Run dir:    $RUN_DIR"
echo ""
echo "League 1:   $LEAGUE_1_NAME ($LEAGUE_1_CONFIG)"
echo "League 2:   $LEAGUE_2_NAME ($LEAGUE_2_CONFIG)"
echo "============================================"

mkdir -p "$RUN_DIR"

# ---- Helper: run a single league with parallel workers ----
run_league_parallel() {
    local config="$1"
    local out_dir="$2"
    local league_name="$3"
    local games_override="${4:-}"

    echo ""
    echo "=== [$league_name] Starting with $NUM_WORKERS workers ==="
    echo "    Config: $config"
    echo "    Output: $out_dir"

    local start_time
    start_time=$(date +%s)

    # Launch workers in background
    local pids=()
    for ((w=0; w<NUM_WORKERS; w++)); do
        (
            export LEAGUE_CONFIG="$config"
            export LEAGUE_OUT_DIR="$out_dir"
            export LEAGUE_WORKER_ID="$w"
            export LEAGUE_NUM_WORKERS="$NUM_WORKERS"
            export LEAGUE_SKIP_SUMMARIZE="1"
            export SAVE_REPLAY="$SAVE_REPLAY"
            if [ -n "$games_override" ]; then
                export LEAGUE_GAMES="$games_override"
            fi
            "$PYTHON_BIN" -m src.league.run_league 2>&1 | sed "s/^/[w${w}] /"
            exit "${PIPESTATUS[0]}"
        ) &
        pids+=($!)
    done

    echo "    Launched ${#pids[@]} workers (PIDs: ${pids[*]})"

    # Wait for all workers
    local failed=0
    for pid in "${pids[@]}"; do
        wait "$pid" || {
            echo "    WARNING: worker PID $pid exited with code $?"
            failed=1
        }
    done

    local end_time
    end_time=$(date +%s)
    local elapsed=$((end_time - start_time))
    echo "    [$league_name] All workers done in ${elapsed}s ($((elapsed/60))m)"

    # ---- Merge worker CSVs and summarize ----
    echo "    [$league_name] Merging worker results..."
    local gpp="${games_override}"
    if [ -z "$gpp" ]; then
        gpp=$("$PYTHON_BIN" -c "import yaml; c=yaml.safe_load(open('$config')); print(c.get('games_per_pair', 0))" 2>/dev/null || echo 0)
    fi
    "$PYTHON_BIN" scripts/merge_league_results.py "$out_dir" --games-per-pair "$gpp"

    if [ $failed -eq 1 ]; then
        echo "    [$league_name] WARNING: Some workers failed. Check output above."
    fi
}

# ---- Run League 1 (resource_integration) ----
run_league_parallel \
    "$LEAGUE_1_CONFIG" \
    "$RUN_DIR/league_$LEAGUE_1_NAME" \
    "$LEAGUE_1_NAME" \
    "$GAMES_PER_PAIR_1"

# ---- Run League 2 (selector_v2) ----
run_league_parallel \
    "$LEAGUE_2_CONFIG" \
    "$RUN_DIR/league_$LEAGUE_2_NAME" \
    "$LEAGUE_2_NAME" \
    "$GAMES_PER_PAIR_2"

# ---- Done ----
echo ""
echo "============================================"
echo "All leagues complete!"
echo "Output: $RUN_DIR"
echo ""
echo "Results:"
find "$RUN_DIR" -name "*.csv" -o -name "*.md" | sort
echo "============================================"
