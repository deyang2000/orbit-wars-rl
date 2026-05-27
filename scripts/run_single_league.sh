#!/bin/bash
# ============================================================================
# Orbit Wars — Single League Runner (CPU-only, multi-worker)
#
# Usage:
#   LEAGUE_CONFIG=configs/comprehensive_league.yaml \
#   LEAGUE_OUT_DIR=runs/my_run/league \
#   NUM_WORKERS=8 bash scripts/run_single_league.sh
#
# Env vars:
#   LEAGUE_CONFIG     — path to YAML config (required)
#   LEAGUE_OUT_DIR    — output directory (required)
#   NUM_WORKERS       — parallel workers (default 8)
#   LEAGUE_GAMES      — override games_per_pair
#   SAVE_REPLAY       — save replay HTML (default 0)
#   PYTHON_BIN        — Python binary
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

NUM_WORKERS="${NUM_WORKERS:-8}"
PYTHON_BIN="${PYTHON_BIN:-/mnt/afs/conda_envs/cci_env/bin/python}"
LEAGUE_CONFIG="${LEAGUE_CONFIG:-}"
LEAGUE_OUT_DIR="${LEAGUE_OUT_DIR:-}"
LEAGUE_GAMES="${LEAGUE_GAMES:-}"
SAVE_REPLAY="${SAVE_REPLAY:-0}"

if [ -z "$LEAGUE_CONFIG" ] || [ -z "$LEAGUE_OUT_DIR" ]; then
    echo "ERROR: LEAGUE_CONFIG and LEAGUE_OUT_DIR must be set"
    echo "Usage: LEAGUE_CONFIG=configs/xxx.yaml LEAGUE_OUT_DIR=runs/xxx bash $0"
    exit 1
fi

if [ ! -f "$LEAGUE_CONFIG" ]; then
    echo "ERROR: config not found: $LEAGUE_CONFIG"
    exit 1
fi

LEAGUE_NAME="$(basename "$LEAGUE_CONFIG" .yaml)"
mkdir -p "$LEAGUE_OUT_DIR"

echo "============================================"
echo "Orbit Wars — Single League Runner"
echo "============================================"
echo "Config:     $LEAGUE_CONFIG"
echo "Output:     $LEAGUE_OUT_DIR"
echo "Workers:    $NUM_WORKERS"
echo "Games:      ${LEAGUE_GAMES:-from config}"
echo "Save replay:$SAVE_REPLAY"
echo "============================================"

export CUDA_VISIBLE_DEVICES=""

start_time=$(date +%s)

# Launch workers
pids=()
for ((w=0; w<NUM_WORKERS; w++)); do
    (
        export LEAGUE_CONFIG="$LEAGUE_CONFIG"
        export LEAGUE_OUT_DIR="$LEAGUE_OUT_DIR"
        export LEAGUE_WORKER_ID="$w"
        export LEAGUE_NUM_WORKERS="$NUM_WORKERS"
        export LEAGUE_SKIP_SUMMARIZE="1"
        export SAVE_REPLAY="$SAVE_REPLAY"
        if [ -n "$LEAGUE_GAMES" ]; then
            export LEAGUE_GAMES="$LEAGUE_GAMES"
        fi
        "$PYTHON_BIN" -m src.league.run_league 2>&1 | sed "s/^/[w${w}] /"
        exit "${PIPESTATUS[0]}"
    ) &
    pids+=($!)
done

echo "Launched ${#pids[@]} workers (PIDs: ${pids[*]})"

# Wait for all
failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || {
        echo "WARNING: worker PID $pid exited with code $?"
        failed=1
    }
done

end_time=$(date +%s)
elapsed=$((end_time - start_time))
echo "All workers done in ${elapsed}s ($((elapsed/60))m)"

# Merge worker CSVs
echo "Merging worker results..."
gpp="${LEAGUE_GAMES:-0}"
if [ -z "$gpp" ] || [ "$gpp" = "0" ]; then
    gpp=$("$PYTHON_BIN" -c "import yaml; c=yaml.safe_load(open('$LEAGUE_CONFIG')); print(c.get('games_per_pair', 0))" 2>/dev/null || echo 0)
fi
"$PYTHON_BIN" scripts/merge_league_results.py "$LEAGUE_OUT_DIR" --games-per-pair "$gpp"

if [ $failed -eq 1 ]; then
    echo "WARNING: Some workers failed. Check output above."
fi

echo ""
echo "League complete: $LEAGUE_OUT_DIR"
ls -la "$LEAGUE_OUT_DIR"/*.csv "$LEAGUE_OUT_DIR"/*.md 2>/dev/null || true
