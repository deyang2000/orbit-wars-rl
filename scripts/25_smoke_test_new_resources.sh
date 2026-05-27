#!/bin/bash
# Smoke test for new resource harvest agents
# Tests: lb1224_agent, v25_agent, tactical_fleet_agent
# Each vs random (5 games) and vs structured (5 games)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PYTHON="/mnt/afs/conda_envs/cci_env/bin/python"

RUN_DIR="$PROJECT_ROOT/runs/resource_integration_20260526_070352"
mkdir -p "$RUN_DIR"

SMOKE_CSV="$RUN_DIR/smoke_new_resources.csv"
SMOKE_MD="$RUN_DIR/smoke_new_resources_summary.md"
TMP_SCRIPT="$RUN_DIR/_smoke_runner.py"

echo "=== Resource Harvest Smoke Test ==="
echo "Run dir: $RUN_DIR"
echo "Started at: $(date)"
echo ""

# Write CSV header
echo "agent,opponent,games,wins,losses,draws,winrate,avg_steps,errors" > "$SMOKE_CSV"

# ---------------------------------------------------------------------------
# Python runner script (single file, avoids quoting issues)
# ---------------------------------------------------------------------------
cat > "$TMP_SCRIPT" << 'PYEOF'
import sys, json, traceback
sys.path.insert(0, "/mnt/afs/orbit_wars")
sys.path.insert(0, "/mnt/afs/orbit_wars/src")
sys.path.insert(0, "/mnt/afs/orbit_wars/agents")

from kaggle_environments import make

def run_one(agent_module, opponent_spec, seed):
    """Run one game. Returns dict with result, steps, error."""
    try:
        mod = __import__(agent_module, fromlist=["agent"])
        fn = mod.agent
        env = make("orbit_wars", configuration={"seed": seed, "episodeSteps": 500})
        result = env.run([fn, opponent_spec])
        steps = len(result)
        p0_reward = result[-1][0].get("reward", 0) if result else 0
        p1_reward = result[-1][1].get("reward", 0) if result else 0
        if p0_reward > p1_reward:
            outcome = "win"
        elif p0_reward < p1_reward:
            outcome = "loss"
        else:
            outcome = "draw"
        return {"result": outcome, "steps": steps, "error": None}
    except Exception as e:
        return {"result": "error", "steps": 0, "error": f"{type(e).__name__}: {e}"}

def run_batch(agent_name, agent_module, opponent_spec, num_games):
    wins = losses = draws = errors = total_steps = 0
    for seed in range(1, num_games + 1):
        r = run_one(agent_module, opponent_spec, seed)
        if r["result"] == "win":
            wins += 1
        elif r["result"] == "loss":
            losses += 1
        elif r["result"] == "draw":
            draws += 1
        else:
            errors += 1
        total_steps += r["steps"]
        detail = r["result"]
        if r["error"]:
            detail += f" ({r['error'][:80]})"
        print(f"  game {seed}: {detail}", flush=True)

    total = wins + losses + draws + errors
    wr = round(wins / total, 3) if total > 0 else 0.0
    avg_steps = total_steps // total if total > 0 else 0
    line = f"{agent_name},{opponent_spec},{total},{wins},{losses},{draws},{wr},{avg_steps},{errors}"
    print(f"  Result: {wins}W / {losses}L / {draws}D / {errors}E (wr={wr})")
    print("", flush=True)
    return line

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True)
    p.add_argument("--agent-name", required=True)
    p.add_argument("--agent-module", required=True)
    p.add_argument("--opponent", required=True)
    p.add_argument("--games", type=int, default=5)
    args = p.parse_args()

    line = run_batch(args.agent_name, args.agent_module, args.opponent, args.games)
    with open(args.csv, "a") as f:
        f.write(line + "\n")
PYEOF

# ---------------------------------------------------------------------------
# Run all batches
# ---------------------------------------------------------------------------
NUM_GAMES=5

echo "--- lb1224_agent vs random ---"
$PYTHON "$TMP_SCRIPT" --csv "$SMOKE_CSV" --agent-name "lb1224_agent" \
    --agent-module "agents.zoo.lb1224_agent" --opponent "random" --games $NUM_GAMES

echo "--- v25_agent vs random ---"
$PYTHON "$TMP_SCRIPT" --csv "$SMOKE_CSV" --agent-name "v25_agent" \
    --agent-module "agents.zoo.v25_agent" --opponent "random" --games $NUM_GAMES

echo "--- tactical_fleet vs random ---"
$PYTHON "$TMP_SCRIPT" --csv "$SMOKE_CSV" --agent-name "tactical_fleet" \
    --agent-module "agents.zoo.tactical_fleet_agent" --opponent "random" --games $NUM_GAMES

echo "--- lb1224_agent vs structured ---"
$PYTHON "$TMP_SCRIPT" --csv "$SMOKE_CSV" --agent-name "lb1224_agent" \
    --agent-module "agents.zoo.lb1224_agent" --opponent "structured_baseline_agent" --games $NUM_GAMES

echo "--- v25_agent vs structured ---"
$PYTHON "$TMP_SCRIPT" --csv "$SMOKE_CSV" --agent-name "v25_agent" \
    --agent-module "agents.zoo.v25_agent" --opponent "structured_baseline_agent" --games $NUM_GAMES

echo "--- tactical_fleet vs structured ---"
$PYTHON "$TMP_SCRIPT" --csv "$SMOKE_CSV" --agent-name "tactical_fleet" \
    --agent-module "agents.zoo.tactical_fleet_agent" --opponent "structured_baseline_agent" --games $NUM_GAMES

# ---------------------------------------------------------------------------
# Generate summary
# ---------------------------------------------------------------------------
cat > "$SMOKE_MD" << HEADER
# New Resource Smoke Test Summary

**Date:** $(date +%Y-%m-%d)
**Games per pair:** $NUM_GAMES

## Results

| Agent | Opponent | Games | Wins | Losses | Draws | Winrate | Avg Steps | Errors |
|-------|----------|-------|------|--------|-------|---------|-----------|--------|
HEADER

tail -n +2 "$SMOKE_CSV" | while IFS=, read -r agent opponent games wins losses draws wr avg_steps errs; do
    echo "| $agent | $opponent | $games | $wins | $losses | $draws | $wr | $avg_steps | $errs |" >> "$SMOKE_MD"
done

cat >> "$SMOKE_MD" << 'FOOTER'

## Interpretation

- **lb1224_agent:** Full mission-based agent with 10 mission types + 4-player support
- **v25_agent:** Improved fleet inference using from_planet_id + N-way coordination
- **tactical_fleet_agent:** Orbit-aware targeting + defense-first + sun collision avoidance

Errors > 0 indicate agent compatibility issues that need investigation.
FOOTER

# Clean up
rm -f "$TMP_SCRIPT"

echo "=== Smoke test complete ==="
echo "CSV: $SMOKE_CSV"
echo "Summary: $SMOKE_MD"
