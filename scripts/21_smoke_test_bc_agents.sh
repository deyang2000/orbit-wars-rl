#!/bin/bash
# Smoke test: each BC agent vs random, 2 games, verify they produce actions.
set -euo pipefail

PROJECT_ROOT="/mnt/afs/orbit_wars"
PYTHON="/mnt/afs/conda_envs/cci_env/bin/python"
RUN_DIR="${1:-/mnt/afs/orbit_wars/runs/single_gpu_sprint_latest}"

echo "=== BC Agent Smoke Test ==="
echo "Run dir: $RUN_DIR"
echo ""

for agent_name in bc_robust bc_heuristic; do
    CKPT="$RUN_DIR/jobs/$agent_name/bc_best.pt"
    echo "--- $agent_name ---"
    echo "  checkpoint: $CKPT"
    if [ -f "$CKPT" ]; then
        echo "  checkpoint: EXISTS ($(du -h "$CKPT" | cut -f1))"
    else
        echo "  checkpoint: MISSING - skip"
        continue
    fi

    "$PYTHON" -u - <<PYEOF
import sys, os
os.chdir("${PROJECT_ROOT}")
sys.path.insert(0, "${PROJECT_ROOT}")
sys.path.insert(0, "${PROJECT_ROOT}/src")
sys.path.insert(0, "${PROJECT_ROOT}/agents")

from agents.bc_agent import make_bc_agent
from kaggle_environments import make

ckpt = "${CKPT}"
agent_fn = make_bc_agent(ckpt)

total_moves = 0
total_steps = 0
crashes = 0

for g in range(2):
    seed = 42 + g * 100
    env = make("orbit_wars", configuration={"seed": seed, "episodeSteps": 500}, debug=False)
    env.reset(num_agents=2)
    states = env.step([[], []])

    game_moves = 0
    for step in range(500):
        obs = states[0].observation
        try:
            moves = agent_fn(obs)
        except Exception as e:
            crashes += 1
            moves = []

        game_moves += len(moves)
        try:
            states = env.step([moves, []])
        except Exception:
            crashes += 1
            break

        s0 = states[0]
        status = s0.status if hasattr(s0, "status") else s0.get("status", "ACTIVE")
        if status != "ACTIVE":
            break

    total_moves += game_moves
    total_steps += step

    final = env.steps[-1] if env.steps else [states[0], states[1]]
    r0 = float(getattr(final[0], "reward", 0) or 0)
    r1 = float(getattr(final[1], "reward", 0) or 0)
    winner = "agent" if r0 > r1 else ("random" if r1 > r0 else "draw")
    print(f"  game {g+1}: moves={game_moves} steps={step} winner={winner} score={r0:.1f} vs {r1:.1f}")

print(f"  total: moves={total_moves} crashes={crashes}")
PYEOF
    echo ""
done

echo "=== Smoke test complete ==="
