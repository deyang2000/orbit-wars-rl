#!/bin/bash
#
# 17_merge_single_gpu_sprint_traces.sh
# Merge expert traces from multiple matchups into unified datasets.
# Adds winner_weight, safe_action, and per-agent filtering.
#
set -euo pipefail

PROJECT_ROOT="/mnt/afs/orbit_wars"
PYTHON="/mnt/afs/conda_envs/cci_env/bin/python"
RUN_DIR="${1:-/mnt/afs/orbit_wars/runs/single_gpu_sprint_latest}"

TRACE_DIR="${RUN_DIR}/traces"
MERGE_DIR="${RUN_DIR}/data/merged_top_experts"
mkdir -p "${MERGE_DIR}"

echo "=== Single-GPU Sprint — Phase 2: Merge Traces ==="

"${PYTHON}" -u - <<PYEOF
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

TRACE_DIR = Path("${TRACE_DIR}")
MERGE_DIR = Path("${MERGE_DIR}")
PROJECT_ROOT = Path("${PROJECT_ROOT}")

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "agents"))

from src.league.safe_agent import wrap_agent

# Agent loading
def load_agent_fn(name):
    if name == "structured_baseline":
        from agents.structured_baseline_agent import agent as fn
        return fn
    if name == "random":
        from agents.random_agent import agent as fn
        return fn
    zoo_map = {
        "heuristic": "agents.zoo.heuristic_agent",
        "robust": "agents.zoo.robust_agent",
        "ow_proto": "agents.zoo.ow_proto_agent",
    }
    if name in zoo_map:
        mod = __import__(zoo_map[name], fromlist=["agent"])
        return mod.agent
    return None

# Process each trace dir
all_transitions = []
per_agent_transitions = defaultdict(list)
per_agent_winner_transitions = defaultdict(list)
per_agent_loser_transitions = defaultdict(list)

total_raw_invalid = 0
total_safe_actions = 0

for subdir in sorted(TRACE_DIR.iterdir()):
    if not subdir.is_dir():
        continue
    tj_file = subdir / "transitions.jsonl"
    eps_file = subdir / "episodes.csv"
    summary_file = subdir / "summary.json"

    if not tj_file.exists():
        continue

    # Load episodes to get winners
    episode_winners = {}
    if eps_file.exists():
        with open(eps_file) as f:
            header = f.readline().strip().split(",")
            for line in f:
                parts = line.strip().split(",")
                if len(parts) >= 6:
                    ep = int(parts[0])
                    winner = parts[5]
                    episode_winners[ep] = winner

    # Load summary for agent names
    summary = {}
    if summary_file.exists():
        summary = json.loads(open(summary_file).read())

    agent_a = summary.get("agent_a", "unknown")
    agent_b = summary.get("agent_b", "unknown")

    transitions_in_dir = 0
    with open(tj_file) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            t = json.loads(line)
            agent_name = t.get("agent_name", "")
            episode = t.get("episode", 0)
            winner = episode_winners.get(episode, "draw")

            # Assign weight
            if winner == "error":
                weight = 0.0
            elif winner == agent_name:
                weight = 1.0
            elif winner == "draw":
                weight = 0.5
            else:
                weight = 0.2  # loser weight

            t["winner_weight"] = weight
            t["is_winner"] = (winner == agent_name)
            t["matchup"] = f"{agent_a}_vs_{agent_b}"
            t["source_agent"] = agent_name
            t["opponent_agent"] = agent_b if agent_name == agent_a else agent_a

            all_transitions.append(t)
            per_agent_transitions[agent_name].append(t)
            if weight >= 1.0:
                per_agent_winner_transitions[agent_name].append(t)
            elif weight <= 0.2 and winner != "draw":
                per_agent_loser_transitions[agent_name].append(t)

            transitions_in_dir += 1

    print(f"  {subdir.name}: {transitions_in_dir} transitions")

# Write merged transitions
merged_path = MERGE_DIR / "all_transitions.jsonl"
with open(merged_path, "w") as f:
    for t in all_transitions:
        f.write(json.dumps(t) + "\n")

# Write per-agent and per-agent-winner files
agent_stats = {}
for agent_name in sorted(per_agent_transitions):
    trans = per_agent_transitions[agent_name]
    w_trans = per_agent_winner_transitions[agent_name]
    l_trans = per_agent_loser_transitions[agent_name]

    # All transitions for this agent
    agent_file = MERGE_DIR / f"{agent_name}_transitions.jsonl"
    with open(agent_file, "w") as f:
        for t in trans:
            f.write(json.dumps(t) + "\n")

    # Winner transitions only
    if w_trans:
        winner_file = MERGE_DIR / f"{agent_name}_winner_transitions.jsonl"
        with open(winner_file, "w") as f:
            for t in w_trans:
                f.write(json.dumps(t) + "\n")

    # Action class distribution
    action_dist = defaultdict(int)
    for t in trans:
        action_dist[t.get("action_class", "unknown")] += 1

    agent_stats[agent_name] = {
        "total_transitions": len(trans),
        "winner_transitions": len(w_trans),
        "loser_transitions": len(l_trans),
        "action_distribution": dict(action_dist),
    }
    print(f"  {agent_name}: {len(trans)} total, {len(w_trans)} winner, {len(l_trans)} loser")
    for cls, cnt in sorted(action_dist.items()):
        print(f"    {cls}: {cnt}")

# Write merged summary
merged_summary = {
    "total_episodes": len(set(t["episode"] for t in all_transitions)),
    "total_transitions": len(all_transitions),
    "per_agent": agent_stats,
    "matchups_processed": [d.name for d in sorted(TRACE_DIR.iterdir()) if d.is_dir() and (d / "transitions.jsonl").exists()],
}

with open(MERGE_DIR / "merged_summary.json", "w") as f:
    json.dump(merged_summary, f, indent=2)
    f.write("\n")

print(f"\nMerged: {merged_path}")
print(f"Total transitions: {len(all_transitions)}")
print(f"Agents: {list(agent_stats.keys())}")

# Write status
with open(MERGE_DIR / "status.json", "w") as f:
    json.dump({"phase": "2_merge", "completed_at": __import__('datetime').datetime.now().isoformat(),
               "total_transitions": len(all_transitions), "agents": list(agent_stats.keys())}, f, indent=2)
    f.write("\n")
PYEOF

echo ""
echo "=== Phase 2 complete ==="
echo "Merged data: ${MERGE_DIR}"
