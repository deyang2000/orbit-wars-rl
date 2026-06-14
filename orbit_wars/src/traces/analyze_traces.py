"""
Orbit Wars — Trace Analyzer

Reads transitions.jsonl and episodes.csv to produce statistics and a summary report.
"""

from __future__ import annotations
import os as _os
from pathlib import Path as _Path
_ORBIT_WARS_ROOT = _os.environ.get("ORBIT_WARS_ROOT", "")
if not _ORBIT_WARS_ROOT:
    _p = _Path(__file__).resolve().parent
    for _ in range(10):
        if (_p / "CLAUDE.md").exists():
            _ORBIT_WARS_ROOT = str(_p)
            break
        _p = _p.parent
    if not _ORBIT_WARS_ROOT:
        _ORBIT_WARS_ROOT = _os.getcwd()

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def analyze_traces(
    data_dir: str = "",
    output_dir: str = "",
) -> dict[str, Any]:
    if not data_dir:
        data_dir = os.path.join(_ORBIT_WARS_ROOT, "data/traces")
    if not output_dir:
        output_dir = os.path.join(_ORBIT_WARS_ROOT, "results/traces")
    data_path = Path(data_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    transitions_file = data_path / "transitions.jsonl"
    episodes_file = data_path / "episodes.csv"
    summary_file = data_path / "summary.json"

    if not transitions_file.exists():
        print(f"ERROR: transitions.jsonl not found at {transitions_file}")
        return {"error": "transitions.jsonl not found"}

    # Load transitions
    transitions: list[dict[str, Any]] = []
    with open(transitions_file) as f:
        for line in f:
            line = line.strip()
            if line:
                transitions.append(json.loads(line))

    print(f"Loaded {len(transitions)} transitions")

    # Load episodes
    episodes: list[dict[str, Any]] = []
    if episodes_file.exists():
        with open(episodes_file) as f:
            header = None
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if header is None:
                    header = line.split(",")
                    continue
                values = line.split(",")
                episodes.append(dict(zip(header, values)))

    # Load summary if available
    match_summary = {}
    if summary_file.exists():
        with open(summary_file) as f:
            match_summary = json.load(f)

    # ---- Basic stats ----
    all_agents = set()
    agent_wins: dict[str, int] = defaultdict(int)
    agent_games: dict[str, int] = defaultdict(int)
    game_lengths: list[int] = []

    for ep in episodes:
        agent_a = ep.get("agent_a", "unknown")
        agent_b = ep.get("agent_b", "unknown")
        winner = ep.get("winner", "")
        steps = int(ep.get("steps", 0))
        all_agents.add(agent_a)
        all_agents.add(agent_b)
        agent_games[agent_a] += 1
        agent_games[agent_b] += 1
        if winner == agent_a:
            agent_wins[agent_a] += 1
        elif winner == agent_b:
            agent_wins[agent_b] += 1
        if steps > 0:
            game_lengths.append(steps)

    # ---- Action distribution ----
    action_counts: dict[str, Counter] = defaultdict(Counter)
    agent_action_counts: dict[str, Counter] = defaultdict(Counter)
    phase_action_counts: dict[str, dict[str, Counter]] = defaultdict(
        lambda: {"early": Counter(), "mid": Counter(), "late": Counter()}
    )
    invalid_rates: dict[str, dict[str, float]] = {}

    for t in transitions:
        agent = t.get("agent_name", "unknown")
        action_class = t.get("action_class", "unknown")
        step = t.get("step", 0)
        summary = t.get("summary", {})
        game_length = 500  # default
        # Try to get actual game length from episodes
        ep_idx = t.get("episode", 0)
        if ep_idx < len(episodes) and "steps" in episodes[ep_idx]:
            game_length = int(episodes[ep_idx]["steps"])

        action_counts[action_class][agent] += 1
        agent_action_counts[agent][action_class] += 1

        # Phase analysis
        if game_length > 0:
            third = game_length / 3
            if step < third:
                phase = "early"
            elif step < 2 * third:
                phase = "mid"
            else:
                phase = "late"
            phase_action_counts[agent][phase][action_class] += 1

    # Invalid action rate
    for agent in all_agents:
        total = sum(agent_action_counts[agent].values())
        invalid = agent_action_counts[agent].get("invalid", 0) + agent_action_counts[agent].get("unknown", 0)
        invalid_rates[agent] = {
            "total_actions": total,
            "invalid_actions": invalid,
            "invalid_rate": round(invalid / total, 4) if total > 0 else 0.0,
        }

    # ---- Build report ----
    report_lines = []
    report_lines.append("# Orbit Wars Trace Analysis Report\n")

    report_lines.append("## 1. Match Summary\n")
    if match_summary:
        report_lines.append(f"- Agent A: {match_summary.get('agent_a', 'N/A')}")
        report_lines.append(f"- Agent B: {match_summary.get('agent_b', 'N/A')}")
        report_lines.append(f"- Total Episodes: {match_summary.get('total_episodes', 'N/A')}")
        report_lines.append(f"- Completed: {match_summary.get('completed', 'N/A')}")
        report_lines.append(f"- Errors: {match_summary.get('errors', 'N/A')}")
        report_lines.append(f"- Total Transitions: {match_summary.get('total_transitions', 'N/A')}")
        report_lines.append("")

    report_lines.append("## 2. Win Rates\n")
    report_lines.append("| Agent | Games | Wins | Win Rate |")
    report_lines.append("|-------|-------|------|----------|")
    for agent in sorted(all_agents):
        games = agent_games.get(agent, 0)
        wins = agent_wins.get(agent, 0)
        rate = round(wins / games, 3) if games > 0 else 0.0
        report_lines.append(f"| {agent} | {games} | {wins} | {rate} |")
    report_lines.append("")

    report_lines.append("## 3. Average Game Length\n")
    if game_lengths:
        avg_len = sum(game_lengths) / len(game_lengths)
        report_lines.append(f"- Average: {avg_len:.1f} steps")
        report_lines.append(f"- Min: {min(game_lengths)} steps")
        report_lines.append(f"- Max: {max(game_lengths)} steps")
    report_lines.append("")

    report_lines.append("## 4. Overall Action Distribution\n")
    action_classes = ["expand", "attack", "reinforce", "no_op", "invalid", "unknown"]
    report_lines.append("| Action Class | Count | Percentage |")
    report_lines.append("|--------------|-------|------------|")
    total_actions = len(transitions)
    for ac in action_classes:
        count = sum(action_counts[ac].values())
        pct = round(100 * count / total_actions, 2) if total_actions > 0 else 0.0
        report_lines.append(f"| {ac} | {count} | {pct}% |")
    report_lines.append("")

    report_lines.append("## 5. Per-Agent Action Distribution\n")
    for agent in sorted(all_agents):
        report_lines.append(f"### {agent}\n")
        total = sum(agent_action_counts[agent].values())
        report_lines.append("| Action Class | Count | Percentage |")
        report_lines.append("|--------------|-------|------------|")
        for ac in action_classes:
            count = agent_action_counts[agent].get(ac, 0)
            pct = round(100 * count / total, 2) if total > 0 else 0.0
            report_lines.append(f"| {ac} | {count} | {pct}% |")
        report_lines.append("")

    report_lines.append("## 6. Invalid Action Rate\n")
    report_lines.append("| Agent | Total Actions | Invalid | Rate |")
    report_lines.append("|-------|---------------|---------|------|")
    for agent in sorted(all_agents):
        info = invalid_rates.get(agent, {})
        report_lines.append(f"| {agent} | {info.get('total_actions', 0)} | {info.get('invalid_actions', 0)} | {info.get('invalid_rate', 0)} |")
    report_lines.append("")

    report_lines.append("## 7. Action Distribution by Game Phase\n")
    for agent in sorted(all_agents):
        report_lines.append(f"### {agent}\n")
        report_lines.append("| Phase | expand | attack | reinforce | no_op | invalid | unknown |")
        report_lines.append("|-------|--------|--------|-----------|-------|---------|---------|")
        for phase in ["early", "mid", "late"]:
            counts = phase_action_counts.get(agent, {}).get(phase, Counter())
            row = f"| {phase} |"
            for ac in action_classes:
                row += f" {counts.get(ac, 0)} |"
            report_lines.append(row)
        report_lines.append("")

    # Write report
    report_path = output_path / "trace_summary.md"
    with open(report_path, "w") as f:
        f.write("\n".join(report_lines) + "\n")

    # Write stats JSON
    stats = {
        "num_transitions": len(transitions),
        "num_episodes": len(episodes),
        "agents": sorted(all_agents),
        "agent_wins": dict(agent_wins),
        "agent_games": dict(agent_games),
        "win_rates": {a: round(agent_wins.get(a, 0) / max(agent_games.get(a, 1), 1), 4) for a in all_agents},
        "avg_game_length": round(sum(game_lengths) / len(game_lengths), 1) if game_lengths else 0,
        "action_distribution": {ac: dict(action_counts[ac]) for ac in action_classes},
        "invalid_rates": invalid_rates,
    }
    stats_path = output_path / "trace_stats.json"
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
        f.write("\n")

    print(f"Report written to {report_path}")
    print(f"Stats written to {stats_path}")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Orbit Wars expert traces")
    parser.add_argument("--data_dir", default="data/traces")
    parser.add_argument("--output_dir", default="results/traces")
    args = parser.parse_args()

    stats = analyze_traces(args.data_dir, args.output_dir)
    print("\n=== Quick Summary ===")
    print(f"Transitions: {stats.get('num_transitions', 0)}")
    print(f"Episodes:    {stats.get('num_episodes', 0)}")
    if "win_rates" in stats:
        for agent, rate in stats["win_rates"].items():
            print(f"  {agent}: win_rate={rate}")
    if "action_distribution" in stats:
        print("Action Distribution:")
        for ac, counts in stats["action_distribution"].items():
            total_ac = sum(counts.values())
            print(f"  {ac}: {total_ac}")


if __name__ == "__main__":
    main()
