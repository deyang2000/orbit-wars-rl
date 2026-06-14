"""
Orbit Wars — League Summarizer

Reads match_results.csv and generates:
  - winrate_matrix.csv
  - elo_ratings.csv
  - league_summary.md
  - agent_error_summary.csv
  - invalid_action_summary.csv

Works standalone or called from run_league.py.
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

import csv
import os
import sys
from collections import defaultdict
from pathlib import Path

_ORBIT_WARS_ROOT = _os.environ.get("ORBIT_WARS_ROOT", str(_Path(__file__).resolve().parent.parent))
sys.path.insert(0, PROJECT_ROOT)


def load_match_results(csv_path: Path) -> list[dict]:
    results = []
    if not csv_path.exists():
        return results
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            # Coerce numeric fields
            for k in ("seed", "game_length", "invalid_a", "invalid_b",
                       "raw_invalid_a", "raw_invalid_b",
                       "final_invalid_a", "final_invalid_b"):
                if k in row:
                    row[k] = int(row.get(k, 0) or 0)
            row["crashed"] = row.get("crashed", "False") in ("True", "true", "1", True)
            results.append(row)
    return results


def _inv_field(r: dict) -> tuple[int, int]:
    """Get invalid counts from either old or new field names."""
    a = r.get("final_invalid_a", r.get("invalid_a", 0))
    b = r.get("final_invalid_b", r.get("invalid_b", 0))
    return int(a or 0), int(b or 0)


def compute_elo(results: list[dict], agents: list[str],
                initial: int = 1200, k: int = 32) -> dict[str, float]:
    """Compute ELO from per-game results (one row = one game with 'winner' field).

    For AGGREGATED results (a_wins/b_wins/games), use match-level multi-pass ELO instead.
    """
    ratings = {a: float(initial) for a in agents}
    for r in results:
        a, b = r.get("agent_a", ""), r.get("agent_b", "")
        if a == b or a not in ratings or b not in ratings:
            continue
        ra, rb = ratings[a], ratings[b]
        ea = 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))
        w = r["winner"]
        sa = 1.0 if w == "agent_a" else (0.0 if w == "agent_b" else 0.5)
        ratings[a] = ra + k * (sa - ea)
        ratings[b] = rb + k * ((1.0 - sa) - (1.0 - ea))
    return ratings


def compute_elo_aggregated(match_pairs: list[dict], agents: list[str],
                           initial: int = 1500, k: int = 40, passes: int = 20) -> dict[str, float]:
    """Compute ELO from aggregated match results (a_wins/b_wins/games per pair).

    Uses match-level updates with multi-pass convergence. No intra-match ordering bug.
    """
    ratings = {a: float(initial) for a in agents}
    for _ in range(passes):
        for m in match_pairs:
            a, b = m["agent_a"], m["agent_b"]
            total = m["games"]
            if total == 0:
                continue
            actual = (m["a_wins"] + 0.5 * m.get("draws", 0)) / total
            ea = 1.0 / (1.0 + 10.0 ** ((ratings[b] - ratings[a]) / 400.0))
            ratings[a] += k * (actual - ea)
            ratings[b] += k * ((1.0 - actual) - (1.0 - ea))
    return ratings


def build_winrate_matrix(results: list[dict], agents: list[str]) -> dict[str, dict[str, str]]:
    matrix = {}
    for a in agents:
        matrix[a] = {}
        for b in agents:
            if a == b:
                matrix[a][b] = "-"
            else:
                wins = sum(1 for r in results
                          if r["agent_a"] == a and r["agent_b"] == b and r["winner"] == "agent_a")
                wins += sum(1 for r in results
                           if r["agent_a"] == b and r["agent_b"] == a and r["winner"] == "agent_b")
                total = sum(1 for r in results
                           if (r["agent_a"] == a and r["agent_b"] == b) or
                              (r["agent_a"] == b and r["agent_b"] == a))
                pct = wins / total * 100 if total > 0 else 0.0
                matrix[a][b] = f"{pct:.1f}%"
    return matrix


def generate_error_summary(results: list[dict], agents: list[str], output_path: Path):
    """Generate per-agent error summary CSV."""
    agent_errors: dict[str, dict] = {a: {"crashes": 0, "games": 0, "error_msgs": []} for a in agents}
    for r in results:
        for agent_key, err_key in [("agent_a", "agent_a"), ("agent_b", "agent_b")]:
            a = r.get(agent_key, "")
            if a in agent_errors:
                agent_errors[a]["games"] += 1
                if r.get("crashed"):
                    agent_errors[a]["crashes"] += 1
                    msg = r.get("crash_reason", "")
                    if msg and msg not in agent_errors[a]["error_msgs"]:
                        agent_errors[a]["error_msgs"].append(msg)

    with open(output_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["agent", "games", "crashes", "crash_rate", "unique_error_messages"])
        for a in agents:
            info = agent_errors[a]
            rate = info["crashes"] / info["games"] if info["games"] > 0 else 0.0
            w.writerow([a, info["games"], info["crashes"], f"{rate:.3f}",
                       "; ".join(info["error_msgs"][:5])])


def generate_invalid_summary(results: list[dict], agents: list[str], output_path: Path):
    """Generate per-agent invalid action summary CSV."""
    agent_inv: dict[str, dict] = {a: {"total_invalid": 0, "games": 0, "matches_with_invalid": 0} for a in agents}
    for r in results:
        for agent_key in ["agent_a", "agent_b"]:
            a = r.get(agent_key, "")
            if a not in agent_inv:
                continue
            inv_a, inv_b = _inv_field(r)
            inv = inv_a if agent_key == "agent_a" else inv_b
            agent_inv[a]["games"] += 1
            agent_inv[a]["total_invalid"] += inv
            if inv > 0:
                agent_inv[a]["matches_with_invalid"] += 1

    with open(output_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["agent", "games", "total_invalid_moves", "avg_invalid_per_game",
                    "matches_with_invalid", "invalid_match_rate"])
        for a in agents:
            info = agent_inv[a]
            games = max(info["games"], 1)
            w.writerow([a, info["games"], info["total_invalid"],
                       f"{info['total_invalid'] / games:.2f}",
                       info["matches_with_invalid"],
                       f"{info['matches_with_invalid'] / games:.3f}"])


def generate_summary_md(results: list[dict], agents: list[str],
                         disabled: dict[str, str] | None,
                         games_per_pair: int, output_path: Path):
    elo = compute_elo(results, agents)
    matrix = build_winrate_matrix(results, agents)
    sorted_elo = sorted(elo.items(), key=lambda x: -x[1])

    lines = ["# Orbit Wars — Agent League Summary\n"]
    lines.append(f"**Games analyzed**: {len(results)}\n")
    lines.append(f"**Agents**: {len(agents)}\n")
    lines.append(f"**Games per pair**: {games_per_pair}\n")

    if disabled:
        lines.append("\n## Disabled Agents\n")
        for name, reason in sorted(disabled.items()):
            lines.append(f"- **{name}**: {reason}\n")

    if results:
        lines.append("\n## ELO Rankings\n")
        lines.append("| Rank | Agent | ELO |")
        lines.append("|------|-------|-----|")
        for rank, (a, score) in enumerate(sorted_elo, 1):
            lines.append(f"| {rank} | {a} | {score:.1f} |")

        lines.append("\n## Winrate Matrix\n")
        lines.append("| | " + " | ".join(agents) + " |")
        lines.append("|" + "|".join(["---"] * (len(agents) + 1)) + "|")
        for a in agents:
            row = f"| {a} |"
            for b in agents:
                row += f" {matrix[a][b]} |"
            lines.append(row)

        lines.append("\n## Overall Win Rates\n")
        lines.append("| Agent | Wins | Losses | Draws | Win% |")
        lines.append("|-------|------|--------|-------|------|")
        for a in agents:
            wins = sum(1 for r in results
                       if (r["agent_a"] == a and r["winner"] == "agent_a") or
                          (r["agent_b"] == a and r["winner"] == "agent_b"))
            losses = sum(1 for r in results
                         if (r["agent_a"] == a and r["winner"] == "agent_b") or
                            (r["agent_b"] == a and r["winner"] == "agent_a"))
            draws = sum(1 for r in results
                        if (r["agent_a"] == a or r["agent_b"] == a) and r["winner"] == "draw")
            total = max(wins + losses + draws, 1)
            lines.append(f"| {a} | {wins} | {losses} | {draws} | {wins / total * 100:.1f}% |")

        lines.append("\n## Crashes\n")
        crash_lines = []
        for r in results:
            if r.get("crashed"):
                crash_lines.append(
                    f"- {r['agent_a']} vs {r['agent_b']} seed={r.get('seed','?')}: "
                    f"{r.get('crash_reason', 'unknown')}")
        if crash_lines:
            for c in sorted(set(crash_lines)):
                lines.append(c)
        else:
            lines.append("No crashes recorded.\n")

    lines.append("\n---\n")
    lines.append("*Generated by src/league/summarize_league.py*\n")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def summarize(results: list[dict], agents: list[str],
              disabled: dict[str, str] | None = None,
              games_per_pair: int = 0,
              out_dir: Path | None = None):
    """Called from run_league.py after all matches complete."""
    if out_dir is None:
        out_dir = Path(PROJECT_ROOT) / "results" / "league"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    matrix = build_winrate_matrix(results, agents)
    with open(out_dir / "winrate_matrix.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([""] + agents)
        for a in agents:
            w.writerow([a] + [matrix[a][b] for b in agents])

    elo = compute_elo(results, agents)
    with open(out_dir / "elo_ratings.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["agent", "elo"])
        for a, s in sorted(elo.items(), key=lambda x: -x[1]):
            w.writerow([a, f"{s:.1f}"])

    generate_summary_md(results, agents, disabled or {}, games_per_pair,
                        out_dir / "league_summary.md")
    generate_error_summary(results, agents, out_dir / "agent_error_summary.csv")
    generate_invalid_summary(results, agents, out_dir / "invalid_action_summary.csv")

    # Print top 5
    sorted_elo = sorted(elo.items(), key=lambda x: -x[1])
    print("\n=== RANKINGS ===")
    for rank, (a, score) in enumerate(sorted_elo, 1):
        print(f"  {rank}. {a}: {score:.0f} ELO")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_csv", default=f"{PROJECT_ROOT}/results/league/match_results.csv")
    parser.add_argument("--out_dir", default=f"{PROJECT_ROOT}/results/league")
    args = parser.parse_args()

    csv_path = Path(args.results_csv)
    results = load_match_results(csv_path)
    if not results:
        print(f"No results found at {csv_path}")
        return

    agents = sorted(set(
        list(set(r["agent_a"] for r in results)) +
        list(set(r["agent_b"] for r in results))))
    print(f"Loaded {len(results)} results, {len(agents)} agents")
    summarize(results, agents, out_dir=Path(args.out_dir))


if __name__ == "__main__":
    main()
