"""G3 Quick Diagnostic — head-to-head matches with full telemetry.

Runs G3 vs each key opponent N times. Collects:
- Win/loss/draw per opponent
- Crash rate, invalid moves, empty actions, fallback usage
- Expert choice distribution (which expert's actions were selected)
"""

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = "/mnt/afs/orbit_wars"
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, f"{PROJECT_ROOT}/src")

from kaggle_environments import make
from src.league.safe_agent import wrap_agent

# --- Opponents to test ---
# Agent spec -> import module
OPPONENTS = {
    "marco_dg_v3": "agents.zoo.marco_dg_v3_agent",
    "launch_safety": "agents.zoo.launch_safety_agent",
    "lb1224": "agents.zoo.lb1224_agent",
    "heuristic": "agents.zoo.heuristic_agent",
    "robust": "agents.zoo.robust_agent",
    "random": "agents.random_agent",
    "structured_baseline": "agents.structured_baseline_agent",
}

GAMES_PER_OPPONENT = 10  # per side = 20 per opponent
TOTAL_GAMES = len(OPPONENTS) * GAMES_PER_OPPONENT * 2


def load_agent(spec, module_path):
    import importlib
    mod = importlib.import_module(module_path)
    fn = getattr(mod, "agent", None)
    if fn is None:
        raise ValueError(f"No agent() in {module_path}")
    return wrap_agent(fn, spec)


def play_match(agent0_fn, agent1_fn, seed=0):
    """Play one match. Returns (result_dict, steps)."""
    env = make("orbit_wars", debug=True)
    env.reset(2)

    steps = 0
    for _ in range(500):
        states = env.state
        if all(s.get("status", "") == "DONE" for s in states):
            break
        obs0 = states[0]["observation"]
        obs1 = states[1]["observation"]
        cfg = env.configuration

        a0 = agent0_fn(obs0, cfg)
        a1 = agent1_fn(obs1, cfg)
        env.step([a0 if isinstance(a0, list) else [], a1 if isinstance(a1, list) else []])
        steps += 1

    reward0 = env.state[0].get("reward", 0)
    reward1 = env.state[1].get("reward", 0)

    stats0 = agent0_fn.get_stats()
    stats1 = agent1_fn.get_stats()

    return {
        "reward0": reward0,
        "reward1": reward1,
        "steps": steps,
        "stats0": stats0,
        "stats1": stats1,
    }


def run_diagnostic():
    from agents.g3_agent import agent, get_telemetry

    # Import telemetry module for per-game reset
    import agents.g3_agent as g3_mod
    import src.g3.telemetry as telem_mod

    results = {}
    all_telemetry = []

    for opp_name, opp_module in OPPONENTS.items():
        print(f"\n{'='*50}")
        print(f"G3 vs {opp_name}")
        print(f"{'='*50}")

        opp_fn = load_agent(opp_name, opp_module)
        safe_g3 = wrap_agent(agent, "g3_agent")

        opp_results = []

        for game_idx in range(GAMES_PER_OPPONENT):
            # G3 as player 0
            seed = game_idx
            r = play_match(safe_g3, opp_fn, seed=seed)
            opp_results.append({
                "game": game_idx,
                "side": "p0",
                "reward": r["reward0"],
                "opp_reward": r["reward1"],
                "steps": r["steps"],
                "g3_stats": r["stats0"],
                "g3_invalid": r["stats0"]["total_dropped"],
            })
            status = "WIN" if r["reward0"] > 0 else ("LOSS" if r["reward0"] < 0 else "DRAW")
            print(f"  G3(p0) vs {opp_name}(p1) game{game_idx}: {status} ({r['steps']} steps, inv={r['stats0']['total_dropped']})")

            # G3 as player 1
            safe_g3.reset_episode()
            opp_fn.reset_episode()
            r = play_match(opp_fn, safe_g3, seed=seed + 1000)
            opp_results.append({
                "game": game_idx,
                "side": "p1",
                "reward": r["reward1"],
                "opp_reward": r["reward0"],
                "steps": r["steps"],
                "g3_stats": r["stats1"],
                "g3_invalid": r["stats1"]["total_dropped"],
            })
            status = "WIN" if r["reward1"] > 0 else ("LOSS" if r["reward1"] < 0 else "DRAW")
            print(f"  {opp_name}(p0) vs G3(p1) game{game_idx}: {status} ({r['steps']} steps, inv={r['stats1']['total_dropped']})")

            # Reset G3 telemetry for each game to track per-game expert distribution
            safe_g3.reset_episode()

        results[opp_name] = opp_results

    # Collect aggregate telemetry
    telemetry = get_telemetry()
    print(f"\n{'='*50}")
    print(f"AGGREGATE TELEMETRY")
    print(f"{'='*50}")
    print(json.dumps(telemetry, indent=2))

    # Compute per-opponent summary
    summary = {}
    for opp_name, games in results.items():
        wins = sum(1 for g in games if g["reward"] > 0)
        losses = sum(1 for g in games if g["reward"] < 0)
        draws = sum(1 for g in games if g["reward"] == 0)
        total = len(games)
        total_invalid = sum(g["g3_invalid"] for g in games)
        total_steps = sum(g["steps"] for g in games)

        # Collect step-level telemetry from all games played as each side
        summary[opp_name] = {
            "games": total,
            "wins": wins,
            "losses": losses,
            "draws": draws,
            "win_rate": wins / total,
            "total_invalid": total_invalid,
            "avg_invalid_per_game": total_invalid / total,
            "avg_steps": total_steps / total,
        }
        print(f"\n{opp_name}: {wins}W/{losses}L/{draws}D ({wins/total:.1%}) | "
              f"invalid={total_invalid} avg_inv/game={total_invalid/total:.1f}")

    return results, summary, telemetry


if __name__ == "__main__":
    start = time.time()
    results, summary, telemetry = run_diagnostic()
    elapsed = time.time() - start
    print(f"\nTotal time: {elapsed:.0f}s ({elapsed/60:.1f}min)")

    # Save
    out_dir = Path(PROJECT_ROOT) / "results" / "g3_diagnostic"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    with open(out_dir / "telemetry.json", "w") as f:
        json.dump(telemetry, f, indent=2)
    print(f"Saved to {out_dir}")
