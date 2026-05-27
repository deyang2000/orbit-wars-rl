#!/usr/bin/env python3
"""
Selector threshold search — grid search over rule-based selector parameters.

Searches:
  - early_mid_boundary: neutral_ratio threshold for early→mid transition
  - mid_late_boundary:  neutral_ratio threshold for mid→late transition
  - enable_ow_proto:    whether to use ow_proto as fallback
  - robust_first:       try robust before heuristic in mid/late (vs heuristic first)

Evaluates each config with a small round-robin league and picks the best by
average win rate.

Output:
  threshold_search_results.csv  — one row per config
  best_selector_config.json     — best config found
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

_PROJECT_ROOT = "/mnt/afs/orbit_wars"
sys.path.insert(0, _PROJECT_ROOT)
sys.path.insert(0, f"{_PROJECT_ROOT}/src")
sys.path.insert(0, f"{_PROJECT_ROOT}/agents")


def build_selector(early_mid: float, mid_late: float,
                   enable_ow: bool, robust_first: bool):
    """Build a selector agent function with given thresholds."""
    from src.league.safe_agent import wrap_agent

    _heuristic = None
    _robust = None
    _ow_proto = None

    def _load():
        nonlocal _heuristic, _robust, _ow_proto
        if _heuristic is None:
            from agents.zoo.heuristic_agent import agent as fn
            _heuristic = wrap_agent(fn, "heuristic")
        if _robust is None:
            from agents.zoo.robust_agent import agent as fn
            _robust = wrap_agent(fn, "robust")
        if _ow_proto is None:
            from agents.zoo.ow_proto_agent import agent as fn
            _ow_proto = wrap_agent(fn, "ow_proto")

    def _phase(obs) -> str:
        if isinstance(obs, dict):
            planets = obs.get("planets", [])
        else:
            planets = getattr(obs, "planets", [])
        n_total = len(planets)
        if n_total == 0:
            return "early"
        neutral = sum(1 for p in planets
                      if (p[1] if isinstance(p, (list, tuple)) else getattr(p, "owner", -1)) == -1)
        neutral_ratio = neutral / n_total if n_total > 0 else 1.0
        if neutral_ratio > early_mid:
            return "early"
        elif neutral_ratio > mid_late:
            return "mid"
        else:
            return "late"

    def selector_agent(obs, config=None):
        _load()
        phase = _phase(obs)

        if phase == "early":
            try:
                return _heuristic(obs, config)
            except Exception:
                return []

        # mid or late
        first = _robust if robust_first else _heuristic
        second = _heuristic if robust_first else _robust

        try:
            moves = first(obs, config)
            if moves:
                return moves
        except Exception:
            pass

        try:
            moves = second(obs, config)
            if moves:
                return moves
        except Exception:
            pass

        if enable_ow:
            try:
                moves = _ow_proto(obs, config)
                if moves:
                    return moves
            except Exception:
                pass

        return []

    return selector_agent


def load_opponent_agent(name: str):
    """Load a named opponent agent."""
    from src.league.safe_agent import wrap_agent
    if name == "structured_baseline":
        from agents.structured_baseline_agent import agent as fn
        return fn
    if name == "random":
        from agents.random_agent import agent as fn
        return fn
    if name == "heuristic":
        from agents.zoo.heuristic_agent import agent as fn
        return wrap_agent(fn, "heuristic")
    if name == "robust":
        from agents.zoo.robust_agent import agent as fn
        return wrap_agent(fn, "robust")
    if name == "ow_proto":
        from agents.zoo.ow_proto_agent import agent as fn
        return wrap_agent(fn, "ow_proto")
    raise ValueError(f"Unknown opponent: {name}")


def run_match(agent_a_fn, agent_b_fn, seed: int) -> dict:
    """Run one game, return winner and scores."""
    from kaggle_environments import make

    env = make("orbit_wars",
               configuration={"seed": seed, "randomSeed": seed},
               debug=False)
    env.reset(num_agents=2)
    states = env.step([[], []])

    try:
        for _step in range(550):
            s0 = states[0]
            s1 = states[1]
            status_a = s0.status if hasattr(s0, "status") else s0.get("status", "ACTIVE")
            status_b = s1.status if hasattr(s1, "status") else s1.get("status", "ACTIVE")
            if status_a != "ACTIVE" and status_b != "ACTIVE":
                break

            obs_a = s0.observation if hasattr(s0, "observation") else s0.get("observation", {})
            obs_b = s1.observation if hasattr(s1, "observation") else s1.get("observation", {})

            try:
                moves_a = agent_a_fn(obs_a) if status_a == "ACTIVE" else []
            except Exception:
                moves_a = []
            try:
                moves_b = agent_b_fn(obs_b) if status_b == "ACTIVE" else []
            except Exception:
                moves_b = []

            states = env.step([moves_a, moves_b])
    except Exception:
        pass

    final = env.steps[-1] if env.steps else states
    r0 = float(getattr(final[0], "reward", 0) or 0)
    r1 = float(getattr(final[1], "reward", 0) or 0)

    if r0 > r1:
        winner = "agent_a"
    elif r1 > r0:
        winner = "agent_b"
    else:
        winner = "draw"

    return {"seed": seed, "winner": winner, "score_a": r0, "score_b": r1}


def evaluate_config(selector_fn, opponents: list[str],
                    games_per_opponent: int, base_seed: int) -> dict:
    """Evaluate a selector config against a set of opponents."""
    results = []
    for opp_name in opponents:
        opp_fn = load_opponent_agent(opp_name)
        for g in range(games_per_opponent):
            seed = base_seed + g
            # Alternate sides
            if g % 2 == 0:
                r = run_match(selector_fn, opp_fn, seed)
                w = r["winner"]
                win = 1 if w == "agent_a" else (0.5 if w == "draw" else 0)
            else:
                r = run_match(opp_fn, selector_fn, seed)
                w = r["winner"]
                win = 1 if w == "agent_b" else (0.5 if w == "draw" else 0)
            results.append({"opponent": opp_name, "win": win, **r})

    total = len(results)
    wins = sum(r["win"] for r in results)
    win_rate = wins / total if total > 0 else 0.0
    return {"total_games": total, "wins": wins, "win_rate": round(win_rate, 4),
            "results": results}


def main():
    parser = argparse.ArgumentParser(description="Selector threshold grid search")
    parser.add_argument("--output_dir", required=True,
                        help="Output directory for results")
    parser.add_argument("--games_per_opponent", type=int, default=6,
                        help="Games per opponent for each config")
    parser.add_argument("--base_seed", type=int, default=4200)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Search grid
    early_mid_values = [0.40, 0.50, 0.60]
    mid_late_values = [0.10, 0.15, 0.25]
    enable_ow_values = [True, False]
    robust_first_values = [True, False]

    opponents = ["heuristic", "robust", "ow_proto"]

    all_configs = list(itertools.product(
        early_mid_values, mid_late_values, enable_ow_values, robust_first_values
    ))

    print(f"Total configs to evaluate: {len(all_configs)}")
    print(f"Games per opponent: {args.games_per_opponent}")
    print(f"Opponents: {opponents}")
    print(f"Total games: {len(all_configs) * len(opponents) * args.games_per_opponent}")
    print()

    rows = []
    best_config = None
    best_win_rate = -1.0

    t_start = time.time()
    for idx, (early_mid, mid_late, enable_ow, robust_first) in enumerate(all_configs):
        cfg_label = (
            f"em={early_mid:.2f}_ml={mid_late:.2f}_"
            f"ow={int(enable_ow)}_rf={int(robust_first)}"
        )
        print(f"[{idx+1}/{len(all_configs)}] {cfg_label} ... ", end="", flush=True)

        try:
            selector_fn = build_selector(early_mid, mid_late, enable_ow, robust_first)
            eval_result = evaluate_config(
                selector_fn, opponents, args.games_per_opponent, args.base_seed + idx * 100
            )
        except Exception as e:
            print(f"ERROR: {e}")
            rows.append({
                "early_mid": early_mid, "mid_late": mid_late,
                "enable_ow_proto": enable_ow, "robust_first": robust_first,
                "total_games": 0, "wins": 0, "win_rate": 0.0,
                "error": str(e),
            })
            continue

        win_rate = eval_result["win_rate"]
        elapsed = time.time() - t_start
        print(f"win_rate={win_rate:.3f} ({eval_result['wins']}/{eval_result['total_games']}) "
              f"[{elapsed:.0f}s]")

        rows.append({
            "early_mid": early_mid, "mid_late": mid_late,
            "enable_ow_proto": enable_ow, "robust_first": robust_first,
            "total_games": eval_result["total_games"],
            "wins": eval_result["wins"],
            "win_rate": win_rate,
        })

        if win_rate > best_win_rate:
            best_win_rate = win_rate
            best_config = {
                "early_mid_boundary": early_mid,
                "mid_late_boundary": mid_late,
                "enable_ow_proto": enable_ow,
                "robust_first": robust_first,
                "win_rate": win_rate,
            }

    # Write CSV results
    csv_path = out_dir / "threshold_search_results.csv"
    with open(csv_path, "w") as f:
        f.write("early_mid,mid_late,enable_ow_proto,robust_first,total_games,wins,win_rate\n")
        for row in rows:
            f.write(f"{row['early_mid']},{row['mid_late']},"
                    f"{row['enable_ow_proto']},{row['robust_first']},"
                    f"{row['total_games']},{row['wins']},{row['win_rate']}\n")

    # Write best config
    best_path = out_dir / "best_selector_config.json"
    with open(best_path, "w") as f:
        json.dump(best_config, f, indent=2)
        f.write("\n")

    total_elapsed = time.time() - t_start
    print(f"\nDone in {total_elapsed:.0f}s")
    print(f"Best config: {json.dumps(best_config)}")
    print(f"Results: {csv_path}")
    print(f"Best:    {best_path}")

    # Write status
    status = {
        "status": "success",
        "total_configs": len(all_configs),
        "best_config": best_config,
        "results_csv": str(csv_path),
        "best_config_json": str(best_path),
    }
    with open(out_dir / "status.json", "w") as f:
        json.dump(status, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
