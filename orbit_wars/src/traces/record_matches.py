"""
Orbit Wars — Expert Trace Recorder

Records step-by-step transitions from matches between two agents.
Output: transitions.jsonl, episodes.csv, summary.json

Usage:
  python src/traces/record_matches.py --agent_a structured_baseline --agent_b random --episodes 20 --seed 42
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
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_ORBIT_WARS_ROOT = _os.environ.get("ORBIT_WARS_ROOT", str(_Path(__file__).resolve().parent.parent))
if _ORBIT_WARS_ROOT not in sys.path:
    sys.path.insert(0, _ORBIT_WARS_ROOT)
if f"{_ORBIT_WARS_ROOT}/src" not in sys.path:
    sys.path.insert(0, f"{_ORBIT_WARS_ROOT}/src")
if f"{_ORBIT_WARS_ROOT}/agents" not in sys.path:
    sys.path.insert(0, f"{_ORBIT_WARS_ROOT}/agents")

from rl.config import EnvConfig
from rl.features import encode_turn, self_feature_dim, candidate_feature_dim, global_feature_dim
from rl.game_types import parse_observation

# ---------------------------------------------------------------------------
# Agent loading
# ---------------------------------------------------------------------------

_AGENT_REGISTRY: dict[str, Any] = {}


def _load_agent(name: str) -> Any:
    """Load an agent function by name. Supports built-in names and file paths."""
    if name in _AGENT_REGISTRY:
        return _AGENT_REGISTRY[name]

    builtin = {"random", "structured_baseline", "ppo"}
    if name == "structured_baseline":
        from structured_baseline_agent import agent
        _AGENT_REGISTRY[name] = agent
        return agent
    if name == "ppo":
        from ppo_agent import agent
        _AGENT_REGISTRY[name] = agent
        return agent
    if name == "random":
        from random_agent import agent as random_agent_fn
        _AGENT_REGISTRY[name] = random_agent_fn
        return random_agent_fn

    # Try loading from zoo (but don't depend on it being there)
    zoo_map = {
        "heuristic": "agents.zoo.heuristic_agent",
        "robust": "agents.zoo.robust_agent",
        "domination": "agents.zoo.domination_agent",
        "omega": "agents.zoo.omega_agent",
        "ow_proto": "agents.zoo.ow_proto_agent",
        "agent_iteration": "agents.zoo.agent_iteration",
        "structured_public": "agents.zoo.structured_public_agent",
    }
    if name in zoo_map:
        try:
            mod = __import__(zoo_map[name], fromlist=["agent"])
            _AGENT_REGISTRY[name] = mod.agent
            return mod.agent
        except Exception:
            pass

    # Try loading selector_agent directly
    if name == "selector":
        try:
            from selector_agent import agent as selector_fn
            _AGENT_REGISTRY[name] = selector_fn
            return selector_fn
        except Exception:
            pass

    # Try loading selector variant agents
    selector_map = {
        "selector_full": "selector_full",
        "selector_no_ow_proto": "selector_no_ow_proto",
        "selector_no_heuristic": "selector_no_heuristic",
        "selector_no_robust": "selector_no_robust",
        "selector_robust_only": "selector_robust_only",
        "selector_heuristic_only": "selector_heuristic_only",
        "selector_robust_heuristic_only": "selector_robust_heuristic_only",
    }
    if name in selector_map:
        try:
            mod = __import__(name, fromlist=["agent"])
            _AGENT_REGISTRY[name] = mod.agent
            return mod.agent
        except Exception:
            pass

    raise ValueError(f"Unknown agent: {name}")


# ---------------------------------------------------------------------------
# Action classification
# ---------------------------------------------------------------------------

def _classify_action(
    raw_action: list[float | int],
    source_id: int,
    planets: list[dict[str, Any]],
    player_id: int,
) -> tuple[str, int | None]:
    """
    Classify a raw action as one of: no_op, expand, attack, reinforce, invalid, unknown.

    Returns (action_class, target_planet_id).
    """
    if not raw_action:
        return "no_op", None

    # Parse action: [source_id, angle, ships]
    if len(raw_action) < 3:
        return "invalid", None

    src_id = int(raw_action[0])
    angle = float(raw_action[1])
    ships = int(raw_action[2])

    if src_id != source_id:
        return "invalid", None
    if ships <= 0:
        return "invalid", None

    # Find source planet
    src_planet = None
    for p in planets:
        pid = p.get("id", getattr(p, "id", -1)) if isinstance(p, dict) else p.id
        if pid == src_id:
            src_planet = p
            break

    if src_planet is None:
        return "unknown", None

    sx = src_planet["x"] if isinstance(src_planet, dict) else src_planet.x
    sy = src_planet["y"] if isinstance(src_planet, dict) else src_planet.y

    # Find target: closest planet to the ray from source at the given angle
    best_planet_id = None
    best_score = float("inf")
    dx = math.cos(angle)
    dy = math.sin(angle)

    for p in planets:
        pid = p.get("id", getattr(p, "id", -1)) if isinstance(p, dict) else p.id
        if pid == src_id:
            continue
        px = p["x"] if isinstance(p, dict) else p.x
        py = p["y"] if isinstance(p, dict) else p.y
        # Distance from point to ray
        vx = px - sx
        vy = py - sy
        proj = vx * dx + vy * dy
        if proj <= 0:
            continue
        perp = abs(vx * dy - vy * dx)
        if perp > 5.0:
            continue
        score = perp + abs(proj) * 0.001
        if score < best_score:
            best_score = score
            best_planet_id = pid

    if best_planet_id is None:
        return "unknown", None

    # Determine owner
    target_owner = -1
    for p in planets:
        pid = p.get("id", getattr(p, "id", -1)) if isinstance(p, dict) else p.id
        if pid == best_planet_id:
            target_owner = p["owner"] if isinstance(p, dict) else p.owner
            break

    if target_owner == -1:
        return "expand", best_planet_id
    elif target_owner == player_id:
        return "reinforce", best_planet_id
    else:
        return "attack", best_planet_id


def _match_action_to_candidate(
    target_planet_id: int | None,
    candidate_ids: list[int],
) -> int:
    """Map a target planet ID to a candidate index in the features."""
    if target_planet_id is None:
        return 0  # no-op
    try:
        return candidate_ids.index(target_planet_id)
    except ValueError:
        return -1  # not in candidate list


# ---------------------------------------------------------------------------
# Observation summary (lightweight, no raw obs)
# ---------------------------------------------------------------------------

def _obs_summary(obs: Any) -> dict[str, Any]:
    """Extract a lightweight summary of the observation."""
    state = parse_observation(obs)
    planets = state.planets
    player = state.player
    n_planets = len(planets)
    n_my = sum(1 for p in planets if p.owner == player)
    n_enemy = sum(1 for p in planets if p.owner not in {-1, player})
    n_neutral = n_planets - n_my - n_enemy
    return {
        "step": state.step,
        "player": player,
        "num_planets": n_planets,
        "num_my_planets": n_my,
        "num_enemy_planets": n_enemy,
        "num_neutral_planets": n_neutral,
    }


# ---------------------------------------------------------------------------
# Main recording loop
# ---------------------------------------------------------------------------

def record_matches(
    agent_a: str,
    agent_b: str,
    episodes: int = 20,
    seed: int = 42,
    output_dir: str = "",
    save_raw_observation: bool = False,
) -> dict[str, Any]:
    if not output_dir:
        output_dir = os.path.join(_ORBIT_WARS_ROOT, "data/traces")
    from kaggle_environments import make

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load agents
    try:
        agent_fn_a = _load_agent(agent_a)
    except Exception as e:
        print(f"ERROR loading agent_a '{agent_a}': {e}")
        return {"error": f"agent_a load failed: {e}"}

    try:
        agent_fn_b = _load_agent(agent_b)
    except Exception as e:
        print(f"ERROR loading agent_b '{agent_b}': {e}")
        return {"error": f"agent_b load failed: {e}"}

    env_cfg = EnvConfig()
    transitions_path = output_path / "transitions.jsonl"
    episodes_path = output_path / "episodes.csv"

    ep_records: list[dict[str, Any]] = []
    transition_count = 0

    with open(transitions_path, "w") as tj_f:
        for ep in range(episodes):
            ep_seed = seed + ep
            t0 = time.time()

            try:
                env = make("orbit_wars", configuration={"seed": ep_seed, "episodeSteps": 500}, debug=False)
                env.reset(num_agents=2)
                states = env.step([[], []])

                step = 0
                done = False
                ep_errors: list[str] = []

                while not done and step < 550:
                    # Extract observations for both players
                    obs0 = states[0].observation if hasattr(states[0], "observation") else states[0].get("observation", {})
                    obs1 = states[1].observation if hasattr(states[1], "observation") else states[1].get("observation", {})

                    # Get actions from both agents
                    try:
                        actions_a = agent_fn_a(obs0) if callable(agent_fn_a) else None
                    except Exception as e:
                        ep_errors.append(f"agent_a error step {step}: {e}")
                        done = True
                        break

                    try:
                        actions_b = agent_fn_b(obs1) if callable(agent_fn_b) else None
                    except Exception as e:
                        ep_errors.append(f"agent_b error step {step}: {e}")
                        done = True
                        break

                    # Default to empty if None
                    if actions_a is None:
                        actions_a = []
                    if actions_b is None:
                        actions_b = []

                    # Step the environment
                    states = env.step([actions_a, actions_b])

                    # Check termination
                    status0 = states[0].status if hasattr(states[0], "status") else states[0].get("status", "ACTIVE")
                    status1 = states[1].status if hasattr(states[1], "status") else states[1].get("status", "ACTIVE")
                    if status0 != "ACTIVE" or status1 != "ACTIVE":
                        done = True

                    # Record transitions for each player
                    for player_idx, (obs, raw_actions, agent_name, player_id) in enumerate([
                        (obs0, actions_a, agent_a, 0),
                        (obs1, actions_b, agent_b, 1),
                    ]):
                        try:
                            summary = _obs_summary(obs)

                            # Encode features
                            try:
                                batch = encode_turn(obs, env_cfg, env_index=player_idx)
                            except Exception:
                                batch = None

                            # Build planet lookup for action classification
                            state = parse_observation(obs)
                            planets_list = []
                            for p in state.planets:
                                planets_list.append({
                                    "id": p.id, "owner": p.owner,
                                    "x": p.x, "y": p.y,
                                    "radius": p.radius, "ships": p.ships,
                                    "production": p.production,
                                })

                            # For each source planet, try to match with an action
                            if batch is not None and batch.contexts:
                                for ctx in batch.contexts:
                                    src_id = ctx.source_id
                                    # Find the raw action for this source planet
                                    matched_action = None
                                    for act in raw_actions:
                                        act_src = int(act[0]) if len(act) >= 1 else -1
                                        if act_src == src_id:
                                            matched_action = act
                                            break

                                    action_class = "no_op"
                                    target_planet_id = None
                                    candidate_index = 0
                                    raw_action_json = None

                                    if matched_action is not None:
                                        raw_action_json = [matched_action[0], float(matched_action[1]), int(matched_action[2])]
                                        action_class, target_planet_id = _classify_action(
                                            matched_action, src_id, planets_list, player_id
                                        )
                                        candidate_index = _match_action_to_candidate(target_planet_id, ctx.candidate_ids)
                                    else:
                                        candidate_index = 0

                                    # Find the row index for this context
                                    row_idx = -1
                                    for i, c in enumerate(batch.contexts):
                                        if c.source_id == src_id:
                                            row_idx = i
                                            break

                                    transition = {
                                        "episode": ep,
                                        "step": step,
                                        "seed": ep_seed,
                                        "player_id": player_id,
                                        "agent_name": agent_name,
                                        "source_id": src_id,
                                        "action_class": action_class,
                                        "candidate_index": candidate_index,
                                        "target_planet_id": target_planet_id,
                                        "raw_action": raw_action_json,
                                        "done": done,
                                        "summary": summary,
                                    }

                                    # Encode features as lists
                                    if row_idx >= 0 and row_idx < batch.self_features.shape[0]:
                                        transition["self_features"] = batch.self_features[row_idx].tolist()
                                        transition["candidate_features"] = batch.candidate_features[row_idx].tolist()
                                        transition["global_features"] = batch.global_features[row_idx].tolist()
                                        transition["candidate_mask"] = batch.candidate_mask[row_idx].tolist()
                                        transition["candidate_ids"] = ctx.candidate_ids

                                    if save_raw_observation:
                                        transition["raw_observation"] = obs if isinstance(obs, dict) else {
                                            "planets": [[p.id, p.owner, p.x, p.y, p.radius, p.ships, p.production] for p in state.planets],
                                            "fleets": [[f.id, f.owner, f.x, f.y, f.angle, f.from_planet_id, f.ships] for f in state.fleets],
                                            "step": state.step,
                                            "player": state.player,
                                        }

                                    tj_f.write(json.dumps(transition) + "\n")
                                    transition_count += 1

                        except Exception as e:
                            ep_errors.append(f"record error player {player_idx} step {step}: {e}")

                    step += 1

                # Determine winner
                final0 = env.steps[-1][0] if env.steps else None
                final1 = env.steps[-1][1] if env.steps else None
                rew0 = float(final0.reward or 0) if final0 and hasattr(final0, "reward") else 0
                rew1 = float(final1.reward or 0) if final1 and hasattr(final1, "reward") else 0

                if rew0 > rew1:
                    winner = agent_a
                elif rew1 > rew0:
                    winner = agent_b
                else:
                    winner = "draw"

                ep_record = {
                    "episode": ep,
                    "seed": ep_seed,
                    "agent_a": agent_a,
                    "agent_b": agent_b,
                    "steps": step,
                    "winner": winner,
                    "reward_a": rew0,
                    "reward_b": rew1,
                    "elapsed_sec": round(time.time() - t0, 2),
                    "errors": ep_errors,
                }
                ep_records.append(ep_record)

                status_icon = "OK" if not ep_errors else "ERR"
                print(f"  ep {ep:3d}  seed={ep_seed:4d}  winner={winner:20s}  "
                      f"steps={step:3d}  rew_a={rew0:6.1f}  rew_b={rew1:6.1f}  "
                      f"time={ep_record['elapsed_sec']:.1f}s  [{status_icon}]")

            except Exception as e:
                print(f"  ep {ep:3d}  seed={ep_seed:4d}  FATAL: {e}")
                ep_records.append({
                    "episode": ep, "seed": ep_seed,
                    "agent_a": agent_a, "agent_b": agent_b,
                    "steps": 0, "winner": "error",
                    "reward_a": 0, "reward_b": 0,
                    "elapsed_sec": round(time.time() - t0, 2),
                    "errors": [str(e)],
                })

    # Write episodes.csv
    with open(episodes_path, "w") as csv_f:
        if ep_records:
            keys = ["episode", "seed", "agent_a", "agent_b", "steps", "winner", "reward_a", "reward_b", "elapsed_sec"]
            csv_f.write(",".join(keys) + "\n")
            for rec in ep_records:
                row = [str(rec.get(k, "")) for k in keys]
                csv_f.write(",".join(row) + "\n")

    # Write summary.json
    completed = [r for r in ep_records if r["winner"] != "error"]
    errors = [r for r in ep_records if r["winner"] == "error"]
    wins_a = sum(1 for r in completed if r["winner"] == agent_a)
    wins_b = sum(1 for r in completed if r["winner"] == agent_b)
    draws = sum(1 for r in completed if r["winner"] == "draw")

    summary = {
        "agent_a": agent_a,
        "agent_b": agent_b,
        "total_episodes": episodes,
        "completed": len(completed),
        "errors": len(errors),
        "wins_a": wins_a,
        "wins_b": wins_b,
        "draws": draws,
        "win_rate_a": round(wins_a / len(completed), 4) if completed else 0.0,
        "avg_steps": round(sum(r["steps"] for r in completed) / len(completed), 1) if completed else 0.0,
        "total_transitions": transition_count,
        "output_dir": str(output_path),
        "transitions_file": str(transitions_path),
        "episodes_file": str(episodes_path),
    }

    summary_path = output_path / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")

    print(f"\nDone. {transition_count} transitions → {transitions_path}")
    print(f"  Episodes: {episodes_path}")
    print(f"  Summary:  {summary_path}")
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Record Orbit Wars expert traces")
    parser.add_argument("--agent_a", default="structured_baseline", help="Agent A name")
    parser.add_argument("--agent_b", default="random", help="Agent B name")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", default="data/traces")
    parser.add_argument("--save-raw-observation", action="store_true")
    args = parser.parse_args()

    result = record_matches(
        agent_a=args.agent_a,
        agent_b=args.agent_b,
        episodes=args.episodes,
        seed=args.seed,
        output_dir=args.output_dir,
        save_raw_observation=args.save_raw_observation,
    )
    return result


if __name__ == "__main__":
    main()
