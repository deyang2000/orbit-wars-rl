"""
Orbit Wars RL — Policy Evaluation

Play one or more matches between a trained policy and an opponent.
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
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import TrainConfig, load_train_config
from .features import TurnBatch, candidate_feature_dim, encode_turn, global_feature_dim, self_feature_dim
from .game_types import parse_observation
from .policy import PlanetPolicy
from .ppo import sample_actions
from .features import DecisionContext


def build_policy(cfg: TrainConfig, device: torch.device) -> PlanetPolicy:
    return PlanetPolicy(
        self_dim=self_feature_dim(),
        candidate_dim=candidate_feature_dim(),
        global_dim=global_feature_dim(),
        candidate_count=cfg.env.candidate_count,
        hidden_size=cfg.model.hidden_size,
    ).to(device)


def load_checkpoint(policy: PlanetPolicy, checkpoint_path: str, device: torch.device) -> int:
    """Load policy weights from checkpoint. Returns the update number."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = ckpt.get("policy", ckpt)
    policy.load_state_dict(state_dict)
    return int(ckpt.get("update", -1))


def build_moves_from_batch(
    batch: TurnBatch,
    policy: PlanetPolicy,
    device: torch.device,
    deterministic: bool = True,
) -> list[list[float | int]]:
    if batch.self_features.shape[0] == 0:
        return []
    with torch.inference_mode():
        logits, _value = policy(
            torch.from_numpy(batch.self_features).to(device),
            torch.from_numpy(batch.candidate_features).to(device),
            torch.from_numpy(batch.global_features).to(device),
            torch.from_numpy(batch.candidate_mask).to(device).bool(),
        )
        target_indices, _, _ = sample_actions(logits, deterministic=deterministic)
    tgt = target_indices.detach().cpu().numpy()
    moves: list[list[float | int]] = []
    for row_idx, ctx in enumerate(batch.contexts):
        ti = int(tgt[row_idx])
        if ti == 0:
            continue
        if ti >= len(ctx.candidate_ids):
            continue
        if not ctx.candidate_mask[ti]:
            continue
        ships = int(ctx.ship_counts[ti])
        if ships <= 0:
            continue
        moves.append([ctx.source_id, float(ctx.target_angles[ti]), ships])
    return moves


def play_one_match(
    cfg: TrainConfig,
    policy: PlanetPolicy,
    opponent_fn: Any,
    device: torch.device,
    *,
    seed: int,
    deterministic: bool = True,
    save_replay: bool = False,
    replay_dir: str | None = None,
) -> dict[str, Any]:
    """Play a single match: PPO agent (P0) vs opponent_fn (P1)."""
    from kaggle_environments import make

    env = make("orbit_wars", configuration={"seed": int(seed), "randomSeed": int(seed)}, debug=False)
    env.reset(num_agents=2)
    states = env.step([[], []])

    player_obs = _extract_obs(states[0])
    opponent_obs = _extract_obs(states[1])
    done = _extract_status(states[0]) != "ACTIVE"
    step_count = 0

    while not done:
        batch = encode_turn(player_obs, cfg.env, env_index=0)
        player_action = build_moves_from_batch(batch, policy, device, deterministic)
        opponent_action = opponent_fn(opponent_obs)
        states = env.step([player_action, opponent_action])
        player_obs = _extract_obs(states[0])
        opponent_obs = _extract_obs(states[1])
        done = _extract_status(states[0]) != "ACTIVE"
        step_count += 1

    p0_reward = _extract_reward(states[0])
    p1_reward = _extract_reward(states[1])
    winner = "p0" if p0_reward > p1_reward else ("p1" if p1_reward > p0_reward else "draw")

    result = {
        "seed": seed,
        "winner": winner,
        "p0_reward": float(p0_reward or 0),
        "p1_reward": float(p1_reward or 0),
        "steps": step_count,
    }

    if save_replay and replay_dir:
        rdir = Path(replay_dir)
        rdir.mkdir(parents=True, exist_ok=True)
        replay_path = rdir / f"eval_seed{seed}.json"
        with open(replay_path, "w") as f:
            json.dump(env.toJSON(), f)
        result["replay_path"] = str(replay_path)

    return result


def run_eval(
    config_path: str,
    checkpoint_path: str,
    opponent_name: str,
    *,
    episodes: int = 10,
    seed_base: int = 42,
    deterministic: bool = True,
    device_name: str = "auto",
    output_csv: str | None = None,
    save_replay: bool = False,
    replay_dir: str | None = None,
) -> list[dict]:
    """Run evaluation: PPO agent vs named opponent for N episodes."""
    cfg = load_train_config(config_path)
    device = torch.device("cuda" if (device_name == "auto" and torch.cuda.is_available()) else (device_name if device_name != "auto" else "cpu"))
    print(f"[eval] device={device} opponent={opponent_name} episodes={episodes}")

    policy = build_policy(cfg, device)
    update = load_checkpoint(policy, checkpoint_path, device)
    policy.eval()
    print(f"[eval] loaded checkpoint update={update} from {checkpoint_path}")

    # Build opponent function
    if opponent_name == "random":
        from kaggle_environments.envs.orbit_wars.orbit_wars import random_agent
        def opp_fn(obs):
            payload = {"player": obs.get("player", 0) if isinstance(obs, dict) else getattr(obs, "player", 0),
                       "planets": list(obs.get("planets", []) if isinstance(obs, dict) else getattr(obs, "planets", []))}
            return list(random_agent(payload))
    elif opponent_name == "structured_baseline":
        sys.path.insert(0, _os.path.join(_ORBIT_WARS_ROOT, "agents"))
        from structured_baseline_agent import agent as baseline_agent
        opp_fn = baseline_agent
    elif opponent_name == "sniper":
        opp_fn = _nearest_planet_sniper
    else:
        raise ValueError(f"Unknown opponent: {opponent_name}")

    results = []
    for ep in range(episodes):
        seed = seed_base + ep
        r = play_one_match(cfg, policy, opp_fn, device, seed=seed, deterministic=deterministic,
                          save_replay=save_replay, replay_dir=replay_dir)
        winner = r["winner"]
        label = "win" if winner == "p0" else ("loss" if winner == "p1" else "draw")
        print(f"  ep={ep:3d} seed={seed:4d} {label:4s} p0={r['p0_reward']:.0f} p1={r['p1_reward']:.0f} steps={r['steps']}")
        results.append({**r, "episode": ep, "outcome": label, "opponent": opponent_name})

    wins = sum(1 for r in results if r["outcome"] == "win")
    losses = sum(1 for r in results if r["outcome"] == "loss")
    draws = sum(1 for r in results if r["outcome"] == "draw")
    print(f"[eval] {opponent_name}: wins={wins} losses={losses} draws={draws} win_rate={wins / max(episodes, 1):.2%}")

    if output_csv:
        csv_path = Path(output_csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        keys = ["episode", "seed", "opponent", "outcome", "p0_reward", "p1_reward", "steps"]
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(results)
        print(f"[eval] results saved to {csv_path}")

    return results


# ---- internal helpers ----

def _extract_obs(state: Any) -> Any:
    if isinstance(state, dict):
        return state.get("observation")
    return getattr(state, "observation")


def _extract_status(state: Any) -> str:
    if isinstance(state, dict):
        return str(state.get("status", "UNKNOWN"))
    return str(getattr(state, "status", "UNKNOWN"))


def _extract_reward(state: Any) -> float:
    if isinstance(state, dict):
        value = state.get("reward", 0.0)
    else:
        value = getattr(state, "reward", 0.0)
    return 0.0 if value is None else float(value)


# Minimal sniper for quick eval
from collections import namedtuple
_Planet = namedtuple("Planet", ["id", "owner", "x", "y", "radius", "ships", "production"])


def _nearest_planet_sniper(obs: Any) -> list[list[float | int]]:
    moves: list[list[float | int]] = []
    if isinstance(obs, dict):
        player = obs.get("player", 0)
        raw_planets = obs.get("planets", [])
    else:
        player = getattr(obs, "player", 0)
        raw_planets = getattr(obs, "planets", [])
    planets = [_Planet(*p) for p in raw_planets]
    my_planets = [p for p in planets if p.owner == player]
    targets = [p for p in planets if p.owner != player]
    if not targets:
        return moves
    for mine in my_planets:
        nearest = min(targets, key=lambda t: math.hypot(mine.x - t.x, mine.y - t.y))
        ships_needed = max(nearest.ships + 1, 20)
        if mine.ships < ships_needed:
            continue
        angle = math.atan2(nearest.y - mine.y, nearest.x - mine.x)
        moves.append([mine.id, angle, ships_needed])
    return moves
