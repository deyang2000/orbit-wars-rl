"""
Orbit Wars RL — Opponents

Provides opponent policies for training and evaluation.
"""
from __future__ import annotations

from typing import Any

import torch

from .config import TrainConfig
from .features import encode_turn, candidate_feature_dim, global_feature_dim, self_feature_dim
from .policy import AttentionPolicy, PlanetPolicy
from .ppo import sample_actions


class KaggleRandomOpponent:
    def __init__(self) -> None:
        from kaggle_environments.envs.orbit_wars.orbit_wars import random_agent
        self._agent = random_agent

    def act(self, observation: Any) -> list[list[float | int]]:
        payload = {
            "player": _obs_get(observation, "player", 0),
            "planets": list(_obs_get(observation, "planets", [])),
        }
        return list(self._agent(payload))


class ActiveRandomOpponent:
    """Random opponent that launches aggressively from all owned planets.

    Unlike kaggle's random_agent (ships >= 20 threshold), this launches
    with min_ships=1 from every owned planet that has ships. This creates
    dynamic training games with meaningful reward signal.
    """

    def __init__(self, min_ships: int = 1, max_ships_per_planet: int = 1000) -> None:
        self.min_ships = min_ships
        self.max_ships_per_planet = max_ships_per_planet

    def act(self, observation: Any) -> list[list[float | int]]:
        import random as _random
        player = _obs_get(observation, "player", 0)
        planets = list(_obs_get(observation, "planets", []))
        moves: list[list[float | int]] = []
        for p in planets:
            planet_id = p[0] if isinstance(p, (list, tuple)) else getattr(p, "id", 0)
            owner = p[1] if isinstance(p, (list, tuple)) else getattr(p, "owner", -1)
            ships = p[5] if isinstance(p, (list, tuple)) else getattr(p, "ships", 0)
            if owner == player and ships >= self.min_ships:
                angle = _random.uniform(0, 2 * 3.141592653589793)
                launch = min(ships // 2, self.max_ships_per_planet)
                if launch >= self.min_ships:
                    moves.append([planet_id, angle, launch])
        return moves


class SelfPlayOpponent:
    def __init__(self, cfg: TrainConfig, device: torch.device, deterministic: bool = True) -> None:
        self.cfg = cfg
        self.device = device
        self.deterministic = deterministic
        policy_cls = AttentionPolicy if cfg.model.policy_type == "attention" else PlanetPolicy
        self.policy = policy_cls(
            self_dim=self_feature_dim(),
            candidate_dim=candidate_feature_dim(),
            global_dim=global_feature_dim(),
            candidate_count=cfg.env.candidate_count,
            hidden_size=cfg.model.hidden_size,
        ).to(device)
        self.policy.eval()

    def sync_from(self, source_policy: PlanetPolicy) -> None:
        self.policy.load_state_dict(source_policy.state_dict())
        self.policy.eval()

    def act(self, observation: Any) -> list[list[float | int]]:
        batch = encode_turn(observation, self.cfg.env, env_index=0)
        if batch.self_features.shape[0] == 0:
            return []
        with torch.inference_mode():
            logits, _value = self.policy(
                torch.from_numpy(batch.self_features).to(self.device),
                torch.from_numpy(batch.candidate_features).to(self.device),
                torch.from_numpy(batch.global_features).to(self.device),
                torch.from_numpy(batch.candidate_mask).to(self.device).bool(),
            )
            target_indices, _, _ = sample_actions(logits, deterministic=self.deterministic)
        return _decode_moves(batch, target_indices.detach().cpu().numpy())


def build_opponent(
    name: str,
    cfg: TrainConfig | None = None,
    device: torch.device | None = None,
) -> Any:
    if name == "random":
        return KaggleRandomOpponent()
    if name == "active_random":
        return ActiveRandomOpponent(min_ships=1)
    if name == "self":
        if cfg is None or device is None:
            raise ValueError("cfg and device are required for self opponent")
        return SelfPlayOpponent(cfg, device=device, deterministic=cfg.self_play_deterministic)
    if name == "structured_baseline":
        return _ZooOpponent("structured_public_agent")
    if name == "heuristic_agent":
        return _ZooOpponent("heuristic_agent")
    if name == "robust_agent":
        return _ZooOpponent("robust_agent")
    raise ValueError(f"Unknown opponent: {name}")


class _ZooOpponent:
    """Wraps a zoo agent as an opponent for PPO training."""

    def __init__(self, module_name: str) -> None:
        import importlib
        mod = importlib.import_module(f"agents.zoo.{module_name}")
        self._agent_fn = getattr(mod, "agent")

    def act(self, observation: Any) -> list[list[float | int]]:
        result = self._agent_fn(observation, None)
        if result is None:
            return []
        return list(result)


def _decode_moves(
    batch, target_indices: list[int] | Any,
) -> list[list[float | int]]:
    moves: list[list[float | int]] = []
    for row_idx, context in enumerate(batch.contexts):
        target_idx = int(target_indices[row_idx])
        if target_idx == 0:
            continue
        if target_idx >= len(context.candidate_ids):
            continue
        if not context.candidate_mask[target_idx]:
            continue
        ships = int(context.ship_counts[target_idx])
        if ships <= 0:
            continue
        moves.append([context.source_id, float(context.target_angles[target_idx]), ships])
    return moves


def _obs_get(observation: Any, key: str, default: Any) -> Any:
    if isinstance(observation, dict):
        return observation.get(key, default)
    return getattr(observation, key, default)
