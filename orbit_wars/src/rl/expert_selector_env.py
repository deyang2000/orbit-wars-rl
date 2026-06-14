"""
Expert Selector Environment for PPO training.

Wraps the OrbitWarsEnv so the policy chooses an expert_id per source planet
instead of raw (source, angle, ships) moves. The chosen expert generates the
actual game action.

Expert IDs:
  0 — no_op / fallback
  1 — robust
  2 — heuristic
  3 — ow_proto_safe
  4 — structured_baseline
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

import sys
from pathlib import Path
from typing import Any

_ORBIT_WARS_ROOT = _os.environ.get("ORBIT_WARS_ROOT", str(_Path(__file__).resolve().parent.parent))
sys.path.insert(0, _ORBIT_WARS_ROOT)
sys.path.insert(0, f"{_ORBIT_WARS_ROOT}/src")
sys.path.insert(0, f"{_ORBIT_WARS_ROOT}/agents")

import numpy as np

from rl.config import EnvConfig, TrainConfig
from rl.env import OrbitWarsEnv
from rl.features import TurnBatch, candidate_feature_dim, encode_turn, global_feature_dim, merge_batches, self_feature_dim
from rl.game_types import find_planet

N_EXPERTS = 5
EXPERT_NAMES = ["no_op", "robust", "heuristic", "ow_proto_safe", "structured_baseline"]


class ExpertSelectorEnv:
    """Wraps OrbitWarsEnv to use expert_id actions instead of raw moves."""

    def __init__(self, cfg: TrainConfig, opponent, env_index: int = 0):
        self._env = OrbitWarsEnv(cfg, opponent, env_index=env_index)
        self._cfg = cfg
        self._env_index = env_index
        self._experts: list[object] | None = None
        self._expert_stats = {"calls": [0] * N_EXPERTS, "falls_back": [0] * N_EXPERTS,
                              "no_op": 0, "invalid": 0}

    def _load_experts(self):
        if self._experts is not None:
            return
        from src.league.safe_agent import wrap_agent
        from agents.zoo.robust_agent import agent as robust_fn
        from agents.zoo.heuristic_agent import agent as heuristic_fn
        from agents.zoo.ow_proto_agent import agent as ow_proto_fn
        from agents.structured_baseline_agent import agent as structured_fn

        self._experts = [
            None,  # 0: no_op
            wrap_agent(robust_fn, "robust"),
            wrap_agent(heuristic_fn, "heuristic"),
            wrap_agent(ow_proto_fn, "ow_proto"),
            wrap_agent(structured_fn, "structured"),
        ]

    def reset(self, seed: int) -> TurnBatch:
        self._expert_stats = {"calls": [0] * N_EXPERTS, "falls_back": [0] * N_EXPERTS,
                              "no_op": 0, "invalid": 0}
        return self._env.reset(seed=seed)

    def step(self, expert_ids: list[int],
             obs_for_experts: Any = None) -> tuple[Any, TurnBatch]:
        """
        Take expert_id choices and produce actual game moves.
        expert_ids: one per source planet in the current observation.
        Returns (env_step_result, next_batch).
        """
        self._load_experts()

        batch = self._env._last_batch
        if batch is None or not batch.contexts:
            result = self._env.step([])
            return result, result.batch if hasattr(result, 'batch') else None

        # Build moves by delegating to chosen experts
        moves: list[list[float | int]] = []
        obs = self._env._last_obs

        for local_idx, ctx in enumerate(batch.contexts):
            eid = expert_ids[local_idx] if local_idx < len(expert_ids) else 0
            eid = max(0, min(N_EXPERTS - 1, eid))
            self._expert_stats["calls"][eid] += 1

            if eid == 0 or self._experts[eid] is None:
                self._expert_stats["no_op"] += 1
                continue

            try:
                raw_moves = self._experts[eid](obs)
            except Exception:
                self._expert_stats["falls_back"][eid] += 1
                continue

            if not raw_moves:
                self._expert_stats["falls_back"][eid] += 1
                continue

            # Find the move for this source planet
            found = False
            for move in raw_moves:
                if not isinstance(move, (list, tuple)) or len(move) < 3:
                    continue
                if int(move[0]) == ctx.source_id:
                    ships = int(move[2])
                    if ships <= 0:
                        continue
                    src_planet = find_planet(batch.state.planets, ctx.source_id)
                    if src_planet is None or src_planet.ships < ships:
                        continue
                    moves.append([ctx.source_id, float(move[1]), ships])
                    found = True
                    break

            if not found:
                self._expert_stats["falls_back"][eid] += 1

        result = self._env.step(moves)
        next_batch = result.batch if hasattr(result, 'batch') else None
        return result, next_batch

    def get_stats(self) -> dict:
        return self._expert_stats

    @property
    def env(self) -> OrbitWarsEnv:
        return self._env


def expert_feature_dim() -> int:
    return N_EXPERTS
