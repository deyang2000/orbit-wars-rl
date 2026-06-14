"""
Orbit Wars — Safe Agent Wrapper

Wraps any agent function to validate and fix illegal moves before they reach the env.
Collects per-episode statistics for league diagnostics.

Usage:
  from src.league.safe_agent import wrap_agent
  safe_fn = wrap_agent(raw_agent_fn, name="my_agent")
  # safe_fn(obs, config) → list of validated moves
  print(safe_fn.get_stats())
"""
from __future__ import annotations

import copy
import inspect
from typing import Any


class SafeAgent:
    """Validates and fixes agent actions. Collects per-episode stats."""

    def __init__(self, raw_agent_fn: Any, name: str = "unknown") -> None:
        self._raw = raw_agent_fn
        self._name = name
        self._sig = inspect.signature(raw_agent_fn)
        self._param_names = list(self._sig.parameters.keys())

        # Per-call stats (reset each episode)
        self._raw_count = 0
        self._dropped_source_not_found = 0
        self._dropped_source_not_owned = 0
        self._dropped_ships_zero_or_neg = 0
        self._dropped_format_invalid = 0
        self._clipped_ships = 0
        self._final_count = 0

    def _reset_stats(self) -> None:
        self._raw_count = 0
        self._dropped_source_not_found = 0
        self._dropped_source_not_owned = 0
        self._dropped_ships_zero_or_neg = 0
        self._dropped_format_invalid = 0
        self._clipped_ships = 0
        self._final_count = 0

    def get_stats(self) -> dict[str, int]:
        return {
            "raw_action_count": self._raw_count,
            "dropped_source_not_found": self._dropped_source_not_found,
            "dropped_source_not_owned": self._dropped_source_not_owned,
            "dropped_ships_zero_or_neg": self._dropped_ships_zero_or_neg,
            "dropped_format_invalid": self._dropped_format_invalid,
            "clipped_ships": self._clipped_ships,
            "final_action_count": self._final_count,
            "total_dropped": (
                self._dropped_source_not_found
                + self._dropped_source_not_owned
                + self._dropped_ships_zero_or_neg
                + self._dropped_format_invalid
            ),
        }

    def __call__(self, obs: Any, config: Any = None) -> list[list[float | int]]:
        # Call raw agent with correct arguments
        if "configuration" in self._param_names:
            raw = self._raw(obs, config)
        elif "config" in self._param_names:
            raw = self._raw(obs, config)
        elif "observation" in self._param_names:
            raw = self._raw(obs, config)
        else:
            raw = self._raw(obs)

        # Parse observation to get player ID and planet map
        if isinstance(obs, dict):
            player = obs.get("player", 0)
            raw_planets = obs.get("planets", [])
        else:
            player = getattr(obs, "player", 0)
            raw_planets = getattr(obs, "planets", [])

        # Build lookup: planet_id → (owner, ships)
        planet_info: dict[int, tuple[int, int]] = {}
        for p in raw_planets:
            pid = p[0] if isinstance(p, (list, tuple)) else (p.id if hasattr(p, "id") else -1)
            owner = p[1] if isinstance(p, (list, tuple)) else (p.owner if hasattr(p, "owner") else -1)
            ships = p[5] if isinstance(p, (list, tuple)) else (p.ships if hasattr(p, "ships") else 0)
            if pid >= 0:
                planet_info[pid] = (int(owner), int(ships))

        my_ids = {pid for pid, (own, _) in planet_info.items() if own == player}

        # Validate and fix
        if not isinstance(raw, list):
            self._reset_stats()
            return []

        self._raw_count = len(raw)
        safe: list[list[float | int]] = []
        used_ships: dict[int, int] = {}  # track ships spent from each source

        for move in raw:
            # Format check
            if not isinstance(move, (list, tuple)) or len(move) != 3:
                self._dropped_format_invalid += 1
                continue

            src_id = int(move[0])
            angle = float(move[1])
            ships = int(move[2])

            # Source planet must exist and belong to current player
            if src_id not in planet_info:
                self._dropped_source_not_found += 1
                continue
            if src_id not in my_ids:
                self._dropped_source_not_owned += 1
                continue

            # Ships must be positive
            if ships <= 0:
                self._dropped_ships_zero_or_neg += 1
                continue

            # Clip to available ships
            available = planet_info[src_id][1] - used_ships.get(src_id, 0)
            if ships > available:
                self._clipped_ships += 1
                ships = max(1, available)

            if ships <= 0:
                continue

            used_ships[src_id] = used_ships.get(src_id, 0) + ships
            safe.append([src_id, angle, ships])

        self._final_count = len(safe)
        return safe

    def reset_episode(self) -> None:
        self._reset_stats()


def wrap_agent(raw_fn: Any, name: str = "unknown") -> SafeAgent:
    """Factory: wraps a raw agent function in SafeAgent validation."""
    return SafeAgent(raw_fn, name)
