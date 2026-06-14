"""G3 Arbiter — action selection with source safety and fallback chain.

Selection:
1. Score and rank all candidate groups.
2. Pick top_k candidates (k = min(ceil(my_planets/2), 5)).
3. Apply source safety reserve: don't drain a planet below its garrison threshold.
4. If no valid actions: fallback chain (marco → launch_safety → heuristic → no-op).
"""

from __future__ import annotations

import math
from typing import Any

from src.g3.candidate import (
    CandidateAction,
    CandidateGroup,
    extract_planet_info,
    group_candidates,
    normalize_action,
)
from src.g3.features import BoardFeatures, extract_features
from src.g3.scoring import ScoreContext, ScoreConfig, score_groups


class Arbiter:
    """Selects final actions from scored candidate groups."""

    def __init__(self, config: dict | None = None) -> None:
        cfg = config or {}
        self._top_k_max = cfg.get("top_k_max", 5)
        self._min_garrison = cfg.get("min_garrison", 3)
        self._source_reserve_fraction = cfg.get("source_reserve_fraction", 0.10)
        self._max_actions_per_source = cfg.get("max_actions_per_source", 2)
        self._score_config = ScoreConfig()

        # Override score weights from config
        if "score_weights" in cfg:
            for k, v in cfg["score_weights"].items():
                if hasattr(self._score_config, k):
                    setattr(self._score_config, k, v)

    def select(self, groups: list[CandidateGroup],
               features: BoardFeatures,
               positions: dict[int, tuple[float, float]],
               owners: dict[int, int],
               ships_map: dict[int, int],
               productions: dict[int, float],
               player_id: int,
               phase: str) -> list[list]:
        """Select the final set of validated actions from candidate groups.

        Returns list of [src_id, angle, ships] moves.
        """
        if not groups:
            return []

        # Score all groups
        ctx = ScoreContext(
            phase=phase,
            player_id=player_id,
            positions=positions,
            owners=owners,
            ships_map=ships_map,
            productions=productions,
            features=features,
            config=self._score_config,
        )
        groups = score_groups(groups, ctx)

        # Sort by final_score descending
        groups.sort(key=lambda g: g.final_score, reverse=True)

        # Determine top_k
        my_planet_count = features.my_planets if features else len(
            [pid for pid, o in owners.items() if o == player_id]
        )
        top_k = min(math.ceil(my_planet_count / 2), self._top_k_max)
        top_k = max(top_k, 1)

        # Select actions with source safety
        selected: list[list] = []
        source_usage: dict[int, int] = {}  # total ships spent from each source
        source_action_counts: dict[int, int] = {}

        for grp in groups:
            if len(selected) >= top_k:
                break

            # Pick the best individual action within this group
            if not grp.actions:
                continue

            best = max(grp.actions, key=lambda a: a.score)

            # Source safety check
            available = ships_map.get(best.source, 0)
            spent = source_usage.get(best.source, 0)
            remaining = available - spent

            if remaining <= 0:
                continue

            # Don't exceed max actions per source
            if source_action_counts.get(best.source, 0) >= self._max_actions_per_source:
                continue

            # Clip ships to available minus reserve
            reserve = max(
                self._min_garrison,
                math.ceil(available * self._source_reserve_fraction),
            )
            max_launch = min(remaining, max(0, available - reserve))
            ships = min(best.ships, max_launch)

            if ships <= 0:
                continue

            # Don't drain planet completely unless it's an emergency
            if remaining - ships < self._min_garrison and phase != "late":
                ships = max(1, remaining - self._min_garrison)
                if ships <= 0:
                    continue

            source_usage[best.source] = spent + ships
            source_action_counts[best.source] = source_action_counts.get(best.source, 0) + 1

            selected.append([best.source, best.angle, ships])

        return selected


class FallbackChain:
    """Fallback when the main arbiter produces no actions.

    Chain: marco_dg_v3 → launch_safety → heuristic → no-op
    """

    FALLBACK_ORDER = ["marco_dg_v3", "launch_safety", "heuristic"]

    def __init__(self, expert_results: dict[str, list[list]]) -> None:
        self._results = expert_results

    def resolve(self, obs: Any, player_id: int) -> list[list]:
        """Try each expert in order; return first non-empty valid action list."""
        positions, owners, ships_map = extract_planet_info(obs)

        for name in self.FALLBACK_ORDER:
            raw = self._results.get(name, [])
            if not raw:
                continue

            valid: list[list] = []
            for move in raw:
                ca = normalize_action(move, name, player_id, positions, owners, ships_map)
                if ca is not None:
                    valid.append([ca.source, ca.angle, ca.ships])
                    if len(valid) >= 3:  # cap fallback at 3 actions
                        break

            if valid:
                return valid

        return []
