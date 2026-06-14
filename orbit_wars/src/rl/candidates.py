"""Modular candidate builders for Orbit Wars action space.

Supported modes:
  - old_k7:          2 enemy + 2 neutral + 3 friendly (distance top-K, BACKWARD COMPATIBLE)
  - distance_k16:    5 enemy + 5 neutral + 6 friendly
  - distance_k24:    8 enemy + 8 neutral + 8 friendly
  - adaptive_k16:    union of strategic criteria, capped at 16
  - adaptive_k24:    union of strategic criteria, capped at 24
  - full_target:     all planets as candidates (noop + all non-source planets)

Each builder returns (candidates, candidate_mask, ship_counts, candidate_ids, target_angles)
in the same format as the original build_candidate_features.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

from src.rl.config import EnvConfig
from src.rl.game_types import PlanetState
from src.rl.features import distance


@dataclass
class CandidateResult:
    candidates: list[PlanetState]
    candidate_mask: np.ndarray       # [K] bool
    ship_counts: list[int]           # [K] int
    candidate_ids: list[int]         # [K] int (planet IDs, -1 for unused)
    target_angles: list[float]       # [K] float


def _fixed_ship_count(src: PlanetState, tgt: PlanetState) -> int:
    """Ships needed to capture tgt from src."""
    n = max(int(tgt.ships) + 1, 3)
    return min(n, int(src.ships) + 1)  # cap at src.ships for feasible check


def _shot_crosses_sun(src: PlanetState, angle: float, tgt: PlanetState) -> bool:
    """Check if shot from src at angle crosses the sun."""
    dx = tgt.x - src.x
    dy = tgt.y - src.y
    dist = math.sqrt(dx * dx + dy * dy)
    if dist < 1e-6:
        return False
    # Sun is at (0, 0). Check if line segment from src to tgt passes too close to origin.
    # Use cross product: distance from origin to line
    cross = abs(src.x * dy - src.y * dx)
    d_sun = cross / dist
    # Check projection: is the closest point between src and tgt?
    dot = -src.x * dx - src.y * dy
    t = dot / (dist * dist)
    if 0 < t < 1 and d_sun < 8.0:  # sun radius ~8
        return True
    return False


def _is_rotating(p: PlanetState) -> bool:
    """Check if planet is one of the rotating/orbiting planets."""
    # Heuristic: planets far from origin at specific angles
    return abs(p.x) > 30 or abs(p.y) > 30


def _growth_score(p: PlanetState) -> float:
    """Score for selecting high-growth planets (production + low ships = easy capture)."""
    if p.owner == -1:
        return p.production * 10 - p.ships * 0.1
    return -p.ships


def weakness_score(p: PlanetState) -> float:
    """Score for selecting weak targets (low ships)."""
    if p.owner != -1:
        return -p.ships  # lower ships = better
    return -p.ships


# ─── Builder Functions ───────────────────────────────────────────────────────


def build_candidates_old_k7(src: PlanetState, state, env_cfg: EnvConfig) -> CandidateResult:
    """Original 2 enemy + 2 neutral + 3 friendly (distance top-K)."""
    candidate_count = env_cfg.candidate_count
    others = [p for p in state.planets if p.id != src.id]
    player = state.player

    enemy_quota = candidate_count // 3
    neutral_quota = candidate_count // 3
    friendly_quota = candidate_count - enemy_quota - neutral_quota

    enemies = sorted(
        (p for p in others if p.owner not in {-1, player}),
        key=lambda p: (distance(src, p), p.id),
    )[:enemy_quota]
    neutrals = sorted(
        (p for p in others if p.owner == -1),
        key=lambda p: (distance(src, p), p.id),
    )[:neutral_quota]
    friendlies = sorted(
        (p for p in others if p.owner == player),
        key=lambda p: (distance(src, p), p.id),
    )[:friendly_quota]

    selected = set(p.id for p in enemies + neutrals + friendlies)
    candidates = enemies + neutrals + friendlies
    if len(candidates) < candidate_count:
        fallback = sorted(
            (p for p in others if p.id not in selected),
            key=lambda p: (distance(src, p), p.id),
        )
        candidates.extend(fallback[:candidate_count - len(candidates)])

    return _build_candidate_result(src, candidates[:candidate_count], candidate_count)


def build_candidates_distance_k(k: int) -> Callable:
    """Factory: distance top-K with proportional quotas."""
    def builder(src: PlanetState, state, env_cfg: EnvConfig) -> CandidateResult:
        others = [p for p in state.planets if p.id != src.id]
        player = state.player

        enemy_quota = k // 3
        neutral_quota = k // 3
        friendly_quota = k - enemy_quota - neutral_quota

        enemies = sorted(
            (p for p in others if p.owner not in {-1, player}),
            key=lambda p: (distance(src, p), p.id),
        )[:enemy_quota]
        neutrals = sorted(
            (p for p in others if p.owner == -1),
            key=lambda p: (distance(src, p), p.id),
        )[:neutral_quota]
        friendlies = sorted(
            (p for p in others if p.owner == player),
            key=lambda p: (distance(src, p), p.id),
        )[:friendly_quota]

        selected = set(p.id for p in enemies + neutrals + friendlies)
        candidates = enemies + neutrals + friendlies
        if len(candidates) < k:
            fallback = sorted(
                (p for p in others if p.id not in selected),
                key=lambda p: (distance(src, p), p.id),
            )
            candidates.extend(fallback[:k - len(candidates)])

        return _build_candidate_result(src, candidates[:k], k)
    return builder


def build_candidates_adaptive_k(k: int) -> Callable:
    """Union of strategic criteria: nearest, weakest, highest-growth per category + frontline."""
    def builder(src: PlanetState, state, env_cfg: EnvConfig) -> CandidateResult:
        others = [p for p in state.planets if p.id != src.id]
        player = state.player
        selected_ids: set[int] = set()
        candidates: list[PlanetState] = []

        def add_unique(planets: list[PlanetState], n: int):
            added = 0
            for p in planets:
                if p.id in selected_ids:
                    continue
                if added >= n:
                    break
                selected_ids.add(p.id)
                candidates.append(p)
                added += 1

        enemies = [p for p in others if p.owner not in {-1, player}]
        neutrals = [p for p in others if p.owner == -1]
        friendlies = [p for p in others if p.owner == player]

        # Nearest per category
        add_unique(sorted(enemies, key=lambda p: distance(src, p)), 3)
        add_unique(sorted(neutrals, key=lambda p: distance(src, p)), 3)
        add_unique(sorted(friendlies, key=lambda p: distance(src, p)), 2)

        # Weakest (low ships) per category
        add_unique(sorted(enemies, key=lambda p: -p.ships), 2)
        add_unique(sorted(neutrals, key=lambda p: -p.ships), 2)

        # Highest growth neutrals
        add_unique(sorted(neutrals, key=lambda p: -_growth_score(p)), 2)

        # High growth enemies
        add_unique(sorted(enemies, key=lambda p: -_growth_score(p)), 2)

        # Frontline/contested: planets close to enemy planets
        frontline = sorted(
            (p for p in others if p.owner == player),
            key=lambda p: min((distance(p, e) for e in enemies), default=999),
        )
        add_unique(frontline, 2)

        # Fallback: distance top-K for remaining slots
        if len(candidates) < k:
            fallback = sorted(
                (p for p in others if p.id not in selected_ids),
                key=lambda p: (distance(src, p), p.id),
            )
            add_unique(fallback, k - len(candidates))

        return _build_candidate_result(src, candidates[:k], k)
    return builder


def build_candidates_full_target(src: PlanetState, state, env_cfg: EnvConfig,
                                  max_candidates: int = 48) -> CandidateResult:
    """All planets as candidates (noop at index 0, then all non-source planets)."""
    others = [p for p in state.planets if p.id != src.id]
    k = min(len(others) + 1, max_candidates)
    candidates = others[:k - 1]
    return _build_candidate_result(src, candidates, k)


def _build_candidate_result(src: PlanetState, candidates: list[PlanetState],
                             candidate_count: int) -> CandidateResult:
    """Build masks, ship counts, IDs, angles for a candidate list."""
    mask = np.zeros(candidate_count, dtype=bool)
    ship_counts = [0] * candidate_count
    candidate_ids = [-1] * candidate_count
    target_angles = [0.0] * candidate_count
    mask[0] = True  # index 0 = noop

    for idx, tgt in enumerate(candidates, start=1):
        if idx >= candidate_count:
            break
        dx = tgt.x - src.x
        dy = tgt.y - src.y
        angle = math.atan2(dy, dx)
        ships_needed = _fixed_ship_count(src, tgt)
        crosses_sun = _shot_crosses_sun(src, angle, tgt)

        ship_counts[idx] = ships_needed
        target_angles[idx] = angle
        candidate_ids[idx] = tgt.id
        mask[idx] = (
            ships_needed > 0
            and src.ships > 0
        )

    return CandidateResult(
        candidates=candidates,
        candidate_mask=mask,
        ship_counts=ship_counts,
        candidate_ids=candidate_ids,
        target_angles=target_angles,
    )


# ─── Candidate Feature Builder (for integration) ─────────────────────────────


def build_candidate_features_from_result(
    src: PlanetState,
    result: CandidateResult,
    state,
    env_cfg: EnvConfig,
) -> tuple[np.ndarray, np.ndarray, list[int], list[int], list[float]]:
    """Convert CandidateResult to feature arrays (same format as original).

    Returns: (features, mask, ship_counts, candidate_ids, target_angles)
    """
    from src.rl.features import candidate_feature_dim

    K = len(result.candidate_ids)
    features = np.zeros((K, candidate_feature_dim()), dtype=np.float32)
    mask = np.zeros(K, dtype=bool)
    ship_counts = [0] * K
    candidate_ids = [-1] * K
    target_angles = [0.0] * K
    mask[0] = True  # noop always valid

    for idx in range(1, K):
        tgt_id = result.candidate_ids[idx]
        if tgt_id < 0:
            continue

        # Find the PlanetState for this candidate
        tgt = next((p for p in result.candidates if p.id == tgt_id), None)
        if tgt is None:
            continue

        dx = tgt.x - src.x
        dy = tgt.y - src.y
        angle = math.atan2(dy, dx)
        ships_needed = _fixed_ship_count(src, tgt)
        crosses_sun = _shot_crosses_sun(src, angle, tgt)

        features[idx] = np.asarray([
            1.0,
            1.0 if tgt.owner == -1 else 0.0,
            1.0 if tgt.owner == state.player else 0.0,
            1.0 if tgt.owner not in {-1, state.player} else 0.0,
            tgt.x / env_cfg.board_size,
            tgt.y / env_cfg.board_size,
            dx / env_cfg.board_size,
            dy / env_cfg.board_size,
            distance(src, tgt) / env_cfg.board_size,
            min(tgt.ships, env_cfg.max_ships) / env_cfg.max_ships,
            tgt.production / env_cfg.max_production,
            1.0 if _is_rotating(tgt) else 0.0,
            1.0 if crosses_sun else 0.0,
            min(src.ships, env_cfg.max_ships) / env_cfg.max_ships,
        ], dtype=np.float32)
        ship_counts[idx] = ships_needed
        candidate_ids[idx] = tgt.id
        target_angles[idx] = angle
        mask[idx] = result.candidate_mask[idx]

    return features, mask, ship_counts, candidate_ids, target_angles


# ─── Registry ────────────────────────────────────────────────────────────────


def get_candidate_builder(mode: str, max_candidates: int = 48):
    """Get candidate builder function by mode name."""
    builders = {
        "old_k7": lambda: build_candidates_old_k7,
        "distance_k16": lambda: build_candidates_distance_k(16),
        "distance_k24": lambda: build_candidates_distance_k(24),
        "adaptive_k16": lambda: build_candidates_adaptive_k(16),
        "adaptive_k24": lambda: build_candidates_adaptive_k(24),
        "full_target": lambda: lambda src, state, env: build_candidates_full_target(
            src, state, env, max_candidates),
    }
    if mode not in builders:
        raise ValueError(f"Unknown candidate mode: {mode}. Available: {list(builders)}")
    return builders[mode]()
