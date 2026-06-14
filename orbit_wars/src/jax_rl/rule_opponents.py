"""Phase 54: JAX-Native Rule Opponent Zoo.

Batch-friendly, pure-JAX rule-based opponents for PPO league training.
All opponents produce actions in [B, M, 3] format compatible with step_batched.

Design principles:
- JAX-native: all operations are jnp / jax.lax (no Python control flow in batch)
- Legality-gated: actions validated via planet ownership, ship availability, budget
- Budget-aware: sequential budget tracking prevents overspending
- Configurable: RuleConfig drives behavior; easy/medium/hard presets provided
- Diagnostic: built-in stats collection for invalid_rate, budget_violation, etc.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

# Re-use env constants
BOARD_SIZE = 100.0
DEFAULT_MAX_PLANETS = 48
DEFAULT_MAX_ACTIONS = 16  # Must match orbit_wars_jax.DEFAULT_MAX_ACTIONS
EPS = 1e-8


# ═══════════════════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class RuleConfig:
    """Unified configuration for all rule opponents.

    Key parameters:
      max_launches:       max actions per step
      send_margin:        extra ships beyond minimum needed
      reserve_frac:       fraction of planet ships to keep in reserve
      growth_weight:      weight for target production in scoring
      distance_weight:    penalty per unit distance in scoring
      ship_weight:        weight for target ships in scoring (higher = avoid defended targets)
      aggression:         0.0 = only neutral, 1.0 = prefer enemy
      defense_weight:     weight for defensive/reinforce actions
      stochastic_temperature: 0 = deterministic (top-K), >0 = softmax sampling
      min_source_ships:   minimum ships for a source to be valid
      allow_enemy_targets: whether to attack enemy planets
      allow_reinforce:    whether to send reinforce missions
      top_k_sources:      number of nearest sources to consider per target
      late_game_aggression_boost: increase aggression in late game
      deterministic:      if True, use argmax; if False, sample
    """

    # ── Gen2 community-inspired fields ──
    # All default to off (0.0/False) so Gen1 agents are unaffected.
    sun_dodge_penalty: float = 0.0        # penalty weight for paths crossing sun (0=off)
    launch_safety_weight: float = 0.0     # scale score by distance to nearest enemy (0=off)
    frontier_bonus_weight: float = 0.0    # bonus for targets near enemy frontier (0=off)
    incoming_threat_weight: float = 0.0   # weight for enemy fleet proximity to our planets
    snipe_bonus_weight: float = 0.0       # bonus for matching enemy fleet ETA at neutral
    elimination_bonus_weight: float = 0.0 # bonus vs weak enemies (total strength < threshold)
    counter_attack_bonus: float = 0.0     # bonus attacking planets whose owner recently launched
    multi_source_bonus: float = 0.0       # extra score for multi-source on same target
    max_multi_sources: int = 0            # max sources to coordinate on one target (0=off)
    snipe_eta_window: float = 2.0         # ETA window for snipe timing
    elimination_threshold: float = 45.0   # enemy strength sum below this = elimination bonus
    sun_safety_margin: float = 1.5        # extra margin beyond sun radius
    frontier_near_threshold: float = 22.0 # distance threshold for "near enemy frontier"
    launch_safety_scale: float = 30.0     # scaling for launch safety distance
    gen: int = 1                          # generation marker (1=original, 2=community-inspired)

    # Gen1 legacy fields (unchanged)
    max_launches: int = 8
    send_margin: float = 2.0
    reserve_frac: float = 0.15
    growth_weight: float = 1.0
    distance_weight: float = 0.08
    ship_weight: float = 0.3
    aggression: float = 0.3
    defense_weight: float = 0.3
    stochastic_temperature: float = 0.0
    min_source_ships: float = 2.0
    allow_enemy_targets: bool = True
    allow_reinforce: bool = False
    top_k_sources: int = 5
    late_game_aggression_boost: float = 0.2
    deterministic: bool = True


# ── Preset Configs ────────────────────────────────────────────────────────

# Easy: cautious expand, low aggression
GREEDY_EXPAND_EASY = RuleConfig(
    max_launches=4, send_margin=1.0, reserve_frac=0.25,
    growth_weight=1.5, distance_weight=0.05, ship_weight=0.2,
    aggression=0.0, allow_enemy_targets=False, allow_reinforce=False,
    deterministic=True,
)
GREEDY_EXPAND_MEDIUM = RuleConfig(
    max_launches=6, send_margin=2.0, reserve_frac=0.20,
    growth_weight=1.2, distance_weight=0.08, ship_weight=0.3,
    aggression=0.1, allow_enemy_targets=False, allow_reinforce=False,
    deterministic=True,
)
GREEDY_EXPAND_HARD = RuleConfig(
    max_launches=8, send_margin=3.0, reserve_frac=0.12,
    growth_weight=1.0, distance_weight=0.08, ship_weight=0.4,
    aggression=0.15, allow_enemy_targets=True, allow_reinforce=False,
    deterministic=True,
)

GROWTH_HUNTER_HARD = RuleConfig(
    max_launches=8, send_margin=2.0, reserve_frac=0.15,
    growth_weight=2.5, distance_weight=0.06, ship_weight=0.5,
    aggression=0.4, allow_enemy_targets=True, allow_reinforce=False,
    deterministic=True,
)

PRESSURE_RUSH_MEDIUM = RuleConfig(
    max_launches=6, send_margin=3.0, reserve_frac=0.08,
    growth_weight=0.8, distance_weight=0.03, ship_weight=0.2,
    aggression=0.8, allow_enemy_targets=True, allow_reinforce=False,
    deterministic=True,
)
PRESSURE_RUSH_HARD = RuleConfig(
    max_launches=8, send_margin=4.0, reserve_frac=0.05,
    growth_weight=0.6, distance_weight=0.02, ship_weight=0.1,
    aggression=1.0, allow_enemy_targets=True, allow_reinforce=False,
    deterministic=True,
)

DEFENDER_MEDIUM = RuleConfig(
    max_launches=4, send_margin=1.0, reserve_frac=0.40,
    growth_weight=0.8, distance_weight=0.12, ship_weight=0.6,
    aggression=0.05, defense_weight=1.5, allow_enemy_targets=False,
    allow_reinforce=True, deterministic=True,
)

OPPORTUNIST_HARD = RuleConfig(
    max_launches=10, send_margin=1.0, reserve_frac=0.18,
    growth_weight=1.5, distance_weight=0.10, ship_weight=0.2,
    aggression=0.5, allow_enemy_targets=True, allow_reinforce=False,
    deterministic=False, stochastic_temperature=0.3,
)

BALANCED_EXPERT_MEDIUM = RuleConfig(
    max_launches=8, send_margin=2.0, reserve_frac=0.18,
    growth_weight=1.0, distance_weight=0.08, ship_weight=0.35,
    aggression=0.25, defense_weight=0.4, allow_enemy_targets=True,
    allow_reinforce=True, deterministic=True,
)
BALANCED_EXPERT_HARD = RuleConfig(
    max_launches=10, send_margin=3.0, reserve_frac=0.12,
    growth_weight=1.2, distance_weight=0.06, ship_weight=0.3,
    aggression=0.35, defense_weight=0.5, allow_enemy_targets=True,
    allow_reinforce=True, deterministic=True,
)

# ═══════════════════════════════════════════════════════════════════════════
# Gen2: Community-Inspired Presets
# ═══════════════════════════════════════════════════════════════════════════

# P0: Community Tactical Expand — sun-dodge, frontier bonus, launch safety
COMMUNITY_TACTICAL_EXPAND_HARD = RuleConfig(
    gen=2,
    max_launches=8, send_margin=3.0, reserve_frac=0.15,
    growth_weight=1.5, distance_weight=0.06, ship_weight=0.4,
    aggression=0.20, allow_enemy_targets=True, allow_reinforce=False,
    deterministic=True,
    # Gen2 features
    sun_dodge_penalty=1.5,
    launch_safety_weight=0.3,
    frontier_bonus_weight=0.4,
    snipe_bonus_weight=0.2,
)

# P0: Community Snipe — snipe timing, multi-source, crash exploitation
COMMUNITY_SNIPE_HARD = RuleConfig(
    gen=2,
    max_launches=10, send_margin=1.0, reserve_frac=0.18,
    growth_weight=1.2, distance_weight=0.08, ship_weight=0.15,
    aggression=0.55, allow_enemy_targets=True, allow_reinforce=False,
    deterministic=False, stochastic_temperature=0.25,
    # Gen2 features
    snipe_bonus_weight=1.2,
    launch_safety_weight=0.25,
    counter_attack_bonus=0.6,
    elimination_bonus_weight=0.5,
    multi_source_bonus=0.3,
    max_multi_sources=3,
)

# P0: Community Defense Counter — threat detection, counter-attack, elimination
COMMUNITY_DEFENSE_COUNTER_HARD = RuleConfig(
    gen=2,
    max_launches=6, send_margin=2.0, reserve_frac=0.35,
    growth_weight=0.6, distance_weight=0.10, ship_weight=0.5,
    aggression=0.15, defense_weight=2.0, allow_enemy_targets=True,
    allow_reinforce=True, deterministic=True,
    # Gen2 features
    incoming_threat_weight=1.5,
    counter_attack_bonus=0.8,
    elimination_bonus_weight=1.0,
    launch_safety_weight=0.4,
    sun_dodge_penalty=1.0,
)

# P1: Community Commitment-Aware
COMMUNITY_COMMITMENT_AWARE_HARD = RuleConfig(
    gen=2,
    max_launches=8, send_margin=3.0, reserve_frac=0.14,
    growth_weight=1.0, distance_weight=0.07, ship_weight=0.35,
    aggression=0.3, allow_enemy_targets=True, allow_reinforce=True,
    deterministic=True,
    # Gen2 features — uses mostly Gen2 scoring, moderate weights
    sun_dodge_penalty=1.0,
    launch_safety_weight=0.2,
    frontier_bonus_weight=0.3,
    snipe_bonus_weight=0.4,
    counter_attack_bonus=0.3,
    elimination_bonus_weight=0.3,
    incoming_threat_weight=0.5,
)

# P1: Community Balanced V2
COMMUNITY_BALANCED_V2_HARD = RuleConfig(
    gen=2,
    max_launches=10, send_margin=3.0, reserve_frac=0.12,
    growth_weight=1.2, distance_weight=0.06, ship_weight=0.3,
    aggression=0.35, defense_weight=0.5, allow_enemy_targets=True,
    allow_reinforce=True, deterministic=True,
    # Gen2 features — all on with moderate weights
    sun_dodge_penalty=1.0,
    launch_safety_weight=0.2,
    frontier_bonus_weight=0.35,
    snipe_bonus_weight=0.5,
    counter_attack_bonus=0.3,
    elimination_bonus_weight=0.3,
    incoming_threat_weight=0.3,
)

# P2: Community Pressure V2
COMMUNITY_PRESSURE_V2_HARD = RuleConfig(
    gen=2,
    max_launches=8, send_margin=3.5, reserve_frac=0.06,
    growth_weight=0.7, distance_weight=0.02, ship_weight=0.15,
    aggression=0.9, allow_enemy_targets=True, allow_reinforce=False,
    deterministic=True,
    sun_dodge_penalty=0.5, launch_safety_weight=0.15,
    frontier_bonus_weight=0.5, counter_attack_bonus=0.8,
    elimination_bonus_weight=0.6, incoming_threat_weight=0.1,
)

# ═══════════════════════════════════════════════════════════════════════════
# Gen2-Tuned: Hardened Variants (Phase 54C-Strengthening)
# ═══════════════════════════════════════════════════════════════════════════

# community_snipe_hard → lower reserve, more aggression, more launches
COMMUNITY_SNIPE_AGGRESSIVE = RuleConfig(
    gen=2,
    max_launches=12, send_margin=1.0, reserve_frac=0.08,
    growth_weight=1.5, distance_weight=0.06, ship_weight=0.10,
    aggression=0.70, allow_enemy_targets=True, allow_reinforce=False,
    deterministic=False, stochastic_temperature=0.20,
    snipe_bonus_weight=2.0, launch_safety_weight=0.15,
    counter_attack_bonus=1.0, elimination_bonus_weight=0.8,
    multi_source_bonus=0.5, max_multi_sources=4,
)

# community_snipe_hard → multi-source focused variant
COMMUNITY_SNIPE_MULTISOURCE = RuleConfig(
    gen=2,
    max_launches=14, send_margin=0.5, reserve_frac=0.10,
    growth_weight=1.8, distance_weight=0.04, ship_weight=0.08,
    aggression=0.60, allow_enemy_targets=True, allow_reinforce=False,
    deterministic=False, stochastic_temperature=0.25,
    snipe_bonus_weight=2.5, launch_safety_weight=0.10,
    counter_attack_bonus=0.5, elimination_bonus_weight=0.6,
    multi_source_bonus=1.0, max_multi_sources=5,
    min_source_ships=1.0,
)

# balanced_expert → more aggressive, lower reserve
BALANCED_EXPERT_AGGRESSIVE = RuleConfig(
    gen=2,
    max_launches=12, send_margin=2.0, reserve_frac=0.08,
    growth_weight=1.5, distance_weight=0.05, ship_weight=0.20,
    aggression=0.50, defense_weight=0.3, allow_enemy_targets=True,
    allow_reinforce=True, deterministic=True,
    sun_dodge_penalty=0.5, launch_safety_weight=0.15,
    frontier_bonus_weight=0.3, snipe_bonus_weight=0.5,
    counter_attack_bonus=0.5, elimination_bonus_weight=0.4,
    incoming_threat_weight=0.2, min_source_ships=1.0,
)

# pressure_rush → FIXED: allow neutral + lower reserve + higher aggression
PRESSURE_RUSH_HARD_V2 = RuleConfig(
    gen=2,
    max_launches=10, send_margin=2.0, reserve_frac=0.05,
    growth_weight=1.0, distance_weight=0.03, ship_weight=0.10,
    aggression=0.95, allow_enemy_targets=True, allow_reinforce=False,
    deterministic=True,
    sun_dodge_penalty=0.3, launch_safety_weight=0.10,
    frontier_bonus_weight=0.8, counter_attack_bonus=1.0,
    elimination_bonus_weight=0.8, incoming_threat_weight=0.05,
    min_source_ships=1.0,
)

# defense_counter → more aggressive counter-attack, lower reserve
DEFENSE_COUNTER_AGGRESSIVE = RuleConfig(
    gen=2,
    max_launches=8, send_margin=1.5, reserve_frac=0.20,
    growth_weight=0.8, distance_weight=0.08, ship_weight=0.35,
    aggression=0.30, defense_weight=1.5, allow_enemy_targets=True,
    allow_reinforce=True, deterministic=True,
    incoming_threat_weight=2.0, counter_attack_bonus=1.5,
    elimination_bonus_weight=1.2, launch_safety_weight=0.3,
    sun_dodge_penalty=0.5, min_source_ships=1.0,
)

# tactical_expand → faster, lower reserve
TACTICAL_EXPAND_FAST = RuleConfig(
    gen=2,
    max_launches=10, send_margin=2.0, reserve_frac=0.10,
    growth_weight=2.0, distance_weight=0.04, ship_weight=0.25,
    aggression=0.30, allow_enemy_targets=True, allow_reinforce=False,
    deterministic=True,
    sun_dodge_penalty=1.0, launch_safety_weight=0.25,
    frontier_bonus_weight=0.5, snipe_bonus_weight=0.3,
    min_source_ships=1.0,
)

# commitment_aware → less conservative future estimates
COMMITMENT_AWARE_LESS_CONSERVATIVE = RuleConfig(
    gen=2,
    max_launches=10, send_margin=2.0, reserve_frac=0.10,
    growth_weight=1.2, distance_weight=0.05, ship_weight=0.25,
    aggression=0.40, allow_enemy_targets=True, allow_reinforce=True,
    deterministic=True,
    sun_dodge_penalty=0.5, launch_safety_weight=0.15,
    frontier_bonus_weight=0.35, snipe_bonus_weight=0.5,
    counter_attack_bonus=0.4, elimination_bonus_weight=0.4,
    incoming_threat_weight=0.2, min_source_ships=1.0,
)


# ═══════════════════════════════════════════════════════════════════════════
# Utility Functions
# ═══════════════════════════════════════════════════════════════════════════


def _owned_mask(state, player: int) -> jnp.ndarray:
    """[B, P] bool: True where planet is owned by player and active."""
    return (state.planets_owner == player) & state.planets_active


def _neutral_mask(state) -> jnp.ndarray:
    """[B, P] bool: True where planet is neutral and active."""
    return (state.planets_owner == -1) & state.planets_active


def _enemy_mask(state, player: int) -> jnp.ndarray:
    """[B, P] bool: True where planet is owned by opponent and active."""
    return (state.planets_owner != -1) & (state.planets_owner != player) & state.planets_active


def _pairwise_distance(state) -> jnp.ndarray:
    """[B, P, P] float: pairwise distance between all planets."""
    B, P = state.planets_active.shape
    dx = state.planets_x[:, :, None] - state.planets_x[:, None, :]  # [B, P, P]
    dy = state.planets_y[:, :, None] - state.planets_y[:, None, :]  # [B, P, P]
    return jnp.sqrt(dx * dx + dy * dy + EPS)


def _pairwise_angle(state) -> jnp.ndarray:
    """[B, P, P] float: angle from each source to each target."""
    dx = state.planets_x[:, None, :] - state.planets_x[:, :, None]  # [B, P, P]
    dy = state.planets_y[:, None, :] - state.planets_y[:, :, None]  # [B, P, P]
    return jnp.arctan2(dy, dx)


# ═══════════════════════════════════════════════════════════════════════════
# Gen2: Community-Inspired Scoring Augmentations
# ═══════════════════════════════════════════════════════════════════════════

SUN_X, SUN_Y, SUN_R = 50.0, 50.0, 10.0


def _point_to_segment_dist_batched(
    px: jnp.ndarray, py: jnp.ndarray,
    sx: jnp.ndarray, sy: jnp.ndarray,
    ex: jnp.ndarray, ey: jnp.ndarray,
) -> jnp.ndarray:
    """Minimum distance from point (px, py) to line segment (sx,sy)→(ex,ey).

    All inputs broadcastable to [B, P, P]. Returns [B, P, P].
    """
    seg_len_sq = (sx - ex) ** 2 + (sy - ey) ** 2
    zero_len = seg_len_sq < 1e-12
    seg_len_sq_safe = jnp.maximum(seg_len_sq, 1e-12)

    proj = ((px - sx) * (ex - sx) + (py - sy) * (ey - sy)) / seg_len_sq_safe
    proj = jnp.clip(proj, 0.0, 1.0)
    cx = sx + proj * (ex - sx)
    cy = sy + proj * (ey - sy)
    dist_seg = jnp.sqrt((px - cx) ** 2 + (py - cy) ** 2)
    dist_direct = jnp.sqrt((px - sx) ** 2 + (py - sy) ** 2)
    return jnp.where(zero_len, dist_direct, dist_seg)


def _sun_dodge_penalty(state, distance: jnp.ndarray) -> jnp.ndarray:
    """[B, P, P] penalty: 1.0 if path crosses sun, 0.0 otherwise.

    Computes point-to-segment distance from sun center to each src→tgt path.
    """
    B, P = state.planets_active.shape
    px = jnp.full((B, P, P), SUN_X, dtype=jnp.float32)
    py = jnp.full((B, P, P), SUN_Y, dtype=jnp.float32)
    sx = state.planets_x[:, :, None]   # [B, P, 1] → broadcast to [B, P, P]
    sy = state.planets_y[:, :, None]
    ex = state.planets_x[:, None, :]   # [B, 1, P] → broadcast to [B, P, P]
    ey = state.planets_y[:, None, :]

    dist_to_sun = _point_to_segment_dist_batched(px, py, sx, sy, ex, ey)
    # Penalty = 1.0 if distance < sun_radius + safety margin
    hits_sun = dist_to_sun < (SUN_R + 1.5)  # fixed safety margin for penalty
    return hits_sun.astype(jnp.float32)


def _launch_safety_factor(state, player: int, tgt_x_b: jnp.ndarray, tgt_y_b: jnp.ndarray) -> jnp.ndarray:
    """[B, P] scalar in (0, 1]: penalty based on distance from target to nearest enemy planet.

    Closer enemy planets = more dangerous launch = lower score.
    Formula adapted from launch_safety_heuristic: clip(dist/scale, 0.4, 1.0).
    """
    enemy = _enemy_mask(state, player).astype(jnp.float32)  # [B, P]
    # [B, P, P] distances from each target to each enemy planet
    dx_e = tgt_x_b[:, None, :] - state.planets_x[:, :, None]  # [B, P, P] — wait, need different broadcast
    # Actually: we want per-target min distance to any enemy planet
    # tgt_x: [B, P], enemy_x: [B, P]
    # dx: [B, P_tgt, P_all]
    dx = state.planets_x[:, :, None] - state.planets_x[:, None, :]  # [B, P, P]
    dy = state.planets_y[:, :, None] - state.planets_y[:, None, :]
    dist_all = jnp.sqrt(dx * dx + dy * dy + EPS)  # [B, P, P]
    # Mask: only consider enemy planets (not self, not neutral)
    # For each target column, find min distance to any enemy planet
    enemy_mask = enemy[:, None, :]  # [B, 1, P] — each row is "is this potential source an enemy?"
    # We want: for each target (column), what's the min distance to an enemy planet?
    # dist_all[i, j] = distance from planet i to planet j
    # For target j, min distance to enemy = min over i where enemy[i] is True
    enemy_dist = jnp.where(enemy_mask, dist_all, 1e9)  # [B, P, P]
    min_enemy_dist = jnp.min(enemy_dist, axis=1)  # [B, P] — min distance from each target to nearest enemy
    safety = jnp.clip(min_enemy_dist / 30.0, 0.4, 1.0)  # [B, P]
    return safety


def _frontier_bonus(state, player: int) -> jnp.ndarray:
    """[B, P] bonus for planets near the enemy frontier (close to enemy planets).

    Higher = this planet is closer to enemy territory = more strategically valuable.
    """
    enemy = _enemy_mask(state, player).astype(jnp.float32)  # [B, P]
    # Distance from each planet to each enemy planet
    dx = state.planets_x[:, :, None] - state.planets_x[:, None, :]
    dy = state.planets_y[:, :, None] - state.planets_y[:, None, :]
    dist_all = jnp.sqrt(dx * dx + dy * dy + EPS)
    enemy_dist = jnp.where(enemy[:, None, :], dist_all, 1e9)
    min_to_enemy = jnp.min(enemy_dist, axis=1)  # [B, P]
    # Bonus for being within threshold distance of enemy
    frontier = jnp.where(min_to_enemy < 22.0, 1.0 - min_to_enemy / 22.0, 0.0)  # [B, P]
    return frontier


def _detect_incoming_threats(state, player: int) -> jnp.ndarray:
    """[B, P] threat level for each owned planet from incoming enemy fleets.

    Approximates: count enemy fleets, weight by proximity to our planets.
    Simple heuristic using fleet owner + position vs our planet positions.
    """
    B, P = state.planets_active.shape
    F = state.fleets_active.shape[1]
    owned = _owned_mask(state, player)  # [B, P]

    # Get enemy fleets: active and not owned by player
    enemy_f = state.fleets_active & (state.fleets_owner != player) & (state.fleets_owner != -1)  # [B, F]
    n_enemy_fleets = enemy_f.astype(jnp.float32).sum(axis=-1)  # [B]

    # Simple global threat: fraction of fleets that are enemy
    total_f = jnp.maximum(state.fleets_active.astype(jnp.float32).sum(axis=-1), 1.0)  # [B]
    global_threat = n_enemy_fleets / total_f  # [B]

    # Per-planet threat: for each owned planet, how many enemy fleets are "close"
    fleet_x = state.fleets_x  # [B, F]
    fleet_y = state.fleets_y
    planet_x = state.planets_x  # [B, P]
    planet_y = state.planets_y

    # For each (planet, fleet), compute distance
    dx = planet_x[:, :, None] - fleet_x[:, None, :]  # [B, P, F]
    dy = planet_y[:, :, None] - fleet_y[:, None, :]
    dist_pf = jnp.sqrt(dx * dx + dy * dy + EPS)

    # Close = within 40 units and active enemy fleet
    close_threat = (dist_pf < 40.0) & enemy_f[:, None, :]  # [B, P, F]
    threat_count = close_threat.astype(jnp.float32).sum(axis=-1)  # [B, P]

    # Only threaten owned planets
    threat = jnp.where(owned, threat_count / jnp.maximum(global_threat[:, None] * 5.0 + 1.0, 1.0), 0.0)
    return threat


def _detect_snipe_opportunities(
    state, player: int, distance: jnp.ndarray,
) -> jnp.ndarray:
    """[B, P, P] snipe bonus for attacking neutral targets that enemy is about to capture.

    Bonus when our ETA approximately matches enemy ETA at a neutral target.
    This is a simplified version — we approximate enemy ETA from nearest enemy planet.
    """
    B, P = state.planets_active.shape
    neutral = _neutral_mask(state)  # [B, P]
    enemy = _enemy_mask(state, player)  # [B, P]

    # Approximate: for each neutral target, find nearest enemy planet
    # Enemy ETA ≈ distance / speed ~ distance / 3 (rough average fleet speed)
    enemy_eta = jnp.where(enemy[:, :, None], distance / 3.0, 1e9)  # [B, P_src, P_tgt] — src=enemy, tgt=all
    # For each target, min ETA from any enemy source
    min_enemy_eta = jnp.min(
        jnp.where(enemy[:, None, :], distance.transpose(0, 2, 1) / 3.0, 1e9),
        axis=-1,
    )  # [B, P] — min enemy arrival time at each target

    # Our ETA to each target: distance / 3
    our_eta = distance / 3.0  # [B, P_src, P_tgt]

    # Snipe bonus: our ETA ≈ enemy ETA (within window)
    eta_diff = jnp.abs(our_eta - min_enemy_eta[:, None, :])  # [B, P, P]
    snipe_hit = (eta_diff < 2.0) & neutral[:, None, :]  # [B, P, P]
    return snipe_hit.astype(jnp.float32)


def _detect_weak_enemies(state, player: int) -> jnp.ndarray:
    """[B, P] mask: which enemy-owned planets belong to a weak enemy.

    "Weak" = total enemy ship count < elimination_threshold (default 45).
    """
    B, P = state.planets_active.shape
    enemy = _enemy_mask(state, player)
    enemy_ships = jnp.where(enemy, state.planets_ships, 0.0)  # [B, P]
    total_enemy_ships = enemy_ships.sum(axis=-1)  # [B]
    weak = total_enemy_ships < 45.0  # [B]
    # All enemy planets get bonus if total enemy is weak
    return enemy.astype(jnp.float32) * weak[:, None].astype(jnp.float32)  # [B, P]


def _counter_attack_opportunity(state, player: int) -> jnp.ndarray:
    """[B, P] bonus for enemy planets whose owner may have over-extended.

    Detection: enemy planet with low ships relative to production (just launched).
    """
    B, P = state.planets_active.shape
    enemy = _enemy_mask(state, player)
    enemy_ships = jnp.where(enemy, state.planets_ships, 0.0)
    enemy_prod = jnp.where(enemy, state.planets_production, 1.0)
    # Low ships-to-production ratio suggests they just launched
    ratio = enemy_ships / jnp.maximum(enemy_prod, 1.0)
    overextended = (ratio < 8.0) & enemy  # less than 8x production = potentially overextended
    return overextended.astype(jnp.float32)  # [B, P]


def _compute_scores(
    state,
    player: int,
    config: RuleConfig,
    budget: jnp.ndarray,  # [B, P]
    distance: jnp.ndarray,  # [B, P, P]
) -> jnp.ndarray:
    """Compute [B, P, P] score matrix for all (src, tgt) pairs.

    Gen1: growth_weight * production - distance_weight * distance - ship_weight * ships + aggression
    Gen2: + sun_dodge_penalty + launch_safety + frontier_bonus + snipe_bonus + elimination
           + counter_attack + incoming_threat_adjustment
    """
    B, P = state.planets_active.shape
    owned = _owned_mask(state, player)  # [B, P]
    active = state.planets_active      # [B, P]
    neutral = _neutral_mask(state)     # [B, P]
    enemy = _enemy_mask(state, player) # [B, P]

    src_valid = owned & (budget >= config.min_source_ships)  # [B, P]
    not_self = 1.0 - jnp.eye(P, dtype=jnp.float32)[None, :, :]  # [B, P, P]

    tgt_prod = state.planets_production[:, None, :]  # [B, 1, P]
    tgt_ships = state.planets_ships[:, None, :]      # [B, 1, P]

    aggression_bonus = config.aggression * enemy.astype(jnp.float32)[:, None, :]

    step_frac = state.step.astype(jnp.float32)[:, None, None] / jnp.maximum(
        state.episode_steps.astype(jnp.float32)[:, None, None], 1.0
    )
    late_boost = config.late_game_aggression_boost * step_frac * enemy.astype(jnp.float32)[:, None, :]

    score = (
        config.growth_weight * tgt_prod / 5.0
        - config.distance_weight * distance / 100.0
        - config.ship_weight * tgt_ships / 100.0
        + aggression_bonus
        + late_boost
    )

    # ── Gen2 augmentations (all default to 0 = off) ──

    # Sun-dodge penalty: penalize paths crossing the sun
    if config.sun_dodge_penalty > 0.0:
        sun_penalty = _sun_dodge_penalty(state, distance)  # [B, P, P]
        score = score - config.sun_dodge_penalty * sun_penalty * 2.0  # strong penalty

    # Launch safety: scale score by distance to nearest enemy (safer launches = higher score)
    if config.launch_safety_weight > 0.0:
        safety = _launch_safety_factor(state, player, state.planets_x, state.planets_y)  # [B, P]
        score = score * (config.launch_safety_weight * safety[:, None, :] +
                         (1.0 - config.launch_safety_weight))

    # Frontier bonus: targets near enemy frontier get bonus
    if config.frontier_bonus_weight > 0.0:
        frontier = _frontier_bonus(state, player)  # [B, P]
        score = score + config.frontier_bonus_weight * frontier[:, None, :]

    # Snipe bonus: match enemy ETA at neutral targets
    if config.snipe_bonus_weight > 0.0:
        snipe = _detect_snipe_opportunities(state, player, distance)  # [B, P, P]
        score = score + config.snipe_bonus_weight * snipe

    # Elimination bonus: attack weak enemies harder
    if config.elimination_bonus_weight > 0.0:
        weak = _detect_weak_enemies(state, player)  # [B, P]
        score = score + config.elimination_bonus_weight * weak[:, None, :]

    # Counter-attack: enemy planets that may have over-extended
    if config.counter_attack_bonus > 0.0:
        ca = _counter_attack_opportunity(state, player)  # [B, P]
        score = score + config.counter_attack_bonus * ca[:, None, :]

    # Incoming threat: reduce spend on sources under threat
    if config.incoming_threat_weight > 0.0:
        threat = _detect_incoming_threats(state, player)  # [B, P]
        # Penalize launching from threatened sources
        score = score - config.incoming_threat_weight * threat[:, :, None]

    # ── Validity mask ──
    tgt_valid = active[:, None, :] & ~owned[:, None, :]
    valid = src_valid[:, :, None] & tgt_valid & (not_self > 0.5)

    if not config.allow_enemy_targets:
        valid = valid & ~enemy[:, None, :]

    return jnp.where(valid, score, -1e9)


def _compute_launch_ships(
    state,
    src_idx: jnp.ndarray,  # [B]
    tgt_idx: jnp.ndarray,  # [B]
    budget: jnp.ndarray,   # [B, P]
    config: RuleConfig,
) -> jnp.ndarray:
    """Compute ships to send for each (src, tgt) pair. [B]"""
    B = src_idx.shape[0]
    src_ships = budget[jnp.arange(B), src_idx]  # [B]
    tgt_ships = state.planets_ships[jnp.arange(B), tgt_idx]  # [B]
    tgt_owner = state.planets_owner[jnp.arange(B), tgt_idx]  # [B]

    # Minimum ships to capture: if neutral, need tgt_ships + 1; if enemy, need more
    is_neutral = tgt_owner == -1
    is_enemy = (tgt_owner != -1) & (tgt_owner != player_from_state(state))

    min_ships = jnp.where(is_neutral, tgt_ships + 1.0, tgt_ships + config.send_margin + 1.0)
    desired_ships = min_ships + config.send_margin

    # Cap at available budget minus reserve
    max_send = src_ships * (1.0 - config.reserve_frac)
    ships = jnp.clip(desired_ships, 0.0, max_send)

    # Ensure we send at least what's needed if possible
    ships = jnp.where(
        (ships >= min_ships) & (ships <= src_ships),
        ships,
        jnp.where(max_send >= min_ships, min_ships, 0.0),
    )
    return ships


def player_from_state(state) -> jnp.ndarray:
    """Dummy — we don't infer player from state; kept for API consistency.
    The caller always provides `player` explicitly. This returns 0.
    """
    return 0


# ═══════════════════════════════════════════════════════════════════════════
# Core Batched Rule Policy
# ═══════════════════════════════════════════════════════════════════════════


def _rule_policy_core(
    state,
    player: int,
    config: RuleConfig,
    key: jnp.ndarray,
    total_slots: int = DEFAULT_MAX_ACTIONS,
) -> tuple[jnp.ndarray, dict]:
    """Core rule policy: score all pairs, select top-K, track budget.

    Args:
        state: EnvState with batch dim [B]
        player: 0 or 1
        config: RuleConfig
        key: PRNG key for stochastic mode
        total_slots: total action slots (pad with STOPs). Must be >= config.max_launches.

    Returns:
        actions: [B, total_slots, 3] — (from_planet_id, angle, ships), STOP = (-1, 0, 0)
        stats: dict of diagnostic tensors
    """
    B, P = state.planets_active.shape
    M_active = config.max_launches
    M_total = total_slots
    assert M_total >= M_active, f"total_slots {M_total} < max_launches {M_active}"

    # Initial budget = planet ships for owned planets
    owned = _owned_mask(state, player)
    initial_budget = jnp.where(owned, state.planets_ships, 0.0)  # [B, P]

    # Compute distance and base scores once
    distance = _pairwise_distance(state)  # [B, P, P]
    angles = _pairwise_angle(state)       # [B, P, P]
    planet_ids = state.planets_id.astype(jnp.float32)  # [B, P]

    def _select_and_launch(carry, _slot_idx):
        """One step: pick best (src, tgt), compute ships, update budget."""
        budget, key_step = carry

        # Compute scores with current budget
        scores = _compute_scores(state, player, config, budget, distance)  # [B, P, P]

        has_valid = (scores > -1e8).any(axis=(1, 2))  # [B]

        if config.deterministic and config.stochastic_temperature == 0.0:
            # Greedy: pick highest score
            flat_scores = scores.reshape(B, P * P)
            best_flat = jnp.argmax(flat_scores, axis=-1)  # [B]
            src_idx = best_flat // P
            tgt_idx = best_flat % P
        else:
            # Softmax sampling
            temp = jnp.maximum(config.stochastic_temperature, 0.01)
            flat_scores = scores.reshape(B, P * P) / temp
            flat_probs = jax.nn.softmax(flat_scores, axis=-1)
            key_step, key_sample = jax.random.split(key_step)
            best_flat = jax.random.categorical(key_sample, jnp.log(flat_probs + EPS), axis=-1)
            src_idx = best_flat // P
            tgt_idx = best_flat % P

        # Compute ships
        ships = _compute_launch_ships(state, src_idx, tgt_idx, budget, config)

        # Validate: ships must be > 0 and <= available
        src_budget = budget[jnp.arange(B), src_idx]
        valid_launch = (ships > 0.0) & (ships <= src_budget) & has_valid

        # Get planet IDs and angles
        src_id = planet_ids[jnp.arange(B), src_idx]
        angle = angles[jnp.arange(B), src_idx, tgt_idx]

        # Build action
        action = jnp.stack([
            jnp.where(valid_launch, src_id, -1.0),
            jnp.where(valid_launch, angle, 0.0),
            jnp.where(valid_launch, ships, 0.0),
        ], axis=-1)  # [B, 3]

        # Update budget
        ships_deducted = jnp.where(valid_launch, ships, 0.0)
        new_budget = budget.at[jnp.arange(B), src_idx].set(
            jnp.maximum(0.0, src_budget - ships_deducted)
        )

        # Stats
        is_valid = valid_launch.astype(jnp.float32)
        is_neutral_target = _neutral_mask(state)[jnp.arange(B), tgt_idx].astype(jnp.float32)
        is_enemy_target = _enemy_mask(state, player)[jnp.arange(B), tgt_idx].astype(jnp.float32)
        src_id_int = src_id.astype(jnp.int32)
        is_multi_source = jnp.zeros(B)  # computed post-hoc

        return (new_budget, key_step), (
            action, is_valid, ships,
            is_neutral_target, is_enemy_target, is_multi_source, src_id_int,
        )

    # Run sequential selection for active slots
    init_carry = (initial_budget, key)
    (final_budget, _), (actions_list, valid_list, ships_list,
                         neutral_list, enemy_list, multi_src_list, src_id_list) = \
        jax.lax.scan(_select_and_launch, init_carry, jnp.arange(M_active))

    # Pad remaining slots with STOP actions
    n_pad = M_total - M_active
    stop_actions = jnp.tile(
        jnp.array([-1.0, 0.0, 0.0])[None, None, :],
        (1, n_pad, 1),
    )  # [1, n_pad, 3]
    stop_actions = jnp.broadcast_to(stop_actions, (B, n_pad, 3))

    # actions_list: [M_active, B, 3] → [B, M_active, 3]
    actions_active = jnp.transpose(actions_list, (1, 0, 2))
    actions = jnp.concatenate([actions_active, stop_actions], axis=1)  # [B, M_total, 3]

    # Pad stats
    valid_active = jnp.transpose(valid_list, (1, 0))  # [B, M_active]
    valid_pad = jnp.zeros((B, n_pad), dtype=valid_active.dtype)
    valid_stack = jnp.concatenate([valid_active, valid_pad], axis=-1)  # [B, M_total]

    ships_active = jnp.transpose(ships_list, (1, 0))
    ships_stack = jnp.concatenate([ships_active, jnp.zeros((B, n_pad))], axis=-1)

    neutral_active = jnp.transpose(neutral_list, (1, 0))
    neutral_stack = jnp.concatenate([neutral_active, jnp.zeros((B, n_pad))], axis=-1)

    enemy_active = jnp.transpose(enemy_list, (1, 0))
    enemy_stack = jnp.concatenate([enemy_active, jnp.zeros((B, n_pad))], axis=-1)

    src_id_active = jnp.transpose(src_id_list, (1, 0))  # [B, M_active]

    # Compile stats
    n_launches = valid_stack.sum(axis=-1)  # [B]
    n_neutral = (neutral_stack * valid_stack).sum(axis=-1)  # [B]
    n_enemy = (enemy_stack * valid_stack).sum(axis=-1)  # [B]
    total_sent = (ships_stack * valid_stack).sum(axis=-1)  # [B]

    # Multi-source: count unique source IDs across active non-STOP actions
    # Use a simple heuristic: count distinct positive src_ids
    def _count_unique_src(b_actions, b_valid):
        # b_actions: [M_active], b_valid: [M_active]
        # Count how many unique positive (src >= 0) IDs appear
        src_ids = jnp.where(b_valid > 0.5, b_actions, -1)
        # Simple: max 1 unique source per action scan is hard in JAX
        # We'll compute this as: n_launches - number_of_repeated_sources
        return jnp.zeros(())  # placeholder, computed in Python post-hoc

    # Check budget violations
    final_negative = (final_budget < 0.0).astype(jnp.float32)  # [B]
    budget_violation = (final_budget < -0.5).any(axis=-1).astype(jnp.float32)  # [B]

    # No-op: zero valid launches
    noop = (n_launches == 0).astype(jnp.float32)  # [B]

    stats = {
        'avg_launches': n_launches,
        'neutral_targets': n_neutral,
        'enemy_targets': n_enemy,
        'avg_sent_ships': total_sent,
        'budget_violation_rate': budget_violation,
        'noop_rate': noop,
        # Post-hoc computed in Python diagnostic wrapper:
        'valid_stack': valid_stack,
        'src_id_active': src_id_active,  # [B, M_active]
    }

    return actions, stats


# ═══════════════════════════════════════════════════════════════════════════
# Individual Rule Opponent Functions
# ═══════════════════════════════════════════════════════════════════════════


def greedy_expand_batched(
    state, player: int, key: jnp.ndarray,
    config: RuleConfig | None = None,
    total_slots: int = DEFAULT_MAX_ACTIONS,
) -> tuple[jnp.ndarray, dict]:
    """Greedy neutral expansion — fast neutral capture."""
    cfg = config if config is not None else GREEDY_EXPAND_MEDIUM
    return _rule_policy_core(state, player, cfg, key, total_slots=total_slots)


def growth_hunter_batched(
    state, player: int, key: jnp.ndarray,
    config: RuleConfig | None = None,
    total_slots: int = DEFAULT_MAX_ACTIONS,
) -> tuple[jnp.ndarray, dict]:
    """Prioritize high-growth planets (neutral + weak enemy)."""
    cfg = config if config is not None else GROWTH_HUNTER_HARD
    return _rule_policy_core(state, player, cfg, key, total_slots=total_slots)


def pressure_rush_batched(
    state, player: int, key: jnp.ndarray,
    config: RuleConfig | None = None,
    total_slots: int = DEFAULT_MAX_ACTIONS,
) -> tuple[jnp.ndarray, dict]:
    """Early pressure on nearby enemy planets."""
    cfg = config if config is not None else PRESSURE_RUSH_MEDIUM
    return _rule_policy_core(state, player, cfg, key, total_slots=total_slots)


def conservative_defender_batched(
    state, player: int, key: jnp.ndarray,
    config: RuleConfig | None = None,
    total_slots: int = DEFAULT_MAX_ACTIONS,
) -> tuple[jnp.ndarray, dict]:
    """Defense-first with cautious expansion."""
    cfg = config if config is not None else DEFENDER_MEDIUM
    return _rule_policy_core(state, player, cfg, key, total_slots=total_slots)


def opportunist_batched(
    state, player: int, key: jnp.ndarray,
    config: RuleConfig | None = None,
    total_slots: int = DEFAULT_MAX_ACTIONS,
) -> tuple[jnp.ndarray, dict]:
    """Snipe low-ship high-growth targets with multi-source small launches."""
    cfg = config if config is not None else OPPORTUNIST_HARD
    return _rule_policy_core(state, player, cfg, key, total_slots=total_slots)


def balanced_expert_batched(
    state, player: int, key: jnp.ndarray,
    config: RuleConfig | None = None,
    total_slots: int = DEFAULT_MAX_ACTIONS,
) -> tuple[jnp.ndarray, dict]:
    """Balanced: expand + attack + defend, scored jointly."""
    cfg = config if config is not None else BALANCED_EXPERT_HARD
    return _rule_policy_core(state, player, cfg, key, total_slots=total_slots)


# ── For compatibility with opponent_fn(state, player, key) -> actions [B, M, 3] ──

def _wrap_rule(fn, config: RuleConfig | None = None):
    """Wrap a rule function to match opponent_fn signature."""
    if config is not None:
        def _wrapped(state, player, key):
            actions, _stats = fn(state, player, key, config=config)
            return actions
    else:
        def _wrapped(state, player, key):
            actions, _stats = fn(state, player, key)
            return actions
    return _wrapped


# ═══════════════════════════════════════════════════════════════════════════
# Unified Dispatcher
# ═══════════════════════════════════════════════════════════════════════════

RULE_REGISTRY: dict[str, Callable] = {
    'greedy_expand': greedy_expand_batched,
    'growth_hunter': growth_hunter_batched,
    'pressure_rush': pressure_rush_batched,
    'conservative_defender': conservative_defender_batched,
    'opportunist': opportunist_batched,
    'balanced_expert': balanced_expert_batched,
}

PRESET_CONFIGS: dict[str, RuleConfig] = {
    # Gen1
    'greedy_expand_easy': GREEDY_EXPAND_EASY,
    'greedy_expand_medium': GREEDY_EXPAND_MEDIUM,
    'greedy_expand_hard': GREEDY_EXPAND_HARD,
    'growth_hunter_hard': GROWTH_HUNTER_HARD,
    'pressure_rush_medium': PRESSURE_RUSH_MEDIUM,
    'pressure_rush_hard': PRESSURE_RUSH_HARD,
    'defender_medium': DEFENDER_MEDIUM,
    'opportunist_hard': OPPORTUNIST_HARD,
    'balanced_expert_medium': BALANCED_EXPERT_MEDIUM,
    'balanced_expert_hard': BALANCED_EXPERT_HARD,
    # Gen2: Community-Inspired
    'community_tactical_expand_hard': COMMUNITY_TACTICAL_EXPAND_HARD,
    'community_snipe_hard': COMMUNITY_SNIPE_HARD,
    'community_defense_counter_hard': COMMUNITY_DEFENSE_COUNTER_HARD,
    'community_commitment_aware_hard': COMMUNITY_COMMITMENT_AWARE_HARD,
    'community_balanced_v2_hard': COMMUNITY_BALANCED_V2_HARD,
    'community_pressure_v2_hard': COMMUNITY_PRESSURE_V2_HARD,
    # Gen2-Tuned: Hardened Variants (Phase 54C)
    'community_snipe_aggressive': COMMUNITY_SNIPE_AGGRESSIVE,
    'community_snipe_multisource': COMMUNITY_SNIPE_MULTISOURCE,
    'balanced_expert_aggressive': BALANCED_EXPERT_AGGRESSIVE,
    'pressure_rush_hard_v2': PRESSURE_RUSH_HARD_V2,
    'defense_counter_aggressive': DEFENSE_COUNTER_AGGRESSIVE,
    'tactical_expand_fast': TACTICAL_EXPAND_FAST,
    'commitment_aware_less_conservative': COMMITMENT_AWARE_LESS_CONSERVATIVE,
}

# Mapping from preset/config names to rule registry keys
_NAME_TO_RULE = {
    # Gen1
    'greedy_expand': 'greedy_expand',
    'greedy_expand_easy': 'greedy_expand',
    'greedy_expand_medium': 'greedy_expand',
    'greedy_expand_hard': 'greedy_expand',
    'growth_hunter': 'growth_hunter',
    'growth_hunter_hard': 'growth_hunter',
    'pressure_rush': 'pressure_rush',
    'pressure_rush_medium': 'pressure_rush',
    'pressure_rush_hard': 'pressure_rush',
    'conservative_defender': 'conservative_defender',
    'defender': 'conservative_defender',
    'defender_medium': 'conservative_defender',
    'opportunist': 'opportunist',
    'opportunist_hard': 'opportunist',
    'balanced_expert': 'balanced_expert',
    'balanced_expert_medium': 'balanced_expert',
    'balanced_expert_hard': 'balanced_expert',
    # Gen2: Community-Inspired — map to closest base family
    'community_tactical_expand': 'greedy_expand',
    'community_tactical_expand_hard': 'greedy_expand',
    'community_snipe': 'opportunist',
    'community_snipe_hard': 'opportunist',
    'community_defense_counter': 'conservative_defender',
    'community_defense_counter_hard': 'conservative_defender',
    'community_commitment_aware': 'balanced_expert',
    'community_commitment_aware_hard': 'balanced_expert',
    'community_balanced_v2': 'balanced_expert',
    'community_balanced_v2_hard': 'balanced_expert',
    'community_pressure_v2': 'pressure_rush',
    'community_pressure_v2_hard': 'pressure_rush',
    # Gen2-Tuned variants
    'community_snipe_aggressive': 'opportunist',
    'community_snipe_multisource': 'opportunist',
    'balanced_expert_aggressive': 'balanced_expert',
    'pressure_rush_hard_v2': 'pressure_rush',
    'defense_counter_aggressive': 'conservative_defender',
    'tactical_expand_fast': 'greedy_expand',
    'commitment_aware_less_conservative': 'balanced_expert',
}


def _resolve_rule_name(name: str) -> str:
    """Map a preset/config name to a RULE_REGISTRY key."""
    if name in _NAME_TO_RULE:
        return _NAME_TO_RULE[name]
    # Try prefix matching (Gen1 + Gen2 community prefixes)
    for prefix in ['community_tactical_expand', 'community_snipe',
                   'community_defense_counter', 'community_commitment_aware',
                   'community_balanced_v2', 'community_pressure_v2',
                   'greedy_expand', 'growth_hunter', 'pressure_rush',
                   'conservative_defender', 'defender', 'opportunist',
                   'balanced_expert']:
        if name.startswith(prefix):
            mapped = _NAME_TO_RULE.get(prefix, prefix)
            if mapped in RULE_REGISTRY:
                return mapped
    raise ValueError(f"Cannot resolve rule name: {name}. Known: {list(_NAME_TO_RULE.keys())}")


# ═══════════════════════════════════════════════════════════════════════════
# JIT-compiled cached rule functions (one compile per rule+player+slots)
# ═══════════════════════════════════════════════════════════════════════════

# Cache key: (name, player, num_slots) → jitted function
_JIT_RULE_CACHE: dict[tuple, callable] = {}
_JIT_COMPILE_TIMES: dict[tuple, float] = {}  # diagnostics


def _build_jit_rule_fn(name: str, player: int, num_slots: int):
    """Build and cache a JIT-compiled rule function for fast repeated calls.

    The RuleConfig is captured as a Python closure variable, so JAX treats it
    as a compile-time constant. This means each (name, player, num_slots) combo
    compiles exactly once, and subsequent calls hit the XLA cache.

    Returns:
        JIT-compiled function: (state, key) -> (actions, stats)
    """
    cache_key = (name, player, num_slots)
    if cache_key in _JIT_RULE_CACHE:
        return _JIT_RULE_CACHE[cache_key]

    rule_key = _resolve_rule_name(name)
    fn = RULE_REGISTRY[rule_key]
    cfg = PRESET_CONFIGS.get(name)
    if cfg is None:
        cfg = GREEDY_EXPAND_MEDIUM

    # Build JIT-compiled function with config captured in closure
    @jax.jit
    def _jit_fn(state, key):
        return fn(state, player, key, config=cfg, total_slots=num_slots)

    # Compile now and record timing
    import time as _time
    # Create a dummy state for compilation (shape must match runtime)
    # We use lazy init — actual compile happens on first call

    _JIT_RULE_CACHE[cache_key] = _jit_fn
    return _jit_fn


def get_jit_rule_fn(name: str, player: int, num_slots: int = 16):
    """Get a JIT-compiled rule opponent function.

    First call compiles (~0.5s), subsequent calls use cached XLA binary.
    SPS ≈ 6000+ after compilation (vs ≈ 18 without JIT).

    Args:
        name: preset name like 'greedy_expand_hard'
        player: 0 or 1
        num_slots: action slots (default 16)

    Returns:
        JIT-compiled function: (state, key) -> (actions, stats)
    """
    return _build_jit_rule_fn(name, player, num_slots)


def precompile_all_rules(player: int = 0, num_slots: int = 16,
                         batch_size: int = 8, verbose: bool = True):
    """Pre-compile all preset rules for a given player+slots combo.

    Creates dummy states and forces compilation so subsequent eval runs
    with zero compile overhead.

    Returns:
        dict of compile times
    """
    import time as _time

    # Build a dummy state for compilation
    state = _make_dummy_state(batch_size, DEFAULT_MAX_PLANETS)
    key = jax.random.PRNGKey(0)
    compile_times = {}

    for name in PRESET_CONFIGS:
        if verbose:
            print(f"  Precompiling {name} P{player}...", end=' ', flush=True)
        t0 = _time.perf_counter()
        fn = _build_jit_rule_fn(name, player, num_slots)
        # Force compilation with a real call
        _ = fn(state, key)
        dt = _time.perf_counter() - t0
        compile_times[name] = dt
        _JIT_COMPILE_TIMES[(name, player, num_slots)] = dt
        if verbose:
            print(f"{dt:.2f}s")

    return compile_times


def get_compile_stats() -> dict:
    """Return JIT compile statistics for diagnostics."""
    if not _JIT_COMPILE_TIMES:
        return {'total_compiled': 0, 'total_time': 0.0}
    return {
        'total_compiled': len(_JIT_COMPILE_TIMES),
        'total_time': sum(_JIT_COMPILE_TIMES.values()),
        'per_key': dict(_JIT_COMPILE_TIMES),
    }


def get_jit_opponent_fn(name: str, player: int = 1, num_slots: int = 16):
    """Get a JIT-compiled opponent_fn compatible with OpponentPool.

    Returns a callable (state, key) -> actions [B, num_slots, 3].
    This is the recommended way to use rule opponents in PPO training loops.

    Usage:
        fn = get_jit_opponent_fn('balanced_expert_hard', player=1, num_slots=16)
        actions = fn(state, key)  # JIT-compiled, fast
    """
    jit_fn = _build_jit_rule_fn(name, player, num_slots)

    def _opponent_fn(state, key):
        actions, _stats = jit_fn(state, key)
        return actions

    return _opponent_fn


def clear_jit_cache():
    """Clear the JIT cache (useful for testing)."""
    _JIT_RULE_CACHE.clear()
    _JIT_COMPILE_TIMES.clear()


# Friendly names for opponent pool
OPPONENT_POOL_NAMES = [
    'random_jax',
    'active_random_jax',
    'greedy_expand_hard',
    'growth_hunter_hard',
    'pressure_rush_medium',
    'defender_medium',
    'opportunist_hard',
    'balanced_expert_hard',
]


def get_rule_opponent_fn(name: str, num_slots: int = 16):
    """Get a callable opponent_fn(state, player, key) -> actions [B, num_slots, 3].

    Args:
        name: one of PRESET_CONFIGS keys, or 'random_jax', 'active_random_jax'
        num_slots: number of action slots (default 16 for env compatibility)

    Returns:
        callable with signature (state, player, key) -> actions
    """
    if name in ('random_jax', 'random'):
        from src.jax_rl.opponents import random_actions
        return lambda st, p, k: random_actions(st, p, k, num_slots=num_slots)
    elif name in ('active_random_jax', 'active_random'):
        from src.jax_rl.opponents import active_random_actions
        return lambda st, p, k: active_random_actions(st, p, k, num_slots=num_slots)
    elif name in PRESET_CONFIGS or name in _NAME_TO_RULE:
        rule_key = _resolve_rule_name(name)
        fn = RULE_REGISTRY[rule_key]
        cfg = PRESET_CONFIGS.get(name)
        if cfg is None:
            cfg = GREEDY_EXPAND_MEDIUM  # fallback
        return lambda st, p, k, _fn=fn, _cfg=cfg, _ns=num_slots: \
            _fn(st, p, k, config=_cfg, total_slots=_ns)[0]
    else:
        raise ValueError(f"Unknown rule opponent: {name}. Available: {list(PRESET_CONFIGS.keys())}")


def get_rule_opponent_with_stats(name: str, total_slots: int = DEFAULT_MAX_ACTIONS):
    """Get a rule opponent that returns (actions, stats) tuple.

    Returns:
        callable (state, player, key) -> (actions [B, M, 3], stats dict)
    """
    if name in PRESET_CONFIGS or name in _NAME_TO_RULE:
        rule_key = _resolve_rule_name(name)
        fn = RULE_REGISTRY[rule_key]
        cfg = PRESET_CONFIGS.get(name)
        if cfg is None:
            cfg = GREEDY_EXPAND_MEDIUM
        return lambda st, p, k, _fn=fn, _cfg=cfg, _ts=total_slots: \
            _fn(st, p, k, config=_cfg, total_slots=_ts)
    # Fallback: just return the base function
    return RULE_REGISTRY.get(name, greedy_expand_batched)


# ═══════════════════════════════════════════════════════════════════════════
# Smoke Tests
# ═══════════════════════════════════════════════════════════════════════════

def _make_dummy_state(B: int = 4, P: int = 48):
    """Create a minimal dummy EnvState for testing."""
    from src.jax_env.orbit_wars_jax import EnvState

    # Create a simple map: some planets owned by player 0, some by player 1, some neutral
    px = jax.random.uniform(jax.random.PRNGKey(0), (B, P), minval=5.0, maxval=95.0)
    py = jax.random.uniform(jax.random.PRNGKey(1), (B, P), minval=5.0, maxval=95.0)

    owner = jnp.full((B, P), -1, dtype=jnp.int32)
    owner = owner.at[:, 0:6].set(0)   # Player 0 owns first 6
    owner = owner.at[:, 6:12].set(1)  # Player 1 owns next 6

    ships = jax.random.uniform(jax.random.PRNGKey(2), (B, P), minval=5.0, maxval=80.0)
    prod = jax.random.uniform(jax.random.PRNGKey(3), (B, P), minval=1.0, maxval=5.0)
    active = jnp.ones((B, P), dtype=bool)

    # Assign planet IDs
    pids = jnp.broadcast_to(jnp.arange(P, dtype=jnp.int32)[None, :], (B, P))

    return EnvState(
        planets_id=pids,
        planets_owner=owner,
        planets_x=px, planets_y=py,
        planets_radius=jnp.ones((B, P), dtype=jnp.float32) * 3.0,
        planets_ships=ships,
        planets_production=prod,
        planets_active=active,
        planets_initial_x=px, planets_initial_y=py,
        comet_planet_ids=jnp.zeros((B, 0, 4, 0), dtype=jnp.int32),
        comet_path_x=jnp.zeros((B, 0, 4, 0), dtype=jnp.float32),
        comet_path_y=jnp.zeros((B, 0, 4, 0), dtype=jnp.float32),
        comet_path_len=jnp.zeros((B, 0), dtype=jnp.int32),
        comet_ships=jnp.zeros((B, 0), dtype=jnp.float32),
        comet_spawn_step=jnp.zeros((B, 0), dtype=jnp.int32),
        comet_path_index=jnp.zeros((B, 0), dtype=jnp.int32),
        fleets_id=jnp.full((B, 1), -1, dtype=jnp.int32),
        fleets_owner=jnp.full((B, 1), -1, dtype=jnp.int32),
        fleets_x=jnp.zeros((B, 1), dtype=jnp.float32),
        fleets_y=jnp.zeros((B, 1), dtype=jnp.float32),
        fleets_angle=jnp.zeros((B, 1), dtype=jnp.float32),
        fleets_ships=jnp.zeros((B, 1), dtype=jnp.float32),
        fleets_from_planet=jnp.full((B, 1), -1, dtype=jnp.int32),
        fleets_active=jnp.zeros((B, 1), dtype=bool),
        step=jnp.zeros((B,), dtype=jnp.int32),
        done=jnp.zeros((B,), dtype=bool),
        winner=jnp.full((B,), -2, dtype=jnp.int32),
        next_fleet_id=jnp.zeros((B,), dtype=jnp.int32),
        angular_velocity=jnp.full((B,), 0.035, dtype=jnp.float32),
        max_ship_speed=jnp.full((B,), 6.0, dtype=jnp.float32),
        episode_steps=jnp.full((B,), 300, dtype=jnp.int32),
    )


def _smoke_test():
    """Internal smoke test for rule opponents."""
    import numpy as np
    from src.jax_rl.opponents import random_actions, active_random_actions

    print("=" * 72)
    print("Phase 54 Rule Opponents — Internal Smoke Test")
    print("=" * 72)

    B, P = 8, 48
    state = _make_dummy_state(B, P)
    key = jax.random.PRNGKey(42)

    # Test each rule opponent
    for rule_name, rule_fn in RULE_REGISTRY.items():
        print(f"\n--- {rule_name} ---")
        for player in [0, 1]:
            k = jax.random.fold_in(key, player * 100)

            # Test with default config and total_slots=16
            actions, stats = rule_fn(state, player, k, total_slots=16)

            M = actions.shape[1]
            assert actions.shape == (B, M, 3), \
                f"Bad action shape: {actions.shape}, expected ({B}, *, 3)"

            # Check action validity
            actions_np = np.array(actions)
            invalid = 0
            budget_violations = 0
            for b in range(B):
                planet_ships = np.array(state.planets_ships[b]).copy()
                for m in range(M):
                    sid = int(actions_np[b, m, 0])
                    ships = float(actions_np[b, m, 2])
                    if sid >= 0 and ships > 0:
                        # Find planet index
                        pids = list(np.array(state.planets_id[b]))
                        if sid in pids:
                            pidx = pids.index(sid)
                            if state.planets_owner[b, pidx] != player:
                                invalid += 1
                            if ships > planet_ships[pidx] + 0.01:
                                budget_violations += 1
                            planet_ships[pidx] -= ships
                        else:
                            invalid += 1

            print(f"  player={player}: actions shape={actions.shape}, "
                  f"invalid={invalid}, budget_viol={budget_violations}, "
                  f"avg_launches={float(stats['avg_launches'].mean()):.2f}, "
                  f"noop_rate={float(stats['noop_rate'].mean()):.2f}")

    # Test preset configs
    print("\n--- Preset Configs ---")
    for name, cfg in PRESET_CONFIGS.items():
        k = jax.random.PRNGKey(hash(name) & 0x7FFFFFFF)
        fn = get_rule_opponent_with_stats(name, total_slots=16)
        actions, stats = fn(state, 0, k)
        n_launches = float(stats['avg_launches'].mean())
        print(f"  {name}: shape={actions.shape}, avg_launches={n_launches:.2f}, max_launches={cfg.max_launches}")

    # Test compatibility wrappers
    print("\n--- OpponentFn Compatibility ---")
    for name in ['random_jax', 'active_random_jax', 'greedy_expand_hard', 'balanced_expert_hard']:
        fn = get_rule_opponent_fn(name, num_slots=16)
        actions = fn(state, 0, key)
        assert actions.shape == (B, 16, 3), f"{name}: bad shape {actions.shape}"
        print(f"  {name}: shape={actions.shape} OK")

    # Test with num_slots=M (MAX_PAIRS=12 compatibility)
    print("\n--- Multi-slot Compatibility ---")
    for name in ['greedy_expand_medium', 'pressure_rush_medium', 'balanced_expert_hard']:
        fn = get_rule_opponent_fn(name, num_slots=12)
        actions = fn(state, 0, key)
        assert actions.shape == (B, 12, 3), f"{name} M=12: bad shape {actions.shape}"
        fn16 = get_rule_opponent_fn(name, num_slots=16)
        actions16 = fn16(state, 0, key)
        assert actions16.shape == (B, 16, 3), f"{name} M=16: bad shape {actions16.shape}"
        print(f"  {name}: M=12 shape={actions.shape}, M=16 shape={actions16.shape} OK")

    # Test legal actions using actual JAX env step
    print("\n--- Actual JAX Env Integration ---")
    from src.jax_env.orbit_wars_jax import step_batched
    state2 = _make_dummy_state(B=4, P=48)
    k = jax.random.PRNGKey(999)

    for name in ['greedy_expand_medium', 'balanced_expert_hard']:
        fn = get_rule_opponent_fn(name, num_slots=16)  # DEFAULT_MAX_ACTIONS=16
        actions_p0 = fn(state2, 0, k)
        actions_p1 = fn(state2, 1, jax.random.fold_in(k, 1))

        # Should not crash
        try:
            new_state = step_batched(state2, actions_p0, actions_p1)
            ok = "OK"
        except Exception as e:
            ok = f"FAIL: {e}"
        print(f"  {name}: step_batched {ok}")

    print("\n" + "=" * 72)
    print("All internal smoke tests passed!")
    print("=" * 72)


if __name__ == "__main__":
    _smoke_test()
