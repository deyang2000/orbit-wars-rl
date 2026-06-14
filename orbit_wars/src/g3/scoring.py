"""G3 Scoring — multi-component candidate scoring with phase-specific weights.

Score = expert_prior + consensus_score + target_value + source_safety
      + phase_bonus + timing_score - risk_penalty - waste_penalty

Phase-specific weights tune which experts and action classes get priority
at different stages of the game.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from src.g3.candidate import (
    ACTION_CLASS_ATTACK,
    ACTION_CLASS_DEFEND,
    ACTION_CLASS_EXPAND,
    CandidateAction,
    CandidateGroup,
)
from src.g3.features import BoardFeatures


# ---------------------------------------------------------------
# Expert prior weights (normalized from Phase 2 ELO ratings)
# ---------------------------------------------------------------
EXPERT_PRIOR: dict[str, float] = {
    "marco_dg_v3":   1.00,
    "launch_safety": 0.92,
    "lb1224":        0.78,
    "heuristic":      0.64,
    "robust":         0.50,
}

EXPERT_PRIOR_BY_PHASE: dict[str, dict[str, float]] = {
    "early": {
        "marco_dg_v3":   1.20,
        "launch_safety": 1.10,
        "lb1224":        0.60,
        "heuristic":     0.30,
        "robust":        0.30,
    },
    "mid": {
        "marco_dg_v3":   1.00,
        "launch_safety": 0.92,
        "lb1224":        0.78,
        "heuristic":     0.64,
        "robust":        0.50,
    },
    "late": {
        "marco_dg_v3":   0.50,
        "launch_safety": 0.50,
        "lb1224":        0.70,
        "heuristic":     1.10,
        "robust":        0.90,
    },
}

# Phase-specific action class bonuses
ACTION_CLASS_BONUS: dict[str, dict[str, float]] = {
    "early": {ACTION_CLASS_EXPAND: 0.15, ACTION_CLASS_ATTACK: -0.10, ACTION_CLASS_DEFEND: 0.05},
    "mid":   {ACTION_CLASS_EXPAND: 0.05, ACTION_CLASS_ATTACK: 0.10, ACTION_CLASS_DEFEND: 0.10},
    "late":  {ACTION_CLASS_EXPAND: -0.10, ACTION_CLASS_ATTACK: 0.20, ACTION_CLASS_DEFEND: 0.15},
}

# Consensus boost per agreeing expert (beyond the first)
CONSENSUS_BOOST_PER_EXPERT = 0.12
MAX_CONSENSUS_BOOST = 0.50


@dataclass
class ScoreConfig:
    """Weights for the linear score combination."""

    w_expert: float = 0.25
    w_consensus: float = 0.20
    w_target: float = 0.15
    w_source_safety: float = 0.10
    w_phase: float = 0.08
    w_timing: float = 0.10
    w_risk: float = 0.10
    w_waste: float = 0.05


@dataclass
class ScoreContext:
    """Context passed through the scoring pipeline."""

    phase: str = "mid"
    player_id: int = 0
    positions: dict[int, tuple[float, float]] = field(default_factory=dict)
    owners: dict[int, int] = field(default_factory=dict)
    ships_map: dict[int, int] = field(default_factory=dict)
    productions: dict[int, float] = field(default_factory=dict)
    features: BoardFeatures | None = None
    config: ScoreConfig = field(default_factory=ScoreConfig)


def _expert_prior_score(action: CandidateAction, ctx: ScoreContext) -> float:
    phase_priors = EXPERT_PRIOR_BY_PHASE.get(ctx.phase, EXPERT_PRIOR_BY_PHASE["mid"])
    return phase_priors.get(action.expert_name, 0.40)


def _consensus_score(group: CandidateGroup, ctx: ScoreContext) -> float:
    if group.expert_count <= 1:
        return 0.0
    boost = min((group.expert_count - 1) * CONSENSUS_BOOST_PER_EXPERT, MAX_CONSENSUS_BOOST)
    return boost


def _target_value_score(action: CandidateAction, ctx: ScoreContext) -> float:
    """Score based on target planet value: production, ownership, ship count."""
    target = action.target
    prod = ctx.productions.get(target, 0.0)
    owner = ctx.owners.get(target, -1)
    t_ships = ctx.ships_map.get(target, 0)

    score = 0.0

    # Production value (normalized to ~[0, 1])
    score += min(prod / 8.0, 1.0) * 0.5

    # Capture value: neutral high, enemy higher
    if owner == -1:
        score += 0.2
    elif owner != ctx.player_id and owner >= 0:
        score += 0.35
        score += min(t_ships / 100.0, 1.0) * 0.15

    # Defend value: higher when planet is threatened
    if owner == ctx.player_id:
        if ctx.features and target in ctx.features.threatened_planets:
            score += 0.30
        score += min(prod / 4.0, 1.0) * 0.2

    return min(score, 1.0)


def _source_safety_score(action: CandidateAction, ctx: ScoreContext) -> float:
    """Score how safe it is to launch from this source."""
    src = action.source
    s_ships = ctx.ships_map.get(src, 0)
    if s_ships <= 0:
        return -0.5

    # How many ships remain after this launch
    remaining_after = s_ships - action.ships
    if remaining_after < 0:
        return -0.3

    # Safety: keep a minimum garrison
    min_garrison = 5
    if remaining_after >= min_garrison:
        return 0.15
    elif remaining_after > 0:
        return 0.05
    else:
        return -0.10


def _phase_bonus(action: CandidateAction, ctx: ScoreContext) -> float:
    bonuses = ACTION_CLASS_BONUS.get(ctx.phase, ACTION_CLASS_BONUS["mid"])
    return bonuses.get(action.action_class, 0.0)


def _timing_score(action: CandidateAction, ctx: ScoreContext) -> float:
    """Score based on game timing and action appropriateness."""
    if ctx.phase == "early":
        if action.action_class == ACTION_CLASS_EXPAND:
            return 0.10
    elif ctx.phase == "late":
        if action.action_class == ACTION_CLASS_ATTACK:
            return 0.12
        if action.action_class == ACTION_CLASS_DEFEND and ctx.features:
            if ctx.features.ship_ratio < 0.8:
                return 0.10
    return 0.0


def _risk_penalty(action: CandidateAction, ctx: ScoreContext) -> float:
    """Penalize risky launches."""
    penalty = 0.0

    # Sending too many ships from a single planet is risky
    src_ships = ctx.ships_map.get(action.source, 0)
    if src_ships > 0:
        fraction = action.ships / src_ships
        if fraction > 0.8:
            penalty += 0.15
        elif fraction > 0.6:
            penalty += 0.05

    # Targeting a heavily defended enemy planet
    target = action.target
    t_owner = ctx.owners.get(target, -1)
    t_ships = ctx.ships_map.get(target, 0)
    if t_owner != ctx.player_id and t_owner >= 0:
        if action.ships < t_ships:
            penalty += min(0.25, (t_ships - action.ships) / max(t_ships, 1) * 0.25)

    return min(penalty, 0.40)


def _waste_penalty(action: CandidateAction, ctx: ScoreContext) -> float:
    """Penalize over-sending (wasteful use of ships)."""
    target = action.target
    t_owner = ctx.owners.get(target, -1)
    t_ships = ctx.ships_map.get(target, 0)

    if t_owner == -1:
        # Neutral: penalty if sending >> needed
        needed = t_ships + 5
        if action.ships > needed * 2:
            return 0.08
    elif t_owner == ctx.player_id:
        # Defending: penalty for over-reinforcing
        if action.ships > 50 and t_ships > 30:
            return 0.05

    return 0.0


def score_candidate(action: CandidateAction, group: CandidateGroup | None,
                    ctx: ScoreContext) -> float:
    """Compute the total score for a single candidate action."""
    cfg = ctx.config

    s_expert = _expert_prior_score(action, ctx)
    s_consensus = _consensus_score(group, ctx) if group else 0.0
    s_target = _target_value_score(action, ctx)
    s_source = _source_safety_score(action, ctx)
    s_phase = _phase_bonus(action, ctx)
    s_timing = _timing_score(action, ctx)
    s_risk = _risk_penalty(action, ctx)
    s_waste = _waste_penalty(action, ctx)

    total = (
        cfg.w_expert * s_expert
        + cfg.w_consensus * s_consensus
        + cfg.w_target * s_target
        + cfg.w_source_safety * s_source
        + cfg.w_phase * s_phase
        + cfg.w_timing * s_timing
        - cfg.w_risk * s_risk
        - cfg.w_waste * s_waste
    )

    action.score = total
    action.score_components = {
        "expert": s_expert,
        "consensus": s_consensus,
        "target": s_target,
        "source_safety": s_source,
        "phase": s_phase,
        "timing": s_timing,
        "risk": -(cfg.w_risk * s_risk),
        "waste": -(cfg.w_waste * s_waste),
    }

    return total


def score_groups(groups: list[CandidateGroup], ctx: ScoreContext) -> list[CandidateGroup]:
    """Score all groups and compute per-group final_score.

    The group final_score is the max individual action score in the group
    plus the consensus bonus.
    """
    for grp in groups:
        if not grp.actions:
            continue
        best_score = -999.0
        for action in grp.actions:
            s = score_candidate(action, grp, ctx)
            if s > best_score:
                best_score = s
        grp.final_score = best_score + _consensus_score(grp, ctx)

    return groups
