"""G3 Candidate — action representation, normalization, and grouping.

CandidateAction: a single move proposal from one expert.
CandidateGroup: actions grouped by source-target pair with combined ship total.

Target resolution uses geometric projection: from source planet position along
the launch angle, find the planet whose center is closest to the ray.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


# ---------------------------------------------------------------
# Action-class taxonomy
# ---------------------------------------------------------------
ACTION_CLASS_ATTACK = "attack"
ACTION_CLASS_DEFEND = "defend"
ACTION_CLASS_EXPAND = "expand"
ACTION_CLASS_UNKNOWN = "unknown"


@dataclass
class CandidateAction:
    """A single action proposed by one expert."""

    source: int
    target: int
    ships: int
    angle: float
    expert_name: str
    raw_action: list  # original [src, angle, ships] from expert
    action_class: str = ACTION_CLASS_UNKNOWN
    phase: str = "mid"
    score: float = 0.0
    score_components: dict[str, float] = field(default_factory=dict)

    def __repr__(self) -> str:
        return (f"Candidate({self.expert_name} src={self.source} tgt={self.target} "
                f"ships={self.ships} cls={self.action_class} score={self.score:.3f})")


@dataclass
class CandidateGroup:
    """Actions grouped by (source, target) pair.

    Collapses multiple experts voting for the same (src, tgt) into a single
    group with combined ships and consensus tracking.
    """

    source: int
    target: int
    action_class: str = ACTION_CLASS_UNKNOWN
    actions: list[CandidateAction] = field(default_factory=list)
    total_ships: int = 0
    max_ships: int = 0
    min_ships: int = 0
    expert_count: int = 0
    expert_names: list[str] = field(default_factory=list)
    consensus_score: float = 0.0
    final_score: float = 0.0

    def add(self, action: CandidateAction) -> None:
        self.actions.append(action)
        self.total_ships += action.ships
        self.max_ships = max(self.max_ships, action.ships) if self.actions else action.ships
        self.min_ships = min(self.min_ships, action.ships) if len(self.actions) > 1 else action.ships
        self.expert_count = len(self.actions)
        if action.expert_name not in self.expert_names:
            self.expert_names.append(action.expert_name)

    def recompute(self) -> None:
        if not self.actions:
            return
        ships_list = [a.ships for a in self.actions]
        self.total_ships = sum(ships_list)
        self.max_ships = max(ships_list)
        self.min_ships = min(ships_list)
        self.expert_count = len(self.actions)
        self.expert_names = sorted(set(a.expert_name for a in self.actions))


# ---------------------------------------------------------------
# Phase classification
# ---------------------------------------------------------------

def classify_phase(step: int, total_steps: int = 500) -> str:
    if total_steps <= 0:
        total_steps = 500
    progress = step / total_steps
    if progress < 0.15:
        return "early"
    elif progress < 0.70:
        return "mid"
    else:
        return "late"


# ---------------------------------------------------------------
# Action-class classification
# ---------------------------------------------------------------

def classify_action(source: int, target: int, player_id: int,
                    planet_owners: dict[int, int]) -> str:
    target_owner = planet_owners.get(target, -1)
    if target_owner == -1:
        return ACTION_CLASS_EXPAND
    elif target_owner == player_id:
        return ACTION_CLASS_DEFEND
    else:
        return ACTION_CLASS_ATTACK


# ---------------------------------------------------------------
# Planet position extraction
# ---------------------------------------------------------------

def extract_planet_info(obs) -> tuple[dict[int, tuple[float, float]],
                                        dict[int, int], dict[int, int]]:
    """Extract planet positions, owners, and ship counts from observation.

    Returns (positions, owners, ships) where positions maps id→(x,y).
    Handles both dict and object observation formats.
    """
    if isinstance(obs, dict):
        raw_planets = obs.get("planets", [])
    else:
        raw_planets = getattr(obs, "planets", [])

    positions: dict[int, tuple[float, float]] = {}
    owners: dict[int, int] = {}
    ships: dict[int, int] = {}

    for p in raw_planets:
        if isinstance(p, (list, tuple)):
            pid = int(p[0])
            owner = int(p[1])
            x = float(p[2])
            y = float(p[3])
            s = int(p[5])
        else:
            pid = int(p.id)
            owner = int(p.owner)
            x = float(p.x)
            y = float(p.y)
            s = int(p.ships)

        positions[pid] = (x, y)
        owners[pid] = owner
        ships[pid] = s

    return positions, owners, ships


# ---------------------------------------------------------------
# Target resolution via geometry
# ---------------------------------------------------------------

def resolve_target(source_id: int, angle_rad: float,
                   positions: dict[int, tuple[float, float]],
                   exclude_ids: set[int] | None = None) -> int:
    """Find the planet closest to the ray from source_id along angle_rad.

    angle_rad is in radians (matching the Orbit Wars action format).
    Uses angular distance: for each other planet, compute the ray angle from
    source to that planet; return the one with minimal angular difference.
    """
    if source_id not in positions:
        return -1

    sx, sy = positions[source_id]
    ray_dx = math.cos(angle_rad)
    ray_dy = math.sin(angle_rad)
    ray_len = math.hypot(ray_dx, ray_dy)
    if ray_len < 1e-9:
        return -1
    ray_dx /= ray_len
    ray_dy /= ray_len

    exclude = exclude_ids or set()
    best_target = -1
    best_angular_dist = float("inf")

    for pid, (px, py) in positions.items():
        if pid == source_id or pid in exclude:
            continue
        tdx = px - sx
        tdy = py - sy
        tdist = math.hypot(tdx, tdy)
        if tdist < 1e-6:
            continue
        tdx /= tdist
        tdy /= tdist

        dot = ray_dx * tdx + ray_dy * tdy
        dot = max(-1.0, min(1.0, dot))
        angular_dist = math.acos(dot)

        if angular_dist < best_angular_dist:
            best_angular_dist = angular_dist
            best_target = pid

    return best_target


# ---------------------------------------------------------------
# Normalization and validation
# ---------------------------------------------------------------

def normalize_action(raw_move: list, expert_name: str, player_id: int,
                     positions: dict[int, tuple[float, float]],
                     owners: dict[int, int],
                     ships_map: dict[int, int]) -> CandidateAction | None:
    """Convert a raw expert move into a validated CandidateAction.

    Returns None if the move is invalid.
    """
    if not isinstance(raw_move, (list, tuple)) or len(raw_move) != 3:
        return None

    src_id = int(raw_move[0])
    angle = float(raw_move[1])
    ships = int(raw_move[2])

    if ships <= 0:
        return None
    if src_id not in owners:
        return None
    if owners.get(src_id) != player_id:
        return None

    available = ships_map.get(src_id, 0)
    ships = min(ships, available)
    if ships <= 0:
        return None

    target = resolve_target(src_id, angle, positions, exclude_ids={src_id})
    if target < 0:
        return None

    return CandidateAction(
        source=src_id,
        target=target,
        ships=ships,
        angle=angle,
        expert_name=expert_name,
        raw_action=list(raw_move),
        action_class=classify_action(src_id, target, player_id, owners),
    )


# ---------------------------------------------------------------
# Grouping
# ---------------------------------------------------------------

def group_candidates(actions: list[CandidateAction],
                     total_experts: int = 5) -> list[CandidateGroup]:
    """Group candidate actions by (source, target) pair.

    Each group tracks consensus_score = expert_count / total_experts.
    """
    groups: dict[tuple[int, int], CandidateGroup] = {}

    for action in actions:
        key = (action.source, action.target)
        if key not in groups:
            groups[key] = CandidateGroup(
                source=action.source,
                target=action.target,
                action_class=action.action_class,
            )
        groups[key].add(action)

    for grp in groups.values():
        grp.consensus_score = grp.expert_count / max(total_experts, 1)

    return list(groups.values())
