"""Correct board state parsing from raw observation.

Planet format (kaggle source): [id, owner, x, y, radius, ships, production]
  p[0]=id, p[1]=owner, p[2]=x, p[3]=y, p[4]=radius, p[5]=ships, p[6]=production
Fleet format (kaggle source):  [id, owner, x, y, angle, from_planet_id, ships]
  f[0]=id, f[1]=owner, f[2]=x, f[3]=y, f[4]=angle, f[5]=from_planet_id, f[6]=ships

Single source of truth for planet/fleet index interpretation.
Used by both gate extraction (offline) and G3 features (online).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


@dataclass
class BoardState:
    """Snapshot of the game state for one player, with correct indices."""
    # Metadata
    episode_id: int = 0
    date: str = ""
    step: int = 0
    total_steps: int = 500
    player_id: int = 0
    opponent_id: int = 1

    # Planet counts
    total_planets: int = 0
    my_planets: int = 0
    enemy_planets: int = 0
    neutral_planets: int = 0

    # Ship counts
    my_ships: int = 0
    enemy_ships: int = 0
    neutral_ships: int = 0

    # Production (growth rate, p[6])
    my_growth: float = 0.0
    enemy_growth: float = 0.0
    neutral_growth: float = 0.0

    # Fleet counts
    my_fleets: int = 0
    my_fleet_ships: int = 0
    enemy_fleets: int = 0
    enemy_fleet_ships: int = 0

    # Derived
    ship_balance: float = 1.0
    growth_balance: float = 1.0
    planet_balance: float = 1.0

    # Planet IDs for advanced features
    my_planet_ids: list[int] = field(default_factory=list)
    enemy_planet_ids: list[int] = field(default_factory=list)
    neutral_planet_ids: list[int] = field(default_factory=list)

    # Positional
    my_centroid: tuple[float, float] = (50.0, 50.0)
    enemy_centroid: tuple[float, float] = (50.0, 50.0)

    # Shared with features.py — avoid dual parsing
    positions: dict[int, tuple[float, float]] = field(default_factory=dict)
    owners: dict[int, int] = field(default_factory=dict)
    planet_productions: dict[int, float] = field(default_factory=dict)
    planet_ships_map: dict[int, int] = field(default_factory=dict)
    enemy_fleet_origins: list[int] = field(default_factory=list)


def parse_observation(obs: Any, episode_id: int = 0, date: str = "",
                      total_steps: int = 500) -> BoardState:
    """Parse a raw observation dict into a BoardState.

    Args:
        obs: Observation dict (from episode replay or live env).
        episode_id: Episode ID from replay metadata.
        date: Date string from replay directory name.
        total_steps: Total steps in this episode (for step_ratio).

    Returns:
        BoardState with all fields populated.
    """
    # Normalize to dict
    if isinstance(obs, dict):
        o = obs
    else:
        o = {k: getattr(obs, k, None) for k in dir(obs) if not k.startswith("_")}

    b = BoardState()
    b.episode_id = episode_id
    b.date = date
    b.step = int(o.get("step", 0))
    b.total_steps = max(total_steps, 1)
    b.player_id = int(o.get("player", 0))
    b.opponent_id = 1 - b.player_id

    raw_planets = o.get("planets", [])
    raw_fleets = o.get("fleets", [])

    # --- Planet parsing (CORRECT indices) ---
    # Planet: [id, owner, x, y, radius, ships, production]
    positions: dict[int, tuple[float, float]] = {}

    for p in raw_planets:
        if not p:
            continue
        if isinstance(p, (list, tuple)):
            pid = int(p[0])
            owner = int(p[1])
            ships = int(p[5]) if len(p) > 5 else 0
            prod = float(p[6]) if len(p) > 6 else 0.0
            x = float(p[2]) if len(p) > 2 else 0.0
            y = float(p[3]) if len(p) > 3 else 0.0
        else:
            pid = int(p.id)
            owner = int(p.owner)
            ships = int(p.ships)
            prod = float(getattr(p, "production", 0))
            x = float(p.x)
            y = float(p.y)

        b.positions[pid] = (x, y)
        b.owners[pid] = owner
        b.planet_productions[pid] = prod
        b.planet_ships_map[pid] = ships
        b.total_planets += 1

        if owner == b.player_id:
            b.my_planets += 1
            b.my_ships += ships
            b.my_growth += prod
            b.my_planet_ids.append(pid)
        elif owner < 0 or owner is None:
            b.neutral_planets += 1
            b.neutral_ships += ships
            b.neutral_growth += prod
            b.neutral_planet_ids.append(pid)
        else:
            b.enemy_planets += 1
            b.enemy_ships += ships
            b.enemy_growth += prod
            b.enemy_planet_ids.append(pid)

    # --- Fleet parsing (CORRECT indices) ---
    # Fleet: [id, owner, x, y, angle, from_planet_id, ships]
    for f in raw_fleets:
        if not f:
            continue
        if isinstance(f, (list, tuple)):
            fowner = int(f[1]) if len(f) > 1 else -1
            fships = int(f[6]) if len(f) > 6 else 0
            ffrom = int(f[5]) if len(f) > 5 else -1
        else:
            fowner = int(getattr(f, "owner", -1))
            fships = int(getattr(f, "ships", 0))
            ffrom = int(getattr(f, "from_planet_id", getattr(f, "origin", -1)))

        if fowner == b.player_id:
            b.my_fleets += 1
            b.my_fleet_ships += fships
        elif fowner >= 0:
            b.enemy_fleets += 1
            b.enemy_fleet_ships += fships
            if ffrom >= 0:
                b.enemy_fleet_origins.append(ffrom)

    # --- Derived ---
    b.ship_balance = b.my_ships / max(b.enemy_ships, 1)
    b.growth_balance = b.my_growth / max(b.enemy_growth, 0.01)
    b.planet_balance = b.my_planets / max(b.enemy_planets, 1)

    # Centroid
    if b.my_planet_ids and b.positions:
        my_xs = [b.positions[pid][0] for pid in b.my_planet_ids if pid in b.positions]
        my_ys = [b.positions[pid][1] for pid in b.my_planet_ids if pid in b.positions]
        if my_xs:
            b.my_centroid = (sum(my_xs) / len(my_xs), sum(my_ys) / len(my_ys))

    if b.enemy_planet_ids and b.positions:
        exs = [b.positions[pid][0] for pid in b.enemy_planet_ids if pid in b.positions]
        eys = [b.positions[pid][1] for pid in b.enemy_planet_ids if pid in b.positions]
        if exs:
            b.enemy_centroid = (sum(exs) / len(exs), sum(eys) / len(eys))

    return b
