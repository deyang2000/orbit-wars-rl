"""G3 Features — board feature extraction for situational awareness.

Extracts step, phase, planet counts, ship totals, production, threats,
frontline planets, and other heuristics used by the scoring and arbiter modules.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from src.g3.candidate import extract_planet_info


@dataclass
class BoardFeatures:
    """Snapshot of the game state for one player."""

    step: int = 0
    total_steps: int = 500
    phase: str = "mid"
    player_id: int = 0
    num_players: int = 2

    # Planet counts
    total_planets: int = 0
    my_planets: int = 0
    enemy_planets: int = 0
    neutral_planets: int = 0

    # Ship counts
    my_total_ships: int = 0
    enemy_total_ships: int = 0
    my_avg_ships_per_planet: float = 0.0

    # Production
    my_total_production: float = 0.0
    enemy_total_production: float = 0.0

    # Positional
    my_centroid: tuple[float, float] = (50.0, 50.0)
    enemy_centroid: tuple[float, float] = (50.0, 50.0)
    frontline_planets: list[int] = field(default_factory=list)
    rear_planets: list[int] = field(default_factory=list)

    # Threat
    incoming_enemy_fleets: int = 0
    incoming_enemy_ships: int = 0
    threatened_planets: list[int] = field(default_factory=list)

    # Production planet control
    my_high_prod_planets: int = 0
    enemy_high_prod_planets: int = 0

    # Ship ratios
    ship_ratio: float = 1.0
    production_ratio: float = 1.0

    # Useful subsets
    my_planet_ids: list[int] = field(default_factory=list)
    enemy_planet_ids: list[int] = field(default_factory=list)
    neutral_planet_ids: list[int] = field(default_factory=list)


def extract_features(obs: Any, total_steps: int = 500) -> BoardFeatures:
    """Extract board features from an observation."""
    from src.g3.candidate import classify_phase

    f = BoardFeatures()

    # Player info
    if isinstance(obs, dict):
        f.step = int(obs.get("step", 0))
        f.player_id = int(obs.get("player", 0))
        players = obs.get("players", [])
        raw_planets = obs.get("planets", [])
        raw_fleets = obs.get("expeditions", obs.get("fleets", []))
    else:
        f.step = int(getattr(obs, "step", 0))
        f.player_id = int(getattr(obs, "player", 0))
        players = getattr(obs, "players", [])
        raw_planets = getattr(obs, "planets", [])
        raw_fleets = getattr(obs, "expeditions", getattr(obs, "fleets", []))

    f.total_steps = total_steps
    f.phase = classify_phase(f.step, total_steps)
    f.num_players = max(2, len(players) if isinstance(players, list) else 2)

    # Planet iteration
    positions: dict[int, tuple[float, float]] = {}
    owners: dict[int, int] = {}
    ships_map: dict[int, int] = {}
    productions: dict[int, float] = {}

    for p in raw_planets:
        if isinstance(p, (list, tuple)):
            pid = int(p[0])
            owner = int(p[1])
            x = float(p[2])
            y = float(p[3])
            prod = float(p[4]) if len(p) > 4 else 0.0
            ships = int(p[5]) if len(p) > 5 else 0
        else:
            pid = int(p.id)
            owner = int(p.owner)
            x = float(p.x)
            y = float(p.y)
            prod = float(getattr(p, "production", 0))
            ships = int(getattr(p, "ships", 0))

        positions[pid] = (x, y)
        owners[pid] = owner
        ships_map[pid] = ships
        productions[pid] = prod

        f.total_planets += 1
        if owner == f.player_id:
            f.my_planets += 1
            f.my_total_ships += ships
            f.my_total_production += prod
            f.my_planet_ids.append(pid)
            if prod >= 4.0:
                f.my_high_prod_planets += 1
        elif owner == -1 or owner is None:
            f.neutral_planets += 1
            f.neutral_planet_ids.append(pid)
        else:
            f.enemy_planets += 1
            f.enemy_total_ships += ships
            f.enemy_total_production += prod
            f.enemy_planet_ids.append(pid)
            if prod >= 4.0:
                f.enemy_high_prod_planets += 1

    # Centroid
    if f.my_planet_ids:
        my_xs = [positions[pid][0] for pid in f.my_planet_ids]
        my_ys = [positions[pid][1] for pid in f.my_planet_ids]
        f.my_centroid = (sum(my_xs) / len(my_xs), sum(my_ys) / len(my_ys))

    if f.enemy_planet_ids:
        exs = [positions[pid][0] for pid in f.enemy_planet_ids]
        eys = [positions[pid][1] for pid in f.enemy_planet_ids]
        f.enemy_centroid = (sum(exs) / len(exs), sum(eys) / len(eys))

    # Average ships
    f.my_avg_ships_per_planet = f.my_total_ships / max(f.my_planets, 1)

    # Ratios
    f.ship_ratio = f.my_total_ships / max(f.enemy_total_ships, 1)
    f.production_ratio = f.my_total_production / max(f.enemy_total_production, 0.01)

    # Frontline detection: my planets near enemy planets
    if f.my_planet_ids and f.enemy_planet_ids:
        for my_pid in f.my_planet_ids:
            mx, my = positions[my_pid]
            min_dist = float("inf")
            for en_pid in f.enemy_planet_ids:
                ex, ey = positions[en_pid]
                d = math.hypot(mx - ex, my - ey)
                min_dist = min(min_dist, d)
            if min_dist < 35.0:  # heuristic frontline threshold
                f.frontline_planets.append(my_pid)
            else:
                f.rear_planets.append(my_pid)
    elif f.my_planet_ids:
        f.rear_planets = list(f.my_planet_ids)

    # Incoming enemy fleet analysis
    for fleet in raw_fleets:
        if isinstance(fleet, (list, tuple)):
            fowner = int(fleet[0]) if len(fleet) > 0 else -1
            fships = int(fleet[3]) if len(fleet) > 3 else 0
            ftarget = int(fleet[2]) if len(fleet) > 2 else -1
        else:
            fowner = int(getattr(fleet, "owner", -1))
            fships = int(getattr(fleet, "ships", 0))
            ftarget = int(getattr(fleet, "target", -1))

        if fowner != f.player_id and fowner >= 0:
            f.incoming_enemy_fleets += 1
            f.incoming_enemy_ships += fships
            if ftarget >= 0 and owners.get(ftarget) == f.player_id:
                if ftarget not in f.threatened_planets:
                    f.threatened_planets.append(ftarget)

    return f
