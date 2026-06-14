"""G3 Features — board feature extraction for situational awareness.

Extracts step, phase, planet counts, ship totals, production, threats,
frontline planets, and other heuristics used by the scoring and arbiter modules.

Planet format (kaggle source): [id, owner, x, y, radius, ships, production]
  p[0]=id, p[1]=owner, p[2]=x, p[3]=y, p[4]=radius, p[5]=ships, p[6]=production
Fleet format (kaggle source):  [id, owner, x, y, angle, from_planet_id, ships]
  f[0]=id, f[1]=owner, f[2]=x, f[3]=y, f[4]=angle, f[5]=from_planet_id, f[6]=ships

Parsing delegates to src.gate.board_parser.parse_observation() so the gate
extraction and online G3 paths share a single, correct index interpretation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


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
    neutral_ships: int = 0
    my_avg_ships_per_planet: float = 0.0

    # My own fleet tracking
    my_fleets: int = 0
    my_fleet_ships: int = 0

    # Production
    my_total_production: float = 0.0
    enemy_total_production: float = 0.0
    neutral_growth: float = 0.0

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
    """Extract board features from an observation.

    Delegates planet/fleet parsing to board_parser.parse_observation()
    (single source of truth for indices), then adds G3-specific derived
    fields: frontline detection, threat tracking, high-production planets.
    """
    from src.gate.board_parser import parse_observation
    from src.g3.candidate import classify_phase

    board = parse_observation(obs, total_steps=total_steps)
    phase = classify_phase(board.step, total_steps)

    f = BoardFeatures()

    # --- Map BoardState → BoardFeatures ---
    f.step = board.step
    f.total_steps = board.total_steps
    f.phase = phase
    f.player_id = board.player_id

    f.total_planets = board.total_planets
    f.my_planets = board.my_planets
    f.enemy_planets = board.enemy_planets
    f.neutral_planets = board.neutral_planets

    f.my_total_ships = board.my_ships
    f.enemy_total_ships = board.enemy_ships
    f.neutral_ships = board.neutral_ships

    f.my_total_production = board.my_growth
    f.enemy_total_production = board.enemy_growth
    f.neutral_growth = board.neutral_growth

    f.my_fleets = board.my_fleets
    f.my_fleet_ships = board.my_fleet_ships
    f.incoming_enemy_fleets = board.enemy_fleets
    f.incoming_enemy_ships = board.enemy_fleet_ships

    f.my_centroid = board.my_centroid
    f.enemy_centroid = board.enemy_centroid
    f.my_planet_ids = list(board.my_planet_ids)
    f.enemy_planet_ids = list(board.enemy_planet_ids)
    f.neutral_planet_ids = list(board.neutral_planet_ids)

    # Num players from observation
    if isinstance(obs, dict):
        players = obs.get("players", [])
    else:
        players = getattr(obs, "players", [])
    f.num_players = max(2, len(players) if isinstance(players, list) else 2)

    # --- Derived fields ---
    f.my_avg_ships_per_planet = f.my_total_ships / max(f.my_planets, 1)

    f.ship_ratio = board.ship_balance
    f.production_ratio = board.growth_balance

    # High-production planets (prod >= 4.0)
    for pid in board.my_planet_ids:
        if board.planet_productions.get(pid, 0.0) >= 4.0:
            f.my_high_prod_planets += 1
    for pid in board.enemy_planet_ids:
        if board.planet_productions.get(pid, 0.0) >= 4.0:
            f.enemy_high_prod_planets += 1

    # Frontline / rear detection
    positions = board.positions
    if f.my_planet_ids and f.enemy_planet_ids:
        for my_pid in f.my_planet_ids:
            mx, my = positions.get(my_pid, (0, 0))
            min_dist = float("inf")
            for en_pid in f.enemy_planet_ids:
                ex, ey = positions.get(en_pid, (0, 0))
                d = math.hypot(mx - ex, my - ey)
                min_dist = min(min_dist, d)
            if min_dist < 35.0:
                f.frontline_planets.append(my_pid)
            else:
                f.rear_planets.append(my_pid)
    elif f.my_planet_ids:
        f.rear_planets = list(f.my_planet_ids)

    # Threatened planets: my planets that are the *origin* of an incoming enemy fleet
    owners = board.owners
    for ffrom in board.enemy_fleet_origins:
        if owners.get(ffrom) == f.player_id:
            if ffrom not in f.threatened_planets:
                f.threatened_planets.append(ffrom)

    return f
