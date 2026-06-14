"""
Orbit Wars — Random Agent

Baseline agent that makes random (but legal) moves for smoke testing.
Each turn: for every owned planet, randomly decide to send a fleet
to a random target planet with a random number of ships.
"""

import math
import random
from kaggle_environments.envs.orbit_wars.orbit_wars import Planet


RANDOM_SEED = 42


def agent(obs, config=None):
    if isinstance(obs, dict):
        get = obs.get
    else:
        get = lambda k, d=None: getattr(obs, k, d)

    player = get("player", 0)
    raw_planets = get("planets", []) or []
    planets = [Planet(*p) for p in raw_planets]

    my_planets = [p for p in planets if p.owner == player]
    if not my_planets:
        return []

    all_targets = [p for p in planets if p.owner != player]
    if not all_targets:
        return []

    moves = []
    available = {p.id: int(p.ships) for p in my_planets}

    for src in my_planets:
        if available[src.id] <= 0:
            continue
        if random.random() < 0.5:
            continue
        tgt = random.choice(all_targets)
        max_send = available[src.id]
        if max_send < 1:
            continue
        ships = random.randint(1, max(1, min(max_send, 30)))
        if ships > available[src.id]:
            continue
        angle = math.atan2(tgt.y - src.y, tgt.x - src.x)
        moves.append([src.id, float(angle), int(ships)])
        available[src.id] -= ships

    return moves
