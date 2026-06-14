"""
Orbit Wars — Rule-Based Shot Validator v0

Validates proposed agent actions before execution.
Pure-NumPy-free, dependency-free, runs in Kaggle submission.

Usage:
    from src.selector.shot_validator import validate_candidate_action
    result = validate_candidate_action(obs, action, config)
    # result = {"valid": True/False, "score": float, "reasons": [...]}

Features:
    1. Source ownership check
    2. Target existence check
    3. Ship count sanity (positive, <= available)
    4. Post-launch defense reserve check
    5. Target ROI check (basic)
    6. Sun collision check (ray-circle intersection)
    7. Source threat check (incoming enemy fleets)
"""
from __future__ import annotations

import math

SUN_X, SUN_Y = 50.0, 50.0
SUN_RADIUS = 10.0
BOARD_MIN, BOARD_MAX = 0.0, 100.0


def _dist(x1, y1, x2, y2):
    return math.hypot(x2 - x1, y2 - y1)


def _seg_circle_intersect(x1, y1, x2, y2, cx, cy, r):
    """Ray-circle intersection test. Returns True if segment intersects circle."""
    dx, dy = x2 - x1, y2 - y1
    fx, fy = x1 - cx, y1 - cy
    a = dx * dx + dy * dy
    if a < 1e-12:
        return math.hypot(fx, fy) <= r
    b = 2.0 * (fx * dx + fy * dy)
    c = fx * fx + fy * fy - r * r
    disc = b * b - 4.0 * a * c
    if disc < 0:
        return False
    disc = math.sqrt(disc)
    t1 = (-b - disc) / (2.0 * a)
    t2 = (-b + disc) / (2.0 * a)
    return (0.0 <= t1 <= 1.0) or (0.0 <= t2 <= 1.0) or (t1 <= 0.0 and t2 >= 1.0)


def _parse_obs(obs):
    """Parse observation dict/object into structured data."""
    if isinstance(obs, dict):
        player = obs.get("player", 0)
        raw_planets = obs.get("planets", [])
        raw_fleets = obs.get("fleets", [])
        step = obs.get("step", 0)
    else:
        player = getattr(obs, "player", 0)
        raw_planets = getattr(obs, "planets", [])
        raw_fleets = getattr(obs, "fleets", [])
        step = getattr(obs, "step", 0)

    planets = {}
    for p in raw_planets:
        if isinstance(p, (list, tuple)):
            pid, owner, x, y, radius, ships, prod = p
        else:
            pid, owner = p.id, p.owner
            x, y, radius = p.x, p.y, p.radius
            ships, prod = p.ships, p.production
        planets[int(pid)] = {
            "owner": int(owner),
            "x": float(x),
            "y": float(y),
            "radius": float(radius),
            "ships": int(ships),
            "production": int(prod),
        }

    fleets = []
    for f in raw_fleets:
        if isinstance(f, (list, tuple)):
            if len(f) < 7:
                continue
            fid, fowner, fx, fy, fangle, from_pid, fships = f[:7]
        else:
            fid = f.id
            fowner = f.owner
            fx, fy = f.x, f.y
            fangle = f.angle
            from_pid = getattr(f, "from_planet_id", -1)
            fships = f.ships
        fleets.append({
            "id": int(fid),
            "owner": int(fowner),
            "x": float(fx),
            "y": float(fy),
            "angle": float(fangle),
            "from_planet": int(from_pid),
            "ships": int(fships),
        })

    return player, planets, fleets, int(step)


def _incoming_threat(planets, fleets, player):
    """Estimate incoming enemy ships to each of our planets."""
    threat = {}
    enemy_players = set()
    for f in fleets:
        if f["owner"] != player:
            enemy_players.add(f["owner"])

    if not enemy_players:
        return threat

    for f in fleets:
        if f["owner"] not in enemy_players:
            continue
        # Simple threat: find closest owned planet along the fleet's heading
        best_pid = None
        best_cos = 0.5
        fx, fy, fangle = f["x"], f["y"], f["angle"]
        for pid, p in planets.items():
            if p["owner"] != player:
                continue
            dx, dy = p["x"] - fx, p["y"] - fy
            d = math.hypot(dx, dy)
            if d < 0.1:
                continue
            ta = math.atan2(dy, dx)
            diff = ta - fangle
            while diff > math.pi:
                diff -= 2 * math.pi
            while diff < -math.pi:
                diff += 2 * math.pi
            cos_a = math.cos(diff)
            if cos_a > best_cos:
                best_cos = cos_a
                best_pid = pid
        if best_pid is not None:
            threat[best_pid] = threat.get(best_pid, 0) + f["ships"]

    return threat


def validate_candidate_action(obs, action, config=None):
    """
    Validate a single candidate action [source_id, angle, ships].

    Returns dict with:
        valid: bool
        score: float (0.0–1.0, higher = better)
        reasons: list[str] (human-readable)
    """
    player, planets, fleets, step = _parse_obs(obs)
    turns_left = max(50, 500 - step)

    # Parse action
    if not isinstance(action, (list, tuple)) or len(action) != 3:
        return {"valid": False, "score": 0.0, "reasons": ["action format invalid"]}

    src_id = int(action[0])
    angle = float(action[1])
    ships = int(action[2])
    reasons: list[str] = []
    score = 1.0
    valid = True

    # === 1. Source ownership ===
    if src_id not in planets:
        return {"valid": False, "score": 0.0, "reasons": [f"source planet {src_id} does not exist"]}

    src = planets[src_id]
    if src["owner"] != player:
        reasons.append(f"source planet {src_id} not owned by player {player}")
        valid = False
        score = 0.0

    # === 2. Ship count sanity ===
    if ships <= 0:
        reasons.append(f"ships ({ships}) must be positive")
        valid = False
        score = 0.0
    elif ships > src["ships"]:
        reasons.append(f"ships ({ships}) exceeds available ({src['ships']})")
        valid = False
        score = 0.0

    if not valid:
        return {"valid": False, "score": 0.0, "reasons": reasons}

    # === 3. Compute landing point ===
    # Simple: angle from source center
    # Launch from surface: source pos + (radius + epsilon) * direction
    launch_r = src["radius"] + 0.5
    lx = src["x"] + launch_r * math.cos(angle)
    ly = src["y"] + launch_r * math.sin(angle)

    # === 4. Sun collision check ===
    # Check: does the line from launch to the far end (50 units) hit the sun?
    far_x = lx + 50.0 * math.cos(angle)
    far_y = ly + 50.0 * math.sin(angle)
    if _seg_circle_intersect(lx, ly, far_x, far_y, SUN_X, SUN_Y, SUN_RADIUS + 0.5):
        reasons.append("trajectory intersects the sun")
        score *= 0.1

    # Check board boundary: does the far end exit the board?
    if far_x < BOARD_MIN or far_x > BOARD_MAX or far_y < BOARD_MIN or far_y > BOARD_MAX:
        reasons.append("trajectory exits board boundary")
        score *= 0.5

    # === 5. Post-launch defense reserve ===
    remaining = src["ships"] - ships
    min_reserve = max(3, int(src["production"] * 1.5))
    if remaining < min_reserve:
        reasons.append(f"post-launch ships ({remaining}) below reserve ({min_reserve})")
        score *= 0.5

    # === 6. Find likely target and compute ROI ===
    # Simple: closest planet along this angle
    best_target = None
    best_dist = float('inf')
    tx = lx + 3.0 * math.cos(angle)
    ty = ly + 3.0 * math.sin(angle)

    for pid, p in planets.items():
        if pid == src_id:
            continue
        # Check if the target is roughly along the launch angle
        dx, dy = p["x"] - lx, p["y"] - ly
        d = math.hypot(dx, dy)
        if d < 0.5:
            continue
        ta = math.atan2(dy, dx)
        diff = ta - angle
        while diff > math.pi:
            diff -= 2 * math.pi
        while diff < -math.pi:
            diff += 2 * math.pi
        angle_dev = abs(diff)
        if angle_dev < 0.15:  # ~8.6 degrees
            if d < best_dist:
                best_dist = d
                best_target = p

    if best_target is None:
        reasons.append("no target found along launch angle")
        score *= 0.3
    else:
        # Basic ROI: (target_production * turns_left) / (ships_sent + travel_time_penalty)
        travel = best_dist / min(6.0, 1.0 + 5.0 * (math.log(max(1.0, ships)) / math.log(1000.0)) ** 1.5)
        if best_target["owner"] == -1:
            # Neutral — gain production
            value = max(1, best_target["production"]) * max(1, turns_left - travel)
        elif best_target["owner"] != player:
            # Enemy — gain + deny
            value = max(1, best_target["production"]) * max(1, turns_left - travel) * 2.0
        else:
            # Friendly — reinforcement
            value = max(1, best_target["production"]) * max(1, turns_left - travel) * 0.5

        cost = ships + travel * 0.5
        roi = value / max(1, cost)
        score *= min(1.0, roi / 50.0)  # normalize

        if roi < 1.0:
            reasons.append(f"low ROI ({roi:.1f}) for target {best_target.get('id', '?')}")

    # === 7. Source threat check ===
    threat = _incoming_threat(planets, fleets, player)
    src_threat = threat.get(src_id, 0)
    if src_threat > 0:
        threat_ratio = src_threat / max(1, remaining)
        if threat_ratio > 1.5:
            reasons.append(f"source planet {src_id} under heavy threat ({src_threat} incoming ships)")
            score *= 0.3
        elif threat_ratio > 0.5:
            reasons.append(f"source planet {src_id} under moderate threat ({src_threat} incoming ships)")
            score *= 0.7

    # Final validity: score below 0.1 is effectively invalid
    if score < 0.1:
        valid = False

    score = round(score, 4)
    return {"valid": valid, "score": score, "reasons": reasons}
