# Fixed from notebook source: removed %%capture and !pip install, wrapped executable code
from kaggle_environments import make
from kaggle_environments.envs.orbit_wars.orbit_wars import (
    Planet, Fleet, CENTER, ROTATION_RADIUS_LIMIT, SUN_RADIUS,
)

if __name__ == "__main__":
    env = make('orbit_wars', debug=True)
    print(f'Environment: {env.name} v{env.version}')
    print(f'Players: {env.specification.agents}')
    print(f'Max steps: {env.configuration.episodeSteps}')
    print(f'Sun center: ({CENTER}, {CENTER}), sun radius: {SUN_RADIUS}, rotation limit: {ROTATION_RADIUS_LIMIT}')

import math
from kaggle_environments.envs.orbit_wars.orbit_wars import Planet

def nearest_planet_sniper(obs):
    moves = []
    player = obs.get('player', 0) if isinstance(obs, dict) else obs.player
    raw = obs.get('planets', []) if isinstance(obs, dict) else obs.planets
    planets = [Planet(*p) for p in raw]
    mine = [p for p in planets if p.owner == player]
    targets = [p for p in planets if p.owner != player]
    if not targets:
        return moves
    for m in mine:
        nearest = min(targets, key=lambda t: math.hypot(m.x - t.x, m.y - t.y))
        need = max(nearest.ships + 1, 20)
        if m.ships >= need:
            angle = math.atan2(nearest.y - m.y, nearest.x - m.x)
            moves.append([m.id, angle, need])
    return moves

"""Orbit Wars v5 — Adaptive strategy via rollout-based plan selection.

At each turn we generate two candidate plans:

  * ``plan_aggressive`` — the v2 logic (travel-time-aware targeting,
    target coordination, sun avoidance with safety margin, comet bonus,
    simple defense). No reaction penalty, no snipe inflation, no
    enemy-target bonus, no desperado, no synchronized attacks.
  * ``plan_cautious`` — the full v4 stack: v2 plus snipe-aware sizing,
    reaction-time penalty, desperado launches, enemy-target bonus, and
    synchronized multi-source attacks on defended enemies.

Each candidate is evaluated by a short rollout: deep-copy the current
planet + fleet state, apply our first-turn moves, let v4 logic play the
opponent every turn, step the forward simulator for ``ROLLOUT_TURNS``,
and score the end state as ``my_ships - enemy_ships``. Pick the plan
whose rollout score is highest.

The rationale: on the Kaggle ladder v3's caution has been hurting us
against weak opponents (v2 scores 690, v3 scores 507 at the time of
writing). An adaptive bot falls back to v2 aggression when rollouts say
aggression wins, and uses v4 refinements when they pay.

Per-turn compute budget is 1 second on 1.6 CPU cores. The simulator is
plain Python and runs ~15 turns of 2-player rollout in a few ms.
"""

import copy
import math
from kaggle_environments.envs.orbit_wars.orbit_wars import (
    Planet,
    Fleet,
    CENTER,
    ROTATION_RADIUS_LIMIT,
    SUN_RADIUS,
)


SUN_CX = SUN_CY = CENTER
BOARD = 100.0
MAX_FLEET_SPEED = 6.0
RESERVE = 0
MIN_SEND = 25
DEFENSE_HORIZON = 40
THREAT_ALIGN_TOL = 4.0
EPS = 1e-9

SUN_SAFETY = 1.5
COMET_BONUS = 1.5
LEAD_ITERS = 4

ENEMY_BONUS = 1.3
SNIPE_WINDOW = 8
REACTION_PENALTY = 0.6

ROLLOUT_TURNS = 15


def fleet_speed(ships):
    if ships <= 1:
        return 1.0
    log_ratio = math.log(ships) / math.log(1000.0)
    return min(MAX_FLEET_SPEED, 1.0 + (MAX_FLEET_SPEED - 1.0) * log_ratio ** 1.5)


def euclid(ax, ay, bx, by):
    return math.hypot(ax - bx, ay - by)


def segment_sun_clear(ax, ay, bx, by, margin=SUN_SAFETY):
    threshold = SUN_RADIUS + margin
    dx, dy = bx - ax, by - ay
    seg_len2 = dx * dx + dy * dy
    if seg_len2 < EPS:
        return euclid(ax, ay, SUN_CX, SUN_CY) > threshold
    t = ((SUN_CX - ax) * dx + (SUN_CY - ay) * dy) / seg_len2
    t = max(0.0, min(1.0, t))
    return euclid(ax + t * dx, ay + t * dy, SUN_CX, SUN_CY) > threshold


def predict_position(planet, initial_by_id, angular_velocity, turns_ahead):
    init = initial_by_id.get(planet.id)
    if init is None:
        return planet.x, planet.y
    orbital_r = euclid(init[2], init[3], SUN_CX, SUN_CY)
    if orbital_r + planet.radius < ROTATION_RADIUS_LIMIT:
        theta_now = math.atan2(planet.y - SUN_CY, planet.x - SUN_CX)
        theta = theta_now + angular_velocity * turns_ahead
        return (SUN_CX + orbital_r * math.cos(theta),
                SUN_CY + orbital_r * math.sin(theta))
    return planet.x, planet.y


def lead_interception(sx, sy, target, initial_by_id, angular_velocity, est_ships):
    turns = 1
    tx, ty = target.x, target.y
    for _ in range(LEAD_ITERS):
        lead = max(0, turns - 1)
        tx, ty = predict_position(target, initial_by_id, angular_velocity, lead)
        dist = euclid(sx, sy, tx, ty)
        speed = fleet_speed(est_ships)
        new_turns = max(1, int(math.ceil(dist / max(speed, EPS))))
        if new_turns == turns:
            break
        turns = new_turns
    return tx, ty, turns


def ships_required(target, travel_turns, is_enemy):
    if is_enemy:
        return target.ships + target.production * travel_turns + 1
    return target.ships + 1


def enemy_snipe_threat(tx, ty, my_arrival, other_planets, player):
    threat = 0
    for ep in other_planets:
        if ep.owner < 0 or ep.owner == player or ep.ships <= 0:
            continue
        dist = euclid(ep.x, ep.y, tx, ty)
        speed = fleet_speed(ep.ships)
        arrival = max(1, int(math.ceil(dist / max(speed, EPS))))
        if my_arrival < arrival <= my_arrival + SNIPE_WINDOW:
            threat += ep.ships
    return threat


def enemy_reaction_time(tx, ty, other_planets, player):
    best = None
    for ep in other_planets:
        if ep.owner < 0 or ep.owner == player or ep.ships <= 0:
            continue
        dist = euclid(ep.x, ep.y, tx, ty)
        speed = fleet_speed(ep.ships)
        t = dist / max(speed, EPS)
        if best is None or t < best:
            best = t
    return best


def estimate_threats(enemy_fleets, my_planets):
    threats = {p.id: [] for p in my_planets}
    for f in enemy_fleets:
        vx, vy = math.cos(f.angle), math.sin(f.angle)
        speed = fleet_speed(f.ships)
        best_pid, best_eta, best_perp = None, None, float("inf")
        for p in my_planets:
            dx, dy = p.x - f.x, p.y - f.y
            t = dx * vx + dy * vy
            if t <= 0:
                continue
            perp = abs(dx * (-vy) + dy * vx)
            if perp > THREAT_ALIGN_TOL + p.radius:
                continue
            eta = t / max(speed, EPS)
            if eta > DEFENSE_HORIZON:
                continue
            if perp < best_perp:
                best_perp = perp
                best_pid = p.id
                best_eta = max(1, int(math.ceil(eta)))
        if best_pid is not None:
            threats[best_pid].append((best_eta, f.ships))
    return threats


def plan_synchronized_attack(target, my_planets, reserves, initial_by_id,
                             angular_velocity):
    candidates = []
    for src in my_planets:
        spare = reserves.get(src.id, 0) - RESERVE
        if spare <= 0:
            continue
        tx, ty, tt = lead_interception(src.x, src.y, target, initial_by_id,
                                       angular_velocity, spare)
        if not segment_sun_clear(src.x, src.y, tx, ty):
            continue
        candidates.append((src, tt, spare, tx, ty))
    if not candidates:
        return None
    candidates.sort(key=lambda c: c[1])
    total = 0
    chosen = []
    for src, tt, spare, tx, ty in candidates:
        chosen.append((src, tt, spare, tx, ty))
        total += spare
        T = tt
        need = target.ships + target.production * T + 1
        if total >= need:
            return chosen, T, need
    return None


def plan_moves(obs, *, use_v4_features):
    """Generate a move plan. With use_v4_features=False this is v2 behavior;
    with True it is v4 behavior (snipe + reaction + desperado + enemy bonus
    + synchronized attacks). Shared skeleton keeps the two plans comparable.
    """
    if isinstance(obs, dict):
        raw_planets = obs.get("planets", [])
        raw_fleets = obs.get("fleets", [])
        player = obs.get("player", 0)
        angular_velocity = obs.get("angular_velocity", 0.0)
        raw_initial = obs.get("initial_planets", raw_planets)
        comet_ids = set(obs.get("comet_planet_ids", []))
    else:
        raw_planets = getattr(obs, "planets", [])
        raw_fleets = getattr(obs, "fleets", [])
        player = getattr(obs, "player", 0)
        angular_velocity = getattr(obs, "angular_velocity", 0.0)
        raw_initial = getattr(obs, "initial_planets", raw_planets)
        comet_ids = set(getattr(obs, "comet_planet_ids", []))

    planets = [Planet(*p) for p in raw_planets]
    fleets = [Fleet(*f) for f in raw_fleets]
    initial_by_id = {p[0]: p for p in raw_initial}

    my_planets = [p for p in planets if p.owner == player]
    other_planets = [p for p in planets if p.owner != player]
    enemy_fleets = [f for f in fleets if f.owner != player and f.owner >= 0]

    moves = []
    if not my_planets or not other_planets:
        return moves

    by_id = {p.id: p for p in my_planets}
    reserves = {p.id: p.ships for p in my_planets}

    # Defense (shared)
    threats = estimate_threats(enemy_fleets, my_planets)
    at_risk = {}
    for p in my_planets:
        ts = threats.get(p.id, [])
        if not ts:
            continue
        total_enemy = sum(s for _, s in ts)
        min_eta = min(eta for eta, _ in ts)
        my_defense = p.ships + p.production * min_eta
        if total_enemy > my_defense:
            at_risk[p.id] = total_enemy - my_defense

    doomed = set()
    if use_v4_features:
        for risk_id, deficit in at_risk.items():
            risk = by_id[risk_id]
            max_help = 0
            for d in my_planets:
                if d.id == risk_id:
                    continue
                if not segment_sun_clear(d.x, d.y, risk.x, risk.y):
                    continue
                max_help += max(0, d.ships - RESERVE)
            if max_help <= deficit:
                doomed.add(risk_id)

    for risk_id, deficit in sorted(at_risk.items(), key=lambda kv: -kv[1]):
        if risk_id in doomed:
            continue
        risk = by_id[risk_id]
        donors = sorted(
            (d for d in my_planets if d.id != risk_id and reserves[d.id] > RESERVE),
            key=lambda d: euclid(d.x, d.y, risk.x, risk.y),
        )
        need = deficit + 1
        for donor in donors:
            if need <= 0:
                break
            spare = reserves[donor.id] - RESERVE
            if spare <= 0:
                continue
            if not segment_sun_clear(donor.x, donor.y, risk.x, risk.y):
                continue
            send = min(spare, need)
            angle = math.atan2(risk.y - donor.y, risk.x - donor.x)
            moves.append([donor.id, angle, send])
            reserves[donor.id] -= send
            need -= send

    # Synchronized multi-source attacks (v4 only)
    if use_v4_features:
        enemy_targets = sorted(
            (t for t in other_planets if t.owner >= 0 and t.owner != player),
            key=lambda t: -t.production,
        )
        for tgt in enemy_targets:
            single_ok = False
            for src in my_planets:
                spare_s = reserves[src.id] - RESERVE
                if spare_s <= 0:
                    continue
                tx_s, ty_s, tt_s = lead_interception(
                    src.x, src.y, tgt, initial_by_id, angular_velocity, spare_s)
                if not segment_sun_clear(src.x, src.y, tx_s, ty_s):
                    continue
                need_s = ships_required(tgt, tt_s, True)
                if spare_s >= need_s:
                    single_ok = True
                    break
            if single_ok:
                continue
            plan = plan_synchronized_attack(
                tgt, my_planets, reserves, initial_by_id, angular_velocity)
            if plan is None:
                continue
            chosen, T, need = plan
            remaining = need
            for src, tt, spare, tx, ty in chosen:
                if tt == T and remaining > 0:
                    portion = min(spare, remaining)
                    angle = math.atan2(ty - src.y, tx - src.x)
                    moves.append([src.id, angle, portion])
                    reserves[src.id] -= portion
                    remaining -= portion
                elif tt < T:
                    reserves[src.id] = 0

    # Greedy value-based targeting (shared structure, differs in scoring)
    candidates = []
    for src in my_planets:
        spare0 = reserves[src.id] - RESERVE
        if spare0 <= 0:
            continue
        for tgt in other_planets:
            if euclid(src.x, src.y, tgt.x, tgt.y) < EPS:
                continue
            is_enemy = tgt.owner >= 0 and tgt.owner != player
            is_neutral = tgt.owner == -1
            tx, ty, travel_turns = lead_interception(
                src.x, src.y, tgt, initial_by_id, angular_velocity, spare0)
            need = ships_required(tgt, travel_turns, is_enemy)
            if use_v4_features and is_neutral:
                need += enemy_snipe_threat(tx, ty, travel_turns, other_planets, player)
            if need > spare0:
                continue
            tx, ty, travel_turns = lead_interception(
                src.x, src.y, tgt, initial_by_id, angular_velocity, need)
            need = ships_required(tgt, travel_turns, is_enemy)
            if use_v4_features and is_neutral:
                need += enemy_snipe_threat(tx, ty, travel_turns, other_planets, player)
            if need > spare0:
                continue
            if not segment_sun_clear(src.x, src.y, tx, ty):
                continue
            angle = math.atan2(ty - src.y, tx - src.x)
            score = tgt.production / (need * travel_turns)
            if tgt.id in comet_ids:
                score *= COMET_BONUS
            if use_v4_features:
                if is_enemy:
                    score *= ENEMY_BONUS
                enemy_eta = enemy_reaction_time(tx, ty, other_planets, player)
                if enemy_eta is not None and enemy_eta < travel_turns:
                    score *= REACTION_PENALTY
            candidates.append((score, src.id, tgt.id, need, angle))

    candidates.sort(reverse=True)
    committed = {p.id: 0 for p in other_planets}
    for _, src_id, tgt_id, need, angle in candidates:
        effective_need = need - committed[tgt_id]
        if effective_need <= 0:
            continue
        spare = reserves[src_id] - RESERVE
        if spare < effective_need:
            continue
        moves.append([src_id, angle, effective_need])
        reserves[src_id] -= effective_need
        committed[tgt_id] += effective_need

    return [[s, a, max(n, MIN_SEND)] for s, a, n in moves]


# ---------------------------------------------------------------------------
# Minimal forward simulator. State is plain dicts / lists for speed.
# ---------------------------------------------------------------------------


def _state_from_obs(obs):
    """Convert an observation into a mutable simulator state dict."""
    if isinstance(obs, dict):
        raw_planets = obs.get("planets", [])
        raw_fleets = obs.get("fleets", [])
        av = obs.get("angular_velocity", 0.0)
        raw_initial = obs.get("initial_planets", raw_planets)
        comet_ids = list(obs.get("comet_planet_ids", []))
    else:
        raw_planets = getattr(obs, "planets", [])
        raw_fleets = getattr(obs, "fleets", [])
        av = getattr(obs, "angular_velocity", 0.0)
        raw_initial = getattr(obs, "initial_planets", raw_planets)
        comet_ids = list(getattr(obs, "comet_planet_ids", []))
    planets = {}
    for p in raw_planets:
        planets[p[0]] = {"id": p[0], "owner": p[1], "x": p[2], "y": p[3],
                         "radius": p[4], "ships": p[5], "production": p[6]}
    fleets = []
    next_fid = -1
    for f in raw_fleets:
        fleets.append({"id": f[0], "owner": f[1], "x": f[2], "y": f[3],
                       "angle": f[4], "from": f[5], "ships": f[6]})
        if f[0] > next_fid:
            next_fid = f[0]
    initial_by_id = {p[0]: p for p in raw_initial}
    return {
        "planets": planets,
        "fleets": fleets,
        "av": av,
        "initial": initial_by_id,
        "comet_ids": set(comet_ids),
        "next_fid": next_fid + 1,
    }


def _state_to_obs(state, player):
    """Convert a simulator state back into an observation for an agent call."""
    planets_list = []
    for p in state["planets"].values():
        planets_list.append([p["id"], p["owner"], p["x"], p["y"], p["radius"],
                             p["ships"], p["production"]])
    fleets_list = []
    for f in state["fleets"]:
        fleets_list.append([f["id"], f["owner"], f["x"], f["y"], f["angle"],
                            f["from"], f["ships"]])
    initial_list = list(state["initial"].values())
    return {
        "planets": planets_list,
        "fleets": fleets_list,
        "player": player,
        "angular_velocity": state["av"],
        "initial_planets": initial_list,
        "comet_planet_ids": list(state["comet_ids"]),
    }


def _spawn_fleets(state, moves, owner):
    """Apply ``moves`` (list of [src_id, angle, ships]) as new fleets."""
    for src_id, angle, ships in moves:
        p = state["planets"].get(src_id)
        if p is None or p["owner"] != owner:
            continue
        ships = min(ships, p["ships"])
        if ships <= 0:
            continue
        p["ships"] -= ships
        sx = p["x"] + (p["radius"] + 0.5) * math.cos(angle)
        sy = p["y"] + (p["radius"] + 0.5) * math.sin(angle)
        state["fleets"].append({
            "id": state["next_fid"], "owner": owner, "x": sx, "y": sy,
            "angle": angle, "from": src_id, "ships": ships,
        })
        state["next_fid"] += 1


def _segment_hits_circle(ax, ay, bx, by, cx, cy, r):
    """Return the parameter t in [0, 1] at which segment (a, b) enters the
    disc (c, r), or None if no intersection.
    """
    dx, dy = bx - ax, by - ay
    seg_len2 = dx * dx + dy * dy
    if seg_len2 < EPS:
        if euclid(ax, ay, cx, cy) <= r:
            return 0.0
        return None
    fx, fy = ax - cx, ay - cy
    b = 2 * (fx * dx + fy * dy)
    c = fx * fx + fy * fy - r * r
    disc = b * b - 4 * seg_len2 * c
    if disc < 0:
        return None
    sq = math.sqrt(disc)
    t1 = (-b - sq) / (2 * seg_len2)
    t2 = (-b + sq) / (2 * seg_len2)
    if t1 > 1 or t2 < 0:
        return None
    return max(0.0, t1)


def _step(state):
    """Advance the state by one turn."""
    # Planet rotation
    for p in state["planets"].values():
        init = state["initial"].get(p["id"])
        if init is None:
            continue
        orbital_r = euclid(init[2], init[3], SUN_CX, SUN_CY)
        if orbital_r + p["radius"] < ROTATION_RADIUS_LIMIT:
            theta = math.atan2(p["y"] - SUN_CY, p["x"] - SUN_CX) + state["av"]
            p["x"] = SUN_CX + orbital_r * math.cos(theta)
            p["y"] = SUN_CY + orbital_r * math.sin(theta)

    # Fleet movement and collision
    combat = {pid: [] for pid in state["planets"]}
    surviving = []
    for f in state["fleets"]:
        speed = fleet_speed(f["ships"])
        new_x = f["x"] + speed * math.cos(f["angle"])
        new_y = f["y"] + speed * math.sin(f["angle"])
        # Out of bounds
        if new_x < 0 or new_x > BOARD or new_y < 0 or new_y > BOARD:
            continue
        # Sun collision
        if _segment_hits_circle(f["x"], f["y"], new_x, new_y,
                                SUN_CX, SUN_CY, SUN_RADIUS) is not None:
            continue
        # Planet collision: earliest hit wins
        best_t = 2.0
        best_pid = None
        for pid, p in state["planets"].items():
            t = _segment_hits_circle(f["x"], f["y"], new_x, new_y,
                                     p["x"], p["y"], p["radius"])
            if t is not None and t < best_t:
                best_t = t
                best_pid = pid
        if best_pid is not None:
            combat[best_pid].append((f["owner"], f["ships"]))
        else:
            f["x"], f["y"] = new_x, new_y
            surviving.append(f)
    state["fleets"] = surviving

    # Combat resolution
    for pid, arrivals in combat.items():
        if not arrivals:
            continue
        p = state["planets"][pid]
        by_owner = {}
        for owner, ships in arrivals:
            by_owner[owner] = by_owner.get(owner, 0) + ships
        ordered = sorted(by_owner.items(), key=lambda kv: -kv[1])
        if len(ordered) >= 2 and ordered[0][1] == ordered[1][1]:
            continue  # tie, all attackers destroyed, garrison untouched
        top_owner, top_ships = ordered[0]
        second = ordered[1][1] if len(ordered) > 1 else 0
        survivors = top_ships - second
        if survivors <= 0:
            continue
        if top_owner == p["owner"]:
            p["ships"] += survivors
        else:
            if survivors > p["ships"]:
                p["owner"] = top_owner
                p["ships"] = survivors - p["ships"]
            else:
                p["ships"] -= survivors

    # Production on owned planets (comets produce too; we approximate by
    # treating all planets with owner >= 0 uniformly).
    for p in state["planets"].values():
        if p["owner"] >= 0:
            p["ships"] += p["production"]


def _score(state, player):
    my = 0
    enemy = 0
    for p in state["planets"].values():
        if p["owner"] == player:
            my += p["ships"]
        elif p["owner"] >= 0:
            enemy += p["ships"]
    for f in state["fleets"]:
        if f["owner"] == player:
            my += f["ships"]
        elif f["owner"] >= 0:
            enemy += f["ships"]
    return my - enemy


def _opponents_of(state, player):
    """Return the list of other player ids currently alive."""
    ids = set()
    for p in state["planets"].values():
        if p["owner"] >= 0 and p["owner"] != player:
            ids.add(p["owner"])
    for f in state["fleets"]:
        if f["owner"] >= 0 and f["owner"] != player:
            ids.add(f["owner"])
    return ids


def rollout(obs, first_moves, opponent_plan_fn, player, turns=ROLLOUT_TURNS):
    """Run a rollout starting from ``obs`` with our first-turn moves and
    ``opponent_plan_fn`` supplying each opponent's moves per turn.

    Returns the end-state score (my ships - enemy ships).
    """
    state = _state_from_obs(obs)
    opponents = _opponents_of(state, player)
    # Turn 0: our moves + opponents' v4 plan (computed from their POV)
    _spawn_fleets(state, first_moves, player)
    for opp in opponents:
        opp_obs = _state_to_obs(state, opp)
        opp_moves = opponent_plan_fn(opp_obs)
        _spawn_fleets(state, opp_moves, opp)
    _step(state)

    for _ in range(turns - 1):
        # Both sides play v4 logic
        our_obs = _state_to_obs(state, player)
        our_moves = opponent_plan_fn(our_obs)
        _spawn_fleets(state, our_moves, player)
        for opp in _opponents_of(state, player):
            opp_obs = _state_to_obs(state, opp)
            opp_moves = opponent_plan_fn(opp_obs)
            _spawn_fleets(state, opp_moves, opp)
        _step(state)

    return _score(state, player)


def _v4_plan(obs):
    return plan_moves(obs, use_v4_features=True)


def _v2_plan(obs):
    return plan_moves(obs, use_v4_features=False)


def tactical_heuristic(obs):
    """Top-level adaptive agent. Picks between v2-style and v4-style plans
    by simulating each forward and scoring end state.
    """
    if isinstance(obs, dict):
        player = obs.get("player", 0)
    else:
        player = getattr(obs, "player", 0)

    plan_agg = _v2_plan(obs)
    plan_caut = _v4_plan(obs)

    score_agg = rollout(obs, plan_agg, _v4_plan, player)
    score_caut = rollout(obs, plan_caut, _v4_plan, player)

    return plan_agg if score_agg >= score_caut else plan_caut

w = l = t = 0
for seed in range(20):
    env = make('orbit_wars', {'randomSeed': seed}, debug=False)
    env.run([tactical_heuristic, nearest_planet_sniper])
    r0 = env.steps[-1][0].reward
    r1 = env.steps[-1][1].reward
    if r0 > r1: w += 1
    elif r1 > r0: l += 1
    else: t += 1
print(f'vs sniper over 20 seeds: wins={w}, losses={l}, ties={t}')

env = make('orbit_wars', {'randomSeed': 7}, debug=True)
env.run([tactical_heuristic, nearest_planet_sniper])
for i, s in enumerate(env.steps[-1]):
    print(f'player {i}: reward={s.reward} status={s.status}')
env.render(mode='ipython', width=800, height=600)

"""Orbit Wars v5 — Adaptive strategy via rollout-based plan selection.

At each turn we generate two candidate plans:

  * ``plan_aggressive`` — the v2 logic (travel-time-aware targeting,
    target coordination, sun avoidance with safety margin, comet bonus,
    simple defense). No reaction penalty, no snipe inflation, no
    enemy-target bonus, no desperado, no synchronized attacks.
  * ``plan_cautious`` — the full v4 stack: v2 plus snipe-aware sizing,
    reaction-time penalty, desperado launches, enemy-target bonus, and
    synchronized multi-source attacks on defended enemies.

Each candidate is evaluated by a short rollout: deep-copy the current
planet + fleet state, apply our first-turn moves, let v4 logic play the
opponent every turn, step the forward simulator for ``ROLLOUT_TURNS``,
and score the end state as ``my_ships - enemy_ships``. Pick the plan
whose rollout score is highest.

The rationale: on the Kaggle ladder v3's caution has been hurting us
against weak opponents (v2 scores 690, v3 scores 507 at the time of
writing). An adaptive bot falls back to v2 aggression when rollouts say
aggression wins, and uses v4 refinements when they pay.

Per-turn compute budget is 1 second on 1.6 CPU cores. The simulator is
plain Python and runs ~15 turns of 2-player rollout in a few ms.
"""

import copy
import math
from kaggle_environments.envs.orbit_wars.orbit_wars import (
    Planet,
    Fleet,
    CENTER,
    ROTATION_RADIUS_LIMIT,
    SUN_RADIUS,
)


SUN_CX = SUN_CY = CENTER
BOARD = 100.0
MAX_FLEET_SPEED = 6.0
RESERVE = 0
MIN_SEND = 25
DEFENSE_HORIZON = 40
THREAT_ALIGN_TOL = 4.0
EPS = 1e-9

SUN_SAFETY = 1.5
COMET_BONUS = 1.5
LEAD_ITERS = 4

ENEMY_BONUS = 1.3
SNIPE_WINDOW = 8
REACTION_PENALTY = 0.6

ROLLOUT_TURNS = 15


def fleet_speed(ships):
    if ships <= 1:
        return 1.0
    log_ratio = math.log(ships) / math.log(1000.0)
    return min(MAX_FLEET_SPEED, 1.0 + (MAX_FLEET_SPEED - 1.0) * log_ratio ** 1.5)


def euclid(ax, ay, bx, by):
    return math.hypot(ax - bx, ay - by)


def segment_sun_clear(ax, ay, bx, by, margin=SUN_SAFETY):
    threshold = SUN_RADIUS + margin
    dx, dy = bx - ax, by - ay
    seg_len2 = dx * dx + dy * dy
    if seg_len2 < EPS:
        return euclid(ax, ay, SUN_CX, SUN_CY) > threshold
    t = ((SUN_CX - ax) * dx + (SUN_CY - ay) * dy) / seg_len2
    t = max(0.0, min(1.0, t))
    return euclid(ax + t * dx, ay + t * dy, SUN_CX, SUN_CY) > threshold


def predict_position(planet, initial_by_id, angular_velocity, turns_ahead):
    init = initial_by_id.get(planet.id)
    if init is None:
        return planet.x, planet.y
    orbital_r = euclid(init[2], init[3], SUN_CX, SUN_CY)
    if orbital_r + planet.radius < ROTATION_RADIUS_LIMIT:
        theta_now = math.atan2(planet.y - SUN_CY, planet.x - SUN_CX)
        theta = theta_now + angular_velocity * turns_ahead
        return (SUN_CX + orbital_r * math.cos(theta),
                SUN_CY + orbital_r * math.sin(theta))
    return planet.x, planet.y


def lead_interception(sx, sy, target, initial_by_id, angular_velocity, est_ships):
    turns = 1
    tx, ty = target.x, target.y
    for _ in range(LEAD_ITERS):
        lead = max(0, turns - 1)
        tx, ty = predict_position(target, initial_by_id, angular_velocity, lead)
        dist = euclid(sx, sy, tx, ty)
        speed = fleet_speed(est_ships)
        new_turns = max(1, int(math.ceil(dist / max(speed, EPS))))
        if new_turns == turns:
            break
        turns = new_turns
    return tx, ty, turns


def ships_required(target, travel_turns, is_enemy):
    if is_enemy:
        return target.ships + target.production * travel_turns + 1
    return target.ships + 1


def enemy_snipe_threat(tx, ty, my_arrival, other_planets, player):
    threat = 0
    for ep in other_planets:
        if ep.owner < 0 or ep.owner == player or ep.ships <= 0:
            continue
        dist = euclid(ep.x, ep.y, tx, ty)
        speed = fleet_speed(ep.ships)
        arrival = max(1, int(math.ceil(dist / max(speed, EPS))))
        if my_arrival < arrival <= my_arrival + SNIPE_WINDOW:
            threat += ep.ships
    return threat


def enemy_reaction_time(tx, ty, other_planets, player):
    best = None
    for ep in other_planets:
        if ep.owner < 0 or ep.owner == player or ep.ships <= 0:
            continue
        dist = euclid(ep.x, ep.y, tx, ty)
        speed = fleet_speed(ep.ships)
        t = dist / max(speed, EPS)
        if best is None or t < best:
            best = t
    return best


def estimate_threats(enemy_fleets, my_planets):
    threats = {p.id: [] for p in my_planets}
    for f in enemy_fleets:
        vx, vy = math.cos(f.angle), math.sin(f.angle)
        speed = fleet_speed(f.ships)
        best_pid, best_eta, best_perp = None, None, float("inf")
        for p in my_planets:
            dx, dy = p.x - f.x, p.y - f.y
            t = dx * vx + dy * vy
            if t <= 0:
                continue
            perp = abs(dx * (-vy) + dy * vx)
            if perp > THREAT_ALIGN_TOL + p.radius:
                continue
            eta = t / max(speed, EPS)
            if eta > DEFENSE_HORIZON:
                continue
            if perp < best_perp:
                best_perp = perp
                best_pid = p.id
                best_eta = max(1, int(math.ceil(eta)))
        if best_pid is not None:
            threats[best_pid].append((best_eta, f.ships))
    return threats


def plan_synchronized_attack(target, my_planets, reserves, initial_by_id,
                             angular_velocity):
    candidates = []
    for src in my_planets:
        spare = reserves.get(src.id, 0) - RESERVE
        if spare <= 0:
            continue
        tx, ty, tt = lead_interception(src.x, src.y, target, initial_by_id,
                                       angular_velocity, spare)
        if not segment_sun_clear(src.x, src.y, tx, ty):
            continue
        candidates.append((src, tt, spare, tx, ty))
    if not candidates:
        return None
    candidates.sort(key=lambda c: c[1])
    total = 0
    chosen = []
    for src, tt, spare, tx, ty in candidates:
        chosen.append((src, tt, spare, tx, ty))
        total += spare
        T = tt
        need = target.ships + target.production * T + 1
        if total >= need:
            return chosen, T, need
    return None


def plan_moves(obs, *, use_v4_features):
    """Generate a move plan. With use_v4_features=False this is v2 behavior;
    with True it is v4 behavior (snipe + reaction + desperado + enemy bonus
    + synchronized attacks). Shared skeleton keeps the two plans comparable.
    """
    if isinstance(obs, dict):
        raw_planets = obs.get("planets", [])
        raw_fleets = obs.get("fleets", [])
        player = obs.get("player", 0)
        angular_velocity = obs.get("angular_velocity", 0.0)
        raw_initial = obs.get("initial_planets", raw_planets)
        comet_ids = set(obs.get("comet_planet_ids", []))
    else:
        raw_planets = getattr(obs, "planets", [])
        raw_fleets = getattr(obs, "fleets", [])
        player = getattr(obs, "player", 0)
        angular_velocity = getattr(obs, "angular_velocity", 0.0)
        raw_initial = getattr(obs, "initial_planets", raw_planets)
        comet_ids = set(getattr(obs, "comet_planet_ids", []))

    planets = [Planet(*p) for p in raw_planets]
    fleets = [Fleet(*f) for f in raw_fleets]
    initial_by_id = {p[0]: p for p in raw_initial}

    my_planets = [p for p in planets if p.owner == player]
    other_planets = [p for p in planets if p.owner != player]
    enemy_fleets = [f for f in fleets if f.owner != player and f.owner >= 0]

    moves = []
    if not my_planets or not other_planets:
        return moves

    by_id = {p.id: p for p in my_planets}
    reserves = {p.id: p.ships for p in my_planets}

    # Defense (shared)
    threats = estimate_threats(enemy_fleets, my_planets)
    at_risk = {}
    for p in my_planets:
        ts = threats.get(p.id, [])
        if not ts:
            continue
        total_enemy = sum(s for _, s in ts)
        min_eta = min(eta for eta, _ in ts)
        my_defense = p.ships + p.production * min_eta
        if total_enemy > my_defense:
            at_risk[p.id] = total_enemy - my_defense

    doomed = set()
    if use_v4_features:
        for risk_id, deficit in at_risk.items():
            risk = by_id[risk_id]
            max_help = 0
            for d in my_planets:
                if d.id == risk_id:
                    continue
                if not segment_sun_clear(d.x, d.y, risk.x, risk.y):
                    continue
                max_help += max(0, d.ships - RESERVE)
            if max_help <= deficit:
                doomed.add(risk_id)

    for risk_id, deficit in sorted(at_risk.items(), key=lambda kv: -kv[1]):
        if risk_id in doomed:
            continue
        risk = by_id[risk_id]
        donors = sorted(
            (d for d in my_planets if d.id != risk_id and reserves[d.id] > RESERVE),
            key=lambda d: euclid(d.x, d.y, risk.x, risk.y),
        )
        need = deficit + 1
        for donor in donors:
            if need <= 0:
                break
            spare = reserves[donor.id] - RESERVE
            if spare <= 0:
                continue
            if not segment_sun_clear(donor.x, donor.y, risk.x, risk.y):
                continue
            send = min(spare, need)
            angle = math.atan2(risk.y - donor.y, risk.x - donor.x)
            moves.append([donor.id, angle, send])
            reserves[donor.id] -= send
            need -= send

    # Synchronized multi-source attacks (v4 only)
    if use_v4_features:
        enemy_targets = sorted(
            (t for t in other_planets if t.owner >= 0 and t.owner != player),
            key=lambda t: -t.production,
        )
        for tgt in enemy_targets:
            single_ok = False
            for src in my_planets:
                spare_s = reserves[src.id] - RESERVE
                if spare_s <= 0:
                    continue
                tx_s, ty_s, tt_s = lead_interception(
                    src.x, src.y, tgt, initial_by_id, angular_velocity, spare_s)
                if not segment_sun_clear(src.x, src.y, tx_s, ty_s):
                    continue
                need_s = ships_required(tgt, tt_s, True)
                if spare_s >= need_s:
                    single_ok = True
                    break
            if single_ok:
                continue
            plan = plan_synchronized_attack(
                tgt, my_planets, reserves, initial_by_id, angular_velocity)
            if plan is None:
                continue
            chosen, T, need = plan
            remaining = need
            for src, tt, spare, tx, ty in chosen:
                if tt == T and remaining > 0:
                    portion = min(spare, remaining)
                    angle = math.atan2(ty - src.y, tx - src.x)
                    moves.append([src.id, angle, portion])
                    reserves[src.id] -= portion
                    remaining -= portion
                elif tt < T:
                    reserves[src.id] = 0

    # Greedy value-based targeting (shared structure, differs in scoring)
    candidates = []
    for src in my_planets:
        spare0 = reserves[src.id] - RESERVE
        if spare0 <= 0:
            continue
        for tgt in other_planets:
            if euclid(src.x, src.y, tgt.x, tgt.y) < EPS:
                continue
            is_enemy = tgt.owner >= 0 and tgt.owner != player
            is_neutral = tgt.owner == -1
            tx, ty, travel_turns = lead_interception(
                src.x, src.y, tgt, initial_by_id, angular_velocity, spare0)
            need = ships_required(tgt, travel_turns, is_enemy)
            if use_v4_features and is_neutral:
                need += enemy_snipe_threat(tx, ty, travel_turns, other_planets, player)
            if need > spare0:
                continue
            tx, ty, travel_turns = lead_interception(
                src.x, src.y, tgt, initial_by_id, angular_velocity, need)
            need = ships_required(tgt, travel_turns, is_enemy)
            if use_v4_features and is_neutral:
                need += enemy_snipe_threat(tx, ty, travel_turns, other_planets, player)
            if need > spare0:
                continue
            if not segment_sun_clear(src.x, src.y, tx, ty):
                continue
            angle = math.atan2(ty - src.y, tx - src.x)
            score = tgt.production / (need * travel_turns)
            if tgt.id in comet_ids:
                score *= COMET_BONUS
            if use_v4_features:
                if is_enemy:
                    score *= ENEMY_BONUS
                enemy_eta = enemy_reaction_time(tx, ty, other_planets, player)
                if enemy_eta is not None and enemy_eta < travel_turns:
                    score *= REACTION_PENALTY
            candidates.append((score, src.id, tgt.id, need, angle))

    candidates.sort(reverse=True)
    committed = {p.id: 0 for p in other_planets}
    for _, src_id, tgt_id, need, angle in candidates:
        effective_need = need - committed[tgt_id]
        if effective_need <= 0:
            continue
        spare = reserves[src_id] - RESERVE
        if spare < effective_need:
            continue
        moves.append([src_id, angle, effective_need])
        reserves[src_id] -= effective_need
        committed[tgt_id] += effective_need

    return [[s, a, max(n, MIN_SEND)] for s, a, n in moves]


# ---------------------------------------------------------------------------
# Minimal forward simulator. State is plain dicts / lists for speed.
# ---------------------------------------------------------------------------


def _state_from_obs(obs):
    """Convert an observation into a mutable simulator state dict."""
    if isinstance(obs, dict):
        raw_planets = obs.get("planets", [])
        raw_fleets = obs.get("fleets", [])
        av = obs.get("angular_velocity", 0.0)
        raw_initial = obs.get("initial_planets", raw_planets)
        comet_ids = list(obs.get("comet_planet_ids", []))
    else:
        raw_planets = getattr(obs, "planets", [])
        raw_fleets = getattr(obs, "fleets", [])
        av = getattr(obs, "angular_velocity", 0.0)
        raw_initial = getattr(obs, "initial_planets", raw_planets)
        comet_ids = list(getattr(obs, "comet_planet_ids", []))
    planets = {}
    for p in raw_planets:
        planets[p[0]] = {"id": p[0], "owner": p[1], "x": p[2], "y": p[3],
                         "radius": p[4], "ships": p[5], "production": p[6]}
    fleets = []
    next_fid = -1
    for f in raw_fleets:
        fleets.append({"id": f[0], "owner": f[1], "x": f[2], "y": f[3],
                       "angle": f[4], "from": f[5], "ships": f[6]})
        if f[0] > next_fid:
            next_fid = f[0]
    initial_by_id = {p[0]: p for p in raw_initial}
    return {
        "planets": planets,
        "fleets": fleets,
        "av": av,
        "initial": initial_by_id,
        "comet_ids": set(comet_ids),
        "next_fid": next_fid + 1,
    }


def _state_to_obs(state, player):
    """Convert a simulator state back into an observation for an agent call."""
    planets_list = []
    for p in state["planets"].values():
        planets_list.append([p["id"], p["owner"], p["x"], p["y"], p["radius"],
                             p["ships"], p["production"]])
    fleets_list = []
    for f in state["fleets"]:
        fleets_list.append([f["id"], f["owner"], f["x"], f["y"], f["angle"],
                            f["from"], f["ships"]])
    initial_list = list(state["initial"].values())
    return {
        "planets": planets_list,
        "fleets": fleets_list,
        "player": player,
        "angular_velocity": state["av"],
        "initial_planets": initial_list,
        "comet_planet_ids": list(state["comet_ids"]),
    }


def _spawn_fleets(state, moves, owner):
    """Apply ``moves`` (list of [src_id, angle, ships]) as new fleets."""
    for src_id, angle, ships in moves:
        p = state["planets"].get(src_id)
        if p is None or p["owner"] != owner:
            continue
        ships = min(ships, p["ships"])
        if ships <= 0:
            continue
        p["ships"] -= ships
        sx = p["x"] + (p["radius"] + 0.5) * math.cos(angle)
        sy = p["y"] + (p["radius"] + 0.5) * math.sin(angle)
        state["fleets"].append({
            "id": state["next_fid"], "owner": owner, "x": sx, "y": sy,
            "angle": angle, "from": src_id, "ships": ships,
        })
        state["next_fid"] += 1


def _segment_hits_circle(ax, ay, bx, by, cx, cy, r):
    """Return the parameter t in [0, 1] at which segment (a, b) enters the
    disc (c, r), or None if no intersection.
    """
    dx, dy = bx - ax, by - ay
    seg_len2 = dx * dx + dy * dy
    if seg_len2 < EPS:
        if euclid(ax, ay, cx, cy) <= r:
            return 0.0
        return None
    fx, fy = ax - cx, ay - cy
    b = 2 * (fx * dx + fy * dy)
    c = fx * fx + fy * fy - r * r
    disc = b * b - 4 * seg_len2 * c
    if disc < 0:
        return None
    sq = math.sqrt(disc)
    t1 = (-b - sq) / (2 * seg_len2)
    t2 = (-b + sq) / (2 * seg_len2)
    if t1 > 1 or t2 < 0:
        return None
    return max(0.0, t1)


def _step(state):
    """Advance the state by one turn."""
    # Planet rotation
    for p in state["planets"].values():
        init = state["initial"].get(p["id"])
        if init is None:
            continue
        orbital_r = euclid(init[2], init[3], SUN_CX, SUN_CY)
        if orbital_r + p["radius"] < ROTATION_RADIUS_LIMIT:
            theta = math.atan2(p["y"] - SUN_CY, p["x"] - SUN_CX) + state["av"]
            p["x"] = SUN_CX + orbital_r * math.cos(theta)
            p["y"] = SUN_CY + orbital_r * math.sin(theta)

    # Fleet movement and collision
    combat = {pid: [] for pid in state["planets"]}
    surviving = []
    for f in state["fleets"]:
        speed = fleet_speed(f["ships"])
        new_x = f["x"] + speed * math.cos(f["angle"])
        new_y = f["y"] + speed * math.sin(f["angle"])
        # Out of bounds
        if new_x < 0 or new_x > BOARD or new_y < 0 or new_y > BOARD:
            continue
        # Sun collision
        if _segment_hits_circle(f["x"], f["y"], new_x, new_y,
                                SUN_CX, SUN_CY, SUN_RADIUS) is not None:
            continue
        # Planet collision: earliest hit wins
        best_t = 2.0
        best_pid = None
        for pid, p in state["planets"].items():
            t = _segment_hits_circle(f["x"], f["y"], new_x, new_y,
                                     p["x"], p["y"], p["radius"])
            if t is not None and t < best_t:
                best_t = t
                best_pid = pid
        if best_pid is not None:
            combat[best_pid].append((f["owner"], f["ships"]))
        else:
            f["x"], f["y"] = new_x, new_y
            surviving.append(f)
    state["fleets"] = surviving

    # Combat resolution
    for pid, arrivals in combat.items():
        if not arrivals:
            continue
        p = state["planets"][pid]
        by_owner = {}
        for owner, ships in arrivals:
            by_owner[owner] = by_owner.get(owner, 0) + ships
        ordered = sorted(by_owner.items(), key=lambda kv: -kv[1])
        if len(ordered) >= 2 and ordered[0][1] == ordered[1][1]:
            continue  # tie, all attackers destroyed, garrison untouched
        top_owner, top_ships = ordered[0]
        second = ordered[1][1] if len(ordered) > 1 else 0
        survivors = top_ships - second
        if survivors <= 0:
            continue
        if top_owner == p["owner"]:
            p["ships"] += survivors
        else:
            if survivors > p["ships"]:
                p["owner"] = top_owner
                p["ships"] = survivors - p["ships"]
            else:
                p["ships"] -= survivors

    # Production on owned planets (comets produce too; we approximate by
    # treating all planets with owner >= 0 uniformly).
    for p in state["planets"].values():
        if p["owner"] >= 0:
            p["ships"] += p["production"]


def _score(state, player):
    my = 0
    enemy = 0
    for p in state["planets"].values():
        if p["owner"] == player:
            my += p["ships"]
        elif p["owner"] >= 0:
            enemy += p["ships"]
    for f in state["fleets"]:
        if f["owner"] == player:
            my += f["ships"]
        elif f["owner"] >= 0:
            enemy += f["ships"]
    return my - enemy


def _opponents_of(state, player):
    """Return the list of other player ids currently alive."""
    ids = set()
    for p in state["planets"].values():
        if p["owner"] >= 0 and p["owner"] != player:
            ids.add(p["owner"])
    for f in state["fleets"]:
        if f["owner"] >= 0 and f["owner"] != player:
            ids.add(f["owner"])
    return ids


def rollout(obs, first_moves, opponent_plan_fn, player, turns=ROLLOUT_TURNS):
    """Run a rollout starting from ``obs`` with our first-turn moves and
    ``opponent_plan_fn`` supplying each opponent's moves per turn.

    Returns the end-state score (my ships - enemy ships).
    """
    state = _state_from_obs(obs)
    opponents = _opponents_of(state, player)
    # Turn 0: our moves + opponents' v4 plan (computed from their POV)
    _spawn_fleets(state, first_moves, player)
    for opp in opponents:
        opp_obs = _state_to_obs(state, opp)
        opp_moves = opponent_plan_fn(opp_obs)
        _spawn_fleets(state, opp_moves, opp)
    _step(state)

    for _ in range(turns - 1):
        # Both sides play v4 logic
        our_obs = _state_to_obs(state, player)
        our_moves = opponent_plan_fn(our_obs)
        _spawn_fleets(state, our_moves, player)
        for opp in _opponents_of(state, player):
            opp_obs = _state_to_obs(state, opp)
            opp_moves = opponent_plan_fn(opp_obs)
            _spawn_fleets(state, opp_moves, opp)
        _step(state)

    return _score(state, player)


def _v4_plan(obs):
    return plan_moves(obs, use_v4_features=True)


def _v2_plan(obs):
    return plan_moves(obs, use_v4_features=False)


def agent(obs):
    """Top-level adaptive agent. Picks between v2-style and v4-style plans
    by simulating each forward and scoring end state.
    """
    if isinstance(obs, dict):
        player = obs.get("player", 0)
    else:
        player = getattr(obs, "player", 0)

    plan_agg = _v2_plan(obs)
    plan_caut = _v4_plan(obs)

    score_agg = rollout(obs, plan_agg, _v4_plan, player)
    score_caut = rollout(obs, plan_caut, _v4_plan, player)

    return plan_agg if score_agg >= score_caut else plan_caut

