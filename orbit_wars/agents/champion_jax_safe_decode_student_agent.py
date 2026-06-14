"""Neural target student with safer teacher-like launch decoding.

The neural checkpoint chooses source, target, and fraction. This wrapper only
replaces raw angle decoding with boundary-aware moving-target physics. It does
not call any zoo/heuristic agent.
"""
from __future__ import annotations

import math
import os
import pickle
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

ROOT = os.environ.get("ORBIT_WARS_ROOT", str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, ROOT)
sys.path.insert(0, f"{ROOT}/src")

MAX_PLANETS = 48
BOARD = 100.0
CENTER_X = 50.0
CENTER_Y = 50.0
SUN_R = 10.0
SUN_SAFETY = 0.35
LAUNCH_CLEARANCE = 0.1
ROTATION_LIMIT = 50.0
DEFAULT_CKPT = os.path.join(ROOT, "checkpoints/champion_jax_neural_student/official_target_bc_h_vs_r_159_lowlr/per_source_bc_best.pkl")
_PARAMS = None
_META = {}


def _load_params():
    global _PARAMS, _META
    if _PARAMS is None:
        ckpt = os.environ.get("CHAMPION_LEARNED_CKPT", DEFAULT_CKPT)
        with open(ckpt, "rb") as f:
            raw = pickle.load(f)
        _META = dict(raw.get("meta", {}))
        _PARAMS = {k: v for k, v in raw.items() if k != "meta"}
    return _PARAMS


def _features(planets, player: int, step: int, episode_steps: int):
    feats = np.zeros((1, MAX_PLANETS, 23), dtype=np.float32)
    active = np.zeros((MAX_PLANETS,), dtype=bool)
    ids = np.full((MAX_PLANETS,), -1, dtype=np.int32)
    ships_now = np.zeros((MAX_PLANETS,), dtype=np.float32)

    my_ships = enemy_ships = neutral_ships = 0.0
    my_prod = enemy_prod = neutral_prod = 0.0
    my_count = enemy_count = neutral_count = 0.0
    for p in planets:
        owner = int(p[1])
        ships = float(p[5])
        prod = float(p[6])
        if owner == player:
            my_ships += ships; my_prod += prod; my_count += 1
        elif owner >= 0:
            enemy_ships += ships; enemy_prod += prod; enemy_count += 1
        else:
            neutral_ships += ships; neutral_prod += prod; neutral_count += 1

    glob = np.asarray([
        step / max(1.0, episode_steps),
        my_ships / 500.0,
        enemy_ships / 500.0,
        neutral_ships / 500.0,
        my_prod / 50.0,
        enemy_prod / 50.0,
        neutral_prod / 50.0,
        my_count / 48.0,
        enemy_count / 48.0,
        neutral_count / 48.0,
    ], dtype=np.float32)

    for i, p in enumerate(planets[:MAX_PLANETS]):
        pid, owner = int(p[0]), int(p[1])
        x, y = float(p[2]), float(p[3])
        r, ships, prod = float(p[4]), float(p[5]), float(p[6])
        ids[i] = pid
        ships_now[i] = ships
        active[i] = True
        dx = x - CENTER_X
        dy = y - CENTER_Y
        rel = [owner == player, owner >= 0 and owner != player, owner < 0]
        feats[0, i] = np.asarray([
            pid / 100.0,
            *[float(v) for v in rel],
            x / 100.0,
            y / 100.0,
            dx / 50.0,
            dy / 50.0,
            math.hypot(dx, dy) / 70.8,
            r / 10.0,
            ships / 100.0,
            math.log1p(max(0.0, ships)) / math.log(1000.0),
            prod / 10.0,
            *glob.tolist(),
        ], dtype=np.float32)
    return jnp.asarray(feats), active, ids, ships_now


def _forward(params, x):
    h = jax.nn.relu(x @ params["w0"] + params["b0"])
    h = jax.nn.relu(h @ params["w1"] + params["b1"])
    target = jnp.zeros((*h.shape[:2], h.shape[1]), dtype=jnp.float32)
    if "target_w" in params:
        target = jnp.einsum("bih,hk,bjk->bij", h, params["target_w"], h) / jnp.sqrt(float(h.shape[-1]))
    return (
        (h @ params["act_w"] + params["act_b"]).squeeze(-1),
        h @ params["frac_w"] + params["frac_b"],
        target,
    )


@jax.jit
def _infer(params, x):
    act, frac, target = _forward(params, x)
    return jax.nn.sigmoid(act)[0], jnp.argmax(frac[0], axis=-1), target[0]


def _speed(ships: float) -> float:
    return 1.0 + 5.0 * (math.log(max(float(ships), 1.0)) / math.log(1000.0)) ** 1.5


def _point_seg_dist(px, py, x1, y1, x2, y2):
    dx = x2 - x1
    dy = y2 - y1
    denom = dx * dx + dy * dy
    if denom <= 1e-9:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / denom))
    qx = x1 + t * dx
    qy = y1 + t * dy
    return math.hypot(px - qx, py - qy)


def _ray_board_exit_dist(x, y, angle):
    ca, sa = math.cos(angle), math.sin(angle)
    tmax = 1e18
    if ca > 1e-9:
        tmax = min(tmax, (BOARD - x) / ca)
    elif ca < -1e-9:
        tmax = min(tmax, -x / ca)
    if sa > 1e-9:
        tmax = min(tmax, (BOARD - y) / sa)
    elif sa < -1e-9:
        tmax = min(tmax, -y / sa)
    return tmax


def _safe_aim(src, tx, ty, tr):
    sx, sy, sr = float(src[2]), float(src[3]), float(src[4])
    angle = math.atan2(ty - sy, tx - sx)
    lx = sx + math.cos(angle) * (sr + LAUNCH_CLEARANCE)
    ly = sy + math.sin(angle) * (sr + LAUNCH_CLEARANCE)
    hit_dist = max(0.0, math.hypot(tx - sx, ty - sy) - (sr + LAUNCH_CLEARANCE) - tr)
    ex = lx + math.cos(angle) * hit_dist
    ey = ly + math.sin(angle) * hit_dist
    if _point_seg_dist(CENTER_X, CENTER_Y, lx, ly, ex, ey) < SUN_R + SUN_SAFETY:
        return None
    if _ray_board_exit_dist(lx, ly, angle) < hit_dist - 0.5:
        return None
    return angle, hit_dist


def _predict_planet(p, initial_by_id, angular_velocity, turns):
    pid = int(p[0])
    init = initial_by_id.get(pid, p)
    ox, oy = float(init[2]) - CENTER_X, float(init[3]) - CENTER_Y
    orbital_r = math.hypot(ox, oy)
    if orbital_r + float(init[4]) >= ROTATION_LIMIT or orbital_r <= 1e-6:
        return float(p[2]), float(p[3])
    cur_ang = math.atan2(float(p[3]) - CENTER_Y, float(p[2]) - CENTER_X)
    a = cur_ang + angular_velocity * turns
    return CENTER_X + orbital_r * math.cos(a), CENTER_Y + orbital_r * math.sin(a)


def _intercept_angle(src, target, ships, initial_by_id, angular_velocity):
    tx, ty = float(target[2]), float(target[3])
    best = None
    for _ in range(5):
        aim = _safe_aim(src, tx, ty, float(target[4]))
        if aim is None:
            return None
        angle, dist = aim
        turns = max(1, int(math.ceil(dist / max(_speed(ships), 1e-6))))
        tx, ty = _predict_planet(target, initial_by_id, angular_velocity, turns)
        best = angle
    aim = _safe_aim(src, tx, ty, float(target[4]))
    return aim[0] if aim is not None else best


def _target_order(logits, active, source_i, planets, player):
    vals = np.asarray(logits, dtype=np.float32).copy()
    vals[~active] = -1e9
    vals[source_i] = -1e9
    # Bias away from self-owned targets unless the network is very confident.
    for j, p in enumerate(planets[:MAX_PLANETS]):
        if int(p[1]) == player:
            vals[j] -= float(os.environ.get("CHAMPION_SAFE_DECODE_OWN_TARGET_PENALTY", "0.75"))
    return list(np.argsort(vals)[::-1])


def agent(obs, config=None):
    try:
        params = _load_params()
        planets = [list(p) for p in obs.get("planets", [])]
        player = int(obs.get("player", 0))
        step = int(obs.get("step", 0))
        episode_steps = int(getattr(config, "episodeSteps", 500) if config is not None else 500)
        x, active, ids, ships_now = _features(planets, player, step, episode_steps)
        act_prob, frac_idx, target_logits = _infer(params, x)
        act_prob = np.asarray(act_prob)
        frac_idx = np.asarray(frac_idx)
        target_logits = np.asarray(target_logits)
        frac_bins = np.asarray(_META.get("frac_bins", [0.025, 0.075, 0.15, 0.275, 0.425, 0.625, 0.875, 1.0]), dtype=np.float32)
        threshold = float(os.environ.get("CHAMPION_LEARNED_ACT_THRESHOLD", "0.75"))
        max_actions = int(os.environ.get("CHAMPION_LEARNED_MAX_ACTIONS", "8"))
        min_ships = float(os.environ.get("CHAMPION_LEARNED_MIN_SHIPS", "2.0"))
        initial_by_id = {int(p[0]): list(p) for p in obs.get("initial_planets", planets)}
        angular_velocity = float(obs.get("angular_velocity", 0.035))
        candidates = []
        for i, p in enumerate(planets[:MAX_PLANETS]):
            if not active[i] or int(p[1]) != player or ships_now[i] < min_ships:
                continue
            prob = float(act_prob[i])
            if prob < threshold:
                continue
            frac = float(frac_bins[int(frac_idx[i])])
            send = max(1.0, min(float(ships_now[i]), frac * float(ships_now[i])))
            angle = None
            for j in _target_order(target_logits[i], active, i, planets, player)[:6]:
                angle = _intercept_angle(p, planets[int(j)], send, initial_by_id, angular_velocity)
                if angle is not None:
                    break
            if angle is None:
                continue
            candidates.append((prob, [int(ids[i]), float(angle), float(send)]))
        candidates.sort(key=lambda z: z[0], reverse=True)
        return [move for _, move in candidates[:max_actions]]
    except Exception:
        return []
