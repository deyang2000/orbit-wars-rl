"""Learned JAX per-source official-action agent.

This agent does not call any zoo/heuristic policy. It loads a learned checkpoint
trained to emit official Kaggle actions directly: each owned planet predicts
whether to launch, how many ships, and the launch angle.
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
DEFAULT_CKPT = os.path.join(ROOT, "checkpoints/champion_jax_learned/per_source_bc_best.pkl")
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
        dx = x - 50.0
        dy = y - 50.0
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
        h @ params["angle_w"] + params["angle_b"],
        target,
    )


@jax.jit
def _infer(params, x):
    act, frac, angle, target = _forward(params, x)
    return (
        jax.nn.sigmoid(act)[0],
        jnp.argmax(frac[0], axis=-1),
        jnp.argmax(angle[0], axis=-1),
        jnp.argmax(target[0], axis=-1),
    )


def _speed(ships: float) -> float:
    ships = max(float(ships), 1.0)
    return 1.0 + 5.0 * (math.log(ships) / math.log(1000.0)) ** 1.5


def _predict_planet(p, initial_by_id, angular_velocity: float, eta: int):
    pid = int(p[0])
    ip = initial_by_id.get(pid, p)
    ix, iy = float(ip[2]), float(ip[3])
    radius = float(p[4])
    ox = ix - 50.0
    oy = iy - 50.0
    orbital_r = math.hypot(ox, oy)
    if orbital_r + radius >= 50.0 or orbital_r <= 1e-6:
        return float(p[2]), float(p[3])
    theta = math.atan2(oy, ox) + angular_velocity * eta
    return 50.0 + orbital_r * math.cos(theta), 50.0 + orbital_r * math.sin(theta)


def _segment_hits_sun(sx, sy, tx, ty, margin: float = 0.5) -> bool:
    vx, vy = tx - sx, ty - sy
    wx, wy = 50.0 - sx, 50.0 - sy
    denom = vx * vx + vy * vy
    if denom <= 1e-9:
        return False
    t = max(0.0, min(1.0, (wx * vx + wy * vy) / denom))
    px, py = sx + t * vx, sy + t * vy
    return math.hypot(px - 50.0, py - 50.0) < 10.0 + margin


def _physics_angle(source, target, ships: float, initial_by_id, angular_velocity: float):
    sx, sy = float(source[2]), float(source[3])
    tx, ty = float(target[2]), float(target[3])
    speed = _speed(ships)
    for _ in range(4):
        dist = max(0.0, math.hypot(tx - sx, ty - sy) - float(source[4]) - float(target[4]))
        eta = max(1, int(math.ceil(dist / max(speed, 1e-6))))
        tx, ty = _predict_planet(target, initial_by_id, angular_velocity, eta)
    angle = math.atan2(ty - sy, tx - sx)
    if not _segment_hits_sun(sx, sy, tx, ty):
        return angle
    dist = max(1.0, math.hypot(tx - sx, ty - sy))
    for delta in (0.18, -0.18, 0.35, -0.35, 0.55, -0.55):
        a = angle + delta
        px, py = sx + math.cos(a) * dist, sy + math.sin(a) * dist
        if not _segment_hits_sun(sx, sy, px, py):
            return a
    return angle


def _player_id(obs) -> int:
    for key in ("player", "player_id", "index"):
        if key in obs:
            return int(obs[key])
    return 0


def agent(obs, config=None):
    try:
        params = _load_params()
        planets = [list(p) for p in obs.get("planets", [])]
        player = _player_id(obs)
        step = int(obs.get("step", 0))
        episode_steps = int(getattr(config, "episodeSteps", 500) if config is not None else 500)
        x, active, ids, ships_now = _features(planets, player, step, episode_steps)
        act_prob, frac_idx, angle_idx, target_idx = _infer(params, x)
        act_prob = np.asarray(act_prob)
        frac_idx = np.asarray(frac_idx)
        angle_idx = np.asarray(angle_idx)
        target_idx = np.asarray(target_idx)
        frac_bins = np.asarray(_META.get("frac_bins", [0.025, 0.075, 0.15, 0.275, 0.425, 0.625, 0.875, 1.0]), dtype=np.float32)
        n_angle = int(_META.get("angle_bins", 72))
        threshold = float(os.environ.get("CHAMPION_LEARNED_ACT_THRESHOLD", "0.50"))
        max_actions = int(os.environ.get("CHAMPION_LEARNED_MAX_ACTIONS", "16"))
        use_target = "target_w" in params and _META.get("decode") == "learned_target_physics"
        initial_by_id = {int(p[0]): list(p) for p in obs.get("initial_planets", planets)}
        angular_velocity = float(obs.get("angular_velocity", 0.035))
        candidates = []
        for i, p in enumerate(planets[:MAX_PLANETS]):
            if not active[i] or int(p[1]) != player or ships_now[i] < 1.0:
                continue
            prob = float(act_prob[i])
            if prob < threshold:
                continue
            frac = float(frac_bins[int(frac_idx[i])])
            ships = max(1.0, min(float(ships_now[i]), frac * float(ships_now[i])))
            if use_target and int(target_idx[i]) < len(planets):
                angle = _physics_angle(p, planets[int(target_idx[i])], ships, initial_by_id, angular_velocity)
            else:
                angle = (int(angle_idx[i]) + 0.5) * (2.0 * math.pi / n_angle)
                if angle > math.pi:
                    angle -= 2.0 * math.pi
            candidates.append((prob, [int(ids[i]), float(angle), float(ships)]))
        candidates.sort(key=lambda x: x[0], reverse=True)
        return [a for _, a in candidates[:max_actions]]
    except Exception:
        return []
