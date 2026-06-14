"""Deployable Champion JAX agent.

Loads the verified JAX policy checkpoint and emits Orbit Wars actions in the
Kaggle `[source_planet_id, angle, ships]` format.
"""
from __future__ import annotations

import os
import pickle
import sys
import functools
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

_ROOT = os.environ.get("ORBIT_WARS_ROOT", str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, _ROOT)
sys.path.insert(0, f"{_ROOT}/src")

from src.jax_env.orbit_wars_jax import (
    COMET_SPAWN_STEPS,
    DEFAULT_MAX_COMET_GROUPS,
    DEFAULT_MAX_COMET_PATH,
    DEFAULT_MAX_FLEETS,
    DEFAULT_MAX_PLANETS,
    DEFAULT_MAX_SHIP_SPEED,
    EnvState,
)
from src.jax_rl.policy import deterministic_actions_with_info, sample_actions

_PARAMS = None
_KEY = jax.random.PRNGKey(20260606)


@functools.partial(jax.jit, static_argnames=("player",))
def _sample_policy_actions(params, state, key, player: int):
    return sample_actions(params, state, player, key)[0]


@functools.partial(jax.jit, static_argnames=("player",))
def _deterministic_policy_actions(params, state, player: int, act_threshold):
    return deterministic_actions_with_info(params, state, player, act_threshold)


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


def _load_params():
    global _PARAMS
    if _PARAMS is None:
        ckpt = os.environ.get(
            "CHAMPION_JAX_CKPT",
            os.path.join(_ROOT, "checkpoints/champion_jax_verified/zoo_distill_best.pkl"),
        )
        with open(ckpt, "rb") as f:
            _PARAMS = pickle.load(f)
    return _PARAMS


def _player_id(obs) -> int:
    for key in ("player", "player_id", "index"):
        if key in obs:
            return int(obs[key])
    return 0


def _state_from_obs(obs, config=None):
    episode_steps = int(getattr(config, "episodeSteps", 300) if config is not None else 300)
    planets = [list(p) for p in obs.get("planets", [])]
    fleets = [list(f) for f in obs.get("fleets", [])]
    initial_planets = [list(p) for p in obs.get("initial_planets", planets)]
    initial_by_id = {int(p[0]): p for p in initial_planets}

    p_id = np.full((1, DEFAULT_MAX_PLANETS), -1, dtype=np.int32)
    p_owner = np.full((1, DEFAULT_MAX_PLANETS), -1, dtype=np.int32)
    p_x = np.zeros((1, DEFAULT_MAX_PLANETS), dtype=np.float32)
    p_y = np.zeros((1, DEFAULT_MAX_PLANETS), dtype=np.float32)
    p_radius = np.zeros((1, DEFAULT_MAX_PLANETS), dtype=np.float32)
    p_ships = np.zeros((1, DEFAULT_MAX_PLANETS), dtype=np.float32)
    p_prod = np.zeros((1, DEFAULT_MAX_PLANETS), dtype=np.float32)
    p_active = np.zeros((1, DEFAULT_MAX_PLANETS), dtype=bool)
    p_ix = np.zeros((1, DEFAULT_MAX_PLANETS), dtype=np.float32)
    p_iy = np.zeros((1, DEFAULT_MAX_PLANETS), dtype=np.float32)

    for i, p in enumerate(planets[:DEFAULT_MAX_PLANETS]):
        pid = int(p[0])
        ip = initial_by_id.get(pid, p)
        p_id[0, i] = pid
        p_owner[0, i] = int(p[1])
        p_x[0, i] = float(p[2])
        p_y[0, i] = float(p[3])
        p_radius[0, i] = float(p[4])
        p_ships[0, i] = float(p[5])
        p_prod[0, i] = float(p[6])
        p_active[0, i] = True
        p_ix[0, i] = float(ip[2])
        p_iy[0, i] = float(ip[3])

    f_id = np.full((1, DEFAULT_MAX_FLEETS), -1, dtype=np.int32)
    f_owner = np.full((1, DEFAULT_MAX_FLEETS), -1, dtype=np.int32)
    f_x = np.zeros((1, DEFAULT_MAX_FLEETS), dtype=np.float32)
    f_y = np.zeros((1, DEFAULT_MAX_FLEETS), dtype=np.float32)
    f_angle = np.zeros((1, DEFAULT_MAX_FLEETS), dtype=np.float32)
    f_ships = np.zeros((1, DEFAULT_MAX_FLEETS), dtype=np.float32)
    f_from = np.full((1, DEFAULT_MAX_FLEETS), -1, dtype=np.int32)
    f_active = np.zeros((1, DEFAULT_MAX_FLEETS), dtype=bool)
    for i, fl in enumerate(fleets[:DEFAULT_MAX_FLEETS]):
        f_id[0, i] = int(fl[0])
        f_owner[0, i] = int(fl[1])
        f_x[0, i] = float(fl[2])
        f_y[0, i] = float(fl[3])
        f_angle[0, i] = float(fl[4])
        f_from[0, i] = int(fl[5]) if len(fl) > 5 else -1
        f_ships[0, i] = float(fl[6]) if len(fl) > 6 else 0.0
        f_active[0, i] = True

    g = DEFAULT_MAX_COMET_GROUPS
    c = 4
    path_len = DEFAULT_MAX_COMET_PATH
    return EnvState(
        planets_id=jnp.asarray(p_id),
        planets_owner=jnp.asarray(p_owner),
        planets_x=jnp.asarray(p_x),
        planets_y=jnp.asarray(p_y),
        planets_radius=jnp.asarray(p_radius),
        planets_ships=jnp.asarray(p_ships),
        planets_production=jnp.asarray(p_prod),
        planets_active=jnp.asarray(p_active),
        planets_initial_x=jnp.asarray(p_ix),
        planets_initial_y=jnp.asarray(p_iy),
        comet_planet_ids=jnp.full((1, g, c), -1, dtype=jnp.int32),
        comet_path_x=jnp.zeros((1, g, c, path_len), dtype=jnp.float32),
        comet_path_y=jnp.zeros((1, g, c, path_len), dtype=jnp.float32),
        comet_path_len=jnp.zeros((1, g, c), dtype=jnp.int32),
        comet_ships=jnp.zeros((1, g), dtype=jnp.float32),
        comet_spawn_step=jnp.asarray(np.asarray(COMET_SPAWN_STEPS, dtype=np.int32)[None, :]),
        comet_path_index=jnp.full((1, g), -2, dtype=jnp.int32),
        fleets_id=jnp.asarray(f_id),
        fleets_owner=jnp.asarray(f_owner),
        fleets_x=jnp.asarray(f_x),
        fleets_y=jnp.asarray(f_y),
        fleets_angle=jnp.asarray(f_angle),
        fleets_ships=jnp.asarray(f_ships),
        fleets_from_planet=jnp.asarray(f_from),
        fleets_active=jnp.asarray(f_active),
        step=jnp.asarray([int(obs.get("step", 0))], dtype=jnp.int32),
        done=jnp.asarray([False]),
        winner=jnp.asarray([-2], dtype=jnp.int32),
        next_fleet_id=jnp.asarray([int(obs.get("next_fleet_id", len(fleets)))], dtype=jnp.int32),
        angular_velocity=jnp.asarray([float(obs.get("angular_velocity", 0.035))], dtype=jnp.float32),
        max_ship_speed=jnp.asarray([DEFAULT_MAX_SHIP_SPEED], dtype=jnp.float32),
        episode_steps=jnp.asarray([episode_steps], dtype=jnp.int32),
    )


def agent(obs, config=None):
    global _KEY
    try:
        params = _load_params()
        state = _state_from_obs(obs, config)
        player = _player_id(obs)
        step = int(obs.get("step", 0))
        _KEY, subkey = jax.random.split(jax.random.fold_in(_KEY, step + player * 1000))
        if os.environ.get("CHAMPION_JAX_STOCHASTIC", "0") == "1":
            actions = np.asarray(_sample_policy_actions(params, state, subkey, player)[0])
            tgt_idx = None
        else:
            threshold = float(os.environ.get("CHAMPION_JAX_ACT_THRESHOLD", "0.25"))
            det = _deterministic_policy_actions(params, state, player, threshold)
            actions = np.asarray(det[0][0])
            tgt_idx = np.asarray(det[3][0])

        planets = [list(p) for p in obs.get("planets", [])]
        initial_by_id = {int(p[0]): list(p) for p in obs.get("initial_planets", planets)}
        angular_velocity = float(obs.get("angular_velocity", 0.035))
        out = []
        for i, a in enumerate(actions):
            source_id = int(a[0])
            ships = float(a[2])
            if source_id < 0 or ships <= 0.0:
                continue
            angle = float(a[1])
            if "angle_heads" not in params and tgt_idx is not None and int(tgt_idx[i]) < len(planets):
                source = next((p for p in planets if int(p[0]) == source_id), None)
                target = planets[int(tgt_idx[i])]
                if source is not None:
                    angle = _physics_angle(source, target, ships, initial_by_id, angular_velocity)
            out.append([source_id, angle, ships])
        return out
    except Exception:
        return []
