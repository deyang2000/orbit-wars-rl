"""Neural student trained directly on official Orbit Wars teacher moves."""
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
FEAT_DIM = 27
DEFAULT_CKPT = os.path.join(ROOT, "checkpoints/champion_jax_neural_student/official_move_bc_best.pkl")
_PARAMS = None


def _load():
    global _PARAMS
    if _PARAMS is None:
        ckpt = os.environ.get("CHAMPION_NEURAL_STUDENT_CKPT", DEFAULT_CKPT)
        with open(ckpt, "rb") as f:
            raw = pickle.load(f)
        _PARAMS = {k: v for k, v in raw.items() if k != "meta"}
    return _PARAMS


def _fleet_stats(fleets, player: int):
    mine = enemy = mine_ships = enemy_ships = 0.0
    for fl in fleets:
        if len(fl) < 6:
            continue
        ships = float(fl[5])
        if int(fl[1]) == player:
            mine += 1.0
            mine_ships += ships
        else:
            enemy += 1.0
            enemy_ships += ships
    return mine, enemy, mine_ships, enemy_ships


def _features(planets, fleets, player: int, step: int, episode_steps: int):
    x = np.zeros((1, MAX_PLANETS, FEAT_DIM), dtype=np.float32)
    active = np.zeros((MAX_PLANETS,), dtype=bool)
    ids = np.full((MAX_PLANETS,), -1, dtype=np.int32)
    ships_now = np.zeros((MAX_PLANETS,), dtype=np.float32)
    owned = np.zeros((MAX_PLANETS,), dtype=bool)

    my_ships = enemy_ships = neutral_ships = 0.0
    my_prod = enemy_prod = neutral_prod = 0.0
    my_count = enemy_count = neutral_count = 0.0
    for p in planets:
        owner = int(p[1])
        ships = float(p[5])
        prod = float(p[6])
        if owner == player:
            my_ships += ships
            my_prod += prod
            my_count += 1.0
        elif owner >= 0:
            enemy_ships += ships
            enemy_prod += prod
            enemy_count += 1.0
        else:
            neutral_ships += ships
            neutral_prod += prod
            neutral_count += 1.0
    my_fleet, enemy_fleet, my_fleet_ships, enemy_fleet_ships = _fleet_stats(fleets, player)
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
        my_fleet / 64.0,
        enemy_fleet / 64.0,
        my_fleet_ships / 500.0,
        enemy_fleet_ships / 500.0,
    ], dtype=np.float32)
    for i, p in enumerate(planets[:MAX_PLANETS]):
        pid, owner = int(p[0]), int(p[1])
        px, py = float(p[2]), float(p[3])
        r, ships, prod = float(p[4]), float(p[5]), float(p[6])
        active[i] = True
        ids[i] = pid
        ships_now[i] = ships
        owned[i] = owner == player
        dx, dy = px - 50.0, py - 50.0
        rel = [owner == player, owner >= 0 and owner != player, owner < 0]
        x[0, i] = np.asarray([
            pid / 100.0,
            *[float(v) for v in rel],
            px / 100.0,
            py / 100.0,
            dx / 50.0,
            dy / 50.0,
            math.hypot(dx, dy) / 70.8,
            r / 10.0,
            ships / 100.0,
            math.log1p(max(0.0, ships)) / math.log(1000.0),
            prod / 10.0,
            *glob.tolist(),
        ], dtype=np.float32)
    return jnp.asarray(x), active, owned, ids, ships_now


def _forward(params, x):
    h = jax.nn.relu(x @ params["w0"] + params["b0"])
    h = jax.nn.relu(h @ params["w1"] + params["b1"])
    raw_ang = h @ params["ang_w"] + params["ang_b"]
    norm = jnp.maximum(jnp.linalg.norm(raw_ang, axis=-1, keepdims=True), 1e-6)
    return (
        jax.nn.sigmoid((h @ params["act_w"] + params["act_b"]).squeeze(-1))[0],
        jax.nn.sigmoid((h @ params["frac_w"] + params["frac_b"]).squeeze(-1))[0],
        (raw_ang / norm)[0],
    )


@jax.jit
def _infer(params, x):
    return _forward(params, x)


def agent(obs, config=None):
    try:
        params = _load()
        planets = [list(p) for p in obs.get("planets", [])]
        fleets = [list(f) for f in obs.get("fleets", obs.get("expeditions", []))]
        player = int(obs.get("player", 0))
        step = int(obs.get("step", 0))
        episode_steps = int(getattr(config, "episodeSteps", 500) if config is not None else 500)
        x, active, owned, ids, ships_now = _features(planets, fleets, player, step, episode_steps)
        act_prob, frac, ang = _infer(params, x)
        act_prob = np.asarray(act_prob)
        frac = np.asarray(frac)
        ang = np.asarray(ang)
        threshold = float(os.environ.get("CHAMPION_NEURAL_STUDENT_ACT_THRESHOLD", "0.50"))
        max_actions = int(os.environ.get("CHAMPION_NEURAL_STUDENT_MAX_ACTIONS", "16"))
        min_ships = float(os.environ.get("CHAMPION_NEURAL_STUDENT_MIN_SHIPS", "1.0"))
        candidates = []
        for i in range(min(len(planets), MAX_PLANETS)):
            if not active[i] or not owned[i] or ships_now[i] < min_ships:
                continue
            prob = float(act_prob[i])
            if prob < threshold:
                continue
            ships = max(1.0, min(float(ships_now[i]), float(frac[i]) * float(ships_now[i])))
            angle = math.atan2(float(ang[i, 0]), float(ang[i, 1]))
            candidates.append((prob, [int(ids[i]), float(angle), float(ships)]))
        candidates.sort(key=lambda x: x[0], reverse=True)
        return [move for _, move in candidates[:max_actions]]
    except Exception:
        return []
