"""Pairwise neural source-target student for Orbit Wars."""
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

MAX_PLANETS = 48
PLANET_DIM = 23
PAIR_DIM = PLANET_DIM * 2 + 5
DEFAULT_CKPT = os.path.join(ROOT, "checkpoints/champion_jax_neural_student/pairwise_target_bc/pairwise_target_bc_best.pkl")
_PARAMS = None
_META = {}


def _load():
    global _PARAMS, _META
    if _PARAMS is None:
        ckpt = os.environ.get("CHAMPION_PAIRWISE_STUDENT_CKPT", DEFAULT_CKPT)
        with open(ckpt, "rb") as f:
            raw = pickle.load(f)
        _META = dict(raw.get("meta", {}))
        _PARAMS = {k: v for k, v in raw.items() if k != "meta"}
    return _PARAMS


def _planet_features(planets, player, step, episode_steps):
    x = np.zeros((MAX_PLANETS, PLANET_DIM), np.float32)
    active = np.zeros((MAX_PLANETS,), bool); owned = np.zeros((MAX_PLANETS,), bool)
    ids = np.full((MAX_PLANETS,), -1, np.int32); ships = np.zeros((MAX_PLANETS,), np.float32)
    my_s = en_s = ne_s = my_p = en_p = ne_p = my_c = en_c = ne_c = 0.0
    for p in planets:
        owner = int(p[1]); s = float(p[5]); prod = float(p[6])
        if owner == player: my_s += s; my_p += prod; my_c += 1
        elif owner >= 0: en_s += s; en_p += prod; en_c += 1
        else: ne_s += s; ne_p += prod; ne_c += 1
    glob = np.asarray([step / max(1, episode_steps), my_s / 500, en_s / 500, ne_s / 500, my_p / 50, en_p / 50, ne_p / 50, my_c / 48, en_c / 48, ne_c / 48], np.float32)
    for i, p in enumerate(planets[:MAX_PLANETS]):
        pid, owner = int(p[0]), int(p[1]); px, py = float(p[2]), float(p[3])
        r, s, prod = float(p[4]), float(p[5]), float(p[6]); dx, dy = px - 50, py - 50
        active[i] = True; owned[i] = owner == player; ids[i] = pid; ships[i] = s
        rel = [owner == player, owner >= 0 and owner != player, owner < 0]
        x[i] = np.asarray([pid / 100, *[float(v) for v in rel], px / 100, py / 100, dx / 50, dy / 50, math.hypot(dx, dy) / 70.8, r / 10, s / 100, math.log1p(max(0, s)) / math.log(1000), prod / 10, *glob.tolist()], np.float32)
    return x, active, owned, ids, ships


def _pair_features(x, active):
    pf = np.zeros((1, MAX_PLANETS, MAX_PLANETS, PAIR_DIM), np.float32)
    for i in range(MAX_PLANETS):
        for j in range(MAX_PLANETS):
            if not active[i] or not active[j] or i == j:
                continue
            sx, sy = x[i, 4] * 100, x[i, 5] * 100; tx, ty = x[j, 4] * 100, x[j, 5] * 100
            dx, dy = tx - sx, ty - sy; dist = math.hypot(dx, dy); a = math.atan2(dy, dx)
            pf[0, i, j] = np.concatenate([x[i], x[j], np.asarray([dx / 100, dy / 100, dist / 141.5, math.sin(a), math.cos(a)], np.float32)])
    return pf


def _forward(p, x, pf):
    h = jax.nn.relu(x @ p["w0"] + p["b0"])
    h = jax.nn.relu(h @ p["w1"] + p["b1"])
    ph = jax.nn.relu(pf @ p["pw0"] + p["pb0"])
    return jax.nn.sigmoid((h @ p["act_w"] + p["act_b"]).squeeze(-1))[0], jnp.argmax(h @ p["frac_w"] + p["frac_b"], -1)[0], (ph @ p["pw1"] + p["pb1"]).squeeze(-1)[0]


@jax.jit
def _infer(p, x, pf):
    return _forward(p, x, pf)


def _speed(ships):
    return 1.0 + 5.0 * (math.log(max(float(ships), 1.0)) / math.log(1000.0)) ** 1.5


def _angle(src, tgt, ships):
    sx, sy = float(src[2]), float(src[3])
    tx, ty = float(tgt[2]), float(tgt[3])
    return math.atan2(ty - sy, tx - sx)


def agent(obs, config=None):
    try:
        p = _load()
        planets = [list(x) for x in obs.get("planets", [])]
        player = int(obs.get("player", 0)); step = int(obs.get("step", 0))
        episode_steps = int(getattr(config, "episodeSteps", 500) if config is not None else 500)
        x, active, owned, ids, ships = _planet_features(planets, player, step, episode_steps)
        pf = _pair_features(x, active)
        act_prob, frac_idx, pair_logits = _infer(p, jnp.asarray(x[None]), jnp.asarray(pf))
        act_prob = np.asarray(act_prob); frac_idx = np.asarray(frac_idx); pair_logits = np.asarray(pair_logits)
        frac_bins = np.asarray(_META.get("frac_bins", [0.05, 0.10, 0.20, 0.35, 0.50, 0.70, 0.90, 1.0]), np.float32)
        threshold = float(os.environ.get("CHAMPION_PAIRWISE_STUDENT_ACT_THRESHOLD", "0.75"))
        max_actions = int(os.environ.get("CHAMPION_PAIRWISE_STUDENT_MAX_ACTIONS", "16"))
        out = []
        for i in range(min(len(planets), MAX_PLANETS)):
            if not active[i] or not owned[i] or ships[i] < 1.0 or float(act_prob[i]) < threshold:
                continue
            logits = pair_logits[i].copy()
            logits[~active] = -1e9; logits[i] = -1e9
            j = int(np.argmax(logits))
            frac = float(frac_bins[int(frac_idx[i])])
            send = max(1.0, min(float(ships[i]), frac * float(ships[i])))
            out.append((float(act_prob[i]), [int(ids[i]), float(_angle(planets[i], planets[j], send)), float(send)]))
        out.sort(key=lambda z: z[0], reverse=True)
        return [m for _, m in out[:max_actions]]
    except Exception:
        return []
