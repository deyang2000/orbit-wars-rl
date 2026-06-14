"""Mission-level neural student for Orbit Wars."""
from __future__ import annotations

import math
import os
import pickle
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

ROOT = os.environ.get("ORBIT_WARS_ROOT", str(Path(__file__).resolve().parent.parent))
DEFAULT_CKPT = os.path.join(ROOT, "checkpoints/champion_jax_neural_student/mission_bc_trace64/mission_bc_best.pkl")
FRAC_BINS = np.asarray([0.05, 0.10, 0.20, 0.35, 0.50, 0.70, 0.90, 1.0], dtype=np.float32)
FEAT_DIM = 47
_PARAMS = None
_META = {}


def _load():
    global _PARAMS, _META
    if _PARAMS is None:
        ckpt = os.environ.get("CHAMPION_MISSION_CKPT", DEFAULT_CKPT)
        with open(ckpt, "rb") as f:
            raw = pickle.load(f)
        _META = dict(raw.get("meta", {}))
        _PARAMS = {k: v for k, v in raw.items() if k != "meta"}
    return _PARAMS


def _speed(ships):
    return 1.0 + 5.0 * (math.log(max(float(ships), 1.0)) / math.log(1000.0)) ** 1.5


def _stats(planets, player):
    vals = dict(my_s=0.0, en_s=0.0, ne_s=0.0, my_p=0.0, en_p=0.0, ne_p=0.0, my_c=0.0, en_c=0.0, ne_c=0.0)
    for p in planets:
        owner = int(p[1]); ships = float(p[5]); prod = float(p[6])
        if owner == player:
            vals["my_s"] += ships; vals["my_p"] += prod; vals["my_c"] += 1
        elif owner >= 0:
            vals["en_s"] += ships; vals["en_p"] += prod; vals["en_c"] += 1
        else:
            vals["ne_s"] += ships; vals["ne_p"] += prod; vals["ne_c"] += 1
    return vals


def _fleet_pressure(fleets, player):
    my_n = en_n = my_s = en_s = 0.0
    for f in fleets or []:
        if len(f) < 7:
            continue
        if int(f[1]) == player:
            my_n += 1; my_s += float(f[6])
        else:
            en_n += 1; en_s += float(f[6])
    return my_n, en_n, my_s, en_s


def _feat(planets, fleets, player, step, episode_steps, si, ti, frac):
    s, t = planets[si], planets[ti]
    sx, sy, sr, ss, sp = float(s[2]), float(s[3]), float(s[4]), float(s[5]), float(s[6])
    tx, ty, tr, ts, tp = float(t[2]), float(t[3]), float(t[4]), float(t[5]), float(t[6])
    dist = math.hypot(tx - sx, ty - sy)
    send = max(1.0, min(ss, frac * ss))
    travel = max(1.0, (dist - sr - tr) / max(_speed(send), 1e-6))
    angle = math.atan2(ty - sy, tx - sx)
    st = _stats(planets, player); my_fn, en_fn, my_fs, en_fs = _fleet_pressure(fleets, player)
    target_owner = int(t[1]); target_rel = [target_owner == player, target_owner >= 0 and target_owner != player, target_owner < 0]
    src_dx, src_dy, tgt_dx, tgt_dy = sx - 50, sy - 50, tx - 50, ty - 50
    mid_x, mid_y = (sx + tx) * 0.5, (sy + ty) * 0.5
    sun_clear = abs((50 - sx) * math.sin(angle) - (50 - sy) * math.cos(angle))
    return np.asarray([
        step / max(1, episode_steps), float(s[0]) / 100, float(t[0]) / 100,
        sx / 100, sy / 100, tx / 100, ty / 100, src_dx / 50, src_dy / 50, tgt_dx / 50, tgt_dy / 50,
        math.hypot(src_dx, src_dy) / 70.8, math.hypot(tgt_dx, tgt_dy) / 70.8, sr / 10, tr / 10,
        ss / 100, ts / 100, math.log1p(max(0, ss)) / math.log(1000), math.log1p(max(0, ts)) / math.log(1000),
        sp / 10, tp / 10, send / 100, frac, dist / 141.5, travel / 100, math.sin(angle), math.cos(angle),
        sun_clear / 50, mid_x / 100, mid_y / 100, *[float(x) for x in target_rel],
        st["my_s"] / 500, st["en_s"] / 500, st["ne_s"] / 500, st["my_p"] / 50, st["en_p"] / 50, st["ne_p"] / 50,
        st["my_c"] / 48, st["en_c"] / 48, st["ne_c"] / 48, my_fn / 64, en_fn / 64, my_fs / 500, en_fs / 500,
        (ss - send) / 100,
    ], dtype=np.float32)


def _forward(p, x):
    h = jax.nn.relu(x @ p["w0"] + p["b0"])
    h = jax.nn.relu(h @ p["w1"] + p["b1"])
    return jax.nn.sigmoid((h @ p["score_w"] + p["score_b"]).squeeze(-1)), jnp.argmax(h @ p["frac_w"] + p["frac_b"], axis=-1)


@jax.jit
def _infer(p, x):
    return _forward(p, x)


def _point_seg_dist(px, py, x1, y1, x2, y2):
    dx, dy = x2 - x1, y2 - y1
    den = dx * dx + dy * dy
    if den <= 1e-9:
        return math.hypot(px - x1, py - y1)
    q = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / den))
    return math.hypot(px - (x1 + q * dx), py - (y1 + q * dy))


def _predict_planet(planet, initial_by_id, angular_velocity: float, eta: int):
    pid = int(planet[0])
    base = initial_by_id.get(pid, planet)
    ix, iy = float(base[2]), float(base[3])
    radius = float(planet[4])
    ox, oy = ix - 50.0, iy - 50.0
    orbital_r = math.hypot(ox, oy)
    if orbital_r + radius >= 50.0 or orbital_r <= 1e-6:
        return float(planet[2]), float(planet[3])
    theta = math.atan2(oy, ox) + angular_velocity * eta
    return 50.0 + orbital_r * math.cos(theta), 50.0 + orbital_r * math.sin(theta)


def _safe_angle(src, tgt, ships: float, initial_by_id, angular_velocity: float):
    sx, sy, sr = float(src[2]), float(src[3]), float(src[4])
    tx, ty, tr = float(tgt[2]), float(tgt[3]), float(tgt[4])
    speed = _speed(ships)
    for _ in range(4):
        dist = max(0.0, math.hypot(tx - sx, ty - sy) - sr - tr)
        eta = max(1, int(math.ceil(dist / max(speed, 1e-6))))
        tx, ty = _predict_planet(tgt, initial_by_id, angular_velocity, eta)
    a = math.atan2(ty - sy, tx - sx)
    lx, ly = sx + math.cos(a) * (sr + 0.1), sy + math.sin(a) * (sr + 0.1)
    d = max(0.0, math.hypot(tx - sx, ty - sy) - (sr + 0.1) - tr)
    ex, ey = lx + math.cos(a) * d, ly + math.sin(a) * d
    if _point_seg_dist(50, 50, lx, ly, ex, ey) >= 10.35:
        return a
    for delta in (0.18, -0.18, 0.35, -0.35, 0.55, -0.55):
        aa = a + delta
        ex, ey = lx + math.cos(aa) * d, ly + math.sin(aa) * d
        if _point_seg_dist(50, 50, lx, ly, ex, ey) >= 10.35:
            return aa
    return a


def agent(obs, config=None):
    try:
        p = _load()
        planets = [list(x) for x in obs.get("planets", [])]
        fleets = [list(x) for x in obs.get("fleets", obs.get("expeditions", []))]
        player = int(obs.get("player", 0)); step = int(obs.get("step", 0))
        episode_steps = int(getattr(config, "episodeSteps", 500) if config is not None else 500)
        owned = [i for i, q in enumerate(planets) if int(q[1]) == player and float(q[5]) >= 2.0]
        targets = [i for i, q in enumerate(planets) if int(q[1]) != player]
        initial_by_id = {int(q[0]): list(q) for q in obs.get("initial_planets", planets)}
        angular_velocity = float(obs.get("angular_velocity", 0.035))
        feats, meta = [], []
        for si in owned:
            for ti in targets:
                for frac in (0.10, 0.20, 0.35, 0.50, 0.70):
                    feats.append(_feat(planets, fleets, player, step, episode_steps, si, ti, frac))
                    meta.append((si, ti, frac))
        if not feats:
            return []
        score, frac_idx = _infer(p, jnp.asarray(np.stack(feats, axis=0)))
        score = np.asarray(score); frac_idx = np.asarray(frac_idx)
        threshold = float(os.environ.get("CHAMPION_MISSION_THRESHOLD", "0.70"))
        max_actions = int(os.environ.get("CHAMPION_MISSION_MAX_ACTIONS", "8"))
        order = np.argsort(score)[::-1]
        used = set(); out = []
        frac_bins = np.asarray(_META.get("frac_bins", FRAC_BINS), dtype=np.float32)
        for k in order:
            if float(score[k]) < threshold:
                break
            si, ti, _ = meta[int(k)]
            if si in used:
                continue
            frac = float(frac_bins[int(frac_idx[k])])
            ships = max(1.0, min(float(planets[si][5]), frac * float(planets[si][5])))
            a = _safe_angle(planets[si], planets[ti], ships, initial_by_id, angular_velocity)
            out.append([int(planets[si][0]), float(a), float(ships)])
            used.add(si)
            if len(out) >= max_actions:
                break
        return out
    except Exception:
        return []
