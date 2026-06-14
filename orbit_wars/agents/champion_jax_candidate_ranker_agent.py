"""Candidate-Action Neural Ranker agent for Orbit Wars.

Loads a candidate_ranker model, generates candidate actions from board geometry,
scores them with the neural network, and greedily selects top candidates.

Key improvements over mission_bc:
  - Richer features (fleet pressure, ETA, action type classification)
  - Ship-budget-aware greedy selection
  - Physics-safe angle decode with sun avoidance
  - Does NOT call heuristic_agent or any zoo agent
"""
from __future__ import annotations

import math, os, pickle, sys
from pathlib import Path

import jax, jax.numpy as jnp
import numpy as np

ROOT = os.environ.get("ORBIT_WARS_ROOT", str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, ROOT)
sys.path.insert(0, f"{ROOT}/src")

DEFAULT_CKPT = os.path.join(ROOT, "checkpoints/champion_jax_neural_student/candidate_ranker/candidate_ranker_best.pkl")
FRAC_BINS_DEFAULT = np.asarray([0.05, 0.10, 0.20, 0.35, 0.50, 0.70, 0.90, 1.0], dtype=np.float32)
FEAT_DIM = 58  # must match training script
_PARAMS = None
_META = {}
_FRAC_BINS = None


def _load():
    global _PARAMS, _META, _FRAC_BINS
    if _PARAMS is not None:
        return
    ckpt = os.environ.get("CHAMPION_RANKER_CKPT", DEFAULT_CKPT)
    with open(ckpt, "rb") as f:
        raw = pickle.load(f)
    _META = dict(raw.get("meta", {}))
    _PARAMS = {k: v for k, v in raw.items() if k != "meta"}
    _FRAC_BINS = np.asarray(_META.get("frac_bins", FRAC_BINS_DEFAULT.tolist()), dtype=np.float32)


def _speed(ships):
    return 1.0 + 5.0 * (math.log(max(float(ships), 1.0)) / math.log(1000.0)) ** 1.5


def _planet_stats(planets, player):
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


def _fleet_stats(fleets, player):
    my_n = en_n = my_s = en_s = 0.0
    for f in fleets or []:
        if len(f) < 7:
            continue
        owner = int(f[1]); ships = float(f[6])
        if owner == player:
            my_n += 1; my_s += ships
        else:
            en_n += 1; en_s += ships
    return my_n, en_n, my_s, en_s


def _action_type(src_owner, tgt_owner, src_ships, tgt_ships, send_ships):
    atk = float(tgt_owner >= 0 and tgt_owner != src_owner)
    cap = float(tgt_owner < 0)
    rnf = float(tgt_owner == src_owner)
    ovw = float(send_ships > tgt_ships * 1.5) if tgt_ships > 0 else 0.0
    cns = float(send_ships <= src_ships * 0.3) if src_ships > 0 else 0.0
    return [atk, cap, rnf, ovw, cns]


def _feat(planets, fleets, player, step, episode_steps, src_i, tgt_i, frac, used_ships=0.0):
    """Build features for one candidate action. Must match training exactly."""
    s = planets[src_i]; t = planets[tgt_i]
    sx, sy, sr, ss, sp = float(s[2]), float(s[3]), float(s[4]), float(s[5]), float(s[6])
    tx, ty, tr, ts, tp = float(t[2]), float(t[3]), float(t[4]), float(t[5]), float(t[6])
    available = max(0.0, ss - used_ships)
    send = max(1.0, min(available, frac * ss))
    remain = available - send
    dist = math.hypot(tx - sx, ty - sy)
    travel_dist = max(0.0, dist - sr - tr)
    spd = _speed(send); eta = max(1.0, travel_dist / max(spd, 1e-6))
    prod_during = sp * min(eta, max(0, episode_steps - step))
    angle = math.atan2(ty - sy, tx - sx)
    st = _planet_stats(planets, player)
    my_fn, en_fn, my_fs, en_fs = _fleet_stats(fleets, player)
    target_owner = int(t[1])
    act_type = _action_type(player, target_owner, ss, ts, send)
    my_vs_enemy_ships = st["my_s"] / max(1.0, st["en_s"])
    my_vs_enemy_prod = st["my_p"] / max(1.0, st["en_p"])
    send_vs_target_ships = send / max(1.0, ts)
    src_dx, src_dy = sx - 50.0, sy - 50.0; tgt_dx, tgt_dy = tx - 50.0, ty - 50.0
    sun_clear = abs((50.0 - sx) * math.sin(angle) - (50.0 - sy) * math.cos(angle))
    return np.asarray([
        sx / 100, sy / 100, src_dx / 50, src_dy / 50, math.hypot(src_dx, src_dy) / 70.8, sr / 10, ss / 100,
        tx / 100, ty / 100, tgt_dx / 50, tgt_dy / 50, math.hypot(tgt_dx, tgt_dy) / 70.8, tr / 10, ts / 100, tp / 10,
        send / 100, frac, remain / max(1.0, ss), dist / 141.5, eta / 200, math.sin(angle), math.cos(angle),
        sun_clear / 50, (sx + tx) * 0.5 / 100, (sy + ty) * 0.5 / 100,
        math.log1p(max(0, send)) / math.log(1000),
        float(target_owner >= 0 and target_owner != player), float(target_owner < 0), float(target_owner == player),
        *act_type,
        st["my_s"] / 500, st["en_s"] / 500, st["ne_s"] / 500,
        st["my_p"] / 50, st["en_p"] / 50, st["ne_p"] / 50,
        st["my_c"] / 48, st["en_c"] / 48, st["ne_c"] / 48, my_vs_enemy_ships,
        my_fn / 64, en_fn / 64, my_fs / 500, en_fs / 500, my_vs_enemy_prod, send_vs_target_ships,
        sp / 10, math.log1p(max(0, ss)) / math.log(1000), (ss - send) / max(1.0, ss),
        float(s[0]) / 100, float(t[0]) / 100, step / max(1, episode_steps),
        prod_during / max(1.0, ss), (sp + tp) / 20,
    ], dtype=np.float32)


def _forward(p, x):
    h = jax.nn.relu(x @ p["w0"] + p["b0"])
    h = jax.nn.relu(h @ p["w1"] + p["b1"])
    score = jax.nn.sigmoid((h @ p["score_w"] + p["score_b"]).squeeze(-1))
    frac_logits = h @ p["frac_w"] + p["frac_b"]
    return score, frac_logits


@jax.jit
def _infer(p, x):
    return _forward(p, x)


def _infer_padded(params, feats):
    """Score candidates with stable JAX shapes to avoid per-step recompiles."""
    pad_n = max(1, int(os.environ.get("CHAMPION_RANKER_PAD_CANDIDATES", "4096")))
    feat_arr = np.stack(feats, axis=0).astype(np.float32)
    all_scores, all_frac_logits = [], []
    for start in range(0, len(feat_arr), pad_n):
        chunk = feat_arr[start:start + pad_n]
        valid_n = len(chunk)
        if valid_n < pad_n:
            padded = np.zeros((pad_n, FEAT_DIM), dtype=np.float32)
            padded[:valid_n] = chunk
            chunk = padded
        scores, frac_logits = _infer(params, jnp.asarray(chunk))
        all_scores.append(np.asarray(scores)[:valid_n])
        all_frac_logits.append(np.asarray(frac_logits)[:valid_n])
    return np.concatenate(all_scores, axis=0), np.concatenate(all_frac_logits, axis=0)


def _predict_planet(planet, initial_by_id, angular_velocity, eta):
    pid = int(planet[0])
    base = initial_by_id.get(pid, planet)
    ix, iy = float(base[2]), float(base[3]); radius = float(planet[4])
    ox, oy = ix - 50.0, iy - 50.0; orbital_r = math.hypot(ox, oy)
    if orbital_r + radius >= 50.0 or orbital_r <= 1e-6:
        return float(planet[2]), float(planet[3])
    theta = math.atan2(oy, ox) + angular_velocity * eta
    return 50.0 + orbital_r * math.cos(theta), 50.0 + orbital_r * math.sin(theta)


def _point_seg_dist(px, py, x1, y1, x2, y2):
    dx, dy = x2 - x1, y2 - y1; den = dx * dx + dy * dy
    if den <= 1e-9:
        return math.hypot(px - x1, py - y1)
    q = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / den))
    return math.hypot(px - (x1 + q * dx), py - (y1 + q * dy))


def _safe_angle(src, tgt, ships, initial_by_id, angular_velocity):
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
        aa = a + delta; ex, ey = lx + math.cos(aa) * d, ly + math.sin(aa) * d
        if _point_seg_dist(50, 50, lx, ly, ex, ey) >= 10.35:
            return aa
    return a


def _generate_candidates(planets, fleets, player, step, episode_steps):
    """Generate all feasible candidate actions from current board state."""
    owned = [(i, p) for i, p in enumerate(planets) if int(p[1]) == player and float(p[5]) >= 2.0]
    if not owned:
        return [], []

    # Targets: all non-owned planets + owned planets (for reinforce/defense)
    all_planets = list(range(len(planets)))

    feats, meta = [], []
    for si, src in owned:
        # Targets: keep deployment coverage close to training labels. Earlier
        # versions only considered a few own planets for reinforce, which left
        # many teacher moves unmappable during offline diagnostics.
        enemies = [(i, p) for i, p in enumerate(planets) if int(p[1]) >= 0 and int(p[1]) != player]
        neutrals = [(i, p) for i, p in enumerate(planets) if int(p[1]) < 0]
        own = [(i, p) for i, p in enumerate(planets) if int(p[1]) == player and i != si]

        # For attack/capture, try the full fraction support used by training.
        targets = enemies + neutrals
        for ti, tgt in targets:
            for frac in _FRAC_BINS:
                feats.append(_feat(planets, fleets, player, step, episode_steps, si, ti, frac))
                meta.append((si, ti, frac))

        # Reinforce/defense: include every own target with moderate fractions.
        ss = float(src[5])
        if ss > 10.0:
            for ti, tgt in own:
                for frac in (0.10, 0.20, 0.35, 0.50):
                    feats.append(_feat(planets, fleets, player, step, episode_steps, si, ti, frac))
                    meta.append((si, ti, frac))

    return feats, meta


def agent(obs, config=None):
    try:
        _load()
        planets = [list(x) for x in obs.get("planets", [])]
        fleets = [list(x) for x in obs.get("fleets", obs.get("expeditions", []))]
        player = int(obs.get("player", 0))
        step = int(obs.get("step", 0))
        episode_steps = int(getattr(config, "episodeSteps", 500) if config is not None else 500)
        initial_by_id = {int(q[0]): list(q) for q in obs.get("initial_planets", planets)}
        angular_velocity = float(obs.get("angular_velocity", 0.035))

        feats, meta = _generate_candidates(planets, fleets, player, step, episode_steps)
        if not feats:
            return []

        # Score all candidates with a fixed padded batch size. Candidate counts
        # change every step; feeding raw shapes into JAX causes repeated compiles.
        scores, frac_logits = _infer_padded(_PARAMS, feats)

        max_actions = int(os.environ.get("CHAMPION_RANKER_MAX_ACTIONS", "4"))
        max_per_source = int(os.environ.get("CHAMPION_RANKER_MAX_PER_SOURCE", "2"))
        min_ships = float(os.environ.get("CHAMPION_RANKER_MIN_SHIPS", "10.0"))

        # Top-N ranking: select best (source, target) pairs, sequential ship budget
        order = np.argsort(scores)[::-1]

        out = []
        src_used = {}  # si -> ships committed
        frac_bins = _FRAC_BINS

        for k in order:
            if len(out) >= max_actions:
                break
            si, ti, default_frac = meta[int(k)]
            committed = src_used.get(si, 0.0)
            if committed >= float(planets[si][5]) - 1.0:
                continue  # source exhausted
            src_launch_count = sum(1 for a in out if int(a[0]) == int(planets[si][0]))
            if src_launch_count >= max_per_source:
                continue

            remaining = float(planets[si][5]) - committed
            if remaining < min_ships:
                continue

            # Use model's predicted fraction (clamped to reasonable range for this source)
            frac_idx = int(np.argmax(frac_logits[k]))
            frac = float(frac_bins[frac_idx])
            # Send at least 50% of remaining ships, at most all
            frac = max(0.5, frac)
            ships = max(min_ships, min(remaining, frac * remaining))

            # Physics-safe angle
            angle = _safe_angle(planets[si], planets[ti], ships, initial_by_id, angular_velocity)

            out.append([int(planets[si][0]), float(angle), float(ships)])
            src_used[si] = committed + ships

        return out
    except Exception:
        return []
