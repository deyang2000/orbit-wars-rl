"""
Orbit Wars -- v4 + ML Shot Validator (ENSEMBLE) + topk1

Extracted from: konbu17/train-submit-v4-ml-validator-topk2-tutorial
Reference LB target: ~970+

Pipeline:
  1. Data collection -- v4 self-plays vs 5 opponents, every shot recorded with success/failure label
  2. Feature extraction -- 24-dim hand-crafted features per shot
  3. Model training -- 3-model ensemble of small MLPs with PyTorch
  4. NumPy export -- convert weights for Kaggle submission (no PyTorch dependency)
  5. Agent assembly -- v4 source + numpy validator + topk1 wrapper into main.py
  6. submission.tar.gz -- ready to submit
"""

import math
import random
import time
import multiprocessing as mp
import re
import tarfile
import glob
import subprocess
import sys
import importlib
import os as _os
import shutil
from pathlib import Path

import numpy as np

# =============================================================================
# 0. Configuration
# =============================================================================

BOARD = 100.0
MAX_SPEED = 6.0
FEATURE_DIM = 24
VAL_THRESHOLD = 0.30

WORK = Path("/kaggle/working")
WORK.mkdir(exist_ok=True)

# =============================================================================
# 1. Environment & Imports
# =============================================================================

# In the Kaggle notebook, the wheel is installed from a bundled dataset.
# For standalone use, ensure kaggle_environments >= 1.28 with orbit_wars support:
#   pip install kaggle_environments>=1.28.1
from kaggle_environments import make

import torch
import torch.nn as nn

# =============================================================================
# 2. Baseline opponents for self-play
# =============================================================================

OPPONENTS_DIR = WORK / "opponents"
OPPONENTS_DIR.mkdir(exist_ok=True)

OPPONENT_CODES = {
    "nearest_sniper.py": '''
import math
def agent(obs, config=None):
    me = obs["player"] if isinstance(obs, dict) else obs.player
    planets = obs["planets"] if isinstance(obs, dict) else obs.planets
    moves = []
    for src in planets:
        sid, owner, sx, sy, sr, ships, _ = src
        if int(owner) != int(me) or int(ships) < 2: continue
        best_pid, best_d, best_pxy = -1, 1e9, None
        for tgt in planets:
            tid, towner, tx, ty, tr, tships, _ = tgt
            if int(tid) == int(sid): continue
            if int(towner) == int(me): continue
            d = math.hypot(float(tx)-float(sx), float(ty)-float(sy))
            if d < best_d:
                best_d, best_pid, best_pxy = d, int(tid), (float(tx), float(ty), int(tships))
        if best_pid < 0 or best_pxy is None: continue
        ang = math.atan2(best_pxy[1]-float(sy), best_pxy[0]-float(sx))
        send = min(int(ships)-1, best_pxy[2]+1)
        if send > 0: moves.append([int(sid), float(ang), int(send)])
    return moves
''',
    "weakest_first.py": '''
import math
def agent(obs, config=None):
    me = obs["player"] if isinstance(obs, dict) else obs.player
    planets = obs["planets"] if isinstance(obs, dict) else obs.planets
    moves = []
    for src in planets:
        sid, owner, sx, sy, sr, ships, _ = src
        if int(owner) != int(me) or int(ships) < 5: continue
        candidates = []
        for tgt in planets:
            tid, towner, tx, ty, tr, tships, _ = tgt
            if int(tid) == int(sid) or int(towner) == int(me): continue
            candidates.append((int(tships), float(tx), float(ty), int(tid)))
        if not candidates: continue
        candidates.sort()
        ts, tx, ty, tid = candidates[0]
        ang = math.atan2(ty-float(sy), tx-float(sx))
        send = min(int(ships)-1, ts+2)
        if send > 0: moves.append([int(sid), float(ang), int(send)])
    return moves
''',
    "production_first.py": '''
import math
def agent(obs, config=None):
    me = obs["player"] if isinstance(obs, dict) else obs.player
    planets = obs["planets"] if isinstance(obs, dict) else obs.planets
    moves = []
    for src in planets:
        sid, owner, sx, sy, sr, ships, _ = src
        if int(owner) != int(me) or int(ships) < 5: continue
        best = None
        for tgt in planets:
            tid, towner, tx, ty, tr, tships, prod = tgt
            if int(tid) == int(sid) or int(towner) == int(me): continue
            score = float(prod) - 0.05 * int(tships)
            if best is None or score > best[0]:
                best = (score, float(tx), float(ty), int(tid), int(tships))
        if best is None: continue
        _, tx, ty, tid, tships = best
        ang = math.atan2(ty-float(sy), tx-float(sx))
        send = min(int(ships)-1, tships+3)
        if send > 0: moves.append([int(sid), float(ang), int(send)])
    return moves
''',
    "defender.py": '''
import math
def agent(obs, config=None):
    me = obs["player"] if isinstance(obs, dict) else obs.player
    planets = obs["planets"] if isinstance(obs, dict) else obs.planets
    fleets = obs["fleets"] if isinstance(obs, dict) else obs.fleets
    mine = [p for p in planets if int(p[1]) == int(me)]
    if not mine: return []
    threats = set()
    for f in fleets:
        if int(f[1]) == int(me): continue
        for p in mine:
            if math.hypot(float(f[2])-float(p[2]), float(f[3])-float(p[3])) < 40:
                threats.add(int(p[0]))
                break
    moves = []
    for src in mine:
        sid, _, sx, sy, sr, ships, _ = src
        if int(ships) < 8: continue
        if int(sid) in threats:
            best = None
            for p in mine:
                if int(p[0]) == int(sid) or int(p[0]) not in threats: continue
                d = math.hypot(float(p[2])-float(sx), float(p[3])-float(sy))
                if best is None or d < best[0]:
                    best = (d, float(p[2]), float(p[3]), int(p[0]))
            if best is not None:
                _, tx, ty, tid = best
                ang = math.atan2(ty-float(sy), tx-float(sx))
                send = max(int(ships)//2, 1)
                moves.append([int(sid), float(ang), int(send)])
            continue
        best = None
        for tgt in planets:
            tid, towner, tx, ty, tr, tships, _ = tgt
            if int(tid) == int(sid) or int(towner) == int(me): continue
            d = math.hypot(float(tx)-float(sx), float(ty)-float(sy))
            if best is None or d < best[0]:
                best = (d, float(tx), float(ty), int(tid), int(tships))
        if best is None: continue
        _, tx, ty, tid, tships = best
        ang = math.atan2(ty-float(sy), tx-float(sx))
        send = min(int(ships)-1, tships+2)
        if send > 0: moves.append([int(sid), float(ang), int(send)])
    return moves
''',
}

OPPONENT_PATHS = []
for fname, code in OPPONENT_CODES.items():
    p = OPPONENTS_DIR / fname
    p.write_text(code)
    OPPONENT_PATHS.append(str(p))
    print(f"  wrote {p}")

# =============================================================================
# 3. Data collection helpers
# =============================================================================

def fleet_speed(ships):
    if ships <= 0:
        return 1.0
    return 1.0 + (MAX_SPEED - 1.0) * (math.log(max(ships, 1)) / math.log(1000.0)) ** 1.5


def find_target_via_ray(src_xy, send_angle, planets, ray_horizon=200.0, perp_margin=1.0):
    """Recover the (likely) target planet of a shot from its (src, angle)."""
    sx, sy = src_xy
    fx, fy = math.cos(send_angle), math.sin(send_angle)
    best_pid, best_perp = -1, 1e9
    for p in planets:
        pid, _, px, py, pr, _, _ = p
        pid = int(pid)
        px = float(px)
        py = float(py)
        pr = float(pr)
        dx = px - sx
        dy = py - sy
        t = dx * fx + dy * fy
        if t <= 0 or t > ray_horizon:
            continue
        perp = abs(dx * fy - dy * fx)
        if perp <= pr + perp_margin and perp < best_perp:
            best_perp = perp
            best_pid = pid
    return best_pid


def label_outcome(env_steps, target_id, side, arrival_turn, window=10):
    """Label = 1 iff `side` owns `target_id` at any turn in [arrival, arrival+window]."""
    end_t = min(arrival_turn + window, len(env_steps) - 1)
    start_t = min(arrival_turn, end_t)
    for t in range(start_t, end_t + 1):
        s = env_steps[t][side].observation
        if s is None:
            continue
        for p in s["planets"]:
            if int(p[0]) == target_id and int(p[1]) == side:
                return 1
    return 0


def encode_shot(obs, src_id, target_id, ships_sent):
    """24-dim hand-crafted feature vector for a single shot."""
    pdict = {int(p[0]): p for p in obs["planets"]}
    if src_id not in pdict or target_id not in pdict:
        return None
    src = pdict[src_id]
    tgt = pdict[target_id]
    me = int(obs.get("player", 0))
    fleets = obs.get("fleets", [])
    planets = obs["planets"]

    my_ships_total = sum(int(p[5]) for p in planets if int(p[1]) == me)
    enemy_ships_total = sum(int(p[5]) for p in planets if int(p[1]) >= 0 and int(p[1]) != me)
    my_planets = sum(1 for p in planets if int(p[1]) == me)
    enemy_planets = sum(1 for p in planets if int(p[1]) >= 0 and int(p[1]) != me)

    sx, sy, sr, sships = float(src[2]), float(src[3]), float(src[4]), int(src[5])
    tx, ty, tr, tships = float(tgt[2]), float(tgt[3]), float(tgt[4]), int(tgt[5])
    sprod, tprod = float(src[6]), float(tgt[6])

    dx, dy = tx - sx, ty - sy
    dist = max(math.hypot(dx, dy) - sr - tr, 0.0)
    speed = fleet_speed(ships_sent)
    eta = dist / max(speed, 0.5)

    own_self = 1.0 if int(tgt[1]) == me else 0.0
    own_neutral = 1.0 if int(tgt[1]) < 0 else 0.0
    own_enemy = 1.0 if (int(tgt[1]) >= 0 and int(tgt[1]) != me) else 0.0

    ship_frac = ships_sent / max(sships, 1)

    ally_n = sum(1 for f in fleets if int(f[1]) == me)
    ally_s = sum(int(f[6]) for f in fleets if int(f[1]) == me)
    enemy_n = sum(1 for f in fleets if int(f[1]) != me)
    enemy_s = sum(int(f[6]) for f in fleets if int(f[1]) != me)

    turn = int(obs.get("step", 0))

    return np.array([
        sships / 100.0, sprod / 5.0, sr / 4.0,
        tships / 100.0, tprod / 5.0, tr / 4.0,
        own_self, own_neutral, own_enemy,
        ships_sent / 100.0, ship_frac,
        dist / BOARD, eta / 60.0, speed / MAX_SPEED,
        ally_n / 10.0, ally_s / 100.0, enemy_n / 10.0, enemy_s / 100.0,
        turn / 500.0, my_ships_total / 200.0, enemy_ships_total / 200.0,
        (my_ships_total - enemy_ships_total) / 200.0,
        my_planets / 20.0, enemy_planets / 20.0,
    ], dtype=np.float32)


def collect_one_game(args):
    """Run one v4 vs opponent game and return (features, labels) for every v4 shot."""
    teacher_path, opponent_path, seed, side, game_id = args
    paths = [teacher_path, opponent_path] if side == 0 else [opponent_path, teacher_path]
    env = make("orbit_wars", configuration={"randomSeed": seed}, debug=False)
    try:
        env.run(paths)
    except Exception as e:
        return [], game_id, str(e)

    rows = []
    for step_idx, st in enumerate(env.steps):
        s = st[side]
        obs = s.observation
        action = s.action or []
        if obs is None or not action:
            continue
        planets = obs["planets"]
        src_xy = {int(p[0]): (float(p[2]), float(p[3])) for p in planets}
        for mv in action:
            try:
                src_id, ang, ships = int(mv[0]), float(mv[1]), int(mv[2])
            except Exception:
                continue
            if src_id not in src_xy:
                continue
            tgt_id = find_target_via_ray(src_xy[src_id], ang, planets)
            if tgt_id < 0 or tgt_id == src_id:
                continue
            tgt_owner = next((int(p[1]) for p in planets if int(p[0]) == tgt_id), -2)
            if tgt_owner == side:
                continue  # skip own-planet reinforcements
            feat = encode_shot(obs, src_id, tgt_id, ships)
            if feat is None:
                continue
            tx, ty, tr = next(
                ((float(p[2]), float(p[3]), float(p[4])) for p in planets if int(p[0]) == tgt_id),
                (0, 0, 0),
            )
            sx, sy = src_xy[src_id]
            sr = next((float(p[4]) for p in planets if int(p[0]) == src_id), 0)
            dist = max(math.hypot(tx - sx, ty - sy) - sr - tr, 0.0)
            speed = fleet_speed(ships)
            eta_turns = max(int(math.ceil(dist / max(speed, 0.5))), 1)
            arrival_turn = step_idx + eta_turns
            label = label_outcome(env.steps, tgt_id, side, arrival_turn, window=10)
            rows.append((feat, label, game_id, step_idx))
    return rows, game_id, None


# =============================================================================
# 4. Data collection execution
# =============================================================================

TEACHER = str(OPPONENTS_DIR / "v4_agent.py")  # Placeholder; actual v4 source is external

SEEDS = list(range(101, 111))
SELFPLAY_SEEDS = list(range(101, 131))

jobs = []
gid = 0
for opp in OPPONENT_PATHS:
    seed_list = SELFPLAY_SEEDS if opp == TEACHER else SEEDS
    for seed in seed_list:
        for side in (0, 1):
            gid += 1
            jobs.append((TEACHER, opp, seed, side, gid))
print(f"Jobs: {len(jobs)} games (teacher=v4, {len(OPPONENT_PATHS)} opps, {len(SEEDS)} seeds x 2 sides)")

all_rows = []
failed = 0
t0 = time.time()
with mp.Pool(processes=4) as pool:
    for i, (rows, gid_, err) in enumerate(pool.imap_unordered(collect_one_game, jobs)):
        if err is not None:
            failed += 1
            print(f"  [WARN] game {gid_} failed: {err[:80]}")
        else:
            all_rows.extend(rows)
        if (i + 1) % 5 == 0:
            print(f"  {i+1}/{len(jobs)} games, rows={len(all_rows)}, t={time.time()-t0:.0f}s")

print(f"\nDone: {len(all_rows)} shots collected ({failed} games failed)")
feats = np.stack([r[0] for r in all_rows]).astype(np.float32)
labels = np.asarray([r[1] for r in all_rows], dtype=np.float32)
meta_game = np.asarray([r[2] for r in all_rows], dtype=np.int32)
pos_rate = labels.mean()
print(f"  features: {feats.shape}, labels: {labels.shape}")
print(f"  positive rate: {pos_rate*100:.1f}%")

if pos_rate > 0.85:
    print(f"  WARNING: pos_rate is high ({pos_rate*100:.1f}%). Validator may be over-cautious.")
elif pos_rate < 0.40:
    print(f"  WARNING: pos_rate is low ({pos_rate*100:.1f}%). Opponents may be too strong.")

np.savez_compressed(WORK / "shot_dataset.npz", features=feats, labels=labels.astype(np.int64), meta_game=meta_game)
print(f"  saved {WORK}/shot_dataset.npz")

# =============================================================================
# 5. Model definition: MLP Shot Validator
# =============================================================================

class ShotValidator(nn.Module):
    def __init__(self, in_dim=24, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def _select_device():
    if not torch.cuda.is_available():
        return torch.device("cpu"), "cuda not available"
    try:
        _ = torch.zeros(4, device="cuda") + 1
        torch.cuda.synchronize()
        return torch.device("cuda"), "cuda OK"
    except Exception as e:
        return torch.device("cpu"), f"cuda failed ({type(e).__name__}: {str(e)[:60]}), using CPU"


device, why = _select_device()
print(f"Training on: {device} ({why})")

# Game-level val split (random row split would leak shots within a game)
rng = np.random.default_rng(42)
games = np.unique(meta_game)
rng.shuffle(games)
n_val = max(1, int(len(games) * 0.2))
val_games = set(games[:n_val].tolist())
val_mask = np.array([g in val_games for g in meta_game], dtype=bool)
Xt, yt = feats[~val_mask], labels[~val_mask]
Xv, yv = feats[val_mask], labels[val_mask]
print(f"  train: {len(Xt)} shots ({len(games)-n_val} games), val: {len(Xv)} shots ({n_val} games)")
print(f"  train pos: {yt.mean()*100:.1f}%, val pos: {yv.mean()*100:.1f}%")

# Class-balanced pos_weight
pr = max(yt.mean(), 1e-6)
pos_weight = torch.tensor([(1.0 - pr) / pr], device=device)
print(f"  pos_weight (neg/pos): {pos_weight.item():.3f}")

# =============================================================================
# 6. Train ensemble
# =============================================================================

Xt_t = torch.from_numpy(Xt).to(device)
yt_t = torch.from_numpy(yt).to(device)
Xv_t = torch.from_numpy(Xv).to(device)
yv_t = torch.from_numpy(yv).to(device)

EPOCHS = 40
BATCH = 512
ENSEMBLE_SEEDS = [42, 100, 7]

trained_models = []
for mi, seed in enumerate(ENSEMBLE_SEEDS):
    print(f"\n--- Training model {mi+1}/{len(ENSEMBLE_SEEDS)} (seed={seed}) ---")
    torch.manual_seed(seed)
    model = ShotValidator(in_dim=24, hidden=64).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    best_acc03 = 0
    best_sd = None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        idx = torch.randperm(len(Xt_t), device=device)
        losses = []
        for i in range(0, len(idx), BATCH):
            b = idx[i:i + BATCH]
            logits = model(Xt_t[b])
            loss = crit(logits, yt_t[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss))
        tl = float(np.mean(losses))
        model.eval()
        with torch.no_grad():
            vlogits = model(Xv_t)
            vprob = torch.sigmoid(vlogits)
            v_acc05 = float(((vprob > 0.5).float() == yv_t).float().mean())
            v_acc03 = float(((vprob > 0.3).float() == yv_t).float().mean())
        if v_acc03 > best_acc03:
            best_acc03 = v_acc03
            best_sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if epoch % 10 == 0 or epoch == EPOCHS:
            print(f"  epoch {epoch:3d} | t_loss={tl:.4f} v_acc(0.3)={v_acc03:.3f} best={best_acc03:.3f}")
    model.load_state_dict(best_sd)
    trained_models.append(model)

print(f"\nTraining complete. Ensemble of {len(trained_models)} models.")

# =============================================================================
# 7. Export weights to NumPy
# =============================================================================

weights = {"n_models": np.array([len(trained_models)], dtype=np.int32)}
for mi, model in enumerate(trained_models):
    model.eval()
    sd = model.state_dict()
    weights[f"m{mi}_0_w"] = sd["net.0.weight"].cpu().numpy().astype(np.float32)
    weights[f"m{mi}_0_b"] = sd["net.0.bias"].cpu().numpy().astype(np.float32)
    weights[f"m{mi}_2_w"] = sd["net.2.weight"].cpu().numpy().astype(np.float32)
    weights[f"m{mi}_2_b"] = sd["net.2.bias"].cpu().numpy().astype(np.float32)
    weights[f"m{mi}_4_w"] = sd["net.4.weight"].cpu().numpy().astype(np.float32)
    weights[f"m{mi}_4_b"] = sd["net.4.bias"].cpu().numpy().astype(np.float32)
for k, v in weights.items():
    print(f"  {k}: {v.shape}, {v.dtype}")

weights_path = WORK / "weights.npz"
np.savez(weights_path, **weights)
print(f"\nSaved {weights_path} ({weights_path.stat().st_size:,} bytes)")


def numpy_forward_one(x, W, mi):
    """Single-model inference in pure NumPy: ReLU(ReLU(x @ W1 + b1) @ W2 + b2) @ W3 + b3 -> sigmoid."""
    h = np.maximum(0, x @ W[f"m{mi}_0_w"].T + W[f"m{mi}_0_b"])
    h = np.maximum(0, h @ W[f"m{mi}_2_w"].T + W[f"m{mi}_2_b"])
    logit = h @ W[f"m{mi}_4_w"].T + W[f"m{mi}_4_b"]
    return 1.0 / (1.0 + np.exp(-logit))


# Parity check
x_test = Xv[:5]
p_torch_avg = np.mean([
    torch.sigmoid(m(torch.from_numpy(x_test).to(device))).detach().cpu().numpy()
    for m in trained_models
], axis=0)
p_numpy_avg = np.mean([
    numpy_forward_one(x_test, weights, i).squeeze()
    for i in range(len(trained_models))
], axis=0)
print(f"\nParity check (PyTorch ensemble vs numpy ensemble):")
print(f"  torch_avg: {p_torch_avg[:5]}")
print(f"  numpy_avg: {p_numpy_avg[:5]}")
print(f"  max diff: {np.abs(p_torch_avg - p_numpy_avg).max():.6e}")

# =============================================================================
# 8. Assemble main.py (hybrid wrapper)
# =============================================================================

# The v4 base source (obn_v4_exp004ish.py) is an external dependency.
# In the notebook it is loaded from a Kaggle Dataset, then the `agent` function
# is renamed to `_v4_agent_internal` and the hybrid ENSEMBLE validator + topk1
# wrapper is spliced in.

HYBRID_WRAPPER = '''
import os as _os_h
from pathlib import Path as _Path_h
import numpy as _np_h
import math as _math_h

_VAL_THRESHOLD = 0.30

def _find_weights():
    cands = [
        _Path_h("/kaggle_simulations/agent/weights.npz"),
        _Path_h.cwd() / "weights.npz",
        _Path_h("weights.npz"),
    ]
    try:
        cands.insert(0, _Path_h(__file__).resolve().parent / "weights.npz")
    except NameError:
        pass
    for p in cands:
        if p.exists():
            return p
    return None

_W_PATH = _find_weights()
_W = _np_h.load(_W_PATH) if _W_PATH is not None else None
_N_MODELS = int(_W["n_models"][0]) if (_W is not None and "n_models" in _W) else 0

def _validator_proba(x):
    if _W is None or _N_MODELS == 0:
        return None
    probs = []
    for i in range(_N_MODELS):
        h = _np_h.maximum(0, x @ _W[f"m{i}_0_w"].T + _W[f"m{i}_0_b"])
        h = _np_h.maximum(0, h @ _W[f"m{i}_2_w"].T + _W[f"m{i}_2_b"])
        logit = h @ _W[f"m{i}_4_w"].T + _W[f"m{i}_4_b"]
        probs.append(1.0 / (1.0 + _np_h.exp(-logit)))
    return _np_h.mean(probs, axis=0)

_BOARD_H = 100.0
_MAX_SPEED_H = 6.0

def _fleet_speed_h(ships):
    if ships <= 0:
        return 1.0
    return 1.0 + (_MAX_SPEED_H - 1.0) * (_math_h.log(max(ships, 1)) / _math_h.log(1000.0)) ** 1.5

def _find_target_ray_h(src_xy, ang, planets, ray_horizon=200.0, perp_margin=1.0):
    sx, sy = src_xy
    fx, fy = _math_h.cos(ang), _math_h.sin(ang)
    best_pid, best_perp = -1, 1e9
    for p in planets:
        pid, _, px, py, pr, _, _ = p
        pid = int(pid); px = float(px); py = float(py); pr = float(pr)
        dx = px - sx; dy = py - sy
        t = dx * fx + dy * fy
        if t <= 0 or t > ray_horizon:
            continue
        perp = abs(dx * fy - dy * fx)
        if perp <= pr + perp_margin and perp < best_perp:
            best_perp = perp
            best_pid = pid
    return best_pid

def _encode_shot_h(obs, src_id, target_id, ships_sent):
    pdict = {int(p[0]): p for p in obs["planets"]}
    if src_id not in pdict or target_id not in pdict:
        return None
    src = pdict[src_id]
    tgt = pdict[target_id]
    me = int(obs.get("player", 0))
    fleets = obs.get("fleets", [])
    planets = obs["planets"]
    my_t = sum(int(p[5]) for p in planets if int(p[1]) == me)
    en_t = sum(int(p[5]) for p in planets if int(p[1]) >= 0 and int(p[1]) != me)
    my_p = sum(1 for p in planets if int(p[1]) == me)
    en_p = sum(1 for p in planets if int(p[1]) >= 0 and int(p[1]) != me)
    sx, sy, sr, sships = float(src[2]), float(src[3]), float(src[4]), int(src[5])
    tx, ty, tr, tships = float(tgt[2]), float(tgt[3]), float(tgt[4]), int(tgt[5])
    sprod, tprod = float(src[6]), float(tgt[6])
    dx, dy = tx - sx, ty - sy
    dist = max(_math_h.hypot(dx, dy) - sr - tr, 0.0)
    speed = _fleet_speed_h(ships_sent)
    eta = dist / max(speed, 0.5)
    own_self = 1.0 if int(tgt[1]) == me else 0.0
    own_neutral = 1.0 if int(tgt[1]) < 0 else 0.0
    own_enemy = 1.0 if (int(tgt[1]) >= 0 and int(tgt[1]) != me) else 0.0
    sf = ships_sent / max(sships, 1)
    an = sum(1 for f in fleets if int(f[1]) == me)
    a_s = sum(int(f[6]) for f in fleets if int(f[1]) == me)
    en = sum(1 for f in fleets if int(f[1]) != me)
    e_s = sum(int(f[6]) for f in fleets if int(f[1]) != me)
    turn = int(obs.get("step", 0))
    return _np_h.array([
        sships / 100.0, sprod / 5.0, sr / 4.0,
        tships / 100.0, tprod / 5.0, tr / 4.0,
        own_self, own_neutral, own_enemy,
        ships_sent / 100.0, sf,
        dist / _BOARD_H, eta / 60.0, speed / _MAX_SPEED_H,
        an / 10.0, a_s / 100.0, en / 10.0, e_s / 100.0,
        turn / 500.0, my_t / 200.0, en_t / 200.0,
        (my_t - en_t) / 200.0,
        my_p / 20.0, en_p / 20.0,
    ], dtype=_np_h.float32)

def agent(obs, config=None):
    moves = _v4_agent_internal(obs, config)
    if not moves or _W is None:
        return moves
    side = int(obs.get("player", 0))
    planets = obs["planets"]
    src_xy = {int(p[0]): (float(p[2]), float(p[3])) for p in planets}
    owner_by_id = {int(p[0]): int(p[1]) for p in planets}
    feats, idxs = [], []
    for i, mv in enumerate(moves):
        try:
            sid, ang, ships = int(mv[0]), float(mv[1]), int(mv[2])
        except Exception:
            continue
        if sid not in src_xy:
            continue
        tid = _find_target_ray_h(src_xy[sid], ang, planets)
        if tid < 0 or tid == sid:
            continue
        if owner_by_id.get(tid, -2) == side:
            continue
        f = _encode_shot_h(obs, sid, tid, ships)
        if f is None:
            continue
        feats.append(f)
        idxs.append(i)
    if feats:
        x = _np_h.stack(feats)
        probs = _validator_proba(x).squeeze(-1)
        keep = [True] * len(moves)
        for j, p in zip(idxs, probs):
            if p < _VAL_THRESHOLD:
                keep[j] = False
        moves = [m for k, m in enumerate(moves) if keep[k]]
    if not moves:
        return []
    # topk1: keep only the largest-ship-count move
    best = max(moves, key=lambda m: int(m[2]))
    return [best]
'''

# To assemble the full submission:
#   v4_source = Path("path/to/obn_v4_exp004ish.py").read_text()
#   v4_renamed = re.sub(r"^def agent\(obs, config=None\):", "def _v4_agent_internal(obs, config=None):", v4_source, count=1, flags=re.MULTILINE)
#   main_py = v4_renamed + "\n\n" + HYBRID_WRAPPER

# =============================================================================
# 9. Build submission.tar.gz
# =============================================================================

# tar_path = WORK / "submission.tar.gz"
# with tarfile.open(tar_path, "w:gz") as tar:
#     tar.add(WORK / "main.py", arcname="main.py")
#     tar.add(WORK / "weights.npz", arcname="weights.npz")
# print(f"Submission ready: {tar_path} ({tar_path.stat().st_size:,} bytes)")
