"""Phase 58H planner-level subplan ranker agent."""
from __future__ import annotations

import os
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = os.environ.get("ORBIT_WARS_ROOT", str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, ROOT)
sys.path.insert(0, f"{ROOT}/src")

from src.jax_rl.planner_candidates import INTENTS, generate_subplans

DEFAULT_CKPT = os.path.join(ROOT, "checkpoints/phase58h_subplan_ranker/subplan_ranker_best.pkl")
AMOUNT_RULES = ("noop", "ratio", "target_need_split", "timed_snipe", "defense_split", "same_source_split")
VALUE_DIM = 44
RISK_DIM = 4
ID_DIM = 64
_PARAMS = None


def _load():
    global _PARAMS
    if _PARAMS is not None:
        return _PARAMS
    ckpt = os.environ.get("PHASE58H_SUBPLAN_CKPT", DEFAULT_CKPT)
    with open(ckpt, "rb") as f:
        raw = pickle.load(f)
    _PARAMS = {k: np.asarray(v) for k, v in raw.items() if k != "meta"}
    return _PARAMS


def _score(params, x):
    h = np.maximum(0.0, x @ params["w0"] + params["b0"])
    h = np.maximum(0.0, h @ params["w1"] + params["b1"])
    return (h @ params["score_w"] + params["score_b"]).reshape(-1)


def _subplan_feature(c):
    intent = [float(c.intent == x) for x in INTENTS]
    rule = [float(c.amount_rule == x) for x in AMOUNT_RULES]
    value = list(c.value_features) if c.value_features else [0.0] * VALUE_DIM
    risk = list(c.risk_features) if c.risk_features else [0.0] * RISK_DIM
    misc = [
        len(c.source_ids) / 8.0,
        len(c.expanded_actions) / 8.0,
        (float(c.target_id) / 100.0) if c.target_id is not None else -1.0,
        c.amount_ratio,
        c.estimated_arrival / 100.0,
        (min(c.source_ids) / 100.0) if c.source_ids else -1.0,
        (sum(c.source_ids) / max(1, len(c.source_ids)) / 100.0) if c.source_ids else -1.0,
        (max(c.source_ids) / 100.0) if c.source_ids else -1.0,
    ]
    source_mask = [0.0] * ID_DIM
    for sid in c.source_ids:
        if 0 <= int(sid) < ID_DIM:
            source_mask[int(sid)] += 1.0 / max(1, len(c.source_ids))
    target_mask = [0.0] * ID_DIM
    if c.target_id is not None and 0 <= int(c.target_id) < ID_DIM:
        target_mask[int(c.target_id)] = 1.0
    return np.asarray(intent + rule + value + risk + misc + source_mask + target_mask, dtype=np.float32)


def _obs_to_row(obs, config=None):
    episode_steps = int(getattr(config, "episodeSteps", 500) if config is not None else 500)
    return {
        "player": int(obs.get("player", 0)),
        "step": int(obs.get("step", 0)),
        "episode_steps": episode_steps,
        "planets": [list(p) for p in obs.get("planets", [])],
        "fleets": [list(f) for f in obs.get("fleets", obs.get("expeditions", []))],
    }


def agent(obs, config=None):
    try:
        params = _load()
        row = _obs_to_row(obs, config)
        cands = generate_subplans(row)
        cands = [c for c in cands if c.expanded_actions]
        if not cands:
            return []
        feats = np.stack([_subplan_feature(c) for c in cands], axis=0)
        scores = _score(params, feats)
        order = np.argsort(scores)[::-1]
        max_subplans = int(os.environ.get("PHASE58H_MAX_SUBPLANS", "4"))
        max_actions = int(os.environ.get("PHASE58H_MAX_ACTIONS", "8"))
        used_ships = {}
        out = []
        planet_ships = {int(p[0]): float(p[5]) for p in row["planets"]}
        for idx in order:
            if len(out) >= max_actions or max_subplans <= 0:
                break
            cand = cands[int(idx)]
            staged = []
            ok = True
            for sid, angle, ships in cand.expanded_actions:
                sid = int(sid)
                ships = int(max(1, round(float(ships))))
                remain = planet_ships.get(sid, 0.0) - used_ships.get(sid, 0.0)
                if remain < 1:
                    ok = False
                    break
                ships = min(ships, int(remain))
                staged.append([sid, float(angle), int(ships)])
            if not ok or not staged:
                continue
            for sid, _, ships in staged:
                used_ships[sid] = used_ships.get(sid, 0.0) + ships
            out.extend(staged)
            max_subplans -= 1
        return out[:max_actions]
    except Exception:
        return []
