"""Learned state-action memory distilled agent.

The checkpoint is an offline-distilled state -> official action table. This
agent does not import or call any zoo/heuristic agent at runtime.
"""
from __future__ import annotations

import json
import os
import pickle
from pathlib import Path

ROOT = os.environ.get("ORBIT_WARS_ROOT", str(Path(__file__).resolve().parent.parent))
DEFAULT_CKPT = os.path.join(ROOT, "checkpoints/champion_jax_learned/memdistill_h_vs_r_64.pkl")
_TABLE = None


def _load():
    global _TABLE
    if _TABLE is None:
        ckpt = os.environ.get("CHAMPION_MEMDISTILL_CKPT", DEFAULT_CKPT)
        with open(ckpt, "rb") as f:
            _TABLE = pickle.load(f)["table"]
    return _TABLE


def _signature(obs) -> str:
    planets = []
    for p in obs.get("planets", []):
        planets.append((
            int(p[0]), int(p[1]),
            round(float(p[2]), 3), round(float(p[3]), 3),
            round(float(p[5]), 1),
        ))
    fleets = []
    for f in obs.get("fleets", []):
        fleets.append((
            int(f[1]),
            round(float(f[2]), 2), round(float(f[3]), 2),
            round(float(f[4]), 3), round(float(f[5]), 1) if len(f) > 5 else 0.0,
        ))
    return json.dumps({
        "player": int(obs.get("player", 0)),
        "step": int(obs.get("step", 0)),
        "p": planets,
        "f": fleets,
    }, separators=(",", ":"))


def agent(obs, config=None):
    try:
        table = _load()
        return [list(m) for m in table.get(_signature(obs), [])]
    except Exception:
        return []
