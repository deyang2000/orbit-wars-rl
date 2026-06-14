"""
Deterministic selector agent.
Early game → heuristic, mid/late game → robust.
ow_proto_safe used only when non-empty legal actions and offensive opportunity exists.
"""

from __future__ import annotations
import os as _os
from pathlib import Path as _Path
_ORBIT_WARS_ROOT = _os.environ.get("ORBIT_WARS_ROOT", "")
if not _ORBIT_WARS_ROOT:
    _p = _Path(__file__).resolve().parent
    for _ in range(10):
        if (_p / "CLAUDE.md").exists():
            _ORBIT_WARS_ROOT = str(_p)
            break
        _p = _p.parent
    if not _ORBIT_WARS_ROOT:
        _ORBIT_WARS_ROOT = _os.getcwd()

import sys
from pathlib import Path

_ORBIT_WARS_ROOT = _os.environ.get("ORBIT_WARS_ROOT", str(_Path(__file__).resolve().parent.parent))
sys.path.insert(0, _ORBIT_WARS_ROOT)
sys.path.insert(0, f"{_ORBIT_WARS_ROOT}/src")
sys.path.insert(0, f"{_ORBIT_WARS_ROOT}/agents")

from src.league.safe_agent import wrap_agent

_heuristic = None
_robust = None
_ow_proto = None
_stats = {"heuristic_calls": 0, "robust_calls": 0, "ow_proto_calls": 0, "fallback": 0}


def _load_agents():
    global _heuristic, _robust, _ow_proto
    if _heuristic is None:
        from agents.zoo.heuristic_agent import agent as fn
        _heuristic = wrap_agent(fn, "heuristic")
    if _robust is None:
        from agents.zoo.robust_agent import agent as fn
        _robust = wrap_agent(fn, "robust")
    if _ow_proto is None:
        from agents.zoo.ow_proto_agent import agent as fn
        _ow_proto = wrap_agent(fn, "ow_proto")


def _game_phase(obs) -> str:
    """Determine game phase from observation."""
    if isinstance(obs, dict):
        planets = obs.get("planets", [])
        step = obs.get("step", 0)
    else:
        planets = getattr(obs, "planets", [])
        step = getattr(obs, "step", 0)

    n_total = len(planets)
    if n_total == 0:
        return "early"

    neutral = sum(1 for p in planets if (p[1] if isinstance(p, (list, tuple)) else getattr(p, "owner", -1)) == -1)
    neutral_ratio = neutral / n_total if n_total > 0 else 1.0

    if neutral_ratio > 0.5:
        return "early"
    elif neutral_ratio > 0.15:
        return "mid"
    else:
        return "late"


def agent(obs, config=None):
    global _stats
    _load_agents()

    phase = _game_phase(obs)

    if phase == "early":
        _stats["heuristic_calls"] += 1
        try:
            return _heuristic(obs, config)
        except Exception:
            _stats["fallback"] += 1
            return []

    # mid or late: try robust first
    _stats["robust_calls"] += 1
    try:
        moves = _robust(obs, config)
        if moves:
            return moves
    except Exception:
        pass

    # Fallback: try ow_proto
    _stats["ow_proto_calls"] += 1
    try:
        moves = _ow_proto(obs, config)
        if moves:
            return moves
    except Exception:
        pass

    _stats["fallback"] += 1
    return []
