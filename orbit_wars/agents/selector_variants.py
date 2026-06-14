"""
Selector variant agents for ablation study.

Variants:
  selector_full          — current selector: early→heuristic, mid/late→robust→ow_proto
  selector_no_ow_proto   — early→heuristic, mid/late→robust only (no ow_proto fallback)
  selector_no_heuristic  — always robust→ow_proto (no heuristic in early game)
  selector_no_robust     — early→heuristic, mid/late→ow_proto (no robust)
  selector_robust_only   — always robust
  selector_heuristic_only — always heuristic
  selector_robust_heuristic_only — early→heuristic, mid/late→robust (no ow_proto)

Each variant exposes an `agent(obs, config)` function compatible with the league runner.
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
    if isinstance(obs, dict):
        planets = obs.get("planets", [])
    else:
        planets = getattr(obs, "planets", [])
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


# ---------------------------------------------------------------------------
# Variant: selector_full (current selector)
# ---------------------------------------------------------------------------

def selector_full(obs, config=None):
    """Early→heuristic, mid/late→robust→ow_proto."""
    _load_agents()
    phase = _game_phase(obs)
    if phase == "early":
        try:
            return _heuristic(obs, config)
        except Exception:
            return []
    try:
        moves = _robust(obs, config)
        if moves:
            return moves
    except Exception:
        pass
    try:
        moves = _ow_proto(obs, config)
        if moves:
            return moves
    except Exception:
        pass
    return []


# ---------------------------------------------------------------------------
# Variant: selector_no_ow_proto
# ---------------------------------------------------------------------------

def selector_no_ow_proto(obs, config=None):
    """Early→heuristic, mid/late→robust only."""
    _load_agents()
    phase = _game_phase(obs)
    if phase == "early":
        try:
            return _heuristic(obs, config)
        except Exception:
            return []
    try:
        return _robust(obs, config) or []
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Variant: selector_no_heuristic
# ---------------------------------------------------------------------------

def selector_no_heuristic(obs, config=None):
    """Always robust→ow_proto (skip heuristic)."""
    _load_agents()
    try:
        moves = _robust(obs, config)
        if moves:
            return moves
    except Exception:
        pass
    try:
        moves = _ow_proto(obs, config)
        if moves:
            return moves
    except Exception:
        pass
    return []


# ---------------------------------------------------------------------------
# Variant: selector_no_robust
# ---------------------------------------------------------------------------

def selector_no_robust(obs, config=None):
    """Early→heuristic, mid/late→ow_proto (skip robust)."""
    _load_agents()
    phase = _game_phase(obs)
    if phase == "early":
        try:
            return _heuristic(obs, config)
        except Exception:
            return []
    try:
        moves = _ow_proto(obs, config)
        if moves:
            return moves
    except Exception:
        pass
    return []


# ---------------------------------------------------------------------------
# Variant: selector_robust_only
# ---------------------------------------------------------------------------

def selector_robust_only(obs, config=None):
    """Always robust."""
    _load_agents()
    try:
        return _robust(obs, config) or []
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Variant: selector_heuristic_only
# ---------------------------------------------------------------------------

def selector_heuristic_only(obs, config=None):
    """Always heuristic."""
    _load_agents()
    try:
        return _heuristic(obs, config) or []
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Variant: selector_robust_heuristic_only
# ---------------------------------------------------------------------------

def selector_robust_heuristic_only(obs, config=None):
    """Early→heuristic, mid/late→robust (no ow_proto)."""
    _load_agents()
    phase = _game_phase(obs)
    if phase == "early":
        try:
            return _heuristic(obs, config)
        except Exception:
            return []
    try:
        return _robust(obs, config) or []
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Registry for league runner
# ---------------------------------------------------------------------------

VARIANTS = {
    "selector_full": selector_full,
    "selector_no_ow_proto": selector_no_ow_proto,
    "selector_no_heuristic": selector_no_heuristic,
    "selector_no_robust": selector_no_robust,
    "selector_robust_only": selector_robust_only,
    "selector_heuristic_only": selector_heuristic_only,
    "selector_robust_heuristic_only": selector_robust_heuristic_only,
}
