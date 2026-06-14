"""
Orbit Wars — Selector v2 Agent

Calls multiple expert agents, validates their actions through safe wrapper + shot validator,
then selects the best actions based on game phase and validator scores.

Improvements over selector_v1:
- 6 experts (up from 3): robust, heuristic, ow_proto, lb1224, v25, tactical_fleet
- shot_validator_v0 scoring on every candidate action
- Phase-aware selection (early/mid/late)
- Fallback chain: best scored → heuristic → robust → empty
- Detailed statistics tracking

Output: list of [source_planet_id, angle, ships] moves.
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

import math
import sys
from pathlib import Path

_ORBIT_WARS_ROOT = _os.environ.get("ORBIT_WARS_ROOT", str(_Path(__file__).resolve().parent.parent))
sys.path.insert(0, _ORBIT_WARS_ROOT)
sys.path.insert(0, f"{_ORBIT_WARS_ROOT}/src")
sys.path.insert(0, f"{_ORBIT_WARS_ROOT}/agents")

from src.league.safe_agent import wrap_agent
from src.selector.shot_validator import validate_candidate_action

# Lazy-loaded experts
_robust = None
_heuristic = None
_ow_proto = None
_lb1224 = None
_v25 = None
_tactical_fleet = None
_expert_names = []

# Statistics
_stats = {
    "total_calls": 0,
    "expert_choice_distribution": {},
    "validator_reject_count": 0,
    "fallback_count": 0,
    "invalid_count": 0,
}


def _load_experts():
    global _robust, _heuristic, _ow_proto, _lb1224, _v25, _tactical_fleet, _expert_names
    if _robust is not None:
        return

    _robust = None
    _heuristic = None
    _ow_proto = None
    _lb1224 = None
    _v25 = None
    _tactical_fleet = None
    _expert_names = []

    # Always available
    try:
        from agents.zoo.robust_agent import agent as fn
        _robust = wrap_agent(fn, "robust")
        _expert_names.append("robust")
    except Exception:
        pass

    try:
        from agents.zoo.heuristic_agent import agent as fn
        _heuristic = wrap_agent(fn, "heuristic")
        _expert_names.append("heuristic")
    except Exception:
        pass

    try:
        from agents.zoo.ow_proto_agent import agent as fn
        _ow_proto = wrap_agent(fn, "ow_proto")
        _expert_names.append("ow_proto")
    except Exception:
        pass

    # Optional new experts
    try:
        from agents.zoo.lb1224_agent import agent as fn
        _lb1224 = wrap_agent(fn, "lb1224")
        _expert_names.append("lb1224")
    except Exception:
        pass

    try:
        from agents.zoo.v25_agent import agent as fn
        _v25 = wrap_agent(fn, "v25")
        _expert_names.append("v25")
    except Exception:
        pass

    try:
        from agents.zoo.tactical_fleet_agent import agent as fn
        _tactical_fleet = wrap_agent(fn, "tactical_fleet")
        _expert_names.append("tactical_fleet")
    except Exception:
        pass


def _game_phase(obs) -> str:
    if isinstance(obs, dict):
        planets = obs.get("planets", [])
    else:
        planets = getattr(obs, "planets", [])
    n_total = len(planets)
    if n_total == 0:
        return "early"
    neutral = sum(
        1 for p in planets
        if (p[1] if isinstance(p, (list, tuple)) else getattr(p, "owner", -1)) == -1
    )
    neutral_ratio = neutral / n_total
    if neutral_ratio > 0.5:
        return "early"
    elif neutral_ratio > 0.15:
        return "mid"
    else:
        return "late"


def _get_experts():
    return [
        (name, obj) for name, obj in [
            ("robust", _robust),
            ("heuristic", _heuristic),
            ("ow_proto", _ow_proto),
            ("lb1224", _lb1224),
            ("v25", _v25),
            ("tactical_fleet", _tactical_fleet),
        ] if obj is not None
    ]


def _score_actions(obs, moves, expert_name, config=None):
    """Score each move from an expert through the shot validator."""
    scored = []
    for move in moves:
        result = validate_candidate_action(obs, move, config)
        scored.append({
            "move": move,
            "score": result["score"],
            "valid": result["valid"],
            "expert": expert_name,
            "reasons": result.get("reasons", []),
        })
    return scored


def _select_actions(scored_actions, phase, config=None):
    """
    Select actions from scored candidate pool.

    Strategy:
    - Early game: prefer expansion specialists (heuristic, v25)
    - Mid game: balanced, allow all experts
    - Late game: prefer combat specialists (robust, lb1224, tactical_fleet)
    - Within each phase, prefer high-scored actions
    - Deduplicate: one action per source planet
    """
    if not scored_actions:
        return [], {}

    # Expert weights by phase
    early_weights = {"heuristic": 1.5, "v25": 1.3, "ow_proto": 1.1, "robust": 1.0, "lb1224": 0.9, "tactical_fleet": 0.9}
    mid_weights = {"lb1224": 1.3, "robust": 1.2, "v25": 1.1, "tactical_fleet": 1.0, "heuristic": 0.9, "ow_proto": 0.9}
    late_weights = {"lb1224": 1.5, "robust": 1.4, "tactical_fleet": 1.2, "v25": 1.0, "heuristic": 0.7, "ow_proto": 0.7}

    weights = {"early": early_weights, "mid": mid_weights, "late": late_weights}.get(phase, mid_weights)

    # Apply phase weight + validator score
    for sa in scored_actions:
        w = weights.get(sa["expert"], 1.0)
        sa["combined"] = sa["score"] * w

    # Sort by combined score descending
    scored_actions.sort(key=lambda sa: sa["combined"], reverse=True)

    # Select actions, one per source
    used_sources = set()
    selected = []
    choice_dist = {}

    for sa in scored_actions:
        src_id = int(sa["move"][0])
        if src_id in used_sources:
            continue
        if sa["combined"] < 0.05:
            continue
        selected.append(sa["move"])
        used_sources.add(src_id)
        choice_dist[sa["expert"]] = choice_dist.get(sa["expert"], 0) + 1

    # Safeguard: if too few actions, fallback to robust then heuristic raw output
    my_planets = 0
    _planets = obs.get("planets", []) if isinstance(obs, dict) else getattr(obs, "planets", [])
    _player = obs.get("player", 0) if isinstance(obs, dict) else getattr(obs, "player", 0)
    for p in _planets:
        o = p[1] if isinstance(p, (list, tuple)) else getattr(p, "owner", -1)
        if o == _player:
            my_planets += 1
    min_actions = max(1, (my_planets + 2) // 3)

    if len(selected) < min_actions:
        _stats["fallback_count"] += 1
        for fb_name in ["robust", "heuristic"]:
            for ename, efn in _get_experts():
                if ename == fb_name:
                    try:
                        fb_moves = efn(obs, config)
                        if fb_moves:
                            _stats["expert_choice_distribution"]["fallback_" + fb_name] = (
                                _stats["expert_choice_distribution"].get("fallback_" + fb_name, 0) + len(fb_moves))
                            return fb_moves, choice_dist
                    except Exception:
                        pass
        if not selected:
            _stats["invalid_count"] += 1

    return selected, choice_dist


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def agent(obs, config=None):
    global _stats
    _load_experts()
    _stats["total_calls"] += 1

    phase = _game_phase(obs)
    experts = _get_experts()
    all_scored = []

    # 1. Call each expert and score their actions
    for name, expert_fn in experts:
        try:
            moves = expert_fn(obs, config)
            if moves:
                scored = _score_actions(obs, moves, name, config)
                invalid = sum(1 for s in scored if not s["valid"])
                _stats["validator_reject_count"] += invalid
                all_scored.extend(scored)
        except Exception:
            pass

    # 2. Select best actions
    selected, choice_dist = _select_actions(all_scored, phase, config)

    # Update choice distribution
    for k, v in choice_dist.items():
        _stats["expert_choice_distribution"][k] = _stats["expert_choice_distribution"].get(k, 0) + v

    # 3. Fallback if nothing selected
    if not selected:
        _stats["fallback_count"] += 1
        if _heuristic is not None:
            try:
                moves = _heuristic(obs, config)
                if moves:
                    _stats["expert_choice_distribution"]["fallback_heuristic"] = (
                        _stats["expert_choice_distribution"].get("fallback_heuristic", 0) + len(moves)
                    )
                    return moves
            except Exception:
                pass
        if _robust is not None:
            try:
                moves = _robust(obs, config)
                if moves:
                    _stats["expert_choice_distribution"]["fallback_robust"] = (
                        _stats["expert_choice_distribution"].get("fallback_robust", 0) + len(moves)
                    )
                    return moves
            except Exception:
                pass
        _stats["invalid_count"] += 1
        return []

    return selected


def get_stats():
    """Return accumulated statistics."""
    return dict(_stats)


def reset_stats():
    """Reset all statistics."""
    for k in _stats:
        if isinstance(_stats[k], dict):
            _stats[k] = {}
        else:
            _stats[k] = 0
