"""G3.7 Tri-Class Gate Agent — g37_tri_candidate.

Tri-class gate: 49 features (33 board + 16 candidate), 3-class tri-class gate (primary)
Export: results/g37_gate_export/g37_tri_candidate

Agent decision flow:
  1. Route to primary expert via PolicyRouter
  2. Query primary expert → if actions, use them
  3. If primary empty → query both experts for candidate features
  4. Gate tri-class decision: respect_noop / keep_launch / use_marco
  5. respect_noop → return empty (respect deliberate noop)
  6. keep_launch → override with launch_safety
  7. use_marco → override with marco_dg_v3

Config: G3_CONFIG env var for router config.
Signature: agent(obs, config=None) → list[list[float|int]]
No torch dependency. Error-safe. Safe_agent compatible.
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

import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any

_ORBIT_WARS_ROOT = _os.environ.get("ORBIT_WARS_ROOT", str(_Path(__file__).resolve().parent.parent))
sys.path.insert(0, _ORBIT_WARS_ROOT)
sys.path.insert(0, f"{_ORBIT_WARS_ROOT}/src")

from src.g3.expert_pool import ExpertPool
from src.g3.candidate import classify_phase
from src.g3.router import PolicyRouter
from src.g3.g37_gate import G37Gate

_EXPORT_DIR = os.path.join(_ORBIT_WARS_ROOT, "results/g37_gate_export/g37_tri_candidate")


# --- Global state ---
_pool: ExpertPool | None = None
_router: PolicyRouter | None = None
_gate: G37Gate | None = None
_config: dict = {}
_config_name: str = "g37_tri_candidate"
_initialized: bool = False
_last_step: int = -1

# Telemetry
_telemetry: dict[str, Any] = {
    "current_expert_distribution": {},
    "switch_count": 0,
    "respect_noop_count": 0,
    "keep_launch_override_count": 0,
    "use_marco_override_count": 0,
    "gate_decision_history": [],
    "expert_empty_count": {},
    "fallback_count": 0,
    "total_calls": 0,
    "total_actions": 0,
}


def _load_config() -> tuple[dict, str]:
    config_path = os.environ.get("G3_CONFIG", "") or os.environ.get("G3_ROUTER_CONFIG", "")
    if config_path:
        path = Path(config_path)
        if path.exists():
            import yaml
            with open(path) as f:
                cfg = yaml.safe_load(f) or {}
            return cfg, path.stem
    default_path = Path(_ORBIT_WARS_ROOT) / "configs" / "g3_router_default.yaml"
    if default_path.exists():
        import yaml
        with open(default_path) as f:
            cfg = yaml.safe_load(f) or {}
        return cfg, "g3_router_default"
    return {}, "unknown"


def _ensure_init() -> None:
    global _pool, _router, _gate, _config, _config_name, _initialized
    if _initialized:
        return
    _config, _config_name = _load_config()
    _pool = ExpertPool()
    _router = PolicyRouter(_config)
    _gate = G37Gate(export_dir=_EXPORT_DIR)
    _initialized = True


def _reset_episode() -> None:
    global _last_step
    _ensure_init()
    _pool.reset()
    _router.reset()
    _reset_telemetry()
    _last_step = -1


def _reset_telemetry() -> None:
    global _telemetry
    _telemetry = {
        "current_expert_distribution": {},
        "switch_count": 0,
        "respect_noop_count": 0,
        "keep_launch_override_count": 0,
        "use_marco_override_count": 0,
        "gate_decision_history": [],
        "expert_empty_count": {},
        "fallback_count": 0,
        "total_calls": 0,
        "total_actions": 0,
    }


# --- Main agent entry point ---

def agent(obs, config=None):
    global _last_step, _telemetry

    _ensure_init()

    if isinstance(obs, dict):
        step = int(obs.get("step", 0))
        player_id = int(obs.get("player", 0))
    else:
        step = int(getattr(obs, "step", 0))
        player_id = int(getattr(obs, "player", 0))

    if step == 0 or step <= _last_step:
        _reset_episode()

    _last_step = step
    _telemetry["total_calls"] += 1

    try:
        return _agent_impl(obs, step, player_id)
    except Exception:
        _telemetry["fallback_count"] += 1
        try:
            results = _pool.query_subset(["heuristic"], obs)
            heuristic_actions = results.get("heuristic", [])
            if heuristic_actions:
                return _normalize_actions(heuristic_actions)
        except Exception:
            pass
        traceback.print_exc(file=sys.stderr)
        return []


def _agent_impl(obs, step: int, player_id: int) -> list[list]:
    global _telemetry

    phase = classify_phase(step)

    # Step 1: Route to primary expert
    primary_expert = _router.route(obs, step)

    # Step 2: Query primary expert
    expert_results = _pool.query_subset([primary_expert], obs)
    primary_actions = expert_results.get(primary_expert, [])

    # Step 3: If primary has actions, use them
    if primary_actions and len(primary_actions) > 0:
        normalized = _normalize_actions(primary_actions)
        if normalized:
            _telemetry["total_actions"] += len(normalized)
            _track_expert_used(primary_expert)
            return normalized

    # Step 4: Primary expert no-op — query BOTH experts for candidate features
    both_results = _pool.query_subset(["launch_safety", "marco_dg_v3"], obs)
    launch_actions = both_results.get("launch_safety", [])
    marco_actions = both_results.get("marco_dg_v3", [])

    # Step 5: Extract tri-class gate features (board + candidate)
    feats = _gate.extract_features(obs, step, total_steps=500,
                                    launch_actions=launch_actions,
                                    marco_actions=marco_actions)
    decision = _gate.decide(feats)
    _telemetry["gate_decision_history"].append(decision)

    # Step 6: Act on tri-class decision
    if decision == "respect_noop":
        _telemetry["respect_noop_count"] += 1
        _track_expert_empty(primary_expert)
        return []

    # Step 7/8: Override with the chosen expert
    if decision == "keep_launch":
        override_expert = "launch_safety"
        _telemetry["keep_launch_override_count"] += 1
    else:  # use_marco
        override_expert = "marco_dg_v3"
        _telemetry["use_marco_override_count"] += 1

    override_actions = both_results.get(override_expert, [])
    if override_actions:
        _telemetry["total_actions"] += len(override_actions)
        _track_expert_used(override_expert)
        return _normalize_actions(override_actions)

    # Override expert also empty — try heuristic as last resort
    heuristic_results = _pool.query_subset(["heuristic"], obs)
    heuristic_actions = heuristic_results.get("heuristic", [])
    if heuristic_actions:
        _telemetry["total_actions"] += len(heuristic_actions)
        _track_expert_used("heuristic")
        return _normalize_actions(heuristic_actions)

    _telemetry["respect_noop_count"] += 1
    return []


# --- Helpers ---

def _normalize_actions(raw: list) -> list[list]:
    out: list[list] = []
    for move in raw:
        if isinstance(move, (list, tuple)) and len(move) >= 3:
            out.append([int(move[0]), float(move[1]), int(move[2])])
        elif isinstance(move, dict):
            out.append([int(move.get("src", move.get("source", 0))),
                        float(move.get("angle", 0)),
                        int(move.get("ships", move.get("ship_count", 0)))])
    return out


def _track_expert_used(name: str) -> None:
    dist = _telemetry["current_expert_distribution"]
    dist[name] = dist.get(name, 0) + 1


def _track_expert_empty(name: str) -> None:
    empty = _telemetry["expert_empty_count"]
    empty[name] = empty.get(name, 0) + 1


# --- Telemetry ---

def get_router_summary() -> dict:
    _ensure_init()

    router_summary = _router.get_summary() if _router else {}

    total_calls = max(_telemetry.get("total_calls", 0), 1)
    decisions = _telemetry.get("gate_decision_history", [])

    return {
        "config_name": _config_name,
        "variant": "g37_tri_candidate",
        "export_dir": "results/g37_gate_export/g37_tri_candidate",
        "router": router_summary,
        "fallback_count": _telemetry.get("fallback_count", 0),
        "fallback_rate": _telemetry.get("fallback_count", 0) / total_calls,
        "respect_noop_count": _telemetry.get("respect_noop_count", 0),
        "respect_noop_rate": _telemetry.get("respect_noop_count", 0) / total_calls,
        "keep_launch_override_count": _telemetry.get("keep_launch_override_count", 0),
        "use_marco_override_count": _telemetry.get("use_marco_override_count", 0),
        "gate_decision_distribution": {d: decisions.count(d) for d in set(decisions)},
        "expert_empty_count": _telemetry.get("expert_empty_count", {}),
        "expert_distribution": router_summary.get("expert_distribution", {}),
        "switch_count": router_summary.get("switch_count", 0),
        "total_calls": total_calls,
        "total_actions": _telemetry.get("total_actions", 0),
    }
