"""G3.6 Learned Override Gate Agent — MLP-based override decisions.

Replaces rule-based OverrideEngine with a learned board-only MLP gate.
When the primary expert returns empty, the gate decides whether to
override with the non-phase-default expert.

Config: G36_THRESHOLD env var sets override threshold (default 0.50).
  G36_THRESHOLD=0.35 → aggressive override
  G36_THRESHOLD=0.65 → conservative override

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
from src.g3.candidate import classify_phase, extract_planet_info
from src.g3.router import PolicyRouter
from src.g3.g36_gate import G36Gate


# --- Global state ---
_pool: ExpertPool | None = None
_router: PolicyRouter | None = None
_gate: G36Gate | None = None
_config: dict = {}
_config_name: str = "g36_default"
_threshold: float = 0.50
_initialized: bool = False
_last_step: int = -1

# Telemetry
_telemetry: dict[str, Any] = {
    "current_expert_distribution": {},
    "switch_count": 0,
    "no_op_respected_count": 0,
    "gate_override_count": 0,
    "gate_no_override_count": 0,
    "gate_prob_history": [],
    "expert_empty_count": {},
    "fallback_count": 0,
    "invalid_after_safe": 0,
    "total_calls": 0,
    "total_actions": 0,
}


def _load_config() -> tuple[dict, str, float]:
    config_path = os.environ.get("G3_CONFIG", "") or os.environ.get("G3_ROUTER_CONFIG", "")
    threshold = float(os.environ.get("G36_THRESHOLD", "0.50"))

    if config_path:
        path = Path(config_path)
        if path.exists():
            import yaml
            with open(path) as f:
                cfg = yaml.safe_load(f) or {}
            return cfg, path.stem, threshold

    default_path = Path(_ORBIT_WARS_ROOT) / "configs" / "g3_router_default.yaml"
    if default_path.exists():
        import yaml
        with open(default_path) as f:
            cfg = yaml.safe_load(f) or {}
        return cfg, "g3_router_default", threshold

    return {}, "unknown", threshold


def _ensure_init() -> None:
    global _pool, _router, _gate, _config, _config_name, _threshold, _initialized
    threshold = float(os.environ.get("G36_THRESHOLD", "0.50"))

    # Re-init if threshold changed (supports multiple G3.6 variants in one process)
    if _initialized and threshold != _threshold:
        _initialized = False

    if _initialized:
        return
    _config, _config_name, _threshold = _load_config()
    _pool = ExpertPool()
    _router = PolicyRouter(_config)
    _gate = G36Gate(threshold=_threshold)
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
        "no_op_respected_count": 0,
        "gate_override_count": 0,
        "gate_no_override_count": 0,
        "gate_prob_history": [],
        "expert_empty_count": {},
        "fallback_count": 0,
        "invalid_after_safe": 0,
        "total_calls": 0,
        "total_actions": 0,
    }


# --- Main agent entry point ---

def agent(obs, config=None):
    """G3.6 Learned Override Gate Agent.

    Routes to primary expert. If primary returns empty, uses MLP gate
    to decide whether to override with the non-phase-default expert.
    """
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

    # Step 4: Primary expert no-op — consult learned gate
    feats = _gate.extract_features(obs, step)
    gate_prob = _gate.predict_proba(feats)
    _telemetry["gate_prob_history"].append(float(gate_prob))

    if gate_prob >= _threshold:
        # Gate says: override — query the non-phase-default expert
        _telemetry["gate_override_count"] += 1
        override_expert = _get_non_default_expert(phase, primary_expert)
        if override_expert and override_expert != primary_expert:
            override_results = _pool.query_subset([override_expert], obs)
            override_actions = override_results.get(override_expert, [])
            if override_actions:
                _telemetry["total_actions"] += len(override_actions)
                _track_expert_used(override_expert)
                return _normalize_actions(override_actions)

        # If override expert also empty, try heuristic
        if override_expert != "heuristic":
            heuristic_results = _pool.query_subset(["heuristic"], obs)
            heuristic_actions = heuristic_results.get("heuristic", [])
            if heuristic_actions:
                _telemetry["total_actions"] += len(heuristic_actions)
                _track_expert_used("heuristic")
                return _normalize_actions(heuristic_actions)
    else:
        _telemetry["gate_no_override_count"] += 1

    # Step 5: No override — respect the no-op
    _telemetry["no_op_respected_count"] += 1
    _track_expert_empty(primary_expert)
    return []


# --- Helpers ---

def _get_non_default_expert(phase: str, primary_expert: str) -> str:
    """Get the non-phase-default expert to use when overriding.

    Phase defaults: early → launch_safety, mid/late → marco_dg_v3
    """
    default_experts = {"early": "launch_safety", "mid": "marco_dg_v3", "late": "marco_dg_v3"}
    default = default_experts.get(phase, "marco_dg_v3")

    # If primary is already the non-default, try heuristic
    if primary_expert != default:
        candidates = ["launch_safety", "marco_dg_v3", "lb1224", "heuristic"]
        for c in candidates:
            if c != primary_expert:
                return c
        return "heuristic"

    # Primary IS the default — override with the other expert
    if default == "launch_safety":
        return "marco_dg_v3"
    return "launch_safety"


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
    gate_probs = _telemetry.get("gate_prob_history", [])
    avg_prob = sum(gate_probs) / max(len(gate_probs), 1)

    return {
        "config_name": _config_name,
        "threshold": _threshold,
        "router": router_summary,
        "fallback_count": _telemetry.get("fallback_count", 0),
        "fallback_rate": _telemetry.get("fallback_count", 0) / total_calls,
        "no_op_respected_count": _telemetry.get("no_op_respected_count", 0),
        "no_op_respected_rate": _telemetry.get("no_op_respected_count", 0) / total_calls,
        "gate_override_count": _telemetry.get("gate_override_count", 0),
        "gate_override_rate": _telemetry.get("gate_override_count", 0) / total_calls,
        "gate_no_override_count": _telemetry.get("gate_no_override_count", 0),
        "gate_avg_prob": avg_prob,
        "expert_empty_count": _telemetry.get("expert_empty_count", {}),
        "expert_distribution": router_summary.get("expert_distribution", {}),
        "switch_count": router_summary.get("switch_count", 0),
        "total_calls": total_calls,
        "total_actions": _telemetry.get("total_actions", 0),
    }
