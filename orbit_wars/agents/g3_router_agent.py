"""G3.1 Policy-Level Expert Router — selects one primary expert per window.

Unlike G3, which fuses individual actions from multiple experts, G3.1:
- Routes to ONE primary expert per time window.
- Executes the primary expert's full policy (no scoring/top-k/clipping).
- Respects deliberate no-ops — doesn't fill them with weaker experts.
- Only overrides on three high-confidence conditions.

Signature: agent(obs, config=None) → list[list[float|int]]
No torch dependency. All exceptions caught. Safe_agent compatible.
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
from src.g3.override import OverrideEngine


# --- Global state (reset per episode via step=0) ---
_pool: ExpertPool | None = None
_router: PolicyRouter | None = None
_override: OverrideEngine | None = None
_config: dict = {}
_config_name: str = "unknown"
_initialized: bool = False
_last_step: int = -1

# Router-specific telemetry
_telemetry: dict[str, Any] = {
    "current_expert_distribution": {},
    "switch_count": 0,
    "no_op_respected_count": 0,
    "override_count": 0,
    "override_type_distribution": {},
    "expert_empty_count": {},
    "fallback_count": 0,
    "invalid_after_safe": 0,
    "total_calls": 0,
    "total_actions": 0,
}


def _load_config() -> tuple[dict, str]:
    # G3_CONFIG takes precedence; G3_ROUTER_CONFIG as fallback for backward compat
    config_path = os.environ.get("G3_CONFIG", "") or os.environ.get("G3_ROUTER_CONFIG", "")
    if config_path:
        path = Path(config_path)
        if path.exists():
            import yaml
            with open(path) as f:
                cfg = yaml.safe_load(f) or {}
            return cfg, path.stem
    # Default: use g3_router_default.yaml if it exists
    default_path = Path(_ORBIT_WARS_ROOT) / "configs" / "g3_router_default.yaml"
    if default_path.exists():
        import yaml
        with open(default_path) as f:
            cfg = yaml.safe_load(f) or {}
        return cfg, "g3_router_default"
    return {}, "unknown"


def _ensure_init() -> None:
    global _pool, _router, _override, _config, _config_name, _initialized
    if _initialized:
        return
    _config, _config_name = _load_config()
    _pool = ExpertPool()
    _router = PolicyRouter(_config)
    _override = OverrideEngine(_config)
    _initialized = True


def _reset_episode() -> None:
    global _last_step
    _ensure_init()
    _pool.reset()
    _router.reset()
    _override.reset()
    _reset_telemetry()
    _last_step = -1


def _reset_telemetry() -> None:
    global _telemetry
    _telemetry = {
        "current_expert_distribution": {},
        "switch_count": 0,
        "no_op_respected_count": 0,
        "override_count": 0,
        "override_type_distribution": {},
        "expert_empty_count": {},
        "fallback_count": 0,
        "invalid_after_safe": 0,
        "total_calls": 0,
        "total_actions": 0,
    }


# --- Main agent entry point ---

def agent(obs, config=None):
    """G3.1 Policy-Level Expert Router.

    Args:
        obs: observation dict or object
        config: optional configuration (accepted for compatibility, unused)

    Returns:
        list[list[float|int]]: list of [src_id, angle, ships] moves
    """
    global _last_step, _telemetry

    _ensure_init()

    # Detect step and new episode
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
        # Fallback: query heuristic directly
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

    # Extract board info
    positions, owners, ships_map = extract_planet_info(obs)
    phase = classify_phase(step)

    # --- Step 1: Route to primary expert ---
    primary_expert = _router.route(obs, step)

    # --- Step 2: Query primary expert ---
    expert_results = _pool.query_subset([primary_expert], obs)
    primary_actions = expert_results.get(primary_expert, [])

    # --- Step 3: If primary expert has actions, use them ---
    if primary_actions and len(primary_actions) > 0:
        normalized = _normalize_actions(primary_actions)
        if normalized:
            _telemetry["total_actions"] += len(normalized)
            _track_expert_used(primary_expert)
            return normalized

    # --- Step 4: Primary expert returned empty — respect it ---
    # Check override conditions before respecting the no-op
    override_actions, did_override = _override.check_and_override(
        primary_expert, phase, step, obs,
        positions, owners, ships_map, _pool,
    )

    if did_override and override_actions:
        _telemetry["override_count"] += 1
        _telemetry["total_actions"] += len(override_actions)
        # Track override type
        for rec in _override.get_records()[-1:]:
            otype = rec.override_type
            _telemetry["override_type_distribution"][otype] = \
                _telemetry["override_type_distribution"].get(otype, 0) + 1
        return override_actions

    # --- Step 5: No override — respect the no-op ---
    _telemetry["no_op_respected_count"] += 1
    _track_expert_empty(primary_expert)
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


# --- Telemetry export ---

def get_router_summary() -> dict:
    """Return combined telemetry summary for the router agent."""
    _ensure_init()

    router_summary = _router.get_summary() if _router else {}
    override_summary = _override.get_summary() if _override else {}
    expert_stats = _pool.get_stats() if _pool else {}

    total_calls = max(_telemetry.get("total_calls", 0), 1)

    return {
        "config_name": _config_name,
        "router": router_summary,
        "override": override_summary,
        "expert_stats": expert_stats,
        "fallback_count": _telemetry.get("fallback_count", 0),
        "fallback_rate": _telemetry.get("fallback_count", 0) / total_calls,
        "no_op_respected_count": _telemetry.get("no_op_respected_count", 0),
        "no_op_respected_rate": _telemetry.get("no_op_respected_count", 0) / total_calls,
        "override_count": _telemetry.get("override_count", 0),
        "override_rate": _telemetry.get("override_count", 0) / total_calls,
        "override_type_distribution": _telemetry.get("override_type_distribution", {}),
        "expert_empty_count": _telemetry.get("expert_empty_count", {}),
        "expert_distribution": router_summary.get("expert_distribution", {}),
        "switch_count": router_summary.get("switch_count", 0),
        "total_calls": total_calls,
        "total_actions": _telemetry.get("total_actions", 0),
    }
