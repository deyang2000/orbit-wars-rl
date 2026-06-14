"""G3 Expert-Gated Tactical Selector — Rule-based multi-expert voting agent.

Architecture:
1. Expert Pool: query 5 experts (marco_dg_v3, launch_safety, lb1224, heuristic, robust)
2. Candidate Generation: normalize and validate each proposed move
3. Grouping: group by (source, target) for consensus tracking
4. Scoring: multi-component score with phase-specific weights
5. Arbiter: top-k selection with source safety reserve
6. Fallback: marco → launch_safety → heuristic → no-op

No learned components (no torch). Pure rule-based.
Supports G3_CONFIG env var for config file path.
Supports G3_DEBUG=1 for verbose telemetry output.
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
from pathlib import Path
from typing import Any

_ORBIT_WARS_ROOT = _os.environ.get("ORBIT_WARS_ROOT", str(_Path(__file__).resolve().parent.parent))
sys.path.insert(0, _ORBIT_WARS_ROOT)
sys.path.insert(0, f"{_ORBIT_WARS_ROOT}/src")

from src.g3.expert_pool import ExpertPool
from src.g3.candidate import (
    CandidateAction,
    CandidateGroup,
    classify_phase,
    extract_planet_info,
    group_candidates,
    normalize_action,
)
from src.g3.features import extract_features
from src.g3.arbiter import Arbiter, FallbackChain
from src.g3.telemetry import Telemetry


# Global state (reset per episode via step=0)
_pool: ExpertPool | None = None
_arbiter: Arbiter | None = None
_telemetry: Telemetry | None = None
_debug: bool = False
_config: dict = {}
_last_step: int = -1


def _load_config() -> dict:
    """Load G3 configuration from G3_CONFIG env var or default."""
    config_path = os.environ.get("G3_CONFIG", "")
    if config_path:
        path = Path(config_path)
        if path.exists():
            import yaml
            with open(path) as f:
                return yaml.safe_load(f) or {}

    # Default config
    return {
        "top_k_max": 5,
        "min_garrison": 3,
        "source_reserve_fraction": 0.10,
        "max_actions_per_source": 2,
    }


def _ensure_init():
    global _pool, _arbiter, _telemetry, _debug, _config

    if _pool is None:
        _config = _load_config()
        _debug = os.environ.get("G3_DEBUG", "0") == "1"
        _pool = ExpertPool()
        _arbiter = Arbiter(_config)
        _telemetry = Telemetry()


def _reset_if_new_episode(step: int) -> None:
    global _last_step
    if step <= _last_step:
        _pool.reset()
        _telemetry.reset_episode()
    _last_step = step


# Priority passthrough: when the top-phase expert has an opinion, use it directly.
_PRIORITY_ORDER = {
    "early": ["marco_dg_v3", "launch_safety", "lb1224"],
    "mid":   ["marco_dg_v3", "launch_safety", "lb1224", "heuristic"],
    "late":  ["marco_dg_v3", "heuristic", "lb1224", "robust"],
}
_PASSTHROUGH_ENABLED = True  # toggle for ablation


def _passthrough_or_arbitrate(expert_results, groups, all_candidates,
                               features, positions, owners, ships_map,
                               productions, player_id, phase, obs):
    """Priority-expert passthrough: if the top expert has an opinion, use it.

    Otherwise, fall through to the full scoring/arbitration pipeline.
    """
    global _arbiter

    if not _PASSTHROUGH_ENABLED:
        return _arbiter.select(groups, features, positions, owners, ships_map,
                               productions, player_id, phase)

    priority_experts = _PRIORITY_ORDER.get(phase, _PRIORITY_ORDER["mid"])

    for expert_name in priority_experts:
        raw = expert_results.get(expert_name, [])
        if not raw:
            continue

        # Normalize the top expert's actions (ship tracking left to safe_agent)
        valid: list[list] = []
        for move in raw:
            ca = normalize_action(move, expert_name, player_id,
                                  positions, owners, ships_map)
            if ca is not None:
                valid.append([ca.source, ca.angle, ca.ships])

        if valid:
            # This expert has an opinion — use it directly
            if _debug:
                print(f"[G3 PASSTHROUGH] phase={phase} expert={expert_name} "
                      f"actions={len(valid)}", file=sys.stderr)
            return valid

    # No priority expert had an opinion — fall through to full pipeline
    if _debug:
        print(f"[G3 ARBITRATE] phase={phase} no priority expert opinion, "
              f"falling through to scoring", file=sys.stderr)

    return _arbiter.select(groups, features, positions, owners, ships_map,
                           productions, player_id, phase)


def agent(obs, config=None):
    """G3 Expert-Gated Tactical Selector entry point.

    Args:
        obs: observation dict or object
        config: optional configuration (unused, but accepted for compatibility)

    Returns:
        list[list[float|int]]: list of [src_id, angle, ships] moves
    """
    global _last_step

    _ensure_init()

    # Get step and detect new episode
    if isinstance(obs, dict):
        step = int(obs.get("step", 0))
        player_id = int(obs.get("player", 0))
    else:
        step = int(getattr(obs, "step", 0))
        player_id = int(getattr(obs, "player", 0))

    if step == 0 or step <= _last_step:
        _pool.reset()
        _telemetry.reset_episode()
    _last_step = step

    _telemetry.record_call()
    _telemetry.record_step(step)

    # --- Phase 1: Extract board info ---
    positions, owners, ships_map = extract_planet_info(obs)
    productions = _extract_productions(obs)
    features = extract_features(obs)
    phase = classify_phase(step)

    # --- Phase 2: Query all experts ---
    expert_results = _pool.query_all(obs, config)

    # Track per-expert stats
    for name, actions in expert_results.items():
        _telemetry.record_raw_candidates(name, len(actions))
        proxy = _pool.get_proxy(name)
        if proxy:
            if proxy.error_count > _telemetry._current.expert_errors.get(name, 0):
                _telemetry.record_expert_error(name)
            if proxy.empty_count > _telemetry._current.expert_empty.get(name, 0):
                _telemetry.record_expert_empty(name)

    # --- Phase 3: Normalize candidates ---
    all_candidates: list[CandidateAction] = []
    valid_per_expert: dict[str, int] = {}
    for name, actions in expert_results.items():
        count = 0
        for raw_move in actions:
            ca = normalize_action(raw_move, name, player_id,
                                  positions, owners, ships_map)
            if ca is not None:
                ca.phase = phase
                all_candidates.append(ca)
                count += 1
        if count > 0:
            valid_per_expert[name] = count
            _telemetry.record_valid_candidates(name, count)

    # --- Phase 4: Group by (source, target) ---
    groups = group_candidates(all_candidates, total_experts=len(_pool.EXPERT_NAMES))
    _telemetry._current.total_groups = len(groups)

    # --- Phase 4.5: Priority-Expert Passthrough ---
    # When the phase-highest-priority expert has a clear opinion, use it directly.
    # Avoids: (1) overriding strategic patience, (2) top_k truncation, (3) ship clipping.
    # Only runs full scoring/arbitration when the top expert(s) have no opinion.
    selected = _passthrough_or_arbitrate(
        expert_results, groups, all_candidates,
        features, positions, owners, ships_map, productions,
        player_id, phase, obs,
    )

    # --- Phase 6: Fallback if empty ---
    if not selected:
        _telemetry.record_empty_action()
        fallback = FallbackChain(expert_results)
        selected = fallback.resolve(obs, player_id)
        if selected:
            _telemetry.record_fallback()

    # --- Phase 7: Telemetry ---
    for move in selected:
        src = int(move[0])
        angle = float(move[1])
        # Find which expert this came from
        matched_expert = "fallback"
        matched_score = 0.0
        matched_class = "unknown"
        for grp in groups:
            for ca in grp.actions:
                if ca.source == src and abs(ca.angle - angle) < 0.01:
                    matched_expert = ca.expert_name
                    matched_score = ca.score
                    matched_class = ca.action_class
                    break

        _telemetry.record_selected(matched_expert, matched_class, phase, matched_score)

    if _debug and step % 50 == 0:
        _print_debug(step, phase, all_candidates, groups, selected)

    return selected


def _extract_productions(obs) -> dict[int, float]:
    """Extract planet production from observation."""
    if isinstance(obs, dict):
        raw_planets = obs.get("planets", [])
    else:
        raw_planets = getattr(obs, "planets", [])

    prods: dict[int, float] = {}
    for p in raw_planets:
        if isinstance(p, (list, tuple)):
            pid = int(p[0])
            prod = float(p[4]) if len(p) > 4 else 0.0
        else:
            pid = int(p.id)
            prod = float(getattr(p, "production", 0))
        prods[pid] = prod
    return prods


def _print_debug(step: int, phase: str, candidates: list,
                  groups: list, selected: list) -> None:
    """Print debug information when G3_DEBUG=1."""
    print(f"[G3 DEBUG] step={step} phase={phase} "
          f"candidates={len(candidates)} groups={len(groups)} "
          f"selected={len(selected)}", file=sys.stderr)
    if groups:
        top = sorted(groups, key=lambda g: g.final_score, reverse=True)[:3]
        for i, g in enumerate(top):
            print(f"  #{i+1} src={g.source} tgt={g.target} "
                  f"score={g.final_score:.3f} experts={g.expert_names} "
                  f"ships={g.total_ships}", file=sys.stderr)


def get_telemetry() -> dict:
    """Return aggregate telemetry summary. Call after episodes complete."""
    _ensure_init()
    return _telemetry.get_summary() if _telemetry else {}
