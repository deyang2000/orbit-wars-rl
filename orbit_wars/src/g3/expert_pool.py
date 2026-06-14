"""G3 Expert Pool — encapsulated expert agents with isolation and telemetry.

Each expert is wrapped to:
- Handle signature mismatch (obs-only vs obs+config)
- Catch all exceptions and return empty list on failure
- Track error_count and empty_action_count
- Support step=0 reset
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

import inspect
import sys
from typing import Any

_ORBIT_WARS_ROOT = _os.environ.get("ORBIT_WARS_ROOT", str(_Path(__file__).resolve().parent.parent))
sys.path.insert(0, _ORBIT_WARS_ROOT)
sys.path.insert(0, f"{_ORBIT_WARS_ROOT}/src")

# --- Raw expert imports ---
from src.from_notebooks.resource_harvest_extra.marco_dg_v3 import agent as _marco_dg_v3_raw
from src.from_notebooks.resource_harvest_extra.launch_safety_heuristic import agent as _launch_safety_raw
from src.from_notebooks.resource_harvest.lb1224_extracted import agent as _lb1224_raw
from agents.zoo.heuristic_agent import agent as _heuristic_raw
from agents.zoo.robust_agent import agent as _robust_raw


def _call_expert(fn: Any, obs: Any, config: Any) -> list:
    """Call an expert with the right arguments based on its signature."""
    try:
        sig = inspect.signature(fn)
        params = list(sig.parameters.keys())
    except (ValueError, TypeError):
        return list(fn(obs))

    if "configuration" in params:
        return list(fn(obs, config))
    elif "config" in params:
        return list(fn(obs, config))
    elif "observation" in params:
        return list(fn(obs, config))
    elif len(params) == 1:
        return list(fn(obs))
    elif len(params) >= 2:
        return list(fn(obs, config))
    else:
        return list(fn(obs))


class ExpertProxy:
    """Isolated wrapper around a single expert agent."""

    def __init__(self, name: str, raw_fn: Any) -> None:
        self.name = name
        self._raw = raw_fn
        self.error_count = 0
        self.empty_count = 0
        self.call_count = 0
        self.total_actions = 0

    def reset(self) -> None:
        self.error_count = 0
        self.empty_count = 0
        self.call_count = 0
        self.total_actions = 0

    def __call__(self, obs: Any, config: Any = None) -> list[list]:
        self.call_count += 1
        try:
            actions = _call_expert(self._raw, obs, config)
        except Exception:
            self.error_count += 1
            return []

        if not actions:
            self.empty_count += 1
            return []

        self.total_actions += len(actions)
        return actions


class ExpertPool:
    """Pool of expert agents with isolation and telemetry."""

    # Canonical expert ordering used for priors and consensus
    EXPERT_NAMES = ["marco_dg_v3", "launch_safety", "lb1224", "heuristic", "robust"]

    def __init__(self) -> None:
        self._experts: dict[str, ExpertProxy] = {}
        self._register("marco_dg_v3", _marco_dg_v3_raw)
        self._register("launch_safety", _launch_safety_raw)
        self._register("lb1224", _lb1224_raw)
        self._register("heuristic", _heuristic_raw)
        self._register("robust", _robust_raw)

    def _register(self, name: str, raw_fn: Any) -> None:
        self._experts[name] = ExpertProxy(name, raw_fn)

    def reset(self) -> None:
        for expert in self._experts.values():
            expert.reset()

    def query_all(self, obs: Any, config: Any = None) -> dict[str, list[list]]:
        """Query all experts. Returns {name: actions_list}."""
        results: dict[str, list[list]] = {}
        for name, expert in self._experts.items():
            results[name] = expert(obs, config)
        return results

    def query_subset(self, names: list[str], obs: Any, config: Any = None) -> dict[str, list[list]]:
        """Query a subset of experts by name."""
        results: dict[str, list[list]] = {}
        for name in names:
            if name in self._experts:
                results[name] = self._experts[name](obs, config)
        return results

    def get_proxy(self, name: str) -> ExpertProxy | None:
        return self._experts.get(name)

    def get_stats(self) -> dict[str, dict[str, int]]:
        return {
            name: {
                "calls": p.call_count,
                "errors": p.error_count,
                "empty": p.empty_count,
                "total_actions": p.total_actions,
            }
            for name, p in self._experts.items()
        }
