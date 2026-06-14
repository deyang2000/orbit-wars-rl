"""
Orbit Wars Agent Zoo — tactical_fleet_agent

Source: avikdas567/orbit-wars-tactical-fleet-control-and-expansion (Kaggle kernel)
Extracted file: src/from_notebooks/resource_harvest/06_tactical_fleet_control.py

Key features:
- Orbit-aware targeting: predicts planet positions using angular velocity rotation
- Two-phase decision loop: defense/reinforcement THEN offense
- Sun-collision avoidance: ray-circle intersection checks for every launch trajectory
- Reserve garrisons: each planet keeps a production-scaled defensive minimum
- Comet-aware targeting: adjusts capture requirements and scoring for comets
- Deterministic, self-contained, only depends on math + collections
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

from src.from_notebooks.resource_harvest.tactical_fleet_control import agent as _raw_agent


def agent(obs, config=None):
    """Tactical fleet agent entry point. Delegates to the extracted raw agent."""
    return _raw_agent(obs)
