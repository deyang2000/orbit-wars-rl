"""
Orbit Wars Agent Zoo — v25_agent

Source: mohit98765/orbit-wars-v25-improved-inference (Kaggle kernel)
Extracted file: src/from_notebooks/resource_harvest/orbit_wars_v25_inference.py

Key features:
- Improved fleet inference using from_planet_id (fleet[5]) for origin-based angle computation
- N-way coordinated multi-planet attacks with simultaneous arrival
- Production-ratio-aware aggression/defense modes
- Tight neutral racing via binary-search ship allocation
- Doomed-planet evacuation (incoming > 2.5x garrison)
- Late-game surplus routing to frontline via BFS-style routing
- ROI-based scoring for neutral and enemy targeting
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

from src.from_notebooks.resource_harvest.orbit_wars_v25_inference import agent as _raw_agent


def agent(obs, config=None):
    """v25 agent entry point. Delegates to the extracted raw agent."""
    return _raw_agent(obs)
