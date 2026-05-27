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

import sys
from pathlib import Path

_PROJECT_ROOT = "/mnt/afs/orbit_wars"
sys.path.insert(0, _PROJECT_ROOT)
sys.path.insert(0, f"{_PROJECT_ROOT}/src")

from src.from_notebooks.resource_harvest.orbit_wars_v25_inference import agent as _raw_agent


def agent(obs, config=None):
    """v25 agent entry point. Delegates to the extracted raw agent."""
    return _raw_agent(obs)
