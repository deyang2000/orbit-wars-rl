"""
Orbit Wars Agent Zoo — lb1224_agent

Source: scenerysunfireink/orbit-wars-lb-1224-fork (Kaggle kernel)
Extracted file: src/from_notebooks/resource_harvest/03_orbit_wars_lb_1224_fork.py

Key features:
- Mission-based planning architecture with 10 mission types:
  reinforce, rescue, recapture, elimination, gang-up, snipe,
  swarm (2-source and 3-source), single capture, crash exploit, followup
- Full orbital physics engine (sun collision, comet prediction, speed curves)
- WorldModel with per-planet turn-by-turn timeline simulation
- 18+ scoring multipliers in target_value()
- Full 4-player support: weakest-enemy targeting, elimination bonus, gang-up
- Three-layer defense: rescue, reinforce, doomed evacuation
- Shot validator: settle_plan() iterative ship refinement
- Standard agent(obs, config) entry point
"""
from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = "/mnt/afs/orbit_wars"
sys.path.insert(0, _PROJECT_ROOT)
sys.path.insert(0, f"{_PROJECT_ROOT}/src")

from src.from_notebooks.resource_harvest.lb1224_extracted import agent as _raw_agent


def agent(obs, config=None):
    """lb1224 agent entry point. Delegates to the extracted raw agent."""
    return _raw_agent(obs, config)
