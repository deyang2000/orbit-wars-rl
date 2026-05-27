"""Orbit Wars Agent Zoo — launch_safety_agent
Source: launch_safety_heuristic.py — Best NumPy physics library.
"""
import sys
_PROJECT_ROOT = "/mnt/afs/orbit_wars"
sys.path.insert(0, _PROJECT_ROOT)
sys.path.insert(0, f"{_PROJECT_ROOT}/src")
from src.from_notebooks.resource_harvest_extra.launch_safety_heuristic import agent as _raw_agent
def agent(obs, config=None):
    return _raw_agent(obs)
