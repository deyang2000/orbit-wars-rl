"""Orbit Wars Agent Zoo — v5_adaptive_agent
Source: v5_adaptive_rollout.py — Rollout-based adaptive plan selection.
"""
import sys
_PROJECT_ROOT = "/mnt/afs/orbit_wars"
sys.path.insert(0, _PROJECT_ROOT)
sys.path.insert(0, f"{_PROJECT_ROOT}/src")
from src.from_notebooks.resource_harvest_extra.v5_adaptive_rollout import agent as _raw_agent
def agent(obs, config=None):
    return _raw_agent(obs)
