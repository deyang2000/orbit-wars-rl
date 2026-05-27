"""Orbit Wars Agent Zoo — marco_dg_v3_agent
Source: marco_dg_v3.py — Beam search + chain value potential.
"""
import sys
_PROJECT_ROOT = "/mnt/afs/orbit_wars"
sys.path.insert(0, _PROJECT_ROOT)
sys.path.insert(0, f"{_PROJECT_ROOT}/src")
from src.from_notebooks.resource_harvest_extra.marco_dg_v3 import agent as _raw_agent
def agent(obs, config=None):
    return _raw_agent(obs, config)
