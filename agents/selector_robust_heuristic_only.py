"""Selector Robust+Heuristic Only — early→heuristic, mid/late→robust (no ow_proto)."""
import sys
sys.path.insert(0, "/mnt/afs/orbit_wars")
sys.path.insert(0, "/mnt/afs/orbit_wars/src")
sys.path.insert(0, "/mnt/afs/orbit_wars/agents")

from agents.selector_variants import selector_robust_heuristic_only as _fn
from src.league.safe_agent import wrap_agent

_agent = wrap_agent(_fn, "selector_robust_heuristic_only")


def agent(obs, config=None):
    return _agent(obs, config)
