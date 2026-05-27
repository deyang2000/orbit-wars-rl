"""Selector No Heuristic — always robust→ow_proto."""
import sys
sys.path.insert(0, "/mnt/afs/orbit_wars")
sys.path.insert(0, "/mnt/afs/orbit_wars/src")
sys.path.insert(0, "/mnt/afs/orbit_wars/agents")

from agents.selector_variants import selector_no_heuristic as _fn
from src.league.safe_agent import wrap_agent

_agent = wrap_agent(_fn, "selector_no_heuristic")


def agent(obs, config=None):
    return _agent(obs, config)
