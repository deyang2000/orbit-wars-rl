"""Selector No OwProto — early→heuristic, mid/late→robust only."""
import sys
sys.path.insert(0, "/mnt/afs/orbit_wars")
sys.path.insert(0, "/mnt/afs/orbit_wars/src")
sys.path.insert(0, "/mnt/afs/orbit_wars/agents")

from agents.selector_variants import selector_no_ow_proto as _fn
from src.league.safe_agent import wrap_agent

_agent = wrap_agent(_fn, "selector_no_ow_proto")


def agent(obs, config=None):
    return _agent(obs, config)
