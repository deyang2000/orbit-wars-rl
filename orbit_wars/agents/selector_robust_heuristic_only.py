"""Selector Robust+Heuristic Only — early→heuristic, mid/late→robust (no ow_proto)."""
import sys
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

sys.path.insert(0, _ORBIT_WARS_ROOT)
sys.path.insert(0, _os.path.join(_ORBIT_WARS_ROOT, "src"))
sys.path.insert(0, _os.path.join(_ORBIT_WARS_ROOT, "agents"))

from agents.selector_variants import selector_robust_heuristic_only as _fn
from src.league.safe_agent import wrap_agent

_agent = wrap_agent(_fn, "selector_robust_heuristic_only")


def agent(obs, config=None):
    return _agent(obs, config)
