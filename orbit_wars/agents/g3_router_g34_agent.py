"""G3.4 Launch-Stable Router Agent — thin alias for G3.1 router with G3.4 config.

Defaults to g3_router_g34_window12_margin015.yaml.
Override with G3_CONFIG env var.

Signature: agent(obs, config=None) → list[list[float|int]]
No torch dependency. Error-safe. Safe_agent compatible.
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

import os
import sys
from pathlib import Path

_ORBIT_WARS_ROOT = _os.environ.get("ORBIT_WARS_ROOT", str(_Path(__file__).resolve().parent.parent))
sys.path.insert(0, _ORBIT_WARS_ROOT)
sys.path.insert(0, f"{_ORBIT_WARS_ROOT}/src")

# Force G3.4 default config if not already set via env
if not os.environ.get("G3_CONFIG") and not os.environ.get("G3_ROUTER_CONFIG"):
    _default = Path(_ORBIT_WARS_ROOT) / "configs" / "g3_router_g34_window12_margin015.yaml"
    if _default.exists():
        os.environ["G3_CONFIG"] = str(_default)

# Re-export from g3_router_agent (all logic lives there)
from agents.g3_router_agent import (
    agent,
    get_router_summary,
    _ensure_init,
    _reset_episode,
)

__all__ = ["agent", "get_router_summary"]
