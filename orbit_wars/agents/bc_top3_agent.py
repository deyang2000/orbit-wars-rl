"""BC Agent trained on robust + heuristic + ow_proto mixed transitions."""
from __future__ import annotations

import os
import sys
from pathlib import Path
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


_ORBIT_WARS_ROOT = _os.environ.get("ORBIT_WARS_ROOT", str(_Path(__file__).resolve().parent.parent))
sys.path.insert(0, _ORBIT_WARS_ROOT)
sys.path.insert(0, f"{_ORBIT_WARS_ROOT}/src")

_agent = None
_fallback_count = 0
_action_distribution: dict[str, int] = {}


def agent(obs, config=None):
    global _agent, _fallback_count, _action_distribution
    if _agent is None:
        checkpoint = os.environ.get(
            "BC_TOP3_CKPT",
            os.path.join(_ORBIT_WARS_ROOT, "runs/single_gpu_sprint_latest/jobs/bc_top3/bc_best.pt"),
        )
        if not Path(checkpoint).exists():
            _fallback_count += 1
            return []
        try:
            from agents.bc_agent import make_bc_agent
            _agent = make_bc_agent(checkpoint)
        except Exception:
            _fallback_count += 1
            return []
    try:
        result = _agent(obs, config)
        for move in result:
            cls = "attack" if len(move) >= 3 else "noop"
            _action_distribution[cls] = _action_distribution.get(cls, 0) + 1
        return result
    except Exception:
        _fallback_count += 1
        return []
