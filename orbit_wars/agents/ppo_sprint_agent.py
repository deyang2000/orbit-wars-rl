"""PPO Sprint Agent — placeholder, returns empty if no checkpoint."""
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


def agent(obs, config=None):
    global _agent, _fallback_count
    if _agent is None:
        checkpoint = os.environ.get(
            "PPO_SPRINT_CKPT",
            os.path.join(_ORBIT_WARS_ROOT, "runs/single_gpu_sprint_latest/jobs/ppo_sprint/ckpt_last.pt"),
        )
        if not Path(checkpoint).exists():
            _fallback_count += 1
            return []
        try:
            from agents.ppo_agent import make_ppo_agent
            _agent = make_ppo_agent(checkpoint)
        except Exception:
            _fallback_count += 1
            return []
    try:
        return _agent(obs, config)
    except Exception:
        _fallback_count += 1
        return []
