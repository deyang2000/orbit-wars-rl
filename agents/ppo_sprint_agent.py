"""PPO Sprint Agent — placeholder, returns empty if no checkpoint."""
import os
import sys
from pathlib import Path

_PROJECT_ROOT = "/mnt/afs/orbit_wars"
sys.path.insert(0, _PROJECT_ROOT)
sys.path.insert(0, f"{_PROJECT_ROOT}/src")

_agent = None
_fallback_count = 0


def agent(obs, config=None):
    global _agent, _fallback_count
    if _agent is None:
        checkpoint = os.environ.get(
            "PPO_SPRINT_CKPT",
            "/mnt/afs/orbit_wars/runs/single_gpu_sprint_latest/jobs/ppo_sprint/ckpt_last.pt",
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
