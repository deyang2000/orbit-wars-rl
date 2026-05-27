"""BC Agent trained on heuristic_agent winner transitions."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch

_PROJECT_ROOT = "/mnt/afs/orbit_wars"
sys.path.insert(0, _PROJECT_ROOT)
sys.path.insert(0, f"{_PROJECT_ROOT}/src")

from rl.config import EnvConfig
from rl.features import encode_turn

_agent = None
_fallback_count = 0
_invalid_count = 0
_action_distribution: dict[str, int] = {}


def agent(obs, config=None):
    global _agent, _fallback_count, _invalid_count, _action_distribution
    if _agent is None:
        checkpoint = os.environ.get(
            "BC_HEURISTIC_CKPT",
            "/mnt/afs/orbit_wars/runs/single_gpu_sprint_latest/jobs/bc_heuristic/bc_best.pt",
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
