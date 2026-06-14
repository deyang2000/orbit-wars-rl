"""
Expert-ID PPO inference agent.

Loads a trained ExpertSelectorPolicy checkpoint and uses it to select
which expert to delegate to for each source planet at inference time.

Usage (league runner):
  agents:
    - ppo_expert_selector_agent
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
sys.path.insert(0, f"{_ORBIT_WARS_ROOT}/agents")

import numpy as np
import torch

from rl.features import candidate_feature_dim, encode_turn, global_feature_dim, self_feature_dim
from rl.config import EnvConfig
from src.league.safe_agent import wrap_agent

N_EXPERTS = 5

_policy = None
_device = None
_experts = None
_env_cfg = None


def _get_checkpoint_path() -> str | None:
    """Find the latest expert-id PPO checkpoint."""
    candidates = [
        os.environ.get("EXPERT_ID_CKPT", ""),
        f"{_ORBIT_WARS_ROOT}/checkpoints/expert_id_ppo/expert_id_seed0/ckpt_last.pt",
    ]
    for c in candidates:
        if c and Path(c).exists():
            return c
    return None


def _load_model():
    global _policy, _device, _experts, _env_cfg

    if _policy is not None:
        return

    ckpt_path = _get_checkpoint_path()
    if ckpt_path is None:
        raise FileNotFoundError("No expert-id PPO checkpoint found. Set EXPERT_ID_CKPT env var.")

    # Import policy class
    from src.rl.train_expert_id_ppo import ExpertSelectorPolicy

    _env_cfg = EnvConfig()
    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _policy = ExpertSelectorPolicy(
        self_dim=self_feature_dim(),
        candidate_dim=candidate_feature_dim(),
        global_dim=global_feature_dim(),
        candidate_count=_env_cfg.candidate_count,
        hidden_size=128,
        n_experts=N_EXPERTS,
    ).to(_device)

    ckpt = torch.load(ckpt_path, map_location=_device, weights_only=False)
    _policy.load_state_dict(ckpt["policy"])
    _policy.eval()

    # Load expert agents
    from agents.zoo.robust_agent import agent as robust_fn
    from agents.zoo.heuristic_agent import agent as heuristic_fn
    from agents.zoo.ow_proto_agent import agent as ow_proto_fn
    from agents.structured_baseline_agent import agent as structured_fn

    _experts = [
        None,
        wrap_agent(robust_fn, "robust"),
        wrap_agent(heuristic_fn, "heuristic"),
        wrap_agent(ow_proto_fn, "ow_proto"),
        wrap_agent(structured_fn, "structured"),
    ]


def agent(obs, config=None):
    """Inference: use trained policy to pick expert per source planet."""
    _load_model()

    try:
        batch = encode_turn(obs, _env_cfg, env_index=0)
    except Exception:
        return []

    if not batch.contexts:
        return []

    n = batch.self_features.shape[0]
    with torch.inference_mode():
        expert_logits, _values = _policy(
            torch.from_numpy(batch.self_features).to(_device),
            torch.from_numpy(batch.candidate_features).to(_device),
            torch.from_numpy(batch.global_features).to(_device),
            torch.from_numpy(batch.candidate_mask).to(_device).bool(),
        )
        # Deterministic: pick best expert
        expert_ids = expert_logits.argmax(dim=-1).cpu().numpy()

    # Build moves by delegating to chosen experts
    from rl.game_types import find_planet

    moves: list[list[float | int]] = []
    for local_idx, ctx in enumerate(batch.contexts):
        eid = int(expert_ids[local_idx]) if local_idx < len(expert_ids) else 0
        eid = max(0, min(N_EXPERTS - 1, eid))
        if eid == 0 or _experts[eid] is None:
            continue

        try:
            raw_moves = _experts[eid](obs)
        except Exception:
            continue

        if not raw_moves:
            continue

        for move in raw_moves:
            if not isinstance(move, (list, tuple)) or len(move) < 3:
                continue
            if int(move[0]) == ctx.source_id:
                ships = int(move[2])
                if ships <= 0:
                    continue
                src_planet = find_planet(batch.state.planets, ctx.source_id)
                if src_planet is None or src_planet.ships < ships:
                    continue
                moves.append([ctx.source_id, float(move[1]), ships])
                break

    return moves
