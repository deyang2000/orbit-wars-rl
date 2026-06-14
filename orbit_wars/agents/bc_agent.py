"""
Orbit Wars — Behavior Cloning Agent

Loads a trained BC checkpoint and produces actions for the Kaggle match runner.
Usage: env.run([make_bc_agent("checkpoints/bc/bc_best.pt"), "random"])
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
from typing import Any

import numpy as np
import torch
import torch.nn as nn

_ORBIT_WARS_ROOT = _os.environ.get("ORBIT_WARS_ROOT", str(_Path(__file__).resolve().parent.parent))
if _ORBIT_WARS_ROOT not in sys.path:
    sys.path.insert(0, _ORBIT_WARS_ROOT)
if f"{_ORBIT_WARS_ROOT}/src" not in sys.path:
    sys.path.insert(0, f"{_ORBIT_WARS_ROOT}/src")

from rl.config import EnvConfig
from rl.features import encode_turn, self_feature_dim, candidate_feature_dim, global_feature_dim


class BCPolicy(nn.Module):
    """MLP policy for BC inference — same architecture as train_bc.BCPolicy."""

    def __init__(
        self,
        self_dim: int,
        candidate_dim: int,
        global_dim: int,
        candidate_count: int,
        hidden_size: int = 128,
    ) -> None:
        super().__init__()
        self.candidate_count = candidate_count
        self.self_encoder = nn.Sequential(
            nn.Linear(self_dim, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, hidden_size), nn.ReLU(),
        )
        self.global_encoder = nn.Sequential(
            nn.Linear(global_dim, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, hidden_size), nn.ReLU(),
        )
        self.candidate_encoder = nn.Sequential(
            nn.Linear(candidate_dim, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, hidden_size), nn.ReLU(),
        )
        self.target_head = nn.Sequential(
            nn.Linear(hidden_size * 3, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )

    def forward(
        self,
        self_features: torch.Tensor,
        candidate_features: torch.Tensor,
        global_features: torch.Tensor,
        candidate_mask: torch.Tensor,
    ) -> torch.Tensor:
        self_hidden = self.self_encoder(self_features)
        global_hidden = self.global_encoder(global_features)
        candidate_hidden = self.candidate_encoder(candidate_features)
        expanded_self = self_hidden.unsqueeze(1).expand(-1, self.candidate_count, -1)
        expanded_global = global_hidden.unsqueeze(1).expand(-1, self.candidate_count, -1)
        joint = torch.cat([expanded_self, expanded_global, candidate_hidden], dim=-1)
        target_logits = self.target_head(joint).squeeze(-1)
        target_logits = target_logits.masked_fill(~candidate_mask, -1e9)
        return target_logits


def make_bc_agent(checkpoint_path: str):
    """Return an agent function that uses the BC policy."""
    checkpoint_path = str(checkpoint_path)

    env_cfg = EnvConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load checkpoint to get config
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    candidate_count = ckpt.get("candidate_count", env_cfg.candidate_count)
    hidden_size = ckpt.get("hidden_size", 128)

    policy = BCPolicy(
        self_dim=self_feature_dim(),
        candidate_dim=candidate_feature_dim(),
        global_dim=global_feature_dim(),
        candidate_count=candidate_count,
        hidden_size=hidden_size,
    ).to(device)
    policy.load_state_dict(ckpt["model_state_dict"])
    policy.eval()

    def agent(obs, config=None):
        batch = encode_turn(obs, env_cfg, env_index=0)
        if batch.self_features.shape[0] == 0:
            return []

        mask_t = torch.from_numpy(batch.candidate_mask).to(device).bool()

        with torch.inference_mode():
            logits = policy(
                torch.from_numpy(batch.self_features).to(device),
                torch.from_numpy(batch.candidate_features).to(device),
                torch.from_numpy(batch.global_features).to(device),
                mask_t,
            )

            # If candidate 0 is predicted, try forcing a real action when alternatives exist
            # by masking out candidate 0 and re-argmax-ing
            target_indices = logits.argmax(dim=-1)
            for row_idx in range(logits.shape[0]):
                if target_indices[row_idx] == 0:
                    n_valid = mask_t[row_idx].sum().item()
                    if n_valid > 1:
                        # Mask candidate 0 and re-pick
                        alt_mask = mask_t[row_idx].clone()
                        alt_mask[0] = False
                        alt_logits = logits[row_idx].masked_fill(~alt_mask, -1e9)
                        target_indices[row_idx] = alt_logits.argmax(dim=-1)

            target_indices = target_indices.cpu().numpy()

        moves: list[list[float | int]] = []
        for row_idx, ctx in enumerate(batch.contexts):
            ti = int(target_indices[row_idx])
            if ti == 0:
                continue  # no-op
            if ti >= len(ctx.candidate_ids):
                continue
            if not ctx.candidate_mask[ti]:
                continue
            ships = int(ctx.ship_counts[ti])
            if ships <= 0:
                continue
            moves.append([ctx.source_id, float(ctx.target_angles[ti]), ships])

        return moves

    return agent


# Singleton for direct import
_agent = None


def agent(obs, config=None):
    global _agent
    if _agent is None:
        checkpoint = os.environ.get(
            "BC_CHECKPOINT",
            os.path.join(_ORBIT_WARS_ROOT, "checkpoints/bc/bc_best.pt"),
        )
        if config is not None and isinstance(config, dict):
            checkpoint = config.get("checkpoint", checkpoint)
        _agent = make_bc_agent(checkpoint)
    return _agent(obs, config)
