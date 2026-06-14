"""
Orbit Wars — PPO Inference Agent

Loads a trained PPO checkpoint and produces actions for Kaggle match runner.
Can be used as: env.run([ppo_agent.agent, "random"])

Fallback behavior (configurable via env vars):
  PPO_FALLBACK=none              → (default) silently skip invalid actions
  PPO_FALLBACK=structured        → use structured_baseline_agent as fallback for this turn
  PPO_DEBUG=1                    → log per-turn fallback/invalid counts to stderr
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

import math
import os
import sys
from typing import Any

import numpy as np
import torch

_ORBIT_WARS_ROOT = _os.environ.get("ORBIT_WARS_ROOT", str(_Path(__file__).resolve().parent.parent))
if _ORBIT_WARS_ROOT not in sys.path:
    sys.path.insert(0, _ORBIT_WARS_ROOT)
if f"{_ORBIT_WARS_ROOT}/src" not in sys.path:
    sys.path.insert(0, f"{_ORBIT_WARS_ROOT}/src")

from rl.config import EnvConfig
from rl.features import encode_turn, candidate_feature_dim, global_feature_dim, self_feature_dim
from rl.policy import PlanetPolicy
from rl.ppo import sample_actions

_DEFAULT_CHECKPOINT = os.environ.get(
    "PPO_CHECKPOINT",
    os.path.join(_ORBIT_WARS_ROOT, "checkpoints/orbit_wars_ppo/ckpt_last.pt"),
)
_FALLBACK_MODE = os.environ.get("PPO_FALLBACK", "none")
_DEBUG = os.environ.get("PPO_DEBUG", "0") == "1"

_env_cfg = EnvConfig()
_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_policy: PlanetPolicy | None = None
_fallback_fn: Any | None = None
_stats: dict[str, int] = {"total": 0, "valid": 0, "no_op": 0, "out_of_bounds": 0, "masked": 0, "no_ships": 0, "fallback_used": 0}


def reset_stats():
    global _stats
    _stats = {"total": 0, "valid": 0, "no_op": 0, "out_of_bounds": 0, "masked": 0, "no_ships": 0, "fallback_used": 0}


def get_stats() -> dict[str, int]:
    return dict(_stats)


def _build_policy() -> PlanetPolicy:
    return PlanetPolicy(
        self_dim=self_feature_dim(),
        candidate_dim=candidate_feature_dim(),
        global_dim=global_feature_dim(),
        candidate_count=_env_cfg.candidate_count,
        hidden_size=128,
    ).to(_device)


def _load_policy(checkpoint_path: str) -> PlanetPolicy:
    global _policy
    if _policy is not None:
        return _policy
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"PPO checkpoint not found at {checkpoint_path}. "
            f"Set PPO_CHECKPOINT env var or train a model first."
        )
    policy = _build_policy()
    ckpt = torch.load(checkpoint_path, map_location=_device, weights_only=False)
    state_dict = ckpt.get("policy", ckpt)
    policy.load_state_dict(state_dict)
    policy.eval()
    _policy = policy
    if _DEBUG:
        print(f"[ppo_agent] loaded checkpoint: {checkpoint_path}", file=sys.stderr)
    return _policy


def _load_fallback() -> Any | None:
    global _fallback_fn
    if _fallback_fn is not None:
        return _fallback_fn
    mode = _FALLBACK_MODE
    if mode == "none":
        return None
    if mode == "structured":
        sys.path.insert(0, f"{_ORBIT_WARS_ROOT}/agents")
        try:
            from structured_baseline_agent import agent
            _fallback_fn = agent
            if _DEBUG:
                print("[ppo_agent] fallback mode: structured_baseline", file=sys.stderr)
            return _fallback_fn
        except ImportError as e:
            print(f"[ppo_agent] WARNING: structured_baseline fallback unavailable: {e}", file=sys.stderr)
            return None
    print(f"[ppo_agent] WARNING: unknown PPO_FALLBACK={mode}, using none", file=sys.stderr)
    return None


def agent(obs, config=None):
    """
    Kaggle Orbit Wars agent interface.

    Fallback logic (per decision row):
      1. target_index == 0           → no-op (intentional, not a failure)
      2. target_index >= num_candidates → INVALID: out of bounds, skip
      3. candidate_mask[ti] == False  → INVALID: shot crosses sun or not enough ships, skip
      4. ship_counts[ti] <= 0        → INVALID: can't send zero ships, skip
      5. otherwise                   → VALID: emit the move

    When PPO_FALLBACK=structured, any turn with >=1 invalid decision falls back
    entirely to the structured baseline agent for that turn.
    """
    global _stats

    checkpoint = _DEFAULT_CHECKPOINT
    if config is not None and isinstance(config, dict):
        checkpoint = config.get("checkpoint", _DEFAULT_CHECKPOINT)

    try:
        policy = _load_policy(checkpoint)
    except FileNotFoundError as e:
        print(f"[ppo_agent] ERROR: {e}", file=sys.stderr)
        return []
    except Exception as e:
        print(f"[ppo_agent] ERROR loading checkpoint: {e}", file=sys.stderr)
        return []

    batch = encode_turn(obs, _env_cfg, env_index=0)
    if batch.self_features.shape[0] == 0:
        return []

    try:
        with torch.inference_mode():
            logits, _value = policy(
                torch.from_numpy(batch.self_features).to(_device),
                torch.from_numpy(batch.candidate_features).to(_device),
                torch.from_numpy(batch.global_features).to(_device),
                torch.from_numpy(batch.candidate_mask).to(_device).bool(),
            )
            target_indices, _, _ = sample_actions(logits, deterministic=True)
    except Exception as e:
        print(f"[ppo_agent] ERROR during inference: {e}", file=sys.stderr)
        return []

    tgt = target_indices.detach().cpu().numpy()
    moves: list[list[float | int]] = []
    has_invalid = False

    for row_idx, ctx in enumerate(batch.contexts):
        ti = int(tgt[row_idx])
        _stats["total"] += 1

        # --- Step 1: index 0 = intentional no-op ---
        if ti == 0:
            _stats["no_op"] += 1
            continue

        # --- Step 2: out of bounds = INVALID ---
        if ti >= len(ctx.candidate_ids):
            _stats["out_of_bounds"] += 1
            has_invalid = True
            continue

        # --- Step 3: masked = INVALID (sun crossing or insufficient ships) ---
        if not ctx.candidate_mask[ti]:
            _stats["masked"] += 1
            has_invalid = True
            continue

        # --- Step 4: zero/negative ships = INVALID ---
        ships = int(ctx.ship_counts[ti])
        if ships <= 0:
            _stats["no_ships"] += 1
            has_invalid = True
            continue

        # --- Step 5: valid move ---
        _stats["valid"] += 1
        moves.append([ctx.source_id, float(ctx.target_angles[ti]), ships])

    # --- Fallback: if any decision was invalid, optionally delegate to baseline ---
    fallback_fn = _load_fallback()
    if has_invalid and fallback_fn is not None:
        _stats["fallback_used"] += 1
        baseline_moves = fallback_fn(obs)
        if _DEBUG:
            print(f"[ppo_agent] turn fallback: {len(moves)} PPO moves → {len(baseline_moves)} baseline moves", file=sys.stderr)
        return baseline_moves

    return moves
