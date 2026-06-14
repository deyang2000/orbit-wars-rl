"""
Orbit Wars RL — Configuration

Dataclasses for training, environment, model, and PPO hyperparameters.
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

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class EnvConfig:
    board_size: float = 100.0
    episode_steps: int = 500
    candidate_count: int = 8
    candidate_mode: str = "old_k7"  # "old_k7", "distance_k16", "distance_k24", "adaptive_k16", "adaptive_k24", "full_target"
    ship_bucket_count: int = 8
    max_planets: int = 48
    max_ships: float = 400.0
    max_production: float = 5.0


@dataclass
class ModelConfig:
    hidden_size: int = 128
    policy_type: str = "mlp"  # "mlp" or "attention"


@dataclass
class PPOConfig:
    rollout_steps: int = 128
    num_envs: int = 16
    total_updates: int = 500
    epochs: int = 4
    minibatch_size: int = 512
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    lr: float = 3e-4
    max_grad_norm: float = 0.5


@dataclass
class TrainConfig:
    seed: int = 42
    run_name: str = "orbit_wars_ppo"
    device: str = "auto"
    save_dir: str = "checkpoints"
    log_dir: str = "logs"
    checkpoint_every: int = 10
    log_every: int = 1
    opponent: str = "random"
    bc_init: str = ""  # path to BC checkpoint for warm-start
    bc_init_strategy: str = "value_only"  # "value_only", "none", "reinit_both"
    bc_value_warmup: int = 0  # number of critic-only warmup updates (0=disabled)
    bc_actor_lr_scale: float = 0.1  # actor LR multiplier after warmup
    reward_mode: str = "legacy"  # "legacy", "corrected", "terminal_only"
    reward_scale: float = 1.0  # multiplier for shaped reward (for ablation)
    self_play_update_interval: int = 10
    eval_opponents: list[str] = field(default_factory=list)
    self_play_deterministic: bool = False
    alternate_player_sides: bool = True
    env: EnvConfig = field(default_factory=EnvConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)


def load_train_config(path: str | Path) -> TrainConfig:
    config_path = Path(path)
    data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML config must be a mapping: {config_path}")
    return train_config_from_dict(data)


def train_config_from_dict(data: dict[str, Any]) -> TrainConfig:
    cfg = TrainConfig()
    _update_dataclass(cfg, data, skip={"env", "model", "ppo"})
    _update_dataclass(cfg.env, data.get("env", {}))
    _update_dataclass(cfg.model, data.get("model", {}))
    _update_dataclass(cfg.ppo, data.get("ppo", {}))
    return cfg


def _update_dataclass(instance: Any, values: dict[str, Any], skip: set[str] | None = None) -> None:
    if not isinstance(values, dict):
        return
    skip = skip or set()
    for key, value in values.items():
        if key in skip or not hasattr(instance, key):
            continue
        default = getattr(instance, key)
        setattr(instance, key, _coerce_value(value, default))


def _coerce_value(value: Any, default: Any) -> Any:
    if isinstance(default, bool):
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in {"1", "true", "yes", "on"}:
                return True
            if lowered in {"0", "false", "no", "off"}:
                return False
        return bool(value)
    if isinstance(default, int) and not isinstance(default, bool):
        return int(value)
    if isinstance(default, float):
        return float(value)
    return value
