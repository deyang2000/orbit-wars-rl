"""
Orbit Wars RL — Minimal PPO Training Pipeline

Extracted from kashiwaba's Orbit Wars - Reinforcement Learning Tutorial.
Reorganized into self-contained modules without notebook dependencies.
"""
from .config import TrainConfig, EnvConfig, ModelConfig, PPOConfig, load_train_config
from .game_types import PlanetState, FleetState, GameState, parse_observation, find_planet
from .features import (
    TurnBatch, DecisionContext, encode_turn,
    self_feature_dim, candidate_feature_dim, global_feature_dim,
    merge_batches,
)
from .policy import PlanetPolicy
from .ppo import sample_actions, ppo_update
from .env import OrbitWarsEnv, StepResult
from .opponents import build_opponent, KaggleRandomOpponent, SelfPlayOpponent

__all__ = [
    "TrainConfig", "EnvConfig", "ModelConfig", "PPOConfig", "load_train_config",
    "PlanetState", "FleetState", "GameState", "parse_observation", "find_planet",
    "TurnBatch", "DecisionContext", "encode_turn",
    "self_feature_dim", "candidate_feature_dim", "global_feature_dim",
    "merge_batches",
    "PlanetPolicy",
    "sample_actions", "ppo_update",
    "OrbitWarsEnv", "StepResult",
    "build_opponent", "KaggleRandomOpponent", "SelfPlayOpponent",
]
