"""JAX PPO training for orbit_wars — Phase 3.2."""
from .features import extract_planet_features, extract_global_features
from .policy import init_policy_params, sample_actions, evaluate_actions
from .ppo import compute_gae, ppo_loss, ppo_update, collect_rollout
from .opponents import random_actions, active_random_actions
