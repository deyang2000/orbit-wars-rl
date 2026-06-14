"""Mixed Opponent Pool for Self-Play training.

Manages multiple opponent types with configurable sampling weights.
Supports: self_current, previous_ckpt, best_h2h, best_wr_active,
          random, active_random, structured_baseline, heuristic_agent.

All pure JAX functions — no Python slow opponents in the training loop.
Slow opponents (structured/heuristic) are only for eval.
"""

from __future__ import annotations

from typing import Optional, Callable, Any
import jax
import jax.numpy as jnp

from .policy import sample_actions
from .opponents import random_actions, active_random_actions


OPPONENT_TYPE_MAP = {
    'self_current': 0,
    'previous_ckpt': 1,
    'best_h2h': 2,
    'best_wr_active': 3,
    'random': 4,
    'active_random': 5,
    'frozen_historical': 6,
    'zoo_robust': 7,
    'zoo_lb1224': 8,
    'zoo_marco_dg_v3': 9,
    'zoo_launch_safety': 10,
    'zoo_heuristic': 11,
}

OPPONENT_TYPE_NAMES = {v: k for k, v in OPPONENT_TYPE_MAP.items()}


class OpponentPool:
    """Manages a weighted collection of opponent policies.

    Usage:
        pool = OpponentPool(
            weights={'self_current': 0.4, 'previous_ckpt': 0.2,
                     'random': 0.2, 'active_random': 0.2},
            seed=42,
        )
        pool.set_self_current(params)  # update every training step
        pool.add_checkpoint('previous_ckpt', prev_params)  # after eval

        # In training loop:
        opponent_fn, otype = pool.sample_opponent(key, params)
        traj, adv, ret, state, metrics = collect_rollout(
            params, opponent_fn, state, r_key, config,
        )
        metrics['opponent_type'] = OPPONENT_TYPE_NAMES[otype]
    """

    def __init__(self, weights: dict[str, float], seed: int = 42, strict: bool = False, num_slots: int = 1):
        """Create opponent pool.

        Args:
            weights: dict mapping opponent type name -> sampling probability.
                     E.g. {'self_current': 0.4, 'random': 0.2, 'active_random': 0.2}
            seed: PRNG seed for reproducible sampling.
            strict: if True, missing checkpoint opponents raise ValueError.
        """
        # Validate
        total = sum(weights.values())
        if abs(total - 1.0) > 0.01:
            raise ValueError(f"Opponent weights must sum to 1.0, got {total}")
        for name in weights:
            if name not in OPPONENT_TYPE_MAP:
                raise ValueError(f"Unknown opponent type: {name}. "
                                 f"Available: {list(OPPONENT_TYPE_MAP.keys())}")

        self.weights = weights
        self.type_names = list(weights.keys())
        self.type_indices = jnp.array(
            [OPPONENT_TYPE_MAP[name] for name in self.type_names],
            dtype=jnp.int32,
        )
        self.probs = jnp.array(
            [weights[name] for name in self.type_names],
            dtype=jnp.float32,
        )
        self._ckpt_params: dict[str, Any] = {}
        self._historical_params: list[Any] = []
        self._last_type: Optional[int] = None
        self._key = jax.random.PRNGKey(seed)
        self._strict = strict
        self._num_slots = num_slots

        # Pre-baked opponent functions (no params needed)
        ns = num_slots
        self._builtin_fns = {
            'random': lambda st, p, k: random_actions(st, p, k, num_slots=ns),
            'active_random': lambda st, p, k: active_random_actions(st, p, k, num_slots=ns),
        }

    def __repr__(self) -> str:
        w_str = ', '.join(f'{k}={v}' for k, v in self.weights.items())
        ckpt_str = ', '.join(self._ckpt_params.keys()) if self._ckpt_params else 'none'
        return f"OpponentPool(weights={{{w_str}}}, checkpoints=[{ckpt_str}])"

    def update_weights(self, weights: dict[str, float]):
        """Update opponent sampling weights (e.g., for curriculum learning).

        Weights must sum to ~1.0 and use known opponent types.
        """
        total = sum(weights.values())
        if abs(total - 1.0) > 0.01:
            raise ValueError(f"Opponent weights must sum to 1.0, got {total}")
        for name in weights:
            if name not in OPPONENT_TYPE_MAP:
                raise ValueError(f"Unknown opponent type: {name}. "
                                 f"Available: {list(OPPONENT_TYPE_MAP.keys())}")

        self.weights = weights
        self.type_names = list(weights.keys())
        self.type_indices = jnp.array(
            [OPPONENT_TYPE_MAP[name] for name in self.type_names],
            dtype=jnp.int32,
        )
        self.probs = jnp.array(
            [weights[name] for name in self.type_names],
            dtype=jnp.float32,
        )

    # ── checkpoint management ────────────────────────────────────────────────

    def set_self_current(self, params):
        """Update the current policy (called every training step)."""
        self._ckpt_params['self_current'] = params

    def add_checkpoint(self, label: str, params):
        """Add a frozen checkpoint to the pool."""
        self._ckpt_params[label] = params

    def remove_checkpoint(self, label: str):
        """Remove a checkpoint from the pool."""
        self._ckpt_params.pop(label, None)

    def add_historical(self, params):
        """Add a frozen checkpoint to the historical pool (for uniform sampling)."""
        self._historical_params.append(params)

    def list_checkpoints(self) -> list[str]:
        """List available checkpoint labels."""
        return list(self._ckpt_params.keys())

    @property
    def strict(self) -> bool:
        return self._strict

    def set_strict(self, strict: bool):
        self._strict = strict

    def get_checkpoint(self, label: str):
        """Public accessor for checkpoint params. Returns None if not loaded."""
        return self._ckpt_params.get(label)

    # ── opponent sampling ────────────────────────────────────────────────────

    def sample_opponent(self, key, current_params=None) -> tuple[Callable, int]:
        """Sample an opponent function for one rollout.

        Args:
            key: PRNGKey for opponent type selection.
            current_params: current policy params (used if 'self_current' is sampled).

        Returns:
            (opponent_fn, opponent_type_id)
            opponent_fn has signature (state, player, key) -> actions.
        """
        # Update self_current if provided
        if current_params is not None:
            self.set_self_current(current_params)

        key, sample_key = jax.random.split(key)
        type_idx = jax.random.categorical(
            sample_key, jnp.log(self.probs), shape=(),
        ).item()
        otype_name = self.type_names[type_idx]
        otype_id = OPPONENT_TYPE_MAP[otype_name]
        self._last_type = otype_id

        # Strict mode: checkpoint-required opponents MUST have params loaded
        ckpt_required_types = {'best_h2h', 'best_wr_active', 'previous_ckpt', 'frozen_historical'}
        if self._strict and otype_name in ckpt_required_types:
            if otype_name not in self._ckpt_params:
                raise ValueError(
                    f"Strict mode: sampled opponent type '{otype_name}' but no checkpoint "
                    f"loaded in pool. Available: {list(self._ckpt_params.keys())}. "
                    f"Load frozen checkpoints before training."
                )

        # Pre-select frozen historical checkpoint in Python (avoids JAX tracing issues)
        selected_hist_ckpt = None
        if otype_name == 'frozen_historical' and self._historical_params:
            import random
            selected_hist_ckpt = random.choice(self._historical_params)

        # Build opponent function closure (all params captured at Python level)
        ckpt_single = self._ckpt_params.get(otype_name)
        # For checkpoint types not yet available, fall back to self_current
        ckpt_fallback = self._ckpt_params.get('self_current')

        def opponent_fn(st, player, key):
            if otype_name in self._builtin_fns:
                return self._builtin_fns[otype_name](st, player, key)
            elif otype_name == 'frozen_historical':
                if selected_hist_ckpt is not None:
                    return sample_actions(selected_hist_ckpt, st, player, key)[0]
                elif ckpt_fallback is not None:
                    return sample_actions(ckpt_fallback, st, player, key)[0]
                return random_actions(st, player, key)
            elif ckpt_single is not None:
                return sample_actions(ckpt_single, st, player, key)[0]
            elif ckpt_fallback is not None:
                return sample_actions(ckpt_fallback, st, player, key)[0]
            else:
                return random_actions(st, player, key)

        return opponent_fn, otype_id

    @property
    def last_opponent_type(self) -> Optional[int]:
        """Return the opponent type ID from the most recent sample_opponent call."""
        return self._last_type

    @property
    def last_opponent_name(self) -> Optional[str]:
        """Return the opponent type name from the most recent sample_opponent call."""
        if self._last_type is None:
            return None
        return OPPONENT_TYPE_NAMES.get(self._last_type, 'unknown')


# ── utility: per-opponent-type stats collector ─────────────────────────────

class OpponentStats:
    """Collect per-opponent-type statistics during training."""

    def __init__(self):
        self.counts: dict[str, int] = {}
        self.total_reward: dict[str, float] = {}
        self.total_wins: dict[str, int] = {}
        self.total_games: dict[str, int] = {}

    def record(self, opponent_name: str, mean_reward: float,
               wins: int = 0, games: int = 0):
        self.counts[opponent_name] = self.counts.get(opponent_name, 0) + 1
        self.total_reward[opponent_name] = (
            self.total_reward.get(opponent_name, 0.0) + mean_reward
        )
        if wins > 0 or games > 0:
            self.total_wins[opponent_name] = (
                self.total_wins.get(opponent_name, 0) + wins
            )
            self.total_games[opponent_name] = (
                self.total_games.get(opponent_name, 0) + games
            )

    def summary(self) -> dict[str, dict]:
        result = {}
        for name in self.counts:
            n = self.counts[name]
            result[name] = {
                'count': n,
                'avg_reward': self.total_reward.get(name, 0.0) / max(n, 1),
            }
            if self.total_games.get(name, 0) > 0:
                result[name]['winrate'] = (
                    self.total_wins[name] / self.total_games[name]
                )
        return result

    def reset(self):
        self.counts.clear()
        self.total_reward.clear()
        self.total_wins.clear()
        self.total_games.clear()


# ── smoke test ──────────────────────────────────────────────────────────────

def _smoke_test():
    """Verify opponent pool sampling and reproducibility."""
    import numpy as np
    from .policy import init_policy_params

    print("OpponentPool smoke test...")

    key = jax.random.PRNGKey(0)
    params = init_policy_params(key, hidden_size=64)
    prev_params = init_policy_params(jax.random.PRNGKey(1), hidden_size=64)

    # Test 1: basic sampling
    pool = OpponentPool(
        weights={'random': 0.3, 'active_random': 0.3,
                 'self_current': 0.2, 'previous_ckpt': 0.2},
        seed=42,
    )
    pool.add_checkpoint('previous_ckpt', prev_params)
    print(f"  Pool: {pool}")

    # Test 2: reproducibility
    k1 = jax.random.PRNGKey(123)
    k2 = jax.random.PRNGKey(123)
    _, t1 = pool.sample_opponent(k1, current_params=params)
    _, t2 = pool.sample_opponent(k2, current_params=params)
    assert t1 == t2, f"Reproducibility failed: {t1} != {t2}"
    print(f"  Reproducibility OK (type={OPPONENT_TYPE_NAMES[t1]})")

    # Test 3: distribution check (run 1000 samples, verify approx weights)
    type_counts = {}
    for i in range(1000):
        k = jax.random.PRNGKey(1000 + i)
        _, t = pool.sample_opponent(k, current_params=params)
        name = OPPONENT_TYPE_NAMES[t]
        type_counts[name] = type_counts.get(name, 0) + 1
    print(f"  Distribution (1000 samples):")
    for name, count in sorted(type_counts.items()):
        actual = count / 1000
        expected = pool.weights.get(name, 0)
        print(f"    {name}: expected={expected:.2f}, actual={actual:.3f}")

    # Test 4: stats collector
    stats = OpponentStats()
    stats.record('random', 0.5, wins=3, games=5)
    stats.record('random', -0.3, wins=1, games=5)
    stats.record('active_random', 0.1, wins=2, games=5)
    print(f"  Stats: {stats.summary()}")

    # Test 5: opponent functions produce correct shapes
    from src.jax_env.orbit_wars_jax import EnvState
    B, P = 4, 48
    dummy_state = EnvState(
        planets_id=jnp.zeros((B, P), dtype=jnp.int32),
        planets_owner=jnp.zeros((B, P), dtype=jnp.int32),
        planets_x=jnp.zeros((B, P), dtype=jnp.float32),
        planets_y=jnp.zeros((B, P), dtype=jnp.float32),
        planets_radius=jnp.ones((B, P), dtype=jnp.float32),
        planets_ships=jnp.ones((B, P), dtype=jnp.float32),
        planets_production=jnp.ones((B, P), dtype=jnp.float32),
        planets_active=jnp.ones((B, P), dtype=jnp.bool_),
        planets_initial_x=jnp.zeros((B, P), dtype=jnp.float32),
        planets_initial_y=jnp.zeros((B, P), dtype=jnp.float32),
        fleets_id=jnp.zeros((B, 100), dtype=jnp.int32),
        fleets_owner=jnp.zeros((B, 100), dtype=jnp.int32),
        fleets_x=jnp.zeros((B, 100), dtype=jnp.float32),
        fleets_y=jnp.zeros((B, 100), dtype=jnp.float32),
        fleets_angle=jnp.zeros((B, 100), dtype=jnp.float32),
        fleets_ships=jnp.zeros((B, 100), dtype=jnp.float32),
        fleets_from_planet=jnp.zeros((B, 100), dtype=jnp.int32),
        fleets_active=jnp.zeros((B, 100), dtype=jnp.bool_),
        step=jnp.zeros((B,), dtype=jnp.int32),
        done=jnp.zeros((B,), dtype=jnp.bool_),
        winner=jnp.zeros((B,), dtype=jnp.int32),
        next_fleet_id=jnp.ones((B,), dtype=jnp.int32),
        angular_velocity=jnp.full((B,), 0.035, dtype=jnp.float32),
        max_ship_speed=jnp.full((B,), 0.02, dtype=jnp.float32),
        episode_steps=jnp.full((B,), 300, dtype=jnp.int32),
    )

    for otype_name in ['random', 'active_random', 'self_current', 'previous_ckpt']:
        pool.weights = {otype_name: 1.0}
        pool.probs = jnp.array([1.0], dtype=jnp.float32)
        pool.type_names = [otype_name]
        pool.type_indices = jnp.array([OPPONENT_TYPE_MAP[otype_name]], dtype=jnp.int32)
        fn, t = pool.sample_opponent(key, current_params=params)
        acts = fn(dummy_state, 1, key)
        assert acts.shape == (B, 1, 3), f"{otype_name}: bad shape {acts.shape}"
        print(f"  {otype_name}: actions shape {acts.shape} OK")

    print("  All tests passed!")


if __name__ == "__main__":
    _smoke_test()
