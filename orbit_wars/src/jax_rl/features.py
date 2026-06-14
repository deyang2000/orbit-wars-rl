"""Feature extraction from EnvState for JAX policy."""

import jax.numpy as jnp

BOARD_SIZE = 100.0
SUN_RADIUS = 10.0


def extract_planet_features(state) -> jnp.ndarray:
    """Extract per-planet features [B, P, 10] from EnvState.

    Indices: x, y, ships, production, radius, owner_0, owner_1, owner_neutral, active, rotating
    """
    B, P = state.planets_active.shape

    ships = jnp.clip(state.planets_ships, 0.0, 400.0)
    orbital_r = jnp.sqrt(
        (state.planets_initial_x - 50.0) ** 2 + (state.planets_initial_y - 50.0) ** 2
    )
    rotating = (orbital_r + state.planets_radius < 50.0).astype(jnp.float32)

    return jnp.stack(
        [
            state.planets_x / BOARD_SIZE,
            state.planets_y / BOARD_SIZE,
            ships / 400.0,
            state.planets_production / 5.0,
            state.planets_radius / 5.0,
            (state.planets_owner == 0).astype(jnp.float32),
            (state.planets_owner == 1).astype(jnp.float32),
            (state.planets_owner == -1).astype(jnp.float32),
            state.planets_active.astype(jnp.float32),
            rotating,
        ],
        axis=-1,
    )


def extract_global_features(state, player: int) -> jnp.ndarray:
    """Extract global features [B, 7] from EnvState.

    Indices: step, my_planets, enemy_planets, neutral_planets, my_ships, enemy_ships, angular_vel
    """
    B, P = state.planets_active.shape
    playerf = float(player)
    enemy = 1.0 - playerf

    is_active = state.planets_active.astype(jnp.float32)
    is_mine = ((state.planets_owner.astype(jnp.float32) == playerf) & state.planets_active).astype(jnp.float32)
    is_enemy = ((state.planets_owner.astype(jnp.float32) == enemy) & state.planets_active).astype(jnp.float32)
    is_neutral = ((state.planets_owner == -1) & state.planets_active).astype(jnp.float32)

    my_count = is_mine.sum(axis=-1)
    enemy_count = is_enemy.sum(axis=-1)
    neutral_count = is_neutral.sum(axis=-1)

    my_ships = (state.planets_ships * is_mine).sum(axis=-1)
    enemy_ships = (state.planets_ships * is_enemy).sum(axis=-1)

    ep_steps = state.episode_steps.astype(jnp.float32)
    safe_steps = jnp.where(ep_steps > 0, ep_steps, 300.0)

    return jnp.stack(
        [
            state.step.astype(jnp.float32) / safe_steps,
            my_count / jnp.maximum(is_active.sum(axis=-1), 1.0),
            enemy_count / jnp.maximum(is_active.sum(axis=-1), 1.0),
            neutral_count / jnp.maximum(is_active.sum(axis=-1), 1.0),
            my_ships / (P * 400.0),
            enemy_ships / (P * 400.0),
            state.angular_velocity / 0.1,
        ],
        axis=-1,
    )
