"""Simple JAX opponent action generators for smoke tests."""

import jax
import jax.numpy as jnp


def random_actions(state, player: int, key, num_slots: int = 1) -> jnp.ndarray:
    """Random actions [B, S, 3] — S slots per env."""
    B = state.step.shape[0]
    S = num_slots
    k1, k2, k3 = jax.random.split(key, 3)

    owned = (state.planets_owner == player) & state.planets_active
    has_owned = owned.any(axis=-1)[:, None]  # [B, 1]

    src_idx = jax.random.randint(k1, (B, S), 0, 48, dtype=jnp.int32)
    src_id = jnp.take_along_axis(state.planets_id, src_idx, axis=-1).astype(jnp.float32)
    angle = jax.random.uniform(k2, (B, S), minval=0.0, maxval=2 * jnp.pi)
    ships = jax.random.uniform(k3, (B, S)) * 50.0

    valid = has_owned.astype(jnp.float32)
    return jnp.stack(
        [
            jnp.where(valid > 0.5, src_id, -1.0),
            jnp.where(valid > 0.5, angle, 0.0),
            jnp.where(valid > 0.5, ships, 0.0),
        ],
        axis=-1,
    )  # [B, S, 3]


def active_random_actions(state, player: int, key, num_slots: int = 1) -> jnp.ndarray:
    """Active random — launch from random owned planets with ships>0 toward random targets.

    When num_slots > 1, uses sequential source budget: each slot picks a different
    source planet (with remaining ships), preventing duplicate sources.
    """
    B = state.step.shape[0]
    S = num_slots
    eps = 1e-8

    owned_full = (state.planets_owner == player) & state.planets_active & (state.planets_ships > 0)
    active_mask = state.planets_active

    # Initial ships_left for budget tracking
    owned_mask = (state.planets_owner == player) & state.planets_active
    initial_ships = jnp.where(owned_mask, state.planets_ships, 0.0)  # [B, P]

    def _one_slot(carry, _):
        ships_left, k = carry
        k, k_src, k_tgt, k_ships = jax.random.split(k, 4)

        # Source: valid owned planets with remaining ships
        valid_src = owned_full & (ships_left >= 1.0)  # [B, P]
        src_logits = jnp.where(valid_src, 0.0, -1e9)
        has_valid = src_logits.max(axis=-1) > -1e8  # [B]
        src_idx = jax.random.categorical(k_src, src_logits)  # [B]

        # Target: any active planet
        tgt_logits = jnp.where(active_mask, 0.0, -1e9)
        tgt_idx = jax.random.categorical(k_tgt, tgt_logits)  # [B]

        src_id = jnp.take_along_axis(state.planets_id, src_idx[:, None], axis=-1)[:, 0]
        src_x = jnp.take_along_axis(state.planets_x, src_idx[:, None], axis=-1)[:, 0]
        src_y = jnp.take_along_axis(state.planets_y, src_idx[:, None], axis=-1)[:, 0]
        src_ships = jnp.take_along_axis(state.planets_ships, src_idx[:, None], axis=-1)[:, 0]

        tgt_x = jnp.take_along_axis(state.planets_x, tgt_idx[:, None], axis=-1)[:, 0]
        tgt_y = jnp.take_along_axis(state.planets_y, tgt_idx[:, None], axis=-1)[:, 0]

        angle = jnp.arctan2(tgt_y - src_y, tgt_x - src_x)
        ships_frac = jax.random.uniform(k_ships, (B,), minval=0.2, maxval=0.8)
        ships = ships_frac * src_ships

        valid = has_valid.astype(jnp.float32)
        action = jnp.stack(
            [
                jnp.where(valid > 0.5, src_id.astype(jnp.float32), -1.0),
                jnp.where(valid > 0.5, angle, 0.0),
                jnp.where(valid > 0.5, ships, 0.0),
            ],
            axis=-1,
        )  # [B, 3]

        # Deduct ships
        ships_deducted = jnp.where(valid > 0.5, ships, 0.0)
        ships_left_new = ships_left.at[jnp.arange(B), src_idx].set(
            jnp.maximum(0.0, ships_left[jnp.arange(B), src_idx] - ships_deducted)
        )

        return (ships_left_new, k), action

    carry_init = (initial_ships, key)
    (_, _), actions_list = jax.lax.scan(_one_slot, carry_init, None, length=S)

    # actions_list: [S, B, 3] -> transpose to [B, S, 3]
    return jnp.transpose(actions_list, (1, 0, 2))
