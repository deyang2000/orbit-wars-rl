"""JAX orbit_wars environment — Phase 3.1."""
from .orbit_wars_jax import (
    EnvState,
    DEFAULT_MAX_PLANETS,
    DEFAULT_MAX_FLEETS,
    BOARD_SIZE,
    CENTER,
    SUN_RADIUS,
    ROTATION_RADIUS_LIMIT,
    init_state_from_python,
    step_batched,
    get_observation,
)
