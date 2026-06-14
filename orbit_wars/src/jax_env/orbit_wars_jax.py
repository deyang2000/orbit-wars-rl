"""JAX orbit_wars 2-player core game engine — Phase 3.1.

Fixed-shape tensor state, pure functional, vmappable.
Implements: production, planet rotation, fleet movement with swept-pair
collision, combat/capture, terminal detection.

Planet generation still happens in Python from the official Kaggle env. Comet
paths are pre-generated in Python from the official rules, then consumed by the
JAX step function.
"""
from __future__ import annotations

from functools import partial
import math
import random
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np


# ── Constants ──────────────────────────────────────────────────────────
BOARD_SIZE = 100.0
CENTER = 50.0
SUN_RADIUS = 10.0
ROTATION_RADIUS_LIMIT = 50.0
PLANET_LAUNCH_RADIUS_OFFSET = 0.1
DEFAULT_MAX_PLANETS = 48
DEFAULT_MAX_FLEETS = 128
DEFAULT_MAX_ACTIONS = 16
DEFAULT_MAX_SHIP_SPEED = 6.0
DEFAULT_EPISODE_STEPS = 300
COMET_RADIUS = 1.0
COMET_PRODUCTION = 1.0
COMET_SPEED = 4.0
COMET_SPAWN_STEPS = (50, 150, 250, 350, 450)
DEFAULT_MAX_COMET_GROUPS = len(COMET_SPAWN_STEPS)
DEFAULT_MAX_COMET_PATH = 40


class EnvState(NamedTuple):
    """Fixed-shape JAX game state with leading batch dimension [B, ...].

    All per-game scalars have shape [B]. Planet/fleet arrays have shape [B, P] or [B, F].
    Inactive slots are masked out (owner=-1 for planets, active=False for fleets).
    """

    # Planet state [B, P]
    planets_id: jnp.ndarray          # int32
    planets_owner: jnp.ndarray       # int32, -1 = neutral/inactive
    planets_x: jnp.ndarray           # float32
    planets_y: jnp.ndarray           # float32
    planets_radius: jnp.ndarray      # float32
    planets_ships: jnp.ndarray       # float32
    planets_production: jnp.ndarray  # float32
    planets_active: jnp.ndarray      # bool

    # Planet initial positions (for rotation computation) [B, P]
    planets_initial_x: jnp.ndarray   # float32
    planets_initial_y: jnp.ndarray   # float32

    # Pre-generated comet schedule [B, G, 4, L] / [B, G, 4] / [B, G].
    comet_planet_ids: jnp.ndarray    # int32, -1 = no comet
    comet_path_x: jnp.ndarray        # float32
    comet_path_y: jnp.ndarray        # float32
    comet_path_len: jnp.ndarray      # int32
    comet_ships: jnp.ndarray         # float32
    comet_spawn_step: jnp.ndarray    # int32
    comet_path_index: jnp.ndarray    # int32, -2=not spawned, -1=spawned/offboard

    # Fleet state [B, F]
    fleets_id: jnp.ndarray           # int32
    fleets_owner: jnp.ndarray        # int32, -1 = inactive
    fleets_x: jnp.ndarray            # float32
    fleets_y: jnp.ndarray            # float32
    fleets_angle: jnp.ndarray        # float32
    fleets_ships: jnp.ndarray        # float32
    fleets_from_planet: jnp.ndarray  # int32
    fleets_active: jnp.ndarray       # bool

    # Global state [B]
    step: jnp.ndarray                # int32
    done: jnp.ndarray                # bool
    winner: jnp.ndarray              # int32, -2=not_done, -1=draw, 0/1=winner
    next_fleet_id: jnp.ndarray       # int32
    angular_velocity: jnp.ndarray    # float32

    # Config scalars (broadcast to [B])
    max_ship_speed: jnp.ndarray      # float32
    episode_steps: jnp.ndarray       # int32


# ── Initialisation from Python ──────────────────────────────────────────

def init_state_from_python(
    planets_list: list,
    fleets_list: list,
    step: int = 0,
    angular_velocity: float = 0.035,
    next_fleet_id: int = 0,
    episode_seed: int | None = None,
    initial_planets_list: list | None = None,
    comet_speed: float = COMET_SPEED,
    max_planets: int = DEFAULT_MAX_PLANETS,
    max_fleets: int = DEFAULT_MAX_FLEETS,
    max_ship_speed: float = DEFAULT_MAX_SHIP_SPEED,
    episode_steps: int = DEFAULT_EPISODE_STEPS,
    batch_size: int = 1,
) -> EnvState:
    """Convert Python-format planets/fleets to a single-batch JAX EnvState."""
    P = max_planets
    F = max_fleets

    # Planet arrays — initialise with zeros and mark unused as inactive
    p_id = np.full((batch_size, P), -1, dtype=np.int32)
    p_owner = np.full((batch_size, P), -1, dtype=np.int32)
    p_x = np.zeros((batch_size, P), dtype=np.float32)
    p_y = np.zeros((batch_size, P), dtype=np.float32)
    p_radius = np.zeros((batch_size, P), dtype=np.float32)
    p_ships = np.zeros((batch_size, P), dtype=np.float32)
    p_prod = np.zeros((batch_size, P), dtype=np.float32)
    p_active = np.zeros((batch_size, P), dtype=bool)
    p_ix = np.zeros((batch_size, P), dtype=np.float32)
    p_iy = np.zeros((batch_size, P), dtype=np.float32)

    for i, p in enumerate(planets_list):
        if i >= P:
            break
        p_id[0, i] = int(p[0])
        p_owner[0, i] = int(p[1])
        p_x[0, i] = float(p[2])
        p_y[0, i] = float(p[3])
        p_radius[0, i] = float(p[4])
        p_ships[0, i] = float(p[5])
        p_prod[0, i] = float(p[6])
        p_active[0, i] = True
        p_ix[0, i] = float(p[2])  # initial x
        p_iy[0, i] = float(p[3])  # initial y

    comet_schedule = _build_comet_schedule(
        initial_planets_list if initial_planets_list is not None else planets_list,
        angular_velocity=angular_velocity,
        episode_seed=episode_seed,
        comet_speed=comet_speed,
        episode_steps=episode_steps,
    )
    # Fleet arrays
    f_id = np.full((batch_size, F), -1, dtype=np.int32)
    f_owner = np.full((batch_size, F), -1, dtype=np.int32)
    f_x = np.zeros((batch_size, F), dtype=np.float32)
    f_y = np.zeros((batch_size, F), dtype=np.float32)
    f_angle = np.zeros((batch_size, F), dtype=np.float32)
    f_ships = np.zeros((batch_size, F), dtype=np.float32)
    f_from = np.full((batch_size, F), -1, dtype=np.int32)
    f_active = np.zeros((batch_size, F), dtype=bool)

    for i, fl in enumerate(fleets_list):
        if i >= F:
            break
        f_id[0, i] = int(fl[0])
        f_owner[0, i] = int(fl[1])
        f_x[0, i] = float(fl[2])
        f_y[0, i] = float(fl[3])
        f_angle[0, i] = float(fl[4])
        f_from[0, i] = int(fl[5]) if len(fl) > 5 else -1
        f_ships[0, i] = float(fl[6]) if len(fl) > 6 else 0.0
        f_active[0, i] = True

    # Broadcast batch 0 to all other batch elements
    if batch_size > 1:
        p_id[1:] = p_id[:1]
        p_owner[1:] = p_owner[:1]
        p_x[1:] = p_x[:1]
        p_y[1:] = p_y[:1]
        p_radius[1:] = p_radius[:1]
        p_ships[1:] = p_ships[:1]
        p_prod[1:] = p_prod[:1]
        p_active[1:] = p_active[:1]
        p_ix[1:] = p_ix[:1]
        p_iy[1:] = p_iy[:1]
        f_id[1:] = f_id[:1]
        f_owner[1:] = f_owner[:1]
        f_x[1:] = f_x[:1]
        f_y[1:] = f_y[:1]
        f_angle[1:] = f_angle[:1]
        f_ships[1:] = f_ships[:1]
        f_from[1:] = f_from[:1]
        f_active[1:] = f_active[:1]

    c_ids = np.tile(comet_schedule["planet_ids"][None, ...], (batch_size, 1, 1))
    c_px = np.tile(comet_schedule["path_x"][None, ...], (batch_size, 1, 1, 1))
    c_py = np.tile(comet_schedule["path_y"][None, ...], (batch_size, 1, 1, 1))
    c_len = np.tile(comet_schedule["path_len"][None, ...], (batch_size, 1, 1))
    c_ships = np.tile(comet_schedule["ships"][None, ...], (batch_size, 1))
    c_spawn = np.tile(comet_schedule["spawn_step"][None, ...], (batch_size, 1))
    c_idx = np.full((batch_size, DEFAULT_MAX_COMET_GROUPS), -2, dtype=np.int32)

    return EnvState(
        planets_id=jnp.asarray(p_id, dtype=jnp.int32),
        planets_owner=jnp.asarray(p_owner, dtype=jnp.int32),
        planets_x=jnp.asarray(p_x),
        planets_y=jnp.asarray(p_y),
        planets_radius=jnp.asarray(p_radius),
        planets_ships=jnp.asarray(p_ships),
        planets_production=jnp.asarray(p_prod),
        planets_active=jnp.asarray(p_active),
        planets_initial_x=jnp.asarray(p_ix),
        planets_initial_y=jnp.asarray(p_iy),
        comet_planet_ids=jnp.asarray(c_ids, dtype=jnp.int32),
        comet_path_x=jnp.asarray(c_px),
        comet_path_y=jnp.asarray(c_py),
        comet_path_len=jnp.asarray(c_len, dtype=jnp.int32),
        comet_ships=jnp.asarray(c_ships),
        comet_spawn_step=jnp.asarray(c_spawn, dtype=jnp.int32),
        comet_path_index=jnp.asarray(c_idx, dtype=jnp.int32),
        fleets_id=jnp.asarray(f_id, dtype=jnp.int32),
        fleets_owner=jnp.asarray(f_owner, dtype=jnp.int32),
        fleets_x=jnp.asarray(f_x),
        fleets_y=jnp.asarray(f_y),
        fleets_angle=jnp.asarray(f_angle),
        fleets_ships=jnp.asarray(f_ships),
        fleets_from_planet=jnp.asarray(f_from, dtype=jnp.int32),
        fleets_active=jnp.asarray(f_active),
        step=jnp.full((batch_size,), step, dtype=jnp.int32),
        done=jnp.zeros((batch_size,), dtype=bool),
        winner=jnp.full((batch_size,), -2, dtype=jnp.int32),
        next_fleet_id=jnp.full((batch_size,), next_fleet_id, dtype=jnp.int32),
        angular_velocity=jnp.full((batch_size,), angular_velocity),
        max_ship_speed=jnp.full((batch_size,), max_ship_speed),
        episode_steps=jnp.full((batch_size,), episode_steps, dtype=jnp.int32),
    )


def stack_env_states(states: list[EnvState]) -> EnvState:
    """Concatenate single/batched EnvState objects along batch dimension."""
    if not states:
        raise ValueError("states must not be empty")

    def cat(field_name: str):
        return jnp.concatenate([getattr(s, field_name) for s in states], axis=0)

    return EnvState(
        planets_id=cat("planets_id"),
        planets_owner=cat("planets_owner"),
        planets_x=cat("planets_x"),
        planets_y=cat("planets_y"),
        planets_radius=cat("planets_radius"),
        planets_ships=cat("planets_ships"),
        planets_production=cat("planets_production"),
        planets_active=cat("planets_active"),
        planets_initial_x=cat("planets_initial_x"),
        planets_initial_y=cat("planets_initial_y"),
        comet_planet_ids=cat("comet_planet_ids"),
        comet_path_x=cat("comet_path_x"),
        comet_path_y=cat("comet_path_y"),
        comet_path_len=cat("comet_path_len"),
        comet_ships=cat("comet_ships"),
        comet_spawn_step=cat("comet_spawn_step"),
        comet_path_index=cat("comet_path_index"),
        fleets_id=cat("fleets_id"),
        fleets_owner=cat("fleets_owner"),
        fleets_x=cat("fleets_x"),
        fleets_y=cat("fleets_y"),
        fleets_angle=cat("fleets_angle"),
        fleets_ships=cat("fleets_ships"),
        fleets_from_planet=cat("fleets_from_planet"),
        fleets_active=cat("fleets_active"),
        step=cat("step"),
        done=cat("done"),
        winner=cat("winner"),
        next_fleet_id=cat("next_fleet_id"),
        angular_velocity=cat("angular_velocity"),
        max_ship_speed=cat("max_ship_speed"),
        episode_steps=cat("episode_steps"),
    )


def _build_comet_schedule(
    initial_planets: list,
    angular_velocity: float,
    episode_seed: int | None,
    comet_speed: float,
    episode_steps: int,
) -> dict[str, np.ndarray]:
    """Pre-generate official comet paths for fixed-shape JAX consumption."""
    G = DEFAULT_MAX_COMET_GROUPS
    C = 4
    L = DEFAULT_MAX_COMET_PATH
    planet_ids = np.full((G, C), -1, dtype=np.int32)
    path_x = np.zeros((G, C, L), dtype=np.float32)
    path_y = np.zeros((G, C, L), dtype=np.float32)
    path_len = np.zeros((G, C), dtype=np.int32)
    ships = np.zeros((G,), dtype=np.float32)
    spawn_step = np.asarray(COMET_SPAWN_STEPS, dtype=np.int32)

    if episode_seed is None:
        return {
            "planet_ids": planet_ids,
            "path_x": path_x,
            "path_y": path_y,
            "path_len": path_len,
            "ships": ships,
            "spawn_step": spawn_step,
        }

    sim_initial = [list(p) for p in initial_planets]
    comet_ids: list[int] = []
    for g, sp in enumerate(COMET_SPAWN_STEPS):
        if sp > episode_steps:
            continue
        rng = random.Random(f"orbit_wars-comet-{episode_seed}-{sp}")
        paths = _generate_comet_paths_python(
            sim_initial,
            angular_velocity,
            sp,
            comet_ids,
            comet_speed,
            rng,
        )
        if not paths:
            continue
        next_id = max(int(p[0]) for p in sim_initial) + 1
        comet_ships = min(
            rng.randint(1, 99),
            rng.randint(1, 99),
            rng.randint(1, 99),
            rng.randint(1, 99),
        )
        ships[g] = float(comet_ships)
        for i, p_path in enumerate(paths[:C]):
            pid = next_id + i
            planet_ids[g, i] = pid
            comet_ids.append(pid)
            n = min(len(p_path), L)
            path_len[g, i] = n
            for k in range(n):
                path_x[g, i, k] = float(p_path[k][0])
                path_y[g, i, k] = float(p_path[k][1])
            sim_initial.append([
                pid, -1, -99.0, -99.0,
                COMET_RADIUS, comet_ships, COMET_PRODUCTION,
            ])

        # Official comets have max visible length 40 and spawn 100 steps apart,
        # so they expire before the next spawn. Remove them from the simulated
        # initial list to match next_id reuse.
        new_ids = set(int(x) for x in planet_ids[g] if int(x) >= 0)
        sim_initial = [p for p in sim_initial if int(p[0]) not in new_ids]
        comet_ids = [pid for pid in comet_ids if pid not in new_ids]

    return {
        "planet_ids": planet_ids,
        "path_x": path_x,
        "path_y": path_y,
        "path_len": path_len,
        "ships": ships,
        "spawn_step": spawn_step,
    }


def _generate_comet_paths_python(
    initial_planets,
    angular_velocity,
    spawn_step,
    comet_planet_ids,
    comet_speed,
    rng,
):
    """Official Kaggle comet path generator, kept local to avoid runtime import."""
    comet_planet_ids = set(comet_planet_ids or [])
    for _ in range(300):
        e = rng.uniform(0.75, 0.93)
        a = rng.uniform(60, 150)
        perihelion = a * (1 - e)
        if perihelion < SUN_RADIUS + COMET_RADIUS:
            continue

        b = a * math.sqrt(1 - e**2)
        c_val = a * e
        phi = rng.uniform(math.pi / 6, math.pi / 3)

        dense = []
        num = 5000
        for i in range(num):
            t = 0.3 * math.pi + 1.4 * math.pi * i / (num - 1)
            ex = c_val + a * math.cos(t)
            ey = b * math.sin(t)
            x = CENTER + ex * math.cos(phi) - ey * math.sin(phi)
            y = CENTER + ex * math.sin(phi) + ey * math.cos(phi)
            dense.append((x, y))

        path = [dense[0]]
        cum = 0.0
        target = comet_speed
        for i in range(1, len(dense)):
            cum += math.hypot(dense[i][0] - dense[i - 1][0], dense[i][1] - dense[i - 1][1])
            if cum >= target:
                path.append(dense[i])
                target += comet_speed

        board_start = None
        board_end = None
        for i, (x, y) in enumerate(path):
            if 0 <= x <= BOARD_SIZE and 0 <= y <= BOARD_SIZE:
                if board_start is None:
                    board_start = i
                board_end = i
        if board_start is None:
            continue
        visible = path[board_start : board_end + 1]
        if not (5 <= len(visible) <= DEFAULT_MAX_COMET_PATH):
            continue

        paths = [
            [[y, x] for x, y in visible],
            [[BOARD_SIZE - x, y] for x, y in visible],
            [[x, BOARD_SIZE - y] for x, y in visible],
            [[BOARD_SIZE - y, BOARD_SIZE - x] for x, y in visible],
        ]

        static_planets = []
        orbiting_planets = []
        for planet in initial_planets:
            if int(planet[0]) in comet_planet_ids:
                continue
            pr = math.hypot(planet[2] - CENTER, planet[3] - CENTER)
            if pr + planet[4] < ROTATION_RADIUS_LIMIT:
                orbiting_planets.append(planet)
            else:
                static_planets.append(planet)

        valid = True
        buf = COMET_RADIUS + 0.5
        for k, (cx, cy) in enumerate(visible):
            if math.hypot(cx - CENTER, cy - CENTER) < SUN_RADIUS + COMET_RADIUS:
                valid = False
                break
            sym_pts = [
                (cy, cx),
                (BOARD_SIZE - cx, cy),
                (cx, BOARD_SIZE - cy),
                (BOARD_SIZE - cy, BOARD_SIZE - cx),
            ]
            for planet in static_planets:
                for sp in sym_pts:
                    if math.hypot(sp[0] - planet[2], sp[1] - planet[3]) < planet[4] + buf:
                        valid = False
                        break
                if not valid:
                    break
            if not valid:
                break

            game_step = spawn_step - 1 + k
            for planet in orbiting_planets:
                dx = planet[2] - CENTER
                dy = planet[3] - CENTER
                orb_r = math.sqrt(dx**2 + dy**2)
                init_angle = math.atan2(dy, dx)
                cur_angle = init_angle + angular_velocity * game_step
                px = CENTER + orb_r * math.cos(cur_angle)
                py = CENTER + orb_r * math.sin(cur_angle)
                for sp in sym_pts:
                    if math.hypot(sp[0] - px, sp[1] - py) < planet[4] + COMET_RADIUS:
                        valid = False
                        break
                if not valid:
                    break
            if not valid:
                break

        if valid:
            return paths
    return None


# ── Fleet Speed ─────────────────────────────────────────────────────────

def _fleet_speed(ships: jnp.ndarray, max_speed: float = 6.0) -> jnp.ndarray:
    """Speed = 1 + (max_speed-1) * (log(ships) / log(1000))^1.5, capped."""
    safe_ships = jnp.maximum(ships, 1.0)
    log_ratio = jnp.log(safe_ships) / jnp.log(1000.0)
    speed = 1.0 + (max_speed - 1.0) * (log_ratio ** 1.5)
    return jnp.clip(speed, 1.0, max_speed)


# ── Planet Rotation ─────────────────────────────────────────────────────

def _is_rotating(planet_x: jnp.ndarray, planet_y: jnp.ndarray,
                 planet_radius: jnp.ndarray) -> jnp.ndarray:
    """Planets with orbital_radius + radius < ROTATION_RADIUS_LIMIT rotate."""
    dx = planet_x - CENTER
    dy = planet_y - CENTER
    orbital_radius = jnp.sqrt(dx * dx + dy * dy)
    return orbital_radius + planet_radius < ROTATION_RADIUS_LIMIT


def _compute_rotated_positions(initial_x: jnp.ndarray, initial_y: jnp.ndarray,
                                angular_velocity: jnp.ndarray, step: jnp.ndarray,
                                planet_radius: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Compute end-of-tick positions for all planets including rotation."""
    B, P = initial_x.shape
    dx = initial_x - CENTER
    dy = initial_y - CENTER
    orbital_radius = jnp.sqrt(dx * dx + dy * dy)
    rotating = orbital_radius + planet_radius < ROTATION_RADIUS_LIMIT

    initial_angle = jnp.arctan2(dy, dx)
    # step is [B], broadcast to [B, P]
    current_angle = initial_angle + angular_velocity[:, None] * step[:, None].astype(jnp.float32)

    new_x = CENTER + orbital_radius * jnp.cos(current_angle)
    new_y = CENTER + orbital_radius * jnp.sin(current_angle)

    # Non-rotating planets stay at initial position
    new_x = jnp.where(rotating, new_x, initial_x)
    new_y = jnp.where(rotating, new_y, initial_y)

    return new_x, new_y


def _comet_planet_mask(state: EnvState) -> jnp.ndarray:
    """Return [B, P] mask for planet ids belonging to any comet schedule."""
    ids = state.comet_planet_ids.reshape((state.comet_planet_ids.shape[0], -1))
    return jnp.any(state.planets_id[:, :, None] == ids[:, None, :], axis=-1)


def _cleanup_expired_comets(state: EnvState) -> EnvState:
    """Deactivate comet planets whose group path index has reached path length."""
    B, P = state.planets_active.shape
    G, C = state.comet_planet_ids.shape[1], state.comet_planet_ids.shape[2]
    expired_ids = jnp.full((B, G, C), -1, dtype=jnp.int32)
    new_comet_path_index = state.comet_path_index
    for g in range(G):
        group_ids = state.comet_planet_ids[:, g, :]  # [B, 4]
        group_len = jnp.max(state.comet_path_len[:, g, :], axis=-1)  # [B]
        expired = (state.comet_path_index[:, g] >= group_len) & (group_len > 0)
        expired_ids = expired_ids.at[:, g, :].set(
            jnp.where(expired[:, None], group_ids, -1)
        )
        new_comet_path_index = new_comet_path_index.at[:, g].set(
            jnp.where(expired, -3, new_comet_path_index[:, g])
        )

    flat_expired = expired_ids.reshape((B, -1))
    is_expired_planet = jnp.any(state.planets_id[:, :, None] == flat_expired[:, None, :], axis=-1)
    keep_active = state.planets_active & ~is_expired_planet

    return state._replace(
        planets_active=keep_active,
        planets_owner=jnp.where(is_expired_planet, -1, state.planets_owner),
        planets_id=jnp.where(is_expired_planet, -1, state.planets_id),
        planets_ships=jnp.where(is_expired_planet, 0.0, state.planets_ships),
        comet_path_index=new_comet_path_index,
    )


def _spawn_comets(state: EnvState) -> EnvState:
    """Spawn comet groups at official spawn steps with off-board placeholders."""
    B, P = state.planets_active.shape
    G, C = state.comet_planet_ids.shape[1], state.comet_planet_ids.shape[2]

    st = state
    for g in range(G):
        has_group = jnp.all(st.comet_planet_ids[:, g, :] >= 0, axis=-1)
        should_spawn = has_group & ((st.step + 1) == st.comet_spawn_step[:, g]) & (st.comet_path_index[:, g] == -2)

        empty_mask = ~st.planets_active
        empty_rank = jnp.cumsum(empty_mask.astype(jnp.int32), axis=-1) - 1

        p_id = st.planets_id
        p_owner = st.planets_owner
        p_x = st.planets_x
        p_y = st.planets_y
        p_radius = st.planets_radius
        p_ships = st.planets_ships
        p_prod = st.planets_production
        p_active = st.planets_active
        p_ix = st.planets_initial_x
        p_iy = st.planets_initial_y

        for c in range(C):
            slot_mask = empty_mask & (empty_rank == c)
            write = should_spawn[:, None] & slot_mask
            cid = st.comet_planet_ids[:, g, c][:, None]
            p_id = jnp.where(write, cid, p_id)
            p_owner = jnp.where(write, -1, p_owner)
            p_x = jnp.where(write, -99.0, p_x)
            p_y = jnp.where(write, -99.0, p_y)
            p_radius = jnp.where(write, COMET_RADIUS, p_radius)
            p_ships = jnp.where(write, st.comet_ships[:, g][:, None], p_ships)
            p_prod = jnp.where(write, COMET_PRODUCTION, p_prod)
            p_active = p_active | write
            p_ix = jnp.where(write, -99.0, p_ix)
            p_iy = jnp.where(write, -99.0, p_iy)

        new_idx = st.comet_path_index.at[:, g].set(
            jnp.where(should_spawn, -1, st.comet_path_index[:, g])
        )
        st = st._replace(
            planets_id=p_id,
            planets_owner=p_owner,
            planets_x=p_x,
            planets_y=p_y,
            planets_radius=p_radius,
            planets_ships=p_ships,
            planets_production=p_prod,
            planets_active=p_active,
            planets_initial_x=p_ix,
            planets_initial_y=p_iy,
            comet_path_index=new_idx,
        )
    return st


def _advance_comets(
    state: EnvState,
    planet_paths_x: jnp.ndarray,
    planet_paths_y: jnp.ndarray,
    check_collision: jnp.ndarray,
) -> tuple[EnvState, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Advance active comets and update planet path end positions."""
    B, P = state.planets_active.shape
    G, C = state.comet_planet_ids.shape[1], state.comet_planet_ids.shape[2]

    p_new_x = planet_paths_x
    p_new_y = planet_paths_y
    check = check_collision
    new_idx = state.comet_path_index

    for g in range(G):
        active_or_spawned = state.comet_path_index[:, g] >= -1
        idx = state.comet_path_index[:, g] + 1
        new_idx = new_idx.at[:, g].set(jnp.where(active_or_spawned, idx, state.comet_path_index[:, g]))
        first_place = active_or_spawned & (state.comet_path_index[:, g] < 0)

        for c in range(C):
            cid = state.comet_planet_ids[:, g, c]  # [B]
            match = (state.planets_id == cid[:, None]) & state.planets_active
            path_len = state.comet_path_len[:, g, c]
            in_path = active_or_spawned & (idx < path_len) & (path_len > 0)
            safe_idx = jnp.clip(idx, 0, DEFAULT_MAX_COMET_PATH - 1)
            bx = state.comet_path_x[jnp.arange(B), g, c, safe_idx]
            by = state.comet_path_y[jnp.arange(B), g, c, safe_idx]
            p_new_x = jnp.where(match & in_path[:, None], bx[:, None], p_new_x)
            p_new_y = jnp.where(match & in_path[:, None], by[:, None], p_new_y)
            check = jnp.where(match & first_place[:, None], False, check)

    return state._replace(comet_path_index=new_idx), p_new_x, p_new_y, check


# ── Swept-Pair Collision ────────────────────────────────────────────────

def _swept_pair_hit(
    a_start: jnp.ndarray, a_end: jnp.ndarray,
    p_start: jnp.ndarray, p_end: jnp.ndarray,
    radius: float,
) -> jnp.ndarray:
    """True if fleet moving a_start→a_end comes within `radius` of planet moving p_start→p_end.

    All inputs are [B, F, P, 2] or broadcast-compatible.
    Returns [B, F, P] bool.
    """
    d0x = a_start[..., 0] - p_start[..., 0]
    d0y = a_start[..., 1] - p_start[..., 1]
    dvx = (a_end[..., 0] - a_start[..., 0]) - (p_end[..., 0] - p_start[..., 0])
    dvy = (a_end[..., 1] - a_start[..., 1]) - (p_end[..., 1] - p_start[..., 1])

    a = dvx * dvx + dvy * dvy
    b = 2.0 * (d0x * dvx + d0y * dvy)
    c = d0x * d0x + d0y * d0y - radius * radius

    # Near-zero a means parallel paths — check initial distance
    parallel = a < 1e-12
    hit_parallel = c <= 0.0

    # Quadratic solution
    disc = b * b - 4.0 * a * c
    no_hit = disc < 0.0
    sq = jnp.sqrt(jnp.maximum(disc, 0.0))
    t1 = (-b - sq) / (2.0 * a)
    t2 = (-b + sq) / (2.0 * a)
    hit_quadratic = (t2 >= 0.0) & (t1 <= 1.0)

    hit = jnp.where(parallel, hit_parallel, ~no_hit & hit_quadratic)
    return hit


def _point_to_segment_distance(pt_x, pt_y, seg_start_x, seg_start_y,
                                 seg_end_x, seg_end_y) -> jnp.ndarray:
    """Minimum distance from point (pt_x, pt_y) to line segment."""
    sx = seg_start_x
    sy = seg_start_y
    ex = seg_end_x
    ey = seg_end_y
    px = pt_x
    py = pt_y

    seg_len_sq = (sx - ex) ** 2 + (sy - ey) ** 2
    zero_len = seg_len_sq < 1e-12

    proj = ((px - sx) * (ex - sx) + (py - sy) * (ey - sy)) / jnp.maximum(seg_len_sq, 1e-12)
    proj = jnp.clip(proj, 0.0, 1.0)
    cx = sx + proj * (ex - sx)
    cy = sy + proj * (ey - sy)

    dist_seg = jnp.sqrt((px - cx) ** 2 + (py - cy) ** 2)
    dist_direct = jnp.sqrt((px - sx) ** 2 + (py - sy) ** 2)
    return jnp.where(zero_len, dist_direct, dist_seg)


# ── Main step ───────────────────────────────────────────────────────────

def _process_launches(state: EnvState, actions: jnp.ndarray,
                       player: int) -> EnvState:
    """Apply fleet launches for one player.

    Args:
        state: current EnvState
        actions: [B, M, 3] — (from_planet_id, angle, ships)
        player: 0 or 1

    Returns:
        state with ships deducted and fleets created
    """
    B, P = state.planets_active.shape
    F = state.fleets_active.shape[1]
    M = actions.shape[1]

    # For each action, find which planet it targets
    # actions: [B, M, 3] — (from_id, angle, ships)
    from_id = actions[..., 0].astype(jnp.int32)  # [B, M]
    angle = actions[..., 1]                       # [B, M]
    ships = actions[..., 2]                       # [B, M]

    # Match planet by ID: [B, M, P]
    planet_match = (state.planets_id[:, None, :] == from_id[..., None]) & state.planets_active[:, None, :]

    # Get planet properties for matched planet
    # Use sum to extract (at most one match per action)
    def _extract(match, values):
        return jnp.sum(match.astype(jnp.float32) * values[:, None, :], axis=-1)  # [B, M]

    p_owner = _extract(planet_match, state.planets_owner.astype(jnp.float32)).astype(jnp.int32)
    p_ships = _extract(planet_match, state.planets_ships)
    p_x = _extract(planet_match, state.planets_x)
    p_y = _extract(planet_match, state.planets_y)
    p_radius = _extract(planet_match, state.planets_radius)
    p_found = jnp.any(planet_match, axis=-1)  # [B, M]

    # Validate action
    valid = p_found & (p_owner == player) & (p_ships >= ships) & (ships > 0)  # [B, M]

    # Process actions sequentially to handle multiple actions from same planet
    # Use scan over M actions
    def _scan_fn(st, m_idx):
        v = valid[:, m_idx]  # [B]
        sid = from_id[:, m_idx]  # [B]
        ang = angle[:, m_idx]  # [B]
        shp = ships[:, m_idx]  # [B]

        # Refind planet (ships may have changed from previous action)
        pm = (st.planets_id == sid[:, None]) & st.planets_active  # [B, P]
        p_idx = jnp.argmax(pm.astype(jnp.int32), axis=-1)  # [B]
        cur_ships = st.planets_ships[jnp.arange(B), p_idx]
        cur_valid = v & (cur_ships >= shp) & (shp > 0)

        # Deduct ships
        new_ships_val = jnp.where(cur_valid, cur_ships - shp, cur_ships)
        new_planets_ships = st.planets_ships.at[jnp.arange(B), p_idx].set(new_ships_val)

        # Create fleet (find empty slot)
        empty_slot = jnp.argmax(~st.fleets_active.astype(jnp.int32), axis=-1)  # [B]
        fleet_slot_valid = cur_valid

        # Fleet start position
        px = st.planets_x[jnp.arange(B), p_idx]
        py_planet = st.planets_y[jnp.arange(B), p_idx]
        pr = st.planets_radius[jnp.arange(B), p_idx]
        start_x = px + jnp.cos(ang) * (pr + PLANET_LAUNCH_RADIUS_OFFSET)
        start_y = py_planet + jnp.sin(ang) * (pr + PLANET_LAUNCH_RADIUS_OFFSET)

        # Write fleet (only if valid and slot exists)
        write = fleet_slot_valid
        new_fleets_owner = st.fleets_owner.at[jnp.arange(B), empty_slot].set(
            jnp.where(write, player, st.fleets_owner[jnp.arange(B), empty_slot]))
        new_fleets_x = st.fleets_x.at[jnp.arange(B), empty_slot].set(
            jnp.where(write, start_x, st.fleets_x[jnp.arange(B), empty_slot]))
        new_fleets_y = st.fleets_y.at[jnp.arange(B), empty_slot].set(
            jnp.where(write, start_y, st.fleets_y[jnp.arange(B), empty_slot]))
        new_fleets_angle = st.fleets_angle.at[jnp.arange(B), empty_slot].set(
            jnp.where(write, ang, st.fleets_angle[jnp.arange(B), empty_slot]))
        new_fleets_ships = st.fleets_ships.at[jnp.arange(B), empty_slot].set(
            jnp.where(write, shp, st.fleets_ships[jnp.arange(B), empty_slot]))
        new_fleets_from = st.fleets_from_planet.at[jnp.arange(B), empty_slot].set(
            jnp.where(write, sid, st.fleets_from_planet[jnp.arange(B), empty_slot]))
        new_fleets_id_val = st.fleets_id.at[jnp.arange(B), empty_slot].set(
            jnp.where(write, st.next_fleet_id, st.fleets_id[jnp.arange(B), empty_slot]))
        new_fleets_active = st.fleets_active.at[jnp.arange(B), empty_slot].set(
            jnp.where(write, True, st.fleets_active[jnp.arange(B), empty_slot]))

        new_next_id = jnp.where(write, st.next_fleet_id + 1, st.next_fleet_id)

        new_st = st._replace(
            planets_ships=new_planets_ships,
            fleets_owner=new_fleets_owner,
            fleets_x=new_fleets_x,
            fleets_y=new_fleets_y,
            fleets_angle=new_fleets_angle,
            fleets_ships=new_fleets_ships,
            fleets_from_planet=new_fleets_from,
            fleets_id=new_fleets_id_val,
            fleets_active=new_fleets_active,
            next_fleet_id=new_next_id,
        )
        return new_st, None

    state, _ = jax.lax.scan(_scan_fn, state, jnp.arange(M))
    return state


def _production(state: EnvState) -> EnvState:
    """Add production to owned planets."""
    owned = state.planets_owner != -1
    new_ships = state.planets_ships + state.planets_production * owned.astype(jnp.float32)
    return state._replace(planets_ships=new_ships)


def _move_fleets(
    state: EnvState,
    planet_old_x: jnp.ndarray,
    planet_old_y: jnp.ndarray,
    planet_new_x: jnp.ndarray,
    planet_new_y: jnp.ndarray,
    planet_check_collision: jnp.ndarray | None = None,
) -> tuple[EnvState, jnp.ndarray]:
    """Move all active fleets with swept-pair collision detection.

    Returns:
        updated_state: with fleets moved, destroyed fleets removed
        combat_matrix: [B, F, P] bool — which fleet hit which planet
    """
    B, F = state.fleets_active.shape
    P = state.planets_active.shape[1]

    active_f = state.fleets_active  # [B, F]
    old_fx = state.fleets_x        # [B, F]
    old_fy = state.fleets_y        # [B, F]
    f_angle = state.fleets_angle   # [B, F]
    f_ships = state.fleets_ships   # [B, F]
    max_speed = state.max_ship_speed  # [B]

    # Compute speed per fleet [B, F]
    speed = _fleet_speed(f_ships, DEFAULT_MAX_SHIP_SPEED)  # [B, F] (using constant for vmappability)

    # New fleet positions
    new_fx = old_fx + jnp.cos(f_angle) * speed
    new_fy = old_fy + jnp.sin(f_angle) * speed

    # Swept-pair collision with each planet
    # Broadcast fleet old/new positions to [B, F, 1, 2] and planet old/new to [B, 1, P, 2]
    fa_start = jnp.stack([old_fx, old_fy], axis=-1)[:, :, None, :]     # [B, F, 1, 2]
    fa_end   = jnp.stack([new_fx, new_fy], axis=-1)[:, :, None, :]     # [B, F, 1, 2]
    fp_start = jnp.stack([planet_old_x, planet_old_y], axis=-1)[:, None, :, :]  # [B, 1, P, 2]
    fp_end   = jnp.stack([planet_new_x, planet_new_y], axis=-1)[:, None, :, :]  # [B, 1, P, 2]
    p_radius = state.planets_radius[:, None, :]  # [B, 1, P]

    # Hit detection: [B, F, P]
    planet_hit = _swept_pair_hit(fa_start, fa_end, fp_start, fp_end, p_radius)
    # Also check planet is active
    planet_hit = planet_hit & state.planets_active[:, None, :]  # [B, F, P]
    if planet_check_collision is not None:
        planet_hit = planet_hit & planet_check_collision[:, None, :]
    # Only active fleets can hit
    planet_hit = planet_hit & active_f[:, :, None]  # [B, F, P]

    # Any hit for each fleet?
    any_planet_hit = jnp.any(planet_hit, axis=-1)  # [B, F]

    # Check out-of-bounds
    out_of_bounds = (
        (new_fx < 0.0) | (new_fx > BOARD_SIZE) |
        (new_fy < 0.0) | (new_fy > BOARD_SIZE)
    )  # [B, F]

    # Check sun crossing (for fleets not hitting planets)
    sun_hit = _point_to_segment_distance(
        CENTER, CENTER, old_fx, old_fy, new_fx, new_fy
    ) < SUN_RADIUS  # [B, F]

    # Fleet is destroyed if: hits planet OR out of bounds OR hits sun
    destroyed = any_planet_hit | out_of_bounds | sun_hit  # [B, F]
    destroyed = destroyed & active_f  # only active fleets can be destroyed

    # Update fleet positions (only for surviving fleets)
    keep = ~destroyed
    new_fx_final = jnp.where(keep, new_fx, old_fx)
    new_fy_final = jnp.where(keep, new_fy, old_fy)

    # Mark destroyed fleets as inactive
    new_active = active_f & ~destroyed

    # Combat matrix: which fleet-planet pairs have combat
    combat_matrix = planet_hit  # [B, F, P]

    new_state = state._replace(
        fleets_x=new_fx_final,
        fleets_y=new_fy_final,
        fleets_active=new_active,
    )
    return new_state, combat_matrix


def _resolve_combat(state: EnvState, combat_matrix: jnp.ndarray) -> EnvState:
    """Resolve combat at each planet: all arriving fleets fight, survivor(s) applied.

    combat_matrix: [B, F, P] bool — which fleet hit which planet
    """
    B, F, P = combat_matrix.shape

    f_owner = state.fleets_owner  # [B, F]
    f_ships = state.fleets_ships  # [B, F]

    # Ships per player per planet from arriving fleets
    # Player 0 ships: sum over F where owner==0 and hit
    p0_mask = (f_owner == 0)[:, :, None] & combat_matrix  # [B, F, P]
    p1_mask = (f_owner == 1)[:, :, None] & combat_matrix

    p0_ships = jnp.sum(p0_mask.astype(jnp.float32) * f_ships[:, :, None], axis=1)  # [B, P]
    p1_ships = jnp.sum(p1_mask.astype(jnp.float32) * f_ships[:, :, None], axis=1)  # [B, P]

    # Determine survivor per planet
    # survivor_owner: -1=no combat/no survivor, 0=p0 wins, 1=p1 wins
    # survivor_ships: 0 if no combat, p0_total - p1_total (or reverse)
    p0_wins = p0_ships > p1_ships
    p1_wins = p1_ships > p0_ships
    tie = p0_ships == p1_ships

    has_combat = (p0_ships + p1_ships) > 0.0  # [B, P]

    survivor_ships = jnp.where(
        p0_wins, p0_ships - p1_ships,
        jnp.where(p1_wins, p1_ships - p0_ships, 0.0)
    )
    # Tie with ships: mutual destruction (survivor_ships = 0, owner = -1)
    survivor_owner = jnp.where(
        p0_wins, 0,
        jnp.where(p1_wins, 1, -1)
    )
    # Tie with ships means no owner change
    survivor_owner = jnp.where(has_combat & tie & (survivor_ships == 0.0), -1, survivor_owner)

    # Apply survivor to planet
    p_owner = state.planets_owner  # [B, P]
    p_ships = state.planets_ships  # [B, P]

    # Case 1: planet owner == survivor_owner → reinforce
    reinforce = (p_owner == survivor_owner) & has_combat & (survivor_ships > 0.0)
    new_ships_reinforce = p_ships + survivor_ships

    # Case 2: planet owner != survivor_owner → attack
    attack = (p_owner != survivor_owner) & has_combat & (survivor_ships > 0.0)
    remaining = p_ships - survivor_ships
    captured = remaining < 0.0

    # Apply attack: if captured, owner changes, ships = abs(remaining)
    new_ships = jnp.where(
        reinforce, new_ships_reinforce,
        jnp.where(attack & ~captured, remaining,
                  jnp.where(attack & captured, jnp.abs(remaining), p_ships))
    )
    new_owner = jnp.where(
        attack & captured, survivor_owner, p_owner
    )

    new_state = state._replace(
        planets_ships=new_ships,
        planets_owner=new_owner,
    )
    return new_state


def _check_terminal(state: EnvState) -> EnvState:
    """Check terminal condition: step >= episode_steps-2 OR <=1 player alive."""
    B, P = state.planets_active.shape
    F = state.fleets_active.shape[1]

    step = state.step
    episode_steps = state.episode_steps

    # Players alive = players with planets OR fleets
    p_active = state.planets_active  # [B, P]
    p_owner = state.planets_owner   # [B, P]
    f_active = state.fleets_active  # [B, F]
    f_owner = state.fleets_owner    # [B, F]

    p0_alive_p = jnp.any(p_active & (p_owner == 0), axis=-1)  # [B]
    p1_alive_p = jnp.any(p_active & (p_owner == 1), axis=-1)
    p0_alive_f = jnp.any(f_active & (f_owner == 0), axis=-1)
    p1_alive_f = jnp.any(f_active & (f_owner == 1), axis=-1)

    p0_alive = p0_alive_p | p0_alive_f
    p1_alive = p1_alive_p | p1_alive_f
    n_alive = p0_alive.astype(jnp.int32) + p1_alive.astype(jnp.int32)

    # Terminal conditions
    step_exceeded = step >= episode_steps - 2
    one_left = n_alive <= 1
    done = step_exceeded | one_left

    # Compute winner
    p0_score = (jnp.sum(p_active.astype(jnp.float32) * (p_owner == 0).astype(jnp.float32) * state.planets_ships, axis=-1) +
                jnp.sum(f_active.astype(jnp.float32) * (f_owner == 0).astype(jnp.float32) * state.fleets_ships, axis=-1))
    p1_score = (jnp.sum(p_active.astype(jnp.float32) * (p_owner == 1).astype(jnp.float32) * state.planets_ships, axis=-1) +
                jnp.sum(f_active.astype(jnp.float32) * (f_owner == 1).astype(jnp.float32) * state.fleets_ships, axis=-1))

    p0_wins = p0_score > p1_score
    p1_wins = p1_score > p0_score
    draw_game = (p0_score == p1_score) | (jnp.maximum(p0_score, p1_score) == 0.0)

    winner = jnp.where(done & p0_wins, 0,
                       jnp.where(done & p1_wins, 1,
                                 jnp.where(done & draw_game, -1, -2)))

    return state._replace(done=done, winner=winner)


def _advance_step(state: EnvState) -> EnvState:
    """Increment step counter for non-done envs."""
    new_step = jnp.where(state.done, state.step, state.step + 1)
    return state._replace(step=new_step)


# ── Public API ──────────────────────────────────────────────────────────

@partial(jax.jit, static_argnames=('max_planets', 'max_fleets', 'max_actions'))
def step_batched(
    state: EnvState,
    actions_p0: jnp.ndarray,   # [B, M, 3]
    actions_p1: jnp.ndarray,   # [B, M, 3]
    *,
    max_planets: int = DEFAULT_MAX_PLANETS,
    max_fleets: int = DEFAULT_MAX_FLEETS,
    max_actions: int = DEFAULT_MAX_ACTIONS,
) -> EnvState:
    """Execute one game step for all batches.

    Args:
        state: EnvState with batch dim [B]
        actions_p0: [B, M, 3] — (from_planet_id, angle, ships) for player 0
        actions_p1: [B, M, 3] — same for player 1

    Returns:
        new_state after one step (production, movement, combat, terminal check)
    """
    # Skip if already done
    def _do_step(s):
        # -2. Remove expired comet placeholders before fleet launch.
        s = _cleanup_expired_comets(s)

        # -1. Spawn official comet groups before fleet launch. They appear
        # off-board and are first placed during planet movement below.
        s = _spawn_comets(s)

        # 0. Process fleet launches
        s = _process_launches(s, actions_p0, player=0)
        s = _process_launches(s, actions_p1, player=1)

        # 1. Production
        s = _production(s)

        # 2. Compute planet end-of-tick positions
        p_new_x, p_new_y = _compute_rotated_positions(
            s.planets_initial_x, s.planets_initial_y,
            s.angular_velocity, s.step,
            s.planets_radius,
        )
        comet_mask = _comet_planet_mask(s)
        p_new_x = jnp.where(comet_mask, s.planets_x, p_new_x)
        p_new_y = jnp.where(comet_mask, s.planets_y, p_new_y)
        planet_check_collision = s.planets_active

        # 2b. Advance active comet paths.
        s, p_new_x, p_new_y, planet_check_collision = _advance_comets(
            s, p_new_x, p_new_y, planet_check_collision
        )

        # 3. Fleet movement
        s, combat_matrix = _move_fleets(
            s, s.planets_x, s.planets_y, p_new_x, p_new_y,
            planet_check_collision,
        )

        # Apply planet positions
        s = s._replace(planets_x=p_new_x, planets_y=p_new_y)

        # Remove comets that expired on this advancement before combat,
        # matching the official interpreter.
        s = _cleanup_expired_comets(s)
        combat_matrix = combat_matrix & s.planets_active[:, None, :]

        # 4. Combat
        s = _resolve_combat(s, combat_matrix)

        # 5. Terminal check
        s = _check_terminal(s)

        # 6. Advance step
        s = _advance_step(s)

        return s

    new_state = jax.lax.cond(
        jnp.all(state.done),
        lambda s: s,
        _do_step,
        state,
    )
    return new_state


def get_observation(state: EnvState) -> dict:
    """Extract observation dict in Kaggle format for a single batch element.

    Returns numpy arrays compatible with existing Python feature encoder.
    """
    b = 0  # single batch
    n_planets = int(state.planets_active[b].sum())
    n_fleets = int(state.fleets_active[b].sum())

    planets = []
    for i in range(n_planets):
        planets.append([
            int(state.planets_id[b, i]),
            int(state.planets_owner[b, i]),
            float(state.planets_x[b, i]),
            float(state.planets_y[b, i]),
            float(state.planets_radius[b, i]),
            int(state.planets_ships[b, i]),
            int(state.planets_production[b, i]),
        ])

    fleets = []
    for i in range(n_fleets):
        if state.fleets_active[b, i]:
            fleets.append([
                int(state.fleets_id[b, i]),
                int(state.fleets_owner[b, i]),
                float(state.fleets_x[b, i]),
                float(state.fleets_y[b, i]),
                float(state.fleets_angle[b, i]),
                int(state.fleets_from_planet[b, i]),
                int(state.fleets_ships[b, i]),
            ])

    return {
        "player": 0,
        "step": int(state.step[b]),
        "planets": planets,
        "fleets": fleets,
        "angular_velocity": float(state.angular_velocity[b]),
        "done": bool(state.done[b]),
        "winner": int(state.winner[b]),
    }
