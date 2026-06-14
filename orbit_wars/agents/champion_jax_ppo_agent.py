"""Kaggle agent wrapper for JAX PPO checkpoints.

Loads a JAX PPO policy checkpoint and produces Kaggle-format actions.
Set CHAMPION_JAX_CKPT env var to point to the checkpoint.
"""
from __future__ import annotations
import math, os, pickle, sys
from pathlib import Path
import jax, jax.numpy as jnp, numpy as np

ROOT = os.environ.get("ORBIT_WARS_ROOT", str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, ROOT); sys.path.insert(0, f"{ROOT}/src")

from src.jax_rl.policy import sample_actions, topk_actions, _get_num_slots, FRAC_BINS
from src.jax_env.orbit_wars_jax import init_state_from_python

DEFAULT_CKPT = os.path.join(ROOT, "checkpoints/champion_jax/gate1_bcscaled_shaped_best_wr071.pkl")
DECODE_MODE = os.environ.get("CHAMPION_JAX_DECODE", "sample")  # sample | top2 | top3 | adaptive
TOP_K = int(os.environ.get("CHAMPION_JAX_TOP_K", "2"))
_PARAMS = None


def _load():
    global _PARAMS
    if _PARAMS is not None:
        return
    ckpt = os.environ.get("CHAMPION_JAX_CKPT", DEFAULT_CKPT)
    with open(ckpt, "rb") as f:
        _PARAMS = pickle.load(f)


# Force import-time JIT warmup so subprocess doesn't timeout on first step
def _warmup():
    _load()
    import jax
    wp = [[0,-1,50,50,5,50,3],[1,0,70,70,5,50,3],[2,1,30,30,5,50,3]]
    ds = init_state_from_python(wp, [], step=0, angular_velocity=0.035, next_fleet_id=0,
        episode_seed=0, initial_planets_list=wp, comet_speed=4.0, episode_steps=300, batch_size=1)
    _ = sample_actions(_PARAMS, ds, 0, jax.random.PRNGKey(0))
    _ = sample_actions(_PARAMS, ds, 1, jax.random.PRNGKey(1))
    # Warmup topk_actions for all decode modes
    for k in [1, 2, 3]:
        _ = topk_actions(_PARAMS, ds, 0, top_k=k)
        _ = topk_actions(_PARAMS, ds, 0, adaptive=True)


# Eager warmup at import time — prevents JIT timeout in Kaggle subprocess
try:
    _warmup()
except Exception:
    pass  # fail silently if import environment isn't ready (e.g., no GPU)
    with open(ckpt, "rb") as f:
        _PARAMS = pickle.load(f)
    # JIT warmup: compile sample_actions before first Kaggle step
    import jax
    _warmup_planets = [[0,-1,50,50,5,50,3],[1,0,70,70,5,50,3],[2,1,30,30,5,50,3]]
    dummy_state = init_state_from_python(
        _warmup_planets, [], step=0, angular_velocity=0.035, next_fleet_id=0,
        episode_seed=0, initial_planets_list=_warmup_planets,
        comet_speed=4.0, episode_steps=300, batch_size=1,
    )
    _ = sample_actions(_PARAMS, dummy_state, 0, jax.random.PRNGKey(0))
    _ = sample_actions(_PARAMS, dummy_state, 1, jax.random.PRNGKey(1))


def agent(obs, config=None):
    _load()
    try:
        planets = [list(p) for p in obs.get("planets", [])]
        fleets = [list(f) for f in obs.get("fleets", obs.get("expeditions", []))]
        player = int(obs.get("player", 0))
        step = int(obs.get("step", 0))
        episode_steps = int(getattr(config, "episodeSteps", 500) if config is not None else 500)

        state = init_state_from_python(
            planets, fleets,
            step=step, angular_velocity=obs.get("angular_velocity", 0.035),
            next_fleet_id=obs.get("next_fleet_id", len(fleets)),
            episode_seed=int(obs.get("seed", 0)) if "seed" in obs else 0,
            initial_planets_list=[list(p) for p in obs.get("initial_planets", planets)],
            comet_speed=4.0, episode_steps=episode_steps, batch_size=1,
        )

        if DECODE_MODE == "sample":
            key = jax.random.PRNGKey(step * 1000 + player * 7919)
            actions, lp, val, ent, info = sample_actions(_PARAMS, state, player, key)
        elif DECODE_MODE == "adaptive":
            actions = topk_actions(_PARAMS, state, player, adaptive=True)
        else:
            # "top2", "top3", or any other value → use fixed TOP_K
            k = int(DECODE_MODE[3:]) if DECODE_MODE.startswith("top") else TOP_K
            actions = topk_actions(_PARAMS, state, player, top_k=k)
        S = actions.shape[1]

        out = []
        seen_src = set()
        for s in range(S):
            a = actions[0, s]
            from_id = int(a[0])
            if from_id < 0 or from_id in seen_src:
                continue
            angle = float(a[1])
            ships = float(a[2])
            if ships < 1.0:
                continue
            out.append([from_id, angle, ships])
            seen_src.add(from_id)

        return out
    except Exception:
        return []
