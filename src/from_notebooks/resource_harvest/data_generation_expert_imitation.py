"""
Orbit Wars - Expert Dataset Generator for Imitation Learning
================================================================
Extracted from: fedorbaart/data-generation-expert-imitation-for-rl (Kernel 7)

Generates a high-quality dataset of expert decisions by:
  - Running self-play competitions using an existing expert agent.
  - Resolving continuous launch angles back to discrete target planet IDs
    via physics-based trajectory simulation.
  - Balancing active vs. passive turns (5% passive retained) to prevent
    neural network bias toward inaction.
  - Storing observation/action pairs in efficient Parquet format.

Usage:
    submission_path = '/path/to/submission.py'
    data = run_gen(submission_path)          # returns list of dicts
    df = pd.DataFrame(data)
    df.to_parquet('imitation_data.parquet', index=False, compression='snappy')

    test_resolution(submission_path)         # quick verification
"""

import importlib.util
import json
import math
import os

import numpy as np
import pandas as pd
from kaggle_environments import make


# ---------------------------------------------------------------------------
# 1. Trajectory Resolver  (Inverse Targeting)
# ---------------------------------------------------------------------------

def resolve_target(sid, ang, ships, planets, v_ang):
    """
    High-Fidelity Trajectory Resolver.

    Maps a continuous launch angle back to a discrete Target Planet ID by
    simulating the actual physics of the Orbit Wars engine.

    Physics details
    ---------------
    1. Ships move at constant speed: min(1.0 + ships // 20, 6.0).
    2. Planets rotate around the centre (50, 50) based on angular_velocity.
    3. Collision occurs when distance(ship, planet) < planet_radius + tolerance.

    Parameters
    ----------
    sid : int
        Source planet ID where ships originated.
    ang : float
        Launch angle in radians.
    ships : int
        Ship count (determines fleet velocity).
    planets : list
        Current environment planet state.
    v_ang : float
        System angular velocity (radians per turn).

    Returns
    -------
    int
        The ID of the planet hit by the fleet, or -1 if no hit detected.
    """
    # 1. Locate source planet position safely
    s = next((p for p in planets if p[0] == sid), None)
    if not s:
        return -1

    fx, fy = s[2], s[3]  # initial fleet position (planet centre)
    dx, dy = math.cos(ang), math.sin(ang)
    speed = min(1.0 + ships // 20, 6.0)

    # 2. Iterative step-by-step simulation (up to 250 turns)
    for t in range(1, 251):
        fx += dx * speed
        fy += dy * speed

        for p in planets:
            if p[0] == sid:
                continue

            px, py, pr = p[2] - 50, p[3] - 50, p[4]
            r_orb = math.hypot(px, py)

            if r_orb + pr >= 50:
                # Stationary / outer planets do not rotate
                tx, ty = p[2], p[3]
            else:
                # Circular orbital prediction
                a_t = math.atan2(py, px) + (v_ang * t)
                tx = 50 + r_orb * math.cos(a_t)
                ty = 50 + r_orb * math.sin(a_t)

            # 3. Collision detection (2.0 tolerance for engine float precision)
            if math.hypot(fx - tx, fy - ty) < pr + 2.0:
                return p[0]

    return -1


# ---------------------------------------------------------------------------
# 2. Verifier
# ---------------------------------------------------------------------------

def test_resolution(submission_path, num_actions=10):
    """
    Quick verification that the trajectory resolver correctly identifies
    the expert's intended targets over a handful of game turns.

    Parameters
    ----------
    submission_path : str
        Path to the submission.py file.
    num_actions : int
        Number of actions to capture before stopping.
    """
    print(f"--- Verifying Resolver with {os.path.basename(submission_path)} ---")
    spec = importlib.util.spec_from_file_location("test_agent", submission_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    agent = mod.agent

    env = make("orbit_wars")
    obs_list = env.reset(2)
    hits, total = 0, 0

    while total < num_actions:
        moves_list = []
        for i in range(2):
            p_obs = obs_list[i].observation
            moves = agent(p_obs)
            moves_list.append(moves)
            for sid, ang, ships in (moves or []):
                total += 1
                tid = resolve_target(sid, ang, ships,
                                     p_obs["planets"], p_obs["angular_velocity"])
                status = "OK" if tid != -1 else "MISS"
                print(f"  Action {total}: Source {sid} -> Target {tid} [{status}]")
                if tid != -1:
                    hits += 1

        obs_list = env.step(moves_list)
        if all(o.status != "ACTIVE" for o in obs_list):
            break

    if total > 0:
        print(f"\nFinal Verification: {hits}/{total} resolved "
              f"({(hits / total) * 100:.1f}%)")
    else:
        print("\nNo actions taken by agent to verify.")


# ---------------------------------------------------------------------------
# 3. Dataset Generator  (Trajectory Harvester)
# ---------------------------------------------------------------------------

def run_gen(submission_path, configs=None):
    """
    Generate a balanced imitation dataset via expert self-play.

    Parameters
    ----------
    submission_path : str
        Path to submission.py containing an ``agent`` function.
    configs : list of (players, episodes) | None
        Match configurations.  Default: [(2, 100), (4, 50)].

    Returns
    -------
    list[dict]
        Each dict has keys: step, players, player_id, obs_json, acts_json.
    """
    if configs is None:
        configs = [(2, 100), (4, 50)]

    data = []
    spec = importlib.util.spec_from_file_location("submission", submission_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    agent_fn = mod.agent

    for players, episodes in configs:
        env = make("orbit_wars")
        for _ in range(episodes):
            env.run([agent_fn] * players)

            for step_idx, states in enumerate(env.steps):
                if step_idx == 0:
                    continue

                for p_id in range(players):
                    obs = states[p_id]["observation"]
                    act = states[p_id]["action"]

                    # Data balancing: 95 % drop on idle steps
                    if not act and np.random.rand() > 0.05:
                        continue

                    v_ang = obs.get("angular_velocity", 0)
                    resolved = []
                    for sid, a, s in (act or []):
                        tid = resolve_target(sid, a, s, obs["planets"], v_ang)
                        if tid != -1:
                            resolved.append([sid, tid, int(s)])

                    data.append({
                        "step": obs.get("step", step_idx),
                        "players": players,
                        "player_id": p_id,
                        "obs_json": json.dumps(obs),
                        "acts_json": json.dumps(resolved),
                    })

    return data


# ---------------------------------------------------------------------------
# Notebook entry point (used in the original Kaggle notebook)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Example usage path -- update for your environment
    submission_path = "/kaggle/input/notebooks/pilkwang/orbit-wars-structured-baseline/submission.py"
    test_resolution(submission_path)
    obs_actions = run_gen(submission_path)
    df = pd.DataFrame(obs_actions)
    df.to_parquet("imitation_data.parquet", index=False, compression="snappy")
    print("Dataset saved to imitation_data.parquet")
    print(df.head())
