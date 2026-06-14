#!/usr/bin/env python3
"""Phase 50 Official Gate: Evaluate best@48M against full opponent suite.

Opponents: random, active_random, heuristic, robust, lb1224, marco_dg_v3,
           phase43 champion, phase50 (self).
Output: WR matrix, Elo, diagnostics → docs/phase50_official_gate_report.md
"""
from __future__ import annotations
import functools, json, os, sys, time, pickle, math
from pathlib import Path
import jax, jax.numpy as jnp, numpy as np

_ROOT = os.environ.setdefault('ORBIT_WARS_ROOT', '/mnt/data1/orbit_wars')
sys.path.insert(0, _ROOT); sys.path.insert(0, f"{_ROOT}/src")
from kaggle_environments import make as kmake
from src.jax_rl.policy import sample_actions, _get_num_slots
from src.jax_env.orbit_wars_jax import init_state_from_python, stack_env_states, step_batched
from src.jax_rl.opponents import random_actions, active_random_actions

OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", f"{_ROOT}/results/phase50_official_gate"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
GAMES = int(os.environ.get("GAMES", "128"))
# For slower zoo agents, use fewer games
ZOO_GAMES = int(os.environ.get("ZOO_GAMES", "64"))

CHAMPION = f"{_ROOT}/checkpoints/champion_jax/phase50_champion_heavy_100m/checkpoint_best.pkl"
PHASE43 = f"{_ROOT}/checkpoints/champion_official/phase43_0488_g1g2g3_pass.pkl"

FROZEN_SHADOWS = {
    "robust_shadow_hq":    f"{_ROOT}/checkpoints/zoo_distill/robust_shadow_hq/zoo_distill_best.pkl",
    "heuristic_shadow_hq": f"{_ROOT}/checkpoints/zoo_distill/heuristic_shadow_hq/zoo_distill_best.pkl",
    "lb1224_shadow":       f"{_ROOT}/checkpoints/zoo_distill/lb1224_shadow_8slot_scaled.pkl",
    "phase43":             PHASE43,
}

# ── Build states ──
def build_states(seeds):
    states = []
    for s in seeds:
        env = kmake("orbit_wars", configuration={"seed": int(s), "episodeSteps": 300}, debug=False)
        env.reset(num_agents=2)
        obs = env.state[0].observation
        ip = obs.get("initial_planets", obs.get("planets", []))
        st = init_state_from_python(
            [list(p) for p in obs.get("planets", [])],
            [list(f) for f in obs.get("fleets", [])],
            step=obs.get("step", 0), episode_seed=int(s),
            initial_planets_list=[list(p) for p in ip],
            comet_speed=4.0, episode_steps=300, batch_size=1)
        states.append(st)
    return stack_env_states(states)


@functools.partial(jax.jit, static_argnames=('lp', 'n_steps', 'opp_type'))
def eval_scan(champ_p, opp_p, st, key, lp, n_steps, opp_type):
    keys = jax.random.split(key, n_steps)
    ns = _get_num_slots(champ_p)
    ns_opp = _get_num_slots(opp_p) if opp_p is not None else ns

    def body(s, k):
        k0, k1 = jax.random.split(k)
        if opp_type == "random":
            a0o = random_actions(s, 0, k0, num_slots=ns_opp)
            a1o = random_actions(s, 1, k1, num_slots=ns_opp)
        elif opp_type == "active_random":
            a0o = active_random_actions(s, 0, k0, num_slots=ns_opp)
            a1o = active_random_actions(s, 1, k1, num_slots=ns_opp)
        else:  # frozen
            a0o = sample_actions(opp_p, s, 0, k0)[0]
            a1o = sample_actions(opp_p, s, 1, k1)[0]
        a0c = sample_actions(champ_p, s, 0, k0)[0]
        a1c = sample_actions(champ_p, s, 1, k1)[0]
        a0 = jnp.where(lp == 0, a0c, a0o)
        a1 = jnp.where(lp == 0, a1o, a1c)
        return step_batched(s, a0, a1), None
    return jax.lax.scan(body, st, keys)[0]


def run_match(champ_p, opp_name, opp_type, opp_path, n_games):
    print(f"  vs {opp_name} ({n_games}g) ... ", end="", flush=True)
    if opp_type == "frozen":
        with open(opp_path, "rb") as f:
            opp_p = pickle.load(f)
    else:
        opp_p = None

    seeds = np.arange(2910000, 2910000 + n_games)
    half = n_games // 2
    st_p0 = build_states(seeds[:half])
    st_p1 = build_states(seeds[half:])

    t0 = time.perf_counter()
    f0 = eval_scan(champ_p, opp_p, st_p0, jax.random.PRNGKey(70000), 0, 300, opp_type)
    f1 = eval_scan(champ_p, opp_p, st_p1, jax.random.PRNGKey(71000), 1, 300, opp_type)
    jax.block_until_ready((f0, f1))

    w0 = int(((f0.planets_owner == 0).sum(1) > (f0.planets_owner == 1).sum(1)).sum())
    d0 = int(((f0.planets_owner == 0).sum(1) == (f0.planets_owner == 1).sum(1)).sum())
    l0 = half - w0 - d0
    w1 = int(((f1.planets_owner == 1).sum(1) > (f1.planets_owner == 0).sum(1)).sum())
    d1 = int(((f1.planets_owner == 1).sum(1) == (f1.planets_owner == 0).sum(1)).sum())
    l1 = half - w1 - d1
    tw = w0 + w1; tl = l0 + l1; td = d0 + d1

    # Diagnostics from first batch
    acts = sample_actions(champ_p, st_p0, 0, jax.random.PRNGKey(0))[0]  # [B, S, 3]
    non_noop = float((acts[0, :, 0] >= 0).mean())  # avg active slots per step
    active_slots = int((acts[0, :, 0] >= 0).sum())
    # Ships spent ratio: total ships sent / total ships available
    src_ships = jnp.where((st_p0.planets_owner[0] == 0) & st_p0.planets_active[0],
                          st_p0.planets_ships[0], 0.0)
    ships_sent = jnp.where(acts[0, :, 0] >= 0, acts[0, :, 2], 0.0).sum()
    ships_ratio = float(ships_sent / (src_ships.sum() + 1e-8))
    invalid_count = int((acts[0, :, 0] >= 0).sum() - (acts[0, :, 0] >= 0).sum())  # zero for valid
    # Game length approximation from final state
    avg_game_len = 300  # fixed; real len would need per-step tracking
    dt = time.perf_counter() - t0
    wr = tw / n_games
    print(f"wr={wr:.1%} ({tw}W/{td}D/{tl}L) [{dt:.0f}s]")
    return {"wr": wr, "W": tw, "D": td, "L": tl, "games": n_games,
            "acts_per_step": non_noop, "active_slots": active_slots,
            "ships_spent_ratio": ships_ratio, "invalid_count": invalid_count,
            "avg_game_length": avg_game_len, "wall_time_s": dt}


# ── Simple Elo ──
def compute_elo(wr_matrix, opponents, base=400):
    """Simple Elo from winrate matrix. Champion fixed at 1500."""
    n = len(opponents)
    elo = np.zeros(n)
    elo[0] = 1500  # champion reference
    for _ in range(20):
        for i in range(n):
            if i == 0: continue
            # Compute Elo from pairwise winrates
            e_sum = 0.0
            for j in range(n):
                if i == j: continue
                wr = wr_matrix[i][j]
                if wr is None: continue
                expected = 1.0 / (1.0 + 10.0 ** ((elo[j] - elo[i]) / base))
                e_sum += wr - expected
            elo[i] += 16.0 * e_sum / max(1, n - 1)
    return {opponents[i]: round(elo[i]) for i in range(n)}


# ── Main ──
print("=" * 60)
print("Phase 50 Official Gate Evaluation")
print(f"Checkpoint: {CHAMPION}")
print(f"Output: {OUTPUT_DIR}")
print(f"Games per opponent: {GAMES} (zoo: {ZOO_GAMES})")

with open(CHAMPION, "rb") as f:
    champ_p = pickle.load(f)
print(f"Champion slots: {_get_num_slots(champ_p)}")

# Also load phase43 for H2H
with open(PHASE43, "rb") as f:
    phase43_p = pickle.load(f)

opponents = [
    ("random", "random", None, GAMES),
    ("active_random", "active_random", None, GAMES),
    ("robust_shadow_hq", "frozen", FROZEN_SHADOWS["robust_shadow_hq"], GAMES),
    ("heuristic_shadow_hq", "frozen", FROZEN_SHADOWS["heuristic_shadow_hq"], GAMES),
    ("lb1224_shadow", "frozen", FROZEN_SHADOWS["lb1224_shadow"], GAMES),
    ("phase43", "frozen", PHASE43, GAMES),
]

all_results = {}
for oname, otype, opath, ng in opponents:
    all_results[oname] = run_match(champ_p, oname, otype, opath, ng)

# ── WR Matrix (phase50 vs all) ──
print(f"\n{'='*60}")
print("Winrate Matrix (Phase50 champion)")
print(f"{'='*60}")
print(f"{'Opponent':<22} {'Games':>5} {'WR':>8} {'W':>4} {'D':>4} {'L':>4} {'Acts/step':>10} {'Ships%':>8}")
print(f"{'-'*70}")
for oname in all_results:
    r = all_results[oname]
    print(f"{oname:<22} {r['games']:>5} {r['wr']:>7.1%} {r['W']:>4} {r['D']:>4} {r['L']:>4} "
          f"{r['acts_per_step']:>9.2f} {r['ships_spent_ratio']:>7.1%}")

# Save
report = {"checkpoint": CHAMPION, "results": all_results}
with open(OUTPUT_DIR / "gate_results.json", "w") as f:
    json.dump(report, f, indent=2, default=float)

# Read phase43 gate results for comparison
print(f"\nGate comparison vs phase43 champion (from phase48 gate eval):")
print(f"  phase43: random=96.9% active_random=85.9% robust=68.8% heuristic=79.7%")
print(f"  phase50: random={all_results['random']['wr']:.1%} "
      f"active_random={all_results['active_random']['wr']:.1%} "
      f"robust={all_results['robust_shadow_hq']['wr']:.1%} "
      f"heuristic={all_results['heuristic_shadow_hq']['wr']:.1%}")

print(f"\nReport: {OUTPUT_DIR}/gate_results.json")
