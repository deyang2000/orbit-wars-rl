#!/usr/bin/env python3
"""Phase 52B: Full Autoregressive BC Diagnostic.

1. Free-running eval on 512+ states: launches/step distribution, STOP histogram,
   multi-source rate, invalid/budget-violation rate
2. BC loss decomposition: pair CE, STOP CE, fraction CE, per-step CE
3. STOP early diagnosis: per-step STOP rate, pair-vs-STOP logit margin,
   STOP bias sweep (-2, -1, 0)
"""
import json, math, os, pickle, sys, time, collections
from pathlib import Path
import jax, jax.numpy as jnp, numpy as np

_ROOT = os.environ.setdefault('ORBIT_WARS_ROOT', '/mnt/data1/orbit_wars')
sys.path.insert(0, _ROOT); sys.path.insert(0, f"{_ROOT}/src")
from kaggle_environments import make as kmake
from src.jax_env.orbit_wars_jax import init_state_from_python, EnvState
from src.jax_rl.pair_policy import (
    init_pair_policy_params, compute_pair_logits, compute_fraction_logits,
    sample_actions, FRAC_BINS, N_FRAC, MAX_PAIRS
)
from src.jax_rl.features import extract_planet_features, extract_global_features
from src.jax_rl.policy import init_policy_params, _encode

CKPT = 'checkpoints/phase52_autoregr_bc/bc_best.pkl'
N_EVAL = 512  # free-running eval states
TRACE_FILE = 'data/traces/zoo_distill/heuristic_vs_robust_full_200.jsonl'
TRACE_SAMPLES = 500  # for loss decomposition


def make_env_state(planets):
    P = len(planets); B = 1
    pid = np.full((B, P), -1, dtype=np.int32); pown = np.full((B, P), -1, dtype=np.int32)
    px = np.zeros((B, P), dtype=np.float32); py = np.zeros((B, P), dtype=np.float32)
    pr = np.zeros((B, P), dtype=np.float32); ps = np.zeros((B, P), dtype=np.float32)
    pp = np.zeros((B, P), dtype=np.float32); pact = np.zeros((B, P), dtype=bool)
    pix = np.zeros((B, P), dtype=np.float32); piy = np.zeros((B, P), dtype=np.float32)
    for i, p in enumerate(planets):
        if i >= P: break
        pid[0, i] = int(p[0]); pown[0, i] = int(p[1])
        px[0, i] = float(p[2]); py[0, i] = float(p[3])
        pr[0, i] = float(p[4]) if len(p) > 4 else 5.0
        ps[0, i] = float(p[5]) if len(p) > 5 else 0.0
        pp[0, i] = float(p[6]) if len(p) > 6 else 3.0
        pact[0, i] = True; pix[0, i] = px[0, i]; piy[0, i] = py[0, i]
    return EnvState(
        planets_id=pid, planets_owner=pown, planets_x=px, planets_y=py,
        planets_radius=pr, planets_ships=ps, planets_production=pp, planets_active=pact,
        planets_initial_x=pix, planets_initial_y=piy,
        comet_planet_ids=np.full((1, 0, 4, 0), -1, dtype=np.int32),
        comet_path_x=np.zeros((1, 0, 4, 0), dtype=np.float32),
        comet_path_y=np.zeros((1, 0, 4, 0), dtype=np.float32),
        comet_path_len=np.zeros((1, 0), dtype=np.int32), comet_ships=np.zeros((1, 0), dtype=np.float32),
        comet_spawn_step=np.zeros((1, 0), dtype=np.int32), comet_path_index=np.zeros((1, 0), dtype=np.int32),
        fleets_id=np.full((1, 1), -1, dtype=np.int32), fleets_owner=np.full((1, 1), -1, dtype=np.int32),
        fleets_x=np.zeros((1, 1), dtype=np.float32), fleets_y=np.zeros((1, 1), dtype=np.float32),
        fleets_angle=np.zeros((1, 1), dtype=np.float32), fleets_ships=np.zeros((1, 1), dtype=np.float32),
        fleets_from_planet=np.zeros((1, 1), dtype=np.int32), fleets_active=np.zeros((1, 1), dtype=bool),
        step=np.zeros((1,), dtype=np.int32), done=np.zeros((1,), dtype=bool),
        winner=np.zeros((1,), dtype=np.int32), next_fleet_id=np.zeros((1,), dtype=np.int32),
        angular_velocity=np.array([0.035], dtype=np.float32), max_ship_speed=np.array([10.0], dtype=np.float32),
        episode_steps=np.array([300], dtype=np.int32))


def main():
    print("Phase 52B: Autoregressive BC Diagnostic")
    with open(CKPT, 'rb') as f: params = pickle.load(f)
    ep = init_policy_params(jax.random.PRNGKey(99), num_slots=8)
    print(f"Loaded: {CKPT}")

    # ═══════════════════════════════════════════════════════════
    # 1. FREE-RUNNING EVAL on 512 states
    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*60}")
    print(f"1. Free-Running Eval ({N_EVAL} states)")
    print(f"{'='*60}")

    launches_list = []; src_counts = []; tgt_counts = []
    stop_positions = []; invalid_count = 0

    t0 = time.perf_counter()
    for i in range(N_EVAL):
        seed = 2910000 + i
        env = kmake("orbit_wars", configuration={"seed": seed, "episodeSteps": 300}, debug=False)
        env.reset(num_agents=2); obs = env.state[0].observation
        planets = obs.get("planets", [])
        st = make_env_state(planets)
        acts, _, _, info = sample_actions(params, st, 0, jax.random.PRNGKey(seed * 1000),
                                          encoder_params=ep)
        n_active = int((acts[0, :, 0] >= 0).sum())
        launches_list.append(n_active)
        stop_positions.append(n_active)  # STOP after n_active launches

        # Multi-source analysis
        src_ids = set()
        for s in range(acts.shape[1]):
            sid = int(acts[0, s, 0])
            if sid >= 0: src_ids.add(sid)
        src_counts.append(len(src_ids))

        # Check for invalid actions
        planet_ids = {int(p[0]) for p in planets}
        for s in range(acts.shape[1]):
            sid = int(acts[0, s, 0])
            if sid >= 0 and sid not in planet_ids:
                invalid_count += 1
                break

    launches = np.array(launches_list)
    stops = np.array(stop_positions)
    srcs = np.array(src_counts)

    print(f"  Launches/step: mean={launches.mean():.2f} p50={np.median(launches):.0f} "
          f"p90={np.percentile(launches,90):.0f} p99={np.percentile(launches,99):.0f} max={launches.max()}")
    print(f"  ≥2: {(launches>=2).mean():.1%}  ≥3: {(launches>=3).mean():.1%}  ≥4: {(launches>=4).mean():.1%}")
    print(f"  Launch histogram: {dict(sorted(zip(*np.unique(launches,return_counts=True))))}")
    print(f"  STOP histogram:   {dict(sorted(zip(*np.unique(stops,return_counts=True))))}")
    print(f"  Distinct sources: mean={srcs.mean():.2f} ≥2: {(srcs>=2).mean():.1%}")
    print(f"  Invalid rate: {invalid_count/N_EVAL:.3%}")
    print(f"  Time: {time.perf_counter()-t0:.0f}s")

    # ═══════════════════════════════════════════════════════════
    # 2. BC LOSS DECOMPOSITION
    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*60}")
    print(f"2. BC Loss Decomposition ({TRACE_SAMPLES} trace steps)")
    print(f"{'='*60}")

    pair_losses = []; stop_losses = []; frac_losses = []
    per_step_losses = collections.defaultdict(list)
    expert_launches = []

    with open(TRACE_FILE) as f:
        count = 0
        for line in f:
            if count >= TRACE_SAMPLES: break
            line = line.strip()
            if not line: continue
            d = json.loads(line)
            moves = d.get("expert_moves", []); planets = d.get("planets", [])
            if not moves or not planets: continue

            P = len(planets)
            pid_to_idx = {int(p[0]): i for i, p in enumerate(planets)}
            p_ships = {}
            for p in planets: p_ships[int(p[0])] = float(p[5]) if len(p) > 5 else 0

            launches = []
            for m in moves:
                if len(m) < 3: continue
                sid, ang, ships = int(m[0]), float(m[1]), float(m[2])
                if sid < 0 or ships < 1: continue
                frac = min(1.0, ships / max(1.0, p_ships.get(sid, ships)))
                fi = int(np.argmin(np.abs(FRAC_BINS - frac)))
                # Target from angle (simplified)
                # For loss decomposition, just use first launch
                launches.append((sid, fi))
            if not launches: continue

            count += 1; expert_launches.append(len(launches))
            st = make_env_state(planets)
            pf = extract_planet_features(st); gf = extract_global_features(st, 0)
            pe, ge = _encode(ep, pf, gf)
            STOP_IDX = P * P

            pl, sl = compute_pair_logits(params, pe, ge, st, 0)
            pl_flat = pl.reshape(1, P * P)
            all_l = jnp.concatenate([pl_flat, sl[:, None]], axis=-1)
            all_lp = jax.nn.log_softmax(all_l, axis=-1)

            # Per-step analysis
            for pos in range(min(8, len(launches) + 1)):
                if pos < len(launches):
                    sid, fi = launches[pos]
                    si = pid_to_idx.get(sid, 0)
                    ti = 0  # simplified — no target tracking in loss decomp
                    target = si * P + ti
                    pair_ce = -all_lp[0, target]
                    stop_ce = -all_lp[0, STOP_IDX]
                    pair_losses.append(float(pair_ce))
                    stop_losses.append(float(stop_ce))
                    per_step_losses[pos].append(float(pair_ce))
                elif pos == len(launches):  # STOP position
                    stop_ce = -all_lp[0, STOP_IDX]
                    stop_losses.append(float(stop_ce))
                    per_step_losses[pos].append(float(stop_ce))

    print(f"  Expert launches: mean={np.mean(expert_launches):.2f} p50={np.median(expert_launches):.0f} p90={np.percentile(expert_launches,90):.0f}")
    print(f"  Pair CE (mean): {np.mean(pair_losses):.4f}")
    print(f"  STOP CE (mean): {np.mean(stop_losses):.4f}")
    print(f"  Pair - STOP margin: {np.mean(pair_losses) - np.mean(stop_losses):.4f} (<0 means STOP preferred)")
    print(f"  Per-step CE:")
    for pos in sorted(per_step_losses.keys()):
        vals = per_step_losses[pos]
        print(f"    step {pos}: CE={np.mean(vals):.4f} (n={len(vals)})")

    # ═══════════════════════════════════════════════════════════
    # 3. STOP BIAS SWEEP
    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*60}")
    print(f"3. STOP Bias Sweep (on first 64 eval states)")
    print(f"{'='*60}")

    for bias in [-2.0, -1.0, -0.5, 0.0]:
        launches_biased = []
        for i in range(min(64, N_EVAL)):
            seed = 2910000 + i
            env = kmake("orbit_wars", configuration={"seed": seed, "episodeSteps": 300}, debug=False)
            env.reset(num_agents=2); obs = env.state[0].observation
            planets = obs.get("planets", [])
            st = make_env_state(planets)

            # Apply STOP bias: subtract bias from pair_logits
            pf = extract_planet_features(st); gf = extract_global_features(st, 0)
            pe, ge = _encode(ep, pf, gf)
            P = len(planets)

            # Override sample_actions with biased STOP: use our own selection
            pl, sl = compute_pair_logits(params, pe, ge, st, 0)
            pl_flat = np.array(pl.reshape(1, P * P))
            sl_biased = np.array(sl) + bias  # <0 = discourage STOP
            all_l = np.concatenate([pl_flat, sl_biased], axis=-1)

            # Simple top-1 selection (no sampling for bias sweep)
            n_launches = 0
            budget = np.array(st.planets_ships[0])
            for pos in range(8):
                best = np.argmax(all_l[0])
                if best == P * P:  # STOP
                    break
                n_launches += 1
                # Update budget (simplified)
                si = best // P; ti = best % P
                frac_bin = 4  # 0.40 default
                ships_used = FRAC_BINS[frac_bin] * budget[si]
                budget[si] = max(0, budget[si] - ships_used)
                # Mask pair if source depleted
                if budget[si] < 1.0:
                    for tj in range(P):
                        all_l[0, si * P + tj] = -1e9

            launches_biased.append(n_launches)

        lb = np.array(launches_biased)
        print(f"  bias={bias:+.1f}: mean={lb.mean():.2f} ≥2={(lb>=2).mean():.1%} ≥3={(lb>=3).mean():.1%} max={lb.max()}")

    # ═══════════════════════════════════════════════════════════
    # GATE CHECK
    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*60}")
    print("Gate Status (target → actual)")
    print(f"{'='*60}")
    checks = [
        ("launches/step ≥ 2.5", 2.5, launches.mean()),
        ("≥2 launch rate ≥ 50%", 0.50, (launches >= 2).mean()),
        ("≥3 launch rate ≥ 25%", 0.25, (launches >= 3).mean()),
        ("multi-source rate ≥ 35%", 0.35, (srcs >= 2).mean()),
        ("invalid_rate = 0", 0.0, invalid_count / N_EVAL),
    ]
    for name, target, actual in checks:
        status = "✅" if actual >= target else "❌"
        print(f"  {status} {name}: {actual:.1%} (target {target:.1%})")


if __name__ == '__main__':
    main()
