#!/usr/bin/env python3
"""Phase 51C: BC pretraining for Pair-Autoregressive Policy (batched).

Pre-computes all JAX states, groups by planet count P, trains in batches.

Usage:
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false \
  python scripts/phase51c_bc_pair_policy.py \
    --data data/traces/zoo_distill/heuristic_vs_robust_full_200.jsonl \
    --output checkpoints/phase51_pair/bc_heuristic \
    --epochs 5 --batch-size 64 --lr 1e-3
"""
import argparse, collections, functools, json, math, os, pickle, sys, time
from pathlib import Path
import jax, jax.numpy as jnp, numpy as np, optax

_ROOT = os.environ.setdefault('ORBIT_WARS_ROOT', '/mnt/data1/orbit_wars')
sys.path.insert(0, _ROOT); sys.path.insert(0, f"{_ROOT}/src")
from kaggle_environments import make as kmake
from src.jax_env.orbit_wars_jax import init_state_from_python, stack_env_states
from src.jax_rl.pair_policy import (
    init_pair_policy_params, compute_pair_logits, compute_fraction_logits,
    FRAC_BINS, N_FRAC
)
from src.jax_rl.features import extract_planet_features, extract_global_features
from src.jax_rl.policy import init_policy_params as init_old_policy, _encode


def load_all_traces(filepaths, max_per_file=30000):
    """Load trace lines. Returns list of (planets, step_dict)."""
    all_steps = []
    for fp in filepaths:
        if not os.path.exists(fp):
            print(f"  SKIP: {fp}"); continue
        count = 0
        with open(fp) as f:
            for line in f:
                if count >= max_per_file: break
                line = line.strip()
                if not line: continue
                try: d = json.loads(line)
                except json.JSONDecodeError: continue
                planets = d.get("planets", [])
                if planets:
                    all_steps.append((planets, d))
                    count += 1
        print(f"  {Path(fp).name}: {count} steps")
    return all_steps


def step_to_labels(planets, step_dict, max_pairs=8):
    """Convert expert_moves to list of (src_id, tgt_id, frac_idx) launches."""
    moves = step_dict.get("expert_moves", [])
    if not moves: return None
    p_pos, p_ships = {}, {}
    for p in planets:
        pid = int(p[0])
        p_ships[pid] = float(p[5]) if len(p) > 5 else 0
        p_pos[pid] = (float(p[2]), float(p[3])) if len(p) > 3 else (0, 0)
    launches = []
    for m in moves:
        if len(m) < 3: continue
        src_id, angle, ships = int(m[0]), float(m[1]), float(m[2])
        if src_id < 0 or ships < 1.0: continue
        src_xy = p_pos.get(src_id)
        if src_xy is None: continue
        best_tgt, best_d = None, float('inf')
        for p in planets:
            tgt_id = int(p[0])
            if tgt_id == src_id: continue
            tx, ty = p_pos[tgt_id]
            ta = math.atan2(ty - src_xy[1], tx - src_xy[0])
            ad = abs(ta - angle); ad = min(ad, 2 * math.pi - ad)
            if ad < best_d: best_d = ad; best_tgt = tgt_id
        if best_tgt is None: continue
        frac = min(1.0, ships / max(1.0, p_ships.get(src_id, ships)))
        frac_idx = int(np.argmin(np.abs(FRAC_BINS - frac)))
        launches.append((src_id, best_tgt, frac_idx))
    return launches if launches else None


def planets_to_jax_state(planets_list):
    """Convert planet list directly to minimal JAX EnvState without Kaggle env."""
    P = len(planets_list)
    B = 1
    p_id = np.full((B, P), -1, dtype=np.int32)
    p_owner = np.full((B, P), -1, dtype=np.int32)
    p_x = np.zeros((B, P), dtype=np.float32)
    p_y = np.zeros((B, P), dtype=np.float32)
    p_radius = np.zeros((B, P), dtype=np.float32)
    p_ships = np.zeros((B, P), dtype=np.float32)
    p_prod = np.zeros((B, P), dtype=np.float32)
    p_active = np.zeros((B, P), dtype=bool)

    for i, p in enumerate(planets_list):
        if i >= P: break
        p_id[0, i] = int(p[0])
        p_owner[0, i] = int(p[1])
        p_x[0, i] = float(p[2])
        p_y[0, i] = float(p[3])
        p_radius[0, i] = float(p[4]) if len(p) > 4 else 5.0
        p_ships[0, i] = float(p[5]) if len(p) > 5 else 0.0
        p_prod[0, i] = float(p[6]) if len(p) > 6 else 3.0
        p_active[0, i] = True

    from src.jax_env.orbit_wars_jax import EnvState
    return EnvState(
        step=np.zeros((B,), dtype=np.int32),
        planets_owner=p_owner, planets_x=p_x, planets_y=p_y,
        planets_radius=p_radius, planets_ships=p_ships,
        planets_production=p_prod, planets_active=p_active,
        planets_id=p_id, planets_initial_x=np.zeros((B, P), dtype=np.float32),
        planets_initial_y=np.zeros((B, P), dtype=np.float32),
        fleets_x=np.zeros((B, 0), dtype=np.float32),
        fleets_y=np.zeros((B, 0), dtype=np.float32),
        fleets_ships=np.zeros((B, 0), dtype=np.float32),
        fleets_owner=np.zeros((B, 0), dtype=np.int32),
        fleets_active=np.zeros((B, 0), dtype=bool),
        fleets_angle=np.zeros((B, 0), dtype=np.float32),
        fleets_speed=np.zeros((B, 0), dtype=np.float32),
        fleets_id=np.zeros((B, 0), dtype=np.int32),
        episode_steps=np.array([300], dtype=np.int32),
        angular_velocity=np.array([0.035], dtype=np.float32),
        comet_speed=np.array([4.0], dtype=np.float32),
        winner=np.zeros((B,), dtype=np.int32),
        done=np.zeros((B,), dtype=bool),
        initial_planets_id=p_id,
        initial_planets_owner=p_owner,
        initial_planets_x=p_x,
        initial_planets_y=p_y,
        next_fleet_id=np.zeros((B,), dtype=np.int32),
        seed=np.zeros((B,), dtype=np.int32),
        max_fleets=np.array([0], dtype=np.int32),
        max_actions=np.array([16], dtype=np.int32),
        max_ship_speed=np.array([10.0], dtype=np.float32),
    )


def build_dataset(all_steps, max_pairs=8):
    """Pre-compute JAX states and labels, grouped by planet count P.
    Uses direct planet→state construction (no Kaggle env overhead).
    """
    print("Building dataset (direct planet→state, no Kaggle envs)...")
    groups = collections.defaultdict(list)

    processed = 0; t0 = time.perf_counter()
    for planets, d in all_steps:
        launches = step_to_labels(planets, d, max_pairs)
        if launches is None: continue
        P = len(planets)

        st = planets_to_jax_state(planets)

        src_id, tgt_id, frac_idx = launches[0]
        planet_ids = [int(p[0]) for p in planets]
        src_i = planet_ids.index(src_id) if src_id in planet_ids else -1
        tgt_i = planet_ids.index(tgt_id) if tgt_id in planet_ids else -1
        if src_i < 0 or tgt_i < 0: continue

        groups[P].append((st, src_i, tgt_i, frac_idx))
        processed += 1
        if processed % 5000 == 0:
            print(f"  {processed} samples ({time.perf_counter()-t0:.0f}s)...")

    print(f"  Done: {processed} samples, {len(groups)} P-groups in {time.perf_counter()-t0:.0f}s")
    for P in sorted(groups.keys()):
        print(f"    P={P}: {len(groups[P])} samples")
    return groups


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, nargs="+", required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-size", type=int, default=256)
    args = parser.parse_args()
    OUTPUT = Path(args.output); OUTPUT.mkdir(parents=True, exist_ok=True)

    print("Phase 51C: BC Pair Policy (Batched)")
    all_steps = load_all_traces(args.data)
    print(f"  Total raw steps: {len(all_steps)}")

    groups = build_dataset(all_steps)
    total_samples = sum(len(v) for v in groups.values())
    print(f"  Total training samples: {total_samples}")

    # Init models
    params = init_pair_policy_params(jax.random.PRNGKey(42), hidden_size=args.hidden_size)
    encoder_params = init_old_policy(jax.random.PRNGKey(99), hidden_size=args.hidden_size, num_slots=8)
    opt = optax.adam(args.lr)
    opt_state = opt.init(params)

    # JIT-compiled batched training step (one per P, cached)
    jit_steps = {}  # P -> jit_function

    def get_train_step(P):
        if P not in jit_steps:
            @functools.partial(jax.jit, static_argnames=('P',))
            def _step(p, os_, batch_st, batch_src, batch_tgt, batch_frac, ep, P):
                B = batch_st.step.shape[0]
                pf = extract_planet_features(batch_st)
                gf = extract_global_features(batch_st, 0)
                pe, ge = _encode(ep, pf, gf)

                def loss_fn(pp):
                    pl, _ = compute_pair_logits(pp, pe, ge, batch_st, 0)
                    pl_flat = pl.reshape(B, P * P)
                    pair_targets = batch_src * P + batch_tgt
                    pair_lp = jax.nn.log_softmax(pl_flat, axis=-1)
                    pair_loss = -pair_lp[jnp.arange(B), pair_targets].mean()

                    fl = compute_fraction_logits(pp, pe, batch_src, batch_tgt)
                    frac_lp = jax.nn.log_softmax(fl, axis=-1)
                    frac_loss = -frac_lp[jnp.arange(B), batch_frac].mean()
                    return pair_loss + frac_loss

                (loss,), grads = jax.value_and_grad(loss_fn, has_aux=False)(p)
                updates, new_os = opt.update(grads, os_, p)
                new_p = optax.apply_updates(p, updates)
                return new_p, new_os, loss

            jit_steps[P] = _step
        return jit_steps[P]

    # Training loop
    B = args.batch_size
    print(f"\nTraining: {args.epochs} epochs, batch={B}")
    best_loss = float('inf')

    for epoch in range(args.epochs):
        t0 = time.perf_counter()
        total_loss = 0.0; n_batches = 0

        for P, group in groups.items():
            if len(group) < 2: continue
            # Shuffle within group
            indices = np.random.permutation(len(group))
            train_fn = get_train_step(P)

            for start in range(0, len(group) - B + 1, B):
                batch_idx = indices[start:start + B]
                batch = [group[i] for i in batch_idx]

                # Stack states
                states = [x[0] for x in batch]
                batch_st = stack_env_states(states)

                batch_src = jnp.array([x[1] for x in batch], dtype=jnp.int32)
                batch_tgt = jnp.array([x[2] for x in batch], dtype=jnp.int32)
                batch_frac = jnp.array([x[3] for x in batch], dtype=jnp.int32)

                params, opt_state, loss = train_fn(
                    params, opt_state, batch_st, batch_src, batch_tgt, batch_frac, encoder_params, P)
                total_loss += float(loss)
                n_batches += 1

        avg_loss = total_loss / max(1, n_batches)
        dt = time.perf_counter() - t0
        sps = total_samples / max(1, dt)
        print(f"  Epoch {epoch+1:2d}/{args.epochs} | loss={avg_loss:.4f} | {dt:.0f}s ({sps:.0f} samples/s)", flush=True)

        # Save checkpoint
        if avg_loss < best_loss:
            best_loss = avg_loss
            with open(OUTPUT / "bc_best.pkl", "wb") as f:
                pickle.dump(params, f)

    with open(OUTPUT / "bc_final.pkl", "wb") as f:
        pickle.dump(params, f)

    print(f"\nBest loss: {best_loss:.4f}")
    print(f"Saved: {OUTPUT}/bc_best.pkl")
    print("Phase 51C BC training complete.")


if __name__ == "__main__":
    main()
