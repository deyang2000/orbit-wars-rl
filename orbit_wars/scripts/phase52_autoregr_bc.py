#!/usr/bin/env python3
"""Phase 52: Autoregressive BC training — full launch sequence + STOP.

Each training step produces labels for ALL positions:
  pos 0: pair_1 or STOP
  pos 1: pair_2 or STOP
  ...
  pos N: STOP

Loss: sum of CE(pair_or_stop) + CE(fraction) across all positions.
"""
import collections, functools, json, math, os, pickle, sys, time
from pathlib import Path
import jax, jax.numpy as jnp, numpy as np, optax

_ROOT = os.environ.setdefault('ORBIT_WARS_ROOT', '/mnt/data1/orbit_wars')
sys.path.insert(0, _ROOT); sys.path.insert(0, f"{_ROOT}/src")
from src.jax_env.orbit_wars_jax import EnvState
from src.jax_rl.pair_policy import (
    init_pair_policy_params, compute_pair_logits, compute_fraction_logits,
    FRAC_BINS, N_FRAC, MAX_PAIRS
)
from src.jax_rl.features import extract_planet_features, extract_global_features
from src.jax_rl.policy import init_policy_params, _encode

TRACES = [
    'data/traces/zoo_distill/heuristic_vs_robust_full_200.jsonl',
    'data/traces/zoo_distill/robust_vs_heuristic_full_200.jsonl',
    'data/traces/zoo_distill/lb1224_vs_heuristic_full_200.jsonl',
]
MAX_SAMPLES = 30000; B = 64; EPOCHS = 10; LR = 3e-4; MAX_L = 8  # max launches per step
OUT = 'checkpoints/phase52_autoregr_bc'; os.makedirs(OUT, exist_ok=True)


def make_env_state(planets_list):
    P = len(planets_list)
    pid = np.full((1, P), -1, dtype=np.int32); pown = np.full((1, P), -1, dtype=np.int32)
    px = np.zeros((1, P), dtype=np.float32); py = np.zeros((1, P), dtype=np.float32)
    pr = np.zeros((1, P), dtype=np.float32); ps = np.zeros((1, P), dtype=np.float32)
    pp = np.zeros((1, P), dtype=np.float32); pact = np.zeros((1, P), dtype=bool)
    pix = np.zeros((1, P), dtype=np.float32); piy = np.zeros((1, P), dtype=np.float32)
    for i, p in enumerate(planets_list):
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


def trace_to_sequence(planets, launches, pid_to_idx, P):
    """Convert launches to autoregressive training labels."""
    STOP_IDX = P * P
    n = min(len(launches), MAX_L)
    pair_targets = np.full(MAX_L, -1, dtype=np.int32)
    frac_targets = np.zeros(MAX_L, dtype=np.int32)
    valid_mask = np.zeros(MAX_L, dtype=np.float32)

    for i, (src_id, tgt_id, frac_idx) in enumerate(launches[:n]):
        si = pid_to_idx.get(src_id, -1)
        ti = pid_to_idx.get(tgt_id, -1)
        if si >= 0 and ti >= 0 and si < P and ti < P:
            pair_targets[i] = si * P + ti
            frac_targets[i] = frac_idx
            valid_mask[i] = 1.0

    if n < MAX_L:
        pair_targets[n] = STOP_IDX
        valid_mask[n] = 1.0
    else:
        pair_targets[MAX_L - 1] = STOP_IDX
        valid_mask[MAX_L - 1] = 1.0

    return pair_targets, frac_targets, valid_mask


# ── Load data ──
print("Loading traces...")
raw = []
for fp in TRACES:
    if not os.path.exists(fp): continue
    with open(fp) as f:
        for line in f:
            if len(raw) >= MAX_SAMPLES: break
            line = line.strip()
            if not line: continue
            try: d = json.loads(line)
            except: continue
            moves = d.get('expert_moves', []); planets = d.get('planets', [])
            if not moves or not planets: continue
            p_pos, p_ships = {}, {}
            for p in planets:
                pid = int(p[0]); p_ships[pid] = float(p[5]) if len(p) > 5 else 0
                p_pos[pid] = (float(p[2]), float(p[3])) if len(p) > 3 else (0, 0)
            launches = []
            for m in moves:
                if len(m) < 3: continue
                sid, ang, ships = int(m[0]), float(m[1]), float(m[2])
                if sid < 0 or ships < 1: continue
                xy = p_pos.get(sid)
                if xy is None: continue
                bt, bd = None, float('inf')
                for p in planets:
                    tid = int(p[0])
                    if tid == sid: continue
                    tx, ty = p_pos[tid]; ta = math.atan2(ty - xy[1], tx - xy[0])
                    ad = abs(ta - ang); ad = min(ad, 6.2832 - ad)
                    if ad < bd: bd = ad; bt = tid
                if bt is None: continue
                frac = min(1.0, ships / max(1.0, p_ships.get(sid, ships)))
                fi = int(np.argmin(np.abs(FRAC_BINS - frac)))
                launches.append((sid, bt, fi))
            if launches:
                raw.append((planets, launches))
    print(f'  {Path(fp).name}: total={len(raw)}')

# ── Build states + autoregressive labels ──
print(f'Building {len(raw)} autoregressive samples...')
t0 = time.perf_counter()
groups = collections.defaultdict(list)  # P -> [(state, pair_targets[MAX_L], frac_targets[MAX_L], valid_mask[MAX_L]), ...]

for planets, launches in raw:
    P = len(planets)
    pid_to_idx = {int(p[0]): i for i, p in enumerate(planets)}
    st = make_env_state(planets)
    pair_t, frac_t, valid_m = trace_to_sequence(planets, launches, pid_to_idx, P)
    if valid_m[0] > 0:
        groups[P].append((st, pair_t, frac_t, valid_m))

for P in sorted(groups.keys()):
    print(f'  P={P}: {len(groups[P])} samples')
print(f'  Total: {sum(len(v) for v in groups.values())} samples in {time.perf_counter() - t0:.0f}s')

# ── Init ──
params = init_pair_policy_params(jax.random.PRNGKey(42))
ep = init_policy_params(jax.random.PRNGKey(99), num_slots=8)
opt = optax.adam(LR); os_ = opt.init(params)
jit_steps = {}


def get_step(P):
    if P not in jit_steps:
        @functools.partial(jax.jit, static_argnames=('P2',))
        def fn(p, oss, st_b, pair_t, frac_t, valid_m, P2):
            B2 = st_b.step.shape[0]
            pf = extract_planet_features(st_b); gf = extract_global_features(st_b, 0)
            pe, ge = _encode(ep, pf, gf)

            def loss(pp):
                pl, sl = compute_pair_logits(pp, pe, ge, st_b, 0)
                pl_flat = pl.reshape(B2, P2 * P2)
                STOP_IDX = P2 * P2
                all_l = jnp.concatenate([pl_flat, sl[:, None]], axis=-1)  # [B, P*P+1]
                all_lp = jax.nn.log_softmax(all_l, axis=-1)

                total_loss = 0.0
                for pos in range(MAX_L):
                    pos_target = pair_t[:, pos]  # [B]
                    pos_valid = valid_m[:, pos]  # [B]
                    # Pair-or-STOP CE
                    pos_loss = -pos_valid * all_lp[jnp.arange(B2), jnp.clip(pos_target, 0, P2 * P2)]
                    total_loss += pos_loss.mean()

                    # Fraction CE (only when target is a pair, not STOP)
                    is_pair = pos_target < STOP_IDX
                    frac_valid = pos_valid * is_pair.astype(jnp.float32)
                    src_i = jnp.clip(pos_target // P2, 0, P2 - 1)
                    tgt_i = jnp.clip(pos_target % P2, 0, P2 - 1)
                    fl = compute_fraction_logits(pp, pe, src_i, tgt_i)
                    flp = jax.nn.log_softmax(fl, axis=-1)
                    frac_loss = -frac_valid * flp[jnp.arange(B2), jnp.clip(frac_t[:, pos], 0, N_FRAC - 1)]
                    total_loss += frac_loss.mean()

                return total_loss

            lv, g = jax.value_and_grad(loss)(p)
            u, nos = opt.update(g, oss, p)
            return optax.apply_updates(p, u), nos, lv

        jit_steps[P] = fn
    return jit_steps[P]


# ── Train ──
print(f'\nTraining: {EPOCHS} epochs, B={B}')
best_loss = float('inf')
for epoch in range(EPOCHS):
    t0 = time.perf_counter(); total_l = 0.0; n_b = 0
    for P, group in groups.items():
        N = len(group); fn = get_step(P)
        if N < B: continue
        idx = np.random.permutation(N)
        for s in range(0, N - B + 1, B):
            bi = idx[s:s + B]; batch = [group[i] for i in bi]
            from src.jax_env.orbit_wars_jax import stack_env_states
            st_b = stack_env_states([x[0] for x in batch])
            pair_tb = jnp.array([x[1] for x in batch], dtype=jnp.int32)
            frac_tb = jnp.array([x[2] for x in batch], dtype=jnp.int32)
            valid_mb = jnp.array([x[3] for x in batch], dtype=jnp.float32)
            params, os_, loss = fn(params, os_, st_b, pair_tb, frac_tb, valid_mb, P)
            total_l += float(loss); n_b += 1

    avg_l = total_l / max(1, n_b); dt = time.perf_counter() - t0
    mark = ' *' if avg_l < best_loss else ''
    if avg_l < best_loss: best_loss = avg_l
    print(f'  {epoch + 1:2d}/{EPOCHS} loss={avg_l:.4f}{mark} {dt:.0f}s ({len(raw) / max(1, dt):.0f} samp/s)', flush=True)
    if (epoch + 1) % 5 == 0:
        with open(f'{OUT}/bc_epoch_{epoch + 1:02d}.pkl', 'wb') as f: pickle.dump(params, f)

with open(f'{OUT}/bc_best.pkl', 'wb') as f: pickle.dump(params, f)
print(f'Saved: {OUT}/bc_best.pkl | loss={best_loss:.4f}')
