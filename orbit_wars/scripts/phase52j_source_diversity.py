#!/usr/bin/env python3
"""Phase 52J: Source Diversity Fix.

Changes from 52I:
  1. Fix "unstop" bug: once STOP, all subsequent positions forced to STOP
  2. No-repeat-source decoding: each source planet used at most ONCE per step
  3. Repeat-source penalty: soft alternative to hard mask
  4. Track distinct_sources, per-state owned-planet count (data constraint)
"""
import collections, json, math, os, pickle, sys, time
import jax, jax.numpy as jnp, numpy as np

_ROOT = os.environ.setdefault('ORBIT_WARS_ROOT', '/mnt/data1/orbit_wars')
sys.path.insert(0, _ROOT); sys.path.insert(0, f"{_ROOT}/src")
from src.jax_env.orbit_wars_jax import EnvState
from src.jax_rl.pair_policy import *
from src.jax_rl.features import extract_planet_features, extract_global_features
from src.jax_rl.policy import init_policy_params, _encode

CHECKPOINT = f'{_ROOT}/checkpoints/phase52h_prepacked/bc_best.pkl'
TRACES = ['data/traces/zoo_distill/heuristic_vs_robust_full_200.jsonl',
          'data/traces/zoo_distill/robust_vs_heuristic_full_200.jsonl',
          'data/traces/zoo_distill/lb1224_vs_heuristic_full_200.jsonl']
B_EVAL = 32; M = 12; TARGET_SAMPLES = 576

# Configs to sweep
CONFIGS = [
    # (name, stop_bias, no_repeat_src, repeat_penalty)
    ('vanilla',           0.0, False, 0.0),
    ('vanilla',           2.0, False, 0.0),
    ('vanilla',           3.0, False, 0.0),
    ('vanilla',           4.0, False, 0.0),
    ('no_repeat_src',     2.0, True,  0.0),
    ('no_repeat_src',     3.0, True,  0.0),
    ('no_repeat_src',     4.0, True,  0.0),
    ('repeat_penalty0.5', 2.0, False, 0.5),
    ('repeat_penalty1.0', 2.0, False, 1.0),
    ('repeat_penalty2.0', 2.0, False, 2.0),
    ('repeat_penalty0.5', 3.0, False, 0.5),
    ('repeat_penalty1.0', 3.0, False, 1.0),
    ('repeat_penalty2.0', 3.0, False, 2.0),
]


def _make_minimal_state(Bv, Pv, px, py, pships, powner, pactive):
    return EnvState(
        planets_id=jnp.full((Bv, Pv), -1, jnp.int32),
        planets_owner=powner, planets_x=px, planets_y=py,
        planets_radius=jnp.ones((Bv, Pv), jnp.float32) * 5.0,
        planets_ships=pships,
        planets_production=jnp.ones((Bv, Pv), jnp.float32) * 3.0,
        planets_active=pactive,
        planets_initial_x=px, planets_initial_y=py,
        comet_planet_ids=jnp.zeros((Bv, 0, 4, 0), jnp.int32),
        comet_path_x=jnp.zeros((Bv, 0, 4, 0), jnp.float32),
        comet_path_y=jnp.zeros((Bv, 0, 4, 0), jnp.float32),
        comet_path_len=jnp.zeros((Bv, 0), jnp.int32),
        comet_ships=jnp.zeros((Bv, 0), jnp.float32),
        comet_spawn_step=jnp.zeros((Bv, 0), jnp.int32),
        comet_path_index=jnp.zeros((Bv, 0), jnp.int32),
        fleets_id=jnp.full((Bv, 1), -1, jnp.int32),
        fleets_owner=jnp.full((Bv, 1), -1, jnp.int32),
        fleets_x=jnp.zeros((Bv, 1), jnp.float32),
        fleets_y=jnp.zeros((Bv, 1), jnp.float32),
        fleets_angle=jnp.zeros((Bv, 1), jnp.float32),
        fleets_ships=jnp.zeros((Bv, 1), jnp.float32),
        fleets_from_planet=jnp.zeros((Bv, 1), jnp.int32),
        fleets_active=jnp.zeros((Bv, 1), bool),
        step=jnp.zeros((Bv,), jnp.int32), done=jnp.zeros((Bv,), bool),
        winner=jnp.zeros((Bv,), jnp.int32), next_fleet_id=jnp.zeros((Bv,), jnp.int32),
        angular_velocity=jnp.array([0.035], jnp.float32),
        max_ship_speed=jnp.array([10.0], jnp.float32),
        episode_steps=jnp.array([300], jnp.int32))


def load_eval_samples(max_samples):
    """Load eval states, grouped by P."""
    groups = collections.defaultdict(list)
    total = 0
    for fp in TRACES:
        if not os.path.exists(fp): continue
        with open(fp) as f:
            for line in f:
                if total >= max_samples: break
                line = line.strip()
                if not line: continue
                d = json.loads(line)
                planets = d.get('planets', [])
                if not planets: continue
                P = len(planets)

                pid_a = np.full((1, P), -1, np.int32); pown = np.full((1, P), -1, np.int32)
                px_a = np.zeros((1, P), np.float32); py_a = np.zeros((1, P), np.float32)
                pr = np.zeros((1, P), np.float32); ps = np.zeros((1, P), np.float32)
                pp_a = np.zeros((1, P), np.float32); pact = np.zeros((1, P), bool)
                pix = np.zeros((1, P), np.float32); piy = np.zeros((1, P), np.float32)
                for i, p in enumerate(planets):
                    if i >= P: break
                    pid_a[0, i] = int(p[0]); pown[0, i] = int(p[1])
                    px_a[0, i] = float(p[2]); py_a[0, i] = float(p[3])
                    pr[0, i] = float(p[4]) if len(p) > 4 else 5.0
                    ps[0, i] = float(p[5]) if len(p) > 5 else 0.0
                    pp_a[0, i] = float(p[6]) if len(p) > 6 else 3.0; pact[0, i] = True
                    pix[0, i] = px_a[0, i]; piy[0, i] = py_a[0, i]
                st = EnvState(
                    planets_id=pid_a, planets_owner=pown, planets_x=px_a, planets_y=py_a,
                    planets_radius=pr, planets_ships=ps, planets_production=pp_a, planets_active=pact,
                    planets_initial_x=pix, planets_initial_y=piy,
                    comet_planet_ids=np.full((1, 0, 4, 0), -1, np.int32),
                    comet_path_x=np.zeros((1, 0, 4, 0), np.float32),
                    comet_path_y=np.zeros((1, 0, 4, 0), np.float32),
                    comet_path_len=np.zeros((1, 0), np.int32), comet_ships=np.zeros((1, 0), np.float32),
                    comet_spawn_step=np.zeros((1, 0), np.int32), comet_path_index=np.zeros((1, 0), np.int32),
                    fleets_id=np.full((1, 1), -1, np.int32), fleets_owner=np.full((1, 1), -1, np.int32),
                    fleets_x=np.zeros((1, 1), np.float32), fleets_y=np.zeros((1, 1), np.float32),
                    fleets_angle=np.zeros((1, 1), np.float32), fleets_ships=np.zeros((1, 1), np.float32),
                    fleets_from_planet=np.zeros((1, 1), np.int32), fleets_active=np.zeros((1, 1), bool),
                    step=np.zeros((1,), np.int32), done=np.zeros((1,), bool),
                    winner=np.zeros((1,), np.int32), next_fleet_id=np.zeros((1,), np.int32),
                    angular_velocity=np.array([0.035], np.float32), max_ship_speed=np.array([10.0], np.float32),
                    episode_steps=np.array([300], np.int32))
                pf_np = np.array(extract_planet_features(st)[0])
                gf_np = np.array(extract_global_features(st, 0)[0])
                px_np = np.array(px_a[0]); py_np = np.array(py_a[0])
                ps_np = np.array(ps[0]); po_np = np.array(pown[0]); pa_np = np.array(pact[0])

                groups[P].append({'pf': pf_np, 'gf': gf_np, 'px': px_np, 'py': py_np,
                                  'pships': ps_np, 'powner': po_np, 'pactive': pa_np})
                total += 1
    return groups, total


# ── Modified autoregressive sampling ──

def sample_actions_diverse(params, state, player, key, stop_bias,
                            no_repeat_src=False, repeat_penalty=0.0,
                            planet_emb=None, global_emb=None):
    """Autoregressive sampling with:
      - stop_bias: added to STOP logit
      - no_repeat_src: each source used at most once (hard mask after use)
      - repeat_penalty: subtract penalty from pair logits for already-used sources
      - stopped flag: once STOP, all subsequent forced to STOP (fixes "unstop" bug)
    """
    Bv = state.planets_active.shape[0]; Pv = state.planets_active.shape[1]
    STOP_IDX = Pv * Pv

    def _step(carry, step_idx):
        budget, logp_sum, lc, stopped, used_src_mask = carry

        pl, sl = compute_pair_logits_at_step(
            params, planet_emb, global_emb, state, player, budget, step_idx)

        # No-repeat-source: mask used sources (jnp.where, not Python if)
        src_mask_2d = used_src_mask[:, :, None]  # [B, P, 1]
        src_invalid = jnp.broadcast_to(src_mask_2d, (Bv, Pv, Pv))  # [B, P, P]
        pl = jnp.where(no_repeat_src & src_invalid, -1e9, pl)

        # Repeat penalty: subtract from pair logits for used sources
        penalty_val = used_src_mask.astype(jnp.float32)[:, :, None] * repeat_penalty
        penalty_2d = jnp.broadcast_to(penalty_val, (Bv, Pv, Pv))
        pl = pl - penalty_2d

        # Once stopped, force STOP for all subsequent positions
        sl_biased = jnp.where(stopped, sl + 1e9, sl + stop_bias)
        pl_masked = jnp.where(stopped[:, None, None], -1e9, pl)

        all_l = jnp.concatenate([pl_masked.reshape(Bv, Pv * Pv), sl_biased[:, None]], axis=-1)
        all_lp = jax.nn.log_softmax(all_l, axis=-1)

        gumbel = -jnp.log(-jnp.log(jax.random.uniform(
            jax.random.fold_in(key, step_idx), (Bv, Pv * Pv + 1)) + 1e-8) + 1e-8)
        sampled = jnp.argmax(all_l + gumbel, axis=-1)

        is_stop = (sampled == STOP_IDX) | stopped
        src_idx = jnp.where(stopped, jnp.zeros(Bv, dtype=jnp.int32), sampled // Pv)
        tgt_idx = jnp.where(stopped, jnp.zeros(Bv, dtype=jnp.int32), sampled % Pv)

        # Fraction
        fl = compute_fraction_logits(params, planet_emb, src_idx, tgt_idx)
        frac_lp = jax.nn.log_softmax(fl, axis=-1)
        frac_key = jax.random.fold_in(key, step_idx * 1000 + 1)
        frac_gumbel = -jnp.log(-jnp.log(jax.random.uniform(frac_key, (Bv, N_FRAC)) + 1e-8) + 1e-8)
        frac_idx = jnp.argmax(fl + frac_gumbel, axis=-1)
        frac_idx = jnp.where(stopped, jnp.zeros(Bv, dtype=jnp.int32), frac_idx)

        # Budget update; if stopped, freeze budget
        budget_new, ships = apply_virtual_launch(budget, src_idx, frac_idx, state)
        budget_new = jnp.where(is_stop[:, None].repeat(Pv, axis=1), budget, budget_new)

        # Mark source as used
        used_src_new = used_src_mask.at[jnp.arange(Bv), src_idx].set(
            jnp.where(is_stop, used_src_mask[jnp.arange(Bv), src_idx], True))

        # Action
        src_id = jnp.take_along_axis(state.planets_id, src_idx[:, None], axis=-1)[:, 0].astype(jnp.float32)
        tgt_x = jnp.take_along_axis(state.planets_x, tgt_idx[:, None], axis=-1)[:, 0]
        tgt_y = jnp.take_along_axis(state.planets_y, tgt_idx[:, None], axis=-1)[:, 0]
        src_x = jnp.take_along_axis(state.planets_x, src_idx[:, None], axis=-1)[:, 0]
        src_y = jnp.take_along_axis(state.planets_y, src_idx[:, None], axis=-1)[:, 0]
        angle = jnp.arctan2(tgt_y - src_y, tgt_x - src_x)
        action = jnp.stack([src_id, angle, ships], axis=-1)
        action = jnp.where(is_stop[:, None], jnp.array([-1.0, 0.0, 0.0]), action)

        stopped_new = stopped | (sampled == STOP_IDX)
        lc_new = lc + jnp.where(stopped_new, 0, 1).astype(jnp.int32)

        return (budget_new, logp_sum, lc_new, stopped_new, used_src_new), \
               (action, frac_idx, is_stop, src_idx, lc_new)

    init_budget_val = init_budget(state, player)
    init_used_src = jnp.zeros((Bv, Pv), bool)

    init_carry = (init_budget_val, jnp.zeros(Bv), jnp.zeros(Bv, dtype=jnp.int32),
                  jnp.zeros(Bv, bool), init_used_src)
    (_, _, final_lc, _, final_used), (actions, frac_idx, stops, src_idx, lcs) = \
        jax.lax.scan(_step, init_carry, jnp.arange(MAX_PAIRS))

    # Transpose: scan returns [M, B, ...] → [B, M, ...]
    return jnp.transpose(actions, (1, 0, 2)), jnp.transpose(frac_idx, (1, 0)), \
           jnp.transpose(stops, (1, 0)), jnp.transpose(src_idx, (1, 0)), \
           final_lc, final_used


# ── Metrics ──

def compute_metrics(all_stops, all_fracs, all_srcs, all_actions, all_owned_counts):
    stops = np.concatenate(all_stops, axis=0)    # [N, M]
    fracs = np.concatenate(all_fracs, axis=0)    # [N, M]
    srcs = np.concatenate(all_srcs, axis=0)      # [N, M]
    actions = np.concatenate(all_actions, axis=0) # [N, M, 3]
    owned = np.concatenate(all_owned_counts, axis=0)
    N = stops.shape[0]

    # With stopped flag fix: first stop = first True in stops
    # Launch count = first stop position (or M if never stop)
    first_stop = np.argmax(stops, axis=1)
    never_stop = ~stops.any(axis=1)
    first_stop[never_stop] = M
    lc = first_stop  # number of launches = position of first STOP

    # Distinct sources per sample (up to first STOP)
    distinct_srcs = np.zeros(N, dtype=np.int32)
    for i in range(N):
        src_set = set()
        for pos in range(first_stop[i]):
            src_set.add(int(srcs[i, pos]))
        distinct_srcs[i] = len(src_set)

    # Multi-source rate
    multi_src = float((distinct_srcs >= 2).mean())
    one_to_multi = float((distinct_srcs >= 3).mean())

    # Fraction histogram
    non_stop_mask = np.zeros_like(stops, dtype=bool)
    for i in range(N):
        if first_stop[i] > 0:
            non_stop_mask[i, :first_stop[i]] = ~stops[i, :first_stop[i]]
    frac_flat = fracs[non_stop_mask].flatten()
    frac_pct = {}
    if len(frac_flat) > 0:
        frac_counts = np.bincount(frac_flat.astype(int), minlength=N_FRAC)
        frac_pct = {f'{float(FRAC_BINS[i]):.2f}': float(frac_counts[i] / max(1, frac_counts.sum()) * 100)
                    for i in range(N_FRAC)}

    # Owned planet distribution
    owned_dist = np.bincount(owned.astype(np.int32))

    return {
        'n': N,
        'avg_launches': float(lc.mean()),
        'p50_launches': float(np.median(lc.astype(float))),
        'p90_launches': float(np.percentile(lc.astype(float), 90)),
        'max_launches': int(lc.max()),
        'geq2_rate': float((lc >= 2).mean()),
        'geq3_rate': float((lc >= 3).mean()),
        'never_stop_rate': float(never_stop.mean()),
        'avg_distinct_srcs': float(distinct_srcs.mean()),
        'multi_source_rate': multi_src,
        'one_to_multi_rate': one_to_multi,
        'stop_positions': {int(i): int((first_stop == i).sum()) for i in range(M + 1)},
        'fraction_pct': frac_pct,
        'launch_dist': {int(i): int((lc == i).sum()) for i in range(int(lc.max()) + 1)},
        'owned_distribution': {int(i): int(owned_dist[i]) for i in range(len(owned_dist)) if owned_dist[i] > 0},
    }


def main():
    print(f"=== Phase 52J: Source Diversity Fix ===")
    print(f"Checkpoint: {CHECKPOINT}")

    with open(CHECKPOINT, 'rb') as f:
        params = pickle.load(f)
    ep = init_policy_params(jax.random.PRNGKey(99), num_slots=8)

    print("\nLoading eval data...")
    t0 = time.perf_counter()
    groups, n_loaded = load_eval_samples(TARGET_SAMPLES)
    print(f"Loaded {n_loaded} samples across {len(groups)} P-groups in {time.perf_counter()-t0:.0f}s")

    # ── Per-P JIT compilation ──
    print("\nCompiling eval JIT per P...")
    eval_fns = {}
    for P in sorted(groups.keys()):
        samples = groups[P]; n_b = min(B_EVAL, len(samples))
        bi = list(range(n_b)) + [0] * (B_EVAL - n_b)
        samps = [samples[i] for i in bi]
        px_b = jnp.array(np.stack([s['px'] for s in samps]))
        py_b = jnp.array(np.stack([s['py'] for s in samps]))
        ps_b = jnp.array(np.stack([s['pships'] for s in samps]))
        po_b = jnp.array(np.stack([s['powner'] for s in samps]))
        pa_b = jnp.array(np.stack([s['pactive'] for s in samps]))
        pf_b = jnp.array(np.stack([s['pf'] for s in samps]))
        gf_b = jnp.array(np.stack([s['gf'] for s in samps]))
        state_d = _make_minimal_state(B_EVAL, P, px_b, py_b, ps_b, po_b, pa_b)
        pe_d, ge_d = _encode(ep, pf_b, gf_b)

        @jax.jit
        def _eval(_st, _pe, _ge, _key, _bias, _no_rep, _rep_pen):
            _, _fi, _sto, _src, _lc, _used = sample_actions_diverse(
                params, _st, 0, _key, _bias,
                no_repeat_src=_no_rep, repeat_penalty=_rep_pen,
                planet_emb=_pe, global_emb=_ge)
            return _sto, _fi, _src, _lc, _used

        key0 = jax.random.PRNGKey(0)
        _eval(state_d, pe_d, ge_d, key0, 0.0, False, 0.0)
        jax.block_until_ready(_eval(state_d, pe_d, ge_d, key0, 0.0, False, 0.0))
        eval_fns[P] = {'fn': _eval, 'samples': samples, 'n_avail': len(samples)}
        print(f"  P={P}: compiled")

    # ── Sweep ──
    print(f"\n{'='*95}")
    print(f"{'Config':>22s} | {'avg_lc':>6s} | {'p50':>4s} | {'never':>6s} | "
          f"{'>=2':>5s} | {'>=3':>5s} | {'d_src':>5s} | {'multi%':>6s} | {'own_1':>5s} | {'frac1.0':>7s}")
    print(f"{'='*95}")

    all_results = {}
    for cfg_name, bias, no_rep, rep_pen in CONFIGS:
        all_stops = []; all_fracs = []; all_srcs = []; all_actions = []
        all_owned = []
        sd = 0

        for P in sorted(eval_fns.keys()):
            if sd >= TARGET_SAMPLES: break
            ef = eval_fns[P]; fn = ef['fn']
            n_take = min(ef['n_avail'], TARGET_SAMPLES - sd)
            for start in range(0, n_take, B_EVAL):
                end = min(start + B_EVAL, n_take)
                ab = end - start
                bi = list(range(start, end))
                if ab < B_EVAL: bi += [bi[-1]] * (B_EVAL - ab)
                samps = [ef['samples'][i] for i in bi]
                px_b = jnp.array(np.stack([s['px'] for s in samps]))
                py_b = jnp.array(np.stack([s['py'] for s in samps]))
                ps_b = jnp.array(np.stack([s['pships'] for s in samps]))
                po_b = jnp.array(np.stack([s['powner'] for s in samps]))
                pa_b = jnp.array(np.stack([s['pactive'] for s in samps]))
                pf_b = jnp.array(np.stack([s['pf'] for s in samps]))
                gf_b = jnp.array(np.stack([s['gf'] for s in samps]))
                st_b = _make_minimal_state(B_EVAL, P, px_b, py_b, ps_b, po_b, pa_b)
                pe_b, ge_b = _encode(ep, pf_b, gf_b)
                key_b = jax.random.PRNGKey(int((bias*1000+rep_pen*100)) + sd + start)
                s, f, sr, lc, used = fn(st_b, pe_b, ge_b, key_b, bias, no_rep, rep_pen)
                jax.block_until_ready(s)
                all_stops.append(np.array(s[:ab]))
                all_fracs.append(np.array(f[:ab]))
                all_srcs.append(np.array(sr[:ab]))
                all_actions.append(np.array(np.zeros((ab, M, 3))))  # dummy, not needed for metrics
                # Owned planet count
                po_np = np.array(po_b[:ab])
                owned_count = (po_np == 0).sum(axis=1).astype(np.int32)
                all_owned.append(owned_count)
                sd += ab

        m = compute_metrics(all_stops, all_fracs, all_srcs, all_actions, all_owned)
        all_results[(cfg_name, bias, no_rep, rep_pen)] = m
        cfg_label = f"{cfg_name}+b{bias:.1f}"
        own1_pct = m['owned_distribution'].get(1, 0) / m['n'] * 100
        print(f"{cfg_label:>22s} | {m['avg_launches']:6.2f} | {m['p50_launches']:4.0f} | "
              f"{m['never_stop_rate']:6.1%} | {m['geq2_rate']:5.1%} | {m['geq3_rate']:5.1%} | "
              f"{m['avg_distinct_srcs']:5.2f} | {m['multi_source_rate']:6.1%} | "
              f"{own1_pct:5.0f}% | {m['fraction_pct'].get('1.00',0):5.1f}%")

    # ── Key insight: owned planet distribution ──
    # Use first result's distribution (same data for all configs)
    first_m = list(all_results.values())[0]
    od = first_m['owned_distribution']
    print(f"\nOwned-planet distribution across {first_m['n']} eval samples:")
    for k in sorted(od.keys()):
        print(f"  {k} owned planets: {od[k]} samples ({od[k]/first_m['n']*100:.0f}%)")
    multi_potential = sum(v for k, v in od.items() if k >= 2)
    print(f"  Samples with >=2 owned planets (multi-source possible): {multi_potential}/{first_m['n']} ({multi_potential/first_m['n']*100:.0f}%)")

    # ── STOP histogram for best configs ──
    print(f"\n{'='*95}")
    print("STOP position histograms (selected configs):")
    for (cfg_name, bias, no_rep, rep_pen), m in all_results.items():
        if bias in (2.0, 3.0) and cfg_name in ('vanilla', 'no_repeat_src'):
            sp = m['stop_positions']
            hist = ' '.join([f"p{i}:{sp.get(i,0):3d}" for i in range(8)])
            print(f"  {cfg_name}+b{bias:.1f}: {hist} ... never:{sp.get(M,0):3d}  "
                  f"avg_lc={m['avg_launches']:.1f} dsrc={m['avg_distinct_srcs']:.2f}")

    # ── Recommendation ──
    print(f"\n{'='*95}")
    print("Recommendation: target avg_lc 3.0-4.5, multi_src > 0, never_stop < 5%")
    best = None
    for (cfg_name, bias, no_rep, rep_pen), m in all_results.items():
        if m['avg_launches'] < 2.0 or m['avg_launches'] > 5.0: continue
        if m['never_stop_rate'] > 0.05: continue
        if best is None or (
            m['multi_source_rate'] > best[1]['multi_source_rate'] and
            abs(m['avg_launches'] - 3.5) < abs(best[1]['avg_launches'] - 3.5) + 1.0
        ):
            best = ((cfg_name, bias, no_rep, rep_pen), m)

    if best:
        cfg, m = best
        print(f"  🏆 Best: {cfg[0]} bias={cfg[1]:.1f}")
        print(f"     avg_launches={m['avg_launches']:.2f} multi_src={m['multi_source_rate']:.1%} "
              f"d_src={m['avg_distinct_srcs']:.2f} never_stop={m['never_stop_rate']:.1%}")
    else:
        print("  No config meets criteria. Data constraint: most samples have <2 owned planets.")


if __name__ == '__main__':
    main()
