#!/usr/bin/env python3
"""Phase 52I: Eval-time stop_bias sweep.

Loads bc_best.pkl, sweeps stop_bias on 512+ eval states.
Lightweight: loads only needed samples from traces (no full prepack).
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
B_EVAL = 32; M = 12; TARGET_SAMPLES = 576  # 18 batches of 32
STOP_BIASES = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0]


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
    """Load max_samples eval states, grouped by P."""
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

                # Build state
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


def compute_metrics(all_stops, all_fracs, all_actions):
    """Compute metrics from collected eval results."""
    stops = np.concatenate(all_stops, axis=0)
    fracs = np.concatenate(all_fracs, axis=0)
    actions = np.concatenate(all_actions, axis=0)
    N = stops.shape[0]

    # Launch count: sum of non-stop actions
    lc = (~stops).sum(axis=1).astype(np.int32)
    first_stop = np.argmax(stops, axis=1)
    never_stops = ~stops.any(axis=1)
    first_stop[never_stops] = MAX_PAIRS

    # Multi-source: count unique src planets per sample
    srcs_per_sample = []
    for i in range(N):
        sample_actions = actions[i]  # [M, 3]
        src_ids = set()
        for pos in range(MAX_PAIRS):
            if stops[i, pos]: break
            src_id = int(sample_actions[pos, 0])
            if src_id >= 0:
                src_ids.add(src_id)
        srcs_per_sample.append(len(src_ids))
    srcs = np.array(srcs_per_sample)
    multi_src = float((srcs >= 2).mean())
    one_to_multi = float((srcs >= 3).mean())

    # Fraction histogram
    non_stop = ~stops
    frac_flat = fracs[non_stop].flatten()
    frac_pct = {}
    if len(frac_flat) > 0:
        frac_counts = np.bincount(frac_flat.astype(int), minlength=N_FRAC)
        frac_pct = {f'{float(FRAC_BINS[i]):.2f}': float(frac_counts[i] / max(1, frac_counts.sum()) * 100)
                    for i in range(N_FRAC)}

    return {
        'n': N,
        'avg_launches': float(lc.mean()),
        'p50_launches': float(np.median(lc)),
        'p90_launches': float(np.percentile(lc, 90)),
        'max_launches': int(lc.max()),
        'geq2_rate': float((lc >= 2).mean()),
        'geq3_rate': float((lc >= 3).mean()),
        'geq5_rate': float((lc >= 5).mean()),
        'never_stop_rate': float(never_stops.mean()),
        'multi_source_rate': multi_src,
        'one_to_multi_rate': one_to_multi,
        'stop_positions': {int(i): int((first_stop == i).sum()) for i in range(MAX_PAIRS + 1)},
        'fraction_pct': frac_pct,
        'launch_dist': {int(i): int((lc == i).sum()) for i in range(int(lc.max()) + 1)},
    }


def main():
    print(f"=== Phase 52I: STOP Bias Sweep ===")
    print(f"Checkpoint: {CHECKPOINT}")
    print(f"Target samples: {TARGET_SAMPLES}")
    print(f"Stop biases: {STOP_BIASES}")

    # Load checkpoint
    with open(CHECKPOINT, 'rb') as f:
        params = pickle.load(f)
    print("Checkpoint loaded.")

    ep = init_policy_params(jax.random.PRNGKey(99), num_slots=8)

    # Load eval data
    print("\nLoading eval data...")
    t0 = time.perf_counter()
    groups, n_loaded = load_eval_samples(TARGET_SAMPLES)
    print(f"Loaded {n_loaded} samples across {len(groups)} P-groups in {time.perf_counter()-t0:.0f}s")
    for P in sorted(groups.keys()):
        print(f"  P={P}: {len(groups[P])} samples")

    # Compile a single eval JIT — state/pe/ge passed as args (no recompile per batch)
    print("\nCompiling eval JIT (one per P)...")
    eval_fns = {}
    for P in sorted(groups.keys()):
        # Build a dummy batch for shape tracing
        samples = groups[P]
        n_b = min(B_EVAL, len(samples))
        dummy_bi = list(range(n_b)) + [0] * (B_EVAL - n_b)
        px_b = jnp.array(np.stack([samples[i]['px'] for i in dummy_bi]))
        py_b = jnp.array(np.stack([samples[i]['py'] for i in dummy_bi]))
        ps_b = jnp.array(np.stack([samples[i]['pships'] for i in dummy_bi]))
        po_b = jnp.array(np.stack([samples[i]['powner'] for i in dummy_bi]))
        pa_b = jnp.array(np.stack([samples[i]['pactive'] for i in dummy_bi]))
        pf_b = jnp.array(np.stack([samples[i]['pf'] for i in dummy_bi]))
        gf_b = jnp.array(np.stack([samples[i]['gf'] for i in dummy_bi]))

        state_dummy = _make_minimal_state(B_EVAL, P, px_b, py_b, ps_b, po_b, pa_b)
        pe_dummy, ge_dummy = _encode(ep, pf_b, gf_b)

        @jax.jit
        def _eval_fn(_state, _pe, _ge, _key, _bias):
            _acts, _, _, _info = sample_actions_with_bias(
                params, _state, 0, _key, _bias,
                planet_emb=_pe, global_emb=_ge)
            return _info['stops'], _info['frac_idx'], _acts

        # Warmup compile
        key0 = jax.random.PRNGKey(0)
        _eval_fn(state_dummy, pe_dummy, ge_dummy, key0, 0.0)
        jax.block_until_ready(_eval_fn(state_dummy, pe_dummy, ge_dummy, key0, 0.0))
        print(f"  P={P}: compiled")

        eval_fns[P] = {
            'fn': _eval_fn,
            'samples': samples,
            'n_avail': len(samples),
        }

    # ── Sweep ──
    print(f"\n{'='*85}")
    header = (f"{'Bias':>5s} | {'avg_lc':>7s} | {'p50':>5s} | {'p90':>5s} | {'never':>7s} | "
              f"{'>=2':>6s} | {'>=3':>6s} | {'multi':>6s} | {'frac1.0':>7s} | {'dist'}")
    print(header)
    print(f"{'='*85}")

    all_results = {}
    for bias in STOP_BIASES:
        all_stops = []; all_fracs = []; all_actions = []
        samples_done = 0

        for P in sorted(eval_fns.keys()):
            if samples_done >= TARGET_SAMPLES: break
            ef = eval_fns[P]
            eval_fn = ef['fn']
            n_avail = ef['n_avail']
            n_take = min(n_avail, TARGET_SAMPLES - samples_done)

            for start in range(0, n_take, B_EVAL):
                end = min(start + B_EVAL, n_take)
                actual_b = end - start
                bi = list(range(start, end))
                if actual_b < B_EVAL:
                    bi = bi + [bi[-1]] * (B_EVAL - actual_b)

                samps = [ef['samples'][i] for i in bi]
                px_bb = jnp.array(np.stack([s['px'] for s in samps]))
                py_bb = jnp.array(np.stack([s['py'] for s in samps]))
                ps_bb = jnp.array(np.stack([s['pships'] for s in samps]))
                po_bb = jnp.array(np.stack([s['powner'] for s in samps]))
                pa_bb = jnp.array(np.stack([s['pactive'] for s in samps]))
                pf_bb = jnp.array(np.stack([s['pf'] for s in samps]))
                gf_bb = jnp.array(np.stack([s['gf'] for s in samps]))

                state_bb = _make_minimal_state(B_EVAL, P, px_bb, py_bb, ps_bb, po_bb, pa_bb)
                pe_bb, ge_bb = _encode(ep, pf_bb, gf_bb)

                key_b = jax.random.PRNGKey(int(bias * 100000) + samples_done + start)
                s, f, a = eval_fn(state_bb, pe_bb, ge_bb, key_b, bias)
                jax.block_until_ready(s)

                all_stops.append(np.array(s[:actual_b]))
                all_fracs.append(np.array(f[:actual_b]))
                all_actions.append(np.array(a[:actual_b]))
                samples_done += actual_b

        metrics = compute_metrics(all_stops, all_fracs, all_actions)
        all_results[bias] = metrics

        frac1 = metrics['fraction_pct'].get('1.00', 0.0)
        # Build distribution string
        ld = metrics['launch_dist']
        dist_str = ','.join([f"{k}:{ld.get(k,0)}" for k in sorted(ld.keys())[:8]])
        print(f"{bias:5.1f} | {metrics['avg_launches']:7.2f} | {metrics['p50_launches']:5.0f} | "
              f"{metrics['p90_launches']:5.0f} | {metrics['never_stop_rate']:7.1%} | "
              f"{metrics['geq2_rate']:6.1%} | {metrics['geq3_rate']:6.1%} | "
              f"{metrics['multi_source_rate']:6.1%} | {frac1:7.1f}% | {dist_str}")

    # ── STOP position histogram ──
    print(f"\n{'='*85}")
    print("STOP position histograms (first 8 positions):")
    for bias in STOP_BIASES:
        m = all_results[bias]
        sp = m['stop_positions']
        hist = ' '.join([f"p{i}:{sp.get(i,0):3d}" for i in range(8)])
        never = sp.get(MAX_PAIRS, 0)
        print(f"  bias={bias:4.1f}: {hist} ... never_stop:{never:3d}")

    # ── Recommendation ──
    print(f"\n{'='*85}")
    print("Recommendation (target: avg_launches 3.0-4.5, never_stop < 5%):")
    candidates = []
    for bias in STOP_BIASES:
        m = all_results[bias]
        if 2.5 <= m['avg_launches'] <= 4.5:
            candidates.append((bias, m))
            print(f"  ✅ bias={bias:.1f}: avg={m['avg_launches']:.1f} never_stop={m['never_stop_rate']:.1%} "
                  f">=2={m['geq2_rate']:.1%} >=3={m['geq3_rate']:.1%} multi_src={m['multi_source_rate']:.1%}")

    if candidates:
        # Pick best: closest to 3.5 avg launches with low never_stop
        best = min(candidates, key=lambda x: abs(x[1]['avg_launches'] - 3.5) + x[1]['never_stop_rate'] * 10)
        print(f"\n  🏆 Best: bias={best[0]:.1f}")
    else:
        print("  No bias achieves 2.5-4.5 avg launches. Consider wider range or train-time stop_weight.")


# ── Biased sampling (modified from pair_policy.sample_actions) ──

def sample_actions_with_bias(params, state, player, key, stop_bias,
                              planet_emb=None, global_emb=None):
    """sample_actions with stop_bias added to STOP logit at each autoregressive step."""
    Bv = state.planets_active.shape[0]; Pv = state.planets_active.shape[1]
    STOP_IDX = Pv * Pv

    def _step(carry, step_idx):
        budget, logp_sum, lc = carry
        pl, sl = compute_pair_logits_at_step(
            params, planet_emb, global_emb, state, player, budget, step_idx)
        all_l = jnp.concatenate([pl.reshape(Bv, Pv * Pv), sl[:, None] + stop_bias], axis=-1)
        all_lp = jax.nn.log_softmax(all_l, axis=-1)
        gumbel = -jnp.log(-jnp.log(jax.random.uniform(
            jax.random.fold_in(key, step_idx), (Bv, Pv * Pv + 1)) + 1e-8) + 1e-8)
        sampled = jnp.argmax(all_l + gumbel, axis=-1)
        is_stop = (sampled == STOP_IDX)
        src_idx = sampled // Pv; tgt_idx = sampled % Pv
        logp = all_lp[jnp.arange(Bv), sampled]

        fl = compute_fraction_logits(params, planet_emb, src_idx, tgt_idx)
        frac_lp = jax.nn.log_softmax(fl, axis=-1)
        frac_key = jax.random.fold_in(key, step_idx * 1000 + 1)
        frac_gumbel = -jnp.log(-jnp.log(jax.random.uniform(frac_key, (Bv, N_FRAC)) + 1e-8) + 1e-8)
        frac_idx = jnp.argmax(fl + frac_gumbel, axis=-1)
        frac_logp = frac_lp[jnp.arange(Bv), frac_idx]

        budget_new, ships = apply_virtual_launch(budget, src_idx, frac_idx, state)
        budget_new = jnp.where(is_stop[:, None].repeat(Pv, axis=1), budget, budget_new)

        src_id = jnp.take_along_axis(state.planets_id, src_idx[:, None], axis=-1)[:, 0].astype(jnp.float32)
        tgt_x = jnp.take_along_axis(state.planets_x, tgt_idx[:, None], axis=-1)[:, 0]
        tgt_y = jnp.take_along_axis(state.planets_y, tgt_idx[:, None], axis=-1)[:, 0]
        src_x = jnp.take_along_axis(state.planets_x, src_idx[:, None], axis=-1)[:, 0]
        src_y = jnp.take_along_axis(state.planets_y, src_idx[:, None], axis=-1)[:, 0]
        angle = jnp.arctan2(tgt_y - src_y, tgt_x - src_x)
        action = jnp.stack([src_id, angle, ships], axis=-1)
        action = jnp.where(is_stop[:, None], jnp.array([-1.0, 0.0, 0.0]), action)

        logp_sum = logp_sum + logp + jnp.where(is_stop, 0.0, frac_logp)
        lc_new = lc + jnp.where(is_stop, 0, 1).astype(jnp.int32)
        return (budget_new, logp_sum, lc_new), (action, frac_idx, is_stop, lc_new)

    init_carry = (init_budget(state, player),
                  jnp.zeros(Bv), jnp.zeros(Bv, dtype=jnp.int32))
    (_, _, final_lc), (actions, frac_idx, stops, lcs) = \
        jax.lax.scan(_step, init_carry, jnp.arange(MAX_PAIRS))
    actions_t = jnp.transpose(actions, (1, 0, 2))
    return actions_t, jnp.zeros(Bv), jnp.zeros(Bv), {
        'stops': jnp.transpose(stops, (1, 0)),
        'frac_idx': jnp.transpose(frac_idx, (1, 0)),
        'launch_count': final_lc,
    }


if __name__ == '__main__':
    main()
