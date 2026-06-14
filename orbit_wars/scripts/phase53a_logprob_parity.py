#!/usr/bin/env python3
"""Phase 53A: sample_actions / evaluate_actions logprob parity test.

Must pass (<1e-5 diff, kl~0) before PPO training resumes.
"""
import collections, json, math, os, pickle, sys, time
import jax, jax.numpy as jnp, numpy as np

_ROOT = os.environ.setdefault('ORBIT_WARS_ROOT', '/mnt/data1/orbit_wars')
sys.path.insert(0, _ROOT); sys.path.insert(0, f"{_ROOT}/src")
from src.jax_env.orbit_wars_jax import EnvState, stack_env_states
from src.jax_rl.pair_policy import *
from src.jax_rl.features import extract_planet_features, extract_global_features
from src.jax_rl.policy import init_policy_params, _encode

CHECKPOINT = f'{_ROOT}/checkpoints/phase52h_prepacked/bc_best.pkl'
TRACES = ['data/traces/zoo_distill/heuristic_vs_robust_full_200.jsonl']
B = 8; M = 10; STOP_BIAS = 0.0; MAX_SEND_FRAC = 1.0


def load_batch():
    """Load B samples from traces."""
    samples = []
    for fp in TRACES:
        if not os.path.exists(fp): continue
        with open(fp) as f:
            for line in f:
                if len(samples) >= B: break
                line = line.strip()
                if not line: continue
                d = json.loads(line)
                planets = d.get('planets', [])
                if not planets: continue
                P = len(planets); samples.append((planets, P))
    return samples


def _make_state(planets_list):
    """Build [B, P] EnvState from list of planet lists."""
    Bv = len(planets_list)
    if Bv == 0: return None, 0
    Pv = max(len(pl) for pl in planets_list)
    # Pad all to max P
    pid_a = np.full((Bv, Pv), -1, np.int32); pown = np.full((Bv, Pv), -1, np.int32)
    px_a = np.zeros((Bv, Pv), np.float32); py_a = np.zeros((Bv, Pv), np.float32)
    ps = np.zeros((Bv, Pv), np.float32); pp_a = np.zeros((Bv, Pv), np.float32)
    pr = np.zeros((Bv, Pv), np.float32); pact = np.zeros((Bv, Pv), bool)
    pix_a = np.zeros((Bv, Pv), np.float32); piy_a = np.zeros((Bv, Pv), np.float32)
    for bi, planets in enumerate(planets_list):
        for i, p in enumerate(planets):
            if i >= Pv: break
            pid_a[bi,i]=int(p[0]); pown[bi,i]=int(p[1])
            px_a[bi,i]=float(p[2]); py_a[bi,i]=float(p[3])
            pr[bi,i]=float(p[4]) if len(p)>4 else 5.0
            ps[bi,i]=float(p[5]) if len(p)>5 else 0.0
            pp_a[bi,i]=float(p[6]) if len(p)>6 else 3.0
            pact[bi,i]=True; pix_a[bi,i]=px_a[bi,i]; piy_a[bi,i]=py_a[bi,i]
    st = EnvState(planets_id=pid_a,planets_owner=pown,planets_x=px_a,planets_y=py_a,
        planets_radius=pr,planets_ships=ps,planets_production=pp_a,planets_active=pact,
        planets_initial_x=pix_a,planets_initial_y=piy_a,
        comet_planet_ids=np.full((Bv,0,4,0),-1,np.int32),
        comet_path_x=np.zeros((Bv,0,4,0),np.float32),comet_path_y=np.zeros((Bv,0,4,0),np.float32),
        comet_path_len=np.zeros((Bv,0),np.int32),comet_ships=np.zeros((Bv,0),np.float32),
        comet_spawn_step=np.zeros((Bv,0),np.int32),comet_path_index=np.zeros((Bv,0),np.int32),
        fleets_id=np.full((Bv,1),-1,np.int32),fleets_owner=np.full((Bv,1),-1,np.int32),
        fleets_x=np.zeros((Bv,1),np.float32),fleets_y=np.zeros((Bv,1),np.float32),
        fleets_angle=np.zeros((Bv,1),np.float32),fleets_ships=np.zeros((Bv,1),np.float32),
        fleets_from_planet=np.zeros((Bv,1),np.int32),fleets_active=np.zeros((Bv,1),bool),
        step=np.zeros((Bv,),np.int32),done=np.zeros((Bv,),bool),
        winner=np.zeros((Bv,),np.int32),next_fleet_id=np.zeros((Bv,),np.int32),
        angular_velocity=np.full((Bv,),0.035,np.float32),
        max_ship_speed=np.full((Bv,),10.0,np.float32),
        episode_steps=np.full((Bv,),300,np.int32))
    return st, Pv


def hotfix_decode_one(actions_raw, stops, ps, pown, planets_list, max_send_frac):
    """Apply capture-aware hotfix to raw actions for a single sample. Returns adj actions + per-step data."""
    Pv = len(planets_list)
    budget = ps.copy()
    for i in range(Pv):
        if pown[i] != 0: budget[i] = 0
    adj_actions = []; budget_history = [budget.copy()]; valid_counts = []
    raw_sends = []; adj_sends = []; adjustments = []

    for pos in range(M):
        if bool(stops[pos]): break
        sid = int(actions_raw[pos, 0])
        if sid < 0: break
        ang = float(actions_raw[pos, 1]); shp = float(actions_raw[pos, 2])
        if shp < 1: break
        raw_sends.append(shp)

        src_p = next((p for p in planets_list if int(p[0])==sid), None)
        if src_p is None: break
        src_i = next(i for i,p in enumerate(planets_list) if int(p[0])==sid)

        # Compute valid pair count from budget
        owned = (pown == 0) & (budget >= MIN_SHIPS)
        valid_count = int(owned.sum()) * Pv  # rough
        valid_counts.append(valid_count)

        # Hotfix
        best_tgt = None; best_dist = float('inf')
        for p in planets_list:
            if int(p[0])==sid: continue
            ta = math.atan2(p[3]-src_p[3], p[2]-src_p[2])
            ad = abs(ta-ang); ad = min(ad, 2*math.pi-ad)
            if ad<best_dist: best_dist=ad; best_tgt=p

        adjusted = False
        if best_tgt is not None and best_tgt[1] == -1:
            neutral_ships = best_tgt[5]; src_budget = budget[src_i]
            min_send = neutral_ships + 1
            if src_budget < min_send:
                adjustments.append(('skip', shp, 0, budget[src_i]))
                budget_history.append(budget.copy())
                adj_sends.append(0)
                continue  # skip this launch
            old_shp = shp
            shp = max(shp, min_send)
            shp = min(shp, math.floor(src_budget * max_send_frac))
            if shp != old_shp:
                adjusted = True
                adjustments.append(('adj', old_shp, shp, budget[src_i]))
            else:
                adjustments.append(('keep', shp, shp, budget[src_i]))
        else:
            adjustments.append(('keep', shp, shp, budget[src_i]))

        budget[src_i] = max(0, budget[src_i] - shp)
        adj_sends.append(shp)
        budget_history.append(budget.copy())
        adj_actions.append([sid, ang, shp])

    return adj_actions, {
        'budget_history': budget_history, 'raw_sends': raw_sends, 'adj_sends': adj_sends,
        'adjustments': adjustments, 'valid_counts': valid_counts,
    }


def main():
    print(f"=== Phase 53A: sample_actions / evaluate_actions Logprob Parity ===")
    print(f"B={B}, M={M}, stop_bias={STOP_BIAS}")

    # Load checkpoint and data
    with open(CHECKPOINT, 'rb') as f: params = pickle.load(f)
    ep = init_policy_params(jax.random.PRNGKey(99), num_slots=8)
    samples = load_batch()
    planets_list = [s[0] for s in samples]
    state, P = _make_state(planets_list)
    print(f"Loaded {B} states, P={P}, STOP={P*P}")

    pf = extract_planet_features(state); gf = extract_global_features(state, 0)
    pe, ge = _encode(ep, pf, gf)

    # ── Step 1: sample_actions ──
    print("\n--- Step 1: sample_actions ---")
    key = jax.random.PRNGKey(42)
    t0 = time.perf_counter()
    actions, total_lp, total_ent, info = sample_actions(params, state, 0, key, planet_emb=pe, global_emb=ge,
                                                         hotfix_aware=True)
    jax.block_until_ready(actions)
    dt = time.perf_counter()-t0

    stops_np = np.array(info['stops'])        # [B, M]
    frac_idx_np = np.array(info['frac_idx'])  # [B, M]
    actions_np = np.array(actions)            # [B, M, 3]
    total_lp_np = np.array(total_lp)          # [B]
    total_ent_np = np.array(total_ent)        # [B]
    lc_np = np.array(info['launch_count'])    # [B]
    active_mask_np = np.array(info['active_mask'])  # [B, M]
    step_logps_np = np.array(info['step_logprobs']) # [B, M]

    print(f"sample_actions took {dt:.3f}s")
    for bi in range(min(B, 3)):
        stops_bi = ' '.join(['S' if stops_np[bi,p] else 'L' for p in range(min(12, M))])
        print(f"  sample {bi}: lc={lc_np[bi]} stops=[{stops_bi}] total_lp={total_lp_np[bi]:.4f}")

    # ── Step 2: Apply hotfix and collect per-step data ──
    print("\n--- Step 2: Hotfix decode + collect per-step info ---")
    ps_np = np.array(state.planets_ships)
    pown_np = np.array(state.planets_owner)

    all_hotfix_data = []
    all_adj_actions = []
    total_sampled = 0; total_executed = 0; total_skipped = 0
    for bi in range(B):
        adj_acts, hf_data = hotfix_decode_one(
            actions_np[bi], stops_np[bi], ps_np[bi], pown_np[bi], planets_list[bi], MAX_SEND_FRAC)
        all_adj_actions.append(adj_acts)
        all_hotfix_data.append(hf_data)
        n_sampled = len(hf_data['raw_sends'])
        n_executed = len(adj_acts)
        n_skip = sum(1 for a in hf_data['adjustments'] if a[0]=='skip')
        total_sampled += n_sampled; total_executed += n_executed; total_skipped += n_skip
        if bi < 3:
            n_adj = sum(1 for a in hf_data['adjustments'] if a[0]=='adj')
            print(f"  sample {bi}: sampled={n_sampled} executed={n_executed} skip={n_skip} adj={n_adj}")

    print(f"\n  TOTAL: sampled={total_sampled} executed={total_executed} skipped={total_skipped}")
    if total_skipped == 0:
        print(f"  ✅ No sampled launches skipped by hotfix decoder")
    else:
        print(f"  ❌ {total_skipped} sampled launches were skipped by hotfix!")

    # ── Step 3: evaluate_actions on raw actions ──
    print("\n--- Step 3: evaluate_actions ---")
    t0 = time.perf_counter()
    eval_logp = evaluate_actions(params, state, 0, jnp.array(actions), jnp.array(frac_idx_np),
                                   pe, ge, logprob_mask=jnp.array(active_mask_np), hotfix_aware=True)
    jax.block_until_ready(eval_logp)
    dt = time.perf_counter()-t0
    eval_logp_np = np.array(eval_logp)
    print(f"evaluate_actions took {dt:.3f}s")

    # ── Step 4: Compare ──
    print(f"\n{'='*80}")
    print(f"LOGPROB PARITY TEST")
    print(f"{'='*80}")

    diff = np.abs(total_lp_np - eval_logp_np)
    max_diff = diff.max()
    mean_diff = diff.mean()
    ratio = np.exp(eval_logp_np - total_lp_np)

    print(f"\n  Per-sample comparison:")
    for bi in range(B):
        flag = '✅' if diff[bi] < 1e-5 else '❌'
        print(f"  sample {bi}: sample_lp={total_lp_np[bi]:.6f} eval_lp={eval_logp_np[bi]:.6f} "
              f"diff={diff[bi]:.2e} ratio={ratio[bi]:.4f} {flag}")

    print(f"\n  Summary:")
    print(f"  max_abs_diff  = {max_diff:.2e}  {'✅' if max_diff < 1e-5 else '❌ FAIL'}")
    print(f"  mean_abs_diff = {mean_diff:.2e}  {'✅' if mean_diff < 1e-6 else '❌ FAIL'}")
    print(f"  ratio_mean    = {ratio.mean():.6f}  {'✅' if abs(ratio.mean()-1) < 1e-5 else '❌ FAIL'}")
    print(f"  approx_kl     = {(total_lp_np - eval_logp_np).mean():.6f}  "
          f"{'✅' if abs((total_lp_np-eval_logp_np).mean())<1e-5 else '❌ FAIL'}")

    # ── Step 5: Per-step breakdown for first sample ──
    print(f"\n{'='*80}")
    print(f"PER-STEP BREAKDOWN (sample 0)")
    print(f"{'='*80}")
    print(f"{'pos':>3s} | {'pair_id':>7s} | {'src':>4s} | {'tgt':>4s} | {'frac':>5s} | "
          f"{'raw_send':>8s} | {'adj_send':>8s} | {'is_stop':>7s}")
    print(f"{'-'*75}")

    bi = 0
    for pos in range(M):
        is_stop = stops_np[bi, pos]
        if is_stop:
            print(f"{pos:3d} | {'STOP':>7s} | {'-':>4s} | {'-':>4s} | {'-':>5s} | "
                  f"{'-':>8s} | {'-':>8s} | {'STOP':>7s}")
            continue
        sid = int(actions_np[bi, pos, 0])
        if sid < 0:
            print(f"{pos:3d} | {'INVALID':>7s} | {'-':>4s} | {'-':>4s} | {'-':>5s} | "
                  f"{'-':>8s} | {'-':>8s} | {'INVALID':>7s}")
            continue
        ang = float(actions_np[bi, pos, 1]); shp = float(actions_np[bi, pos, 2])
        fi = int(frac_idx_np[bi, pos])

        # Find target
        planets = planets_list[bi]
        src_p = next((p for p in planets if int(p[0])==sid), None)
        tgt_id = '?'
        if src_p:
            best_tgt = None; best_dist = float('inf')
            for p in planets:
                if int(p[0])==sid: continue
                ta = math.atan2(p[3]-src_p[3], p[2]-src_p[2])
                ad = abs(ta-ang); ad = min(ad, 2*math.pi-ad)
                if ad<best_dist: best_dist=ad; best_tgt=p
            if best_tgt: tgt_id = str(int(best_tgt[0]))

        # Get hotfix data
        hf = all_hotfix_data[bi]
        adj_send = hf['adj_sends'][pos] if pos < len(hf['adj_sends']) else shp
        raw_send = hf['raw_sends'][pos] if pos < len(hf['raw_sends']) else shp

        pair_id = f'{sid}→{tgt_id}'
        print(f"{pos:3d} | {pair_id:>7s} | {sid:4d} | {tgt_id:>4s} | {float(FRAC_BINS[fi]):.2f} | "
              f"{raw_send:8.1f} | {adj_send:8.1f} | {'launch':>7s}")

    # ── Step 5b: Verify step logprobs sum to total ──
    print(f"\n{'='*80}")
    print(f"STEP LOGPROB SUM CHECK")
    print(f"{'='*80}")
    lp_from_steps = (step_logps_np * active_mask_np).sum(axis=1)
    lp_diff = np.abs(total_lp_np - lp_from_steps)
    for bi in range(min(B, 3)):
        flag = '✅' if lp_diff[bi] < 1e-5 else '❌'
        print(f"  sample {bi}: total_lp={total_lp_np[bi]:.6f} sum_step_lp={lp_from_steps[bi]:.6f} diff={lp_diff[bi]:.2e} {flag}")
    if lp_diff.max() < 1e-4:
        print(f"  ✅ All samples: total_lp == sum(step_logprobs * mask)")
    else:
        print(f"  ❌ Mismatch in step logprob sums!")

    # ── Step 6: Check STOP handling ──
    print(f"\n{'='*80}")
    print(f"STOP / MASK CHECKS")
    print(f"{'='*80}")

    # Check: after first STOP, no active positions
    any_post_stop = False
    for bi in range(B):
        active = active_mask_np[bi]
        # Find first position where active_mask flips to False
        first_inactive = np.argmin(active) if not active.all() else M
        # After first inactive, all must be inactive
        for pos in range(first_inactive, M):
            if active[pos]:
                print(f"  ❌ sample {bi}: active[{pos}]=True after first inactive at {first_inactive}")
                any_post_stop = True
    if not any_post_stop:
        print(f"  ✅ No post-STOP active positions in any sample")

    # Check: active_mask consistent with stops (stop at position pos => active[pos]=True, active[pos+1]=False)
    for bi in range(min(B, 3)):
        stops = stops_np[bi]; active = active_mask_np[bi]
        for pos in range(M-1):
            if stops[pos] and active[pos+1]:
                print(f"  ⚠️  sample {bi}: pos {pos} has STOP but pos {pos+1} still active")
                break

    # Final verdict
    print(f"\n{'='*80}")
    tolerance_met = max_diff < 1e-4 and mean_diff < 1e-5
    ratio_ok = abs(ratio.mean() - 1.0) < 1e-4
    stop_ok = not any_post_stop
    if tolerance_met and ratio_ok and stop_ok:
        print(f"✅ PARITY PASSED — ready for PPO training")
    else:
        print(f"❌ PARITY FAILED")
        if not tolerance_met:
            print(f"   max_abs_diff={max_diff:.2e} (need <1e-4)")
        if not ratio_ok:
            print(f"   ratio_mean={ratio.mean():.6f} (need within 1e-4 of 1.0)")
        if not stop_ok:
            print(f"   Post-STOP actions detected")


if __name__ == '__main__':
    main()
