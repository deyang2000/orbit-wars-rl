#!/usr/bin/env python3
"""Phase 52M v2: Properly-mixed BC Fine-tune.

Early-first loading, explicit ratios, dataset audit.
"""
import collections, json, math, os, pickle, sys, time
import jax, jax.numpy as jnp, numpy as np, optax

_ROOT = os.environ.setdefault('ORBIT_WARS_ROOT', '/mnt/data1/orbit_wars')
sys.path.insert(0, _ROOT); sys.path.insert(0, f"{_ROOT}/src")
from src.jax_env.orbit_wars_jax import EnvState
from src.jax_rl.pair_policy import *
from src.jax_rl.features import extract_planet_features, extract_global_features
from src.jax_rl.policy import init_policy_params, _encode

EARLY_TRACES = ['data/traces/early_game/overnight_hotfix_vs_random.jsonl',
                'data/traces/early_game/overnight_hotfix_vs_active_random.jsonl',
                'data/traces/early_game/hotfix_vs_random.jsonl',
                'data/traces/early_game/hotfix_vs_active_random.jsonl']
MID_TRACES = ['data/traces/zoo_distill/heuristic_vs_robust_full_200.jsonl',
              'data/traces/zoo_distill/robust_vs_heuristic_full_200.jsonl',
              'data/traces/zoo_distill/lb1224_vs_heuristic_full_200.jsonl']

TOTAL_SAMPLES = int(sys.argv[1]) if len(sys.argv) > 1 else 200000
EPOCHS       = int(sys.argv[2]) if len(sys.argv) > 2 else 10
LR           = float(sys.argv[3]) if len(sys.argv) > 3 else 3e-4
EARLY_RATIO  = float(sys.argv[4]) if len(sys.argv) > 4 else 0.40
MID_RATIO    = float(sys.argv[5]) if len(sys.argv) > 5 else 0.40
RUN_TAG      = sys.argv[6] if len(sys.argv) > 6 else 'default'
B = 32; M = 12
EARLY_RATIO = 0.40; MID_RATIO = 0.40  # hardcase = rest (0.20)
INIT_CKPT = f'{_ROOT}/checkpoints/phase52h_prepacked/bc_best.pkl'
RUN_ID = f's{TOTAL_SAMPLES}_e{EPOCHS}_er{EARLY_RATIO}_mr{MID_RATIO}'.replace('.','p')
OUT = f'{_ROOT}/checkpoints/phase52m_{RUN_ID}_{RUN_TAG}'; os.makedirs(OUT, exist_ok=True)


def _make_single_state(planets, P):
    pid = np.full((1, P), -1, np.int32); pown = np.full((1, P), -1, np.int32)
    px = np.zeros((1, P), np.float32); py = np.zeros((1, P), np.float32)
    pr = np.zeros((1, P), np.float32); ps = np.zeros((1, P), np.float32)
    pp = np.zeros((1, P), np.float32); pact = np.zeros((1, P), bool)
    pix = np.zeros((1, P), np.float32); piy = np.zeros((1, P), np.float32)
    for i, p in enumerate(planets):
        if i >= P: break
        pid[0, i] = int(p[0]); pown[0, i] = int(p[1])
        px[0, i] = float(p[2]); py[0, i] = float(p[3])
        pr[0, i] = float(p[4]) if len(p) > 4 else 5.0
        ps[0, i] = float(p[5]) if len(p) > 5 else 0.0
        pp[0, i] = float(p[6]) if len(p) > 6 else 3.0; pact[0, i] = True
        pix[0, i] = px[0, i]; piy[0, i] = py[0, i]
    return EnvState(planets_id=pid,planets_owner=pown,planets_x=px,planets_y=py,
        planets_radius=pr,planets_ships=ps,planets_production=pp,planets_active=pact,
        planets_initial_x=pix,planets_initial_y=piy,
        comet_planet_ids=np.full((1,0,4,0),-1,np.int32),
        comet_path_x=np.zeros((1,0,4,0),np.float32),comet_path_y=np.zeros((1,0,4,0),np.float32),
        comet_path_len=np.zeros((1,0),np.int32),comet_ships=np.zeros((1,0),np.float32),
        comet_spawn_step=np.zeros((1,0),np.int32),comet_path_index=np.zeros((1,0),np.int32),
        fleets_id=np.full((1,1),-1,np.int32),fleets_owner=np.full((1,1),-1,np.int32),
        fleets_x=np.zeros((1,1),np.float32),fleets_y=np.zeros((1,1),np.float32),
        fleets_angle=np.zeros((1,1),np.float32),fleets_ships=np.zeros((1,1),np.float32),
        fleets_from_planet=np.zeros((1,1),np.int32),fleets_active=np.zeros((1,1),bool),
        step=np.zeros((1,),np.int32),done=np.zeros((1,),bool),
        winner=np.zeros((1,),np.int32),next_fleet_id=np.zeros((1,),np.int32),
        angular_velocity=np.array([0.035],np.float32),max_ship_speed=np.array([10.0],np.float32),
        episode_steps=np.array([300],np.int32))


def _make_minimal_state(Bv, Pv, px, py, pships, powner, pactive):
    return EnvState(planets_id=jnp.full((Bv,Pv),-1,jnp.int32),
        planets_owner=powner,planets_x=px,planets_y=py,
        planets_radius=jnp.ones((Bv,Pv),jnp.float32)*5.0,
        planets_ships=pships,planets_production=jnp.ones((Bv,Pv),jnp.float32)*3.0,
        planets_active=pactive,planets_initial_x=px,planets_initial_y=py,
        comet_planet_ids=jnp.zeros((Bv,0,4,0),jnp.int32),
        comet_path_x=jnp.zeros((Bv,0,4,0),jnp.float32),comet_path_y=jnp.zeros((Bv,0,4,0),jnp.float32),
        comet_path_len=jnp.zeros((Bv,0),jnp.int32),comet_ships=jnp.zeros((Bv,0),jnp.float32),
        comet_spawn_step=jnp.zeros((Bv,0),jnp.int32),comet_path_index=jnp.zeros((Bv,0),jnp.int32),
        fleets_id=jnp.full((Bv,1),-1,jnp.int32),fleets_owner=jnp.full((Bv,1),-1,jnp.int32),
        fleets_x=jnp.zeros((Bv,1),jnp.float32),fleets_y=jnp.zeros((Bv,1),jnp.float32),
        fleets_angle=jnp.zeros((Bv,1),jnp.float32),fleets_ships=jnp.zeros((Bv,1),jnp.float32),
        fleets_from_planet=jnp.zeros((Bv,1),jnp.int32),fleets_active=jnp.zeros((Bv,1),bool),
        step=jnp.zeros((Bv,),jnp.int32),done=jnp.zeros((Bv,),bool),
        winner=jnp.zeros((Bv,),jnp.int32),next_fleet_id=jnp.zeros((Bv,),jnp.int32),
        angular_velocity=jnp.array([0.035],jnp.float32),max_ship_speed=jnp.array([10.0],jnp.float32),
        episode_steps=jnp.array([300],jnp.int32))


def load_traces(file_list, max_samples, tag):
    """Load traces, return per-P lists + audit stats."""
    acc = collections.defaultdict(lambda: {'pf':[],'gf':[],'px':[],'py':[],'pships':[],
        'powner':[],'pactive':[],'bgt':[],'pid':[],'fid':[],'sm':[],'fm':[]})
    total = 0; skipped_budget = 0; skipped_nolaunch = 0
    audit = {'step_le50':0, 'owned_le5':0, 'neutral_tgt':0, 'cap_success':0,
             'src_ships_le50':0, 'cap_sufficient':0, 'total':0}

    for fp in file_list:
        if not os.path.exists(fp): continue
        if total >= max_samples: break
        with open(fp) as f:
            for line in f:
                if total >= max_samples: break
                line = line.strip()
                if not line: continue
                d = json.loads(line); step_val = d.get('step', 999)
                planets = d.get('planets', []); moves = d.get('expert_moves', [])
                if not moves or not planets: continue
                P = len(planets)
                pid_to_idx = {int(p[0]): i for i, p in enumerate(planets)}
                p_ships = {int(p[0]): float(p[5]) if len(p) > 5 else 0 for p in planets}
                p_pos = {int(p[0]): (float(p[2]), float(p[3])) if len(p) > 3 else (0,0) for p in planets}
                st = _make_single_state(planets, P)
                init_b = init_budget(st, 0); budget_np = np.array(init_b[0])
                px_np = np.array(st.planets_x[0]); py_np = np.array(st.planets_y[0])
                ps_np = np.array(st.planets_ships[0])
                po_np = np.array(st.planets_owner[0]); pa_np = np.array(st.planets_active[0])
                pf_np = np.array(extract_planet_features(st)[0])
                gf_np = np.array(extract_global_features(st, 0)[0])

                # Parse expert moves
                launches = []
                for m in moves:
                    if len(m) < 3: continue
                    sid = int(m[0]); ang = float(m[1]); ships = float(m[2])
                    if sid < 0 or ships < 1: continue
                    xy = p_pos.get(sid)
                    if xy is None: continue
                    bt, bd = None, float('inf')
                    for p in planets:
                        tid = int(p[0])
                        if tid == sid: continue
                        tx, ty = p_pos[tid]
                        ta = math.atan2(ty - xy[1], tx - xy[0])
                        ad = abs(ta - ang); ad = min(ad, 6.2832 - ad)
                        if ad < bd: bd = ad; bt = tid
                    if bt is None: continue
                    frac = min(1.0, ships / max(1.0, p_ships.get(sid, ships)))
                    fi = int(np.argmin(np.abs(FRAC_BINS - frac)))
                    launches.append((sid, bt, fi, ships))

                if not launches: skipped_nolaunch += 1; continue
                n = min(len(launches), M)
                bs = np.zeros((M, P), np.float32); bs[0] = budget_np
                pi = np.full(M, -1, np.int32); fi_arr = np.zeros(M, np.int32)
                sm = np.zeros(M, np.float32); fm = np.zeros(M, np.float32)
                for pos in range(n):
                    sid, tid, fi, ships_sent = launches[pos]
                    si = pid_to_idx.get(sid, -1); ti = pid_to_idx.get(tid, -1)
                    if si < 0 or ti < 0: continue
                    pi[pos] = si * P + ti; fi_arr[pos] = fi
                    sm[pos] = 1.0; fm[pos] = 1.0
                    ss = float(ships_sent)
                    budget_np[si] = max(0, budget_np[si] - ss)
                    if pos + 1 < M: bs[pos + 1] = budget_np.copy()
                if n < M:
                    pi[n] = P * P; sm[n] = 1.0

                # Validate
                valid = True
                for pos in range(M):
                    if sm[pos] == 0 or pi[pos] == P * P: continue
                    if bs[pos][pi[pos] // P] < 1.0: valid = False; break
                if not valid: skipped_budget += 1; continue

                a = acc[P]
                a['pf'].append(pf_np); a['gf'].append(gf_np)
                a['px'].append(px_np); a['py'].append(py_np)
                a['pships'].append(ps_np); a['powner'].append(po_np); a['pactive'].append(pa_np)
                a['bgt'].append(bs); a['pid'].append(pi)
                a['fid'].append(fi_arr); a['sm'].append(sm); a['fm'].append(fm)
                total += 1

                # Audit
                audit['total'] += 1
                owned = int((po_np == 0).sum())
                if step_val <= 50: audit['step_le50'] += 1
                if owned <= 5: audit['owned_le5'] += 1
                # neutral target check on first launch
                if n > 0:
                    _, tid, _, ships_sent2 = launches[0]
                    tgt_owner = next((p[1] for p in planets if int(p[0]) == tid), 99)
                    if tgt_owner == -1: audit['neutral_tgt'] += 1
                    tgt_ships = next((p[5] for p in planets if int(p[0]) == tid), 0)
                    if ships_sent2 > tgt_ships: audit['cap_sufficient'] += 1
                if po_np[po_np == 0].shape[0] > 0:
                    if np.max(ps_np[po_np == 0]) <= 50: audit['src_ships_le50'] += 1

    print(f'  [{tag}] loaded {total} samples (skipped budget={skipped_budget} nolaunch={skipped_nolaunch})')
    # Print audit
    t = max(1, audit['total'])
    print(f'    step<=50: {audit["step_le50"]/t*100:.0f}% owned<=5: {audit["owned_le5"]/t*100:.0f}%')
    print(f'    neutral_tgt: {audit["neutral_tgt"]/t*100:.0f}% cap_sufficient: {audit["cap_sufficient"]/t*100:.0f}%')
    print(f'    src_ships<=50: {audit["src_ships_le50"]/t*100:.0f}%')
    return acc, total, audit


def load_and_prepack():
    """Early-first loading with explicit ratios."""
    n_early_target = int(TOTAL_SAMPLES * EARLY_RATIO)
    n_mid_target = int(TOTAL_SAMPLES * MID_RATIO)
    print(f'Config: TOTAL={TOTAL_SAMPLES} EPOCHS={EPOCHS} LR={LR} EARLY={EARLY_RATIO} MID={MID_RATIO} TAG={RUN_TAG}')
    print(f'Target: early={n_early_target} mid={n_mid_target}')

    # Phase 1: Load early traces FIRST
    print('\n--- Early traces ---')
    early_acc, n_early, early_audit = load_traces(EARLY_TRACES, n_early_target, 'early')
    if n_early < n_early_target:
        print(f'  WARNING: only {n_early}/{n_early_target} early samples available')

    # Phase 2: Load mid traces
    print('\n--- Mid traces ---')
    mid_acc, n_mid, mid_audit = load_traces(MID_TRACES, n_mid_target, 'mid')

    # Phase 3: Hardcase = remaining capacity, loaded from mid traces
    n_hard_target = TOTAL_SAMPLES - n_early - n_mid
    print(f'\n--- Hardcase traces (from remaining mid, target={n_hard_target}) ---')
    hardcase_acc, n_hard, hard_audit = load_traces(MID_TRACES, n_hard_target, 'hardcase')

    # Merge all into per-P dicts
    merged = collections.defaultdict(lambda: {'pf':[],'gf':[],'px':[],'py':[],'pships':[],
        'powner':[],'pactive':[],'bgt':[],'pid':[],'fid':[],'sm':[],'fm':[]})
    for src_acc in [early_acc, mid_acc, hardcase_acc]:
        for P, a in src_acc.items():
            for k in merged[P]:
                merged[P][k].extend(a[k])

    # Stack
    prepacked = {}
    for P in sorted(merged.keys()):
        a = merged[P]
        if not a['pf']: continue
        prepacked[P] = {k: np.stack(v) for k, v in a.items()}
        print(f'  P={P}: {prepacked[P]["pf"].shape[0]} samples')

    total = n_early + n_mid + n_hard
    print(f'\n=== Dataset Audit ===')
    print(f'  Total: {total} samples ({len(prepacked)} P-groups)')
    print(f'  Early: {n_early} ({n_early/max(1,total)*100:.0f}%)')
    print(f'  Mid:   {n_mid} ({n_mid/max(1,total)*100:.0f}%)')
    print(f'  Hard:  {n_hard} ({n_hard/max(1,total)*100:.0f}%)')
    return prepacked


def make_train_step(P, M_val, ep_encoder):
    STOP = P * P; opt = optax.adam(LR)
    @jax.jit
    def train_step(params, opt_state, pf, gf, px, py, pships, powner, pactive,
                   bgt, pid, fid, sm, fm):
        B_actual = pf.shape[0]
        state = _make_minimal_state(B_actual, P, px, py, pships, powner, pactive)
        def loss_fn(p):
            pe, ge = _encode(ep_encoder, pf, gf)
            all_alp = []
            for pos in range(M_val):
                pl, sl = compute_pair_logits(p, pe, ge, state, 0, bgt[:, pos, :])
                al = jnp.concatenate([pl.reshape(B_actual, STOP), sl[:, None]], -1)
                all_alp.append(jax.nn.log_softmax(al, -1))
            total_loss = jnp.zeros((B_actual,), jnp.float32)
            for pos in range(M_val):
                pair_labels = jnp.clip(pid[:, pos], 0, STOP)
                pair_ce = -all_alp[pos][jnp.arange(B_actual), pair_labels]
                total_loss += sm[:, pos] * pair_ce
                pv = pid[:, pos]; is_pair = (pv != STOP)
                si = jnp.clip(pv // P, 0, P-1); ti = jnp.clip(pv % P, 0, P-1)
                fl = compute_fraction_logits(p, pe, si, ti)
                flp = jax.nn.log_softmax(fl, -1)
                frac_ce = -flp[jnp.arange(B_actual), jnp.clip(fid[:, pos], 0, N_FRAC-1)]
                frac_weight = sm[:, pos] * fm[:, pos] * is_pair.astype(jnp.float32)
                total_loss += frac_weight * frac_ce
            return (total_loss / M_val).mean()
        loss, grads = jax.value_and_grad(loss_fn)(params)
        updates, new_opt_state = opt.update(grads, opt_state, params)
        new_params = optax.apply_updates(params, updates)
        return loss, new_params, new_opt_state
    return train_step


def main():
    print(f"=== Phase 52M v2: Mixed BC Fine-tune ===")
    print(f"TOTAL={TOTAL_SAMPLES}, B={B}, M={M}, EPOCHS={EPOCHS}, LR={LR}")
    t0 = time.perf_counter()
    prepacked = load_and_prepack()
    print(f'Prepacked in {time.perf_counter()-t0:.0f}s')

    with open(INIT_CKPT, 'rb') as f:
        params = pickle.load(f)
    ep = init_policy_params(jax.random.PRNGKey(99), num_slots=8)
    opt_state = optax.adam(LR).init(params)

    print('\n--- Compiling JIT per P ---')
    train_steps = {}; tc0 = time.perf_counter()
    for P in sorted(prepacked.keys()):
        data = prepacked[P]
        if data['pf'].shape[0] < B: continue
        train_steps[P] = make_train_step(P, M, ep)
        idx = np.arange(B)
        batch = {k: jnp.array(v[idx]) for k, v in data.items()}
        loss, params, opt_state = train_steps[P](
            params, opt_state, batch['pf'], batch['gf'], batch['px'], batch['py'],
            batch['pships'], batch['powner'], batch['pactive'],
            batch['bgt'], batch['pid'], batch['fid'], batch['sm'], batch['fm'])
        jax.block_until_ready(loss)
        print(f'  P={P}: loss={float(loss):.4f}')
    print(f'  Compiled {len(train_steps)} P-groups in {time.perf_counter()-tc0:.0f}s')

    print(f'\n--- Training {EPOCHS} epochs ---')
    for epoch in range(EPOCHS):
        te0 = time.perf_counter(); total_loss = 0.0; n_batches = 0
        for P in sorted(prepacked.keys()):
            ts = train_steps.get(P)
            if ts is None: continue
            N = prepacked[P]['pf'].shape[0]; idx = np.random.permutation(N)
            p_total = 0.0; p_batches = 0
            for s in range(0, N - B + 1, B):
                bi = idx[s:s+B]
                batch = {k: jnp.array(v[bi]) for k, v in prepacked[P].items()}
                loss, params, opt_state = ts(
                    params, opt_state, batch['pf'], batch['gf'],
                    batch['px'], batch['py'], batch['pships'],
                    batch['powner'], batch['pactive'],
                    batch['bgt'], batch['pid'], batch['fid'], batch['sm'], batch['fm'])
                p_total += float(loss); p_batches += 1
                total_loss += float(loss); n_batches += 1
            if epoch == 0 and p_batches > 0:
                print(f'  P={P}: avg={p_total/p_batches:.4f} ({p_batches} batches)', flush=True)
        jax.block_until_ready(loss)
        dt = time.perf_counter() - te0
        print(f'  Epoch {epoch+1}/{EPOCHS} | loss={total_loss/max(1,n_batches):.4f} | {dt:.0f}s', flush=True)
        with open(f'{OUT}/bc_epoch_{epoch+1:02d}.pkl', 'wb') as f:
            pickle.dump(params, f)

    with open(f'{OUT}/bc_best.pkl', 'wb') as f:
        pickle.dump(params, f)
    print(f'\nSaved: {OUT}/bc_best.pkl')


if __name__ == '__main__':
    main()
