#!/usr/bin/env python3
"""Trace budget for problematic P=44 sample to find which position is masked."""
import json, math, os, sys
import numpy as np

_ROOT = os.environ.setdefault('ORBIT_WARS_ROOT', '/mnt/data1/orbit_wars')
sys.path.insert(0, _ROOT); sys.path.insert(0, f"{_ROOT}/src")
from src.jax_rl.pair_policy import FRAC_BINS, N_FRAC, MAX_PAIRS

TRACES = ['data/traces/zoo_distill/heuristic_vs_robust_full_200.jsonl',
          'data/traces/zoo_distill/robust_vs_heuristic_full_200.jsonl',
          'data/traces/zoo_distill/lb1224_vs_heuristic_full_200.jsonl']
M = 12; TARGET_P = 44; TARGET_SAMPLE = 171


def main():
    # Find the exact sample from quick_load results
    count = 0
    for fp in TRACES:
        if not os.path.exists(fp): continue
        with open(fp) as f:
            for line in f:
                line = line.strip()
                if not line: continue
                d = json.loads(line)
                planets = d.get('planets', [])
                moves = d.get('expert_moves', [])
                if not moves or not planets: continue
                P = len(planets)
                if P != TARGET_P: continue
                if count != TARGET_SAMPLE:
                    count += 1
                    continue

                print(f"=== P={P} sample #{TARGET_SAMPLE} from {os.path.basename(fp)} ===")

                pid_to_idx = {int(p[0]): i for i, p in enumerate(planets)}
                p_ships = {int(p[0]): float(p[5]) if len(p) > 5 else 0 for p in planets}
                p_pos = {int(p[0]): (float(p[2]), float(p[3])) if len(p) > 3 else (0, 0) for p in planets}

                # Print all planets with ships
                print(f"\nPlanets ({P}):")
                for i, p in enumerate(planets):
                    pid = int(p[0]); owner = int(p[1])
                    ships = float(p[5]) if len(p) > 5 else 0
                    print(f"  idx={i:2d} id={pid:2d} owner={owner} ships={ships:.0f}")

                # Parse launches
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
                    launches.append((sid, bt, fi, frac, ships))

                n = min(len(launches), M)
                print(f"\nExpert moves: {len(moves)}, parsed launches: {len(launches)}, n={n}")
                for pos, (sid, tid, fi, frac, ships) in enumerate(launches[:n]):
                    si = pid_to_idx.get(sid, -1); ti = pid_to_idx.get(tid, -1)
                    bin_val = float(FRAC_BINS[fi])
                    print(f"  pos={pos}: src_id={sid}(idx={si}) → tgt_id={tid}(idx={ti})  "
                          f"frac_actual={frac:.2f} frac_bin={bin_val:.2f}(bin={fi}) ships={ships:.0f}")

                # Trace budget
                # Initialize budget = ships for owned planets (player 0)
                budget = np.zeros(P, np.float32)
                for i, p in enumerate(planets):
                    owner = int(p[1])
                    ships = float(p[5]) if len(p) > 5 else 0
                    if owner == 0:
                        budget[i] = ships

                print(f"\nBudget trace:")
                valid_positions = 0
                for pos in range(n):
                    sid, tid, fi, frac, ships = launches[pos]
                    si = pid_to_idx.get(sid, -1); ti = pid_to_idx.get(tid, -1)
                    if si < 0 or ti < 0:
                        print(f"  pos={pos}: SKIPPED (si={si}, ti={ti})")
                        continue

                    budget_before = budget[si]
                    valid = budget_before >= 1.0
                    bin_val = float(FRAC_BINS[fi])
                    deduction = bin_val * budget_before
                    budget_after = max(0, budget_before - deduction)

                    pair_id = si * P + ti
                    status = "✅" if valid else "❌ MASKED (budget < 1.0)!"
                    print(f"  pos={pos}: src_idx={si} tgt_idx={ti} pair_id={pair_id}  "
                          f"budget_before={budget_before:.1f} frac={bin_val:.2f} "
                          f"deduct={deduction:.1f} budget_after={budget_after:.1f}  {status}")

                    if not valid:
                        valid_positions = -999  # flag

                    budget[si] = budget_after
                    valid_positions += 1

                print(f"\n  Valid positions: {valid_positions}/{n}")
                if valid_positions == n:
                    print("  All positions valid — unexpected! Checking manually...")
                    # Double check: for each position, is (si*P+ti) in [0, P*P)?
                    for pos in range(n):
                        sid, tid, fi, frac, ships = launches[pos]
                        si = pid_to_idx.get(sid, -1); ti = pid_to_idx.get(tid, -1)
                        if si < 0 or ti < 0: continue
                        print(f"    pos={pos}: si={si} ti={ti} pair={si*P+ti} valid_si={0<=si<P} valid_ti={0<=ti<P}")
                return


if __name__ == '__main__':
    main()
