# PPO Loop Audit Report

Generated: 2026-05-30 14:39:35

## 1. Reward / Perspective Audit

- Episodes: 10
- Reward distribution: +1=10, -1=0, 0=0
- Action validity: 40.8% valid (21969/53862)
- Noop actions: 31893

**Reward sign check:**
- Learner won + got +1 reward: 10 episodes
- Learner lost + got -1 reward: 0 episodes
- **ISSUE**: Negative rewards not being assigned correctly

## 2. Action Mapping Audit

- Sampled vs argmax agreement: 40.0%
- Real state rows: 1

Action decoding path is IDENTICAL between training (collect_rollout) and eval (_make_inference_fn):
```
ti → check ti>0 && ti<len(candidate_ids) && mask[ti] && ships>0 → [source_id, angle, ships]
```

## 3. Training Diagnostics

| Update | PolicyLoss | ValueLoss | Entropy | ClipFrac | Invalid% | Noop% | W/L |
|--------|-----------|-----------|---------|----------|----------|-------|-----|
|      1 | -0.00063 | 0.00044 | 0.1931 | 0.0% | 90.4% | 90.4% | 0/0 |
|      2 | +0.02163 | 0.00003 | 0.2627 | 0.0% | 85.6% | 85.6% | 0/0 |
|      3 | -0.01375 | 0.00003 | 0.4936 | 0.0% | 78.8% | 78.8% | 0/0 |
|      4 | +0.00428 | 0.31332 | 0.3798 | 0.0% | 82.5% | 82.5% | 2/0 |
|      5 | -0.00003 | 0.00854 | 0.2104 | 0.0% | 89.9% | 89.9% | 0/0 |
|      6 | +0.00235 | 0.00594 | 0.2755 | 0.0% | 85.8% | 85.8% | 0/0 |
|      7 | +0.00423 | 0.03647 | 0.2921 | 0.0% | 86.1% | 86.1% | 1/0 |
|      8 | -0.01317 | 0.00575 | 0.3256 | 0.0% | 84.6% | 84.6% | 0/0 |
|      9 | +0.00038 | 0.00280 | 0.3374 | 0.0% | 84.2% | 84.2% | 0/0 |
|     10 | -0.00226 | 0.00208 | 0.3937 | 0.0% | 80.5% | 80.5% | 0/0 |
|     11 | -0.00762 | 0.01876 | 0.4470 | 0.0% | 77.2% | 77.2% | 1/0 |
|     12 | +0.00098 | 0.03464 | 0.4377 | 0.0% | 81.2% | 81.2% | 1/0 |
|     13 | -0.00299 | 0.00629 | 0.4403 | 0.0% | 75.4% | 75.4% | 0/0 |
|     14 | -0.00581 | 0.00334 | 0.4774 | 0.2% | 74.3% | 74.3% | 0/0 |
|     15 | -0.00483 | 0.00199 | 0.5959 | 1.5% | 68.1% | 68.1% | 0/0 |
|     16 | -0.01272 | 0.00860 | 0.8033 | 2.6% | 57.7% | 57.7% | 1/0 |
|     17 | -0.00301 | 0.00754 | 0.8020 | 2.6% | 58.7% | 58.7% | 1/0 |
|     18 | +0.00158 | 0.00340 | 0.4656 | 0.0% | 75.0% | 75.0% | 0/0 |
|     19 | -0.05107 | 0.00149 | 0.5563 | 2.1% | 71.8% | 71.8% | 0/0 |
|     20 | -0.00112 | 0.00066 | 0.5727 | 0.0% | 71.6% | 71.6% | 0/0 |
|     21 | -0.06331 | 0.02918 | 0.6280 | 0.0% | 70.8% | 70.8% | 1/0 |
|     22 | +0.00374 | 0.02299 | 0.3662 | 0.0% | 81.7% | 81.7% | 1/0 |
|     23 | -0.00012 | 0.00805 | 0.2984 | 0.0% | 83.1% | 83.1% | 0/0 |
|     24 | +0.00082 | 0.00271 | 0.4315 | 0.0% | 77.7% | 77.7% | 0/0 |
|     25 | +0.00550 | 0.00116 | 0.5403 | 0.0% | 71.2% | 71.2% | 0/0 |

**Key observations:**
- Entropy trend: 0.193 → 0.540
- Policy loss trend: -0.00063 → +0.00550
- Invalid action rate: mean=77.8%, trend: 90.4% → 71.2%
- Noop rate: mean=77.8%, trend: 90.4% → 71.2%
- Win/Loss rewards: total W=9, L=0

## 4. Deterministic vs Stochastic Eval

- **deterministic**: WR=0.850 (17W-3L-0D) errors=0
- **stochastic**: WR=0.900 (18W-2L-0D) errors=0

## 5. Minimal PPO Sanity Test

- 50 PPO updates vs random only, no BC, no KL, lr=1e-4
- Initial WR: ~0.450 (random policy)
- Final WR: **0.850**

| Update | Win Rate | W-L-D |
|--------|----------|-------|
|      1 | 0.500 | 10W-10L-0D |
|     10 | 0.350 | 7W-13L-0D |
|     20 | 0.600 | 12W-8L-0D |
|     30 | 0.350 | 7W-13L-0D |
|     40 | 0.550 | 11W-9L-0D |
|     50 | 0.850 | 17W-3L-0D |

## 6. Verdict & Answers

### Reward sign correct?
- Reward distribution: see Check 1. 
- Learner got +reward in 10/10 episodes
- Learner got -reward in 0/10 episodes
- **POTENTIAL ISSUE**: No negative rewards observed. Check if opponent wins are getting reward=-1.

### Policy controller and reward index aligned?
- The learner_player alternates (alternate_player_sides=True in TrainConfig)
- _terminal_reward uses player_state (learner's state) not opponent state
- Action decoding uses ctx for the learner's planets
- Check 1 confirms controller identity vs reward attribution

### Action decoder consistent (training vs eval)?
- Both use: ti → ti>0 && mask[ti] && ships>0 → [source, angle, ships]
- Training collector (60f) and eval wrapper (_make_inference_fn) use IDENTICAL decoding
- No noop-override in either path
- **POTENTIAL BUG**: Invalid actions (ti=0, ships=0, src_planet.ships<ships) still recorded as target_indices for PPO training but NEVER EXECUTED in env

### Action distribution after update-50?
- Entropy: 0.193 → 0.540
- Invalid rate: 90.4% → 71.2%
- Noop rate: 90.4% → 71.2%
- Last action histogram: [549, 19, 12, 24, 40, 47, 43, 37]

### Which is worse: deterministic or stochastic eval?
- Deterministic WR: 0.850
- Stochastic WR: 0.900
- Stochastic is better or same (policy entropy might be high)

### Root cause: algorithm, hyperparameters, or env wrapper bug?

**PPO CAN learn. The common-mode failure at update-50 is likely a hyperparameter or BC warm-start issue.**

Possible causes for slow learning:
1. Learning rate too high (3e-4) causing policy collapse
2. KL-to-BC too strong causing policy to stay near BC distribution
3. Insufficient updates (50 is too few for meaningful learning)
4. Reward sparsity making learning signal weak in early updates

---
*Report auto-generated by scripts/61_ppo_loop_audit.py*
