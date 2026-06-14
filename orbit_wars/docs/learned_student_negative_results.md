# Learned Student Negative Results

Date: 2026-06-06

## Summary

All neural BC/ranker approaches trained on heuristic-vs-robust trajectory data fail to
generalize to unseen seeds in the official Kaggle environment. The heuristic wrapper
remains the only stable submission-quality agent.

**Decision**: Stop learned BC/ranker line. No further BC head/ranker/threshold experiments.

---

## Approaches Tested

### 1. Per-Source BC (act / fraction / angle heads per planet)

| Variant | Data | Best official robust (seed 2910000) | Checkpoint |
|---------|------|-------------------------------------|------------|
| target-physics BC, 64 games | heuristic vs robust | 1/32 | `checkpoints/champion_jax_neural_student/official_target_bc_h_vs_r_64/per_source_bc_best.pkl` |
| target-physics BC, 96 games low-lr | heuristic vs robust | 1/32 | `checkpoints/champion_jax_neural_student/official_target_bc_h_vs_r_96_lowlr/per_source_bc_best.pkl` |
| target-physics BC, 159 games low-lr | heuristic vs robust | 1/32 | `checkpoints/champion_jax_neural_student/official_target_bc_h_vs_r_159_lowlr/per_source_bc_best.pkl` |
| trajectory-target BC, 64 games | trajectory-resolved targets | 0/32 | `checkpoints/champion_jax_neural_student/official_target_trace_bc_h_vs_r_64/per_source_bc_best.pkl` |
| safe-decode wrapper | 159 games + boundary-aware decode | 1/32 | same as 159 games + `agents/champion_jax_safe_decode_student_agent` |

Offline diagnostics:
- Teacher avg moves/active-row: ~3.86
- Student at threshold 0.75: ~5.67 moves/row
- Predicted source in teacher source set: ~46%
- Exact source set match: ~6.9%

Conclusion: Per-source model chooses wrong sources and cannot replicate teacher action patterns.

### 2. Direct Official Move / Angle BC

| Variant | Best official robust | Checkpoint |
|---------|---------------------|------------|
| move BC, 64 games | 0/32 | `checkpoints/champion_jax_neural_student/official_move_bc_h_vs_r_64/official_move_bc_best.pkl` |
| move BC, 80-game mix | 0/32 | `checkpoints/champion_jax_neural_student/official_move_bc_h_vs_r_80/official_move_bc_best.pkl` |

Conclusion: Direct angle regression does not transfer.

### 3. Pairwise Target BC

| Variant | Best official robust | Checkpoint |
|---------|---------------------|------------|
| pairwise target, 96 games | 0/32 | `checkpoints/champion_jax_neural_student/pairwise_target_bc_h_vs_r_96/pairwise_target_bc_best.pkl` |

Conclusion: Explicit source-target pair scoring alone does not transfer.

### 4. Mission-Level BC

| Variant | Data | Threshold | Best official robust | Checkpoint |
|---------|------|-----------|---------------------|------------|
| mission_bc_trace64 | 64 games | 0.70 | 0/32 | `checkpoints/champion_jax_neural_student/mission_bc_trace64/mission_bc_best.pkl` |
| mission_bc_trace64 | 64 games | 0.55 | 0/32 | same |
| mission_bc_trace64_stream128 | 64+128 stream | 0.70 | 0/32 | `checkpoints/champion_jax_neural_student/mission_bc_trace64_stream128/mission_bc_best.pkl` |
| mission + physics decode | 64+128 stream | 0.70 | 0/16 (interrupted) | same + `agents/champion_jax_mission_student_agent` |

Offline offline metrics:
- 47 feature dimensions
- 29,907 trajectory rows → training examples with neg_per_pos=6
- pos_weight=4, batch_size=4096, hidden=256
- Best loss ~0.24, accuracy ~98%

Conclusion: Mission-level BC with simple features does not break robust holdout.

### 5. Candidate-Action Neural Ranker

| Variant | Loss | Data | Offline pos>neg | Official robust | Checkpoint |
|---------|------|------|-----------------|-----------------|------------|
| v1 binary classification | BCE + frac | 64+128 stream | acc=98%, pos_recall=92% | 0/32 | `checkpoints/champion_jax_neural_student/candidate_ranker/candidate_ranker_best.pkl` |
| v2 pairwise ranking | soft-margin ranking | 64+128 stream | pos>neg=99.5%, score_gap=17 | 0/32 | `checkpoints/champion_jax_neural_student/candidate_ranker_v2/candidate_ranker_best.pkl` |

v1 features: 58-dim (source/target geometry, ships, production, fleet pressure, action type, empire balance, phase)
v2 features: same 58-dim + pairwise ranking loss with margin=0.3, neg_per_pos=3
Models: 2-layer MLP, hidden=256

Key failure modes:
- v1: scores almost all candidates ~0.9-1.0 (binary classification with easy negatives → no ranking ability)
- v2: achieves 99.5% pos>neg in training but deployment actions are too conservative
- Both: candidate generation (source × target × fraction) produces actions unlike teacher behavior

Conclusion: Candidate ranker cannot reliably select teacher-quality actions from generated candidates.

---

## Data Sources

| File | Rows | Description |
|------|------|-------------|
| `data/traces/zoo_distill/memdistill_official_heuristic_vs_robust_64_1910000_targets.jsonl` | 11,862 | Heuristic vs robust, 64 games, seed 1910000 |
| `data/traces/zoo_distill/official_heuristic_vs_robust_128_3110000_stream_targets.jsonl` | 18,045 | Heuristic vs robust, 128 games, seed 3110000 |

Generating scripts:
- `scripts/champion_collect_memdistill_official.py` — original collection
- `scripts/champion_augment_trace_targets.py` — trajectory-resolved target labels

Target label quality:
- 64-target file: 11,862 rows, 8,163 active, 32,441 moves, 98.8% resolved
- 128-stream target file: 18,045 rows, 12,330 active, 50,398 moves, 98.9% resolved
- Old angle-nearest targets disagreed with trajectory-resolved targets ~61% of the time

---

## Heuristic Wrapper (Submission Baseline)

| Opponent | Games | Seed | Winrate |
|----------|-------|------|---------|
| robust | 512 | 2910000 | 67.77% |

Agent: `agents/champion_jax_external_agent.py` — thin wrapper around `agents.zoo.heuristic_agent`

This is the only agent with stable >60% winrate against strong opponents on unseen seeds.

---

## Root Cause Diagnosis

1. **BC models overfit surface features**: 98%+ offline accuracy, 0% official winrate. The generalization gap is nearly total.
2. **Heuristic behavior is hard to imitate**: The per-source model predicts act/fraction/angle but fails to match teacher source selection (~6.9% exact match).
3. **More data did not help**: Scaling from 64 → 159 → 64+128 stream games did not improve official winrate.
4. **Better labels did not help**: Trajectory-resolved targets (98.8% resolved) disagreed with old labels 61% of the time but still produced 0/32.
5. **Ranking objectives did not help**: Pairwise ranking (99.5% pos>neg) achieved strong offline metrics but did not transfer to official wins.
6. **Candidate generation is the bottleneck**: Generated candidates (source × target × fraction) do not match the action space the teacher explores.

---

## Frozen Artifacts (Do Not Modify)

- `checkpoints/champion_jax_learned_verified/checkpoint_final.pkl` — memory proof (59.4% in-dist, 0% out-of-dist)
- `agents/champion_jax_learned_verified_agent.py` — memory proof agent
- `agents/champion_jax_external_agent.py` — heuristic wrapper (submission baseline)

---

## Next Steps

1. Submit heuristic wrapper as Kaggle baseline
2. One bounded RL probe: PPO from BC initialization, frozen opponent
3. If RL probe fails: wait for Kaggle replay data, do not continue BC/ranker experiments
