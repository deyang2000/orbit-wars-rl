# Champion JAX Neural Student Holdout Report

## Frozen Baseline

`champion_jax_learned_verified` was not overwritten.

- Frozen checkpoint: `checkpoints/champion_jax_learned_verified/checkpoint_final.pkl`
- Frozen agent: `agents/champion_jax_learned_verified_agent.py`
- Original train/eval seed base: `1910000`
- Holdout seed base used here: `2910000`

## Holdout Result

The learned memory proof does not generalize to unseen seeds.

| Candidate | Opponent | Seeds | Games | Winrate | Errors |
| --- | --- | --- | ---: | ---: | ---: |
| memory proof | robust | `2910000+` | 256 | 0.0% | 0 |
| memory proof | launch_safety | `2910000+` | 64 | 0.0% | 0 |
| memory proof | lb1224 | `2910000+` | 64 | 0.0% | 0 |
| memory proof | marco_dg_v3 | `2910000+` | 64 | 0.0% | 0 |

This confirms the previous 59.375% vs `robust` was a training-trajectory memory proof, not a stable unseen-seed policy. Per the decision rule, it should not be treated as a general teacher for deployment.

## Neural Students Tested

All students are non-memory neural agents and do not call `heuristic_agent`.

| Route | Checkpoint | Best official `robust` result |
| --- | --- | ---: |
| direct official move BC, angle regression, 64 games | `checkpoints/champion_jax_neural_student/official_move_bc_h_vs_r_64/official_move_bc_best.pkl` | 0/32 |
| direct official move BC, angle regression, 80-game mix | `checkpoints/champion_jax_neural_student/official_move_bc_h_vs_r_80/official_move_bc_best.pkl` | 0/32 |
| target-physics BC, 64 games | `checkpoints/champion_jax_neural_student/official_target_bc_h_vs_r_64/per_source_bc_best.pkl` | 1/32 |
| target-physics BC, 96 games low-lr | `checkpoints/champion_jax_neural_student/official_target_bc_h_vs_r_96_lowlr/per_source_bc_best.pkl` | 1/32 |
| target-physics BC, 159 games low-lr | `checkpoints/champion_jax_neural_student/official_target_bc_h_vs_r_159_lowlr/per_source_bc_best.pkl` | 1/32 |
| official + old slot mixed target BC | `checkpoints/champion_jax_neural_student/official_plus_slots_target_bc/per_source_bc_best.pkl` | 0/32 |
| explicit pairwise target BC, 96 games | `checkpoints/champion_jax_neural_student/pairwise_target_bc_h_vs_r_96/pairwise_target_bc_best.pkl` | 0/32 |
| trajectory-target BC, 64 games | `checkpoints/champion_jax_neural_student/official_target_trace_bc_h_vs_r_64/per_source_bc_best.pkl` | 0/32 |
| safe-decode wrapper on best target BC | `checkpoints/champion_jax_neural_student/official_target_bc_h_vs_r_159_lowlr/per_source_bc_best.pkl` with `agents.champion_jax_safe_decode_student_agent` | 1/32 |

Current strongest neural student:

- Checkpoint: `checkpoints/champion_jax_neural_student/official_target_bc_h_vs_r_159_lowlr/per_source_bc_best.pkl`
- Agent: `agents.champion_jax_learned_agent`
- Env:
  - `CHAMPION_LEARNED_CKPT=checkpoints/champion_jax_neural_student/official_target_bc_h_vs_r_159_lowlr/per_source_bc_best.pkl`
  - `CHAMPION_LEARNED_ACT_THRESHOLD=0.75`
- Official `robust`, unseen seed base `2910000`: 1/32 = 3.125%

This is a real neural non-zero result, but it is far from a mature policy and does not approach the memory proof's in-distribution result.

## Code Added

- `scripts/champion_train_official_move_bc.py`
- `agents/champion_jax_official_move_student_agent.py`
- `scripts/champion_train_pairwise_target_bc.py`
- `agents/champion_jax_pairwise_student_agent.py`

Modified:

- `scripts/champion_collect_memdistill_official.py`: now streams rows during collection.
- `scripts/champion_train_per_source_bc.py`: can derive labels directly from official `expert_moves`; added gradient clipping.

## Interpretation

The main bottleneck is no longer speed or simple data volume. The evidence points to a learned action-interface problem:

- exact state memory does not generalize;
- direct angle regression produces mostly losing launches;
- approximate target inference plus physics decode gives repeatable but tiny non-zero signal;
- explicit pairwise scoring trains stably but did not improve official winrate;
- old slot traces do not transfer cleanly into official deployment behavior.
- trajectory-derived target labels resolve about 98.8% of teacher moves and disagree with the old angle-nearest target about 61% of the time, proving the old target labels were noisy; however, the current MLP + physics decode still scored 0/32 against `robust`.
- safe boundary-aware decoding reduced pathological launch volume on the best target BC candidate, but official `robust` stayed at 1/32. The best raw decode averaged 71.1 champion actions/game with a max of 726; safe decode averaged 55.3-59.3 actions/game with max 222-311.

## Next Direct Strength Action

The trajectory-label experiment shows that label quality alone is not sufficient. The next step should change the policy class and decoding, not just add more of the same data:

1. Use trajectory-derived targets as the canonical label source.
2. Add fleet/in-flight state features and time-to-impact features to the neural policy.
3. Train action value/ranking over concrete missions, including projected arrival outcome, instead of independent per-source act/target heads.
4. Decode by supervised target plus teacher-like safety/settlement constraints, not raw source-target center angle.
5. Re-evaluate only by official `robust` holdout, then expand to `launch_safety/lb1224/marco_dg_v3`.

This is the next high-level change most likely to turn the 1/32 neural signal into a real policy.
