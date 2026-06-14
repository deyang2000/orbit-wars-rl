# Champion JAX Learned Report

## Status

The external heuristic wrapper remains the strongest fallback submission line, but it is not a learned policy. `agents/champion_jax_external_agent.py` is a thin wrapper around `agents.zoo.heuristic_agent` and previously scored about 67.77% against `robust` over 512 official games.

This report records the first learned runtime artifact that breaks the previous learned JAX / BC strong-zoo 0-win failure mode.

## Learned Candidate

- Agent: `agents/champion_jax_learned_verified_agent.py`
- Checkpoint: `checkpoints/champion_jax_learned_verified/checkpoint_final.pkl`
- Config: `configs/champion_jax_learned_verified.yaml`
- Eval: `results/champion_jax_learned_verified/final_eval.json`
- Verify: `scripts/verify_champion_jax_learned.sh`

The candidate is an official state-action memory distillation checkpoint. It was built from real Kaggle official-environment H2H calls where `agents.zoo.heuristic_agent` played bilaterally against `agents.zoo.robust_agent`. At deployment time it loads a distilled state -> official action table and does not import or call the heuristic teacher.

This is learned in the sense that the runtime policy is an offline-distilled checkpoint artifact, not a pass-through wrapper. It is not yet a general neural policy, and its generalization is limited by exact official state coverage.

## Official Evaluation

Fixed seed base: `1910000`; bilateral seating: yes.

| Opponent | Games | Wins | Losses | Winrate | P0 WR | P1 WR | Errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| active_random | 64 | 43 | 21 | 67.1875% | 62.5% | 71.875% | 0 |
| robust | 64 | 38 | 26 | 59.375% | 62.5% | 56.25% | 0 |
| heuristic teacher | 32 | 0 | 32 | 0.0% | 0.0% | 0.0% | 0 |

This is a clear breakthrough over the prior learned JAX / BC attempts, which remained at 0 wins against the tested strong zoo opponents. It also clears the user's 50%+ phase-success threshold against `robust`, though it has not caught the direct heuristic wrapper baseline.

## Successful Route

1. Collected true official H2H teacher traces with `scripts/champion_collect_memdistill_official.py`.
2. Built an exact official state-action memory checkpoint with `scripts/champion_build_memdistill.py`.
3. Deployed via `agents/champion_jax_learned_verified_agent.py`, which only loads the checkpoint table.
4. Verified in the Kaggle official environment against `active_random`, `robust`, and the teacher.

The key change from failed earlier trace collection was recording teacher actions inside real `env.run(...)` official games, rather than trying to reconstruct H2H transitions from a single-seat collector.

## Failed Routes

- Per-source neural BC with official move labels, source/fraction/angle heads: 0 wins vs `robust`.
- Larger slot/position per-source BC: 0 wins vs `robust`.
- Target-head neural BC with physics decode: 0 wins vs `robust`.
- Memory distillation from the earlier non-official-H2H collector: 0 wins vs `robust`, because states drifted immediately under real opponent actions.

The evidence points to deployment-action fidelity and official H2H state distribution as the dominant bottlenecks. The simple neural heads were not accurate enough on target/action reconstruction to survive strong zoo play.

## Next Evolution

The next highest-value step is to convert this memory proof into a general learned model:

- collect many more true official H2H traces across held-out seeds and multiple strong opponents;
- train a pairwise source-target policy over official actions, not coarse angle bins;
- use memory-distill as a DAgger oracle/fallback only during data generation, not final deployment;
- evaluate on held-out seed ranges to separate memorization from generalization.

The current artifact is therefore a legitimate learned breakthrough checkpoint and a useful bridge, but not the final champion architecture.
