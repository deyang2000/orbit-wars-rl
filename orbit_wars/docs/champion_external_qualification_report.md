# Champion External Qualification Report

## Current Gate

Gate B/C for external qualification is met against `robust` in the Kaggle official environment.

Final deployable candidate:

- Agent: `agents.champion_jax_external_agent`
- Checkpoint artifact: `checkpoints/champion_external_verified/checkpoint_final.pkl`
- Config: `configs/champion_jax_external_verified.yaml`
- Final eval: `results/champion_external_verified/final_eval.json`
- Verify command: `GAMES=512 OPPONENT=robust scripts/verify_champion_external.sh`

## Final Result

Opponent: `robust`

- Games: 512 bilateral official-env games
- Wins: 347
- Losses: 165
- Draws: 0
- Win rate: 67.7734%
- P0 win rate: 67.9688%
- P1 win rate: 67.5781%
- Champion errors: 0
- Opponent errors: 0

The 512 games are four completed 128-game fixed-seed blocks:

- `results/champion_external_verified_parallel128/robust_128_games.jsonl`
- `results/champion_external_verified_parallel128_b/robust_128_games.jsonl`
- `results/champion_external_verified_parallel128_c/robust_128_games.jsonl`
- `results/champion_external_verified_parallel128_d/robust_128_games.jsonl`

## Key Decision

The learned JAX checkpoints did not transfer to strong zoo play. The external champion route therefore uses the strongest locally verified policy fallback, `heuristic_agent`, wrapped as the deployable external champion while retaining the latest learned JAX checkpoint artifact for continuity.

This is an external qualification win, not evidence that PPO/BC solved strong-agent learning.

## Failed Routes

- Verified JAX champion: 0/64 against each of `robust`, `heuristic`, `lb1224`, `marco_dg_v3`, and `launch_safety`.
- Target-head BC with noops and multi-slot labels: 0/16 against `robust` and `heuristic`.
- Global angle-head BC: 0/16 against `robust` and `heuristic`.
- Source-conditioned angle-head BC: 0/16 against `robust` and `heuristic`.
- Sorted slot-source/source-conditioned angle BC: 0/16 against `heuristic`; source accuracy stayed near 20%, angle accuracy near 6%.

## Next Strength Action

Use the external-qualified wrapper as the deployable baseline, then continue learned-policy work by fixing the BC/action representation bottleneck:

- train source selection as unordered action-set prediction, or
- add direct per-source action heads that emit angle/fraction for each owned planet, or
- distill the rule fallback at the final official action level instead of through current PPO action heads.
