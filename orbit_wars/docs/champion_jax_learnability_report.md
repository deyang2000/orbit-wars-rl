# Champion JAX Learnability Report

Date: 2026-06-06

## Current Gate

Gate A and Gate B are complete. Gate C artifacts are in:

- `checkpoints/champion_jax_verified/`
- `agents/champion_jax_agent.py`
- `configs/champion_jax_verified.yaml`
- `results/champion_jax_verified/final_eval.json`
- `scripts/verify_champion_jax.sh`

## Latest Validated Hypothesis

The JAX policy architecture and current observation/action abstraction can express winning behavior. The successful route was supervised BC distillation from `heuristic_agent` traces, not PPO self-play.

The earlier PPO failure is therefore not explained by model incapacity. Evidence points to PPO training target/distribution issues: shaped rewards and single-seat continuation repeatedly produced noisy online peaks and then degraded.

## Strongest Checkpoint

`checkpoints/champion_jax_verified/checkpoint_final.pkl`

This is the same parameter file as `checkpoints/champion_jax/bc_representability_heuristic_200ep/zoo_distill_best.pkl`, copied into the verified release directory.

## Gate A Result

Opponent: `active_random`

512-game bilateral evaluation:

- Init: 275-237, 53.7%
- Candidate: 385-127, 75.2%
- Delta: +21.5 percentage points
- Candidate P0: 202-54, 78.9%
- Candidate P1: 183-73, 71.5%

Gate A passes: improvement is above +15pp, final winrate is above 70%, and both seats improve.

## Gate B Result

Opponent: current strongest known JAX PPO checkpoint:

`checkpoints/champion_jax/active_random_lr5e5_ent0_10m/checkpoint_best.pkl`

512-game bilateral H2H:

- Candidate: 314-198, 61.3%
- Candidate as P0: 167-89, 65.2%
- Candidate as P1: 147-109, 57.4%

Gate B passes by clearly beating the current strongest local JAX checkpoint.

## Failed Routes

- Fixed old frozen PPO opponent: learner did not improve reliably.
- `active_random` PPO from scratch with shaped reward: reached noisy online peaks but did not pass 512-game Gate A.
- Single-seat P0/P1 PPO isolation: online peaks collapsed; 512-game evals were only 54.7% and 59.4%.
- Resume from strongest PPO with P0-shaped continuation: online 69.5% peak, but 512-game eval only 62.5%.
- Resume from strongest PPO with both-seat terminal-only PPO: online peaked at 71.9%, but 512-game eval stayed below Gate A at 64.8-65.8%.
- BC training after epoch 7: epoch 8 produced NaN, so the saved best before NaN is the verified checkpoint.

## Direct Next Strength Action

Use the verified BC checkpoint as the champion seed. The next high-value route is PPO continuation from this BC checkpoint against a small frozen mixture: active_random, the prior PPO best, and one non-trivial zoo agent snapshot. Promotion should require external or H2H improvement, not training reward.
