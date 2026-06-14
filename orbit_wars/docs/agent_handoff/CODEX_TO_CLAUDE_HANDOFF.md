# Codex to Claude Handoff

## Mission
Continue learned JAX student work. Do not touch or overwrite the external heuristic wrapper baseline.

## Protected baseline
- agents/champion_jax_external_agent.py
- checkpoints/champion_external_verified/
- results/champion_external_verified/
- docs/champion_external_qualification_report.md

## Current verified facts
- champion_jax_external_agent.py is only a thin wrapper around agents.zoo.heuristic_agent.
- It beats robust in official env: 347/512 = 67.77%.
- This is the deployable baseline, not learned policy success.
- champion_jax_learned_verified was a state-action memory proof.
- It beat robust on training-like seeds but failed unseen robust holdout: 0/256.
- Therefore it is not a general learned policy.

## Recent failed learned routes
- mission BC trace64: official robust 0/32.
- mission BC larger 128-stream: official robust still 0/32.
- per-source target BC 64+128: official robust 0/32, worse than old 1/32.
- direct-angle student: official robust 0/32.
- memory proof unseen holdout: robust 0/256, lb1224/marco/launch_safety all 0/64-ish.
- More same-style data alone did not solve transfer.

## Current promising direction
Codex switched to pairwise source-target student:
- explicit source-target pair features
- choose source-target mission candidates
- avoid free angle regression
- physics decode official action

Also Codex noticed mission deploy geometry may be wrong:
- mission student trained target-like decisions
- deploy used current target point / crude geometry
- Codex edited mission deploy geometry to use flight-time target prediction + sun avoidance
- need to finish official robust quick eval after this change

## Current likely running/unfinished work
- pairwise student training may still be running.
- mission agent robust quick eval after physics decode fix may still be running.
- teacher stream collection may be partially complete:
  data/traces/zoo_distill/official_heuristic_vs_robust_128_3110000_stream.jsonl
  data/traces/zoo_distill/official_heuristic_vs_robust_128_3110000_stream_targets.jsonl

## Next actions
1. Inspect current processes, logs, and output dirs. Do not assume tasks finished.
2. If pairwise training/eval is running, let it finish or read its latest logs.
3. Collect official eval results for:
   - mission physics decode fix
   - pairwise source-target student
4. If either gets >1/32 vs robust, expand that route.
5. If pairwise remains 0-1/32, report offline diagnostics:
   - action count/game
   - source recall
   - target top-1/top-3/top-5
   - fraction/ship error
   - official robust 32-game result
6. Do not go back to old source/target/fraction slot BC.
7. Do not claim success from loss/accuracy alone. Official env winrate is judge.

## Current goal
Deliver a truly learned deployable JAX agent, not heuristic pass-through.
Minimum useful breakthrough:
- learned agent vs robust unseen official env > 0 and preferably >= 3/32.
Stage success:
- >= 30% vs robust.
Champion candidate:
- approaches or exceeds heuristic wrapper 67.77%.
