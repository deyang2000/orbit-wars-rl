# G3 Expert-Gated Tactical Selector — Design Document

## Why selector_v2 Failed

selector_v2 (ELO 312.6, 100% crash rate) had a fatal architecture bug:

1. `shot_validator.py` referenced a module-level `obs` variable
2. The `safe_agent` wrapper calls agents with different parameter names
3. Fixing thresholds and adding fallbacks didn't address the root cause
4. The cross-module variable dependency was unfixable without a rewrite

**Decision**: Abandon selector_v2 and build G3 from scratch.

## Architecture Comparison

| Feature | selector_v1 | selector_v2 | G3 |
|---------|-------------|-------------|-----|
| Expert integration | Inline voting | shot_validator submodule | ExpertPool with isolation |
| Candidate model | Implicit | Validator-only | CandidateAction + CandidateGroup |
| Scoring | Equal-weight vote | None (validator) | Multi-component with phase weights |
| Fallback | None | None (crashed) | 3-tier chain |
| Telemetry | None | None | Per-expert selection tracking |
| Validation | Manual | Broken scope bug | normalize_action + safe_agent |
| ELO | 1274 | 312 (broken) | TBD |

## Module Architecture

```
agents/g3_agent.py          # Main entry point: agent(obs, config=None)
    │
    ├── src/g3/expert_pool.py   # 5 experts, exception isolation, reset
    │   ├── marco_dg_v3 (ELO 1750.8)  — resource harvesting
    │   ├── launch_safety (ELO 1696.7) — safe launch strategy
    │   ├── lb1224 (ELO 1561.0)       — mission-based planning
    │   ├── heuristic (ELO 1434.0)    — physics-complete tactics
    │   └── robust (ELO 1268.0)       — conservative tactics
    │
    ├── src/g3/candidate.py    # CandidateAction, CandidateGroup, normalization
    │   ├── extract_planet_info() — position/owner/ship extraction
    │   ├── resolve_target()     — geometric angle-to-planet resolution
    │   ├── normalize_action()   — validate and convert raw→CandidateAction
    │   └── group_candidates()   — group by (source, target) for consensus
    │
    ├── src/g3/features.py     # BoardFeatures extraction
    │   ├── Planet counts, ship totals, production
    │   ├── Centroid computation
    │   ├── Frontline/rear classification
    │   └── Threat detection (incoming enemy fleets)
    │
    ├── src/g3/scoring.py      # Multi-component scoring
    │   ├── expert_prior    — ELO-weighted expert preference
    │   ├── consensus_score — multi-expert agreement bonus
    │   ├── target_value    — planet production + ownership value
    │   ├── source_safety   — garrison preservation
    │   ├── phase_bonus     — expand early / attack late
    │   ├── timing_score    — action appropriateness by game stage
    │   ├── risk_penalty    — overcommit + under-strength attacks
    │   └── waste_penalty   — over-sending to neutrals
    │
    ├── src/g3/arbiter.py      # Action selection
    │   ├── top-k: min(ceil(my_planets/2), 5)
    │   ├── Source safety reserve (10% + min 3 garrison)
    │   ├── Max 2 actions per source planet
    │   └── Fallback chain: marco → launch_safety → heuristic → no-op
    │
    └── src/g3/telemetry.py    # Statistics collection
        ├── Per-expert: raw/valid/selected/errors/empty
        ├── Per-phase: decision distribution
        ├── Per-action-class: attack/defend/expand
        └── Aggregate: empty_rate, fallback_rate, avg_actions
```

## Expert Calling Convention Handling

The 5 experts have different signatures. ExpertPool uses `inspect.signature` to
dispatch correctly:

- `marco_dg_v3`: `_raw_agent(obs, config)` — passed both
- `launch_safety`: `_raw_agent(obs)` — obs only (config stripped)
- `lb1224`: `_raw_agent(obs, config)` — passed both
- `heuristic`: `agent(obs)` — obs only
- `robust`: `agent(obs)` — obs only

All experts are wrapped in exception isolation — any crash returns `[]`.

## Scoring Formula

```
Score = w_expert × expert_prior
      + w_consensus × consensus_score
      + w_target × target_value
      + w_source_safety × source_safety
      + w_phase × phase_bonus
      + w_timing × timing_score
      - w_risk × risk_penalty
      - w_waste × waste_penalty
```

Phase-specific expert priors encode domain knowledge:

| Expert | Early (0-15%) | Mid (15-70%) | Late (70-100%) |
|--------|---------------|--------------|----------------|
| marco_dg_v3 | 1.20 | 1.00 | 0.50 |
| launch_safety | 1.10 | 0.92 | 0.50 |
| lb1224 | 0.60 | 0.78 | 0.70 |
| heuristic | 0.30 | 0.64 | 1.10 |
| robust | 0.30 | 0.50 | 0.90 |

Rationale: Resource experts dominate early expansion; tactical/combat experts
take over in the late game when fleet engagements decide the outcome.

## Acceptance Criteria

1. `g3_agent` import succeeds
2. `crash_rate = 0` (all exceptions caught)
3. `invalid_after_safe = 0` (safe_agent wrapper passes all moves)
4. `empty_action_rate < 10%` (fallback chain prevents true no-ops)
5. `vs structured win rate > 90%`
6. `vs random win rate > 95%`
7. `vs heuristic/robust/lb1224` at least not 0%
8. Telemetry summary outputs per-expert selection rates

## Ablation Configs

| Config | Description |
|--------|-------------|
| `g3_default.yaml` | Baseline: all 5 experts, phase weights, consensus |
| `g3_no_consensus.yaml` | w_consensus=0, tests consensus importance |
| `g3_resource_only.yaml` | Only marco_dg_v3 + launch_safety |
| `g3_combat_only.yaml` | Only heuristic + robust |
| `g3_high_k.yaml` | top_k_max=8, lower garrison, more aggressive |
| `g3_uniform_phase.yaml` | Same expert priors across all phases |

## Future Directions

1. **Learned gate**: Replace rule-based weights with a lightweight MLP trained
   on expert win-rate data
2. **Evolutionary search**: CMA-ES or population-based training to optimize
   score weights and phase thresholds
3. **BC hybrid**: Add BC model as a 6th expert with adaptive confidence gating
4. **Opponent modeling**: Detect opponent strategy and adjust expert priors
5. **Dynamic top-k**: Scale action count based on game state complexity
