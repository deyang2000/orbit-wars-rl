# G3.1 Policy-Level Expert Router — Design Document

## Why G3 Failed

G3's action-level fusion (score every move from every expert, pick top-k) had a
fatal flaw: it mixed strategic signals. When marco_dg_v3 deliberately returned
an empty list (strategic patience, ~34% of steps), G3 filled the "gap" with
actions from weaker experts. This destroyed marco's coherent strategy.

G3 with passthrough was better (72.4% marco fidelity) but still only a noisy
marco wrapper — the other 28% of steps diverged.

## G3.1 Philosophy

Instead of fusing individual actions from multiple experts, G3.1 selects one
**primary expert** per time window and executes its full policy. This preserves
each expert's strategic coherence.

Only three high-confidence conditions can override the primary expert's no-op:
emergency defense, clear expansion, and finish attack.

## Architecture

```
agents/g3_router_agent.py
    │
    ├── Router (src/g3/router.py)
    │   ├── phase_prior: stage-specific expert preferences
    │   ├── state_bonus: board-state adjustments
    │   ├── route_window: minimum steps between switches (10)
    │   └── switch_margin: score gap required to switch (0.15)
    │
    ├── ExpertPool (reuse src/g3/expert_pool.py)
    │   ├── marco_dg_v3 — resource harvesting
    │   ├── launch_safety — safe expansion
    │   ├── lb1224 — mission-based planning
    │   ├── heuristic — physics-complete combat
    │   └── robust — conservative tactics
    │
    ├── Override (src/g3/override.py)
    │   ├── emergency_defense — threatened planet needs response
    │   ├── clear_expansion — free neutral nearby in early game
    │   └── finish_attack — weak enemy planet in late game
    │
    └── Telemetry (src/g3/telemetry.py + router extensions)
        ├── current_expert_distribution (% time each expert selected)
        ├── switch_count
        ├── no_op_respected_count (how often we honored a deliberate empty)
        ├── override_count + override_type_distribution
        ├── expert_empty_count
        └── fallback_count
```

## Routing Logic

### Expert Score

```
expert_score = phase_prior + state_bonus
```

Computed every `route_window` steps. The expert with the highest score is the
routing target.

### Phase Priors

| Expert | Early (0-15%) | Mid (15-70%) | Late (70-100%) |
|--------|---------------|--------------|----------------|
| launch_safety | 1.00 | 0.75 | 0.75 |
| marco_dg_v3 | 0.95 | 1.00 | 0.95 |
| lb1224 | 0.70 | 0.90 | 1.00 |
| heuristic | 0.70 | 0.65 | 0.60 |
| robust | 0.60 | 0.65 | 0.60 |

Rationale: launch_safety is safest in early expansion (careful ship management).
marco_dg_v3 dominates mid-game resource harvesting. lb1224's mission planning
excels in late-game execution.

### State Bonus

State bonuses adjust expert scores based on the current board situation:

- **marco_dg_v3**: +0.10 if neutrals remain, +0.05 if ship_ratio > 1.2
- **launch_safety**: +0.08 if threatened, +0.08 if ship_ratio < 0.8
- **lb1224**: +0.05 if competitive (my_planets >= enemy_planets), +0.05 mid/late
- **heuristic**: +0.10 if ship_ratio > 1.3, +0.05 late phase
- **robust**: +0.10 if ship_ratio < 0.7, +0.08 if threatened

### Switch Conditions

A switch to a new expert only occurs when BOTH conditions are met:

1. `new_score > current_score + switch_margin` (0.15)
2. `steps_since_last_switch >= route_window` (10)

This prevents oscillation and gives each expert time to execute its strategy.

Once switched, the current expert's raw actions are used directly (after
safe_agent validation). No scoring, no top-k, no ship clipping beyond
safe_agent's built-in validation.

## No-Op Respect

When the primary expert returns an empty action list, G3.1 does NOT
immediately fall back to other experts. Instead it checks three override
conditions. If none trigger, the empty list is returned — respecting the
expert's deliberate choice not to move.

This is the key behavioral difference from G3, which treated empty as
"vacancy to fill."

## Override Conditions

All overrides are logged with: type, from_expert, to_expert, reason.

### 1. Emergency Defense

**Trigger**: A planet I own has incoming enemy ships > local_ships * 0.7

**Action**: Query launch_safety for a defensive move.

### 2. Clear Expansion

**Trigger**: Early phase (< 15%), a neutral planet within distance 40 has
fewer ships than my nearest planet, and my fleet count is healthy.

**Action**: Query marco_dg_v3 then heuristic for an expansion move.

### 3. Finish Attack

**Trigger**: Late phase (> 70%), an enemy planet has < 30 ships, and I have
a planet with > 50 ships nearby.

**Action**: Query marco_dg_v3 then lb1224 for an attack move.

## Comparison with Alternatives

| Feature | G3 (original) | G3 passthrough | G3.1 Router |
|---------|---------------|----------------|-------------|
| Expert strategy preservation | No — destroys it | Partial — 72% fidelity | Yes — full policy execution |
| No-op handling | Fill with weaker experts | Fill with weaker experts | Respect (with overrides) |
| Expert switching | Per-step implicit | Per-step implicit | Per-window explicit |
| Ship clipping | Arbiter clips | Passthrough skips | safe_agent only |
| Telemetry | Expert selection % | None added | Full routing + override |
| Estimated ELO | ~972 | ~1650 | Target > 1500 |
| Marco fidelity | 3.6% | 72.4% | Target > 80% |

## Acceptance Criteria

1. Import succeeds, no torch dependency
2. crash_rate = 0 (all exceptions caught)
3. G3.1 vs random > 95%
4. G3.1 vs structured_baseline > 90%
5. G3.1 vs marco_dg_v3 > original G3's 12.5% (target > 50% with overrides)
6. G3.1 vs heuristic/robust > original G3 (target > 10%)
7. switch_count reasonable (< 15 per game for 500-step game)
8. override_count reasonable (< 50 per game)
9. no_op_respected > 0 (proving we don't always fill)

## Future: Learned Gate (G3.2)

Once the router produces reliable telemetry with per-expert routing decisions,
train a lightweight MLP to predict which expert wins given a board state.
This replaces rule-based phase_prior + state_bonus with learned weights.
