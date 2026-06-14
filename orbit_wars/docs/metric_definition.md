# Metric Definition — Orbit Wars BC/Imitation Pipeline

**Date**: 2026-06-01
**Status**: Authoritative — all Phase 2.13+ reports MUST use these definitions.

## 1. Motivation

Phase 2.9B reported "mapping 95-98%". Phase 2.11 reported "mapping 17.8% → 49.3%". Both are correct but measure different things. This document disambiguates all metrics and serves as the single source of truth.

## 2. Candidate Mapping Metrics

### 2.1 Core Definitions

For a single expert decision (one source planet at one game step):

| Term | Definition | Computation |
|------|-----------|-------------|
| `expert_target_id` | The planet ID the expert sent ships to (from `raw_action` decoded via angle projection) | `classify_raw_action()` |
| `candidate_ids` | Ordered list of K planet IDs in the candidate set for this source | `ctx.candidate_ids` |
| `in_candidates` | expert_target_id is present in candidate_ids | `expert_target_id in ctx.candidate_ids` |
| `not_in_candidates` | expert_target_id is NOT present in candidate_ids | `expert_target_id not in ctx.candidate_ids` |
| `candidate_mask[i]` | Boolean: is candidate i a legal action? (sufficient ships, no sun-crossing, etc.) | `ctx.candidate_mask[i]` |
| `in_but_masked` | Target IS in candidates, but `candidate_mask[ci] == False` | `in_candidates and not mask[ci]` |
| `valid` (a.k.a. mapping_success) | Target IS in candidates AND `candidate_mask[ci] == True` AND `ci > 0` | `in_candidates and mask[ci] and ci > 0` |

### 2.2 Aggregate Rates

These are computed across a set of expert decisions (all source planets, all steps, all games):

| Rate | Formula | What it Means |
|------|---------|---------------|
| **`in_candidates_rate`** | `count(in_candidates) / total_decisions` | What fraction of expert targets appear in the candidate list at all. Measures *coverage*. |
| **`not_in_candidates_rate`** | `count(not_in_candidates) / total_decisions` | What fraction of expert targets are absent from the candidate list. Caused by K being too small or wrong selection criteria. |
| **`in_but_masked_rate`** | `count(in_but_masked) / total_decisions` | What fraction of expert targets are present but illegal. Caused by overly restrictive mask (sun-crossing, ship requirements). |
| **`valid_mapping_rate`** (a.k.a. `mapping_success_rate`) | `count(valid) / total_decisions` | What fraction of expert decisions can be exactly represented by the policy's action space. This is the **ceiling** on BC accuracy. |
| **`unmasked_rate_given_in_candidates`** | `count(valid) / count(in_candidates)` | Of the targets that ARE in the candidate list, what fraction pass the legal mask. Measures *mask quality*. |

### 2.3 Reconciliation: Why 95-98% and 17.8% → 49.3% Don't Contradict

They measure **different things on different candidate modes**:

| Candidate Mode | in_candidates_rate | unmasked_rate_given_in_candidates | valid_mapping_rate |
|----------------|-------------------|----------------------------------|-------------------|
| `old_k7` | ~36% | ~49% | **~17.8%** |
| `full_target` (K=48) | **~98%** | ~50% | **~49.3%** |

- **Phase 2.9B's "95-98%"** = `in_candidates_rate` for `full_target` mode. All planets are candidates, so almost every expert target is in the list. This is *coverage*.
- **Phase 2.11's "17.8% → 49.3%"** = `valid_mapping_rate`. The jump comes from fixing `not_in_candidates` (64% → 0%) by switching to `full_target`. But ~50% of targets are still masked as illegal — a separate problem from coverage.

**Key insight**: `full_target` solved the *coverage* problem (in_candidates: 36% → 98%). It revealed the *mask* problem: ~50% of expert targets fail the legal mask, primarily because `ships_needed >= 3` filters out small reinforce actions and the shipping formula `max(target.ships+1, 3)` doesn't match expert behavior.

### 2.4 Per-Action-Class Breakdown

For `full_target` mode, by action class (from Phase 29 audit):

| Action Class | in_candidates_rate | valid_mapping_rate | Primary Failure Mode |
|-------------|-------------------|-------------------|---------------------|
| attack | 100% | 34.8% | Mask: ships_needed > src.ships |
| expand | 100% | 42.6% | Mask: ships_needed > src.ships |
| reinforce | 100% | 57.8% | Mask: min-ships threshold rejects small reinforces |

## 3. Counting Conventions

### 3.1 Per-Transition vs Per-Expert-Nonnoop-Action

| Convention | Denominator | When Used |
|-----------|-------------|-----------|
| **per-transition** | All decision states (source planets × steps), including noop states AND states where expert chose noop | Aggregate metrics: WR, rates, distributions. All Phase 2.1x reports. |
| **per-expert-nonnoop-action** | Only states where the expert chose a non-noop action (ci > 0) | Action quality metrics: target accuracy, ship count accuracy. |

When reporting a metric, ALWAYS specify the denominator:
- "attack_rate = 9.5% (per-transition)" — 9.5% of all decisions were attack actions.
- "target_top1_accuracy = 34.8% (per-expert-nonnoop)" — of states where the expert acted, 34.8% had the correct target as the policy's top-1 choice.

### 3.2 lb1224 Bug Impact

The lb1224 oracle has a known bug: against `active_random`, it emits 100% noop (never attacks). States relabeled with lb1224 as oracle may underestimate the expert error signal. Phase 2.13 uses heuristic_agent (not lb1224) as oracle for heuristic_agent games to avoid this.

Metrics computed with lb1224 as oracle MUST be annotated: `oracle=lb1224` in the metric name or report.

## 4. Gameplay Metrics

### 4.1 Aggregate Action Rates (per-transition)

| Metric | Definition | Formula |
|--------|-----------|---------|
| `win_rate` | Fraction of games won | `wins / num_games` |
| `capture_rate` | Planet capture events per game turn | `total_captures / total_turns` (per-turn) |
| `expand_rate` | Fraction of decisions that were expand actions | `count(expand) / total_decisions` |
| `attack_rate` | Fraction of decisions that were attack actions | `count(attack) / total_decisions` |
| `reinforce_rate` | Fraction of decisions that were reinforce actions | `count(reinforce) / total_decisions` |
| `noop_rate` | Fraction of decisions that were noop | `count(noop) / total_decisions` |
| `invalid_rate` | Fraction of decisions that produced invalid moves | `count(invalid) / total_decisions` |
| `fallback_rate` | Fraction of decisions that fell back to noop after invalid | `count(fallback) / total_decisions` |

### 4.2 Conditional Action Rates

| Metric | Definition | Formula |
|--------|-----------|---------|
| `policy_noop_when_could_act` | Policy chose noop despite having ≥1 legal non-noop candidate | `count(policy_noop AND can_act) / count(can_act)` |
| `false_noop_rate` | Policy noop, expert would have acted (per has_non_noop) | `count(policy_noop AND expert_act) / has_non_noop` |
| `false_act_rate` | Policy acted, expert would have noop (per has_non_noop) | `count(policy_act AND expert_noop) / has_non_noop` |

### 4.3 Action Quality Metrics (per-expert-nonnoop-action)

| Metric | Definition |
|--------|-----------|
| `target_top1_accuracy` | Expert target = policy's argmax target |
| `target_top3_accuracy` | Expert target in policy's top-3 logits |
| `target_top5_accuracy` | Expert target in policy's top-5 logits |
| `action_class_accuracy` | Policy action class (expand/attack/reinforce) matches expert class |
| `attack_success_rate` | Launches where target planet changed ownership to player within 20 turns |
| `wrong_target_rate` | Policy acted but chose different target than expert |
| `right_target_wrong_ships_rate` | Correct target but ship count differs from expert by >50% |
| `self_weakening_launch_rate` | Launch from planet that was lost to enemy within 10 turns after launch |

### 4.4 Temporal Buckets

| Bucket | Step Range | Typical Game Phase |
|--------|-----------|-------------------|
| early | 0-79 | Initial expansion, neutral capture |
| mid | 80-199 | Contested territory, first attacks |
| late | 200+ | Fleet consolidation, endgame |

## 5. Training Metrics

| Metric | Definition |
|--------|-----------|
| `val_overall_acc` | Fraction of val samples where argmax(logits) == label |
| `val_non_noop_acc` | Fraction of non-noop val samples where argmax == label |
| `val_act_acc` | (two-stage only) Fraction where act_head sigmoid > 0 matches has_act label |
| `val_target_acc` | (two-stage only) Fraction where target_head argmax == label (non-noop only) |
| `val_{action_class}_acc` | Per-class accuracy (expand, attack, reinforce, noop) |
| `avg_logit_margin` | (rankloss only) Mean(logit_correct - max(logit_incorrect)) across non-noop samples |

## 6. DAgger-Specific Metrics

| Metric | Definition |
|--------|-----------|
| `oracle_mappable_rate` | Fraction of DAgger records where oracle action could be mapped to a candidate index |
| `oracle_agreement_rate` | (dual oracle) Fraction where both oracles chose the same target |
| `expert_nonnoop_when_policy_noop` | Count of states where oracle acted but policy nooped |

## 7. Go/No-Go Thresholds

| Check | Threshold | Meaning |
|-------|-----------|---------|
| `invalid_rate` | < 0.5% | RED if exceeded — action decoding bug |
| `fallback_rate` | < 0.5% | RED if exceeded — systematic invalid actions |
| `WR(structured)` | > 0% | GREEN — BC producing winning behavior |
| `capture_rate` | > 0.05 | YELLOW — at least capturing planets |
| `attack_rate` | > 0.05 | YELLOW — at least attempting attacks |
| `self_weakening_launch_rate` | < 15% | RED if exceeded — need safety head |
| `right_target_wrong_ships_rate` | < 20% | RED if exceeded — need ship-count head |
| `false_noop_rate` | < 15% | RED if exceeded — act_head not working |
| `wrong_target_rate` | improvement ≥ 20% | YELLOW if improving — DAgger R3 worthwhile |

## 8. Reporting Conventions

1. Always state the candidate mode and K in any report that includes mapping metrics.
2. Always state whether counting is per-transition or per-expert-nonnoop-action.
3. If lb1224 was used as oracle, annotate the metric name.
4. Temporal bucket thresholds: early=0-79, mid=80-199, late=200+.
5. "Improvement" is always relative to the Phase 2.12 two_stage_act_then_target baseline.
6. Capture is per-turn (not per-game): `total_captures / total_turns`.
