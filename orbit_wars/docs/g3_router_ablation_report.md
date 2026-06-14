# G3.2 Router Parameter Ablation Report

**Date**: (fill after run)
**Run dir**: `results/g3_router_ablation/`
**Games/pair**: 30 (ablation) / 100 (high-confidence top variants)

---

## 1. ELO Rankings

(Fill from `elo_ratings.csv`)

| Rank | Agent | ELO | Win Rate |
|------|-------|-----|----------|
| 1 | marco_dg_v3 | ? | ? |
| 2 | launch_safety | ? | ? |
| ... | ... | ... | ... |

---

## 2. Which single change is most useful?

Comparing each single-change variant against baseline:

| Variant | ELO | Δ vs Baseline | switch_count | override_rate | no_op_rate |
|---------|-----|--------------|-------------|---------------|------------|
| g3_router_baseline | ? | 0 | ? | ? | ? |
| g3_router_margin010 | ? | ? | ? | ? | ? |
| g3_router_window8 | ? | ? | ? | ? | ? |
| g3_router_finish_relaxed | ? | ? | ? | ? | ? |
| g3_router_midlate_bonus | ? | ? | ? | ? | ? |
| g3_router_all_g32 | ? | ? | ? | ? | ? |

**Answer**: (fill — which single variant had highest ELO)

---

## 3. Does combined (all_g32) beat individual changes?

**Answer**: (fill — compare g3_router_all_g32 ELO vs best single-change ELO)

---

## 4. Does switch_margin 0.10 produce effective expert switches?

**Baseline** switch_count: ?  
**margin010** switch_count: ?

**Answer**: (fill — did lowering margin increase switches? were the additional switches beneficial?)

---

## 5. Does route_window 8 cause excessive oscillation?

**Baseline** switch_count: ?  
**window8** switch_count: ?

**Answer**: (fill — is switch_count reasonable or is there visible churn?)

---

## 6. Does finish_attack actually improve late game?

**Baseline** finish_attack overrides: ?  
**finish_relaxed** finish_attack overrides: ?

**Answer**: (fill — did relaxed thresholds trigger finish_attack? did it improve late-game win rate?)

---

## 7. Do mid/late bonuses put the right experts in the right phase?

**Baseline** expert distribution:
- marco_dg_v3: ?%
- launch_safety: ?%
- lb1224: ?%

**midlate_bonus** expert distribution:
- marco_dg_v3: ?%
- launch_safety: ?%
- lb1224: ?%

**Answer**: (fill — did lb1224 usage increase in mid/late? did launch_safety appear more in mid?)

---

## 8. Does best G3.2 beat G3.1 baseline?

Best variant: ? (ELO ?)  
Baseline: ? (ELO ?)  
Delta: ?

**Answer**: (fill — is there a measurable improvement?)

---

## 9. Does best G3.2 approach or beat marco/launch_safety?

Best variant vs marco_dg_v3: ?% win rate  
Best variant vs launch_safety: ?% win rate

**Answer**: (fill — how close are we to the top?)

---

## 10. Should we proceed to learned gate?

Gap to top (marco/launch): ? ELO

**Decision criteria**:
- Gap < 100 ELO → ready for learned gate
- Gap 100-200 ELO → router tuning still productive, learned gate optional
- Gap > 200 ELO → more ablation / architecture changes needed

**Answer**: (fill)

---

## Key Telemetry Observations

- `switch_count`: are we seeing non-zero but controlled switching? (target: 1-10 per game)
- `override_count`: staying in 3-8% range? (target: not excessive)
- `finish_attack`: is it triggering at all? (baseline may never trigger)
- `no_op_respected_count`: still reasonable? (target: > 0, showing no-op respect working)
- `fallback_count`: 0 for all variants? (should be near-zero)

---

## Conclusion

(Fill — summary paragraph answering: what worked, what didn't, and recommended next step)
