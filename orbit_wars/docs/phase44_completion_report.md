# Phase 44 Completion Report

**Date**: 2026-05-29  
**Goal**: Gate extraction from official high-score replays → learned override gate signal assessment

---

## 1. Batch Status

| Batch | Rows | Status | Elapsed (s) | Errors | Override Rate |
|-------|------|--------|-------------|--------|---------------|
| 0 | 57,930 | complete | 704.6 | 0 | 45.5% |
| 1 | 58,784 | complete | 596.8 | 0 | 45.0% |
| 2 | 54,110 | complete | 729.4 | 0 | 45.3% |
| 3 | 57,938 | complete | 787.4 | 0 | 41.8% |
| 4 | 55,676 | complete | 658.5 | 0 | 45.3% |
| 5 | 55,776 | complete | 724.5 | 0 | 45.4% |
| 6 | 56,574 | complete | 786.4 | 0 | 44.2% |
| 7 | 51,304 | complete | 541.8 | 0 | 44.8% |
| **Total** | **448,092** | **8/8 complete** | — | **0** | **44.6%** |

All 8 ACP jobs completed with zero errors.

---

## 2. Phase Distribution

| Phase | Count | Ratio | Target |
|-------|-------|-------|--------|
| early | 280,398 | 62.6% | 25% |
| mid   | 100,889 | 22.5% | 50% |
| late  | 66,805  | 14.9% | 25% |

Phase detection is working (step-ratio-based) but early-heavy. This reflects actual game dynamics — many states cluster at the start. Mid and late phases have adequate samples for training (>66K each).

---

## 3. Label Distribution

| Label | Count | Ratio |
|-------|-------|-------|
| Override | 200,070 | 44.6% |
| No-op    | 230,772 | 51.5% |
| Unknown  | 0       | 0.0% |

### Per-Phase Override Rate

| Phase | Override | No-op | Override% | No-op% |
|-------|----------|-------|-----------|--------|
| early | 84,167   | 148,907 | 30.0% | 53.1% |
| mid   | 65,307   | 42,096  | 64.7% | 41.7% |
| late  | 50,596   | 39,769  | 75.7% | 59.5% |

Override rate increases sharply from early→mid→late. In late game, 75.7% of expert actions need override per official replays.

---

## 4. Expert Gap Analysis

**Expert agreement with official actions:**

| Expert | Overall | Early | Mid | Late |
|--------|---------|-------|-----|------|
| launch_safety | 57.3% | 55.6% | 58.1% | 63.4% |
| marco_dg_v3   | 62.5% | 61.3% | 63.8% | 65.4% |

marco_dg_v3 consistently closer to official replays across all phases.

**Main gap**: Experts are **too aggressive**. 22% of expert "launch" actions should be "noop" per official high-score replays. This is the opposite of the expected behavior — high-skill players are more conservative, waiting for the right timing rather than spamming launches.

Late game override rate (75.7%) suggests players make highly contextual decisions that rule-based experts miss.

---

## 5. Gate Smoke Training

| Model | Split | Accuracy | Macro F1 |
|-------|-------|----------|----------|
| Majority Baseline | random | 55.4% | 35.7% |
| Logistic Regression | random | 73.6% | 73.0% |
| MLP | random | 99.7% | 99.7% |
| Majority Baseline | step-threshold | 23.6% | 19.1% |
| Logistic Regression | step-threshold | 69.2% | 40.9% |
| MLP | step-threshold | 99.2% | 98.9% |

### Signal Assessment

- **LR beats majority** on both random (73.0% vs 35.7%) and step-threshold (40.9% vs 19.1%) splits
- **MLP is inflated** (99%+) — expert distance features (`launch_safety_dist`, `marco_dist`) and agreement flags (`ls_agree`, `md_agree`) encode label information directly
- **Real signal is marginal**: without ship/growth features, only `step_ratio`, `phase_encoded`, and `total_planets` provide independent predictive power

---

## 6. Critical Blocker

**Ship/growth features are ALL ZERO** — extraction bug:
- `my_ships`, `enemy_ships`, `neutral_ships`, `total_ships`: all zero
- `my_growth`, `enemy_growth`, `neutral_growth`: all zero
- `num_my_planets`, `num_enemy_planets`, `num_neutral_planets`: all zero
- All ratio/advantage features derived from above: all zero

The extraction script (`scripts/45_worker_gate_extract.py`) records action classifications and phase labels correctly, but does not populate board state features. This must be fixed before meaningful G3.6 gate training.

---

## 7. G3.6 Learned Override Gate Readiness

| Criterion | Status |
|-----------|--------|
| Merged dataset | **YES** — 448K rows |
| Override rate > 10% | **YES** — 44.6% |
| All phases represented | **YES** — early/mid/late |
| Mid/late samples sufficient | **YES** — 168K |
| Label balance 30-70% | **YES** — 45/55 |
| Ship/growth features populated | **NO** — all zero |
| Episode-level split possible | **NO** — no episode_id |
| Model beats majority | **YES** — on available features |

**Verdict**: BLOCKED on feature extraction. Fix the extraction script to populate board state features, then re-extract. Label quality and sample count are adequate.

---

## 8. Next Steps

1. **Fix extraction**: `scripts/45_worker_gate_extract.py` — populate `my_ships`, `enemy_ships`, `neutral_ships`, `my_growth`, `enemy_growth`, `neutral_growth`, planet counts from observation
2. **Add episode_id**: critical for proper episode-level train/val split
3. **Re-extract**: 1-2 test batches first to verify features, then full 1000 episodes
4. **G3 Night Burn**: `g3nb_20260529_025736` — batch files prepped but no ACP jobs submitted. Resume after feature fix.

---

## 9. Files Produced

| File | Description |
|------|-------------|
| `data/gate_dataset/gate_phase44_merged.parquet` | 448K-row merged dataset |
| `data/gate_dataset/gate_phase44_manifest.csv` | Batch manifest |
| `data/gate_dataset/gate_phase44_merge_report.md` | Merge report |
| `docs/g35_vs_official_replay_phase44_report.md` | 6-question analysis |
| `results/official_replay_analysis/phase44_summary.csv` | Analysis CSV |
| `results/gate_smoke_phase44/gate_metrics.json` | Smoke training metrics |
| `results/gate_smoke_phase44/confusion_matrix.csv` | Confusion matrices |
| `results/gate_smoke_phase44/gate_smoke_report.md` | Smoke training report |
| `scripts/48_merge_gate_batches.py` | Merge script |
| `scripts/48_analyze_phase44.py` | Analysis script |
| `scripts/48_gate_smoke_train.py` | Smoke training script |

---

*Generated 2026-05-29 — Phase 44*
