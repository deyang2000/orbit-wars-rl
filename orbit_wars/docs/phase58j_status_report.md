# Phase 58J Status Report — 2026-06-13

## TL;DR

Hard-listwise subplan ranker 达到第一阶段 gate：held-out validation top5 从 Phase 58I 的 **11.37%** 提升到 **14.01%**，超过旧裸 ranker **12.1%**。illegal / empty top1 继续保持 **0% / 0%**。但还没有达到理想的 20%-25%，所以只建议做很小的 Kaggle smoke，不建议大规模评测或继续宣称策略已生效。

## 主因诊断

Phase 58I 没过线的主因是训练 slate 仍然太“随机”：`scripts/phase58i_train_listwise_subplan_ranker.py` 在每 row 放入 positives + random negatives，但 full eval 面对的是平均 **5170.9** 个 candidates/row。模型在 validation 中真正误选的是 full list 的 top wrong candidates，而这些 hard negatives 不一定进入训练 slate。

Phase 58J 修正：每个 hard epoch 用当前模型扫 train rows 的 full candidate list，取 top wrong candidates 加入训练 slate。

## 实现

修改文件：
- `scripts/phase58i_train_listwise_subplan_ranker.py`

新增能力：
- `--hard-start-epoch`
- `--hard-refresh-every`
- `--hard-per-row`
- `--hard-top-scan`
- 每 row 存 `hard_indices`
- 输出 hard negative intent / category / similarity 统计

正式命令输出：
- `checkpoints/phase58j_hard_1k/phase58i_listwise_report.json`
- checkpoint: `checkpoints/phase58j_hard_1k/listwise_subplan_ranker_best.pkl`

数据：
- `data/traces/zoo_distill/memdistill_official_heuristic_vs_robust_64_1910000_targets.jsonl`
- `data/traces/zoo_distill/official_heuristic_vs_robust_128_3110000_stream_targets.jsonl`

Split:
- limit: 1000 rows
- active rows: 685
- train rows: 548
- validation rows: 137
- seed: 20260625

## Hard Negative Mining

Typical hard epoch stats:
- rows_with_hard: 548 / 548
- hard_total: 87491
- hard_per_row_mean: 159.66
- hard_per_row_p90: 160
- avg_similarity: ~1.68-1.71
- target_label_rate: ~13%-16%
- source_label_rate: ~40%-42%

Main hard categories:
| Category | Meaning | Typical Count |
|----------|---------|---------------|
| `same_source_wrong_target` | source mostly right, target wrong | ~35K-37K |
| `near_miss` | partially similar to teacher | ~21K-23K |
| `intent_wrong` | wrong tactical intent | ~17K-19K |
| `same_target_wrong_source` | target right, source wrong | ~8K-10K |
| `unrelated` | no close match | ~2K-3K |
| `same_target_source_wrong_launch` | target/source right, launch count wrong | <250 |
| `launch_wrong` | launch count mismatch | <300 |

Interpretation: current ranker most often chooses the right source neighborhood but wrong target; target selection remains the dominant weakness.

## Validation Results

| Model | val top1 | val top5 | source top1 | target top1 | illegal/empty top1 |
|-------|----------|----------|-------------|-------------|--------------------|
| Phase 58I listwise | 6.01% | 11.37% | 16.09% | 9.44% | 0% / 0% |
| Phase 58J hard-listwise | **8.08%** | **14.01%** | 16.86% | **12.83%** | 0% / 0% |

Full 1K diagnostic:
- top1: 11.72%
- top5: 18.35%
- source top1: 18.98%
- target top1: 15.26%
- source top5: 29.61%
- target top5: 23.84%

Gate:
- validation top5 > 12.1%: **pass**
- validation top5 >= 20%: fail
- validation top5 >= 25%: fail
- illegal / empty selected rate 0%: **pass**

## Recommendation

This is the first held-out offline pass, so a very small Kaggle smoke is now justified. Keep it tiny:
- heuristic 4 games
- robust 4 games
- stop immediately if wrapper/action format fails or runtime is too slow

Do not run large Kaggle eval yet. The next offline fix should target target selection, because hard negatives are dominated by `same_source_wrong_target`.
