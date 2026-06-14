# Phase 58F Status Report — 2026-06-13

## TL;DR

Planner-level candidate interface **生效**：subplan diagnostic 在 1K teacher rows 上达到 **95.14% coverage**，source-set recall **99.59%**，明显超过裸 pair ranker 的 source recall 59.9%。但 subplan ranker **尚未生效**：多版 scorer 的 top5 subplan recall 只有 9.6%-12.0%，没有显著超过裸 ranker top5 12.1%，因此按 gate 未进入 Kaggle smoke。

## 已新增

| 文件 | 用途 |
|------|------|
| `src/jax_rl/planner_candidates.py` | 生成 planner-level `CandidateSubplan`，覆盖 expand / attack / defend / reinforce / snipe / multi-source / noop |
| `scripts/phase58f_parse_teacher_actions.py` | 解析 teacher action，输出 tactical intent 分布和失败样例 |
| `scripts/phase58g_subplan_diagnostic.py` | 计算 subplan coverage、target/source/intent recall、launch/amount error、uncovered examples |
| `scripts/phase58h_train_subplan_ranker.py` | 训练 subplan ranker，支持 source/target id mask、state features、hard-negative mining |
| `agents/phase58h_subplan_ranker_agent.py` | Kaggle wrapper，可加载 subplan ranker checkpoint 并展开 subplan actions |

## Diagnostic 结果

命令输出：`results/phase58f/subplan_diagnostic_1k_split_k4.json`

| 指标 | 值 |
|------|----|
| rows | 1000 |
| active_rows | 685 |
| teacher_subplans | 2202 |
| subplan_coverage | **95.14%** |
| relaxed_coverage | 97.77% |
| target_recall | 98.86% |
| source_set_recall | **99.59%** |
| tactical_intent_recall | 97.77% |
| avg_candidate_count | 4164.7 |
| p90_candidate_count | 10245 |

结论：不要再扩大裸 `(source,target,fraction)` 候选集；teacher 决策已经可以被 planner-level subplan 表示解释。

## Ranker 结果

| 版本 | 主要变化 | top1 | top5 | source-set top1 | 结论 |
|------|----------|------|------|-----------------|------|
| v2 | source id stats | 2.11% | 11.97% | 9.86% | 未过 gate |
| v3 | 几何/预算特征 | 3.99% | 11.74% | 16.20% | 未过 gate |
| v4 | source/target id mask | 2.11% | 9.62% | 18.78% | 未过 gate |
| v5 | hard-negative mining 400 rows | 1.64% | 9.62% | 15.26% | 未过 gate |
| v6 | state/step/global features | 2.58% | 10.80% | 18.78% | 未过 gate |

最好 top5 仍未显著超过旧裸 ranker 的 12.1%，所以没有跑 Kaggle smoke。

## 关键判断

1. `CandidateSubplan` 表示是正确方向：coverage gate 已过。
2. 当前 MLP pairwise scorer 不够：它能打赢 sampled negatives，但全候选 ranking 仍被大量 top wrong subplans 淹没。
3. hard-negative mining 有工程瓶颈：每 1K rows 需要反复生成 4K-10K candidates/row，必须缓存 `cands/features/by_key`。
4. 下一步不该回到 candidate_ranker_v4，也不该继续加 source negatives；应该改 listwise/structured subplan ranker。

## 下一步建议

1. 建 `phase58i_build_subplan_cache.py`：把每 row 的 candidates、features、exact keys、teacher positive indices 落盘。
2. 建 listwise ranker：每个 row 对所有 candidates 做 multi-positive BCE 或 sampled softmax，而不是 pairwise margin。
3. 训练时按 target/intent 分层 hard negatives，并记录 per-intent recall，优先修 `multi_source_sync` 和 `defend_owned`。
4. 只有当 top5 subplan recall 明显超过 12.1% 后，再跑 Kaggle heuristic/robust smoke。
