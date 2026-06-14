# Phase 58I Status Report — 2026-06-13

## TL;DR

Phase 58I 修的是 ranker 目标错位，不改 candidate generator。新增 listwise/multi-positive subplan ranker 后，1K full diagnostic top5 从 Phase 58H 最好约 12.0% 提升到 **17.17%**，超过旧裸 ranker 12.1%；但 held-out validation top5 只有 **11.37%**，没有稳定超过 12.1%，更没有达到 25% gate。因此不跑 Kaggle smoke。

## 失败主因诊断

1. `scripts/phase58h_train_subplan_ranker.py` 用 sampled pairwise negatives 训练，但 eval 是每 row 几千候选里的全局 top5；训练目标和评估目标不一致。
2. 58H 的 `exact_key` 只看 `(target_id, source_set, launch_count)`，eval 把同 exact key 的多个 amount-ratio 候选都算 positive，但训练用 `by_key.setdefault(...)` 每个 key 只取第一个 positive，存在 multi-positive label 错位。
3. 58H 训练曲线能把 `pos_gt_neg` 推到 95%+，但真实 full-candidate top5 仍只有 9.6%-12.0%，说明 sampled negatives 太容易，不能代表 top wrong candidates。
4. 1K cache 里每 active row 平均 **5170.9** candidates、平均 **12.47** positive candidates，问题天然是 listwise/multi-positive ranking。

## 新增实现

| 文件 | 内容 |
|------|------|
| `scripts/phase58i_train_listwise_subplan_ranker.py` | 缓存每 row candidates/features/labels；multi-positive listwise softmax；exact/target/source multitask heads；train/validation split eval |

关键点：
- 不改 `src/jax_rl/planner_candidates.py` 的候选模板。
- labels 覆盖所有 exact-equivalent positives，不再只取第一个 candidate。
- 排序时 mask illegal / empty action，top1 illegal/empty rate 均为 0。
- 只有离线 gate 过才考虑 Kaggle；本轮未跑 Kaggle。

## 数据与 Split

数据路径：
- `data/traces/zoo_distill/memdistill_official_heuristic_vs_robust_64_1910000_targets.jsonl`
- `data/traces/zoo_distill/official_heuristic_vs_robust_128_3110000_stream_targets.jsonl`

正式 run：
- output: `checkpoints/phase58i_multitask_1k/phase58i_listwise_report.json`
- limit: 1000 rows
- active_rows: 685
- train_rows: 548
- val_rows: 137
- seed: 20260623
- subplan coverage: 95.14%
- positive candidates: 8542

## Offline Results

| Eval | top1 | top5 | source top1 | target top1 | source top5 | target top5 | illegal/empty top1 |
|------|------|------|-------------|-------------|-------------|-------------|--------------------|
| train | 12.33% | 18.72% | 20.56% | 16.36% | 30.53% | 24.54% | 0% / 0% |
| validation | 6.01% | **11.37%** | 16.09% | 9.44% | 25.11% | 16.95% | 0% / 0% |
| full 1K diagnostic | 10.99% | **17.17%** | 19.62% | 14.90% | 29.38% | 22.93% | 0% / 0% |

Comparison:
- Phase 58H best top5: ~12.0%
- old raw ranker top5: 12.1%
- Phase 58I full diagnostic top5: **17.17%**, improved
- Phase 58I held-out validation top5: **11.37%**, not improved enough
- 25% gate: **failed**

## Conclusion

58I proves the ranking objective fix helps on the same diagnostic distribution, but the learned scorer still does not generalize enough on held-out rows. The remaining bottleneck is not candidate coverage; it is missing planner-value signal for distinguishing top wrong subplans from teacher subplans.

Next minimal fix:
1. Persist the 1K cache to disk so experiments do not regenerate 3.5M candidates each run.
2. Add hard-listwise training: after each epoch, score full candidate lists and train on top wrong candidates plus all positives.
3. Add per-intent eval and focus on `multi_source_sync` / `defend_owned`, where exact source-set choice is hardest.
4. Only run Kaggle smoke after held-out top5 clearly exceeds 12.1%, ideally >=25%.
