# Local Long-Run Progress

## Current verified state (2026-06-05 ~22:30 审计)

- **Current champion**: **未知** — 无评估数据，无 frozen pool
- **Known-good baseline**: `checkpoints/bc_fixed/bc_best.pt` (BC weight, 仅用于 warm-start)
- **Frozen evaluation suite**: **不存在** — 从未构建
- **Active jobs**:
  | PID | GPU | 命令 | 启动 | 进度 |
  |-----|-----|------|------|------|
  | 4125766 | 0 | `from src.rl.train import train; train('configs/gate1_baseline_continuation.yaml')` | 6/5 17:11 | update 784/2000, 1.6M samples, SPS=97 |
- **GPU ownership**: GPU 0 = PyTorch 训练, GPU 1 = **空闲**
- **Latest completed experiment**: 无 — 训练未完成，从未评估
- **Latest evidence-based conclusion**: 
  1. PyTorch 训练日志缺失 clip_frac/entropy/KL/explained_variance/launch/noop 等 guardrails 要求的关键诊断
  2. JAX env parity 测试 0/30 通过（comet 行星缺失）
  3. JAX vs PyTorch 不可比：≥12 个维度不同
  4. Phase B 未完成：无 leaderboard，无 frozen pool，无 match results

## Current blocker

1. **无 frozen evaluation pool** — 无法评估任何 checkpoint，无法晋升任何候选
2. **训练日志缺失关键诊断** — 无法判断 clip_frac creep、entropy collapse、KL instability
3. **GPU 1 空闲** — 应执行 Phase B 评估或诊断增强

## Next highest-value action

**P0**: 构建分层快速评估，产出 frozen pool（预计 30 min CPU 工作，可用 GPU 1 并行）
**P1**: 增强训练诊断日志（需修改 train.py，影响当前运行中训练）
**P2**: 修复 JAX parity → 通过后可作为受控单 delta 候选

## Decisions that must not be forgotten

1. **当前写为 "completed" 的 Phase B 实际上未完成** — 无任何 leaderboard 数据
2. **JAX parity 0/30 失败** — 在 parity 通过前不应启动 JAX 长期训练
3. **310× 加速是误导性数字** — 真实训练加速为 5.6×（545 vs 97 SPS）
4. **配置文件中实验日志声称 explained_variance target > 0.5，但训练代码根本不记录此指标**
5. **Git 仓库无任何 commit** — 无历史，无法回滚

## Rejected directions and evidence

1. **直接启动 JAX 长期训练** — 拒绝。原因：parity 0/30，≥12 个未控制变量，没有 frozen pool 评估能力
2. **全 11-agent 慢速 league** — 拒绝。原因：heuristic 10s/局导致 ~55 分钟才能完成，应使用分层方案

## Important artifact paths

- 训练日志: `results/local_longrun/gate1_baseline/train.log`
- Checkpoints: `results/local_longrun/gate1_baseline/checkpoints/gate1_baseline_continuation/ckpt_000{200,400,600}.pt`
- BC warm-start: `checkpoints/bc_fixed/bc_best.pt`
- PPO 现货: `checkpoints/orbit_wars_ppo/ckpt_000{025,050}.pt`
- JAX parity report: `results/local_longrun/jax_parity/jax_parity_report.md` (0/30 passed)
- JAX smoke log: `results/local_longrun/jax_smoke.log`
- 实验日志: `results/local_longrun/experiment_journal.md`
