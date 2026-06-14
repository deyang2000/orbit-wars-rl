# Orbit Wars 社区资源收割报告

**日期:** 2026-05-26
**范围:** 8 个 Kaggle 公开 kernel 的系统性分析
**目标:** 发现可纳入 selector_v2 / Agent Zoo / imitation teacher 的高价值资源

---

## 执行摘要

从 Kaggle 拉取了 8 个 Orbit Wars 社区 kernel，全部成功。其中 2 个（kernel 3 & 4）代码完全相同，实际独立资源为 7 个。

**关键发现：**

- **lb-1224 agent（kernel 3/4）** 是功能最丰富的社区 agent，包含 10 种任务类型、完整物理引擎、4-player 逻辑和 shot validator，应作为 **P0** 优先集成
- **ML validator（kernel 5）** 是唯一包含训练好的 ML 模型（3 模型 MLP ensemble）的资源，可作为 selector_v2 的即插即用 shot 评分模块
- **v25 agent（kernel 1）** 相比 v22（kernel 2）在舰队推断上有明确改进，v22 被 v25 完全取代
- **Kernel 8（visualizer）** 对 agent 开发无价值，标记为 **P3**

---

## 拉取结果

| # | Kernel | 作者 | 状态 | 格式 |
|---|--------|------|------|------|
| 1 | orbit-wars-v25-improved-inference | mohit98765 | OK | .py (633 行) |
| 2 | orbit-wars-v22-domination | mohit98765 | OK | .py (593 行) |
| 3 | orbit-wars-lb-1224-fork | scenerysunfireink | OK | .ipynb (~3000 行) |
| 4 | orbit-star-wars-lb-max-1224 | romantamrazov | OK | .ipynb (~3000 行) |
| 5 | train-submit-v4-ml-validator-topk2-tutorial | konbu17 | OK | .ipynb |
| 6 | orbit-wars-tactical-fleet-control-and-expansion | avikdas567 | OK | .ipynb |
| 7 | data-generation-expert-imitation-for-rl | fedorbaart | OK | .ipynb (232 行) |
| 8 | utility-tactical-visualizer-for-orbit-wars | fedorbaart | OK | .ipynb (61 行) |

**注意:** Kernel 3 和 Kernel 4 代码逐字节相同（113,389 字符），仅有 metadata 不同。Kernel 4 是对 Kernel 3 的直接 fork。

---

## 逐资源详细分析

### 1. mohit98765/orbit-wars-v25-improved-inference

**文件:** `notebooks/resource_harvest/01_orbit_wars_v25_improved_inference/`
**提取:** `src/from_notebooks/resource_harvest/orbit_wars_v25_inference.py`

**摘要:** 在 v22 "Domination" 基础上的增量改进。核心变化是 `_infer_fleet_target()` 使用 `from_planet_id`（fleet[5]）从出发星球坐标计算预期发射角度，而非从舰队当前位置计算，对非轨道来源星球的目标推断更准确。保留 v22 全部功能：N-way 协同攻击、生产比率感知（aggressive/defensive 模式切换）、紧凑中立竞速（二分搜索最小船只数）、必死星球撤离、残兵前线路由。

**评分矩阵:**

| 标准 | 评分 | 证据 |
|------|------|------|
| 可直接封装 agent | **YES** | 单个 `agent(obs)` 函数，支持 dict/object 双模式 |
| 新策略模块 | NO | 所有逻辑内联在 agent() 中 |
| 舰队推断 | **YES** | 改进的 `_infer_fleet_target` 使用 from_planet_id |
| ML 验证器 | NO | 纯几何/启发式 |
| 更好目标评分 | **YES** | ROI 评分 + 生产权重 + 双倍敌方权重 |
| 多源攻击/蜂群 | **YES** | N-way 协同，按旅行时间排序，最小获胜组 |
| 防御/疏散 | **YES** | 必死星球标记（2.5x 阈值）、阶段感知预备队 |
| 4-player 逻辑 | PARTIAL | 处理多敌人但无优先级或联盟 |
| selector_v2 集成 | **YES** | 干净的 `agent(obs)` 接口 |
| Imitation teacher | **YES** | 确定性启发式，可生成训练轨迹 |

---

### 2. mohit98765/orbit-wars-v22-domination

**文件:** `notebooks/resource_harvest/02_orbit_wars_v22_domination/`
**提取:** `src/from_notebooks/resource_harvest/orbit_wars_v22_domination.py`

**摘要:** v25 的前身。"Domination" 引入 N-way 协同攻击、生产比率感知、必死星球撤退、紧凑中立竞速和后期残兵路由。舰队推断仅使用当前舰队位置 + 轨道截获点，未使用 `from_planet_id`——这是被 v25 修正的关键缺陷。

**评分矩阵:** 与 v25 大部分相同，以下为差异：

| 标准 | 评分 | 证据 |
|------|------|------|
| 舰队推断 | **PARTIAL** | 无 origin-based 推断，v25 修复了此问题 |
| selector_v2 集成 | YES | 但被 v25 完全取代 |
| Imitation teacher | YES | v25 会产生更高质量数据 |

**v22 vs v25 关键差异:**

| 方面 | v22 | v25 |
|------|-----|-----|
| `_infer_fleet_target` 签名 | 6 参数 | 增加 `from_planet` 参数（可选） |
| 非轨道源推断 | 仅用舰队当前位置 | 用出发星球的固定发射角度（cos阈值 0.93） |
| 威胁分类 | agent() 内联循环，cos 阈值 0.4 | 委托给 `_infer_fleet_target`，准确性更高 |

**结论:** v25 严格优于 v22。v22 仅保留用于消融研究和作为低成本 selector 备选。

---

### 3 & 4. lb-1224 Agent（两个 fork，代码相同）

**文件:** `notebooks/resource_harvest/03_orbit_wars_lb_1224_fork/` 和 `04_orbit_star_wars_lb_max_1224/`
**提取:** `src/from_notebooks/resource_harvest/03_orbit_wars_lb_1224_fork.py`

**摘要:** 这是本批次中最全面、功能最丰富的 agent。单文件 ~3000 行，基于任务驱动的规划架构。包含完整的轨道物理引擎（太阳碰撞、彗星预测、速度曲线）、WorldModel 类（逐星球时间线仿真）、以及 10 种任务类型：reinforce、rescue、recapture、elimination、gang-up、snipe、swarm（2-source 和 3-source）、single capture、crash exploit、followup。所有任务按评分贪婪执行，附带精确船只数量和到达时间约束。支持 `agent(obs, config)` 标准接口。

**这是社区中最完整的 agent，功能覆盖远超其他任何资源。**

**评分矩阵:**

| 标准 | 评分 | 证据 |
|------|------|------|
| 可直接封装 agent | **YES** | `agent(obs, config)` + `build_world(obs)` |
| 新策略模块 | **YES** | 10 种任务类型 + 完整物理引擎 + WorldModel |
| 舰队推断 | **YES** | `fleet_target_planet()` + `build_arrival_ledger()` + `resolve_arrival_event()` |
| ML 验证器 | **YES** | `settle_plan()` 完整几何 shot 验证器（非 ML，但完整） |
| 更好目标评分 | **YES** | `target_value()` 含 18+ 乘数（static/rotating/hostile/neutral/safe/contested/comet/snipe/swarm 等） |
| 多源攻击/蜂群 | **YES** | 2-source 和 3-source swarm，pair_tol=2，top_k=5 |
| 防御/疏散 | **YES** | rescue + reinforce + doomed evacuation 三层防御体系 |
| 4-player 逻辑 | **YES** | `FOUR_PLAYER_*` 常量，weakest_enemy 追踪，elimination bonus，gang-up 利用敌人内斗，crash exploit |
| selector_v2 集成 | **YES** | `plan_moves(world, deadline)` 可直接被 selector 调用 |
| Imitation teacher | PARTIAL | 复杂启发式可生成训练数据但决策噪音多 |

**关键可复用模块:**
- `WorldModel` — 全局状态仿真器（舰队到达、战斗结算）
- `settle_plan()` — shot 验证器（迭代细化所需船只数）
- `target_value()` — 18+ 乘数的目标评分系统
- `build_swarm_missions` — 2/3 源蜂群攻击
- `build_gang_up_missions` — 4-player 合击逻辑

---

### 5. konbu17/train-submit-v4-ml-validator-topk2-tutorial

**文件:** `notebooks/resource_harvest/05_train_submit_v4_ml_validator/`
**提取:** `src/from_notebooks/resource_harvest/05_train_submit_v4_ml_validator.py`

**摘要:** 本批次中唯一的 ML 资源。训练了一个 3 模型 MLP ensemble（24 维特征，每个 ~3.5k 参数）作为 shot validator，在自对弈数据上训练（v4 agent × 5 内联对手 + v4-vs-v4 对局）。MLP 作为二元分类器：预测攻击能否成功占领目标。3 层混合架构：v4 规则库提议 ~6.7 动作/回合 → ensemble MLP 过滤概率 < 0.30 的动作 → topk1 保留单次最大舰队动作。导出为 NumPy `.npz`，纯 NumPy 推理（matmul + ReLU + sigmoid），无需 PyTorch。

**评分矩阵:**

| 标准 | 评分 | 证据 |
|------|------|------|
| 可直接封装 agent | PARTIAL | wrapper 可提取但 v4 基座未内联 |
| 新策略模块 | **YES** | ensemble-shot-validator + topk1 混合策略（三层过滤） |
| 舰队推断 | NO | 无舰队意图推断，仅评估 v4 提议的 shot |
| ML 验证器 | **YES** | 核心贡献：3 模型 ensemble MLP 二元分类器 |
| 更好目标评分 | PARTIAL | 从 v4 规则基座继承，validator 是元分类器 |
| 多源攻击/蜂群 | NO | topk1 实际减少到每回合 1 个动作 |
| 防御/疏散 | NO | 完全依赖 v4 规则基座 |
| 4-player 逻辑 | NO | 仅在 2-player 模式下训练 |
| selector_v2 集成 | **YES** | 24 维特征编码器 + 训练权重可直接作为 scoring 模块 |
| Imitation teacher | NO | 只收集 shot-level 标签，非完整动作分布 |

**集成要点:** 24 维特征提取器 + ensemble `.npz` 权重 + 推理函数（60 行纯 NumPy）可提取为 `src/from_notebooks/resource_harvest/ml_validator.py`，供 selector_v2 作为 shot-quality gate 调用。需要重新训练以适配新 agent 的动作分布，或至少在新数据上校准概率阈值。

---

### 6. avikdas567/orbit-wars-tactical-fleet-control-and-expansion

**文件:** `notebooks/resource_harvest/06_tactical_fleet_control/`
**提取:** `src/from_notebooks/resource_harvest/06_tactical_fleet_control.py`

**摘要:** 自包含的规则基 agent。两阶段决策：defense/reinforcement → offensive。轨道感知目标选择：通过旋转预测行星位置进行截获计算。太阳碰撞避免：检查每条发射轨迹的太阳遮挡（ray-circle intersection），拒绝穿越太阳的路径。预备队系统：每个行星保留基础驻军（按生产和入站敌人压力缩放）。

**这是唯一实现太阳碰撞射线检测的资源，也是唯一采用 defense-first（防御优先）决策顺序的。**

**评分矩阵:**

| 标准 | 评分 | 证据 |
|------|------|------|
| 可直接封装 agent | **YES** | 干净的 `agent(obs)`，依赖仅 math + collections |
| 新策略模块 | **YES** | 轨道预测截获 + defense-first 双阶段 + 太阳碰撞射线检测 |
| 舰队推断 | PARTIAL | `_enemy_pressure_on()` 做 ray-circle 截获估计 ETA，但不分类意图 |
| ML 验证器 | NO | 纯规则基 |
| 更好目标评分 | **YES** | `_target_score()` production × remaining-time + ownership bonus + solar-distance penalty |
| 多源攻击/蜂群 | PARTIAL | 多源迭代攻击但无同步到达协调 |
| 防御/疏散 | **YES** | 独立防御阶段，按威胁排序派出援军，`_reserve_for()` 驻军系统 |
| 4-player 逻辑 | NO | 仅 `owner == me` vs `owner != me` 二分 |
| selector_v2 集成 | **YES** | 辅助函数（`_target_score`, `_attack_requirement`, `_reserve_for`）可单独调用 |
| Imitation teacher | PARTIAL | 确定性可生成轨迹，但无概率输出 |

---

### 7. fedorbaart/data-generation-expert-imitation-for-rl

**文件:** `notebooks/resource_harvest/07_expert_imitation_for_rl/`
**提取:** `src/from_notebooks/resource_harvest/data_generation_expert_imitation.py`

**摘要:** 纯数据生成管线。通过运行启发式 expert agent 的自对弈比赛生成 imitation learning 数据集。核心工具 `resolve_target()` 执行物理轨迹仿真（250 步迭代）将连续发射角度映射回离散目标星球 ID。数据平衡：保留 100% 活跃回合但仅保留 5% 被动回合。结果存储为压缩 Parquet 文件。支持 2p 和 4p 配置。

**评分矩阵:**

| 标准 | 评分 | 证据 |
|------|------|------|
| 可直接封装 agent | NO | 从外部 submission.py 加载 agent，未内联 |
| 新策略模块 | NO | 纯数据管线 |
| 舰队推断 | **YES** | `resolve_target()` 完整物理轨迹仿真 |
| ML 验证器 | PARTIAL | `resolve_target` 是物理基验证器（非 ML） |
| 更好目标评分 | NO | 无评分逻辑 |
| 多源攻击/蜂群 | NO | 无攻击编排 |
| 防御/疏散 | NO | 无防御逻辑 |
| 4-player 逻辑 | PARTIAL | 支持 4p 配置但无特殊逻辑 |
| selector_v2 集成 | PARTIAL | `resolve_target()` 可作 shot 验证工具函数 |
| Imitation teacher | **YES** | 整个 notebook 就是为此设计的 |

**关键可复用模块:** `resolve_target()` — 物理基 shot 目标解析器，是 selector_v2 中 shot 验证的实用工具。

---

### 8. fedorbaart/utility-tactical-visualizer-for-orbit-wars

**文件:** `notebooks/resource_harvest/08_tactical_visualizer/`
**提取:** `src/from_notebooks/resource_harvest/tactical_visualizer.py`

**摘要:** 纯可视化包装器。从外部 Kaggle Dataset 导入自定义 `render()` 函数渲染 episode。无 agent 逻辑、策略代码或决策模块。仅用于调试/展示。

**评分矩阵:** 10 项标准均为 **NO**。

**结论:** 对 agent 开发零价值。

---

## 评分总览矩阵

| # | Kernel | 1 Agent | 2 Strategy | 3 FleetInf | 4 Validator | 5 Scoring | 6 Swarm | 7 Defense | 8 4-Player | 9 Selector | 10 Teacher |
|---|--------|---------|------------|------------|-------------|-----------|---------|-----------|------------|------------|------------|
| 1 | v25 Inference | **YES** | NO | **YES** | NO | **YES** | **YES** | **YES** | PARTIAL | **YES** | **YES** |
| 2 | v22 Domination | **YES** | NO | PARTIAL | NO | **YES** | **YES** | **YES** | PARTIAL | YES | YES |
| 3 | lb-1224 Fork | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** | PARTIAL |
| 4 | lb-max-1224 | 与 #3 完全相同 | | | | | | | | | |
| 5 | ML Validator | PARTIAL | **YES** | NO | **YES** | PARTIAL | NO | NO | NO | **YES** | NO |
| 6 | Tactical Fleet | **YES** | **YES** | PARTIAL | NO | **YES** | PARTIAL | **YES** | NO | **YES** | PARTIAL |
| 7 | Expert Imitation | NO | NO | **YES** | PARTIAL | NO | NO | NO | PARTIAL | PARTIAL | **YES** |
| 8 | Visualizer | NO | NO | NO | NO | NO | NO | NO | NO | NO | NO |

---

## 优先级表

### P0 — 立刻纳入 selector_v2

| 资源 | 依赖 | 行动 | 预期收益 |
|------|------|------|----------|
| **lb-1224 agent（#3）** | WorldModel 物理引擎 | 将 `plan_moves()` 注册为 selector_v2 的一个选择分支；提取 `target_value()` 作为 scoring 模块；提取 `settle_plan()` 作为 shot validator | 新增 10 种任务类型的完整 agent，4-player 支持，蜂群攻击 |
| **ML validator（#5）** | 需要在新数据上重新校准 | 提取 24 维特征编码器 + ensemble 推理代码；封装为 `src/rl/shot_validator.py`；在 selector_v2 的 scoring pipeline 中加入作为 gate | ML 驱动的 shot 质量过滤，减少无效攻击，提升胜率 ~5pp |

### P1 — 加入 Agent Zoo 打擂

| 资源 | 依赖 | 行动 | 预期收益 |
|------|------|------|----------|
| **v25 agent（#1）** | 无，单文件纯 Python | 复制到 `agents/zoo/v25_inference_agent.py`，添加到 `top5_config.yaml` 打 ELO 排名 | 准确的舰队推断 + N-way 协同攻击 |
| **Tactical Fleet（#6）** | 无，依赖仅 math | 复制到 `agents/zoo/tactical_fleet_agent.py`，添加到联赛 | 太阳碰撞避免 + defense-first 决策 + 轨道感知 |
| **Expert Imitation 管线（#7）** | 需指定 expert agent | 用我们的 `robust_agent` 作为 expert 运行 `run_gen()`，生成训练数据到 `data/imitation/` | 为 BC/RL 提供高质量 observation-action 对 |

### P2 — 只参考思想

| 资源 | 原因 | 参考点 |
|------|------|--------|
| **v22 agent（#2）** | 被 v25 完全取代 | 消融研究：from_planet 推断的增量价值 |
| **lb-1224（#3）的 scoring 乘数** | 整体 agent 太重不适合直接集成 | `target_value()` 的 18+ 乘数设计可作为 selector_v2 scoring 函数参考 |
| **ML validator（#5）的特征设计** | v4 基座不可用 | 24 维特征的构造方式可复用，用我们自己的 agent 重新训练 |

### P3 — 暂时不用

| 资源 | 原因 |
|------|------|
| **Kernel 8（Visualizer）** | 纯可视化，对 agent 开发零价值 |
| **Kernel 4（lb-max-1224）** | 与 Kernel 3 完全重复，删除即可 |

---

## 文件清单

### 原始 Notebook（保留）
```
notebooks/resource_harvest/
├── 01_orbit_wars_v25_improved_inference/
├── 02_orbit_wars_v22_domination/
├── 03_orbit_wars_lb_1224_fork/
├── 04_orbit_star_wars_lb_max_1224/
├── 05_train_submit_v4_ml_validator/
├── 06_tactical_fleet_control/
├── 07_expert_imitation_for_rl/
└── 08_tactical_visualizer/
```

### 提取的 Python 脚本
```
src/from_notebooks/resource_harvest/
├── orbit_wars_v25_inference.py
├── orbit_wars_v22_domination.py
├── 03_orbit_wars_lb_1224_fork.py
├── 04_orbit_star_wars_lb_max_1224.py
├── 05_train_submit_v4_ml_validator.py
├── 06_tactical_fleet_control.py
├── data_generation_expert_imitation.py
└── tactical_visualizer.py
```

### 分析报告
```
docs/
├── resource_harvest_report.md          ← 本文件（综合报告）
├── resource_harvest_1_2.md             ← v25 & v22 详细分析
├── resource_harvest_3_4.md             ← lb-1224 详细分析
├── resource_harvest_5_6.md             ← ML validator & tactical fleet 详细分析
└── resource_harvest_7_8.md             ← imitation & visualizer 详细分析
```

---

## 下一步建议

1. **立即：** 将 lb-1224 agent 的 `WorldModel` 和 `plan_moves()` 提取为 `src/agents/lb1224_agent.py`，调用 `OVERNIGHT_DRY_RUN=1` 验证集成
2. **立即：** 提取 ML validator 的特征编码器和 ensemble 推理代码到 `src/rl/shot_validator.py`
3. **本日：** 将 v25 agent 和 tactical fleet agent 加入 Agent Zoo 配置文件
4. **本日：** 用 imitation 管线生成第一批训练数据

---

*报告由 Claude Code 自动生成，基于 8 个 Kaggle 公开 kernel 的系统性分析。*
