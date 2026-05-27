# Expert Trace Dataset & Behavior Cloning Starter

## 1. Why Record Expert Traces?

Expert traces are step-by-step recordings of agent decision-making during Orbit Wars matches.
They serve as a foundational data layer for:

- **Imitation Learning / Behavior Cloning (BC)**: Train a policy to mimic expert actions
  from encoded game features, producing a supervised baseline before RL.
- **Reward Diagnostics**: Correlate per-step actions with eventual match outcomes to
  identify which decisions drive wins.
- **Action Distribution Statistics**: Understand what different agents actually do —
  expand vs attack vs reinforce ratios, invalid action rates, phase-dependent behavior.
- **PPO Warm Start**: Initialize a PPO policy network with BC-pretrained weights instead
  of random initialization, reducing early exploration noise and speeding convergence.
- **Expert Style Analysis**: Compare action patterns across different expert agents
  (heuristic, robust, domination, OW-Proto) to characterize playing styles.

BC provides a **supervised lower bound** on performance: if BC can learn a reasonable
policy from traces, PPO should be able to improve upon it. If BC cannot learn anything
useful, the feature representation or action space may need revisiting.

---

## 2. Current Trace Data Schema

### transitions.jsonl

Each line is a JSON object representing one decision (one source planet at one step):

| Field               | Type             | Description                                          |
|----------------------|------------------|------------------------------------------------------|
| `episode`           | int              | Episode index (0-based)                              |
| `step`              | int              | Game step within the episode                         |
| `seed`              | int              | Random seed for this episode                         |
| `player_id`         | int              | 0 or 1, which player made the decision               |
| `agent_name`        | str              | Name of the agent (e.g. "structured_baseline")       |
| `source_id`         | int              | Source planet ID                                     |
| `action_class`      | str              | expand / attack / reinforce / no_op / invalid / unknown |
| `candidate_index`   | int              | Index into candidate list (0 = no-op)                |
| `target_planet_id`  | int or null      | Inferred target planet ID                            |
| `raw_action`        | [int,float,int]  | Raw [source_id, angle, ships]                        |
| `done`              | bool             | Whether episode ended after this step                |
| `summary`           | dict             | Observation summary (planet counts, step, player)    |
| `self_features`     | [float x 11]     | Encoded source planet features                       |
| `candidate_features`| [[float x 14] x N]| Encoded candidate target features (N=candidate_count)|
| `global_features`   | [float x 8]      | Encoded global game features                         |
| `candidate_mask`    | [bool x N]       | Valid candidate mask                                 |
| `candidate_ids`     | [int x N]        | Planet IDs for each candidate index                  |

### episodes.csv

| Column      | Description                                    |
|-------------|------------------------------------------------|
| episode     | Episode index                                  |
| seed        | Random seed                                    |
| agent_a     | Agent A name (player 0)                        |
| agent_b     | Agent B name (player 1)                        |
| steps       | Total steps in episode                         |
| winner      | Which agent won ("draw" for ties)              |
| reward_a    | Final reward for agent_a                       |
| reward_b    | Final reward for agent_b                       |
| elapsed_sec | Wall time for this episode                     |

### summary.json

Per-recording-session summary: total episodes, wins per agent, average steps, error count.

---

## 3. How This Data Is Used for Behavior Cloning

### Training Pipeline

1. **Data Loading** (`src/imitation/dataset.py`):
   - Read `transitions.jsonl`
   - Filter: keep only transitions with valid `candidate_index >= 1` (exclude no-ops
     and out-of-range indices)
   - Each sample: `(self_features, candidate_features, global_features, candidate_mask)` → `candidate_index`

2. **Model Architecture** (`src/imitation/train_bc.py`):
   - Same encoder structure as `src/rl/policy.py` PlanetPolicy but without the value head
   - Three encoders (self, candidate, global) → joint representation → target logits
   - Cross-entropy loss on candidate_index classification

3. **Inference** (`agents/bc_agent.py`):
   - Load checkpoint, encode observation, predict candidate_index per source planet
   - Convert candidate_index → raw action using context's `target_angles` and `ship_counts`
   - Filter invalid actions (index 0 = no-op, out of bounds, masked, zero ships)

### Why This Works

The BC policy predicts **which candidate** the expert would target, given the same
encoded features the expert was working with. Since the features already encode
relative positions, distances, ownership, sun-crossing status, and ship requirements,
the BC model learns the expert's scoring heuristics directly.

---

## 4. Behavior Cloning and PPO Relationship

BC and PPO are complementary:

| Aspect          | BC                                | PPO                                   |
|-----------------|-----------------------------------|---------------------------------------|
| Signal          | Expert actions (supervised)       | Reward (RL)                           |
| Objective       | Mimic expert decisions            | Maximize expected return              |
| Data            | Offline traces                    | Online rollouts                       |
| Stability       | Very stable (cross-entropy)       | Can be unstable (policy gradient)     |
| Ceiling         | Expert performance                | Can theoretically exceed expert       |

### Recommended Usage

1. **BC Warm Start**: Train BC on expert traces, then use BC weights to initialize PPO
   policy network. This gives PPO a reasonable starting point instead of random actions.
2. **BC Baseline**: Evaluate BC only → PPO only → BC+PPO to measure the contribution of
   each component.
3. **Diagnostic**: If BC achieves low validation accuracy (< 30%), the feature
   representation may not capture enough information for decision-making.

---

## 5. Integration with Agent Zoo

Once the Agent Zoo pipeline is stable (another Claude is working on this):

### Generating Expert Data

```bash
# From OW-Proto (highest-scoring agent)
python -m src.traces.record_matches --agent_a ow_proto --agent_b random --episodes 50

# From Robust agent (defensive style)
python -m src.traces.record_matches --agent_a robust --agent_b random --episodes 50

# From Domination agent (aggressive style)
python -m src.traces.record_matches --agent_a domination --agent_b random --episodes 50
```

### Using League-Trained Agents as Teachers

```bash
# Train BC on top-N league agents
python -m src.traces.record_matches --agent_a league_champion --agent_b random --episodes 100
```

### Multi-Teacher Aggregation

Combine traces from multiple expert agents into a single training set:

```bash
cat data/traces/ow_proto_vs_random/transitions.jsonl \
    data/traces/robust_vs_random/transitions.jsonl \
    data/traces/domination_vs_random/transitions.jsonl \
    > data/traces/all_experts.jsonl
```

The dataset module supports `--agent_filter` to train on specific agents only.

### Agent Style Analysis

Use `analyze_traces.py` to compare action distributions across expert styles:
- **OW-Proto**: Expected high expand ratio (economic focus)
- **Robust**: Expected balanced expand/attack (defensive)
- **Domination**: Expected high attack ratio (aggressive)

---

## 6. Ablation Plan

The trace + BC infrastructure enables systematic ablation studies:

### Experiment 1: PPO from Scratch
- Baseline: PPO with random initialization
- Measures: final reward, convergence speed, policy entropy

### Experiment 2: BC Only
- Train BC on expert traces, evaluate directly
- Measures: win rate vs random, vs structured_baseline, vs expert

### Experiment 3: BC + PPO Fine-tune
- Initialize PPO with BC weights, then continue PPO training
- Measures: convergence speedup vs Experiment 1, final reward ceiling

### Experiment 4: PPO with Random Opponent
- Standard PPO setup with random opponent for rollouts
- Measures: curriculum effect, generalization to structured opponents

### Experiment 5: PPO with Expert Opponent Pool
- Replace random opponent with a pool of expert agents during PPO rollouts
- Measures: robustness, ability to beat stronger opponents

### Experiment 6: Multi-Expert BC
- Train separate BC models on traces from different experts
- Compare performance differences and style transfer

### Experiment 7: Data Efficiency
- Vary trace dataset size: 5, 10, 20, 50, 100 episodes
- Measure BC validation accuracy and downstream PPO performance vs data volume

### Expected Outcomes

| Experiment               | Expected Result                                  |
|--------------------------|--------------------------------------------------|
| PPO from scratch         | Slow convergence, high variance early            |
| BC only                  | Moderate performance, no improvement over time   |
| BC + PPO fine-tune       | Fastest convergence, highest final reward        |
| PPO with expert pool     | More robust policy, better generalization        |

---

## 7. Directory Layout

```
data/traces/                         # Recorded trace data
  baseline_vs_random/
    transitions.jsonl
    episodes.csv
    summary.json
  random_vs_baseline/
    ...
  ppo_vs_random/
    ...

results/traces/                      # Analysis output
  baseline_vs_random/
    trace_summary.md
    trace_stats.json
  merged_stats.json

src/traces/                          # Trace recording and analysis
  __init__.py
  record_matches.py
  analyze_traces.py

src/imitation/                       # Behavior Cloning
  __init__.py
  dataset.py
  train_bc.py
  eval_bc.py

agents/bc_agent.py                   # BC agent for env.run()
checkpoints/bc/                      # BC model checkpoints
scripts/
  10_record_expert_traces.sh
  11_analyze_expert_traces.sh
  12_train_bc_smoke.sh
  13_eval_bc_agent.sh
```

---

## 8. Quick Start

```bash
# 1. Record expert traces (5 episodes for smoke test)
bash scripts/10_record_expert_traces.sh 5 42

# 2. Analyze recorded traces
bash scripts/11_analyze_expert_traces.sh

# 3. Train BC policy on traces
bash scripts/12_train_bc_smoke.sh

# 4. Evaluate BC agent
bash scripts/13_eval_bc_agent.sh 5 42
```
