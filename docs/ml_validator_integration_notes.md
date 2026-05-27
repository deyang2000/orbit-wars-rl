# ML Validator Integration Notes

Analysis of kernel 5: `konbu17/train-submit-v4-ml-validator-topk2-tutorial`

---

## 1. Input Features (24-dim)

The ML validator uses a 24-dimensional feature vector extracted from both the proposing source planet and the target planet:

| Dim | Feature | Description |
|-----|---------|-------------|
| 0 | src_ships | Ships on source planet |
| 1 | src_production | Production rate of source |
| 2 | src_x | Source planet X coordinate |
| 3 | src_y | Source planet Y coordinate |
| 4 | tgt_ships | Ships on target planet |
| 5 | tgt_production | Production rate of target |
| 6 | tgt_x | Target planet X coordinate |
| 7 | tgt_y | Target planet Y coordinate |
| 8 | tgt_owner | Target owner (-1=neutral, 0=us, 1+=enemy) |
| 9 | distance | Euclidean distance source→target |
| 10 | travel_time | Estimated turns to reach target |
| 11 | ships_sent | Number of ships in proposed attack |
| 12 | planet_count | Total planets on board |
| 13 | neutral_count | Number of neutral planets remaining |
| 14 | my_planet_count | Number of planets we own |
| 15 | enemy_planet_count | Number of enemy planets |
| 16 | my_total_ships | Sum of ships across all our planets |
| 17 | enemy_total_ships | Sum of ships across all enemy planets |
| 18 | my_total_production | Sum of production across our planets |
| 19 | enemy_total_production | Sum of production across enemy planets |
| 20 | step | Current game step |
| 21 | turns_left | Estimated remaining turns (500 - step) |
| 22 | src_threat | Incoming enemy ships to source (estimated) |
| 23 | tgt_incoming | Our ships already en-route to target |

---

## 2. Label Definition

The label is a binary classification target:
- **Positive (1):** The proposed attack successfully captured its target planet (ownership changed to attacker at any point after the fleet arrives)
- **Negative (0):** The attack failed (fleet was destroyed, arrived after someone else captured, or target had more ships than expected)

Labels are collected from self-play games of the v4 rule-based agent. Only shots that the v4 agent actually proposed are labeled — this means the training distribution is biased toward "reasonable" shots, and the validator may not generalize to obvious bad moves from other agents.

---

## 3. Ensemble Architecture

Three identical MLPs trained with different random seeds, using a simple majority-vote ensemble:

```
Input (24) → Linear(24→64) → ReLU → Linear(64→32) → ReLU → Linear(32→1) → Sigmoid
```

Each model has ~3,700 parameters (24×64 + 64 + 64×32 + 32 + 32×1 + 1 = 3,777).

**Ensemble decision rule:**
1. Each of 3 models independently predicts probability
2. Average probability across 3 models
3. If avg_prob < 0.30 → REJECT (don't send this attack)
4. If avg_prob >= 0.30 → ACCEPT (proceed to topk1 selection)

The ensemble improves robustness over a single model: local eval shows +5 pp overall and +31 pp on the obn_v4 opponent cluster.

**Why ensemble helps:** The validator sees only ~6.7 proposed moves per turn. Each model has high variance on rare shot types. Averaging 3 reduces variance enough that the 0.30 threshold is stable.

---

## 4. Dependencies

The notebook training code requires:
- PyTorch (for training the MLPs)
- NumPy (for feature computation and inference)
- scikit-learn (for train/test split)

The **inference-only** code uses:
- NumPy only (matmul + ReLU + sigmoid)
- No PyTorch, no sklearn
- Weights stored as `.npz` files (NumPy compressed arrays)

This means inference **can be done in a Kaggle submission** by shipping the `.npz` file and ~60 lines of NumPy.

The original notebook does NOT ship the `.npz` weights file — it generates them during training. For our use, we would need to:
1. Retrain the validator with our own agents' shot data
2. Export `.npz` weights
3. Bundle the inference code + `.npz` into the submission

---

## 5. Can It Be a Single Kaggle File?

**Yes, with effort.**

The inference code is small (~60 lines NumPy). The trained weights are ~50KB as `.npz`. The v4 base agent (~800 lines) is the bulk.

Strategy for single-file:
1. Embed the `.npz` weights as base64-encoded bytes in the Python file
2. Decode and load at runtime: `np.load(io.BytesIO(base64.b64decode(EMBEDDED_WEIGHTS)))`
3. Inline the ~60-line inference function
4. Call it as a gate in any agent's `agent()` function

---

## 6. Rule-Based Validator v0 (Before ML)

Before implementing the ML validator, a rule-based v0 is lower risk and faster to deploy. See `src/selector/shot_validator.py`.

Rules to implement:
1. **Source ownership:** Is the source planet ours?
2. **Target existence:** Does the target planet exist?
3. **Ship count sanity:** Is ships > 0 and <= available ships?
4. **Post-launch defense:** After sending, does source have enough ships to survive 1 turn? (reserve >= production * 1.5)
5. **Target value check:** Is the target worth the investment? (ROI > 0 threshold)
6. **Sun collision:** Does the trajectory intersect the sun? (basic ray-circle check)
7. **Source threat:** Is the source planet under immediate enemy threat?

These rules provide a baseline before training any ML model. The ML validator would then be added as a "second opinion" on top of these rules.

---

## 7. Features to Add to selector_v2

From the ML validator's feature design, the following features are directly reusable in selector_v2 scoring:

| Feature | Use in selector_v2 |
|---------|-------------------|
| travel_time | Weight scoring by how quickly ships arrive |
| src_threat | Deprioritize sources under enemy pressure |
| tgt_incoming | Avoid double-sending to already-covered targets |
| my_total_production vs enemy_total_production | Production ratio for phase selection (aggressive/defensive) |
| neutral_count / planet_count | Early/mid/late game phase detection |
| ships_sent vs tgt_ships | Overkill ratio for ship budget allocation |

These can be computed from `obs` alone without any ML model, and added to the selector's expert scoring logic immediately.

---

## Recommendation

**Phase 1 (current):** Implement rule-based `shot_validator_v0` in `src/selector/shot_validator.py`

**Phase 2 (if v0 helps):** Collect shot outcome data from our agents (robust, heuristic, lb1224, v25) running in the league

**Phase 3:** Train a single MLP (not ensemble — single model is easier to ship) on our own shot data

**Phase 4:** If single MLP beats v0 by >3pp, upgrade to ensemble
