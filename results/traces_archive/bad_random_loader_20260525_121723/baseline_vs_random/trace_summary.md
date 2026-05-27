# Orbit Wars Trace Analysis Report

## 1. Match Summary

- Agent A: structured_baseline
- Agent B: random
- Total Episodes: 5
- Completed: 5
- Errors: 0
- Total Transitions: 10889

## 2. Win Rates

| Agent | Games | Wins | Win Rate |
|-------|-------|------|----------|
| random | 5 | 0 | 0.0 |
| structured_baseline | 5 | 5 | 1.0 |

## 3. Average Game Length

- Average: 146.6 steps
- Min: 104 steps
- Max: 242 steps

## 4. Overall Action Distribution

| Action Class | Count | Percentage |
|--------------|-------|------------|
| expand | 2038 | 18.72% |
| attack | 165 | 1.52% |
| reinforce | 1081 | 9.93% |
| no_op | 7471 | 68.61% |
| invalid | 0 | 0.0% |
| unknown | 134 | 1.23% |

## 5. Per-Agent Action Distribution

### random

| Action Class | Count | Percentage |
|--------------|-------|------------|
| expand | 0 | 0.0% |
| attack | 0 | 0.0% |
| reinforce | 0 | 0.0% |
| no_op | 733 | 100.0% |
| invalid | 0 | 0.0% |
| unknown | 0 | 0.0% |

### structured_baseline

| Action Class | Count | Percentage |
|--------------|-------|------------|
| expand | 2038 | 20.07% |
| attack | 165 | 1.62% |
| reinforce | 1081 | 10.64% |
| no_op | 6738 | 66.35% |
| invalid | 0 | 0.0% |
| unknown | 134 | 1.32% |

## 6. Invalid Action Rate

| Agent | Total Actions | Invalid | Rate |
|-------|---------------|---------|------|
| random | 733 | 0 | 0.0 |
| structured_baseline | 10156 | 134 | 0.0132 |

## 7. Action Distribution by Game Phase

### random

| Phase | expand | attack | reinforce | no_op | invalid | unknown |
|-------|--------|--------|-----------|-------|---------|---------|
| early | 0 | 0 | 0 | 246 | 0 | 0 |
| mid | 0 | 0 | 0 | 245 | 0 | 0 |
| late | 0 | 0 | 0 | 242 | 0 | 0 |

### structured_baseline

| Phase | expand | attack | reinforce | no_op | invalid | unknown |
|-------|--------|--------|-----------|-------|---------|---------|
| early | 363 | 8 | 14 | 254 | 0 | 17 |
| mid | 1112 | 42 | 185 | 1434 | 0 | 62 |
| late | 563 | 115 | 882 | 5050 | 0 | 55 |

