# Orbit Wars Trace Analysis Report

## 1. Match Summary

- Agent A: random
- Agent B: structured_baseline
- Total Episodes: 5
- Completed: 5
- Errors: 0
- Total Transitions: 11765

## 2. Win Rates

| Agent | Games | Wins | Win Rate |
|-------|-------|------|----------|
| random | 5 | 0 | 0.0 |
| structured_baseline | 5 | 5 | 1.0 |

## 3. Average Game Length

- Average: 164.6 steps
- Min: 110 steps
- Max: 255 steps

## 4. Overall Action Distribution

| Action Class | Count | Percentage |
|--------------|-------|------------|
| expand | 1948 | 16.56% |
| attack | 162 | 1.38% |
| reinforce | 1247 | 10.6% |
| no_op | 8126 | 69.07% |
| invalid | 0 | 0.0% |
| unknown | 282 | 2.4% |

## 5. Per-Agent Action Distribution

### random

| Action Class | Count | Percentage |
|--------------|-------|------------|
| expand | 0 | 0.0% |
| attack | 0 | 0.0% |
| reinforce | 0 | 0.0% |
| no_op | 823 | 100.0% |
| invalid | 0 | 0.0% |
| unknown | 0 | 0.0% |

### structured_baseline

| Action Class | Count | Percentage |
|--------------|-------|------------|
| expand | 1948 | 17.8% |
| attack | 162 | 1.48% |
| reinforce | 1247 | 11.4% |
| no_op | 7303 | 66.74% |
| invalid | 0 | 0.0% |
| unknown | 282 | 2.58% |

## 6. Invalid Action Rate

| Agent | Total Actions | Invalid | Rate |
|-------|---------------|---------|------|
| random | 823 | 0 | 0.0 |
| structured_baseline | 10942 | 282 | 0.0258 |

## 7. Action Distribution by Game Phase

### random

| Phase | expand | attack | reinforce | no_op | invalid | unknown |
|-------|--------|--------|-----------|-------|---------|---------|
| early | 0 | 0 | 0 | 276 | 0 | 0 |
| mid | 0 | 0 | 0 | 275 | 0 | 0 |
| late | 0 | 0 | 0 | 272 | 0 | 0 |

### structured_baseline

| Phase | expand | attack | reinforce | no_op | invalid | unknown |
|-------|--------|--------|-----------|-------|---------|---------|
| early | 411 | 9 | 33 | 156 | 0 | 38 |
| mid | 1075 | 41 | 195 | 1706 | 0 | 112 |
| late | 462 | 112 | 1019 | 5441 | 0 | 132 |

