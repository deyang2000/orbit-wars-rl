# Orbit Wars Trace Analysis Report

## 1. Match Summary

- Agent A: random
- Agent B: structured_baseline
- Total Episodes: 5
- Completed: 5
- Errors: 0
- Total Transitions: 18071

## 2. Win Rates

| Agent | Games | Wins | Win Rate |
|-------|-------|------|----------|
| random | 5 | 0 | 0.0 |
| structured_baseline | 5 | 5 | 1.0 |

## 3. Average Game Length

- Average: 203.2 steps
- Min: 151 steps
- Max: 272 steps

## 4. Overall Action Distribution

| Action Class | Count | Percentage |
|--------------|-------|------------|
| expand | 2095 | 11.59% |
| attack | 555 | 3.07% |
| reinforce | 727 | 4.02% |
| no_op | 14492 | 80.19% |
| invalid | 0 | 0.0% |
| unknown | 202 | 1.12% |

## 5. Per-Agent Action Distribution

### random

| Action Class | Count | Percentage |
|--------------|-------|------------|
| expand | 435 | 28.75% |
| attack | 314 | 20.75% |
| reinforce | 0 | 0.0% |
| no_op | 764 | 50.5% |
| invalid | 0 | 0.0% |
| unknown | 0 | 0.0% |

### structured_baseline

| Action Class | Count | Percentage |
|--------------|-------|------------|
| expand | 1660 | 10.03% |
| attack | 241 | 1.46% |
| reinforce | 727 | 4.39% |
| no_op | 13728 | 82.91% |
| invalid | 0 | 0.0% |
| unknown | 202 | 1.22% |

## 6. Invalid Action Rate

| Agent | Total Actions | Invalid | Rate |
|-------|---------------|---------|------|
| random | 1513 | 0 | 0.0 |
| structured_baseline | 16558 | 202 | 0.0122 |

## 7. Action Distribution by Game Phase

### random

| Phase | expand | attack | reinforce | no_op | invalid | unknown |
|-------|--------|--------|-----------|-------|---------|---------|
| early | 231 | 47 | 0 | 280 | 0 | 0 |
| mid | 203 | 247 | 0 | 461 | 0 | 0 |
| late | 1 | 20 | 0 | 23 | 0 | 0 |

### structured_baseline

| Phase | expand | attack | reinforce | no_op | invalid | unknown |
|-------|--------|--------|-----------|-------|---------|---------|
| early | 566 | 37 | 54 | 261 | 0 | 68 |
| mid | 1023 | 187 | 547 | 3836 | 0 | 110 |
| late | 71 | 17 | 126 | 9631 | 0 | 24 |

