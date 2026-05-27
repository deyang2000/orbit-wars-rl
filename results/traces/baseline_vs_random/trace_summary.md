# Orbit Wars Trace Analysis Report

## 1. Match Summary

- Agent A: structured_baseline
- Agent B: random
- Total Episodes: 5
- Completed: 5
- Errors: 0
- Total Transitions: 15244

## 2. Win Rates

| Agent | Games | Wins | Win Rate |
|-------|-------|------|----------|
| random | 5 | 0 | 0.0 |
| structured_baseline | 5 | 5 | 1.0 |

## 3. Average Game Length

- Average: 172.2 steps
- Min: 154 steps
- Max: 183 steps

## 4. Overall Action Distribution

| Action Class | Count | Percentage |
|--------------|-------|------------|
| expand | 2185 | 14.33% |
| attack | 400 | 2.62% |
| reinforce | 400 | 2.62% |
| no_op | 12136 | 79.61% |
| invalid | 0 | 0.0% |
| unknown | 123 | 0.81% |

## 5. Per-Agent Action Distribution

### random

| Action Class | Count | Percentage |
|--------------|-------|------------|
| expand | 288 | 27.45% |
| attack | 187 | 17.83% |
| reinforce | 0 | 0.0% |
| no_op | 574 | 54.72% |
| invalid | 0 | 0.0% |
| unknown | 0 | 0.0% |

### structured_baseline

| Action Class | Count | Percentage |
|--------------|-------|------------|
| expand | 1897 | 13.36% |
| attack | 213 | 1.5% |
| reinforce | 400 | 2.82% |
| no_op | 11562 | 81.45% |
| invalid | 0 | 0.0% |
| unknown | 123 | 0.87% |

## 6. Invalid Action Rate

| Agent | Total Actions | Invalid | Rate |
|-------|---------------|---------|------|
| random | 1049 | 0 | 0.0 |
| structured_baseline | 14195 | 123 | 0.0087 |

## 7. Action Distribution by Game Phase

### random

| Phase | expand | attack | reinforce | no_op | invalid | unknown |
|-------|--------|--------|-----------|-------|---------|---------|
| early | 173 | 32 | 0 | 223 | 0 | 0 |
| mid | 113 | 150 | 0 | 346 | 0 | 0 |
| late | 2 | 5 | 0 | 5 | 0 | 0 |

### structured_baseline

| Phase | expand | attack | reinforce | no_op | invalid | unknown |
|-------|--------|--------|-----------|-------|---------|---------|
| early | 598 | 15 | 28 | 302 | 0 | 44 |
| mid | 987 | 182 | 237 | 3224 | 0 | 65 |
| late | 312 | 16 | 135 | 8036 | 0 | 14 |

