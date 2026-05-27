# Orbit Wars Trace Analysis Report

## 1. Match Summary

- Agent A: ppo
- Agent B: random
- Total Episodes: 5
- Completed: 5
- Errors: 0
- Total Transitions: 20908

## 2. Win Rates

| Agent | Games | Wins | Win Rate |
|-------|-------|------|----------|
| ppo | 5 | 5 | 1.0 |
| random | 5 | 0 | 0.0 |

## 3. Average Game Length

- Average: 252.0 steps
- Min: 129 steps
- Max: 474 steps

## 4. Overall Action Distribution

| Action Class | Count | Percentage |
|--------------|-------|------------|
| expand | 743 | 3.55% |
| attack | 418 | 2.0% |
| reinforce | 4630 | 22.14% |
| no_op | 15117 | 72.3% |
| invalid | 0 | 0.0% |
| unknown | 0 | 0.0% |

## 5. Per-Agent Action Distribution

### ppo

| Action Class | Count | Percentage |
|--------------|-------|------------|
| expand | 743 | 3.78% |
| attack | 418 | 2.13% |
| reinforce | 4630 | 23.56% |
| no_op | 13857 | 70.53% |
| invalid | 0 | 0.0% |
| unknown | 0 | 0.0% |

### random

| Action Class | Count | Percentage |
|--------------|-------|------------|
| expand | 0 | 0.0% |
| attack | 0 | 0.0% |
| reinforce | 0 | 0.0% |
| no_op | 1260 | 100.0% |
| invalid | 0 | 0.0% |
| unknown | 0 | 0.0% |

## 6. Invalid Action Rate

| Agent | Total Actions | Invalid | Rate |
|-------|---------------|---------|------|
| ppo | 19648 | 0 | 0.0 |
| random | 1260 | 0 | 0.0 |

## 7. Action Distribution by Game Phase

### ppo

| Phase | expand | attack | reinforce | no_op | invalid | unknown |
|-------|--------|--------|-----------|-------|---------|---------|
| early | 67 | 3 | 95 | 1370 | 0 | 0 |
| mid | 180 | 21 | 1667 | 4742 | 0 | 0 |
| late | 496 | 394 | 2868 | 7745 | 0 | 0 |

### random

| Phase | expand | attack | reinforce | no_op | invalid | unknown |
|-------|--------|--------|-----------|-------|---------|---------|
| early | 0 | 0 | 0 | 421 | 0 | 0 |
| mid | 0 | 0 | 0 | 420 | 0 | 0 |
| late | 0 | 0 | 0 | 419 | 0 | 0 |

