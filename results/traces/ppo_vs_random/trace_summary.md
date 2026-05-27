# Orbit Wars Trace Analysis Report

## 1. Match Summary

- Agent A: ppo
- Agent B: random
- Total Episodes: 5
- Completed: 5
- Errors: 0
- Total Transitions: 14369

## 2. Win Rates

| Agent | Games | Wins | Win Rate |
|-------|-------|------|----------|
| ppo | 5 | 5 | 1.0 |
| random | 5 | 0 | 0.0 |

## 3. Average Game Length

- Average: 190.8 steps
- Min: 80 steps
- Max: 278 steps

## 4. Overall Action Distribution

| Action Class | Count | Percentage |
|--------------|-------|------------|
| expand | 714 | 4.97% |
| attack | 507 | 3.53% |
| reinforce | 2926 | 20.36% |
| no_op | 10222 | 71.14% |
| invalid | 0 | 0.0% |
| unknown | 0 | 0.0% |

## 5. Per-Agent Action Distribution

### ppo

| Action Class | Count | Percentage |
|--------------|-------|------------|
| expand | 424 | 3.12% |
| attack | 417 | 3.07% |
| reinforce | 2926 | 21.54% |
| no_op | 9816 | 72.27% |
| invalid | 0 | 0.0% |
| unknown | 0 | 0.0% |

### random

| Action Class | Count | Percentage |
|--------------|-------|------------|
| expand | 290 | 36.9% |
| attack | 90 | 11.45% |
| reinforce | 0 | 0.0% |
| no_op | 406 | 51.65% |
| invalid | 0 | 0.0% |
| unknown | 0 | 0.0% |

## 6. Invalid Action Rate

| Agent | Total Actions | Invalid | Rate |
|-------|---------------|---------|------|
| ppo | 13583 | 0 | 0.0 |
| random | 786 | 0 | 0.0 |

## 7. Action Distribution by Game Phase

### ppo

| Phase | expand | attack | reinforce | no_op | invalid | unknown |
|-------|--------|--------|-----------|-------|---------|---------|
| early | 36 | 51 | 17 | 749 | 0 | 0 |
| mid | 157 | 314 | 341 | 3223 | 0 | 0 |
| late | 231 | 52 | 2568 | 5844 | 0 | 0 |

### random

| Phase | expand | attack | reinforce | no_op | invalid | unknown |
|-------|--------|--------|-----------|-------|---------|---------|
| early | 178 | 16 | 0 | 227 | 0 | 0 |
| mid | 104 | 63 | 0 | 160 | 0 | 0 |
| late | 8 | 11 | 0 | 19 | 0 | 0 |

