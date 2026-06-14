# G3.7 Label Audit Report

**Source**: `gate_featurefix_v4_merged.parquet`  

**Rows**: 114881  


## 1. `override_label` Semantics

- `override_label == 0`: 46833 rows (40.8%)
- `override_label == 1`: 68048 rows (59.2%)

### 1a. override_label vs expert action classes

**launch_safety_class**:
```
launch_safety_class  launch   noop     All
override_label                            
0                     29854  16979   46833
1                     39613  28435   68048
All                   69467  45414  114881
```

**marco_dg_v3_class**:
```
marco_dg_v3_class  launch   noop     All
override_label                          
0                   35853  10980   46833
1                   42359  25689   68048
All                 78212  36669  114881
```

**official_class**:
```
official_class  launch   noop     All
override_label                       
0                31617  15216   46833
1                23270  44778   68048
All              54887  59994  114881
```

**g35_class**:
```
g35_class       unavailable     All
override_label                     
0                     46833   46833
1                     68048   68048
All                  114881  114881
```

## 2. `no_op_label` Distribution

- `1`: 59994 (52.2%)
- `0`: 54887 (47.8%)

### 2a. noop_label vs override_label

```
override_label      0      1     All
noop_label                          
0               31617  23270   54887
1               15216  44778   59994
All             46833  68048  114881
```

## 3. Replay / Expert Noop Cross-Distribution

| replay_noop | launch_noop | marco_noop | override_label | count | pct |
|------------|------------|-----------|---------------|-------|-----|
| 0 | 0 | 0 | 0 | 18210 | 15.9% |
| 1 | 0 | 0 | 1 | 17733 | 15.4% |
| 0 | 0 | 0 | 1 | 16103 | 14.0% |
| 1 | 1 | 1 | 1 | 15275 | 13.3% |
| 0 | 1 | 0 | 0 | 9327 | 8.1% |
| 1 | 0 | 0 | 0 | 7379 | 6.4% |
| 1 | 1 | 0 | 1 | 7114 | 6.2% |
| 1 | 0 | 1 | 1 | 4656 | 4.1% |
| 0 | 1 | 1 | 1 | 4637 | 4.0% |
| 1 | 1 | 1 | 0 | 4485 | 3.9% |
| 1 | 0 | 1 | 0 | 2415 | 2.1% |
| 0 | 1 | 1 | 0 | 2230 | 1.9% |
| 0 | 0 | 1 | 0 | 1850 | 1.6% |
| 0 | 1 | 0 | 1 | 1409 | 1.2% |
| 0 | 0 | 1 | 1 | 1121 | 1.0% |
| 1 | 1 | 0 | 0 | 937 | 0.8% |

### 3a. Contradictions: replay_noop=1 but override_label=1

**44778 rows** — these should arguably be `respect_noop`, not override.

### 3b. Non-noop replay actions (n=54887)

| best_expert | count | pct |
|------------|-------|-----|
| marco_dg_v3 | 28809 | 52.5% |
| launch_safety | 26078 | 47.5% |

## 4. `best_expert` Reliability

- `launch_safety`: 78981 (68.8%)
- `marco_dg_v3`: 35900 (31.2%)

## 5. Proposed Tri-Class Labeling

| Label | Class | Count | Pct |
|-------|-------|-------|-----|
| 0 | respect_noop | 59994 | 52.2% |
| 1 | keep_launch | 26078 | 22.7% |
| 2 | use_marco | 28809 | 25.1% |
| -1 | unknown | 0 | 0.0% |

### ✓ Unknown rate 0.0% — within acceptable range

### 5a. Sanity: g37_label vs override_label

```
override_label      0      1     All
g37_label                           
keep_launch      7307  18771   26078
respect_noop    15216  44778   59994
use_marco       24310   4499   28809
All             46833  68048  114881
```

### 5b. Player ID Distribution (data quality check)

| player_id | count | pct |
|----------|-------|-----|
| 0 | 114381 | 99.6% |
| 1 | 500 | 0.4% |

### 5c. Step Distribution (data quality check)

| player_id | min_step | max_step | mean_step | median_step |
|----------|---------|---------|----------|------------|
| 0 | 0 | 499 | 146 | 114 |
| 1 | 0 | 0 | 0 | 0 |

### 5d. Player1 Step=0 Bug Check

- Player1 total rows: 500
- Player1 step=0 rows: 500 (100.0%)
- ⚠️ WARNING: player1 step=0 above 5% — may indicate buggy data


Label distribution saved to: `/mnt/afs/orbit_wars/results/g37_label_audit/label_distribution.csv`

## 6. Audit Decision

**PASSED**: Label distribution acceptable. Proceed to augmentation.
