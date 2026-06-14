# Official Replay Episode Schema Report

**Sample size**: 12 episodes
**Unique episode IDs**: 12

## Top-Level Keys

| Key | Present in N samples |
|-----|----------------------|
| `configuration` | 12/12 |
| `description` | 12/12 |
| `id` | 12/12 |
| `info` | 12/12 |
| `module_version` | 12/12 |
| `name` | 12/12 |
| `rewards` | 12/12 |
| `schema_version` | 12/12 |
| `specification` | 12/12 |
| `statuses` | 12/12 |
| `steps` | 12/12 |
| `title` | 12/12 |
| `version` | 12/12 |

## Step Entry Keys (per-player per-step)

| Key | Occurrences |
|-----|-------------|
| `action` | 32 |
| `info` | 32 |
| `observation` | 32 |
| `reward` | 32 |
| `status` | 32 |

## Observation Keys

| Key | Occurrences |
|-----|-------------|
| `angular_velocity` | 32 |
| `comet_planet_ids` | 32 |
| `comets` | 32 |
| `fleets` | 32 |
| `initial_planets` | 32 |
| `next_fleet_id` | 32 |
| `planets` | 32 |
| `player` | 32 |
| `remainingOverageTime` | 32 |
| `step` | 12 |

## Step Count

- Min: 89
- Max: 500
- Mean: 203.8

## Agent Names

- `213tubo`
- `3Comets`
- `AnRyisReal`
- `Audun Ljone Henriksen`
- `Cheong woon Kang`
- `Ezra`
- `Galatea of the Spheres`
- `Ha Quang Minh`
- `Harm Buisman`
- `Hit Imai`
- `Isaiah @ Tufa Labs`
- `Jake Will`
- `SKYisSKYisSKY`
- `Seungjun Lee`
- `Vadasz`
- `Zachary Ruhe`
- `bowwowforeach`
- `flg`
- `kovi`
- `saihyou`
- `zereraz`

## Data Shape

```
episode = {
  "steps": [[player0, player1], ...],  # per-step
  playerN = {
    "action": [...],       # list of moves by this player
    "observation": {...},  # full game state
    "reward": int,
    "status": "ACTIVE"|"DONE",
    "info": {},
  }
  "info": {"EpisodeId": int, "TeamNames": [str, str], "Agents": [...]},
  "rewards": [p0_final, p1_final],
  "statuses": ["DONE", "DONE"],
  "configuration": {...},
}
```
