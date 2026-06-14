# Orbit Wars Game Logic Notes (for JAX port)

Source: kaggle_environments/envs/orbit_wars/orbit_wars.py (812 lines)

## 1. Planet Initialization

- 4-fold rotational symmetry about center (50, 50)
- Each "group" has 4 symmetric copies (Q1, Q2, Q3, Q4)
- Planet format: [id, owner, x, y, radius, ships, production]
- Static planets: orbital_radius + radius >= 50 (ROTATION_RADIUS_LIMIT)
- Rotating planets: orbital_radius + radius < 50
- Home planet assignment: picks one random group, sets player 0 on group[0], player 1 on group[3]
- Home planet ships set to 10 for each player
- Angular velocity: uniform(0.025, 0.05) rad/step

## 2. Ship Production

- Every step, each owned planet (owner != -1): ships += production
- Production is 1-5 per planet (fixed at generation)
- Production happens AFTER fleet launch, BEFORE movement
- Note: production happens even if planet has 0 ships

## 3. Fleet Launch Rules

- Action format: [from_planet_id, angle, ship_count] per move
- Each agent submits list of moves (can be empty)
- Per move:
  - Must own the planet (planet.owner == player_id)
  - Must have enough ships (planet.ships >= ship_count > 0)
  - Ships deducted from planet immediately
  - Fleet created just outside planet: (planet_x + cos(angle)*(radius+0.1), planet_y + sin(angle)*(radius+0.1))
  - Fleet attributes: [id, owner, x, y, angle, from_planet_id, ships]
  - Fleet ID auto-increments per env

## 4. Fleet Movement

- Speed formula: 1.0 + (max_speed - 1.0) * (log(ships) / log(1000))^1.5
- Capped at max_speed (default 6)
- Fleet moves along angle at computed speed
- Swept-pair collision detection (continuous):
  - Fleet segment: [old_pos, new_pos]
  - Planet segment: [old_pos_at_start_of_tick, new_pos_at_end_of_tick]
  - Check: fleet-to-planet swept distance < planet.radius
- Collision priority: planets first (in list order), then board bounds, then sun
- Board bounds: 0 <= x <= 100, 0 <= y <= 100
- Sun: point-to-segment distance from (50,50) to fleet path < 10

### swept_pair_hit algorithm:
- Given fleet moving A→B and planet moving P0→P1
- Both linear over the tick
- Relative position: d0 = A - P0
- Relative velocity: dv = (B-A) - (P1-P0)
- Solve: |d0 + t*dv| = r
- Quadratic: a*t^2 + b*t + c = 0 where a=|dv|^2, b=2*d0·dv, c=|d0|^2-r^2
- Hit if solution t in [0, 1]
- If a ≈ 0 (parallel paths): just check if |d0| <= r

## 5. Combat / Capture Resolution

- All fleets arriving at the SAME planet in the SAME tick fight together
- Sum ships per player across all arriving fleets
- Sort players by total ships (descending)
- Top player vs second:
  - If top > second: survivor_ships = top_ships - second_ships, survivor_owner = top_player
  - If top == second: survivor_ships = 0, survivor_owner = -1 (mutual destruction)
- If only one player: survivor_owner = that player, survivor_ships = their total
- Apply to planet:
  - If survivor_ships <= 0: no effect
  - If planet.owner == survivor_owner: planet.ships += survivor_ships (reinforcement)
  - If planet.owner != survivor_owner:
    - planet.ships -= survivor_ships (planet defends)
    - If planet.ships < 0: planet.owner = survivor_owner, planet.ships = abs(planet.ships) (capture)

## 6. Planet Rotation

- Only planets where orbital_radius + radius < 50 rotate
- Rotation computed from initial position:
  - initial_angle = atan2(initial_y - 50, initial_x - 50)
  - current_angle = initial_angle + angular_velocity * step
  - new_x = 50 + orbital_radius * cos(current_angle)
  - new_y = 50 + orbital_radius * sin(current_angle)
- Non-rotating planets stay at initial position
- Planet position update happens AFTER fleet collision detection

## 7. Simultaneous Arrivals

- combat_lists: dict[planet_id → list[arriving_fleets]]
- All fleets in combat_lists fight simultaneously at that planet
- After combat, all arriving fleets are removed
- If multiple players send fleets, they ALL fight (not pairwise)

## 8. Terminal Condition

- Game ends when:
  a. step >= episodeSteps - 2, OR
  b. Only 0-1 players alive (alive = has planets OR has fleets in transit)
- Scoring at termination:
  - Each player's score = sum(planet.ships) + sum(fleet.ships) for their owned entities
  - Winner: player with max score, if max_score > 0
  - Draw: all scores 0 or multiple players tie for max
- Reward: winner +1, others -1 (both get -1 in draw)

## 9. Action Format

- Each action: list of [from_planet_id, angle, ship_count]
- from_planet_id: int, must match planet ID owned by player
- angle: float, radians, launch direction
- ship_count: int, must be > 0 and <= planet.ships
- Invalid actions are silently ignored (no error)

## 10. Comet Mechanics (SKIP for Phase 3.1)

- Spawn at steps 50, 150, 250, 350, 450
- 4-fold symmetric elliptical paths
- COMET_RADIUS = 1.0, COMET_PRODUCTION = 1
- Comets are planets with owner=-1 that move along paths
- Skip for initial JAX port — test with episodes <= 50 steps
