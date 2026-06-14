"""G3.1 Override — conservative interventions when primary expert no-ops.

Three override types, each checked only when the primary expert returns empty.
All overrides are logged with: type, from_expert, to_expert, reason.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


@dataclass
class OverrideRecord:
    override_type: str         # "emergency_defense" | "clear_expansion" | "finish_attack"
    from_expert: str           # the primary expert that no-oped
    to_expert: str             # the override expert we queried
    step: int = 0
    phase: str = "mid"
    reason: str = ""
    action_count: int = 0      # how many actions the override produced
    triggered: bool = False    # whether the condition actually fired


class OverrideEngine:
    """Checks override conditions and queries override experts when triggered."""

    def __init__(self, config: dict | None = None) -> None:
        cfg = config or {}
        oc = cfg.get("override", {})

        # emergency_defense
        ed = oc.get("emergency_defense", {})
        self._ed_enabled = ed.get("enabled", True)
        self._ed_threat_ratio = ed.get("threat_ratio", 0.7)
        self._ed_expert = ed.get("override_expert", "launch_safety")

        # clear_expansion
        ce = oc.get("clear_expansion", {})
        self._ce_enabled = ce.get("enabled", True)
        self._ce_max_dist = ce.get("max_neutral_distance", 40.0)
        self._ce_min_ships = ce.get("min_my_ships", 20)
        self._ce_experts = ce.get("override_experts", ["marco_dg_v3", "heuristic"])

        # finish_attack
        fa = oc.get("finish_attack", {})
        self._fa_enabled = fa.get("enabled", True)
        self._fa_max_enemy_ships = fa.get("max_enemy_ships", 30)
        self._fa_min_my_ships = fa.get("min_my_ships", 50)
        self._fa_max_dist = fa.get("max_distance", 60.0)
        self._fa_experts = fa.get("override_experts", ["marco_dg_v3", "lb1224"])

        self._records: list[OverrideRecord] = []

    def reset(self) -> None:
        self._records = []

    # ------- main entry point -------

    def check_and_override(
        self,
        primary_expert: str,
        phase: str,
        step: int,
        obs: Any,
        positions: dict[int, tuple[float, float]],
        owners: dict[int, int],
        ships_map: dict[int, int],
        expert_pool: Any,  # ExpertPool — avoid circular import
    ) -> tuple[list[list], bool]:
        """Check all override conditions. Return (actions, did_override).

        If an override fires, queries the override expert and returns its actions.
        Otherwise returns ([], False).
        """
        # 1. Emergency defense
        if self._ed_enabled:
            result = self._check_emergency_defense(primary_expert, phase, step,
                                                    obs, positions, owners, ships_map,
                                                    expert_pool)
            if result:
                return result, True

        # 2. Clear expansion (early phase only)
        if self._ce_enabled and phase == "early":
            result = self._check_clear_expansion(primary_expert, phase, step,
                                                  obs, positions, owners, ships_map,
                                                  expert_pool)
            if result:
                return result, True

        # 3. Finish attack (late phase only)
        if self._fa_enabled and phase == "late":
            result = self._check_finish_attack(primary_expert, phase, step,
                                                obs, positions, owners, ships_map,
                                                expert_pool)
            if result:
                return result, True

        return [], False

    # ------- individual checks -------

    def _check_emergency_defense(self, primary_expert: str, phase: str, step: int,
                                  obs, positions, owners, ships_map,
                                  expert_pool) -> list[list]:
        player_id = _get_player_id(obs)
        incoming = _get_incoming_threats(obs)
        threatened = []
        for pid, inc_ships in incoming.items():
            if owners.get(pid) != player_id:
                continue
            local = ships_map.get(pid, 0)
            if inc_ships > local * self._ed_threat_ratio:
                threatened.append((pid, inc_ships, local))

        if not threatened:
            return []

        # Skip if the override expert is the same as the primary (already returned empty)
        if self._ed_expert == primary_expert:
            return []
        # Query the override expert
        expert_results = expert_pool.query_subset([self._ed_expert], obs)
        actions = expert_results.get(self._ed_expert, [])

        threat_str = ", ".join(
            f"p{p}: inc={inc}>{loc}" for p, inc, loc in threatened[:2]
        )
        self._records.append(OverrideRecord(
            override_type="emergency_defense",
            from_expert=primary_expert,
            to_expert=self._ed_expert,
            step=step,
            phase=phase,
            reason=f"threatened planets: {threat_str}",
            action_count=len(actions) if actions else 0,
            triggered=True,
        ))
        return self._normalize(actions)

    def _check_clear_expansion(self, primary_expert: str, phase: str, step: int,
                                obs, positions, owners, ships_map,
                                expert_pool) -> list[list]:
        player_id = _get_player_id(obs)

        # Find my planets with enough ships
        candidates: list[tuple[int, int, float]] = []  # (my_pid, neutral_pid, dist)
        for nid, owner in owners.items():
            if owner != -1:  # not neutral
                continue
            npos = positions.get(nid)
            if npos is None:
                continue
            for mid in [p for p, o in owners.items() if o == player_id]:
                mpos = positions.get(mid)
                if mpos is None or ships_map.get(mid, 0) < self._ce_min_ships:
                    continue
                d = math.hypot(mpos[0] - npos[0], mpos[1] - npos[1])
                if d < self._ce_max_dist:
                    candidates.append((mid, nid, d))

        if not candidates:
            return []

        # Closest target first
        candidates.sort(key=lambda x: x[2])

        # Query each override expert in order; skip primary (already returned empty)
        for expert_name in self._ce_experts:
            if expert_name == primary_expert:
                continue
            expert_results = expert_pool.query_subset([expert_name], obs)
            actions = expert_results.get(expert_name, [])
            if actions:
                best = candidates[0]
                self._records.append(OverrideRecord(
                    override_type="clear_expansion",
                    from_expert=primary_expert,
                    to_expert=expert_name,
                    step=step,
                    phase=phase,
                    reason=(f"neutral p{best[1]} dist={best[2]:.0f} "
                            f"from my p{best[0]} (ships={ships_map.get(best[0], 0)})"),
                    action_count=len(actions),
                    triggered=True,
                ))
                return self._normalize(actions)

        return []

    def _check_finish_attack(self, primary_expert: str, phase: str, step: int,
                              obs, positions, owners, ships_map,
                              expert_pool) -> list[list]:
        player_id = _get_player_id(obs)

        # Find weak enemy planets within range of my strong planets
        targets: list[tuple[int, int, float]] = []  # (my_pid, enemy_pid, dist)
        for eid, owner in owners.items():
            if owner == player_id or owner == -1:
                continue
            e_ships = ships_map.get(eid, 0)
            if e_ships > self._fa_max_enemy_ships:
                continue
            epos = positions.get(eid)
            if epos is None:
                continue
            for mid in [p for p, o in owners.items() if o == player_id]:
                m_ships = ships_map.get(mid, 0)
                if m_ships < self._fa_min_my_ships:
                    continue
                mpos = positions.get(mid)
                if mpos is None:
                    continue
                d = math.hypot(mpos[0] - epos[0], mpos[1] - epos[1])
                if d < self._fa_max_dist:
                    targets.append((mid, eid, d))

        if not targets:
            return []

        targets.sort(key=lambda x: (owners.get(x[1], 0), x[2]))

        for expert_name in self._fa_experts:
            if expert_name == primary_expert:
                continue
            expert_results = expert_pool.query_subset([expert_name], obs)
            actions = expert_results.get(expert_name, [])
            if actions:
                best = targets[0]
                self._records.append(OverrideRecord(
                    override_type="finish_attack",
                    from_expert=primary_expert,
                    to_expert=expert_name,
                    step=step,
                    phase=phase,
                    reason=(f"weak enemy p{best[1]} ships={ships_map.get(best[1], 0)} "
                            f"from my p{best[0]} ships={ships_map.get(best[0], 0)} "
                            f"dist={best[2]:.0f}"),
                    action_count=len(actions),
                    triggered=True,
                ))
                return self._normalize(actions)

        return []

    # ------- helpers -------

    def _normalize(self, raw: list) -> list[list]:
        """Convert expert output to [src, angle, ships] form."""
        out = []
        for move in raw:
            if isinstance(move, (list, tuple)) and len(move) >= 3:
                out.append([int(move[0]), float(move[1]), int(move[2])])
        return out

    # ------- telemetry -------

    def get_records(self) -> list[OverrideRecord]:
        return self._records

    def get_summary(self) -> dict:
        records = self._records
        type_dist: dict[str, int] = {}
        from_dist: dict[str, int] = {}
        to_dist: dict[str, int] = {}
        total_actions = 0

        for r in records:
            type_dist[r.override_type] = type_dist.get(r.override_type, 0) + 1
            from_dist[r.from_expert] = from_dist.get(r.from_expert, 0) + 1
            to_dist[r.to_expert] = to_dist.get(r.to_expert, 0) + 1
            total_actions += r.action_count

        return {
            "total_overrides": len(records),
            "by_type": type_dist,
            "from_expert": from_dist,
            "to_expert": to_dist,
            "total_override_actions": total_actions,
        }


def _get_player_id(obs) -> int:
    if isinstance(obs, dict):
        return int(obs.get("player", 0))
    return int(getattr(obs, "player", 0))


def _get_incoming_threats(obs) -> dict[int, int]:
    """Return {planet_id: total_incoming_enemy_ships}."""
    if isinstance(obs, dict):
        player_id = int(obs.get("player", 0))
        fleets = obs.get("expeditions", obs.get("fleets", []))
    else:
        player_id = int(getattr(obs, "player", 0))
        fleets = getattr(obs, "expeditions", getattr(obs, "fleets", []))

    threats: dict[int, int] = {}
    for fleet in fleets:
        if isinstance(fleet, (list, tuple)):
            fowner = int(fleet[0]) if len(fleet) > 0 else -1
            fships = int(fleet[3]) if len(fleet) > 3 else 0
            ftarget = int(fleet[2]) if len(fleet) > 2 else -1
        else:
            fowner = int(getattr(fleet, "owner", -1))
            fships = int(getattr(fleet, "ships", 0))
            ftarget = int(getattr(fleet, "target", -1))

        if fowner != player_id and fowner >= 0 and ftarget >= 0:
            threats[ftarget] = threats.get(ftarget, 0) + fships

    return threats
