"""Planner-level candidate subplans for Phase 58F.

This module intentionally stays lightweight and dependency-free. It generates
interpretable subplans from a raw Kaggle-style state row; a later neural ranker
can score these subplans instead of raw (source, target, fraction) tuples.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import itertools
import math
from typing import Iterable


INTENTS = (
    "capture_neutral",
    "attack_enemy",
    "defend_owned",
    "reinforce_owned",
    "snipe_incoming",
    "multi_source_sync",
    "noop",
    "unknown",
)


@dataclass(frozen=True)
class CandidateSubplan:
    intent: str
    source_ids: tuple[int, ...]
    target_id: int | None
    amount_rule: str
    amount_ratio: float
    estimated_arrival: float
    expanded_actions: tuple[tuple[int, float, int], ...]
    value_features: tuple[float, ...]
    risk_features: tuple[float, ...]

    def to_dict(self) -> dict:
        return asdict(self)


def fleet_speed(ships: float) -> float:
    if ships <= 1:
        return 1.0
    return 1.0 + 5.0 * (math.log(max(float(ships), 1.0)) / math.log(1000.0)) ** 1.5


def angle_between(src: list, tgt: list) -> float:
    return math.atan2(float(tgt[3]) - float(src[3]), float(tgt[2]) - float(src[2]))


def travel_eta(src: list, tgt: list, ships: float) -> float:
    dist = math.hypot(float(tgt[2]) - float(src[2]), float(tgt[3]) - float(src[3]))
    dist = max(0.0, dist - float(src[4]) - float(tgt[4]))
    return max(1.0, dist / max(fleet_speed(ships), 1e-6))


def planet_by_id(planets: Iterable[list]) -> dict[int, list]:
    return {int(p[0]): list(p) for p in planets}


def owned_planets(planets: list[list], player: int) -> list[list]:
    return [p for p in planets if int(p[1]) == player and float(p[5]) >= 1.0]


def incoming_to_targets(fleets: list[list], planets: list[list], player: int) -> dict[int, list[list]]:
    """Approximate incoming fleets by nearest planet along the current ray."""
    result: dict[int, list[list]] = {}
    for f in fleets or []:
        if len(f) < 7 or int(f[1]) == player:
            continue
        fx, fy, ang = float(f[2]), float(f[3]), float(f[4])
        dx, dy = math.cos(ang), math.sin(ang)
        best_pid, best_score = None, 1e9
        for p in planets:
            if int(p[1]) != player:
                continue
            px, py = float(p[2]), float(p[3])
            along = (px - fx) * dx + (py - fy) * dy
            if along <= 0:
                continue
            perp = abs((px - fx) * dy - (py - fy) * dx)
            score = perp + along * 0.01
            if score < best_score:
                best_pid, best_score = int(p[0]), score
        if best_pid is not None and best_score < 8.0:
            result.setdefault(best_pid, []).append(list(f))
    return result


def empire_stats(planets: list[list], player: int) -> tuple[float, float, float, float]:
    my_ships = enemy_ships = my_prod = enemy_prod = 0.0
    for p in planets:
        owner = int(p[1])
        ships, prod = float(p[5]), float(p[6])
        if owner == player:
            my_ships += ships
            my_prod += prod
        elif owner >= 0:
            enemy_ships += ships
            enemy_prod += prod
    return my_ships, enemy_ships, my_prod, enemy_prod


def subplan_features(planets: list[list], fleets: list[list], player: int,
                     source_ids: tuple[int, ...], target_id: int | None,
                     amount_ratio: float, arrival: float,
                     incoming: dict[int, list[list]] | None = None,
                     step: int = 0, episode_steps: int = 500) -> tuple[tuple[float, ...], tuple[float, ...]]:
    by_id = planet_by_id(planets)
    target = by_id.get(target_id) if target_id is not None else None
    my_s, en_s, my_p, en_p = empire_stats(planets, player)
    sources = [by_id[s] for s in source_ids if s in by_id]
    source_ship_values = [float(s[5]) for s in sources]
    source_ships = sum(source_ship_values)
    target_ships = float(target[5]) if target is not None else 0.0
    target_prod = float(target[6]) if target is not None else 0.0
    target_owner = int(target[1]) if target is not None else -99
    my_count = sum(1 for p in planets if int(p[1]) == player)
    enemy_count = sum(1 for p in planets if int(p[1]) >= 0 and int(p[1]) != player)
    neutral_count = sum(1 for p in planets if int(p[1]) < 0)
    step_frac = float(step) / max(1.0, float(episode_steps))
    if sources and target is not None:
        dists = [
            math.hypot(float(s[2]) - float(target[2]), float(s[3]) - float(target[3]))
            for s in sources
        ]
        etas = [travel_eta(s, target, max(1.0, float(s[5]) * amount_ratio)) for s in sources]
        prods = [float(s[6]) for s in sources]
        sx = sum(float(s[2]) for s in sources) / len(sources)
        sy = sum(float(s[3]) for s in sources) / len(sources)
        xs = [float(s[2]) for s in sources]
        ys = [float(s[3]) for s in sources]
        centroid_angle = math.atan2(float(target[3]) - sy, float(target[2]) - sx)
    else:
        dists, etas, prods = [0.0], [0.0], [0.0]
        sx = sy = 0.0
        xs = ys = [0.0]
        centroid_angle = 0.0
    launched = source_ships * amount_ratio
    remaining = max(0.0, source_ships - launched)
    value = (
        target_prod / 10.0,
        target_ships / 100.0,
        source_ships / 100.0,
        len(source_ids) / 8.0,
        arrival / 100.0,
        amount_ratio,
        my_p / max(1.0, en_p),
        my_s / max(1.0, en_s),
        float(target_owner < 0),
        float(target_owner >= 0 and target_owner != player),
        float(target_owner == player),
        min(source_ship_values or [0.0]) / 100.0,
        max(source_ship_values or [0.0]) / 100.0,
        (source_ships / max(1, len(source_ids))) / 100.0,
        min(dists) / 100.0,
        max(dists) / 100.0,
        (sum(dists) / max(1, len(dists))) / 100.0,
        min(etas) / 100.0,
        max(etas) / 100.0,
        (sum(etas) / max(1, len(etas))) / 100.0,
        min(prods) / 10.0,
        max(prods) / 10.0,
        (sum(prods) / max(1, len(prods))) / 10.0,
        launched / max(1.0, target_ships + 1.0),
        remaining / max(1.0, source_ships),
        math.sin(centroid_angle),
        math.cos(centroid_angle),
        (float(target[2]) / 100.0) if target is not None else 0.0,
        (float(target[3]) / 100.0) if target is not None else 0.0,
        (float(target[4]) / 10.0) if target is not None else 0.0,
        sx / 100.0,
        sy / 100.0,
        min(xs) / 100.0,
        max(xs) / 100.0,
        min(ys) / 100.0,
        max(ys) / 100.0,
        ((float(target[2]) - sx) / 100.0) if target is not None else 0.0,
        ((float(target[3]) - sy) / 100.0) if target is not None else 0.0,
        step_frac,
        1.0 - step_frac,
        my_count / max(1, len(planets)),
        enemy_count / max(1, len(planets)),
        neutral_count / max(1, len(planets)),
        len(fleets or []) / 100.0,
    )
    if incoming is None:
        incoming = incoming_to_targets(fleets, planets, player)
    incoming_ships = sum(float(f[6]) for fs in incoming.values() for f in fs)
    target_incoming = sum(float(f[6]) for f in incoming.get(target_id or -1, []))
    risk = (
        target_incoming / 100.0,
        incoming_ships / 300.0,
        (source_ships * amount_ratio) / max(1.0, source_ships),
        max(0.0, target_ships - source_ships * amount_ratio) / 100.0,
    )
    return value, risk


def _make_plan(intent: str, planets: list[list], fleets: list[list], player: int,
               sources: list[list], target: list | None, ratio: float,
               amount_rule: str, incoming: dict[int, list[list]] | None = None,
               step: int = 0, episode_steps: int = 500) -> CandidateSubplan:
    target_id = int(target[0]) if target is not None else None
    actions = []
    arrivals = []
    for src in sources:
        ships = max(1, int(round(float(src[5]) * ratio)))
        if target is not None:
            actions.append((int(src[0]), angle_between(src, target), ships))
            arrivals.append(travel_eta(src, target, ships))
    arrival = max(arrivals) if arrivals else 0.0
    source_ids = tuple(int(s[0]) for s in sources)
    value, risk = subplan_features(planets, fleets, player, source_ids, target_id, ratio, arrival, incoming, step, episode_steps)
    return CandidateSubplan(
        intent=intent,
        source_ids=source_ids,
        target_id=target_id,
        amount_rule=amount_rule,
        amount_ratio=ratio,
        estimated_arrival=arrival,
        expanded_actions=tuple(actions),
        value_features=value,
        risk_features=risk,
    )


def classify_teacher_subplan(row: dict) -> dict:
    subplans = classify_teacher_subplans(row)
    if not subplans:
        return {
            "intent": "unknown",
            "source_ids": tuple(),
            "target_ids": tuple(),
            "primary_target_id": None,
            "amount_ratios": tuple(),
            "launch_count": 0,
            "resolved": False,
        }
    if len(subplans) == 1:
        return subplans[0]
    source_ids = tuple(src for sp in subplans for src in sp["source_ids"])
    target_ids = tuple(t for sp in subplans for t in sp["target_ids"])
    amount_ratios = tuple(r for sp in subplans for r in sp["amount_ratios"])
    primary = max(set(target_ids), key=target_ids.count) if target_ids else None
    unresolved = any(not sp["resolved"] for sp in subplans)
    return {
        "intent": "unknown" if unresolved else max((sp["intent"] for sp in subplans), key=lambda x: sum(s["intent"] == x for s in subplans)),
        "source_ids": source_ids,
        "target_ids": target_ids,
        "primary_target_id": primary,
        "amount_ratios": amount_ratios,
        "launch_count": sum(sp["launch_count"] for sp in subplans),
        "resolved": not unresolved,
    }


def classify_teacher_subplans(row: dict) -> list[dict]:
    planets = [list(p) for p in row.get("planets", [])]
    by_id = planet_by_id(planets)
    player = int(row.get("player", 0))
    step = int(row.get("step", 0))
    episode_steps = int(row.get("episode_steps", 500))
    moves = row.get("expert_moves", []) or []
    tids = row.get("expert_target_planet_ids_by_move", []) or []
    if not moves:
        return [{
            "intent": "noop",
            "source_ids": tuple(),
            "target_ids": tuple(),
            "primary_target_id": None,
            "amount_ratios": tuple(),
            "launch_count": 0,
            "resolved": True,
        }]

    grouped: dict[int | None, list[tuple[int, int | None, float, float | None]]] = {}
    for i, mv in enumerate(moves):
        if i >= len(tids) or tids[i] is None:
            grouped.setdefault(None, []).append((int(mv[0]), None, float(mv[2]), None))
            continue
        src = by_id.get(int(mv[0]))
        tgt = by_id.get(int(tids[i]))
        if src is None or tgt is None:
            grouped.setdefault(int(tids[i]), []).append((int(mv[0]), int(tids[i]), float(mv[2]), None))
            continue
        ratio = float(mv[2]) / max(1.0, float(src[5]))
        grouped.setdefault(int(tids[i]), []).append((int(mv[0]), int(tids[i]), float(mv[2]), ratio))

    subplans = []
    for target_id, parsed in grouped.items():
        resolved = all(tid is not None and ratio is not None for _, tid, _, ratio in parsed)
        target_ids = tuple(tid for _, tid, _, _ in parsed if tid is not None)
        source_ids = tuple(src for src, _, _, _ in parsed)
        amount_ratios = tuple(r for *_, r in parsed if r is not None)
        primary = target_id

        if not resolved:
            intent = "unknown"
        else:
            tgt = by_id.get(primary)
            incoming = incoming_to_targets(row.get("fleets", []) or [], planets, player)
            if len(set(source_ids)) >= 2:
                intent = "multi_source_sync"
            elif tgt is None:
                intent = "unknown"
            elif int(tgt[1]) < 0:
                intent = "snipe_incoming" if incoming.get(primary) else "capture_neutral"
            elif int(tgt[1]) == player:
                intent = "defend_owned" if incoming.get(primary) else "reinforce_owned"
            else:
                intent = "attack_enemy"

        subplans.append({
            "intent": intent,
            "source_ids": source_ids,
            "target_ids": target_ids,
            "primary_target_id": primary,
            "amount_ratios": amount_ratios,
            "launch_count": len(parsed),
            "resolved": resolved,
        })
    return subplans


def generate_subplans(row: dict) -> list[CandidateSubplan]:
    planets = [list(p) for p in row.get("planets", [])]
    fleets = [list(f) for f in row.get("fleets", []) or []]
    player = int(row.get("player", 0))
    step = int(row.get("step", 0))
    episode_steps = int(row.get("episode_steps", 500))
    by_id = planet_by_id(planets)
    mine = sorted(owned_planets(planets, player), key=lambda p: float(p[5]), reverse=True)
    if not mine:
        return [CandidateSubplan("noop", tuple(), None, "noop", 0.0, 0.0, tuple(), tuple(), tuple())]

    candidates: list[CandidateSubplan] = [
        CandidateSubplan("noop", tuple(), None, "noop", 0.0, 0.0, tuple(), tuple(), tuple())
    ]
    incoming = incoming_to_targets(fleets, planets, player)
    neutrals = [p for p in planets if int(p[1]) < 0]
    enemies = [p for p in planets if int(p[1]) >= 0 and int(p[1]) != player]
    owned = [p for p in planets if int(p[1]) == player]

    for target in sorted(neutrals, key=lambda p: (-float(p[6]), float(p[5]))):
        sources = sorted(mine, key=lambda s: math.hypot(float(s[2]) - float(target[2]), float(s[3]) - float(target[3])))
        for src in sources:
            for ratio in (0.20, 0.35, 0.50, 0.70, 0.90, 1.0):
                candidates.append(_make_plan("capture_neutral", planets, fleets, player, [src], target, ratio, "ratio", incoming, step, episode_steps))
            candidates.append(_make_plan("multi_source_sync", planets, fleets, player, [src, src], target, 0.35, "same_source_split", incoming, step, episode_steps))
        combo_pool = sources[: min(len(sources), 8)]
        for k in (2, 3, 4):
            for ss_tuple in itertools.combinations(combo_pool, k):
                ss = list(ss_tuple)
                need = (float(target[5]) + 2.0) / max(1.0, sum(float(s[5]) for s in ss))
                ratio = min(1.0, max(0.10, need))
                candidates.append(_make_plan("multi_source_sync", planets, fleets, player, ss, target, ratio, "target_need_split", incoming, step, episode_steps))
        if incoming.get(int(target[0])):
            for src in sources[:3]:
                candidates.append(_make_plan("snipe_incoming", planets, fleets, player, [src], target, 0.70, "timed_snipe", incoming, step, episode_steps))

    for target in sorted(enemies, key=lambda p: float(p[5])):
        sources = sorted(mine, key=lambda s: math.hypot(float(s[2]) - float(target[2]), float(s[3]) - float(target[3])))
        for src in sources:
            for ratio in (0.35, 0.50, 0.70, 0.90, 1.0):
                candidates.append(_make_plan("attack_enemy", planets, fleets, player, [src], target, ratio, "ratio", incoming, step, episode_steps))
            candidates.append(_make_plan("multi_source_sync", planets, fleets, player, [src, src], target, 0.35, "same_source_split", incoming, step, episode_steps))
        combo_pool = sources[: min(len(sources), 8)]
        for k in (2, 3, 4):
            for ss_tuple in itertools.combinations(combo_pool, k):
                ss = list(ss_tuple)
                need = (float(target[5]) + 3.0) / max(1.0, sum(float(s[5]) for s in ss))
                ratio = min(1.0, max(0.15, need))
                candidates.append(_make_plan("multi_source_sync", planets, fleets, player, ss, target, ratio, "target_need_split", incoming, step, episode_steps))

    for target in owned:
        if int(target[0]) not in {int(s[0]) for s in mine}:
            continue
        source_pool = [s for s in mine if int(s[0]) != int(target[0])]
        sources = sorted(source_pool, key=lambda s: math.hypot(float(s[2]) - float(target[2]), float(s[3]) - float(target[3])))
        intent = "defend_owned" if incoming.get(int(target[0])) else "reinforce_owned"
        for src in sources:
            for ratio in (0.10, 0.20, 0.35, 0.50):
                candidates.append(_make_plan(intent, planets, fleets, player, [src], target, ratio, "ratio", incoming, step, episode_steps))
            candidates.append(_make_plan("multi_source_sync", planets, fleets, player, [src, src], target, 0.35, "same_source_split", incoming, step, episode_steps))
        combo_pool = sources[: min(len(sources), 8)]
        for k in (2, 3, 4):
            for ss_tuple in itertools.combinations(combo_pool, k):
                candidates.append(_make_plan("multi_source_sync", planets, fleets, player, list(ss_tuple), target, 0.35, "defense_split", incoming, step, episode_steps))

    # Deduplicate exact template collisions.
    dedup: dict[tuple, CandidateSubplan] = {}
    for c in candidates:
        key = (c.intent, c.source_ids, c.target_id, round(c.amount_ratio, 3))
        dedup.setdefault(key, c)
    return list(dedup.values())
