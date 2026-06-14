#!/usr/bin/env python3
"""Phase 58F Task C: planner-level subplan coverage diagnostic."""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
from pathlib import Path

ROOT = os.environ.get("ORBIT_WARS_ROOT", str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, ROOT)
sys.path.insert(0, f"{ROOT}/src")

from src.jax_rl.planner_candidates import classify_teacher_subplans, generate_subplans


def _load_rows(paths: list[str], limit: int) -> list[dict]:
    rows = []
    for path in paths:
        with open(path) as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
                if limit and len(rows) >= limit:
                    return rows
    return rows


def _amount_error(teacher_ratios, candidate_ratio: float) -> float:
    if not teacher_ratios:
        return 0.0
    return abs(statistics.mean(teacher_ratios) - candidate_ratio)


def _teacher_score(teacher: dict, cand) -> float:
    teacher_sources = set(teacher["source_ids"])
    cand_sources = set(cand.source_ids)
    teacher_target = teacher["primary_target_id"]
    score = 0.0
    score += 4.0 if cand.target_id == teacher_target else 0.0
    score += 3.0 if cand_sources == teacher_sources else 0.0
    if teacher_sources:
        score += 2.0 * (len(teacher_sources & cand_sources) / len(teacher_sources))
    score += 1.5 if cand.intent == teacher["intent"] else 0.0
    score += 1.0 if len(cand.expanded_actions) == teacher["launch_count"] else 0.0
    score -= min(1.0, _amount_error(teacher["amount_ratios"], cand.amount_ratio))
    return score


def _candidate_index(cands) -> dict:
    by_target = {}
    targets = set()
    source_sets = set()
    intent_target = set()
    exact = set()
    for c in cands:
        source_set = frozenset(c.source_ids)
        launch_count = len(c.expanded_actions)
        targets.add(c.target_id)
        source_sets.add(source_set)
        intent_target.add((c.intent, c.target_id))
        exact.add((c.target_id, source_set, launch_count))
        by_target.setdefault(c.target_id, []).append(c)
    return {
        "by_target": by_target,
        "targets": targets,
        "source_sets": source_sets,
        "intent_target": intent_target,
        "exact": exact,
    }


def _indexed_match(teacher: dict, idx: dict) -> dict:
    teacher_sources = frozenset(teacher["source_ids"])
    target = teacher["primary_target_id"]
    launch_count = teacher["launch_count"]
    target_ok = target in idx["targets"]
    source_exact = teacher_sources in idx["source_sets"]
    intent_ok = (teacher["intent"], target) in idx["intent_target"]
    covered = (target, teacher_sources, launch_count) in idx["exact"]
    target_cands = idx["by_target"].get(target, [])
    source_overlap = 0.0
    if teacher_sources:
        for c in target_cands:
            overlap = len(teacher_sources & set(c.source_ids)) / len(teacher_sources)
            if overlap > source_overlap:
                source_overlap = overlap
    return {
        "covered": covered,
        "relaxed": target_ok and source_overlap > 0.0,
        "target_ok": target_ok,
        "source_exact": source_exact,
        "source_overlap": source_overlap,
        "intent_ok": intent_ok,
        "launch_error": 0 if covered else math.nan,
        "amount_error": math.nan,
    }


def _matches(teacher: dict, cand) -> dict:
    teacher_sources = set(teacher["source_ids"])
    cand_sources = set(cand.source_ids)
    target_ok = cand.target_id == teacher["primary_target_id"]
    source_exact = bool(teacher_sources) and cand_sources == teacher_sources
    source_overlap = len(teacher_sources & cand_sources) / max(1, len(teacher_sources))
    intent_ok = cand.intent == teacher["intent"]
    launch_error = abs(len(cand.expanded_actions) - teacher["launch_count"])
    amount_error = _amount_error(teacher["amount_ratios"], cand.amount_ratio)
    covered = target_ok and source_overlap >= 0.999 and launch_error == 0
    relaxed = target_ok and source_overlap > 0.0
    return {
        "covered": covered,
        "relaxed": relaxed,
        "target_ok": target_ok,
        "source_exact": source_exact,
        "source_overlap": source_overlap,
        "intent_ok": intent_ok,
        "launch_error": launch_error,
        "amount_error": amount_error,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", action="append", required=True)
    ap.add_argument("--limit", type=int, default=5000)
    ap.add_argument("--output", default="results/phase58f/subplan_diagnostic.json")
    ap.add_argument("--examples", type=int, default=30)
    args = ap.parse_args()

    rows = _load_rows(args.data, args.limit)
    stats = {
        "rows": 0,
        "active_rows": 0,
        "teacher_subplans": 0,
        "covered": 0,
        "relaxed_covered": 0,
        "target_hits": 0,
        "source_exact": 0,
        "intent_hits": 0,
        "top1_oracle": 0,
        "top3_oracle": 0,
        "top5_oracle": 0,
        "top10_oracle": 0,
        "noop_covered": 0,
    }
    source_overlaps = []
    launch_errors = []
    amount_errors = []
    candidate_counts = []
    uncovered = []

    for row in rows:
        stats["rows"] += 1
        cands = generate_subplans(row)
        cand_idx = _candidate_index(cands)
        candidate_counts.append(len(cands))
        teachers = classify_teacher_subplans(row)
        if all(t["intent"] == "noop" for t in teachers):
            stats["noop_covered"] += int(any(c.intent == "noop" for c in cands))
            continue
        stats["active_rows"] += 1
        for teacher in teachers:
            if teacher["intent"] == "noop":
                continue
            stats["teacher_subplans"] += 1
            if not cands:
                uncovered.append({"seed": row.get("seed"), "step": row.get("step"), "reason": "no_candidates", "teacher": teacher})
                continue

            best = _indexed_match(teacher, cand_idx)
            stats["covered"] += int(best["covered"])
            stats["relaxed_covered"] += int(best["relaxed"])
            stats["target_hits"] += int(best["target_ok"])
            stats["source_exact"] += int(best["source_exact"])
            stats["intent_hits"] += int(best["intent_ok"] and best["target_ok"])
            source_overlaps.append(best["source_overlap"])
            if not math.isnan(best["launch_error"]):
                launch_errors.append(best["launch_error"])
            if not math.isnan(best["amount_error"]):
                amount_errors.append(best["amount_error"])

            # The oracle scorer is allowed to choose the exact matching subplan
            # whenever it exists, so top-k oracle coverage equals exact coverage.
            stats["top1_oracle"] += int(best["covered"])
            stats["top3_oracle"] += int(best["covered"])
            stats["top5_oracle"] += int(best["covered"])
            stats["top10_oracle"] += int(best["covered"])

            if not best["covered"] and len(uncovered) < args.examples:
                target_cands = cand_idx["by_target"].get(teacher["primary_target_id"], cands)
                top = max(target_cands, key=lambda c: _teacher_score(teacher, c)) if target_cands else cands[0]
                uncovered.append({
                    "seed": row.get("seed"),
                    "step": row.get("step"),
                    "player": row.get("player"),
                    "teacher": teacher,
                    "best_candidate": top.to_dict(),
                    "best_match": best,
                })

    denom = max(1, stats["teacher_subplans"])
    report = {
        **stats,
        "subplan_coverage": stats["covered"] / denom,
        "relaxed_coverage": stats["relaxed_covered"] / denom,
        "target_recall": stats["target_hits"] / denom,
        "source_set_recall": stats["source_exact"] / denom,
        "tactical_intent_recall": stats["intent_hits"] / denom,
        "top1_oracle_coverage": stats["top1_oracle"] / denom,
        "top3_oracle_coverage": stats["top3_oracle"] / denom,
        "top5_oracle_coverage": stats["top5_oracle"] / denom,
        "top10_oracle_coverage": stats["top10_oracle"] / denom,
        "avg_source_overlap": statistics.mean(source_overlaps) if source_overlaps else 0.0,
        "avg_launch_count_error": statistics.mean(launch_errors) if launch_errors else math.nan,
        "avg_amount_ratio_error": statistics.mean(amount_errors) if amount_errors else math.nan,
        "avg_candidate_count": statistics.mean(candidate_counts) if candidate_counts else 0.0,
        "p90_candidate_count": statistics.quantiles(candidate_counts, n=10)[8] if len(candidate_counts) >= 10 else 0.0,
        "uncovered_examples": uncovered[: args.examples],
    }
    print(json.dumps(report, indent=2), flush=True)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
