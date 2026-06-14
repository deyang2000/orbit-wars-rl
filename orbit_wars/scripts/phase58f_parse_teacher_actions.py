#!/usr/bin/env python3
"""Phase 58F Task A: parse teacher actions into tactical tags."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import os
import statistics
import sys
from pathlib import Path

ROOT = os.environ.get("ORBIT_WARS_ROOT", str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, ROOT)
sys.path.insert(0, f"{ROOT}/src")

from src.jax_rl.planner_candidates import INTENTS, classify_teacher_subplan, classify_teacher_subplans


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", action="append", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--output", default="results/phase58f/teacher_action_parse.json")
    ap.add_argument("--examples", type=int, default=20)
    args = ap.parse_args()

    rows = _load_rows(args.data, args.limit)
    intent_counts = Counter()
    unresolved = []
    amount_by_intent = defaultdict(list)
    launch_by_intent = defaultdict(list)
    source_count_by_intent = defaultdict(list)
    target_count_by_intent = defaultdict(list)

    for row in rows:
        _row_summary = classify_teacher_subplan(row)
        for parsed in classify_teacher_subplans(row):
            intent = parsed["intent"]
            intent_counts[intent] += 1
            launch_by_intent[intent].append(parsed["launch_count"])
            source_count_by_intent[intent].append(len(set(parsed["source_ids"])))
            target_count_by_intent[intent].append(len(set(parsed["target_ids"])))
            for ratio in parsed["amount_ratios"]:
                amount_by_intent[intent].append(float(ratio))
            if not parsed["resolved"] or intent == "unknown":
                unresolved.append({
                    "seed": row.get("seed"),
                    "step": row.get("step"),
                    "player": row.get("player"),
                    "expert_moves": row.get("expert_moves"),
                    "expert_target_planet_ids_by_move": row.get("expert_target_planet_ids_by_move"),
                    "row_summary": _row_summary,
                    "parsed": parsed,
                })

    total = max(1, sum(intent_counts.values()))
    by_intent = {}
    for intent in INTENTS:
        launches = launch_by_intent.get(intent, [])
        amounts = amount_by_intent.get(intent, [])
        sources = source_count_by_intent.get(intent, [])
        targets = target_count_by_intent.get(intent, [])
        by_intent[intent] = {
            "rows": intent_counts.get(intent, 0),
            "share": intent_counts.get(intent, 0) / total,
            "avg_launch_count": statistics.mean(launches) if launches else 0.0,
            "avg_source_count": statistics.mean(sources) if sources else 0.0,
            "avg_target_count": statistics.mean(targets) if targets else 0.0,
            "avg_amount_ratio": statistics.mean(amounts) if amounts else 0.0,
            "median_amount_ratio": statistics.median(amounts) if amounts else 0.0,
        }

    report = {
        "rows": len(rows),
        "active_rows": sum(1 for r in rows if r.get("expert_moves")),
        "teacher_subplans": sum(intent_counts.values()),
        "intent_counts": dict(intent_counts),
        "by_intent": by_intent,
        "unresolved_count": len(unresolved),
        "failure_examples": unresolved[: args.examples],
    }
    print(json.dumps(report, indent=2), flush=True)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
