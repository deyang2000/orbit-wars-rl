#!/usr/bin/env python3
"""Offline diagnostics for the candidate-action ranker.

This checks whether teacher actions are present in the generated candidate set
and how highly the ranker scores them. It is intentionally offline so it can run
fast before spending Kaggle eval time.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = os.environ.get("ORBIT_WARS_ROOT", str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, ROOT)
sys.path.insert(0, f"{ROOT}/src")

import agents.champion_jax_candidate_ranker_agent as ranker


def _teacher_pairs(row):
    planets = row.get("planets", [])
    id_to_i = {int(p[0]): i for i, p in enumerate(planets)}
    moves = row.get("expert_moves", []) or []
    tids = row.get("expert_target_planet_ids_by_move", []) or []
    out = []
    for k, mv in enumerate(moves):
        if k >= len(tids) or tids[k] is None:
            continue
        si = id_to_i.get(int(mv[0]))
        ti = id_to_i.get(int(tids[k]))
        if si is None or ti is None or si == ti:
            continue
        out.append((si, ti, float(mv[2])))
    return out


def _select_predicted(planets, meta, scores, frac_logits):
    max_actions = int(os.environ.get("CHAMPION_RANKER_MAX_ACTIONS", "4"))
    max_per_source = int(os.environ.get("CHAMPION_RANKER_MAX_PER_SOURCE", "2"))
    min_ships = float(os.environ.get("CHAMPION_RANKER_MIN_SHIPS", "10.0"))
    frac_bins = ranker._FRAC_BINS
    out = []
    src_used = {}
    for k in np.argsort(scores)[::-1]:
        if len(out) >= max_actions:
            break
        si, ti, _ = meta[int(k)]
        committed = src_used.get(si, 0.0)
        remaining = float(planets[si][5]) - committed
        if remaining < min_ships:
            continue
        if sum(1 for p in out if p[0] == si) >= max_per_source:
            continue
        frac = max(0.5, float(frac_bins[int(np.argmax(frac_logits[k]))]))
        ships = max(min_ships, min(remaining, frac * remaining))
        out.append((si, ti, ships, float(scores[k])))
        src_used[si] = committed + ships
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", action="append", required=True)
    ap.add_argument("--limit", type=int, default=5000)
    ap.add_argument("--output", default="")
    args = ap.parse_args()

    ranker._load()
    rows = []
    for path in args.data:
        with open(path) as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
                if args.limit and len(rows) >= args.limit:
                    break
        if args.limit and len(rows) >= args.limit:
            break

    stats = {
        "rows": 0,
        "active_rows": 0,
        "teacher_moves": 0,
        "mapped_teacher_moves": 0,
        "top1_pair": 0,
        "top3_pair": 0,
        "top5_pair": 0,
        "top10_pair": 0,
        "teacher_sources": 0,
        "pred_sources": 0,
        "source_hits": 0,
        "exact_source_set": 0,
        "pred_actions": 0,
    }
    rank_samples = []

    for row in rows:
        planets = [list(x) for x in row.get("planets", [])]
        if not planets:
            continue
        teacher = _teacher_pairs(row)
        stats["rows"] += 1
        if teacher:
            stats["active_rows"] += 1
        feats, meta = ranker._generate_candidates(
            planets,
            [list(x) for x in row.get("fleets", [])],
            int(row.get("player", 0)),
            int(row.get("step", 0)),
            int(row.get("episode_steps", 500)),
        )
        if not feats:
            continue
        scores, frac_logits = ranker._infer_padded(ranker._PARAMS, feats)
        order = np.argsort(scores)[::-1]
        pair_to_best_rank = {}
        for rank, idx in enumerate(order, start=1):
            si, ti, _ = meta[int(idx)]
            pair_to_best_rank.setdefault((si, ti), rank)

        pred = _select_predicted(planets, meta, scores, frac_logits)
        teacher_source_set = {si for si, _, _ in teacher}
        pred_source_set = {si for si, _, _, _ in pred}
        stats["teacher_sources"] += len(teacher_source_set)
        stats["pred_sources"] += len(pred_source_set)
        stats["source_hits"] += len(teacher_source_set & pred_source_set)
        stats["exact_source_set"] += int(bool(teacher_source_set) and teacher_source_set == pred_source_set)
        stats["pred_actions"] += len(pred)

        for si, ti, _ships in teacher:
            stats["teacher_moves"] += 1
            r = pair_to_best_rank.get((si, ti))
            if r is None:
                continue
            stats["mapped_teacher_moves"] += 1
            rank_samples.append(r)
            stats["top1_pair"] += int(r <= 1)
            stats["top3_pair"] += int(r <= 3)
            stats["top5_pair"] += int(r <= 5)
            stats["top10_pair"] += int(r <= 10)

    tm = max(1, stats["teacher_moves"])
    mapped = max(1, stats["mapped_teacher_moves"])
    active = max(1, stats["active_rows"])
    result = {
        **stats,
        "candidate_mapping_rate": stats["mapped_teacher_moves"] / tm,
        "top1_pair_rate": stats["top1_pair"] / mapped,
        "top3_pair_rate": stats["top3_pair"] / mapped,
        "top5_pair_rate": stats["top5_pair"] / mapped,
        "top10_pair_rate": stats["top10_pair"] / mapped,
        "source_recall": stats["source_hits"] / max(1, stats["teacher_sources"]),
        "exact_source_set_rate": stats["exact_source_set"] / active,
        "teacher_moves_per_active_row": stats["teacher_moves"] / active,
        "pred_actions_per_active_row": stats["pred_actions"] / active,
        "median_teacher_pair_rank": float(np.median(rank_samples)) if rank_samples else None,
        "p90_teacher_pair_rank": float(np.percentile(rank_samples, 90)) if rank_samples else None,
    }
    print(json.dumps(result, indent=2), flush=True)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
