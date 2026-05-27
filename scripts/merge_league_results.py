#!/usr/bin/env python3
"""
Merge worker CSVs from a sharded league run and produce final summaries.

Usage:
  python scripts/merge_league_results.py <out_dir> [--games-per-pair N]

Reads match_results_worker_*.csv from out_dir, concatenates into match_results.csv,
removes worker files, and runs summarization.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

PROJECT_ROOT = "/mnt/afs/orbit_wars"
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, f"{PROJECT_ROOT}/src")

from src.league.summarize_league import summarize


def merge(out_dir: Path, games_per_pair: int = 0):
    worker_files = sorted(out_dir.glob("match_results_worker_*.csv"))
    if not worker_files:
        print(f"No worker CSVs found in {out_dir}")
        return

    all_results = []
    agents_set = set()

    for wf in worker_files:
        with open(wf) as f:
            reader = csv.DictReader(f)
            for row in reader:
                row["crashed"] = row.get("crashed", "False") in ("True", "true", "1", True)
                for k in ("seed", "game_length"):
                    row[k] = int(float(row.get(k, 0) or 0))
                for k in ("score_a", "score_b",
                          "raw_invalid_a", "raw_invalid_b",
                          "final_invalid_a", "final_invalid_b"):
                    row[k] = float(row.get(k, 0) or 0)
                all_results.append(row)
                agents_set.add(row.get("agent_a", ""))
                agents_set.add(row.get("agent_b", ""))

    # Write merged CSV
    if all_results:
        csv_fields = list(all_results[0].keys())
    else:
        csv_fields = ["agent_a", "agent_b", "seed", "winner", "game_length",
                      "score_a", "score_b", "raw_invalid_a", "raw_invalid_b",
                      "final_invalid_a", "final_invalid_b", "crashed", "crash_reason", "replay_path"]

    merged_path = out_dir / "match_results.csv"
    with open(merged_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields, extrasaction="ignore")
        writer.writeheader()
        for r in all_results:
            writer.writerow(r)

    # Remove worker files
    for wf in worker_files:
        wf.unlink()

    agents = sorted(agents_set)
    print(f"Merged {len(worker_files)} worker CSVs → {len(all_results)} results, {len(agents)} agents")
    print(f"Output: {merged_path}")

    # Summarize
    summarize(all_results, agents, disabled={}, games_per_pair=games_per_pair, out_dir=out_dir)
    print("Summarization complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir", type=str)
    parser.add_argument("--games-per-pair", type=int, default=0)
    args = parser.parse_args()
    merge(Path(args.out_dir), args.games_per_pair)
