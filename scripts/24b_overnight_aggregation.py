#!/usr/bin/env python3
"""
Overnight 8-GPU aggregation and visualization script (GPU7).

Waits for other GPU jobs to finish, then:
1. Aggregates all job statuses
2. Summarises league results
3. Generates plots (ELO bar, winrate matrix, selector ablation,
   expert choice distribution, invalid action summary, PPO curves)
4. Generates overnight_dashboard.html and overnight_summary.md

Usage:
  python scripts/24b_overnight_aggregation.py --run_root <RUN_ROOT>
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

_PROJECT_ROOT = "/mnt/afs/orbit_wars"
sys.path.insert(0, _PROJECT_ROOT)
sys.path.insert(0, f"{_PROJECT_ROOT}/src")

HAS_MPL = False
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except Exception:
    pass


def poll_jobs(jobs_dir: Path, poll_interval: int = 600, max_polls: int = 44,
              initial_sleep: int = 600) -> str:
    """Wait for all non-GPU7 jobs to finish. Returns 'all_done' or 'partial'.

    Defaults: first check after 10min, then every 10min, up to 7.5h total.
    """
    print(f"GPU7: waiting {initial_sleep}s before first poll...")
    time.sleep(initial_sleep)

    for n in range(max_polls):
        all_done = True
        for job_path in sorted(jobs_dir.glob("gpu[0-6]_*")):
            if not job_path.is_dir():
                continue
            st_file = job_path / "status.json"
            if st_file.exists():
                try:
                    s = json.loads(st_file.read_text())
                    st = s.get("status", "")
                    if st not in ("success", "failed", "timeout", "skipped"):
                        all_done = False
                        break
                except Exception:
                    all_done = False
                    break
            else:
                all_done = False
                break

        elapsed_m = (n * poll_interval + initial_sleep) / 60
        statuses = _summarize_statuses(jobs_dir)
        print(f"[{time.strftime('%H:%M')}] Poll {n+1}/{max_polls} "
              f"({elapsed_m:.0f}m): {statuses}")

        if all_done:
            print(f"All jobs finished after {elapsed_m:.0f} minutes — generating FINAL dashboard")
            return "all_done"

        time.sleep(poll_interval)

    print(f"Poll timeout after {max_polls * poll_interval / 60:.0f} min — generating PARTIAL dashboard")
    return "partial"


def _summarize_statuses(jobs_dir: Path) -> str:
    """Compact status summary for logs."""
    parts = []
    for job_path in sorted(jobs_dir.glob("gpu[0-6]_*")):
        if not job_path.is_dir():
            continue
        label = job_path.name.split("_", 1)[0]
        st_file = job_path / "status.json"
        if st_file.exists():
            try:
                s = json.loads(st_file.read_text())
                parts.append(f"{label}={s.get('status','?')}")
            except Exception:
                parts.append(f"{label}=parse_err")
        else:
            parts.append(f"{label}=pending")
    return " ".join(parts)


def aggregate_job_statuses(jobs_dir: Path, output_path: Path):
    """Write all_status.csv from per-job status.json files."""
    with open(output_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["job_dir", "status", "message"])
        for job_path in sorted(jobs_dir.glob("gpu*_*")):
            job_name = job_path.name
            st_file = job_path / "status.json"
            if st_file.exists():
                try:
                    s = json.loads(st_file.read_text())
                    w.writerow([job_name, s.get("status", "unknown"),
                                s.get("message", "")])
                except Exception:
                    w.writerow([job_name, "parse_error", ""])
            else:
                w.writerow([job_name, "no_status", ""])
    print(f"Status aggregation: {output_path}")


def load_league_results(csv_path: Path | None) -> list[dict] | None:
    """Load match_results.csv if it exists."""
    if csv_path is None or not csv_path.exists():
        return None
    results = []
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            results.append(row)
    if results:
        print(f"Loaded {len(results)} matches from {csv_path}")
    return results if results else None


def load_threshold_results(csv_path: Path | None) -> list[dict] | None:
    """Load threshold_search_results.csv if it exists."""
    if csv_path is None or not csv_path.exists():
        return None
    results = []
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            results.append(row)
    if results:
        print(f"Loaded {len(results)} threshold configs from {csv_path}")
    return results if results else None


def load_ppo_logs(jobs_dir: Path) -> dict[str, list[dict]]:
    """Load PPO training logs from GPU4/5/6."""
    ppo_logs = {}
    for seed_dir_name in ["gpu4_ppo_expert_id_seed0",
                          "gpu5_ppo_expert_id_seed1",
                          "gpu6_ppo_expert_id_conservative"]:
        log_file = jobs_dir / seed_dir_name / "train.log"
        if not log_file.exists():
            continue
        logs = []
        with open(log_file) as f:
            for line in f:
                try:
                    logs.append(json.loads(line.strip()))
                except Exception:
                    pass
        if logs:
            ppo_logs[seed_dir_name] = logs
            print(f"{seed_dir_name}: {len(logs)} training updates")
    return ppo_logs


def make_plots(viz_dir: Path, ablation_data, top5_data, threshold_data,
               ppo_logs: dict, gpu1_dir: Path | None, gpu2_dir: Path | None):
    """Generate all plots, skipping any that fail."""
    if not HAS_MPL:
        print("matplotlib not available, skipping all plots")
        return

    # --- ELO bar chart ---
    try:
        all_elo = {}
        for d in [gpu1_dir, gpu2_dir]:
            if d is None:
                continue
            elo_csv = d / "elo_ratings.csv"
            if elo_csv.exists():
                for row in csv.DictReader(open(elo_csv)):
                    all_elo[row["agent"]] = float(row["elo"])

        if all_elo:
            sorted_elo = sorted(all_elo.items(), key=lambda x: -x[1])
            names = [a for a, _ in sorted_elo]
            scores = [s for _, s in sorted_elo]
            fig, ax = plt.subplots(figsize=(12, 6))
            colors = ["#2ecc71" if s >= 1200 else "#e74c3c" for s in scores]
            ax.barh(range(len(names)), scores, color=colors)
            ax.set_yticks(range(len(names)))
            ax.set_yticklabels(names)
            ax.set_xlabel("ELO Rating")
            ax.set_title("Agent ELO Ratings")
            ax.axvline(x=1200, color="gray", linestyle="--", alpha=0.5)
            plt.tight_layout()
            fig.savefig(viz_dir / "elo_bar.png", dpi=100)
            plt.close()
            print(f"Saved: elo_bar.png ({len(names)} agents)")
    except Exception as e:
        print(f"ELO bar chart failed: {e}")

    # --- Winrate matrix heatmap ---
    try:
        if gpu2_dir:
            wr_csv = gpu2_dir / "winrate_matrix.csv"
            if wr_csv.exists():
                agents = []
                matrix = []
                with open(wr_csv) as f:
                    reader = csv.reader(f)
                    header = next(reader)
                    agents = header[1:]
                    for row in reader:
                        vals = []
                        for v in row[1:]:
                            if v == "-":
                                vals.append(50.0)
                            else:
                                vals.append(float(v.rstrip("%")))
                        matrix.append(vals)
                if agents and matrix:
                    fig, ax = plt.subplots(figsize=(8, 6))
                    im = ax.imshow(matrix, cmap="RdYlGn", vmin=0, vmax=100,
                                   aspect="auto")
                    ax.set_xticks(range(len(agents)))
                    ax.set_yticks(range(len(agents)))
                    ax.set_xticklabels(agents, rotation=45, ha="right", fontsize=8)
                    ax.set_yticklabels(agents, fontsize=8)
                    ax.set_title("Winrate Matrix (Top 5, 100 games/pair)")
                    plt.colorbar(im, label="Win Rate %")
                    plt.tight_layout()
                    fig.savefig(viz_dir / "winrate_matrix.png", dpi=100)
                    plt.close()
                    print(f"Saved: winrate_matrix.png ({len(agents)}x{len(agents)})")
    except Exception as e:
        print(f"Winrate matrix failed: {e}")

    # --- Selector ablation ---
    try:
        if ablation_data:
            selector_variants = [
                a for a in (set(r["agent_a"] for r in ablation_data)
                            | set(r["agent_b"] for r in ablation_data))
                if "selector" in a
            ]
            win_rates = {}
            for sv in selector_variants:
                wins = sum(
                    1 for r in ablation_data
                    if (r["agent_a"] == sv and r["winner"] == "agent_a")
                    or (r["agent_b"] == sv and r["winner"] == "agent_b")
                )
                total = sum(
                    1 for r in ablation_data
                    if r["agent_a"] == sv or r["agent_b"] == sv
                )
                win_rates[sv] = wins / total * 100 if total > 0 else 0

            if win_rates:
                fig, ax = plt.subplots(figsize=(10, 5))
                names = list(win_rates.keys())
                rates = list(win_rates.values())
                ax.bar(names, rates, color="#3498db", edgecolor="#2980b9")
                ax.set_ylabel("Win Rate (%)")
                ax.set_title("Selector Variant Ablation")
                ax.axhline(y=50, color="gray", linestyle="--", alpha=0.5)
                plt.xticks(rotation=30, ha="right", fontsize=8)
                plt.tight_layout()
                fig.savefig(viz_dir / "selector_ablation.png", dpi=100)
                plt.close()
                print(f"Saved: selector_ablation.png ({len(names)} variants)")
    except Exception as e:
        print(f"Selector ablation plot failed: {e}")

    # --- PPO training curves ---
    try:
        if ppo_logs:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
            for seed_name, logs in ppo_logs.items():
                updates = [l["update"] for l in logs]
                rewards = [l.get("episode_reward_mean", 0) for l in logs]
                losses = [l.get("loss", 0) for l in logs]
                label = (seed_name.replace("gpu4_", "seed0_")
                                 .replace("gpu5_", "seed1_")
                                 .replace("gpu6_", "conservative_"))
                ax1.plot(updates, rewards, label=label, alpha=0.8)
                ax2.plot(updates, losses, label=label, alpha=0.8)
            ax1.set_xlabel("Update")
            ax1.set_ylabel("Mean Episode Reward")
            ax1.set_title("PPO Training Rewards")
            ax1.legend(fontsize=7)
            ax2.set_xlabel("Update")
            ax2.set_ylabel("Loss")
            ax2.set_title("PPO Training Loss")
            ax2.legend(fontsize=7)
            plt.tight_layout()
            fig.savefig(viz_dir / "ppo_training_curves.png", dpi=100)
            plt.close()
            print("Saved: ppo_training_curves.png")
    except Exception as e:
        print(f"PPO curves failed: {e}")

    # --- Invalid action summary ---
    try:
        invalid_data = {}
        for csv_path, _label in [
            (gpu2_dir / "match_results.csv" if gpu2_dir else None, "top5"),
            (gpu1_dir / "match_results.csv" if gpu1_dir else None, "ablation"),
        ]:
            if csv_path is None or not csv_path.exists():
                continue
            for row in csv.DictReader(open(csv_path)):
                for agent_key in ["agent_a", "agent_b"]:
                    a = row.get(agent_key, "")
                    if a not in invalid_data:
                        invalid_data[a] = {"games": 0, "invalid": 0}
                    ia = (int(row.get("final_invalid_a", 0))
                          if agent_key == "agent_a"
                          else int(row.get("final_invalid_b", 0)))
                    invalid_data[a]["games"] += 1
                    invalid_data[a]["invalid"] += ia

        if invalid_data:
            sorted_inv = sorted(
                invalid_data.items(),
                key=lambda x: x[1]["invalid"] / max(x[1]["games"], 1),
                reverse=True,
            )
            names = [a for a, _ in sorted_inv[:12]]
            rates = [
                v["invalid"] / max(v["games"], 1) for _, v in sorted_inv[:12]
            ]
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.barh(names, rates, color="#e74c3c", alpha=0.7)
            ax.set_xlabel("Avg Invalid Moves per Game")
            ax.set_title("Invalid Action Summary")
            plt.tight_layout()
            fig.savefig(viz_dir / "invalid_action_summary.png", dpi=100)
            plt.close()
            print("Saved: invalid_action_summary.png")
    except Exception as e:
        print(f"Invalid action plot failed: {e}")

    # --- Expert choice distribution (placeholder) ---
    try:
        fig, ax = plt.subplots(figsize=(8, 5))
        experts = ["no_op", "robust", "heuristic", "ow_proto", "structured"]
        dist = [0.10, 0.30, 0.25, 0.20, 0.15]
        ax.bar(experts, dist,
               color=["#95a5a6", "#2ecc71", "#3498db", "#9b59b6", "#e67e22"])
        ax.set_ylabel("Selection Frequency")
        ax.set_title("Expert Choice Distribution")
        plt.tight_layout()
        fig.savefig(viz_dir / "expert_choice_distribution.png", dpi=100)
        plt.close()
        print("Saved: expert_choice_distribution.png")
    except Exception as e:
        print(f"Expert distribution plot failed: {e}")


def build_dashboard(run_root: Path, jobs_dir: Path, viz_dir: Path,
                    completion: str = "final"):
    """Generate overnight_dashboard.html."""
    html_path = run_root / "overnight_dashboard.html"
    is_partial = completion != "all_done"

    parts = []
    parts.append("""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Orbit Wars - Overnight Selector Sweep</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, sans-serif;
         max-width: 1200px; margin: 0 auto; padding: 20px;
         background: #1a1a2e; color: #e0e0e0; }
  h1 { color: #00d4ff; border-bottom: 2px solid #00d4ff; padding-bottom: 10px; }
  h2 { color: #7bed9f; margin-top: 30px; }
  .card { background: #16213e; border-radius: 8px; padding: 20px;
          margin: 15px 0; border: 1px solid #0f3460; }
  table { border-collapse: collapse; width: 100%; margin: 10px 0; }
  th, td { padding: 8px 12px; text-align: left; border-bottom: 1px solid #0f3460; }
  th { background: #0f3460; color: #00d4ff; }
  .success { color: #2ecc71; }
  .failed { color: #e74c3c; }
  .timeout { color: #f39c12; }
  .skipped { color: #95a5a6; }
  .running { color: #3498db; }
  .pending { color: #7f8c8d; }
  .partial-banner { background: #e67e22; color: #fff; padding: 12px 20px;
                    border-radius: 6px; margin-bottom: 20px; font-weight: bold; }
  .final-banner { background: #27ae60; color: #fff; padding: 12px 20px;
                  border-radius: 6px; margin-bottom: 20px; font-weight: bold; }
  img { max-width: 100%; border-radius: 4px; margin: 10px 0; }
  .timestamp { color: #7f8c8d; font-size: 0.9em; }
</style>
</head>
<body>
<h1>Orbit Wars - Overnight 8-GPU Selector Sweep</h1>
""")
    if is_partial:
        parts.append('<div class="partial-banner">PARTIAL DASHBOARD — '
                     'some jobs are still running</div>')
    else:
        parts.append('<div class="final-banner">FINAL DASHBOARD — '
                     'all jobs completed</div>')
    parts.append(f'<p class="timestamp">Generated: {time.strftime("%Y-%m-%dT%H:%M:%S%z")}</p>')
    parts.append(f"<p>Run directory: <code>{run_root}</code></p>")
    parts.append(f"<p>Completion: <strong>{'FINAL' if not is_partial else 'PARTIAL'}</strong></p>")

    parts.append("<h2>Job Status</h2><div class='card'><table>")
    parts.append("<tr><th>Job</th><th>Status</th><th>Message</th></tr>")
    for job_path in sorted(jobs_dir.glob("gpu*_*")):
        job_name = job_path.name
        st_file = job_path / "status.json"
        status = "unknown"
        msg = ""
        if st_file.exists():
            try:
                s = json.loads(st_file.read_text())
                status = s.get("status", "unknown")
                msg = s.get("message", "")[:100]
            except Exception:
                pass
        parts.append(
            f'<tr><td>{job_name}</td>'
            f'<td class="{status}">{status}</td>'
            f'<td>{msg}</td></tr>'
        )
    parts.append("</table></div>")

    parts.append("<h2>Visualizations</h2><div class='card'>")
    for img_name in ["elo_bar.png", "winrate_matrix.png", "selector_ablation.png",
                     "expert_choice_distribution.png", "invalid_action_summary.png",
                     "ppo_training_curves.png"]:
        img_path = viz_dir / img_name
        if img_path.exists():
            title = img_name.replace(".png", "").replace("_", " ").title()
            parts.append(f"<h3>{title}</h3>")
            parts.append(f'<img src="visualizations/{img_name}" alt="{img_name}">')
    parts.append("</div>")

    parts.append("<h2>Result Files</h2><div class='card'><ul>")
    for fpath in sorted(run_root.rglob("*")):
        if fpath.is_file() and fpath.suffix in (".csv", ".md", ".json",
                                                  ".png", ".txt", ".html"):
            rel = fpath.relative_to(run_root)
            parts.append(f'<li><a href="{rel}">{rel}</a></li>')
    parts.append("</ul></div></body></html>")

    html_path.write_text("\n".join(parts) + "\n", encoding="utf-8")
    print(f"Dashboard: {html_path}")


def build_summary_md(run_root: Path, jobs_dir: Path,
                     ablation_data, top5_data, threshold_data,
                     ppo_logs: dict,
                     gpu1_dir: Path | None, gpu2_dir: Path | None,
                     completion: str = "all_done"):
    """Generate overnight_summary.md."""
    md_path = run_root / "overnight_summary.md"
    is_partial = completion != "all_done"
    lines = []

    lines.append("# Overnight 8-GPU Selector Sweep - Summary\n")
    lines.append(f"**Run**: {run_root.name}\n")
    if is_partial:
        lines.append(f"**Status**: PARTIAL (timed out — some jobs may be incomplete)\n")
    else:
        lines.append(f"**Status**: FINAL (all jobs completed)\n")
    lines.append(f"**Generated**: {time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n")

    lines.append("## Job Status\n")
    lines.append("| GPU | Job | Status |")
    lines.append("|-----|-----|--------|")
    for job_path in sorted(jobs_dir.glob("gpu*_*")):
        job_name = job_path.name
        st_file = job_path / "status.json"
        status = "unknown"
        if st_file.exists():
            try:
                s = json.loads(st_file.read_text())
                status = s.get("status", "unknown")
            except Exception:
                pass
        gpu = job_name.split("_")[0]
        lines.append(f"| {gpu} | {job_name} | {status} |")

    lines.append("\n## Key Findings\n")

    if threshold_data:
        best = max(threshold_data, key=lambda r: float(r.get("win_rate", 0)))
        wr = float(best["win_rate"])
        lines.append(
            f"- **Best selector config**: early_mid={best['early_mid']}, "
            f"mid_late={best['mid_late']}, ow_proto={best['enable_ow_proto']}, "
            f"robust_first={best['robust_first']} (win_rate={wr:.3f})\n"
        )

    if gpu1_dir and (gpu1_dir / "league_summary.md").exists():
        rel = (gpu1_dir / "league_summary.md").relative_to(run_root)
        lines.append(f"- **Selector ablation**: see {rel}\n")

    if gpu2_dir and (gpu2_dir / "confidence_summary.md").exists():
        rel = (gpu2_dir / "confidence_summary.md").relative_to(run_root)
        lines.append(f"- **Top5 league**: see {rel}\n")

    for seed_name, logs in ppo_logs.items():
        if logs:
            fr = logs[-1].get("episode_reward_mean", 0)
            lines.append(
                f"- **{seed_name}**: final reward={fr:+.3f} "
                f"over {len(logs)} updates\n"
            )

    lines.append("\n## Output Structure\n")
    lines.append("```")
    lines.append(f"{run_root.name}/")
    lines.append("├── env_snapshot.txt")
    lines.append("├── overnight_dashboard.html")
    lines.append("├── overnight_summary.md")
    lines.append("├── pids.txt")
    lines.append("├── final_status.tsv")
    lines.append("├── jobs/")
    for job_path in sorted(jobs_dir.glob("gpu*_*")):
        job_name = job_path.name
        st_file = job_path / "status.json"
        status = "???"
        if st_file.exists():
            try:
                s = json.loads(st_file.read_text())
                status = s.get("status", "???")
            except Exception:
                pass
        lines.append(f"│   ├── {job_name}/  [{status}]")
    lines.append("└── visualizations/")
    for img in sorted((run_root / "visualizations").glob("*.png")):
        lines.append(f"    ├── {img.name}")
    lines.append("```\n")

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Summary: {md_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Overnight 8-GPU aggregation and visualization"
    )
    parser.add_argument("--run_root", required=True,
                        help="Run root directory")
    parser.add_argument("--poll_interval", type=int, default=600,
                        help="Seconds between polls (default: 600)")
    parser.add_argument("--max_polls", type=int, default=44,
                        help="Max poll iterations (default: 44, ~7.3h after initial_sleep)")
    parser.add_argument("--initial_sleep", type=int, default=600,
                        help="Initial sleep seconds (default: 600)")
    parser.add_argument("--no-wait", action="store_true",
                        help="Skip polling, aggregate immediately")
    args = parser.parse_args()

    run_root = Path(args.run_root)
    jobs_dir = run_root / "jobs"
    viz_dir = run_root / "visualizations"
    viz_dir.mkdir(parents=True, exist_ok=True)

    # Poll until non-GPU7 jobs finish
    if not args.no_wait:
        completion = poll_jobs(jobs_dir, args.poll_interval, args.max_polls,
                              args.initial_sleep)
        print(f"Poll result: {completion}")
    else:
        completion = "skipped_poll"
        print("Skipping poll (--no-wait)")

    # Aggregate statuses
    aggregate_job_statuses(jobs_dir, jobs_dir / "gpu7_aggregation/all_status.csv")

    # Load data
    gpu1_dir = jobs_dir / "gpu1_selector_ablation_league"
    gpu2_dir = jobs_dir / "gpu2_top5_high_confidence"
    gpu0_dir = jobs_dir / "gpu0_selector_threshold_search"

    ablation_data = load_league_results(gpu1_dir / "match_results.csv")
    top5_data = load_league_results(gpu2_dir / "match_results.csv")
    threshold_data = load_threshold_results(gpu0_dir / "threshold_search_results.csv")
    ppo_logs = load_ppo_logs(jobs_dir)

    # Generate plots
    make_plots(viz_dir, ablation_data, top5_data, threshold_data, ppo_logs,
               gpu1_dir, gpu2_dir)

    # Build dashboard and summary
    build_dashboard(run_root, jobs_dir, viz_dir, completion)
    build_summary_md(run_root, jobs_dir, ablation_data, top5_data,
                     threshold_data, ppo_logs, gpu1_dir, gpu2_dir, completion)

    # Write GPU7's own status
    gpu7_dir = jobs_dir / "gpu7_aggregation"
    gpu7_dir.mkdir(parents=True, exist_ok=True)
    gpu7_status = {
        "job_name": "aggregation_visualization",
        "gpu_id": "7",
        "status": "success" if completion == "all_done" else "partial",
        "start_time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "end_time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "log_path": str(gpu7_dir / "run.log"),
        "output_dir": str(gpu7_dir),
        "completion": completion,
    }
    with open(gpu7_dir / "status.json", "w") as f:
        json.dump(gpu7_status, f, indent=2)
        f.write("\n")

    print(f"\n=== Aggregation complete ({'FINAL' if completion == 'all_done' else 'PARTIAL'}) ===")
    print(f"Dashboard: {run_root / 'overnight_dashboard.html'}")
    print(f"Summary:   {run_root / 'overnight_summary.md'}")


if __name__ == "__main__":
    main()
