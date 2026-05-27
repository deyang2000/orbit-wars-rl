#!/usr/bin/env python3
"""
29b_collect_full_pipeline.py — Aggregate all phase outputs into dashboard + summary.

Usage:
  python scripts/29b_collect_full_pipeline.py --run-dir RUN_DIR [--output-dir OUT_DIR]

Answers 8 mandatory questions:
  1. 当前最强 agent 是谁
  2. selector_v2 是否修复成功
  3. selector_v2 是否超过 selector_v1
  4. 新资源 agent 谁值得进入主力池
  5. best BC 是否超过 structured
  6. best BC 是否接近 selector/heuristic
  7. 明天推荐提交哪 3 个候选
  8. 哪些方向不值得继续
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path


def load_league_elo(league_dir: Path) -> dict[str, float]:
    """Load ELO from league elo_ratings.csv."""
    elo = {}
    p = league_dir / "elo_ratings.csv"
    if not p.exists():
        return elo
    with open(p) as f:
        for row in csv.DictReader(f):
            elo[row["agent"]] = float(row["elo"])
    return elo


def load_league_winrates(league_dir: Path) -> dict[str, dict[str, float]]:
    """Load winrate matrix."""
    wr = defaultdict(dict)
    p = league_dir / "winrate_matrix.csv"
    if not p.exists():
        return wr
    with open(p) as f:
        reader = csv.reader(f)
        headers = next(reader, [])
        agents = [h for h in headers[1:] if h]
        for row in reader:
            a = row[0]
            for i, v in enumerate(row[1:]):
                if i < len(agents) and v and v != "-":
                    try:
                        wr[a][agents[i]] = float(v.replace("%", ""))
                    except ValueError:
                        pass
    return wr


def load_bc_metrics(phase3_dir: Path) -> dict[str, dict]:
    """Load BC training metrics."""
    metrics = {}
    jobs_dir = phase3_dir / "jobs"
    if not jobs_dir.exists():
        return metrics
    for vdir in sorted(jobs_dir.iterdir()):
        if not vdir.is_dir():
            continue
        mf = vdir / "bc_metrics.json"
        if mf.exists():
            with open(mf) as f:
                metrics[vdir.name] = json.load(f)
    return metrics


def load_bc_eval(phase4_dir: Path) -> dict[str, dict]:
    """Load BC eval summary."""
    p = phase4_dir / "bc_eval_summary.json"
    if p.exists():
        with open(p) as f:
            return json.load(f)
    return {}


def load_phase_status(run_dir: Path) -> dict[str, str]:
    """Load all phase statuses."""
    status = {}
    for i in range(6):
        pd = run_dir / f"phase{i}_preflight" if i == 0 else run_dir / f"phase{i}_fix_and_wrap" if i == 1 else run_dir / f"phase{i}_league" if i == 2 else run_dir / f"phase{i}_bc" if i == 3 else run_dir / f"phase{i}_eval" if i == 4 else run_dir / f"phase{i}_report"
        sf = pd / "status.json"
        if sf.exists():
            with open(sf) as f:
                s = json.load(f)
                status[f"phase{i}"] = s.get("status", "?")
        else:
            status[f"phase{i}"] = "not_run"
    return status


def load_smoke_summary(phase1_dir: Path) -> dict:
    """Load Phase 1 smoke test summary."""
    p = phase1_dir / "smoke" / "smoke_summary.json"
    if p.exists():
        with open(p) as f:
            return json.load(f)
    return {}


def generate_dashboard(html_path: Path, ctx: dict):
    """Generate HTML dashboard."""
    status = ctx["status"]
    elo = ctx["elo"]
    bc_metrics = ctx["bc_metrics"]
    bc_eval = ctx["bc_eval"]
    smoke = ctx["smoke"]

    def status_class(s):
        if s == "success": return "success"
        if s in ("failed", "timeout"): return "failed"
        return "unknown"

    rows = "".join(
        f'<tr><td>Phase {i}</td><td class="{status_class(s)}">{s}</td></tr>'
        for i in ["0","1","2","3","4","5"]
        if (s := status.get(f"phase{i}", "?"))
    )

    elo_rows = "".join(
        f"<tr><td>{r+1}</td><td>{a}</td><td>{e:.1f}</td></tr>"
        for r, (a, e) in enumerate(sorted(elo.items(), key=lambda x: -x[1])[:18])
    )

    bc_rows = ""
    for vname, m in sorted(bc_metrics.items()):
        val_acc = m.get("best_val_acc", 0)
        ev = bc_eval.get(vname, {})
        avg_wr = sum(o["wr"] for o in ev.values()) / max(len(ev), 1) if ev else 0
        bc_rows += f"<tr><td>{vname}</td><td>{val_acc:.4f}</td><td>{avg_wr:.1f}%</td></tr>"

    questions = ctx.get("answers", "")
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Orbit Wars — Overnight Pipeline Dashboard</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, sans-serif;
         max-width: 1200px; margin: 0 auto; padding: 20px;
         background: #1a1a2e; color: #e0e0e0; }}
  h1 {{ color: #00d4ff; border-bottom: 2px solid #00d4ff; padding-bottom: 10px; }}
  h2 {{ color: #7bed9f; margin-top: 30px; }}
  .card {{ background: #16213e; border-radius: 8px; padding: 20px;
          margin: 15px 0; border: 1px solid #0f3460; }}
  table {{ border-collapse: collapse; width: 100%; margin: 10px 0; }}
  th, td {{ padding: 8px 12px; text-align: left; border-bottom: 1px solid #0f3460; }}
  th {{ background: #0f3460; color: #00d4ff; }}
  .success {{ color: #2ecc71; }}
  .failed {{ color: #e74c3c; }}
  .unknown {{ color: #f39c12; }}
  .answers {{ background: #0f3460; border-radius: 8px; padding: 20px; margin: 15px 0; }}
  .answers pre {{ white-space: pre-wrap; }}
  .timestamp {{ color: #7f8c8d; font-size: 0.9em; }}
</style>
</head>
<body>
<h1>Orbit Wars — Overnight Pipeline Dashboard</h1>
<p class="timestamp">Run: {ctx['run_dir']}</p>

<h2>Phase Status</h2>
<div class="card"><table>
<tr><th>Phase</th><th>Status</th></tr>
{rows}
</table></div>

<h2>League ELO Rankings</h2>
<div class="card"><table>
<tr><th>Rank</th><th>Agent</th><th>ELO</th></tr>
{elo_rows}
</table></div>

<h2>BC Training Results</h2>
<div class="card"><table>
<tr><th>Variant</th><th>Best Val Acc</th><th>Avg Win Rate</th></tr>
{bc_rows or '<tr><td colspan="3">No BC models trained</td></tr>'}
</table></div>

<h2>Key Findings</h2>
<div class="answers"><pre>{questions}</pre></div>
</body>
</html>"""
    html_path.write_text(html, encoding="utf-8")
    print(f"Dashboard: {html_path}")


def answer_questions(ctx: dict) -> str:
    """Generate answers to the 8 mandatory questions."""
    elo = ctx["elo"]
    bc_eval = ctx["bc_eval"]
    smoke = ctx["smoke"]
    lines = []

    # Q1: Strongest agent
    ranked = sorted(elo.items(), key=lambda x: -x[1])
    top3 = ranked[:3]
    lines.append("=" * 60)
    lines.append("1. 当前最强 agent 是谁")
    lines.append("=" * 60)
    for r, (a, e) in enumerate(top3, 1):
        lines.append(f"   {r}. {a} (ELO {e:.1f})")
    lines.append("")

    # Q2 & Q3: selector_v2 fixed?
    lines.append("=" * 60)
    lines.append("2. selector_v2 是否修复成功")
    lines.append("3. selector_v2 是否超过 selector_v1")
    lines.append("=" * 60)
    s2v_elo = elo.get("selector_v2", 0)
    s1v_elo = elo.get("selector", 0)
    he_elo = elo.get("heuristic", 0)

    s2v_wr_vs_he = 0
    if "selector_v2_vs_heuristic" in smoke:
        s2v_wr_vs_he = smoke["selector_v2_vs_heuristic"].get("wr_a", 0)

    if s2v_elo > 1200 and s2v_elo > s1v_elo:
        lines.append(f"   selector_v2 ELO {s2v_elo:.1f}, 超过 v1 ({s1v_elo:.1f}) — 修复成功")
    elif s2v_elo > 1200:
        lines.append(f"   selector_v2 ELO {s2v_elo:.1f}, 未超过 v1 ({s1v_elo:.1f}) — 部分修复")
    else:
        lines.append(f"   selector_v2 ELO {s2v_elo:.1f} — 仍然损坏，需要进一步修复")
    lines.append(f"   vs heuristic: wr={s2v_wr_vs_he:.0f}%")
    lines.append("")

    # Q4: New resource agents
    lines.append("=" * 60)
    lines.append("4. 新资源 agent 谁值得进入主力池")
    lines.append("=" * 60)
    new_agents = ["marco_dg_v3", "launch_safety", "v5_adaptive"]
    for na in new_agents:
        e = elo.get(na, 0)
        label = "推荐" if e > 1300 else ("观望" if e > 1100 else "不建议")
        lines.append(f"   {na}: ELO {e:.1f} — {label}")
    lines.append("")

    # Q5 & Q6: BC performance
    lines.append("=" * 60)
    lines.append("5. best BC 是否超过 structured")
    lines.append("6. best BC 是否接近 selector/heuristic")
    lines.append("=" * 60)
    structured_elo = elo.get("structured_baseline", 0)
    sel_elo = elo.get("selector", 0)
    best_bc_name = ""
    best_bc_avg_wr = 0
    for vname, opps in bc_eval.items():
        avg_wr = sum(o["wr"] for o in opps.values()) / max(len(opps), 1)
        if avg_wr > best_bc_avg_wr:
            best_bc_avg_wr = avg_wr
            best_bc_name = vname
    if best_bc_name:
        lines.append(f"   Best BC: {best_bc_name} (avg wr={best_bc_avg_wr:.1f}%)")
        vs_structured = bc_eval.get(best_bc_name, {}).get("structured_baseline_agent", {}).get("wr", 0)
        vs_selector = bc_eval.get(best_bc_name, {}).get("selector_agent", {}).get("wr", 0)
        vs_heuristic = bc_eval.get(best_bc_name, {}).get("zoo_heuristic_agent", {}).get("wr", 0)
        lines.append(f"   vs structured: {vs_structured:.0f}% {'OK' if vs_structured > 50 else 'FAIL'}")
        lines.append(f"   vs selector: {vs_selector:.0f}%")
        lines.append(f"   vs heuristic: {vs_heuristic:.0f}%")
    else:
        lines.append("   无 BC 模型可用")
    lines.append("")

    # Q7: Submission candidates
    lines.append("=" * 60)
    lines.append("7. 明天推荐提交哪 3 个候选")
    lines.append("=" * 60)
    candidates = []
    for a, e in ranked:
        if a in ("random", "ppo", "structured_baseline", "tactical_fleet",
                 "v25", "domination", "omega", "structured_public"):
            continue
        candidates.append(a)
        if len(candidates) >= 3:
            break
    for i, c in enumerate(candidates[:3], 1):
        lines.append(f"   {i}. {c} (ELO {elo.get(c, 0):.1f})")
    lines.append("")

    # Q8: Dead ends
    lines.append("=" * 60)
    lines.append("8. 哪些方向不值得继续")
    lines.append("=" * 60)
    dead = []
    for a, e in ranked:
        if e < 900:
            dead.append(f"{a} (ELO {e:.1f})")
    if dead:
        for d in dead[:5]:
            lines.append(f"   - {d}")
    else:
        lines.append("   所有 agent ELO >= 900")
    lines.append("")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    out_dir = Path(args.output_dir) if args.output_dir else run_dir / "phase5_report"
    out_dir.mkdir(parents=True, exist_ok=True)

    phase1_dir = run_dir / "phase1_fix_and_wrap"
    phase2_dir = run_dir / "phase2_league"
    phase3_dir = run_dir / "phase3_bc"
    phase4_dir = run_dir / "phase4_eval"

    ctx = {
        "run_dir": str(run_dir),
        "status": load_phase_status(run_dir),
        "elo": load_league_elo(phase2_dir),
        "smoke": load_smoke_summary(phase1_dir),
        "bc_metrics": load_bc_metrics(phase3_dir),
        "bc_eval": load_bc_eval(phase4_dir),
    }

    ctx["answers"] = answer_questions(ctx)

    # Write summary MD
    summary_md = out_dir / "overnight_summary.md"
    with open(summary_md, "w") as f:
        f.write(f"# Orbit Wars — Overnight Pipeline Summary\n\n")
        f.write(f"**Run**: {run_dir}\n\n")
        f.write("## Phase Status\n\n")
        for p, s in sorted(ctx["status"].items()):
            f.write(f"- {p}: {s}\n")
        f.write("\n## League ELO Rankings\n\n")
        ranked = sorted(ctx["elo"].items(), key=lambda x: -x[1])
        f.write("| Rank | Agent | ELO |\n|------|-------|-----|\n")
        for r, (a, e) in enumerate(ranked, 1):
            f.write(f"| {r} | {a} | {e:.1f} |\n")
        f.write("\n## BC Training\n\n")
        for vname, m in sorted(ctx["bc_metrics"].items()):
            f.write(f"- {vname}: best_val_acc={m.get('best_val_acc', 0):.4f}\n")
        f.write("\n## Key Findings\n\n")
        f.write(ctx["answers"])
    print(f"Summary: {summary_md}")

    # Generate dashboard HTML
    dashboard = out_dir / "dashboard.html"
    generate_dashboard(dashboard, ctx)

    # Also copy to run_dir root
    (run_dir / "overnight_summary.md").write_text(summary_md.read_text())
    (run_dir / "dashboard.html").write_text(dashboard.read_text())

    print(f"\nAnswers:\n{ctx['answers']}")


if __name__ == "__main__":
    main()
