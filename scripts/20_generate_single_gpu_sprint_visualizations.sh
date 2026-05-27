#!/bin/bash
#
# 20_generate_single_gpu_sprint_visualizations.sh
# Generate replays, plots, and dashboard for single-GPU sprint.
#
set -euo pipefail

PROJECT_ROOT="/mnt/afs/orbit_wars"
PYTHON="/mnt/afs/conda_envs/cci_env/bin/python"
RUN_DIR="${1:-/mnt/afs/orbit_wars/runs/single_gpu_sprint_latest}"

VIZ_DIR="${RUN_DIR}/visualizations"
PLOTS_DIR="${VIZ_DIR}/plots"
REPLAY_DIR="${VIZ_DIR}/replays"
EVAL_DIR="${RUN_DIR}/eval/league"

mkdir -p "${PLOTS_DIR}" "${REPLAY_DIR}"

echo "=== Single-GPU Sprint — Phase 6: Visualizations ==="

# ---- 1. Generate plots ----
"${PYTHON}" -u - <<PYEOF
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

RUN_DIR = Path("${RUN_DIR}")
PLOTS_DIR = Path("${PLOTS_DIR}")
EVAL_DIR = Path("${EVAL_DIR}")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
except ImportError:
    print("matplotlib not available, skipping plots")
    sys.exit(0)

plt.rcParams.update({'font.size': 10, 'figure.dpi': 120})

# ---- ELO bar chart ----
elo_file = EVAL_DIR / "elo_ratings.csv"
if elo_file.exists():
    agents = []
    elos = []
    with open(elo_file) as f:
        reader = csv.DictReader(f)
        for row in reader:
            agents.append(row["agent"])
            elos.append(float(row["elo"]))

    fig, ax = plt.subplots(figsize=(12, 6))
    colors = ["#2ecc71" if "bc_" in a or "selector" in a or "ppo" in a else "#3498db" for a in agents]
    ax.barh(agents[::-1], elos[::-1], color=colors[::-1])
    ax.set_xlabel("ELO Rating")
    ax.set_title("Sprint League — ELO Rankings")
    ax.axvline(x=1200, color="gray", linestyle="--", alpha=0.5, label="Baseline (1200)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "elo_bar.png")
    plt.close()
    print("  elo_bar.png")

# ---- Winrate matrix heatmap ----
matrix_file = EVAL_DIR / "winrate_matrix.csv"
if matrix_file.exists():
    agents = []
    data = []
    with open(matrix_file) as f:
        reader = csv.reader(f)
        header = next(reader)
        agents = header[1:]  # skip empty first cell
        for row in reader:
            vals = []
            for v in row[1:]:
                try:
                    vals.append(float(v.strip('%')))
                except ValueError:
                    vals.append(np.nan)
            data.append(vals)

    data = np.array(data, dtype=float)
    mask = np.isnan(data)

    fig, ax = plt.subplots(figsize=(max(10, len(agents)*0.8), max(8, len(agents)*0.7)))
    im = ax.imshow(data, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")

    ax.set_xticks(range(len(agents)))
    ax.set_yticks(range(len(agents)))
    ax.set_xticklabels(agents, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(agents, fontsize=8)
    ax.set_title("Winrate Matrix (%)")

    for i in range(len(agents)):
        for j in range(len(agents)):
            if not mask[i, j]:
                text_color = "white" if data[i, j] < 30 or data[i, j] > 70 else "black"
                ax.text(j, i, f"{data[i, j]:.0f}", ha="center", va="center", fontsize=7, color=text_color)

    plt.colorbar(im, ax=ax, shrink=0.8)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "winrate_matrix.png")
    plt.close()
    print("  winrate_matrix.png")

# ---- Invalid action summary ----
inv_file = EVAL_DIR / "invalid_action_summary.csv"
if inv_file.exists():
    agents = []
    inv_counts = []
    with open(inv_file) as f:
        reader = csv.DictReader(f)
        for row in reader:
            agents.append(row["agent"])
            inv_counts.append(int(row.get("total_invalid_moves", 0)))

    if any(inv_counts):
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(agents, inv_counts)
        ax.set_ylabel("Invalid Moves (filtered by safe wrapper)")
        ax.set_title("Invalid Moves per Agent")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / "invalid_action_summary.png")
        plt.close()
        print("  invalid_action_summary.png")

# ---- BC training curves ----
for bc_name in ["bc_robust", "bc_heuristic", "bc_top2", "bc_top3"]:
    metrics_file = RUN_DIR / "jobs" / bc_name / "bc_metrics.json"
    if metrics_file.exists():
        with open(metrics_file) as f:
            metrics = json.load(f)
        history = metrics.get("history", [])
        if history:
            epochs = [h["epoch"] for h in history]
            train_acc = [h["train_acc"] for h in history]
            val_acc = [h["val_acc"] for h in history]
            train_loss = [h["train_loss"] for h in history]
            val_loss = [h["val_loss"] for h in history]

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
            ax1.plot(epochs, train_acc, label="train", marker=".")
            ax1.plot(epochs, val_acc, label="val", marker=".")
            ax1.set_xlabel("Epoch")
            ax1.set_ylabel("Accuracy")
            ax1.set_title(f"{bc_name} — Accuracy")
            ax1.legend()

            ax2.plot(epochs, train_loss, label="train", marker=".")
            ax2.plot(epochs, val_loss, label="val", marker=".")
            ax2.set_xlabel("Epoch")
            ax2.set_ylabel("Loss")
            ax2.set_title(f"{bc_name} — Loss")
            ax2.legend()

            plt.tight_layout()
            plt.savefig(PLOTS_DIR / f"{bc_name}_training_curves.png")
            plt.close()
            print(f"  {bc_name}_training_curves.png")

print("Plots done: " + str(list(PLOTS_DIR.glob("*.png"))))
PYEOF

# ---- 2. Generate replay HTML for key matchups ----
echo ""
echo "--- Generating replays ---"

"${PYTHON}" -u - <<PYEOF
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path("${PROJECT_ROOT}")
RUN_DIR = Path("${RUN_DIR}")
REPLAY_DIR = Path("${REPLAY_DIR}")
EVAL_DIR = Path("${EVAL_DIR}")

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "agents"))

from kaggle_environments import make
from src.league.safe_agent import wrap_agent

def load_agent(name):
    if name == "structured_baseline" or name == "structured_baseline_agent":
        from agents.structured_baseline_agent import agent as fn
        return fn
    if name == "random" or name == "random_agent":
        from agents.random_agent import agent as fn
        return fn
    zoo_map = {
        "heuristic": "agents.zoo.heuristic_agent",
        "robust": "agents.zoo.robust_agent",
        "heuristic_agent": "agents.zoo.heuristic_agent",
        "robust_agent": "agents.zoo.robust_agent",
    }
    for key, mod_name in zoo_map.items():
        if key in name:
            mod = __import__(mod_name, fromlist=["agent"])
            return mod.agent
    return None

def record_replay(agent_a_name, agent_b_name, filename, seed=42):
    fn_a = load_agent(agent_a_name)
    fn_b = load_agent(agent_b_name)

    if fn_a is None or fn_b is None:
        print(f"  SKIP {filename}: agent not found")
        return

    safe_a = wrap_agent(fn_a, agent_a_name)
    safe_b = wrap_agent(fn_b, agent_b_name)

    env = make("orbit_wars", configuration={"seed": seed, "randomSeed": seed}, debug=True)
    env.reset(num_agents=2)
    states = env.step([[], []])

    for step in range(500):
        s0 = states[0]
        s1 = states[1]
        status_a = s0.status if hasattr(s0, "status") else s0.get("status", "ACTIVE")
        status_b = s1.status if hasattr(s1, "status") else s1.get("status", "ACTIVE")
        if status_a != "ACTIVE" or status_b != "ACTIVE":
            break
        obs_a = s0.observation if hasattr(s0, "observation") else s0.get("observation", {})
        obs_b = s1.observation if hasattr(s1, "observation") else s1.get("observation", {})
        try:
            moves_a = safe_a(obs_a)
        except Exception:
            moves_a = []
        try:
            moves_b = safe_b(obs_b)
        except Exception:
            moves_b = []
        states = env.step([moves_a, moves_b])

    html = env.render(mode="html")
    out = REPLAY_DIR / filename
    out.write_text(html, encoding="utf-8")
    final = env.steps[-1] if env.steps else [states[0], states[1]]
    r0 = float(getattr(final[0], "reward", 0) or 0)
    r1 = float(getattr(final[1], "reward", 0) or 0)
    winner = agent_a_name if r0 > r1 else (agent_b_name if r1 > r0 else "draw")
    print(f"  {filename}: winner={winner} steps={len(env.steps)}")

# Key matchups
replays = [
    ("robust", "heuristic", "robust_vs_heuristic.html", 42),
    ("robust", "structured_baseline", "robust_vs_baseline.html", 42),
    ("heuristic", "structured_baseline", "heuristic_vs_baseline.html", 42),
]

# Find best learning agent and record vs robust and baseline
EVAL_DIR_LOCAL = Path("${EVAL_DIR}")
elo_file = EVAL_DIR_LOCAL / "elo_ratings.csv"
best_learning = None
if elo_file.exists():
    import csv
    learning_elos = []
    with open(elo_file) as f:
        for row in csv.DictReader(f):
            name = row["agent"]
            elo = float(row["elo"])
            if "bc_" in name or "selector" in name or "ppo" in name:
                learning_elos.append((name, elo))
    if learning_elos:
        learning_elos.sort(key=lambda x: -x[1])
        best_learning = learning_elos[0][0]
        print(f"  Best learning agent: {best_learning} ({learning_elos[0][1]:.0f} ELO)")

if best_learning:
    replays.append((best_learning, "structured_baseline", "best_learning_vs_baseline.html", 42))
    replays.append((best_learning, "robust", "best_learning_vs_robust.html", 42))

for a, b, fname, seed in replays:
    record_replay(a, b, fname, seed)

print(f"Replays done: {list(REPLAY_DIR.glob('*.html'))}")
PYEOF

# ---- 3. Dashboard ----
DASHBOARD="${VIZ_DIR}/dashboard.html"

cat > "${DASHBOARD}" << HTEOF
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Sprint League Dashboard — $(date +%Y%m%d_%H%M%S)</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', system-ui, sans-serif; max-width: 1200px; margin: 0 auto; padding: 20px; background: #f8f9fa; color: #212529; }
  h1 { border-bottom: 3px solid #3498db; padding-bottom: 10px; }
  h2 { color: #2c3e50; margin-top: 30px; }
  table { border-collapse: collapse; width: 100%; margin: 10px 0; }
  th, td { border: 1px solid #dee2e6; padding: 8px 12px; text-align: left; }
  th { background: #e9ecef; }
  img { max-width: 100%; height: auto; border: 1px solid #dee2e6; border-radius: 4px; margin: 10px 0; }
  .badge { display: inline-block; padding: 2px 8px; border-radius: 4px; font-size: 0.85em; }
  .badge-success { background: #d4edda; color: #155724; }
  .badge-warning { background: #fff3cd; color: #856404; }
  .badge-danger { background: #f8d7da; color: #721c24; }
  .replay-link { color: #3498db; text-decoration: none; }
  .replay-link:hover { text-decoration: underline; }
</style>
</head>
<body>
<h1>Orbit Wars — Single-GPU Sprint Dashboard</h1>

<p><strong>Run dir:</strong> ${RUN_DIR}</p>
<p><strong>Date:</strong> $(date)</p>
<p><strong>Host:</strong> $(hostname)</p>
<p><strong>GPU:</strong> $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo "N/A")</p>

<h2>Environment</h2>
<pre>$(cat "${RUN_DIR}/environment_check.txt" 2>/dev/null || echo "N/A")</pre>

<h2>ELO Rankings</h2>
<img src="plots/elo_bar.png" alt="ELO Rankings" onerror="this.style.display='none'">

<h2>Winrate Matrix</h2>
<img src="plots/winrate_matrix.png" alt="Winrate Matrix" onerror="this.style.display='none'">

<h2>League Summary</h2>
<pre>$(cat "${EVAL_DIR}/league_summary.md" 2>/dev/null | head -100 || echo "N/A")</pre>

<h2>Training Curves</h2>
$(for bc in bc_robust bc_heuristic bc_top2 bc_top3; do
    echo "<h3>${bc}</h3>"
    echo "<img src=\"plots/${bc}_training_curves.png\" alt=\"${bc} curves\" onerror=\"this.style.display='none'\">"
done)

<h2>Invalid Actions</h2>
<img src="plots/invalid_action_summary.png" alt="Invalid Actions" onerror="this.style.display='none'">

<h2>Replays</h2>
<ul>
$(for replay in $(ls "${REPLAY_DIR}"/*.html 2>/dev/null); do
    fname=$(basename "${replay}")
    echo "<li><a class=\"replay-link\" href=\"replays/${fname}\">${fname}</a></li>"
done)
</ul>

<h2>Training Job Status</h2>
<table>
<tr><th>Job</th><th>Status</th><th>Best Val Acc</th><th>Checkpoint</th></tr>
$(for job_dir in "${JOBS_DIR}"/*/; do
    job_name=$(basename "${job_dir}")
    status_json="${job_dir}/status.json"
    if [ -f "${status_json}" ]; then
        status=$(python3 -c "import json; print(json.load(open('${status_json}')).get('status','unknown'))" 2>/dev/null || echo "unknown")
        acc=$(python3 -c "import json; print(json.load(open('${status_json}')).get('best_val_acc','N/A'))" 2>/dev/null || echo "N/A")
        ckpt=$(python3 -c "import json; print(json.load(open('${status_json}')).get('checkpoint_path','N/A'))" 2>/dev/null || echo "N/A")
    else
        status="no_status"
        acc="N/A"
        ckpt="N/A"
    fi
    case "\${status}" in
        success) badge="badge-success" ;;
        failed) badge="badge-danger" ;;
        skipped) badge="badge-warning" ;;
        *) badge="" ;;
    esac
    echo "<tr><td>\${job_name}</td><td><span class=\"badge \${badge}\">\${status}</span></td><td>\${acc}</td><td>\${ckpt}</td></tr>"
done)
</table>

<h2>Key Conclusions</h2>
<pre>$(cat "${RUN_DIR}/single_gpu_sprint_summary.md" 2>/dev/null || echo "Summary pending...")</pre>

<p style="margin-top: 40px; color: #6c757d; font-size: 0.9em;">
Generated by scripts/20_generate_single_gpu_sprint_visualizations.sh
</p>
</body>
</html>
HTEOF

echo ""
echo "=== Phase 6 complete ==="
echo "Dashboard: ${DASHBOARD}"
echo "Plots:     ${PLOTS_DIR}"
echo "Replays:   ${REPLAY_DIR}"
