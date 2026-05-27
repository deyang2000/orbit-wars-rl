#!/usr/bin/env bash
set -euo pipefail
# ============================================================
# 34_eval_g3_router.sh — G3.1 Router Evaluation
#
# Head-to-head round robin evaluating g3_router against 8 opponents.
# 30 games per pair (15 each side), telemetry collection, ELO computation.
#
# Usage:
#   bash scripts/34_eval_g3_router.sh
#   DRY_RUN=1 bash scripts/34_eval_g3_router.sh
#   G3_ROUTER_CONFIG=configs/g3_router_default.yaml bash scripts/34_eval_g3_router.sh
#   GAMES=10 bash scripts/34_eval_g3_router.sh   # quick run
# ============================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

PYTHON_BIN="/mnt/afs/conda_envs/cci_env/bin/python"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

# --- Configuration ---
RUN_DIR="${RUN_DIR:-$PROJECT_ROOT/results/g3_router_eval}"
G3_ROUTER_CONFIG="${G3_ROUTER_CONFIG:-$PROJECT_ROOT/configs/g3_router_default.yaml}"
GAMES="${GAMES:-30}"
TIMEOUT_MINUTES="${TIMEOUT_MINUTES:-120}"
DEBUG="${DEBUG:-0}"

# --- Dry Run ---
if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "===== DRY RUN ====="
    echo "RUN_DIR:            $RUN_DIR"
    echo "G3_ROUTER_CONFIG:   $G3_ROUTER_CONFIG"
    echo "GAMES/pair:         $GAMES"
    echo "TIMEOUT_MINUTES:    $TIMEOUT_MINUTES"
    echo "PROJECT_ROOT:       $PROJECT_ROOT"
    echo ""
    echo "Agents (9): g3_router, g3_passthrough, marco_dg_v3, launch_safety,"
    echo "           lb1224, heuristic, robust, structured_baseline, random"
    echo ""
    echo "Total games: $((9 * 8 / 2 * GAMES))"
    exit 0
fi

# --- Setup ---
mkdir -p "$RUN_DIR"

echo "============================================"
echo "G3.1 Router Evaluation"
echo "============================================"
echo "Run dir:    $RUN_DIR"
echo "Config:     $G3_ROUTER_CONFIG"
echo "Games/pair: $GAMES"
echo "Timeout:    ${TIMEOUT_MINUTES}m"
echo "============================================"

# --- Phase 0: Preflight ---
echo ""
echo "--- Phase 0: Preflight ---"

"$PYTHON_BIN" -c "
import sys
sys.path.insert(0, '$PROJECT_ROOT')
sys.path.insert(0, '$PROJECT_ROOT/src')

# Test G3 router import
from agents.g3_router_agent import agent, get_router_summary
print('G3 router agent imported OK')

# Test all opponent agents import
opponents = [
    ('g3_passthrough', 'agents.g3_agent'),
    ('marco_dg_v3', 'agents.zoo.marco_dg_v3_agent'),
    ('launch_safety', 'agents.zoo.launch_safety_agent'),
    ('lb1224', 'agents.zoo.lb1224_agent'),
    ('heuristic', 'agents.zoo.heuristic_agent'),
    ('robust', 'agents.zoo.robust_agent'),
    ('structured_baseline', 'agents.structured_baseline_agent'),
    ('random', 'agents.random_agent'),
]
for name, mod_path in opponents:
    import importlib
    mod = importlib.import_module(mod_path)
    fn = getattr(mod, 'agent', None)
    assert fn is not None, f'{name}: no agent() function'
    print(f'  {name}: OK')
print('All agents imported OK')
" || {
    echo "ERROR: Import validation failed"
    exit 1
}

echo "Preflight OK"

# --- Phase 1: Run Evaluation ---
echo ""
echo "--- Phase 1: Head-to-Head Evaluation ---"

export G3_ROUTER_CONFIG="$G3_ROUTER_CONFIG"

timeout $((TIMEOUT_MINUTES * 60)) "$PYTHON_BIN" << 'PYEOF'
import json, os, sys, time
from collections import defaultdict
sys.path.insert(0, "/mnt/afs/orbit_wars")
sys.path.insert(0, "/mnt/afs/orbit_wars/src")

from kaggle_environments import make
from src.league.safe_agent import wrap_agent
import importlib

# --- Config ---
RUN_DIR = os.environ.get("RUN_DIR", "/mnt/afs/orbit_wars/results/g3_router_eval")
GAMES = int(os.environ.get("GAMES", "30"))
DEBUG = os.environ.get("DEBUG", "0") == "1"

# --- Agent specs ---
AGENTS = [
    ("g3_router", "agents.g3_router_agent"),
    ("g3_passthrough", "agents.g3_agent"),
    ("marco_dg_v3", "agents.zoo.marco_dg_v3_agent"),
    ("launch_safety", "agents.zoo.launch_safety_agent"),
    ("lb1224", "agents.zoo.lb1224_agent"),
    ("heuristic", "agents.zoo.heuristic_agent"),
    ("robust", "agents.zoo.robust_agent"),
    ("structured_baseline", "agents.structured_baseline_agent"),
    ("random", "agents.random_agent"),
]

def load_safe_agent(name, mod_path):
    mod = importlib.import_module(mod_path)
    return wrap_agent(mod.agent, name)

print("Loading agents...")
safe_agents = {}
for name, mod_path in AGENTS:
    safe_agents[name] = load_safe_agent(name, mod_path)
    print(f"  {name}: loaded")
print(f"Loaded {len(safe_agents)} agents")

# --- Game runner ---
def play_one_game(agent_a, agent_b, a_name, b_name, seed):
    """Play one game: agent_a as p0, agent_b as p1. Returns (reward0, reward1)."""
    env = make("orbit_wars", debug=True)
    env.reset(2)
    agent_a.reset_episode()
    agent_b.reset_episode()

    for _ in range(500):
        states = env.state
        if states[0].get("status") == "DONE" and states[1].get("status") == "DONE":
            break
        cfg = env.configuration
        a0 = agent_a(states[0]["observation"], cfg)
        a1 = agent_b(states[1]["observation"], cfg)
        env.step([a0 if isinstance(a0, list) else [],
                  a1 if isinstance(a1, list) else []])

    return env.state[0].get("reward", 0), env.state[1].get("reward", 0)


# --- Helper functions ---
def _save_results(run_dir, match_results, agent_stats):
    import json as _json
    with open(f"{run_dir}/match_results.json", "w") as f:
        _json.dump(match_results, f, indent=2)
    with open(f"{run_dir}/agent_stats.json", "w") as f:
        _json.dump(agent_stats, f, indent=2)
    with open(f"{run_dir}/match_results.csv", "w") as f:
        f.write("agent_a,agent_b,a_wins,b_wins,draws,games\n")
        for mr in match_results:
            f.write(f"{mr['agent_a']},{mr['agent_b']},{mr['a_wins']},{mr['b_wins']},{mr['draws']},{mr['games']}\n")


def _compute_elo(match_results, agent_names, base=1500, k=32):
    """Simple ELO computation from match results."""
    elo = {name: base for name in agent_names}
    for mr in match_results:
        a, b = mr["agent_a"], mr["agent_b"]
        games = mr["games"]
        a_wins = mr["a_wins"]
        b_wins = mr["b_wins"]
        for _ in range(games):
            ea = 1.0 / (1.0 + 10.0 ** ((elo[b] - elo[a]) / 400.0))
            eb = 1.0 - ea
            if a_wins > 0:
                sa, sb = 1.0, 0.0
                a_wins -= 1
            elif b_wins > 0:
                sa, sb = 0.0, 1.0
                b_wins -= 1
            else:
                sa, sb = 0.5, 0.5
            elo[a] += k * (sa - ea)
            elo[b] += k * (sb - eb)
    return dict(elo)


# --- Round robin ---
match_results = []
agent_stats = defaultdict(lambda: {"wins": 0, "losses": 0, "draws": 0,
                                     "invalid": 0, "games": 0})
total_pairs = len(AGENTS) * (len(AGENTS) - 1) // 2
total_games_all = total_pairs * GAMES
game_n = 0
t0 = time.time()

print(f"\nRunning {total_pairs} pairs x {GAMES} games = {total_games_all} total games")

for i in range(len(AGENTS)):
    for j in range(i + 1, len(AGENTS)):
        a_name, _ = AGENTS[i]
        b_name, _ = AGENTS[j]
        a_fn = safe_agents[a_name]
        b_fn = safe_agents[b_name]

        pair_wins = {a_name: 0, b_name: 0}
        pair_losses = {a_name: 0, b_name: 0}
        pair_draws = 0

        for g in range(GAMES):
            # Alternate sides
            if g < GAMES // 2:
                r0, r1 = play_one_game(a_fn, b_fn, a_name, b_name, g)
                w_name = a_name if r0 > 0 else (b_name if r1 > 0 else None)
                l_name = b_name if r0 > 0 else (a_name if r1 > 0 else None)
            else:
                r1, r0 = play_one_game(b_fn, a_fn, b_name, a_name, g)  # b as p0, a as p1
                w_name = a_name if r0 > 0 else (b_name if r1 > 0 else None)
                l_name = b_name if r0 > 0 else (a_name if r1 > 0 else None)

            game_n += 1

            if w_name is None:
                pair_draws += 1
                agent_stats[a_name]["draws"] += 1
                agent_stats[b_name]["draws"] += 1
            else:
                pair_wins[w_name] += 1
                pair_losses[l_name] += 1
                agent_stats[w_name]["wins"] += 1
                agent_stats[l_name]["losses"] += 1

            agent_stats[a_name]["games"] += 1
            agent_stats[b_name]["games"] += 1

            # Get invalid counts
            a_stats = a_fn.get_stats()
            b_stats = b_fn.get_stats()
            agent_stats[a_name]["invalid"] += a_stats.get("total_dropped", 0)
            agent_stats[b_name]["invalid"] += b_stats.get("total_dropped", 0)

        # Record pair result
        match_results.append({
            "agent_a": a_name, "agent_b": b_name,
            "a_wins": pair_wins[a_name], "b_wins": pair_wins[b_name],
            "draws": pair_draws, "games": GAMES,
        })

        # Progress
        elapsed = time.time() - t0
        rate = game_n / max(elapsed, 1)
        eta = (total_games_all - game_n) / max(rate, 1)
        print(f"  [{game_n}/{total_games_all}] {a_name} vs {b_name}: "
              f"{pair_wins[a_name]}-{pair_wins[b_name]}-{pair_draws} "
              f"({rate:.1f} g/s, ETA {eta:.0f}s)")

        # Progressive save
        _save_results(RUN_DIR, match_results, dict(agent_stats))

elapsed = time.time() - t0
print(f"\nDone in {elapsed:.0f}s ({elapsed/60:.1f}min)")

# --- Final save ---
_save_results(RUN_DIR, match_results, dict(agent_stats))

# --- ELO computation ---
print("\n--- Computing ELO ---")
elo = _compute_elo(match_results, [a[0] for a in AGENTS])
elo_sorted = sorted(elo.items(), key=lambda x: x[1], reverse=True)

print("\n=== ELO Rankings ===")
for rank, (name, rating) in enumerate(elo_sorted, 1):
    wr = agent_stats[name]["wins"] / max(agent_stats[name]["games"], 1)
    inv = agent_stats[name]["invalid"]
    print(f"  {rank:2d}. {name:25s} ELO={rating:7.1f}  WR={wr:.1%}  invalid={inv}")

with open(f"{RUN_DIR}/elo_ratings.csv", "w") as f:
    f.write("agent,elo\n")
    for name, rating in elo_sorted:
        f.write(f"{name},{rating:.1f}\n")

# --- Winrate matrix ---
print("\n--- Winrate Matrix ---")
agent_names = [a[0] for a in AGENTS]
matrix = {}
for name in agent_names:
    matrix[name] = {}
    for other in agent_names:
        matrix[name][other] = None

for mr in match_results:
    a, b = mr["agent_a"], mr["agent_b"]
    g = mr["games"]
    matrix[a][b] = mr["a_wins"] / g if g > 0 else 0
    matrix[b][a] = mr["b_wins"] / g if g > 0 else 0

with open(f"{RUN_DIR}/winrate_matrix.csv", "w") as f:
    f.write("," + ",".join(agent_names) + "\n")
    for a_name in agent_names:
        row = [a_name]
        for b_name in agent_names:
            if a_name == b_name:
                row.append("---")
            else:
                wr = matrix[a_name].get(b_name)
                row.append(f"{wr:.3f}" if wr is not None else "NA")
        f.write(",".join(row) + "\n")

# --- Invalid action summary ---
with open(f"{RUN_DIR}/invalid_action_summary.csv", "w") as f:
    f.write("agent,total_invalid\n")
    for name in agent_names:
        f.write(f"{name},{agent_stats[name]['invalid']}\n")

# --- G3 Router telemetry ---
print("\n--- G3 Router Telemetry ---")
try:
    from agents.g3_router_agent import get_router_summary
    router_summary = get_router_summary()

    with open(f"{RUN_DIR}/g3_router_telemetry.json", "w") as f:
        json.dump(router_summary, f, indent=2)

    lines = []
    lines.append("# G3.1 Router Telemetry")
    lines.append("")
    lines.append("## Routing")
    r = router_summary.get("router", {})
    lines.append(f"- Switch count: {r.get('switch_count', '?')}")
    lines.append(f"- Total steps: {r.get('total_steps', '?')}")
    lines.append("")
    lines.append("## Expert Distribution")
    lines.append("| Expert | Steps | Fraction |")
    lines.append("|--------|-------|----------|")
    dist = router_summary.get("expert_distribution", {})
    for name in ["marco_dg_v3", "launch_safety", "lb1224", "heuristic", "robust"]:
        d = dist.get(name, {})
        lines.append(f"| {name} | {d.get('steps', 0)} | {d.get('fraction', 0):.1%} |")
    lines.append("")
    lines.append("## Overrides")
    lines.append(f"- Total overrides: {router_summary.get('override_count', '?')}")
    lines.append(f"- Override rate: {router_summary.get('override_rate', 0):.2%}")
    lines.append(f"- Override types: {router_summary.get('override_type_distribution', {})}")
    lines.append("")
    lines.append("## No-op Respect")
    lines.append(f"- No-op respected: {router_summary.get('no_op_respected_count', '?')}")
    lines.append(f"- No-op rate: {router_summary.get('no_op_respected_rate', 0):.2%}")
    lines.append("")
    lines.append("## Fallback")
    lines.append(f"- Fallback count: {router_summary.get('fallback_count', '?')}")
    lines.append(f"- Fallback rate: {router_summary.get('fallback_rate', 0):.2%}")
    lines.append("")
    lines.append("## Expert Empty Responses")
    empty = router_summary.get("expert_empty_count", {})
    for name, count in sorted(empty.items(), key=lambda x: -x[1]):
        lines.append(f"- {name}: {count}")
    lines.append("")
    lines.append("## Expert Stats")
    for name, stats in sorted(router_summary.get("expert_stats", {}).items()):
        lines.append(f"- {name}: calls={stats.get('calls',0)} errors={stats.get('errors',0)} "
                     f"empty={stats.get('empty',0)} actions={stats.get('total_actions',0)}")

    with open(f"{RUN_DIR}/g3_router_telemetry.md", "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))

except Exception as e:
    print(f"WARNING: Could not get router telemetry: {e}")


# --- Summary report ---
print("\n--- Summary Report ---")
summary_lines = []
summary_lines.append("# G3.1 Router Evaluation Summary")
summary_lines.append("")
summary_lines.append(f"**Run**: {RUN_DIR}")
summary_lines.append(f"**Games/pair**: {GAMES}")
summary_lines.append(f"**Agents**: {len(AGENTS)}")
summary_lines.append("")

summary_lines.append("## ELO Rankings")
summary_lines.append("| Rank | Agent | ELO | Win Rate | Invalid |")
summary_lines.append("|------|-------|-----|----------|---------|")
for rank, (name, rating) in enumerate(elo_sorted, 1):
    wr = agent_stats[name]["wins"] / max(agent_stats[name]["games"], 1)
    inv = agent_stats[name]["invalid"]
    summary_lines.append(f"| {rank} | {name} | {rating:.1f} | {wr:.1%} | {inv} |")

summary_lines.append("")
summary_lines.append("## Key Questions")

g3_router_elo = elo.get("g3_router", 0)
g3_passthrough_elo = elo.get("g3_passthrough", 0)
marco_elo = elo.get("marco_dg_v3", 0)
heuristic_elo = elo.get("heuristic", 0)
robust_elo = elo.get("robust", 0)
launch_safety_elo = elo.get("launch_safety", 0)
lb1224_elo = elo.get("lb1224", 0)

summary_lines.append("")
summary_lines.append(f"1. g3_router vs original G3: "
                     f"{'PASS' if g3_router_elo > g3_passthrough_elo else 'FAIL'} "
                     f"(router={g3_router_elo:.0f} vs passthrough={g3_passthrough_elo:.0f})")

summary_lines.append(f"2. g3_router vs marco: "
                     f"{'PASS' if g3_router_elo > marco_elo * 0.8 else 'CLOSE' if g3_router_elo > marco_elo * 0.5 else 'FAR'} "
                     f"(router={g3_router_elo:.0f} vs marco={marco_elo:.0f})")

summary_lines.append(f"3. g3_router vs heuristic/robust: "
                     f"vs_heuristic={'PASS' if g3_router_elo > heuristic_elo else 'FAIL'} "
                     f"vs_robust={'PASS' if g3_router_elo > robust_elo else 'FAIL'}")

summary_lines.append(f"4. g3_router vs launch_safety/lb1224: "
                     f"vs_launch_safety={g3_router_elo - launch_safety_elo:.0f} "
                     f"vs_lb1224={g3_router_elo - lb1224_elo:.0f}")

summary_lines.append("")
summary_lines.append("## Verdict")

verdict = summary_lines
try:
    router_summary = get_router_summary()
    noop_rate = router_summary.get("no_op_respected_rate", 0)
    override_rate = router_summary.get("override_rate", 0)
    switch_count = router_summary.get("switch_count", 0)

    verdict.append(f"- No-op respect: {noop_rate:.2%} ({'reasonable' if noop_rate > 0 else 'CONCERN'} — >0 means we're respecting deliberate no-ops)")
    verdict.append(f"- Override rate: {override_rate:.2%} ({'reasonable (<10%)' if override_rate < 0.10 else 'too high'})")
    verdict.append(f"- Switch count: {switch_count} ({'reasonable (<15)' if switch_count < 15 else 'oscillation concern'})")

    if g3_router_elo > g3_passthrough_elo and g3_router_elo > heuristic_elo:
        verdict.append("- : READY for learned gate (G3.2)")
    elif g3_router_elo > g3_passthrough_elo:
        verdict.append("- : IMPROVEMENT over G3 but routing needs tuning before learned gate")
    else:
        verdict.append("- : NEEDS WORK — router not beating passthrough baseline")
except Exception:
    verdict.append("- (telemetry unavailable, cannot assess routing quality)")

with open(f"{RUN_DIR}/g3_router_eval_summary.md", "w") as f:
    f.write("\n".join(summary_lines))

print("\n".join(summary_lines))
print(f"\nResults saved to: {RUN_DIR}/")

print("Evaluation complete.")
PYEOF

echo ""
echo "============================================"
echo "G3.1 Router Evaluation Complete"
echo "============================================"
echo "Run dir:  $RUN_DIR"
echo "Results:"
echo "  $RUN_DIR/match_results.csv"
echo "  $RUN_DIR/elo_ratings.csv"
echo "  $RUN_DIR/winrate_matrix.csv"
echo "  $RUN_DIR/invalid_action_summary.csv"
echo "  $RUN_DIR/g3_router_telemetry.md"
echo "  $RUN_DIR/g3_router_eval_summary.md"
echo "============================================"
