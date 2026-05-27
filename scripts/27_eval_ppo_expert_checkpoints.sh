#!/usr/bin/env bash
# ===========================================================================
# 27_eval_ppo_expert_checkpoints.sh
# Evaluate the 3 overnight PPO Expert-ID checkpoints against 5 baselines.
#
# Agents evaluated:
#   ppo_expert_seed0       (ckpt_000800)
#   ppo_expert_seed1       (ckpt_000700)
#   ppo_expert_conservative (ckpt_000900)
#
# Baselines:
#   heuristic_agent, robust_agent, selector_agent, ow_proto_agent,
#   structured_baseline_agent
#
# 20 games/pair, safe wrapper, no replays.
# Output: $RUN_DIR/ppo_checkpoint_eval/
# ===========================================================================
set -euo pipefail

PROJECT_ROOT="/mnt/afs/orbit_wars"
RUN_DIR="${RUN_DIR:-/mnt/afs/orbit_wars/runs/overnight_8gpu_selector_20260526_024716}"
OUT_DIR="${RUN_DIR}/ppo_checkpoint_eval"
mkdir -p "${OUT_DIR}"

CONDA_PYTHON="/mnt/afs/conda_envs/cci_env/bin/python"
GAMES_PER_PAIR="${GAMES_PER_PAIR:-20}"
BASE_SEED="${BASE_SEED:-9000}"

echo "=== PPO Expert-ID Checkpoint Evaluation ==="
echo "Output: ${OUT_DIR}"
echo "Games per pair: ${GAMES_PER_PAIR}"
echo ""

exec "${CONDA_PYTHON}" -u - "$@" << 'PYEOF'
import csv
import json
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = "/mnt/afs/orbit_wars"
RUN_DIR = os.environ.get("RUN_DIR", f"{PROJECT_ROOT}/runs/overnight_8gpu_selector_20260526_024716")
OUT_DIR = Path(os.environ.get("OUT_DIR", f"{RUN_DIR}/ppo_checkpoint_eval"))
GAMES_PER_PAIR = int(os.environ.get("GAMES_PER_PAIR", "20"))
BASE_SEED = int(os.environ.get("BASE_SEED", "9000"))

sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, f"{PROJECT_ROOT}/src")
sys.path.insert(0, f"{PROJECT_ROOT}/agents")

OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Agent loading
# ---------------------------------------------------------------------------

def _make_expert_id_agent(checkpoint_path: str, name: str):
    """Create an Expert-ID PPO agent pointing to a specific checkpoint."""
    import numpy as np
    import torch
    from rl.features import candidate_feature_dim, encode_turn, global_feature_dim, self_feature_dim
    from rl.config import EnvConfig
    from src.rl.train_expert_id_ppo import ExpertSelectorPolicy
    from src.league.safe_agent import wrap_agent
    from rl.game_types import find_planet

    N_EXPERTS = 5
    env_cfg = EnvConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    policy = ExpertSelectorPolicy(
        self_dim=self_feature_dim(),
        candidate_dim=candidate_feature_dim(),
        global_dim=global_feature_dim(),
        candidate_count=env_cfg.candidate_count,
        hidden_size=128,
        n_experts=N_EXPERTS,
    ).to(device)

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    policy.load_state_dict(ckpt["policy"])
    policy.eval()

    from agents.zoo.robust_agent import agent as robust_fn
    from agents.zoo.heuristic_agent import agent as heuristic_fn
    from agents.zoo.ow_proto_agent import agent as ow_proto_fn
    from agents.structured_baseline_agent import agent as structured_fn
    experts = [
        None,
        wrap_agent(robust_fn, "robust"),
        wrap_agent(heuristic_fn, "heuristic"),
        wrap_agent(ow_proto_fn, "ow_proto"),
        wrap_agent(structured_fn, "structured"),
    ]

    def _agent(obs, config=None):
        try:
            batch = encode_turn(obs, env_cfg, env_index=0)
        except Exception:
            return []
        if not batch.contexts:
            return []
        n = batch.self_features.shape[0]
        with torch.inference_mode():
            expert_logits, _values = policy(
                torch.from_numpy(batch.self_features).to(device),
                torch.from_numpy(batch.candidate_features).to(device),
                torch.from_numpy(batch.global_features).to(device),
                torch.from_numpy(batch.candidate_mask).to(device).bool(),
            )
            expert_ids = expert_logits.argmax(dim=-1).cpu().numpy()

        moves = []
        for local_idx, ctx in enumerate(batch.contexts):
            eid = int(expert_ids[local_idx]) if local_idx < len(expert_ids) else 0
            eid = max(0, min(N_EXPERTS - 1, eid))
            if eid == 0 or experts[eid] is None:
                continue
            try:
                raw_moves = experts[eid](obs)
            except Exception:
                continue
            if not raw_moves:
                continue
            for move in raw_moves:
                if not isinstance(move, (list, tuple)) or len(move) < 3:
                    continue
                if int(move[0]) == ctx.source_id:
                    ships = int(move[2])
                    if ships <= 0:
                        continue
                    src_planet = find_planet(batch.state.planets, ctx.source_id)
                    if src_planet is None or src_planet.ships < ships:
                        continue
                    moves.append([ctx.source_id, float(move[1]), ships])
                    break
        return moves

    return wrap_agent(_agent, name)


def _load_baseline(name: str):
    """Load a baseline agent."""
    from src.league.safe_agent import wrap_agent
    if name == "heuristic_agent":
        from agents.zoo.heuristic_agent import agent as fn
        return wrap_agent(fn, "heuristic_agent")
    if name == "robust_agent":
        from agents.zoo.robust_agent import agent as fn
        return wrap_agent(fn, "robust_agent")
    if name == "selector_agent":
        from agents.selector_agent import agent as fn
        return fn  # already wrapped
    if name == "ow_proto_agent":
        from agents.zoo.ow_proto_agent import agent as fn
        return wrap_agent(fn, "ow_proto_agent")
    if name == "structured_baseline_agent":
        from agents.structured_baseline_agent import agent as fn
        return fn
    raise ValueError(f"Unknown baseline: {name}")


# ---------------------------------------------------------------------------
# Match runner
# ---------------------------------------------------------------------------

def run_match(agent_a_fn, agent_b_fn, seed: int) -> dict:
    """Run one game. Returns dict with winner info."""
    from kaggle_environments import make
    env = make("orbit_wars", configuration={"seed": seed, "randomSeed": seed}, debug=False)
    env.reset(num_agents=2)
    states = env.step([[], []])

    invalid_a = 0
    invalid_b = 0

    try:
        for _step in range(550):
            s0, s1 = states[0], states[1]
            status_a = s0.status if hasattr(s0, "status") else s0.get("status", "ACTIVE")
            status_b = s1.status if hasattr(s1, "status") else s1.get("status", "ACTIVE")
            if status_a != "ACTIVE" and status_b != "ACTIVE":
                break

            obs_a = s0.observation if hasattr(s0, "observation") else s0.get("observation", {})
            obs_b = s1.observation if hasattr(s1, "observation") else s1.get("observation", {})

            try:
                moves_a = agent_a_fn(obs_a) if status_a == "ACTIVE" else []
            except Exception:
                moves_a = []
            try:
                moves_b = agent_b_fn(obs_b) if status_b == "ACTIVE" else []
            except Exception:
                moves_b = []

            states = env.step([moves_a, moves_b])

            # Count invalid via safe agent stats
            if hasattr(agent_a_fn, 'get_stats'):
                st = agent_a_fn.get_stats()
                invalid_a = st.get("total_dropped", 0)
            if hasattr(agent_b_fn, 'get_stats'):
                st = agent_b_fn.get_stats()
                invalid_b = st.get("total_dropped", 0)
    except Exception:
        pass

    final = env.steps[-1] if env.steps else states
    r0 = float(getattr(final[0], "reward", 0) or 0)
    r1 = float(getattr(final[1], "reward", 0) or 0)

    if r0 > r1:
        winner = "agent_a"
    elif r1 > r0:
        winner = "agent_b"
    else:
        winner = "draw"

    return {
        "seed": seed, "winner": winner,
        "score_a": r0, "score_b": r1,
        "invalid_a": invalid_a, "invalid_b": invalid_b,
    }


# ---------------------------------------------------------------------------
# ELO computation (simple)
# ---------------------------------------------------------------------------

def compute_elo(match_results: list[dict]) -> dict[str, float]:
    """Compute ELO ratings from match results."""
    agents_set = set()
    for r in match_results:
        agents_set.add(r["agent_a"])
        agents_set.add(r["agent_b"])
    agents = sorted(agents_set)

    elo = {a: 1200.0 for a in agents}
    K = 32
    for r in match_results:
        a, b = r["agent_a"], r["agent_b"]
        ea = 1.0 / (1.0 + 10 ** ((elo[b] - elo[a]) / 400.0))
        eb = 1.0 - ea
        w = r["winner"]
        sa = 1.0 if w == "agent_a" else (0.5 if w == "draw" else 0.0)
        sb = 1.0 - sa
        elo[a] += K * (sa - ea)
        elo[b] += K * (sb - eb)
    return elo


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    jobs_dir = Path(RUN_DIR) / "jobs"

    # Define agents
    ppo_checkpoints = {
        "ppo_expert_seed0": str(jobs_dir / "gpu4_ppo_expert_id_seed0" / "expert_id_seed0" / "ckpt_000800.pt"),
        "ppo_expert_seed1": str(jobs_dir / "gpu5_ppo_expert_id_seed1" / "expert_id_seed1" / "ckpt_000700.pt"),
        "ppo_expert_conservative": str(jobs_dir / "gpu6_ppo_expert_id_conservative" / "expert_id_seed2" / "ckpt_000900.pt"),
    }

    # Verify checkpoints
    for name, ckpt in ppo_checkpoints.items():
        if not Path(ckpt).exists():
            print(f"ERROR: checkpoint not found for {name}: {ckpt}")
            sys.exit(1)
        print(f"[OK] {name}: {ckpt}")

    print("Loading agents...")
    agents = {}
    # Load PPO agents
    for name, ckpt in ppo_checkpoints.items():
        print(f"  Loading {name}...")
        agents[name] = _make_expert_id_agent(ckpt, name)

    # Load baselines
    baseline_names = [
        "heuristic_agent", "robust_agent", "selector_agent",
        "ow_proto_agent", "structured_baseline_agent",
    ]
    for name in baseline_names:
        print(f"  Loading {name}...")
        agents[name] = _load_baseline(name)

    agent_names = list(ppo_checkpoints.keys()) + baseline_names
    print(f"\nAgents ({len(agent_names)}): {', '.join(agent_names)}")

    # Generate match schedule: every pair, alternating sides
    match_results = []
    total_matches = 0
    max_matches = len(agent_names) * (len(agent_names) - 1) // 2 * GAMES_PER_PAIR

    seed_counter = BASE_SEED
    for i, aname in enumerate(agent_names):
        for j, bname in enumerate(agent_names):
            if j <= i:
                continue
            for g in range(GAMES_PER_PAIR):
                seed = seed_counter
                seed_counter += 1
                # Alternate sides
                if g % 2 == 0:
                    r = run_match(agents[aname], agents[bname], seed)
                    w = r["winner"]
                    total_matches += 1
                    match_results.append({
                        "agent_a": aname, "agent_b": bname,
                        "seed": seed, "winner": w,
                        "winner_name": aname if w == "agent_a" else (bname if w == "agent_b" else "draw"),
                        "score_a": r["score_a"], "score_b": r["score_b"],
                        "invalid_a": r["invalid_a"], "invalid_b": r["invalid_b"],
                    })
                else:
                    r = run_match(agents[bname], agents[aname], seed)
                    w = r["winner"]
                    total_matches += 1
                    # Flip sides: a is bname, b is aname
                    winner_flipped = bname if w == "agent_a" else (aname if w == "agent_b" else "draw")
                    match_results.append({
                        "agent_a": bname, "agent_b": aname,
                        "seed": seed, "winner": w,
                        "winner_name": winner_flipped,
                        "score_a": r["score_a"], "score_b": r["score_b"],
                        "invalid_a": r["invalid_a"], "invalid_b": r["invalid_b"],
                    })

                if total_matches % 20 == 0:
                    print(f"  [{total_matches}/{max_matches}] {aname} vs {bname} g{g}...")

    print(f"\nTotal matches: {total_matches}")

    # Write match_results.csv
    csv_path = OUT_DIR / "match_results.csv"
    with open(csv_path, "w", newline="") as f:
        keys = ["agent_a", "agent_b", "seed", "winner", "winner_name", "score_a", "score_b", "invalid_a", "invalid_b"]
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(match_results)
    print(f"Match results: {csv_path}")

    # Compute winrate matrix
    pairs = {}
    for r in match_results:
        key = (r["agent_a"], r["agent_b"])
        if key not in pairs:
            pairs[key] = {"wins_a": 0, "total": 0}
        pairs[key]["total"] += 1
        if r["winner"] == "agent_a":
            pairs[key]["wins_a"] += 1

    wr_csv = OUT_DIR / "winrate_matrix.csv"
    with open(wr_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([""] + agent_names)
        for a in agent_names:
            row = [a]
            for b in agent_names:
                if a == b:
                    row.append("-")
                else:
                    key = (a, b)
                    if key in pairs:
                        wr = pairs[key]["wins_a"] / max(pairs[key]["total"], 1) * 100
                        row.append(f"{wr:.1f}%")
                    else:
                        row.append("-")
            w.writerow(row)
    print(f"Winrate matrix: {wr_csv}")

    # Compute ELO
    elo = compute_elo(match_results)
    elo_csv = OUT_DIR / "elo_ratings.csv"
    with open(elo_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["agent", "elo"])
        for a, e in sorted(elo.items(), key=lambda x: -x[1]):
            w.writerow([a, f"{e:.1f}"])
    print(f"ELO ratings: {elo_csv}")

    # Build summary
    summary_path = OUT_DIR / "ppo_checkpoint_eval_summary.md"
    with open(summary_path, "w") as f:
        f.write("# PPO Expert-ID Checkpoint Evaluation\n\n")
        f.write(f"**Games per pair**: {GAMES_PER_PAIR}\n")
        f.write(f"**Total matches**: {total_matches}\n\n")

        f.write("## Checkpoints\n\n")
        for name, ckpt in ppo_checkpoints.items():
            f.write(f"- **{name}**: `{Path(ckpt).name}`\n")
        f.write("\n")

        f.write("## ELO Rankings\n\n")
        f.write("| Rank | Agent | ELO |\n")
        f.write("|------|-------|-----|\n")
        for rank, (a, e) in enumerate(sorted(elo.items(), key=lambda x: -x[1]), 1):
            f.write(f"| {rank} | {a} | {e:.1f} |\n")
        f.write("\n")

        f.write("## Key Findings\n\n")

        # PPO rankings vs baselines
        ppo_names = list(ppo_checkpoints.keys())
        ppo_elos = {n: elo.get(n, 1200) for n in ppo_names}
        best_ppo = max(ppo_elos, key=ppo_elos.get)

        f.write(f"- **Best PPO checkpoint**: {best_ppo} (ELO {ppo_elos[best_ppo]:.1f})\n")

        structured_elo = elo.get("structured_baseline_agent", 0)
        for n in ppo_names:
            beats = "Yes" if elo.get(n, 0) > structured_elo else "No"
            f.write(f"- {n} vs structured_baseline: ELO {elo.get(n, 1200):.1f} vs {structured_elo:.1f} → beats structured: **{beats}**\n")

        ow_elo = elo.get("ow_proto_agent", 0)
        for n in ppo_names:
            beats = "Yes" if elo.get(n, 0) > ow_elo else "No"
            f.write(f"- {n} vs ow_proto: ELO {elo.get(n, 1200):.1f} vs {ow_elo:.1f} → beats ow_proto: **{beats}**\n")

        selector_elo = elo.get("selector_agent", 0)
        for n in ppo_names:
            beats = "Yes" if elo.get(n, 0) > selector_elo else "No"
            f.write(f"- {n} vs selector: ELO {elo.get(n, 1200):.1f} vs {selector_elo:.1f} → beats selector: **{beats}**\n")

        f.write("\n## Pairwise Results\n\n")
        f.write("| Matchup | Agent A Wins | Agent B Wins | Draws | Win Rate A |\n")
        f.write("|---------|-------------|-------------|-------|------------|\n")
        for a in agent_names:
            for b in agent_names:
                if a >= b:
                    continue
                key = (a, b)
                total = pairs.get(key, {}).get("total", 0)
                if total == 0:
                    continue
                wins_a = pairs.get(key, {}).get("wins_a", 0)
                wins_b = total - wins_a
                wr_a = wins_a / total * 100
                f.write(f"| {a} vs {b} | {wins_a} | {wins_b} | 0 | {wr_a:.1f}% |\n")

    print(f"Summary: {summary_path}")

    # Print quick results
    print("\n=== ELO Rankings ===")
    for a, e in sorted(elo.items(), key=lambda x: -x[1]):
        marker = " <-- PPO" if a in ppo_names else ""
        print(f"  {a:40s} {e:7.1f}{marker}")

    print(f"\n=== Best PPO: {best_ppo} (ELO {ppo_elos[best_ppo]:.1f}) ===")
    print("Done.")


if __name__ == "__main__":
    main()
PYEOF
