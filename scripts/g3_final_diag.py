"""G3 Final Diagnostic — 3 games vs each opponent with passthrough enabled."""
import json, sys, time, importlib
sys.path.insert(0, "/mnt/afs/orbit_wars")
sys.path.insert(0, "/mnt/afs/orbit_wars/src")

from kaggle_environments import make
from src.league.safe_agent import wrap_agent

OPPONENTS = [
    ("marco_dg_v3", "agents.zoo.marco_dg_v3_agent"),
    ("launch_safety", "agents.zoo.launch_safety_agent"),
    ("lb1224", "agents.zoo.lb1224_agent"),
    ("heuristic", "agents.zoo.heuristic_agent"),
    ("robust", "agents.zoo.robust_agent"),
    ("random", "agents.random_agent"),
    ("structured_baseline", "agents.structured_baseline_agent"),
]
GAMES = 4  # 4 per side = 8 per opponent = 56 total


def load_agent(path):
    mod = importlib.import_module(path)
    return wrap_agent(mod.agent, path)


def main():
    from agents.g3_agent import agent, get_telemetry

    summary = {}
    t0 = time.time()
    game_n = 0
    total = len(OPPONENTS) * GAMES * 2

    for opp_name, opp_path in OPPONENTS:
        print(f"\n--- G3 vs {opp_name} ---")
        opp_fn = load_agent(opp_path)
        g3_fn = wrap_agent(agent, "g3")
        results = []

        for i in range(GAMES):
            for side in ["p0", "p1"]:
                game_n += 1
                env = make("orbit_wars", debug=True)
                env.reset(2)
                cfg = env.configuration
                g3_fn.reset_episode()
                opp_fn.reset_episode()

                r = 0
                for _ in range(500):
                    s = env.state
                    if s[0].get("status") == "DONE" and s[1].get("status") == "DONE":
                        break
                    if side == "p0":
                        a0 = g3_fn(s[0]["observation"], cfg)
                        a1 = opp_fn(s[1]["observation"], cfg)
                        env.step([a0 if a0 else [], a1 if a1 else []])
                        r = env.state[0].get("reward", 0)
                    else:
                        a0 = opp_fn(s[0]["observation"], cfg)
                        a1 = g3_fn(s[1]["observation"], cfg)
                        env.step([a0 if a0 else [], a1 if a1 else []])
                        r = env.state[1].get("reward", 0)

                wl = "WIN" if r > 0 else ("LOSS" if r < 0 else "DRAW")
                inv = g3_fn.get_stats()["total_dropped"]
                results.append({"side": side, "reward": r, "invalid": inv})
                elapsed = time.time() - t0
                print(f"  [{game_n}/{total}] {side}: {wl} inv={inv} ({elapsed:.0f}s)")

        wins = sum(1 for g in results if g["reward"] > 0)
        losses = sum(1 for g in results if g["reward"] < 0)
        draws = sum(1 for g in results if g["reward"] == 0)
        total_inv = sum(g["invalid"] for g in results)
        summary[opp_name] = {
            "W": wins, "L": losses, "D": draws,
            "wr": wins / len(results),
            "invalid": total_inv,
        }

        import os
        os.makedirs("/mnt/afs/orbit_wars/results/g3_diagnostic", exist_ok=True)
        with open("/mnt/afs/orbit_wars/results/g3_diagnostic/final_summary.json", "w") as f:
            json.dump(summary, f, indent=2)

    telem = get_telemetry()
    with open("/mnt/afs/orbit_wars/results/g3_diagnostic/final_telemetry.json", "w") as f:
        json.dump(telem, f, indent=2)

    elapsed = time.time() - t0
    print(f"\n=== FINAL RESULTS ({elapsed:.0f}s) ===")
    print(f"{'Opponent':25s} {'W':>3} {'L':>3} {'D':>3} {'WR':>7} {'Inv':>4}")
    print("-" * 55)
    for opp, s in summary.items():
        print(f"{opp:25s} {s['W']:3} {s['L']:3} {s['D']:3} {s['wr']:6.1%} {s['invalid']:4}")

    print(f"\nTelemetry:")
    print(f"  empty_rate: {telem.get('empty_action_rate', 0):.2%}")
    print(f"  fallback_rate: {telem.get('fallback_rate', 0):.2%}")
    print(f"  avg_actions: {telem.get('avg_actions_per_step', 0):.2f}")
    for name, s in sorted(telem.get("expert_breakdown", {}).items()):
        print(f"  {name:20s} selected={s['actions_selected']:4d} rate={s['selection_rate']:.1%}")


if __name__ == "__main__":
    main()
