"""G3 Quick Diagnostic — fast head-to-head matches with telemetry."""
import json, sys, time, importlib
from collections import defaultdict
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
GAMES = 3
OUT = "/mnt/afs/orbit_wars/results/g3_diagnostic"


def load_agent(module_path):
    mod = importlib.import_module(module_path)
    return wrap_agent(mod.agent, module_path)


def play(g3_fn, opp_fn):
    env = make("orbit_wars", debug=True)
    env.reset(2)
    for _ in range(500):
        s = env.state
        if s[0].get("status") == "DONE" and s[1].get("status") == "DONE":
            break
        cfg = env.configuration
        a0 = g3_fn(s[0]["observation"], cfg)
        a1 = opp_fn(s[1]["observation"], cfg)
        env.step([a0 if isinstance(a0, list) else [], a1 if isinstance(a1, list) else []])
    return {
        "r0": env.state[0].get("reward", 0),
        "r1": env.state[1].get("reward", 0),
        "g3_stats": g3_fn.get_stats(),
        "opp_stats": opp_fn.get_stats(),
    }


def main():
    from agents.g3_agent import agent, get_telemetry

    summary = {}
    t0 = time.time()
    game_n = 0
    total = len(OPPONENTS) * GAMES * 2

    for opp_name, opp_module in OPPONENTS:
        print(f"\n--- G3 vs {opp_name} ---")
        opp_fn = load_agent(opp_module)
        g3_safe = wrap_agent(agent, "g3_agent")

        results = []
        for i in range(GAMES):
            # G3 as p0
            g3_safe.reset_episode()
            opp_fn.reset_episode()
            r = play(g3_safe, opp_fn)
            game_n += 1
            results.append({"side": "p0", **r})
            wl = "WIN" if r["r0"] > 0 else ("LOSS" if r["r0"] < 0 else "DRAW")
            print(f"  [{game_n}/{total}] G3(p0) vs {opp_name}: {wl} inv={r['g3_stats']['total_dropped']}")

            # G3 as p1
            g3_safe.reset_episode()
            opp_fn.reset_episode()
            r2 = play(opp_fn, g3_safe)
            game_n += 1
            results.append({"side": "p1", "r0": r2["r1"], "r1": r2["r0"],
                           "g3_stats": r2["g3_stats"], "opp_stats": r2["opp_stats"]})
            wl = "WIN" if r2["r1"] > 0 else ("LOSS" if r2["r1"] < 0 else "DRAW")
            print(f"  [{game_n}/{total}] {opp_name}(p0) vs G3(p1): {wl} inv={r2['g3_stats']['total_dropped']}")

        wins = sum(1 for g in results if g["r0"] > 0)
        losses = sum(1 for g in results if g["r0"] < 0)
        draws = sum(1 for g in results if g["r0"] == 0)
        total_inv = sum(g["g3_stats"]["total_dropped"] for g in results)
        summary[opp_name] = {
            "wins": wins, "losses": losses, "draws": draws,
            "win_rate": wins / len(results),
            "total_g3_invalid": total_inv,
        }
        print(f"  => {wins}W/{losses}L/{draws}D ({wins/len(results):.1%}) invalid={total_inv}")

        # Progressive save
        import os
        os.makedirs(OUT, exist_ok=True)
        with open(f"{OUT}/summary.json", "w") as f:
            json.dump(summary, f, indent=2)

    # Final telemetry
    telem = get_telemetry()
    with open(f"{OUT}/telemetry.json", "w") as f:
        json.dump(telem, f, indent=2)

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.0f}s ({elapsed/60:.1f}min)")
    print(f"\n=== SUMMARY ===")
    for opp, s in summary.items():
        print(f"{opp:25s}: {s['wins']}W/{s['losses']}L/{s['draws']}D ({s['win_rate']:.1%}) inv={s['total_g3_invalid']}")
    print(f"\n=== TELEMETRY ===")
    print(f"empty_rate: {telem.get('empty_action_rate', '?'):.2%}")
    print(f"fallback_rate: {telem.get('fallback_rate', '?'):.2%}")
    for name, stats in sorted(telem.get("expert_breakdown", {}).items()):
        print(f"  {name:20s}: selected={stats['actions_selected']:4d} rate={stats['selection_rate']:.1%}")


if __name__ == "__main__":
    main()
