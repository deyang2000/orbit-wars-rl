"""
Orbit Wars — BC Agent Evaluator

Runs the BC agent against a specified opponent and reports results.
"""

from __future__ import annotations
import os as _os
from pathlib import Path as _Path
_ORBIT_WARS_ROOT = _os.environ.get("ORBIT_WARS_ROOT", "")
if not _ORBIT_WARS_ROOT:
    _p = _Path(__file__).resolve().parent
    for _ in range(10):
        if (_p / "CLAUDE.md").exists():
            _ORBIT_WARS_ROOT = str(_p)
            break
        _p = _p.parent
    if not _ORBIT_WARS_ROOT:
        _ORBIT_WARS_ROOT = _os.getcwd()

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

_ORBIT_WARS_ROOT = _os.environ.get("ORBIT_WARS_ROOT", str(_Path(__file__).resolve().parent.parent))
if _ORBIT_WARS_ROOT not in sys.path:
    sys.path.insert(0, _ORBIT_WARS_ROOT)
if f"{_ORBIT_WARS_ROOT}/agents" not in sys.path:
    sys.path.insert(0, f"{_ORBIT_WARS_ROOT}/agents")


def eval_bc(
    checkpoint_path: str,
    episodes: int = 10,
    seed: int = 42,
    opponent: str = "random",
    output_dir: str = "",
) -> dict[str, Any]:
    if not output_dir:
        output_dir = os.path.join(_ORBIT_WARS_ROOT, "results/traces")
    from kaggle_environments import make
    from bc_agent import make_bc_agent

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load BC agent
    try:
        bc_agent_fn = make_bc_agent(checkpoint_path)
        print(f"BC agent loaded from {checkpoint_path}")
    except Exception as e:
        print(f"ERROR loading BC agent: {e}")
        return {"error": str(e)}

    # Load opponent
    if opponent == "random":
        opp_agent = "random"
    elif opponent == "structured_baseline":
        from structured_baseline_agent import agent as opp_agent
    else:
        try:
            import importlib
            mod = importlib.import_module(opponent)
            opp_agent = mod.agent
        except Exception as e:
            print(f"ERROR loading opponent '{opponent}': {e}")
            return {"error": str(e)}

    results = []

    for ep in range(episodes):
        ep_seed = seed + ep
        t0 = time.time()

        try:
            env = make("orbit_wars", configuration={"seed": ep_seed, "episodeSteps": 500}, debug=False)
            env.run([bc_agent_fn, opp_agent])

            final = env.steps[-1]
            p0 = final[0]
            p1 = final[1]
            rew0 = float(p0.reward or 0)
            rew1 = float(p1.reward or 0)

            if rew0 > rew1:
                outcome = "win"
            elif rew0 < rew1:
                outcome = "loss"
            else:
                outcome = "draw"

            elapsed = time.time() - t0
            result = {
                "episode": ep,
                "seed": ep_seed,
                "steps": len(env.steps) - 1,
                "bc_reward": rew0,
                "opponent_reward": rew1,
                "outcome": outcome,
                "elapsed_sec": round(elapsed, 2),
            }
            results.append(result)
            print(f"  ep {ep:3d}  seed={ep_seed:4d}  {outcome:4s}  "
                  f"bc={rew0:6.1f}  opp={rew1:6.1f}  steps={result['steps']:3d}  time={elapsed:.1f}s")

        except Exception as e:
            print(f"  ep {ep:3d}  seed={ep_seed:4d}  ERROR: {e}")
            results.append({"episode": ep, "seed": ep_seed, "error": str(e)})

    # Summary
    completed = [r for r in results if "error" not in r]
    wins = sum(1 for r in completed if r["outcome"] == "win")
    losses = sum(1 for r in completed if r["outcome"] == "loss")
    draws = sum(1 for r in completed if r["outcome"] == "draw")

    summary = {
        "checkpoint": checkpoint_path,
        "opponent": opponent,
        "episodes": episodes,
        "completed": len(completed),
        "errors": len(results) - len(completed),
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "win_rate": round(wins / len(completed), 4) if completed else 0.0,
        "avg_bc_reward": round(sum(r["bc_reward"] for r in completed) / len(completed), 1) if completed else 0,
        "avg_steps": round(sum(r["steps"] for r in completed) / len(completed), 1) if completed else 0,
    }

    summary_path = output_path / "bc_eval_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")

    print(f"\n=== BC Eval Summary ===")
    print(f"Win Rate: {summary['win_rate']:.2%} ({wins}W/{losses}L/{draws}D)")
    print(f"Avg BC Reward: {summary['avg_bc_reward']:.1f}")
    print(f"Avg Steps: {summary['avg_steps']:.1f}")
    print(f"Summary: {summary_path}")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate BC agent against opponent")
    parser.add_argument("--checkpoint", dest="checkpoint_path",
                        default="checkpoints/bc/bc_best.pt")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--opponent", default="random")
    parser.add_argument("--output_dir", default="results/traces")
    args = parser.parse_args()
    eval_bc(**vars(args))


if __name__ == "__main__":
    main()
