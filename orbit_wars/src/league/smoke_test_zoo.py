"""
Orbit Wars — Agent Zoo Smoke Test (updated)

Runs each zoo agent vs random in raw and safe modes.
Outputs: results/agent_zoo/smoke_test_raw.csv, results/agent_zoo/smoke_test_safe.csv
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

import csv
import importlib
import inspect
import os
import sys
import time
from pathlib import Path

_ORBIT_WARS_ROOT = _os.environ.get("ORBIT_WARS_ROOT", str(_Path(__file__).resolve().parent.parent))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, f"{PROJECT_ROOT}/agents")
sys.path.insert(0, f"{PROJECT_ROOT}/src")

from kaggle_environments import make
from src.league.safe_agent import wrap_agent

N_GAMES = int(os.environ.get("SMOKE_N_GAMES", "3"))
RESULTS_DIR = Path(PROJECT_ROOT) / "results" / "agent_zoo"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

ZOO_AGENTS = [
    ("agents.zoo.ow_proto_agent", "ow_proto"),
    ("agents.zoo.structured_public_agent", "structured_public"),
    ("agents.zoo.robust_agent", "robust"),
    ("agents.zoo.domination_agent", "domination"),
    ("agents.zoo.heuristic_agent", "heuristic"),
    ("agents.zoo.omega_agent", "omega"),
]

SEEDS = [42, 123, 456, 789, 101112, 131415, 161718, 192021, 222324, 252627]


def _load_agent_fn(module_name: str):
    mod = importlib.import_module(module_name)
    fn = getattr(mod, "agent", None)
    if fn is None:
        raise AttributeError(f"No agent() function in {module_name}")
    sig = inspect.signature(fn)
    param_names = list(sig.parameters.keys())

    def call_agent(obs, config=None):
        if "configuration" in param_names:
            return fn(obs, config)
        elif "config" in param_names:
            return fn(obs, config)
        elif "observation" in param_names:
            return fn(obs, config)
        else:
            return fn(obs)
    return fn, call_agent


def _validate_moves(moves, planets, player) -> dict:
    info = {"valid": True, "invalid_count": 0}
    if not isinstance(moves, list):
        return {"valid": False, "invalid_count": 1}
    planet_ids = {p[0] for p in planets}
    my_ids = {p[0] for p in planets if p[1] == player}
    for move in moves:
        if not isinstance(move, (list, tuple)) or len(move) != 3:
            info["invalid_count"] += 1
            continue
        src_id, angle, ships = move
        if src_id not in my_ids:
            info["invalid_count"] += 1
            continue
        if not isinstance(ships, (int, float)) or ships <= 0:
            info["invalid_count"] += 1
    if info["invalid_count"] > 0:
        info["valid"] = False
    return info


def _run_match(call_agent, seed: int, use_safe: bool = False) -> dict:
    env = make("orbit_wars", configuration={"seed": seed, "randomSeed": seed}, debug=False)
    env.reset(num_agents=2)
    states = env.step([[], []])

    total_invalid = 0
    crashed = False
    crash_reason = ""
    agent_fn = wrap_agent(call_agent, "test") if use_safe else call_agent

    for _step_idx in range(500):
        player_state = states[0]
        obs = (player_state.get("observation") if isinstance(player_state, dict)
               else getattr(player_state, "observation", {}))
        status = (player_state.get("status") if isinstance(player_state, dict)
                  else getattr(player_state, "status", "ACTIVE"))
        if status != "ACTIVE":
            break

        try:
            moves = agent_fn(obs) if use_safe else call_agent(obs)
        except Exception as e:
            crashed = True
            crash_reason = str(e)
            moves = []

        raw_planets = obs.get("planets", []) if isinstance(obs, dict) else getattr(obs, "planets", [])
        player = obs.get("player", 0) if isinstance(obs, dict) else getattr(obs, "player", 0)
        v = _validate_moves(moves, raw_planets, player)
        total_invalid += v["invalid_count"]

        try:
            states = env.step([moves, []])
        except Exception as e:
            crashed = True
            crash_reason = f"env.step: {e}"
            break

    final_states = env.steps[-1] if env.steps else [states[0], states[1]]
    p0r = _reward(final_states[0])
    p1r = _reward(final_states[1])
    if p0r > p1r:
        winner = "agent"
    elif p1r > p0r:
        winner = "random"
    else:
        winner = "draw"

    return {
        "crashed": crashed, "crash_reason": crash_reason,
        "valid_moves": total_invalid == 0 and not crashed,
        "invalid_count": total_invalid,
        "winner": winner, "game_length": len(env.steps),
        "agent_score": float(p0r), "random_score": float(p1r),
    }


def _reward(state) -> float:
    if isinstance(state, dict):
        v = state.get("reward", 0)
    else:
        v = getattr(state, "reward", 0)
    return 0.0 if v is None else float(v)


def _run_smoke(mode: str, use_safe: bool) -> list[dict]:
    results = []
    print(f"\n{'='*60}")
    print(f"SMOKE TEST — {mode.upper()} MODE")
    print(f"{'='*60}")
    print(f"{'Agent':<25s} {'G':>3s} {'Winner':>8s} {'Len':>5s} {'Inv':>6s} {'Status':>10s}")
    print("-" * 65)

    for module_name, short_name in ZOO_AGENTS:
        print(f"\n--- {short_name} ---")
        try:
            raw_fn, call_agent = _load_agent_fn(module_name)
        except Exception as e:
            print(f"  IMPORT FAILED: {e}")
            for g in range(N_GAMES):
                results.append({"agent": short_name, "game": g+1, "seed": SEEDS[g],
                               "winner": "error", "game_length": 0, "agent_score": 0,
                               "random_score": 0, "invalid_count": 0,
                               "crashed": True, "crash_reason": f"import: {e}", "mode": mode})
            continue

        for g in range(N_GAMES):
            seed = SEEDS[g]
            stats = _run_match(call_agent, seed, use_safe=use_safe)
            status = "CRASH" if stats["crashed"] else ("INVALID" if not stats["valid_moves"] else "OK")
            print(f"  {short_name:<22s} {g+1:>2d}  {stats['winner']:>8s} {stats['game_length']:>5d} "
                  f"{stats['invalid_count']:>6d} {status:>10s}")
            results.append({
                "agent": short_name, "game": g+1, "seed": seed,
                "winner": stats["winner"], "game_length": stats["game_length"],
                "agent_score": stats["agent_score"], "random_score": stats["random_score"],
                "invalid_count": stats["invalid_count"],
                "crashed": stats["crashed"], "crash_reason": stats.get("crash_reason", ""),
                "mode": mode,
            })
    return results


def main():
    # Raw mode
    raw_results = _run_smoke("raw", use_safe=False)
    _write_csv(RESULTS_DIR / "smoke_test_raw.csv", raw_results)
    _print_summary(raw_results, "RAW")

    # Safe mode
    safe_results = _run_smoke("safe", use_safe=True)
    _write_csv(RESULTS_DIR / "smoke_test_safe.csv", safe_results)
    _print_summary(safe_results, "SAFE")


def _write_csv(path: Path, results: list[dict]):
    fields = ["agent", "game", "seed", "winner", "game_length",
              "agent_score", "random_score", "invalid_count", "crashed", "crash_reason", "mode"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(results)
    print(f"\nSaved: {path}")


def _print_summary(results: list[dict], label: str):
    agent_summary: dict = {}
    for r in results:
        name = r["agent"]
        if name not in agent_summary:
            agent_summary[name] = {"wins": 0, "losses": 0, "draws": 0,
                                   "crashes": 0, "invalid": 0, "total": 0}
        s = agent_summary[name]
        s["total"] += 1
        if r["crashed"]: s["crashes"] += 1
        if r["invalid_count"] > 0: s["invalid"] += 1
        if r["winner"] == "agent": s["wins"] += 1
        elif r["winner"] == "random": s["losses"] += 1
        else: s["draws"] += 1

    print(f"\n=== {label} SUMMARY ===")
    print(f"{'Agent':<25s} {'G':>3s} {'W':>3s} {'L':>3s} {'D':>3s} {'Crash':>5s} {'Inv':>5s}")
    print("-" * 55)
    for name in sorted(agent_summary):
        s = agent_summary[name]
        print(f"  {name:<23s} {s['total']:>3d} {s['wins']:>3d} {s['losses']:>3d} "
              f"{s['draws']:>3d} {s['crashes']:>5d} {s['invalid']:>5d}")


if __name__ == "__main__":
    main()
