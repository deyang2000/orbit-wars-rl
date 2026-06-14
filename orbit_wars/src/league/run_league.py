"""
Orbit Wars — Agent League Runner (refactored)

Streaming round-robin tournament with resume, error isolation, and safe wrappers.

Env vars:
  LEAGUE_CONFIG   — path to YAML config
  LEAGUE_GAMES    — override games_per_pair
  LEAGUE_OUT_DIR  — output directory for CSVs
  LEAGUE_RESUME   — 1 = skip already-completed matches (default: 1)
  SAVE_REPLAY     — 1 = save replay HTML (default: 0)

Usage:
  python -m src.league.run_league
  python -m src.league.run_league --dry-run --config configs/agent_league_full.yaml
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
import csv
import gc
import importlib
import inspect
import math
import os
import signal
import sys
import time
import traceback
from pathlib import Path

import yaml

PROJECT_ROOT = _os.environ.get("ORBIT_WARS_ROOT", str(_Path(__file__).resolve().parent.parent))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, f"{PROJECT_ROOT}/agents")
sys.path.insert(0, f"{PROJECT_ROOT}/src")

from kaggle_environments import make


# ---------------------------------------------------------------------------
# Agent loading
# ---------------------------------------------------------------------------

def _load_agent(agent_spec: str) -> tuple[str, object, str | None]:
    """
    Load an agent by spec string. Returns (display_name, callable, error_msg).
    """
    if agent_spec == "random_agent":
        from agents.random_agent import agent as fn
        return "random", fn, None

    if agent_spec == "structured_baseline_agent":
        from agents.structured_baseline_agent import agent as fn
        return "structured_baseline", fn, None

    if agent_spec == "ppo_agent":
        ppo_ckpt = Path(PROJECT_ROOT) / "checkpoints" / "orbit_wars_ppo" / "ckpt_last.pt"
        if not ppo_ckpt.exists():
            return "ppo", None, "PPO checkpoint not found"
        try:
            from agents.ppo_agent import agent as fn
            return "ppo", fn, None
        except Exception as e:
            return "ppo", None, str(e)

    if agent_spec == "bc_agent":
        bc_ckpt = Path(PROJECT_ROOT) / "checkpoints" / "bc" / "bc_best.pt"
        if not bc_ckpt.exists():
            return "bc", None, "BC checkpoint not found"
        try:
            from agents.bc_agent import agent as fn
            return "bc", fn, None
        except Exception as e:
            return "bc", None, str(e)

    # Sprint BC agents
    if agent_spec in ("bc_robust_agent", "bc_heuristic_agent", "bc_top2_agent", "bc_top3_agent"):
        module_map = {
            "bc_robust_agent": "agents.bc_robust_agent",
            "bc_heuristic_agent": "agents.bc_heuristic_agent",
            "bc_top2_agent": "agents.bc_top2_agent",
            "bc_top3_agent": "agents.bc_top3_agent",
        }
        try:
            mod = importlib.import_module(module_map[agent_spec])
            fn = getattr(mod, "agent", None)
            if fn is None:
                return agent_spec.replace("_agent", ""), None, "No agent() function"
            return agent_spec.replace("_agent", ""), fn, None
        except Exception as e:
            return agent_spec.replace("_agent", ""), None, str(e)

    if agent_spec == "selector_agent":
        try:
            from agents.selector_agent import agent as fn
            return "selector", fn, None
        except Exception as e:
            return "selector", None, str(e)

    if agent_spec == "selector_v2_agent":
        try:
            from agents.selector_v2_agent import agent as fn
            return "selector_v2", fn, None
        except Exception as e:
            return "selector_v2", None, str(e)

    if agent_spec == "ppo_sprint_agent":
        try:
            from agents.ppo_sprint_agent import agent as fn
            return "ppo_sprint", fn, None
        except Exception as e:
            return "ppo_sprint", None, str(e)

    # Zoo agents: zoo.X → agents.zoo.X
    if agent_spec.startswith("zoo."):
        module_name = f"agents.{agent_spec}"
        display = agent_spec.replace("zoo.", "")
    else:
        module_name = agent_spec
        display = agent_spec

    try:
        mod = importlib.import_module(module_name)
        fn = getattr(mod, "agent", None)
        if fn is None:
            return display, None, f"No agent() function in {module_name}"
        return display, fn, None
    except NotImplementedError:
        return display, None, "Agent is a stub (not implemented)"
    except Exception as e:
        return display, None, str(e)


def _build_callable(raw_fn) -> object:
    """Build a callable wrapper that handles different agent signatures."""
    sig = inspect.signature(raw_fn)
    param_names = list(sig.parameters.keys())

    def call_agent(obs, config=None):
        if "configuration" in param_names:
            return raw_fn(obs, config)
        elif "config" in param_names:
            return raw_fn(obs, config)
        elif "observation" in param_names:
            return raw_fn(obs, config)
        else:
            return raw_fn(obs)
    return call_agent


# ---------------------------------------------------------------------------
# Match runner (timeout, safe wrapper)
# ---------------------------------------------------------------------------

_MATCH_TIMEOUT_SEC = int(os.environ.get("LEAGUE_MATCH_TIMEOUT", "120"))


def _timeout_handler(signum, frame):
    raise TimeoutError("match timeout exceeded")


def run_one_match(
    agent_a_fn, agent_b_fn,
    agent_a_safe, agent_b_safe,
    seed: int,
    save_replay: bool = False,
    replay_dir: str = "",
) -> dict:
    """
    Run one game between two agents.
    Uses safe_wrapper for agent calls; raw invalid counts come from safe wrapper stats.
    """
    env = make("orbit_wars",
               configuration={"seed": seed, "randomSeed": seed},
               debug=save_replay)
    env.reset(num_agents=2)
    states = env.step([[], []])

    agent_a_safe.reset_episode()
    agent_b_safe.reset_episode()

    crashed = False
    crash_reason = ""
    final_invalid_a = 0
    final_invalid_b = 0

    old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
    signal.alarm(_MATCH_TIMEOUT_SEC)

    try:
        for _step_idx in range(550):
            s0 = states[0]
            s1 = states[1]

            status_a = s0["status"] if isinstance(s0, dict) else getattr(s0, "status", "ACTIVE")
            status_b = s1["status"] if isinstance(s1, dict) else getattr(s1, "status", "ACTIVE")

            if status_a != "ACTIVE" and status_b != "ACTIVE":
                break

            obs_a = s0["observation"] if isinstance(s0, dict) else getattr(s0, "observation", {})
            obs_b = s1["observation"] if isinstance(s1, dict) else getattr(s1, "observation", {})

            try:
                moves_a = agent_a_safe(obs_a) if status_a == "ACTIVE" else []
            except Exception as e:
                crashed = True
                crash_reason = f"agent_a: {e}"
                moves_a = []

            try:
                moves_b = agent_b_safe(obs_b) if status_b == "ACTIVE" else []
            except Exception as e:
                crashed = True
                crash_reason = f"agent_b: {e}"
                moves_b = []

            try:
                states = env.step([moves_a, moves_b])
            except Exception as e:
                crashed = True
                crash_reason = f"env.step: {e}"
                break

    except TimeoutError:
        crashed = True
        crash_reason = "timeout"
    except Exception as e:
        crashed = True
        crash_reason = str(e)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)

    # Collect safe wrapper stats
    stats_a = agent_a_safe.get_stats()
    stats_b = agent_b_safe.get_stats()
    final_invalid_a = stats_a.get("total_dropped", 0)
    final_invalid_b = stats_b.get("total_dropped", 0)

    # Determine winner
    final_states = env.steps[-1] if env.steps else [states[0], states[1]]
    r0 = _get_reward(final_states[0])
    r1 = _get_reward(final_states[1])

    if r0 > r1:
        winner = "agent_a"
    elif r1 > r0:
        winner = "agent_b"
    else:
        winner = "draw"

    result = {
        "seed": seed,
        "winner": winner,
        "game_length": len(env.steps),
        "score_a": r0,
        "score_b": r1,
        "raw_invalid_a": stats_a.get("raw_action_count", 0) - stats_a.get("final_action_count", 0),
        "raw_invalid_b": stats_b.get("raw_action_count", 0) - stats_b.get("final_action_count", 0),
        "final_invalid_a": final_invalid_a,
        "final_invalid_b": final_invalid_b,
        "crashed": crashed,
        "crash_reason": crash_reason,
        "replay_path": "",
    }

    if save_replay and replay_dir:
        try:
            replay_path = Path(replay_dir) / f"replay_{seed}.html"
            replay_path.write_text(env.render(mode="html"), encoding="utf-8")
            result["replay_path"] = str(replay_path)
        except Exception:
            pass

    # Memory cleanup
    del env
    del states
    gc.collect()

    return result


def _get_reward(state) -> float:
    if isinstance(state, dict):
        v = state.get("reward", 0)
    else:
        v = getattr(state, "reward", 0)
    return 0.0 if v is None else float(v)


# ---------------------------------------------------------------------------
# CSV resume support
# ---------------------------------------------------------------------------

def _load_completed_matches(csv_path: Path) -> set[tuple[str, str, int]]:
    """Read existing match_results.csv to find already-completed matches."""
    completed = set()
    if not csv_path.exists():
        return completed
    try:
        with open(csv_path, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                a = row.get("agent_a", "")
                b = row.get("agent_b", "")
                s = row.get("seed", "")
                if a and b and s:
                    completed.add((a, b, int(s)))
    except Exception:
        pass
    return completed


# ---------------------------------------------------------------------------
# ELO computation
# ---------------------------------------------------------------------------

def compute_elo(results: list[dict], agents: list[str],
                initial: int = 1200, k: int = 32) -> dict[str, float]:
    ratings = {a: float(initial) for a in agents}
    for r in results:
        a, b = r["agent_a"], r["agent_b"]
        if a == b or a not in ratings or b not in ratings:
            continue
        ra, rb = ratings[a], ratings[b]
        ea = 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))
        winner = r["winner"]
        sa = 1.0 if winner == "agent_a" else (0.0 if winner == "agent_b" else 0.5)
        ratings[a] = ra + k * (sa - ea)
        ratings[b] = rb + k * ((1.0 - sa) - (1.0 - ea))
    return ratings


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Orbit Wars Agent League Runner")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--config", dest="config_path", default=None)
    args_cli = parser.parse_args()

    config_path = args_cli.config_path or os.environ.get(
        "LEAGUE_CONFIG", f"{PROJECT_ROOT}/configs/agent_league.yaml")
    config = {}
    if Path(config_path).exists():
        with open(config_path) as f:
            config = yaml.safe_load(f) or {}

    games_per_pair = int(os.environ.get("LEAGUE_GAMES",
                         config.get("games_per_pair", 20)))
    agent_specs = list(config.get("agents", []))
    seeds_cfg = config.get("match", {}).get("seeds", [42, 123, 456, 789,
                        1011, 1213, 1415, 1617, 1819, 2021,
                        2223, 2425, 2627, 2829, 3031, 3233,
                        3435, 3637, 3839, 4041])
    out_cfg = config.get("output", {})

    worker_id = int(os.environ.get("LEAGUE_WORKER_ID", "-1"))
    num_workers = int(os.environ.get("LEAGUE_NUM_WORKERS", "1"))
    skip_summarize = os.environ.get("LEAGUE_SKIP_SUMMARIZE", "0") == "1"

    out_dir = Path(os.environ.get("LEAGUE_OUT_DIR",
                    out_cfg.get("match_results", f"{PROJECT_ROOT}/results/league")))
    out_dir = out_dir if out_dir.is_absolute() else Path(PROJECT_ROOT) / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    save_replay = os.environ.get("SAVE_REPLAY", "0") == "1"
    do_resume = os.environ.get("LEAGUE_RESUME", "1") == "1"
    replay_dir = out_dir / "replays"
    if save_replay:
        replay_dir.mkdir(parents=True, exist_ok=True)

    # Add PPO if checkpoint exists
    ppo_ckpt = Path(PROJECT_ROOT) / "checkpoints" / "orbit_wars_ppo" / "ckpt_last.pt"
    if ppo_ckpt.exists() and "ppo_agent" not in agent_specs:
        agent_specs.append("ppo_agent")

    # Load all agents
    from src.league.safe_agent import wrap_agent

    loaded: dict[str, object] = {}
    raw_fns: dict[str, object] = {}
    safe_fns: dict[str, object] = {}
    disabled: dict[str, str] = {}

    for spec in agent_specs:
        name, fn, err = _load_agent(spec)
        if err:
            disabled[name] = err
            print(f"  DISABLED: {spec} — {err}")
            continue
        if fn is None:
            disabled[name] = "agent returned None"
            print(f"  DISABLED: {spec} — agent returned None")
            continue
        try:
            callable_fn = _build_callable(fn)
            loaded[name] = callable_fn
            raw_fns[name] = callable_fn
            safe_fns[name] = wrap_agent(callable_fn, name)
            print(f"  Loaded: {name}")
        except Exception as e:
            disabled[name] = str(e)
            print(f"  DISABLED: {spec} — {e}")

    agent_names = sorted(loaded.keys())

    # Dry-run mode
    if args_cli.dry_run:
        pairs = [(a, b) for i, a in enumerate(agent_names)
                 for j, b in enumerate(agent_names) if i < j]
        print(f"\n=== DRY RUN ===")
        print(f"Config:      {config_path}")
        print(f"Enabled:     {len(agent_names)}: {', '.join(agent_names)}")
        print(f"Disabled:    {len(disabled)}: {list(disabled.keys())}")
        print(f"Pairs:       {len(pairs)}")
        print(f"Games/pair:  {games_per_pair}")
        print(f"Total games: {len(pairs) * games_per_pair}")
        print(f"Output dir:  {out_dir}")
        print(f"Resume:      {do_resume}")
        print(f"Save replay: {save_replay}")
        return

    if not agent_names:
        print("ERROR: No agents loaded. League cannot run.")
        return

    # Build pairs
    pairs = [(a, b) for i, a in enumerate(agent_names)
             for j, b in enumerate(agent_names) if i < j]

    # Worker sharding: each worker handles a subset of pairs
    if worker_id >= 0 and num_workers > 1:
        pairs = [p for idx, p in enumerate(pairs) if idx % num_workers == worker_id]
        print(f"  Worker {worker_id}/{num_workers}: {len(pairs)} pairs assigned")

    # Resume support
    csv_stem = f"match_results_worker_{worker_id}.csv" if worker_id >= 0 else "match_results.csv"
    csv_path = out_dir / csv_stem
    completed = _load_completed_matches(csv_path) if do_resume else set()

    csv_fields = ["agent_a", "agent_b", "seed", "winner", "game_length",
                  "score_a", "score_b",
                  "raw_invalid_a", "raw_invalid_b",
                  "final_invalid_a", "final_invalid_b",
                  "crashed", "crash_reason", "replay_path"]

    # Open CSV for streaming append
    file_exists = csv_path.exists()
    csv_f = open(csv_path, "a", newline="")
    writer = csv.DictWriter(csv_f, fieldnames=csv_fields, extrasaction="ignore")
    if not file_exists or csv_path.stat().st_size == 0:
        writer.writeheader()
        csv_f.flush()

    total_games = len(pairs) * games_per_pair
    done_count = 0
    skipped_count = 0
    all_results: list[dict] = []  # kept for final ELO/summary only
    start_time = time.time()

    try:
        for pair_idx, (a_name, b_name) in enumerate(pairs):
            fn_a = loaded[a_name]
            fn_b = loaded[b_name]
            safe_a = safe_fns[a_name]
            safe_b = safe_fns[b_name]

            pair_wins = {a_name: 0, b_name: 0, "draw": 0}

            for g in range(games_per_pair):
                seed = seeds_cfg[g % len(seeds_cfg)]

                # Resume check
                if do_resume and (a_name, b_name, seed) in completed:
                    skipped_count += 1
                    continue

                # Alternate sides
                if g % 2 == 0:
                    result = run_one_match(fn_a, fn_b, safe_a, safe_b, seed,
                                           save_replay=(save_replay and g == 0),
                                           replay_dir=str(replay_dir))
                    result["agent_a"] = a_name
                    result["agent_b"] = b_name
                else:
                    result = run_one_match(fn_b, fn_a, safe_b, safe_a, seed,
                                           save_replay=False,
                                           replay_dir=str(replay_dir))
                    # Swap back
                    old_winner = result["winner"]
                    if old_winner == "agent_a":
                        result["winner"] = "agent_b"
                    elif old_winner == "agent_b":
                        result["winner"] = "agent_a"
                    result["agent_a"] = a_name
                    result["agent_b"] = b_name
                    result["score_a"], result["score_b"] = result["score_b"], result["score_a"]
                    result["raw_invalid_a"], result["raw_invalid_b"] = result["raw_invalid_b"], result["raw_invalid_a"]
                    result["final_invalid_a"], result["final_invalid_b"] = result["final_invalid_b"], result["final_invalid_a"]

                # Write immediately
                writer.writerow({k: result.get(k, "") for k in csv_fields})
                csv_f.flush()
                all_results.append(result)
                done_count += 1

                if result["winner"] == "agent_a":
                    pair_wins[a_name] += 1
                elif result["winner"] == "agent_b":
                    pair_wins[b_name] += 1
                else:
                    pair_wins["draw"] += 1

            elapsed = time.time() - start_time
            print(f"  [{done_count}/{total_games}] {a_name} vs {b_name}: "
                  f"{pair_wins[a_name]}-{pair_wins[b_name]}-{pair_wins['draw']} "
                  f"({elapsed:.0f}s)")

    finally:
        csv_f.close()

    total_elapsed = time.time() - start_time
    print(f"\nLeague complete in {total_elapsed:.0f}s ({total_elapsed/60:.1f}m)")
    print(f"  Played: {done_count}  Skipped: {skipped_count}  Output: {csv_path}")

    if not all_results:
        print("No results to summarize.")
        return

    # ---- Summarize from all_results ----
    if skip_summarize:
        print(f"\nWorker {worker_id}: summarization skipped (will be done after merge)")
        return

    from src.league.summarize_league import summarize
    summarize(all_results, agent_names, disabled, games_per_pair, out_dir)


if __name__ == "__main__":
    main()
