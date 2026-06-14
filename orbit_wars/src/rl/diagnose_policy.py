"""
Orbit Wars RL — Policy Diagnostics

Loads a PPO checkpoint (or random-init), runs N episodes, and records
per-decision action types, validity, and fallback usage.

Outputs:
  - CSV: results/diagnostics/diag_episodes_*.csv
  - JSON: results/diagnostics/diag_summary_*.json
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
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

_ORBIT_WARS_ROOT = _os.environ.get("ORBIT_WARS_ROOT", str(_Path(__file__).resolve().parent.parent))
if _ORBIT_WARS_ROOT not in sys.path:
    sys.path.insert(0, _ORBIT_WARS_ROOT)
if f"{_ORBIT_WARS_ROOT}/src" not in sys.path:
    sys.path.insert(0, f"{_ORBIT_WARS_ROOT}/src")
if f"{_ORBIT_WARS_ROOT}/agents" not in sys.path:
    sys.path.insert(0, f"{_ORBIT_WARS_ROOT}/agents")

from rl.config import TrainConfig, EnvConfig, load_train_config
from rl.features import (
    TurnBatch, DecisionContext, encode_turn,
    candidate_feature_dim, global_feature_dim, self_feature_dim,
)
from rl.policy import PlanetPolicy
from rl.ppo import sample_actions
from rl.game_types import parse_observation

# ---- helpers ----

def _obs_get(obs: Any, key: str, default: Any = None) -> Any:
    if isinstance(obs, dict):
        return obs.get(key, default)
    return getattr(obs, key, default)


def _extract_obs(state: Any) -> Any:
    if isinstance(state, dict):
        return state.get("observation")
    return getattr(state, "observation")


def _extract_status(state: Any) -> str:
    if isinstance(state, dict):
        return str(state.get("status", "UNKNOWN"))
    return str(getattr(state, "status", "UNKNOWN"))


def _extract_reward(state: Any) -> float:
    if isinstance(state, dict):
        v = state.get("reward", 0.0)
    else:
        v = getattr(state, "reward", 0.0)
    return 0.0 if v is None else float(v)


# ---- action classification ----

@dataclass
class DecisionRecord:
    turn: int
    source_id: int
    target_index: int
    target_id: int
    target_owner: int
    is_valid: bool
    invalid_reason: str          # "" if valid, else "index_0"|"out_of_bounds"|"masked"|"no_ships"
    action_class: str            # "no_op"|"expand"|"attack"|"reinforce"|"invalid"
    fallback_used: bool          # True if structured_baseline was used as fallback
    ships_sent: int


@dataclass
class EpisodeStats:
    episode: int
    seed: int
    opponent: str
    winner: str                 # "p0"|"p1"|"draw"
    p0_reward: float
    p1_reward: float
    game_length: int
    num_turns_with_actions: int
    total_decisions: int
    do_nothing_count: int
    expand_count: int
    attack_count: int
    reinforce_count: int
    invalid_count: int
    fallback_count: int
    invalid_index_0_count: int
    invalid_oob_count: int
    invalid_masked_count: int
    invalid_no_ships_count: int
    decision_records: list = field(default_factory=list)


def classify_action(ctx: DecisionContext, target_index: int, planet_owner_map: dict[int, int]) -> dict:
    """Classify a single decision row."""
    result = {
        "target_index": target_index,
        "target_id": -1,
        "target_owner": -2,
        "is_valid": True,
        "invalid_reason": "",
        "action_class": "invalid",
        "ships_sent": 0,
    }

    if target_index == 0:
        result["action_class"] = "no_op"
        result["target_id"] = 0
        result["target_owner"] = -1
        return result

    if target_index >= len(ctx.candidate_ids):
        result["is_valid"] = False
        result["invalid_reason"] = "out_of_bounds"
        result["action_class"] = "invalid"
        return result

    tid = ctx.candidate_ids[target_index]
    result["target_id"] = tid
    result["target_owner"] = planet_owner_map.get(tid, -2)

    if not ctx.candidate_mask[target_index]:
        result["is_valid"] = False
        result["invalid_reason"] = "masked"
        result["action_class"] = "invalid"
        return result

    ships = int(ctx.ship_counts[target_index])
    result["ships_sent"] = ships
    if ships <= 0:
        result["is_valid"] = False
        result["invalid_reason"] = "no_ships"
        result["action_class"] = "invalid"
        return result

    owner = result["target_owner"]
    if owner == -1:
        result["action_class"] = "expand"
    elif owner >= 0 and owner != _current_player:
        result["action_class"] = "attack"
    else:
        result["action_class"] = "reinforce"

    return result


# global for classify_action — set before each episode
_current_player: int = -1


# ---- policy wrappers ----

def build_policy(cfg: TrainConfig, device: torch.device) -> PlanetPolicy:
    return PlanetPolicy(
        self_dim=self_feature_dim(),
        candidate_dim=candidate_feature_dim(),
        global_dim=global_feature_dim(),
        candidate_count=cfg.env.candidate_count,
        hidden_size=cfg.model.hidden_size,
    ).to(device)


def load_ppo_policy(checkpoint_path: str, cfg: TrainConfig, device: torch.device) -> tuple[PlanetPolicy, int]:
    policy = build_policy(cfg, device)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = ckpt.get("policy", ckpt)
    policy.load_state_dict(state_dict)
    policy.eval()
    return policy, int(ckpt.get("update", -1))


def random_init_policy(cfg: TrainConfig, device: torch.device) -> PlanetPolicy:
    policy = build_policy(cfg, device)
    policy.eval()
    return policy


# ---- structured baseline fallback ----

def _build_structured_baseline():
    from structured_baseline_agent import agent
    return agent


def _build_sniper():
    """Minimal nearest-planet sniper for fallback."""
    from collections import namedtuple
    Planet = namedtuple("Planet", ["id", "owner", "x", "y", "radius", "ships", "production"])

    def sniper(obs):
        moves = []
        player = _obs_get(obs, "player", 0)
        raw = _obs_get(obs, "planets", [])
        planets = [Planet(*p) for p in raw]
        my = [p for p in planets if p.owner == player]
        targets = [p for p in planets if p.owner != player]
        if not targets:
            return moves
        for m in my:
            nearest = min(targets, key=lambda t: math.hypot(m.x - t.x, m.y - t.y))
            need = max(nearest.ships + 1, 20)
            if m.ships >= need:
                moves.append([m.id, math.atan2(nearest.y - m.y, nearest.x - m.x), need])
        return moves
    return sniper


# ---- main diagnostic run ----

def run_diagnostics(
    config_path: str,
    checkpoint_path: str | None,
    opponents: list[str],
    episodes_per_opponent: int,
    seed_base: int,
    device_name: str,
    use_random_init: bool,
    use_baseline_fallback: bool,
    output_dir: str,
) -> dict:
    global _current_player

    cfg = load_train_config(config_path)
    device = torch.device(
        "cuda" if (device_name == "auto" and torch.cuda.is_available()) else
        device_name if device_name != "auto" else "cpu"
    )

    # Build policy
    if use_random_init:
        policy = random_init_policy(cfg, device)
        update_num = -1
        label = "random_init"
    elif checkpoint_path:
        policy, update_num = load_ppo_policy(checkpoint_path, cfg, device)
        label = f"ckpt_{update_num}"
    else:
        raise ValueError("Must specify --checkpoint or --random-init")

    print(f"[diagnose] policy={label} device={device}")
    print(f"[diagnose] baseline_fallback={use_baseline_fallback}")

    # Build fallback
    fallback_fn = None
    if use_baseline_fallback:
        try:
            fallback_fn = _build_structured_baseline()
            print("[diagnose] fallback=structured_baseline")
        except Exception as e:
            print(f"[diagnose] WARNING: structured baseline fallback unavailable: {e}")
            fallback_fn = _build_sniper()
            print("[diagnose] fallback=sniper (fallback fallback)")

    all_episode_stats: list[EpisodeStats] = []
    global_seed = seed_base

    for opp_name in opponents:
        opp_fn = _make_opponent(opp_name)
        print(f"\n[diagnose] === {label} vs {opp_name} ({episodes_per_opponent} episodes) ===")

        for ep in range(episodes_per_opponent):
            seed = global_seed
            global_seed += 1
            stats = _diagnose_one_episode(
                cfg, policy, opp_fn, opp_name, device, seed, ep, fallback_fn
            )
            all_episode_stats.append(stats)
            w = "W" if stats.winner == "p0" else ("L" if stats.winner == "p1" else "D")
            inv_rate = stats.invalid_count / max(stats.total_decisions, 1)
            print(
                f"  ep={ep:3d} seed={seed:4d} {w} "
                f"len={stats.game_length:3d} "
                f"actions={stats.num_turns_with_actions:3d} "
                f"expand={stats.expand_count:3d} attack={stats.attack_count:3d} "
                f"reinforce={stats.reinforce_count:3d} noop={stats.do_nothing_count:3d} "
                f"invalid={stats.invalid_count:3d} ({inv_rate:.1%})"
                f"{' fb=' + str(stats.fallback_count) if use_baseline_fallback else ''}"
            )

    # Write CSV
    odir = Path(output_dir)
    odir.mkdir(parents=True, exist_ok=True)
    csv_path = odir / f"diag_episodes_{label}.csv"
    _write_episode_csv(all_episode_stats, csv_path)
    print(f"\n[diagnose] episode CSV → {csv_path}")

    # Compute summary
    summary = _compute_summary(all_episode_stats, label, opponents)
    json_path = odir / f"diag_summary_{label}.json"
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[diagnose] summary JSON → {json_path}")

    return summary


def _diagnose_one_episode(
    cfg: TrainConfig,
    policy: PlanetPolicy,
    opp_fn,
    opp_name: str,
    device: torch.device,
    seed: int,
    ep_idx: int,
    fallback_fn=None,
) -> EpisodeStats:
    global _current_player
    from kaggle_environments import make

    env = make("orbit_wars", configuration={"seed": int(seed), "randomSeed": int(seed)}, debug=False)
    env.reset(num_agents=2)
    states = env.step([[], []])

    player_obs = _extract_obs(states[0])
    opponent_obs = _extract_obs(states[1])
    done = _extract_status(states[0]) != "ACTIVE"
    step_count = 0
    turn_with_actions = 0

    records: list[DecisionRecord] = []

    while not done:
        _current_player = _obs_get(player_obs, "player", 0)
        batch = encode_turn(player_obs, cfg.env, env_index=0)

        # Build planet owner lookup
        state = parse_observation(player_obs)
        planet_owner_map = {p.id: p.owner for p in state.planets}

        if batch.self_features.shape[0] == 0:
            moves = []
            all_decisions_invalid = 0
        else:
            with torch.inference_mode():
                logits, _value = policy(
                    torch.from_numpy(batch.self_features).to(device),
                    torch.from_numpy(batch.candidate_features).to(device),
                    torch.from_numpy(batch.global_features).to(device),
                    torch.from_numpy(batch.candidate_mask).to(device).bool(),
                )
                tgt_indices, _, _ = sample_actions(logits, deterministic=True)
            tgt = tgt_indices.detach().cpu().numpy()

            moves = []
            fallback_moves = None

            for row_idx, ctx in enumerate(batch.contexts):
                ti = int(tgt[row_idx])
                cls = classify_action(ctx, ti, planet_owner_map)

                record = DecisionRecord(
                    turn=step_count,
                    source_id=ctx.source_id,
                    target_index=ti,
                    target_id=cls["target_id"],
                    target_owner=cls["target_owner"],
                    is_valid=cls["is_valid"],
                    invalid_reason=cls["invalid_reason"],
                    action_class=cls["action_class"],
                    fallback_used=False,
                    ships_sent=cls["ships_sent"],
                )
                records.append(record)

                if cls["is_valid"]:
                    moves.append([ctx.source_id, float(ctx.target_angles[ti]), cls["ships_sent"]])
                elif fallback_fn is not None:
                    # Use structured baseline as fallback
                    record.fallback_used = True
                    record.action_class = "invalid"  # still counts as invalid from PPO side

            # If any decisions were invalid AND we have fallback, rebuild moves with baseline
            if fallback_fn is not None:
                invalid_count = sum(1 for r in records[-len(batch.contexts):] if not r.is_valid)
                if invalid_count > 0:
                    # Fall back entirely to baseline for this turn
                    baseline_moves = fallback_fn(player_obs)
                    # Mark records as fallback
                    for r in records[-len(batch.contexts):]:
                        if not r.is_valid:
                            r.fallback_used = True
                    moves = baseline_moves

            has_actions = len(moves) > 0
            if has_actions:
                turn_with_actions += 1

        opponent_action = opp_fn(opponent_obs)
        states = env.step([moves, opponent_action])
        player_obs = _extract_obs(states[0])
        opponent_obs = _extract_obs(states[1])
        done = _extract_status(states[0]) != "ACTIVE"
        step_count += 1

    p0_reward = _extract_reward(states[0])
    p1_reward = _extract_reward(states[1])
    winner = "p0" if p0_reward > p1_reward else ("p1" if p1_reward > p0_reward else "draw")

    # Aggregate
    expand = sum(1 for r in records if r.action_class == "expand")
    attack = sum(1 for r in records if r.action_class == "attack")
    reinforce = sum(1 for r in records if r.action_class == "reinforce")
    noop = sum(1 for r in records if r.action_class == "no_op")
    invalid = sum(1 for r in records if not r.is_valid or r.action_class == "invalid")
    fallback = sum(1 for r in records if r.fallback_used)
    idx_0 = sum(1 for r in records if r.invalid_reason == "" and r.action_class == "no_op")
    oob = sum(1 for r in records if r.invalid_reason == "out_of_bounds")
    masked = sum(1 for r in records if r.invalid_reason == "masked")
    noships = sum(1 for r in records if r.invalid_reason == "no_ships")

    return EpisodeStats(
        episode=ep_idx,
        seed=seed,
        opponent=opp_name,
        winner=winner,
        p0_reward=p0_reward,
        p1_reward=p1_reward,
        game_length=step_count,
        num_turns_with_actions=turn_with_actions,
        total_decisions=max(len(records), 1),
        do_nothing_count=noop,
        expand_count=expand,
        attack_count=attack,
        reinforce_count=reinforce,
        invalid_count=invalid,
        fallback_count=fallback,
        invalid_index_0_count=noop,
        invalid_oob_count=oob,
        invalid_masked_count=masked,
        invalid_no_ships_count=noships,
        decision_records=records,
    )


def _make_opponent(name: str):
    if name == "random":
        from kaggle_environments.envs.orbit_wars.orbit_wars import random_agent
        def fn(obs):
            payload = {"player": _obs_get(obs, "player", 0), "planets": list(_obs_get(obs, "planets", []))}
            return list(random_agent(payload))
        return fn
    elif name == "structured_baseline":
        from structured_baseline_agent import agent
        return agent
    elif name == "sniper":
        return _build_sniper()
    else:
        raise ValueError(f"Unknown opponent: {name}")


def _write_episode_csv(stats: list[EpisodeStats], path: Path):
    fieldnames = [
        "episode", "seed", "opponent", "winner", "p0_reward", "p1_reward",
        "game_length", "num_turns_with_actions", "total_decisions",
        "do_nothing_count", "expand_count", "attack_count", "reinforce_count",
        "invalid_count", "fallback_count",
        "invalid_index_0_count", "invalid_oob_count", "invalid_masked_count", "invalid_no_ships_count",
    ]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for s in stats:
            w.writerow({
                "episode": s.episode,
                "seed": s.seed,
                "opponent": s.opponent,
                "winner": s.winner,
                "p0_reward": s.p0_reward,
                "p1_reward": s.p1_reward,
                "game_length": s.game_length,
                "num_turns_with_actions": s.num_turns_with_actions,
                "total_decisions": s.total_decisions,
                "do_nothing_count": s.do_nothing_count,
                "expand_count": s.expand_count,
                "attack_count": s.attack_count,
                "reinforce_count": s.reinforce_count,
                "invalid_count": s.invalid_count,
                "fallback_count": s.fallback_count,
                "invalid_index_0_count": s.invalid_index_0_count,
                "invalid_oob_count": s.invalid_oob_count,
                "invalid_masked_count": s.invalid_masked_count,
                "invalid_no_ships_count": s.invalid_no_ships_count,
            })


def _compute_summary(stats: list[EpisodeStats], label: str, opponents: list[str]) -> dict:
    per_opp: dict[str, dict] = {}
    for opp in opponents:
        opp_stats = [s for s in stats if s.opponent == opp]
        if not opp_stats:
            continue
        n = len(opp_stats)
        wins = sum(1 for s in opp_stats if s.winner == "p0")
        total_invalid = sum(s.invalid_count for s in opp_stats)
        total_decisions = sum(s.total_decisions for s in opp_stats)
        total_fallback = sum(s.fallback_count for s in opp_stats)
        per_opp[opp] = {
            "episodes": n,
            "wins": wins,
            "losses": sum(1 for s in opp_stats if s.winner == "p1"),
            "draws": sum(1 for s in opp_stats if s.winner == "draw"),
            "win_rate": round(wins / n, 4),
            "avg_game_length": round(sum(s.game_length for s in opp_stats) / n, 1),
            "avg_total_decisions": round(total_decisions / n, 1),
            "avg_expand_count": round(sum(s.expand_count for s in opp_stats) / n, 1),
            "avg_attack_count": round(sum(s.attack_count for s in opp_stats) / n, 1),
            "avg_reinforce_count": round(sum(s.reinforce_count for s in opp_stats) / n, 1),
            "avg_do_nothing_count": round(sum(s.do_nothing_count for s in opp_stats) / n, 1),
            "avg_invalid_count": round(sum(s.invalid_count for s in opp_stats) / n, 1),
            "avg_invalid_rate": round(total_invalid / max(total_decisions, 1), 4),
            "avg_fallback_count": round(total_fallback / n, 1) if total_fallback > 0 else 0,
            "avg_fallback_rate": round(total_fallback / max(total_decisions, 1), 4),
            "action_distribution": {
                "expand": round(sum(s.expand_count for s in opp_stats) / max(total_decisions, 1), 4),
                "attack": round(sum(s.attack_count for s in opp_stats) / max(total_decisions, 1), 4),
                "reinforce": round(sum(s.reinforce_count for s in opp_stats) / max(total_decisions, 1), 4),
                "no_op": round(sum(s.do_nothing_count for s in opp_stats) / max(total_decisions, 1), 4),
                "invalid": round(total_invalid / max(total_decisions, 1), 4),
            },
            "invalid_breakdown": {
                "index_0": sum(s.invalid_index_0_count for s in opp_stats),
                "out_of_bounds": sum(s.invalid_oob_count for s in opp_stats),
                "masked": sum(s.invalid_masked_count for s in opp_stats),
                "no_ships": sum(s.invalid_no_ships_count for s in opp_stats),
            },
        }

    return {"label": label, "per_opponent": per_opp}


# ---- CLI ----

def parse_args():
    p = argparse.ArgumentParser(description="Diagnose PPO policy behavior")
    p.add_argument("--config", default=f"{_ORBIT_WARS_ROOT}/src/rl/configs/default.yaml")
    p.add_argument("--checkpoint", default=None, help="Path to checkpoint.pt")
    p.add_argument("--random-init", action="store_true", help="Use random weights instead of checkpoint")
    p.add_argument("--opponents", default="random,structured_baseline", help="Comma-separated opponent names")
    p.add_argument("--episodes", type=int, default=50, help="Episodes per opponent")
    p.add_argument("--seed", type=int, default=200, help="Base seed")
    p.add_argument("--device", default="auto")
    p.add_argument("--baseline-fallback", action="store_true", help="Use structured_baseline as fallback for invalid actions")
    p.add_argument("--output-dir", default=f"{_ORBIT_WARS_ROOT}/results/diagnostics")
    return p.parse_args()


def main():
    args = parse_args()
    opponents = [o.strip() for o in args.opponents.split(",")]

    run_diagnostics(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        opponents=opponents,
        episodes_per_opponent=args.episodes,
        seed_base=args.seed,
        device_name=args.device,
        use_random_init=args.random_init,
        use_baseline_fallback=args.baseline_fallback,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
