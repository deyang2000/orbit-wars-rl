"""
Expert-ID PPO training loop.

Trains a policy that selects which expert (robust, heuristic, ow_proto, etc.)
to delegate to for each source planet, instead of predicting raw actions.

Usage:
  python -m src.rl.train_expert_id_ppo --config configs/expert_id_ppo.yaml --output_dir <dir>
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
import random
import sys
import time
from pathlib import Path

_ORBIT_WARS_ROOT = _os.environ.get("ORBIT_WARS_ROOT", str(_Path(__file__).resolve().parent.parent))
sys.path.insert(0, _ORBIT_WARS_ROOT)
sys.path.insert(0, f"{_ORBIT_WARS_ROOT}/src")

import numpy as np
import torch
import torch.nn as nn
import yaml

from rl.config import EnvConfig, ModelConfig, PPOConfig, TrainConfig, load_train_config
from rl.features import candidate_feature_dim, encode_turn, global_feature_dim, merge_batches, self_feature_dim
from rl.game_types import find_planet
from rl.opponents import build_opponent
from rl.ppo import action_log_prob_and_entropy, ppo_update, sample_actions

N_EXPERTS = 5


# ---------------------------------------------------------------------------
# Expert Selector Policy Network
# ---------------------------------------------------------------------------

class ExpertSelectorPolicy(nn.Module):
    """Policy that outputs expert_id logits instead of target logits."""

    def __init__(self, self_dim: int, candidate_dim: int, global_dim: int,
                 candidate_count: int, hidden_size: int = 128, n_experts: int = N_EXPERTS):
        super().__init__()
        self.self_encoder = nn.Sequential(
            nn.Linear(self_dim, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, hidden_size), nn.ReLU(),
        )
        self.candidate_encoder = nn.Sequential(
            nn.Linear(candidate_dim, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, hidden_size), nn.ReLU(),
        )
        self.global_encoder = nn.Sequential(
            nn.Linear(global_dim, hidden_size), nn.ReLU(),
        )
        combined_dim = hidden_size * 2 + hidden_size
        self.combined = nn.Sequential(
            nn.Linear(combined_dim, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, hidden_size), nn.ReLU(),
        )
        self.expert_head = nn.Linear(hidden_size, n_experts)
        self.value_head = nn.Linear(hidden_size, 1)
        self._candidate_count = candidate_count

    def forward(self, self_features: torch.Tensor,
                candidate_features: torch.Tensor,
                global_features: torch.Tensor,
                candidate_mask: torch.Tensor):
        n_rows = self_features.shape[0]
        n_candidates = candidate_features.shape[1]

        s = self.self_encoder(self_features)
        g = self.global_encoder(global_features)

        cand_flat = candidate_features.reshape(n_rows * n_candidates, -1)
        c = self.candidate_encoder(cand_flat)
        c = c.reshape(n_rows, n_candidates, -1)

        # Pool candidates with mask
        mask_expanded = candidate_mask.unsqueeze(-1).float()
        c_masked = c * mask_expanded
        c_pooled = c_masked.sum(dim=1) / (mask_expanded.sum(dim=1).clamp(min=1))

        combined = torch.cat([s, c_pooled, g], dim=-1)
        h = self.combined(combined)

        expert_logits = self.expert_head(h)
        # Masking: always allow no_op (index 0)
        mask = torch.ones_like(expert_logits)
        mask[:, 0] = 1.0  # no_op always allowed
        expert_logits = expert_logits * mask + (1 - mask) * (-1e9)

        values = self.value_head(h).squeeze(-1)
        return expert_logits, values


# ---------------------------------------------------------------------------
# Rollout collection with expert delegation
# ---------------------------------------------------------------------------

def _load_experts():
    from src.league.safe_agent import wrap_agent
    from agents.zoo.robust_agent import agent as robust_fn
    from agents.zoo.heuristic_agent import agent as heuristic_fn
    from agents.zoo.ow_proto_agent import agent as ow_proto_fn
    from agents.structured_baseline_agent import agent as structured_fn
    return [
        None,  # 0: no_op
        wrap_agent(robust_fn, "robust"),
        wrap_agent(heuristic_fn, "heuristic"),
        wrap_agent(ow_proto_fn, "ow_proto"),
        wrap_agent(structured_fn, "structured"),
    ]


def _build_moves_from_experts(expert_ids: list[int], batch, obs, experts) -> list:
    """Given expert_id per source planet, produce actual game moves."""
    moves: list[list[float | int]] = []
    for local_idx, ctx in enumerate(batch.contexts):
        eid = expert_ids[local_idx] if local_idx < len(expert_ids) else 0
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


def collect_expert_rollout(
    envs, batches, policy, experts, cfg, device, next_seed
) -> tuple[dict, list, int, dict]:
    """Collect rollout where actions are expert_id choices."""
    self_rows, candidate_rows, global_rows, candidate_masks = [], [], [], []
    expert_indices, log_probs_list, values_list = [], [], []
    groups_per_env = [[] for _ in envs]
    episode_rewards, running_ep_rewards = [], [0.0 for _ in envs]

    for _step in range(cfg.ppo.rollout_steps):
        offsets = np.cumsum([0] + [b.self_features.shape[0] for b in batches[:-1]], dtype=np.int64)
        merged = merge_batches(batches)
        n_rows = merged.self_features.shape[0]
        row_values = np.zeros((n_rows,), dtype=np.float32)

        if n_rows > 0:
            with torch.inference_mode():
                expert_logits, values = policy(
                    torch.from_numpy(merged.self_features).to(device),
                    torch.from_numpy(merged.candidate_features).to(device),
                    torch.from_numpy(merged.global_features).to(device),
                    torch.from_numpy(merged.candidate_mask).to(device).bool(),
                )
                tgt_idx, log_prob, _entropy = sample_actions(expert_logits, deterministic=False)
                row_values = values.detach().cpu().numpy()
                tgt_idx_np = tgt_idx.detach().cpu().numpy()
                lp_np = log_prob.detach().cpu().numpy()
        else:
            tgt_idx_np = np.zeros((0,), dtype=np.int64)
            lp_np = np.zeros((0,), dtype=np.float32)

        next_batches = []
        for env_idx, env in enumerate(envs):
            batch = batches[env_idx]
            start = int(offsets[env_idx])
            group_indices = []
            expert_ids_for_env = []

            for local_idx, ctx in enumerate(batch.contexts):
                global_idx = start + local_idx
                self_rows.append(batch.self_features[local_idx])
                candidate_rows.append(batch.candidate_features[local_idx])
                global_rows.append(batch.global_features[local_idx])
                candidate_masks.append(batch.candidate_mask[local_idx])
                values_list.append(float(row_values[global_idx]))
                ei = int(tgt_idx_np[global_idx]) if n_rows > 0 else 0
                expert_indices.append(ei)
                log_probs_list.append(float(lp_np[global_idx]) if n_rows > 0 else 0.0)
                group_indices.append(len(values_list) - 1)
                expert_ids_for_env.append(ei)

            # Build moves using expert delegation
            obs = env._last_obs if hasattr(env, '_last_obs') else None
            moves = _build_moves_from_experts(expert_ids_for_env, batch, obs, experts)
            result = env.step(moves)
            running_ep_rewards[env_idx] += float(result.reward)
            groups_per_env[env_idx].append({
                "indices": group_indices, "reward": float(result.reward), "done": result.done
            })
            if result.done:
                episode_rewards.append(running_ep_rewards[env_idx])
                running_ep_rewards[env_idx] = 0.0
                next_seed += 1
                next_batch = env.reset(seed=next_seed)
            else:
                next_batch = result.batch if hasattr(result, 'batch') else None
                if next_batch is None:
                    next_seed += 1
                    next_batch = env.reset(seed=next_seed)
            next_batches.append(next_batch)
        batches = next_batches

    # Compute returns and advantages
    n_vals = len(values_list)
    returns_arr = np.zeros(n_vals, dtype=np.float32)
    advantages_arr = np.zeros(n_vals, dtype=np.float32)
    next_values = _bootstrap_expert_values(policy, batches, device)
    for env_idx, groups in enumerate(groups_per_env):
        future = next_values[env_idx]
        for group in reversed(groups):
            future = group["reward"] + cfg.ppo.gamma * future * (1.0 - float(group["done"]))
            for idx in group["indices"]:
                returns_arr[idx] = future
                advantages_arr[idx] = future - values_list[idx]

    batch_data = {
        "self_features": torch.from_numpy(np.array(self_rows, dtype=np.float32).reshape(-1, self_feature_dim())),
        "candidate_features": torch.from_numpy(np.array(candidate_rows, dtype=np.float32).reshape(-1, cfg.env.candidate_count, candidate_feature_dim())),
        "global_features": torch.from_numpy(np.array(global_rows, dtype=np.float32).reshape(-1, global_feature_dim())),
        "candidate_mask": torch.from_numpy(np.array(candidate_masks, dtype=bool).reshape(-1, cfg.env.candidate_count)),
        "target_index": torch.tensor(expert_indices, dtype=torch.long),
        "log_prob": torch.tensor(log_probs_list, dtype=torch.float32),
        "returns": torch.tensor(returns_arr, dtype=torch.float32),
        "advantages": torch.tensor(advantages_arr, dtype=torch.float32),
    }
    stats = {
        "episode_reward_mean": float(np.mean(episode_rewards)) if episode_rewards else 0.0,
        "episodes_finished": float(len(episode_rewards)),
        "samples": float(n_vals),
    }
    return batch_data, batches, next_seed, stats


def _bootstrap_expert_values(policy, batches, device):
    merged = merge_batches(batches)
    if merged.self_features.shape[0] == 0:
        return [0.0 for _ in batches]
    offsets = np.cumsum([0] + [b.self_features.shape[0] for b in batches[:-1]], dtype=np.int64)
    with torch.inference_mode():
        _logits, values = policy(
            torch.from_numpy(merged.self_features).to(device),
            torch.from_numpy(merged.candidate_features).to(device),
            torch.from_numpy(merged.global_features).to(device),
            torch.from_numpy(merged.candidate_mask).to(device).bool(),
        )
    v = values.detach().cpu().numpy()
    return [0.0 if b.self_features.shape[0] == 0
            else float(v[int(offsets[i]):int(offsets[i]) + b.self_features.shape[0]].mean())
            for i, b in enumerate(batches)]


# ---------------------------------------------------------------------------
# Opponent pool
# ---------------------------------------------------------------------------

class OpponentPool:
    """Samples opponents from a weighted pool for each episode."""

    def __init__(self, pool_spec: list[tuple[str, float]] | None = None):
        if pool_spec is None:
            pool_spec = [
                ("structured_baseline", 0.40),
                ("robust", 0.20),
                ("heuristic", 0.20),
                ("ow_proto", 0.20),
            ]
        self._names = [p[0] for p in pool_spec]
        self._weights = [p[1] for p in pool_spec]

    def sample(self, rng: random.Random) -> tuple[str, object]:
        name = rng.choices(self._names, weights=self._weights, k=1)[0]
        return name, load_opponent(name)


def load_opponent(name: str):
    from src.league.safe_agent import wrap_agent
    if name == "structured_baseline":
        from agents.structured_baseline_agent import agent as fn
        return wrap_agent(fn, name)
    if name == "robust":
        from agents.zoo.robust_agent import agent as fn
        return wrap_agent(fn, name)
    if name == "heuristic":
        from agents.zoo.heuristic_agent import agent as fn
        return wrap_agent(fn, name)
    if name == "ow_proto":
        from agents.zoo.ow_proto_agent import agent as fn
        return wrap_agent(fn, name)
    if name == "random":
        from agents.random_agent import agent as fn
        return wrap_agent(fn, name)
    raise ValueError(f"Unknown opponent: {name}")


def make_opponent_env(cfg, opponent_name, env_index, rng):
    """Create an OrbitWarsEnv with a specific opponent."""
    opp_fn = load_opponent(opponent_name)
    env = _ExpertOpponentEnv(cfg, opp_fn, opponent_name, env_index, rng)
    return env


class _ExpertOpponentEnv:
    """Lightweight env wrapper that uses an agent function as opponent."""

    def __init__(self, cfg, opp_fn, opp_name, env_index, rng):
        from kaggle_environments import make
        self._make = make
        self._cfg = cfg
        self._opp_fn = opp_fn
        self._opp_name = opp_name
        self._env_index = env_index
        self._rng = rng
        self._env = None
        self._states = None
        self._last_obs = None
        self._last_batch = None

    def reset(self, seed):
        self._env = self._make("orbit_wars",
                               configuration={"seed": seed, "randomSeed": seed,
                                              "episodeSteps": self._cfg.env.episode_steps},
                               debug=False)
        self._env.reset(num_agents=2)
        self._states = self._env.step([[], []])
        obs = self._get_obs(0)
        batch = encode_turn(obs, self._cfg.env, env_index=self._env_index)
        self._last_obs = obs
        self._last_batch = batch
        return batch

    def _get_obs(self, player):
        s = self._states[player]
        return s.observation if hasattr(s, "observation") else s.get("observation", {})

    def step(self, moves):
        s0 = self._states[0]
        s1 = self._states[1]
        status_0 = s0.status if hasattr(s0, "status") else s0.get("status", "ACTIVE")
        status_1 = s1.status if hasattr(s1, "status") else s1.get("status", "ACTIVE")

        if status_0 != "ACTIVE" or status_1 != "ACTIVE":
            r0 = float(getattr(s0, "reward", 0) or 0)
            return _StepResult(reward=r0, done=True, batch=None)

        # Get opponent action
        obs_opp = self._get_obs(1)
        try:
            opp_moves = self._opp_fn(obs_opp) if status_1 == "ACTIVE" else []
        except Exception:
            opp_moves = []

        # Step env
        moves_a = moves if status_0 == "ACTIVE" else []
        moves_b = opp_moves if status_1 == "ACTIVE" else []
        self._states = self._env.step([moves_a, moves_b])

        s0_new = self._states[0]
        status_new = s0_new.status if hasattr(s0_new, "status") else s0_new.get("status", "ACTIVE")
        done = status_new != "ACTIVE"
        reward = float(getattr(s0_new, "reward", 0) or 0)

        obs_new = self._get_obs(0)
        self._last_obs = obs_new
        if not done:
            batch = encode_turn(obs_new, self._cfg.env, env_index=self._env_index)
            self._last_batch = batch
        else:
            batch = None
            self._last_batch = None

        return _StepResult(reward=reward, done=done, batch=batch)


class _StepResult:
    def __init__(self, reward=0.0, done=False, batch=None):
        self.reward = reward
        self.done = done
        self.batch = batch


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------

def save_expert_checkpoint(save_dir: Path, run_name: str, update: int,
                           policy, optimizer, cfg):
    run_dir = save_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "update": update,
        "policy": policy.state_dict(),
        "optimizer": optimizer.state_dict(),
        "config": cfg,
    }
    torch.save(ckpt, run_dir / "ckpt_last.pt")
    torch.save(ckpt, run_dir / f"ckpt_{update:06d}.pt")


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def train_expert_id_ppo(config_path: str | None = None,
                        output_dir: str | None = None,
                        seed: int = 0,
                        lr_scale: float = 1.0,
                        ent_scale: float = 1.0,
                        total_updates: int | None = None,
                        checkpoint_every: int | None = None,
                        eval_every: int | None = None,
                        log_file: str | None = None) -> str:
    """Run expert-id PPO training. Returns path to final checkpoint."""

    if config_path is None:
        config_path = f"{_ORBIT_WARS_ROOT}/src/rl/configs/default.yaml"

    cfg = load_train_config(config_path)
    cfg.seed = seed
    cfg.ppo.lr = cfg.ppo.lr * lr_scale
    cfg.ppo.ent_coef = cfg.ppo.ent_coef * ent_scale
    if total_updates is not None:
        cfg.ppo.total_updates = total_updates
    if checkpoint_every is not None:
        cfg.checkpoint_every = checkpoint_every
    if eval_every is not None:
        cfg.log_every = eval_every

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[expert_id_ppo] device={device} seed={seed} lr={cfg.ppo.lr} ent={cfg.ppo.ent_coef}")

    experts = _load_experts()
    opponent_pool = OpponentPool()

    envs = []
    for idx in range(cfg.ppo.num_envs):
        opp_name, _ = opponent_pool.sample(random)
        env = make_opponent_env(cfg, opp_name, idx, random)
        envs.append(env)

    next_seed = seed
    batches = []
    for env in envs:
        batches.append(env.reset(seed=next_seed))
        next_seed += 1

    policy = ExpertSelectorPolicy(
        self_dim=self_feature_dim(),
        candidate_dim=candidate_feature_dim(),
        global_dim=global_feature_dim(),
        candidate_count=cfg.env.candidate_count,
        hidden_size=cfg.model.hidden_size,
        n_experts=N_EXPERTS,
    ).to(device)

    optimizer = torch.optim.Adam(policy.parameters(), lr=cfg.ppo.lr)

    save_dir = Path(output_dir) if output_dir else Path(cfg.save_dir) / "expert_id_ppo"
    run_name = f"expert_id_seed{seed}"
    log_path = Path(log_file) if log_file else None
    metrics_log: list[dict] = []

    t_start = time.time()
    for update in range(1, cfg.ppo.total_updates + 1):
        # Resample opponents occasionally
        if update % 5 == 1:
            for idx in range(cfg.ppo.num_envs):
                opp_name, _ = opponent_pool.sample(random)
                envs[idx] = make_opponent_env(cfg, opp_name, idx, random)
                batches[idx] = envs[idx].reset(seed=next_seed)
                next_seed += 1

        batch_data, batches, next_seed, stats = collect_expert_rollout(
            envs, batches, policy, experts, cfg, device, next_seed
        )

        metrics = ppo_update(
            policy, optimizer,
            self_features=batch_data["self_features"],
            candidate_features=batch_data["candidate_features"],
            global_features=batch_data["global_features"],
            candidate_mask=batch_data["candidate_mask"],
            target_index=batch_data["target_index"],
            old_log_prob=batch_data["log_prob"],
            returns=batch_data["returns"],
            advantages=batch_data["advantages"],
            clip_coef=cfg.ppo.clip_coef,
            ent_coef=cfg.ppo.ent_coef,
            vf_coef=cfg.ppo.vf_coef,
            max_grad_norm=cfg.ppo.max_grad_norm,
            epochs=cfg.ppo.epochs,
            minibatch_size=cfg.ppo.minibatch_size,
            device=device,
        )

        if update % cfg.log_every == 0 or update == 1:
            elapsed = time.time() - t_start
            print(f"[expert_id_ppo] update={update:5d} | "
                  f"reward={stats['episode_reward_mean']:+.3f} | "
                  f"eps={int(stats['episodes_finished']):3d} | "
                  f"loss={metrics['loss']:.4f} | "
                  f"ent={metrics['entropy']:.4f} | "
                  f"elapsed={elapsed:.1f}s")
            metrics_log.append({
                "update": update, "elapsed_sec": round(elapsed, 1),
                **{k: round(float(v), 6) for k, v in stats.items()},
                **{k: round(float(v), 6) for k, v in metrics.items()},
            })

        if update % cfg.checkpoint_every == 0 or update == cfg.ppo.total_updates:
            save_expert_checkpoint(save_dir, run_name, update, policy, optimizer, cfg)

    final_ckpt = str(save_dir / run_name / "ckpt_last.pt")
    if log_path:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "w") as f:
            for entry in metrics_log:
                f.write(json.dumps(entry) + "\n")

    print(f"[expert_id_ppo] done. final checkpoint: {final_ckpt}")
    return final_ckpt


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Expert-ID PPO Training")
    parser.add_argument("--config", default=None, help="YAML config path")
    parser.add_argument("--output_dir", required=True, help="Output directory for checkpoints")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr_scale", type=float, default=1.0)
    parser.add_argument("--ent_scale", type=float, default=1.0)
    parser.add_argument("--total_updates", type=int, default=None)
    parser.add_argument("--checkpoint_every", type=int, default=None)
    parser.add_argument("--eval_every", type=int, default=None)
    parser.add_argument("--log_file", default=None)
    args = parser.parse_args()

    train_expert_id_ppo(
        config_path=args.config,
        output_dir=args.output_dir,
        seed=args.seed,
        lr_scale=args.lr_scale,
        ent_scale=args.ent_scale,
        total_updates=args.total_updates,
        checkpoint_every=args.checkpoint_every,
        eval_every=args.eval_every,
        log_file=args.log_file,
    )


if __name__ == "__main__":
    main()
