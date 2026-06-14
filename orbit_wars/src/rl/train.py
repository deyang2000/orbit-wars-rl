"""
Orbit Wars RL — Training Loop

Collect rollout, compute returns/advantages, run PPO updates.
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from .config import TrainConfig, load_train_config
from .env import OrbitWarsEnv
from .features import TurnBatch, candidate_feature_dim, global_feature_dim, merge_batches, self_feature_dim
from .game_types import find_planet
from .opponents import SelfPlayOpponent, build_opponent
from .policy import AttentionPolicy, PlanetPolicy
from .ppo import ppo_update, sample_actions
from .bc_init_v2 import (
    load_bc_weights_fixed,
    freeze_actor_except_value_head,
    unfreeze_all,
    setup_optimizer_with_actor_freeze,
)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_checkpoint(
    save_dir: Path,
    run_name: str,
    update: int,
    policy: PlanetPolicy,
    optimizer: torch.optim.Optimizer,
    cfg: TrainConfig,
) -> None:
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


def collect_rollout(
    envs: list[OrbitWarsEnv],
    batches: list[TurnBatch],
    policy: PlanetPolicy,
    cfg: TrainConfig,
    device: torch.device,
    next_seed: int,
) -> tuple[dict, list[TurnBatch], int, dict[str, float]]:
    candidate_dim = candidate_feature_dim()
    self_rows: list[np.ndarray] = []
    candidate_rows: list[np.ndarray] = []
    global_rows: list[np.ndarray] = []
    candidate_masks: list[np.ndarray] = []
    target_indices: list[int] = []
    log_probs_list: list[float] = []
    values_list: list[float] = []
    groups_per_env: list[list[dict]] = [[] for _ in envs]
    episode_rewards: list[float] = []
    running_ep_rewards = [0.0 for _ in envs]

    for _step in range(cfg.ppo.rollout_steps):
        offsets = np.cumsum([0] + [b.self_features.shape[0] for b in batches[:-1]], dtype=np.int64)
        merged = merge_batches(batches)
        n_rows = merged.self_features.shape[0]
        row_values = np.zeros((n_rows,), dtype=np.float32)
        if n_rows > 0:
            with torch.inference_mode():
                logits, values = policy(
                    torch.from_numpy(merged.self_features).to(device),
                    torch.from_numpy(merged.candidate_features).to(device),
                    torch.from_numpy(merged.global_features).to(device),
                    torch.from_numpy(merged.candidate_mask).to(device).bool(),
                )
                tgt_idx, log_prob, _entropy = sample_actions(logits, deterministic=False)
                row_values = values.detach().cpu().numpy()
                tgt_idx_np = tgt_idx.detach().cpu().numpy()
                lp_np = log_prob.detach().cpu().numpy()
        else:
            tgt_idx_np = np.zeros((0,), dtype=np.int64)
            lp_np = np.zeros((0,), dtype=np.float32)

        next_batches: list[TurnBatch] = []
        for env_idx, env in enumerate(envs):
            batch = batches[env_idx]
            start = int(offsets[env_idx])
            moves: list[list[float | int]] = []
            group_indices: list[int] = []
            for local_idx, ctx in enumerate(batch.contexts):
                global_idx = start + local_idx
                self_rows.append(batch.self_features[local_idx])
                candidate_rows.append(batch.candidate_features[local_idx])
                global_rows.append(batch.global_features[local_idx])
                candidate_masks.append(batch.candidate_mask[local_idx])
                values_list.append(float(row_values[global_idx]))
                ti = int(tgt_idx_np[global_idx]) if n_rows > 0 else 0
                is_valid = (
                    ti > 0
                    and ti < len(ctx.candidate_ids)
                    and ctx.candidate_mask[ti]
                    and int(ctx.ship_counts[ti]) > 0
                )
                target_indices.append(ti)
                log_probs_list.append(float(lp_np[global_idx]) if n_rows > 0 else 0.0)
                group_indices.append(len(values_list) - 1)
                if not is_valid:
                    continue
                ships = int(ctx.ship_counts[ti])
                src_planet = find_planet(batch.state.planets, ctx.source_id)
                if src_planet is None or src_planet.ships < ships:
                    continue
                moves.append([ctx.source_id, float(ctx.target_angles[ti]), ships])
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
                next_batch = result.batch
            next_batches.append(next_batch)
        batches = next_batches

    n_vals = len(values_list)
    returns_arr = np.zeros(n_vals, dtype=np.float32)
    advantages_arr = np.zeros(n_vals, dtype=np.float32)

    # Build per-step value/reward/done/indices sequences for GAE
    step_values: list[list[float]] = [[] for _ in envs]
    step_rewards: list[list[float]] = [[] for _ in envs]
    step_dones: list[list[bool]] = [[] for _ in envs]
    step_indices: list[list[list[int]]] = [[] for _ in envs]

    for env_idx, groups in enumerate(groups_per_env):
        for group in groups:
            group_vals = [values_list[idx] for idx in group["indices"]]
            step_values[env_idx].append(np.mean(group_vals) if group_vals else 0.0)
            step_rewards[env_idx].append(group["reward"])
            step_dones[env_idx].append(group["done"])
            step_indices[env_idx].append(group["indices"])

    next_values = _bootstrap_values(policy, batches, device)

    for env_idx in range(len(envs)):
        v_seq = step_values[env_idx]
        r_seq = step_rewards[env_idx]
        d_seq = step_dones[env_idx]
        idx_seq = step_indices[env_idx]
        T = len(v_seq)
        if T == 0:
            continue
        gae = 0.0
        for t in reversed(range(T)):
            next_v = next_values[env_idx] if t == T - 1 else v_seq[t + 1]
            mask = 1.0 - float(d_seq[t])
            delta = r_seq[t] + cfg.ppo.gamma * next_v * mask - v_seq[t]
            gae = delta + cfg.ppo.gamma * cfg.ppo.gae_lambda * mask * gae
            for idx in idx_seq[t]:
                advantages_arr[idx] = gae
                returns_arr[idx] = gae + values_list[idx]

    batch_data = {
        "self_features": torch.from_numpy(np.array(self_rows, dtype=np.float32).reshape(-1, self_feature_dim())),
        "candidate_features": torch.from_numpy(np.array(candidate_rows, dtype=np.float32).reshape(-1, cfg.env.candidate_count, candidate_dim)),
        "global_features": torch.from_numpy(np.array(global_rows, dtype=np.float32).reshape(-1, global_feature_dim())),
        "candidate_mask": torch.from_numpy(np.array(candidate_masks, dtype=bool).reshape(-1, cfg.env.candidate_count)),
        "target_index": torch.tensor(target_indices, dtype=torch.long),
        "log_prob": torch.tensor(log_probs_list, dtype=torch.float32),
        "returns": torch.tensor(returns_arr, dtype=torch.float32),
        "advantages": torch.tensor(advantages_arr, dtype=torch.float32),
    }
    stats = {
        "episode_reward_mean": float(np.mean(episode_rewards)) if episode_rewards else 0.0,
        "episodes_finished": float(len(episode_rewards)),
        "samples": float(n_vals),
        "done_steps": float(sum(1 for env_idx in range(len(envs)) for _, _, d in zip(step_values[env_idx], step_rewards[env_idx], step_dones[env_idx]) if d)),
        "total_steps": float(sum(len(v) for v in step_values)),
        "episode_lengths": episode_rewards,  # actually rewards, renamed for clarity
    }
    return batch_data, batches, next_seed, stats


def _bootstrap_values(policy: PlanetPolicy, batches: list[TurnBatch], device: torch.device) -> list[float]:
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
    return [0.0 if b.self_features.shape[0] == 0 else float(v[int(offsets[i]):int(offsets[i]) + b.self_features.shape[0]].mean()) for i, b in enumerate(batches)]


def load_bc_weights(policy: PlanetPolicy, bc_checkpoint_path: str, device: torch.device) -> None:
    """Load BC-trained weights into PlanetPolicy. Value head stays randomly initialized."""
    ckpt = torch.load(bc_checkpoint_path, map_location=device, weights_only=False)
    bc_state = ckpt["model_state_dict"]
    policy_state = policy.state_dict()
    loaded = 0
    skipped = 0
    for key in policy_state:
        if key in bc_state and bc_state[key].shape == policy_state[key].shape:
            policy_state[key] = bc_state[key]
            loaded += 1
        else:
            skipped += 1
    policy.load_state_dict(policy_state)
    print(f"[load_bc] loaded {loaded} params, skipped {skipped} (value_head etc.) from {bc_checkpoint_path}")


def train(config_path: str, log_file: str | None = None) -> str:
    """
    Run full training loop.
    Returns path to the final checkpoint file.
    """
    cfg = load_train_config(config_path)
    seed_everything(cfg.seed)
    device = resolve_device(cfg.device)
    print(f"[train] device={device} opponent={cfg.opponent} total_updates={cfg.ppo.total_updates}")

    opponent = build_opponent(cfg.opponent, cfg=cfg, device=device)
    envs = [OrbitWarsEnv(cfg, opponent, env_index=idx) for idx in range(cfg.ppo.num_envs)]

    next_seed = cfg.seed
    batches = []
    for env in envs:
        batches.append(env.reset(seed=next_seed))
        next_seed += 1

    policy_cls = AttentionPolicy if cfg.model.policy_type == "attention" else PlanetPolicy
    policy = policy_cls(
        self_dim=self_feature_dim(),
        candidate_dim=candidate_feature_dim(),
        global_dim=global_feature_dim(),
        candidate_count=cfg.env.candidate_count,
        hidden_size=cfg.model.hidden_size,
    ).to(device)

    if isinstance(opponent, SelfPlayOpponent):
        opponent.sync_from(policy)

    if cfg.bc_init:
        load_info = load_bc_weights_fixed(policy, cfg.bc_init, device, strategy=cfg.bc_init_strategy)
        print(f"[train] bc_init_v2: strategy={load_info['strategy']} "
              f"vh_from_bc={load_info['value_head_from_bc']} "
              f"th_from_bc={load_info['target_head_from_bc']} "
              f"loaded={len(load_info['loaded_keys'])} skipped={len(load_info['skipped_keys'])}")

    # Value-head warmup phase: freeze actor, train only critic
    if cfg.bc_value_warmup > 0 and cfg.bc_init:
        freeze_actor_except_value_head(policy)
        warmup_opt = torch.optim.Adam(
            filter(lambda p: p.requires_grad, policy.parameters()), lr=cfg.ppo.lr
        )
        print(f"[train] value warmup: {cfg.bc_value_warmup} updates (actor frozen, critic only)")
        for wu in range(1, cfg.bc_value_warmup + 1):
            batch_data, batches, next_seed, stats = collect_rollout(
                envs, batches, policy, cfg, device, next_seed
            )
            w_metrics = ppo_update(
                policy, warmup_opt,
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
            if wu % cfg.log_every == 0:
                print(f"[train] warmup={wu:3d}/{cfg.bc_value_warmup} val_loss={w_metrics['value_loss']:.4f} "
                      f"reward={stats['episode_reward_mean']:+.3f}")
        unfreeze_all(policy)

    # Optimizer with per-group LR if warmup was used
    if cfg.bc_value_warmup > 0 and cfg.bc_init:
        optimizer = setup_optimizer_with_actor_freeze(
            policy, lr=cfg.ppo.lr, actor_lr_scale=cfg.bc_actor_lr_scale
        )
        print(f"[train] optimizer: actor_lr={cfg.ppo.lr * cfg.bc_actor_lr_scale:.2e} "
              f"critic_lr={cfg.ppo.lr:.2e}")
    else:
        optimizer = torch.optim.Adam(policy.parameters(), lr=cfg.ppo.lr)
    save_dir = Path(cfg.save_dir)
    log_path = Path(log_file) if log_file else None
    metrics_log: list[dict] = []

    t_start = time.time()
    for update in range(1, cfg.ppo.total_updates + 1):
        batch_data, batches, next_seed, stats = collect_rollout(
            envs, batches, policy, cfg, device, next_seed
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
        if isinstance(opponent, SelfPlayOpponent) and update % cfg.self_play_update_interval == 0:
            opponent.sync_from(policy)

        if update % cfg.log_every == 0:
            elapsed = time.time() - t_start
            print(
                f"[train] update={update:5d} | "
                f"reward={stats['episode_reward_mean']:+.3f} | "
                f"eps={int(stats['episodes_finished']):3d} | "
                f"samples={int(stats['samples']):5d} | "
                f"loss={metrics['loss']:.4f} | "
                f"elapsed={elapsed:.1f}s"
            )
            metrics_log.append({
                "update": update,
                "elapsed_sec": round(elapsed, 1),
                **{k: round(float(v), 6) for k, v in stats.items() if not isinstance(v, (list, tuple, dict))},
                **{k: round(float(v), 6) for k, v in metrics.items()},
            })

        if update % cfg.checkpoint_every == 0 or update == cfg.ppo.total_updates:
            save_checkpoint(save_dir, cfg.run_name, update, policy, optimizer, cfg)

    # Final save
    final_ckpt = str(save_dir / cfg.run_name / "ckpt_last.pt")
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "w") as f:
            for entry in metrics_log:
                f.write(json.dumps(entry) + "\n")

    print(f"[train] done. final checkpoint: {final_ckpt}")
    return final_ckpt
