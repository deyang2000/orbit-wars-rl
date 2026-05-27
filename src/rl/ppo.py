"""
Orbit Wars RL — PPO Utilities

Action sampling, log-prob computation, and PPO update.
"""
from __future__ import annotations

import torch
from torch.distributions import Categorical


def sample_actions(
    target_logits: torch.Tensor,
    deterministic: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Sample actions from target logits.
    Returns: (target_index, log_prob, entropy)
    """
    safe_logits = _safe_target_logits(target_logits)
    dist = Categorical(logits=safe_logits)
    target_index = safe_logits.argmax(dim=-1) if deterministic else dist.sample()
    log_prob = dist.log_prob(target_index)
    entropy = dist.entropy()
    return target_index, log_prob, entropy


def action_log_prob_and_entropy(
    target_logits: torch.Tensor,
    target_index: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    safe_logits = _safe_target_logits(target_logits)
    dist = Categorical(logits=safe_logits)
    log_prob = dist.log_prob(target_index)
    entropy = dist.entropy()
    return log_prob, entropy


def _safe_target_logits(target_logits: torch.Tensor) -> torch.Tensor:
    invalid_rows = ~torch.isfinite(target_logits).any(dim=-1)
    if not invalid_rows.any():
        return target_logits
    safe_logits = target_logits.clone()
    safe_logits[invalid_rows, 0] = 0.0
    return safe_logits


def ppo_update(
    policy: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    self_features: torch.Tensor,
    candidate_features: torch.Tensor,
    global_features: torch.Tensor,
    candidate_mask: torch.Tensor,
    target_index: torch.Tensor,
    old_log_prob: torch.Tensor,
    returns: torch.Tensor,
    advantages: torch.Tensor,
    *,
    clip_coef: float = 0.2,
    ent_coef: float = 0.01,
    vf_coef: float = 0.5,
    max_grad_norm: float = 0.5,
    epochs: int = 4,
    minibatch_size: int = 256,
    device: torch.device,
) -> dict[str, float]:
    """
    Run PPO update on collected rollout data.
    """
    n = self_features.shape[0]
    if n == 0:
        return {"loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}

    self_f = self_features.to(device)
    cand_f = candidate_features.to(device)
    glob_f = global_features.to(device)
    mask = candidate_mask.to(device).bool()
    old_lp = old_log_prob.to(device)
    tgt_idx = target_index.to(device)
    ret = returns.to(device)
    adv = advantages.to(device)
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)

    minibatch_size = min(n, max(1, minibatch_size))
    metrics = {"loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}
    updates = 0

    for _ in range(epochs):
        order = torch.randperm(n, device=device)
        for start in range(0, n, minibatch_size):
            idx = order[start: start + minibatch_size]
            new_logits, new_value = policy(self_f[idx], cand_f[idx], glob_f[idx], mask[idx])
            new_lp, entropy = action_log_prob_and_entropy(new_logits, tgt_idx[idx])

            ratio = (new_lp - old_lp[idx]).exp()
            surr1 = -adv[idx] * ratio
            surr2 = -adv[idx] * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
            policy_loss = torch.maximum(surr1, surr2).mean()
            value_loss = 0.5 * (ret[idx] - new_value).pow(2).mean()
            entropy_mean = entropy.mean()
            loss = policy_loss + vf_coef * value_loss - ent_coef * entropy_mean

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm)
            optimizer.step()

            metrics["loss"] += float(loss.detach().cpu())
            metrics["policy_loss"] += float(policy_loss.detach().cpu())
            metrics["value_loss"] += float(value_loss.detach().cpu())
            metrics["entropy"] += float(entropy_mean.detach().cpu())
            updates += 1

    return {key: value / max(updates, 1) for key, value in metrics.items()}
