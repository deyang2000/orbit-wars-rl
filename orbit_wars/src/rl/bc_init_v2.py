"""
Orbit Wars RL — BC Weight Initialization v2

Corrected BC→PPO warm-start: load BC encoder + target_head weights,
reinit ONLY value_head, with sanity checks and configurable strategy.

STRATEGY (方案 A): load_state_dict first, THEN reinit value_head.
This avoids the bug where load_state_dict overwrites reinit'd heads.

Default: 'value_only' — keep BC encoder + target_head, reinit only value_head.
Ablation variants: 'none' (vanilla), 'reinit_both' (reinit target + value).
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from .policy import PlanetPolicy


def load_bc_weights_fixed(
    policy: PlanetPolicy,
    bc_path: str,
    device: torch.device,
    strategy: str = "value_only",
) -> dict[str, Any]:
    """Load BC weights into PlanetPolicy with configurable head init.

    CORRECT ORDER: load_state_dict first, THEN reinit heads.
    This avoids load_state_dict overwriting already-reinitted heads.

    Strategy options:
      - 'value_only': reinit only value_head (DEFAULT — preserves BC policy head)
      - 'none': vanilla load (no reinit — value_head stays random Kaiming)
      - 'reinit_both': reinit both target_head and value_head (ablation)

    Returns dict with loaded_keys, skipped_keys, sanity checks.
    """
    ckpt = torch.load(bc_path, map_location=device, weights_only=False)
    bc_state = ckpt["model_state_dict"]
    ps = policy.state_dict()

    loaded_keys: list[str] = []
    skipped_keys: list[str] = []
    value_head_keys = [k for k in ps if "value_head" in k]
    target_head_keys = [k for k in ps if "target_head" in k]

    # Step 1: copy BC-compatible weights into policy state dict
    for k in ps:
        if k in bc_state and bc_state[k].shape == ps[k].shape:
            ps[k] = bc_state[k]
            loaded_keys.append(k)
        else:
            skipped_keys.append(k)

    # Step 2: load BC weights FIRST (before reinit)
    policy.load_state_dict(ps)

    # Step 3: sanity check BEFORE reinit
    pre_sanity = {}
    if strategy == "value_only":
        pre_sanity["value_head"] = _head_sanity(policy.value_head, "value_head", tag="pre_reinit")
    elif strategy == "reinit_both":
        pre_sanity["value_head"] = _head_sanity(policy.value_head, "value_head", tag="pre_reinit")
        pre_sanity["target_head"] = _head_sanity(policy.target_head, "target_head", tag="pre_reinit")

    # Step 4: reinit heads AFTER loading (方案 A — safe order)
    if strategy == "value_only":
        reinit_head(policy.value_head)
    elif strategy == "reinit_both":
        reinit_head(policy.target_head)
        reinit_head(policy.value_head)

    # Step 5: sanity check AFTER reinit
    post_sanity = {}
    if strategy == "value_only":
        post_sanity["value_head"] = _head_sanity(policy.value_head, "value_head", tag="post_reinit")
    elif strategy == "reinit_both":
        post_sanity["value_head"] = _head_sanity(policy.value_head, "value_head", tag="post_reinit")
        post_sanity["target_head"] = _head_sanity(policy.target_head, "target_head", tag="post_reinit")

    # Verify: value_head should NOT be from BC
    vh_loaded = any("value_head" in k for k in loaded_keys)
    th_loaded = any("target_head" in k for k in loaded_keys)

    return {
        "loaded_keys": loaded_keys,
        "skipped_keys": skipped_keys,
        "value_head_from_bc": vh_loaded,
        "target_head_from_bc": th_loaded,
        "val_acc": ckpt.get("val_acc", 0.0),
        "strategy": strategy,
        "pre_sanity": pre_sanity,
        "post_sanity": post_sanity,
    }


def reinit_head(head: nn.Sequential, gain: float = 0.01) -> None:
    """Orthogonal reinit for a Sequential head (Linear -> ReLU -> Linear).

    Uses orthogonal init with small gain to start value predictions near zero,
    preventing gradient explosion from random Kaiming init.
    """
    for layer in head:
        if isinstance(layer, nn.Linear):
            nn.init.orthogonal_(layer.weight, gain=gain)
            if layer.bias is not None:
                nn.init.constant_(layer.bias, 0.0)


def _head_sanity(head: nn.Sequential, name: str, tag: str) -> dict[str, float]:
    """Record first-layer weight norm and checksum for sanity checking."""
    first_linear = head[0]
    w = first_linear.weight
    norm = w.norm().item()
    cksum = w.sum().item()
    print(f"  [sanity] {name} {tag}: weight_norm={norm:.4f} checksum={cksum:.4f}")
    return {"norm": norm, "checksum": cksum}


def setup_optimizer_with_actor_freeze(
    policy: PlanetPolicy,
    lr: float,
    actor_lr_scale: float = 0.1,
) -> torch.optim.Adam:
    """Create optimizer with per-parameter learning rates.

    When bc_value_warmup is active:
      - value_head params get full LR
      - actor params get scaled-down LR (default 0.1x)
    """
    value_params = []
    actor_params = []
    for name, param in policy.named_parameters():
        if "value_head" in name:
            value_params.append(param)
        else:
            actor_params.append(param)

    param_groups = [
        {"params": value_params, "lr": lr, "name": "value_head"},
        {"params": actor_params, "lr": lr * actor_lr_scale, "name": "actor"},
    ]
    return torch.optim.Adam(param_groups)


def freeze_actor_except_value_head(policy: PlanetPolicy) -> None:
    """Freeze all parameters except value_head for critic warmup phase."""
    for name, param in policy.named_parameters():
        param.requires_grad = ("value_head" in name)
    frozen = sum(1 for p in policy.parameters() if not p.requires_grad)
    trainable = sum(1 for p in policy.parameters() if p.requires_grad)
    print(f"[freeze] frozen={frozen} trainable={trainable} (value_head only)")


def unfreeze_all(policy: PlanetPolicy) -> None:
    """Unfreeze all parameters."""
    for param in policy.parameters():
        param.requires_grad = True
    print(f"[unfreeze] all {sum(1 for _ in policy.parameters())} params trainable")
