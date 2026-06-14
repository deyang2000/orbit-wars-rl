"""
Orbit Wars RL — Policy Network

PlanetPolicy: MLP-based policy that outputs target logits and state value.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class PlanetPolicy(nn.Module):
    def __init__(
        self,
        self_dim: int,
        candidate_dim: int,
        global_dim: int,
        candidate_count: int,
        hidden_size: int = 128,
    ) -> None:
        super().__init__()
        self.candidate_count = candidate_count
        self.self_encoder = nn.Sequential(
            nn.Linear(self_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        )
        self.global_encoder = nn.Sequential(
            nn.Linear(global_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        )
        self.candidate_encoder = nn.Sequential(
            nn.Linear(candidate_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        )
        self.target_head = nn.Sequential(
            nn.Linear(hidden_size * 3, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )
        self.value_head = nn.Sequential(
            nn.Linear(hidden_size * 3, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )

    def forward(
        self,
        self_features: torch.Tensor,
        candidate_features: torch.Tensor,
        global_features: torch.Tensor,
        candidate_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self_hidden = self.self_encoder(self_features)
        global_hidden = self.global_encoder(global_features)
        candidate_hidden = self.candidate_encoder(candidate_features)

        expanded_self = self_hidden.unsqueeze(1).expand(-1, self.candidate_count, -1)
        expanded_global = global_hidden.unsqueeze(1).expand(-1, self.candidate_count, -1)
        joint = torch.cat([expanded_self, expanded_global, candidate_hidden], dim=-1)

        target_logits = self.target_head(joint).squeeze(-1)
        target_logits = target_logits.masked_fill(~candidate_mask, torch.finfo(target_logits.dtype).min)

        pooled_candidates = candidate_hidden.mean(dim=1)
        value = self.value_head(torch.cat([self_hidden, global_hidden, pooled_candidates], dim=-1)).squeeze(-1)

        return target_logits, value


class AttentionPolicy(nn.Module):
    """PlanetPolicy with cross-candidate self-attention and deeper encoders."""

    def __init__(
        self,
        self_dim: int,
        candidate_dim: int,
        global_dim: int,
        candidate_count: int,
        hidden_size: int = 256,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.candidate_count = candidate_count
        self.self_encoder = _make_mlp(self_dim, hidden_size, 3)
        self.global_encoder = _make_mlp(global_dim, hidden_size, 3)
        self.candidate_encoder = _make_mlp(candidate_dim, hidden_size, 3)
        self.joint_proj = nn.Linear(hidden_size * 3, hidden_size)
        self.attention = nn.MultiheadAttention(
            hidden_size, num_heads, batch_first=True, dropout=0.0
        )
        self.target_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )
        self.value_head = nn.Sequential(
            nn.Linear(hidden_size * 3, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )

    def forward(
        self,
        self_features: torch.Tensor,
        candidate_features: torch.Tensor,
        global_features: torch.Tensor,
        candidate_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, K = candidate_features.shape[0], self.candidate_count
        self_hidden = self.self_encoder(self_features)       # [B, H]
        global_hidden = self.global_encoder(global_features) # [B, H]
        candidate_hidden = self.candidate_encoder(candidate_features)  # [B, K, H]

        expanded_self = self_hidden.unsqueeze(1).expand(-1, K, -1)
        expanded_global = global_hidden.unsqueeze(1).expand(-1, K, -1)
        joint = torch.cat([expanded_self, expanded_global, candidate_hidden], dim=-1)
        joint = self.joint_proj(joint)  # [B, K, H]

        # Self-attention over candidates, masking invalid ones
        attn_mask = ~candidate_mask  # True = ignore
        attn_out, _ = self.attention(joint, joint, joint, key_padding_mask=attn_mask)
        joint = joint + attn_out  # residual

        target_logits = self.target_head(joint).squeeze(-1)
        target_logits = target_logits.masked_fill(~candidate_mask, torch.finfo(target_logits.dtype).min)

        pooled = candidate_hidden.mean(dim=1)
        value = self.value_head(torch.cat([self_hidden, global_hidden, pooled], dim=-1)).squeeze(-1)

        return target_logits, value


def _make_mlp(in_dim: int, hidden_size: int, num_layers: int) -> nn.Sequential:
    layers = []
    for i in range(num_layers):
        layers.append(nn.Linear(in_dim if i == 0 else hidden_size, hidden_size))
        layers.append(nn.ReLU())
    return nn.Sequential(*layers)
