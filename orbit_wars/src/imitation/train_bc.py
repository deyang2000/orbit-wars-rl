"""
Orbit Wars — Behavior Cloning Trainer

Trains a small MLP classifier to predict action_id (candidate_index) from encoded features.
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
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

_ORBIT_WARS_ROOT = _os.environ.get("ORBIT_WARS_ROOT", str(_Path(__file__).resolve().parent.parent))
if _ORBIT_WARS_ROOT not in sys.path:
    sys.path.insert(0, _ORBIT_WARS_ROOT)
if f"{_ORBIT_WARS_ROOT}/src" not in sys.path:
    sys.path.insert(0, f"{_ORBIT_WARS_ROOT}/src")

from rl.features import self_feature_dim, candidate_feature_dim, global_feature_dim
from rl.config import EnvConfig
from imitation.dataset import BCDataset, collate_bc


class BCPolicy(nn.Module):
    """MLP policy for behavior cloning. Predicts candidate_index from encoded features."""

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

    def forward(
        self,
        self_features: torch.Tensor,
        candidate_features: torch.Tensor,
        global_features: torch.Tensor,
        candidate_mask: torch.Tensor,
    ) -> torch.Tensor:
        self_hidden = self.self_encoder(self_features)
        global_hidden = self.global_encoder(global_features)
        candidate_hidden = self.candidate_encoder(candidate_features)

        expanded_self = self_hidden.unsqueeze(1).expand(-1, self.candidate_count, -1)
        expanded_global = global_hidden.unsqueeze(1).expand(-1, self.candidate_count, -1)
        joint = torch.cat([expanded_self, expanded_global, candidate_hidden], dim=-1)

        target_logits = self.target_head(joint).squeeze(-1)
        target_logits = target_logits.masked_fill(~candidate_mask, -1e4)
        target_logits = torch.clamp(target_logits, -1e4, 1e4)
        return target_logits


def train_bc(
    transitions_file: str,
    output_dir: str = "",
    epochs: int = 30,
    batch_size: int = 64,
    lr: float = 1e-3,
    hidden_size: int = 128,
    device_str: str = "auto",
    noop_max_ratio: float = 0.3,
    class_weight_scale: float = 2.0,
) -> dict[str, Any]:
    if not output_dir:
        output_dir = os.path.join(_ORBIT_WARS_ROOT, "checkpoints/bc")
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    if device_str == "cpu":
        device = torch.device("cpu")
    elif device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    env_cfg = EnvConfig()
    candidate_count = env_cfg.candidate_count

    # Load dataset (with no-op downsampling)
    dataset = BCDataset(transitions_file, candidate_count=candidate_count,
                        include_noop=True, noop_max_ratio=noop_max_ratio)
    if len(dataset) == 0:
        print("ERROR: No valid training samples found.")
        return {"error": "no samples"}

    # Train/val split: 80/20
    n_train = int(0.8 * len(dataset))
    n_val = len(dataset) - n_train
    train_ds, val_ds = torch.utils.data.random_split(dataset, [n_train, n_val])
    print(f"Train: {n_train}, Val: {n_val}")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_bc, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_bc)

    # Build model
    model = BCPolicy(
        self_dim=self_feature_dim(),
        candidate_dim=candidate_feature_dim(),
        global_dim=global_feature_dim(),
        candidate_count=candidate_count,
        hidden_size=hidden_size,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # Compute class weights from training data
    label_counts = torch.zeros(candidate_count, dtype=torch.float32)
    for i in range(len(train_ds)):
        ci = train_ds[i]["candidate_index"].item()
        if 0 <= ci < candidate_count:
            label_counts[ci] += 1
    # Smooth and invert for class weights; handle empty classes safely
    label_counts = label_counts.clamp(min=0.5)  # avoid div-by-zero, give minimal weight
    class_weights = (1.0 / label_counts) ** 0.5
    class_weights = class_weights / class_weights.clamp(min=0.01).mean()
    class_weights = class_weights.clamp(0.1, class_weight_scale)
    class_weights = class_weights.to(device)
    print(f"Class weights: min={class_weights.min():.2f} max={class_weights.max():.2f}")
    print(f"Label counts: {[int(x) for x in label_counts.tolist()]}")

    loss_fn = nn.CrossEntropyLoss(weight=class_weights, reduction="none")

    metrics_history: list[dict[str, float]] = []
    best_val_acc = 0.0

    for epoch in range(epochs):
        # Train
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for batch in train_loader:
            self_f = batch["self_features"].to(device)
            cand_f = batch["candidate_features"].to(device)
            glob_f = batch["global_features"].to(device)
            mask = batch["candidate_mask"].to(device)
            labels = batch["candidate_index"].to(device)
            weights = batch["weight"].to(device)

            logits = model(self_f, cand_f, glob_f, mask)
            loss_per_sample = loss_fn(logits, labels)
            loss = (loss_per_sample * weights).mean()

            if not torch.isfinite(loss):
                bad_batch = {k: v.tolist() for k, v in batch.items()
                           if isinstance(v, torch.Tensor)}
                bad_path = output_path / "bad_batch_debug.json"
                with open(bad_path, "w") as bf:
                    json.dump({"logits_range": [float(logits.min()), float(logits.max())],
                               "loss_per_sample": loss_per_sample.tolist()}, bf)
                print(f"FATAL: non-finite loss at epoch {epoch+1}. Saved {bad_path}")
                return {"error": "non-finite loss", "bad_batch": str(bad_path)}

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            preds = logits.argmax(dim=-1)
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)

        train_acc = train_correct / max(train_total, 1)

        # Validate
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.inference_mode():
            for batch in val_loader:
                self_f = batch["self_features"].to(device)
                cand_f = batch["candidate_features"].to(device)
                glob_f = batch["global_features"].to(device)
                mask = batch["candidate_mask"].to(device)
                labels = batch["candidate_index"].to(device)
                weights = batch["weight"].to(device)

                logits = model(self_f, cand_f, glob_f, mask)
                loss_per_sample = loss_fn(logits, labels)
                val_loss += (loss_per_sample * weights).mean().item()
                preds = logits.argmax(dim=-1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        val_acc = val_correct / max(val_total, 1)

        metrics = {
            "epoch": epoch + 1,
            "train_loss": round(train_loss / max(len(train_loader), 1), 4),
            "train_acc": round(train_acc, 4),
            "val_loss": round(val_loss / max(len(val_loader), 1), 4),
            "val_acc": round(val_acc, 4),
        }
        metrics_history.append(metrics)
        print(f"  epoch {epoch+1:3d}/{epochs}  "
              f"train_loss={metrics['train_loss']:.4f}  train_acc={metrics['train_acc']:.4f}  "
              f"val_loss={metrics['val_loss']:.4f}  val_acc={metrics['val_acc']:.4f}")

        # Save best
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            checkpoint = {
                "model_state_dict": model.state_dict(),
                "candidate_count": candidate_count,
                "self_dim": self_feature_dim(),
                "candidate_dim": candidate_feature_dim(),
                "global_dim": global_feature_dim(),
                "hidden_size": hidden_size,
                "val_acc": val_acc,
                "metrics": metrics_history,
            }
            torch.save(checkpoint, output_path / "bc_best.pt")

    # Save last
    torch.save(checkpoint, output_path / "bc_last.pt")

    # Save metrics
    with open(output_path / "bc_metrics.json", "w") as f:
        json.dump({"best_val_acc": best_val_acc, "history": metrics_history}, f, indent=2)
        f.write("\n")

    print(f"\nBest val_acc: {best_val_acc:.4f}")
    print(f"Checkpoint: {output_path / 'bc_best.pt'}")
    return {"best_val_acc": best_val_acc, "checkpoint": str(output_path / "bc_best.pt")}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BC policy from expert traces")
    parser.add_argument("--transitions", dest="transitions_file",
                        default="data/traces/baseline_vs_random/transitions.jsonl")
    parser.add_argument("--output_dir", default="checkpoints/bc")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden_size", type=int, default=128)
    parser.add_argument("--device", dest="device_str", default="auto")
    args = parser.parse_args()
    train_bc(**vars(args))


if __name__ == "__main__":
    main()
