"""
Orbit Wars — BC Dataset (performance-fixed)

Pre-tensorizes all features in __init__. __getitem__ is O(1) index lookup.
Supports no-op downsampling and NaN/Inf filtering.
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

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

_ORBIT_WARS_ROOT = _os.environ.get("ORBIT_WARS_ROOT", str(_Path(__file__).resolve().parent.parent))
sys.path.insert(0, _ORBIT_WARS_ROOT)
sys.path.insert(0, f"{_ORBIT_WARS_ROOT}/src")

from rl.features import self_feature_dim, candidate_feature_dim, global_feature_dim
from rl.config import EnvConfig


class BCDataset(Dataset):
    def __init__(
        self,
        transitions_file: str | Path,
        candidate_count: int = 8,
        agent_filter: str | None = None,
        min_candidate_index: int = 1,
        include_noop: bool = True,
        noop_max_ratio: float = 0.3,
    ) -> None:
        self.candidate_count = candidate_count
        self.self_dim = self_feature_dim()
        self.candidate_dim = candidate_feature_dim()
        self.global_dim = global_feature_dim()

        # Collect raw samples first
        raw_noop: list[dict] = []
        raw_action: list[dict] = []
        skipped_no_features = 0
        skipped_invalid = 0
        skipped_nan = 0
        skipped_masked_target = 0

        with open(transitions_file) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                t = json.loads(line)

                if agent_filter and t.get("agent_name") != agent_filter:
                    continue
                if "self_features" not in t:
                    skipped_no_features += 1
                    continue

                ci = t.get("candidate_index", 0)
                if ci < 0 or ci >= candidate_count:
                    skipped_invalid += 1
                    continue

                # Check for NaN/Inf in features
                if self._has_bad_values(t):
                    skipped_nan += 1
                    continue

                # Discard if encoder masks the expert's own action as invalid.
                # Otherwise BCE loss receives -inf logit for the true class => Infinity loss.
                cm = t.get("candidate_mask", None)
                if cm is not None:
                    cm_arr = np.asarray(cm, dtype=bool)
                    if len(cm_arr) > ci and not cm_arr[ci]:
                        skipped_masked_target += 1
                        continue

                if ci == 0:
                    raw_noop.append(t)
                else:
                    raw_action.append(t)

        # Downsample no-ops
        if include_noop and raw_noop:
            max_noop = int(len(raw_action) * noop_max_ratio / max(1.0 - noop_max_ratio, 0.01))
            max_noop = max(max_noop, min(len(raw_noop), len(raw_action) // 5))
            if len(raw_noop) > max_noop:
                rng = np.random.RandomState(42)
                idxs = rng.choice(len(raw_noop), size=max_noop, replace=False)
                raw_noop = [raw_noop[i] for i in idxs]

        all_raw = raw_action + (raw_noop if include_noop else [])

        # Pre-tensorize all features
        n = len(all_raw)
        self.self_features = torch.zeros(n, self.self_dim, dtype=torch.float32)
        self.candidate_features = torch.zeros(n, candidate_count, self.candidate_dim, dtype=torch.float32)
        self.global_features = torch.zeros(n, self.global_dim, dtype=torch.float32)
        self.candidate_masks = torch.zeros(n, candidate_count, dtype=torch.bool)
        self.candidate_indices = torch.zeros(n, dtype=torch.long)
        self.weights = torch.ones(n, dtype=torch.float32)

        for i, t in enumerate(all_raw):
            sf = np.asarray(t["self_features"], dtype=np.float32)
            cf = np.asarray(t["candidate_features"], dtype=np.float32).reshape(candidate_count, self.candidate_dim)
            gf = np.asarray(t["global_features"], dtype=np.float32)
            mask = np.asarray(t["candidate_mask"], dtype=bool)
            ci = int(t["candidate_index"])
            w = float(t.get("winner_weight", 1.0))

            self.self_features[i] = torch.from_numpy(sf)
            self.candidate_features[i] = torch.from_numpy(cf)
            self.global_features[i] = torch.from_numpy(gf)
            self.candidate_masks[i] = torch.from_numpy(mask)
            self.candidate_indices[i] = ci
            self.weights[i] = w if np.isfinite(w) and w > 0 else 0.1

        print(f"BCDataset: {n} samples from {transitions_file}")
        print(f"  actions: {len(raw_action)}  no_ops: {len(raw_noop) if include_noop else 'excluded'}")
        print(f"  skipped: {skipped_no_features} no_features, {skipped_invalid} invalid, {skipped_nan} NaN/Inf, {skipped_masked_target} masked_target")

    @staticmethod
    def _has_bad_values(t: dict) -> bool:
        for key in ("self_features", "candidate_features", "global_features"):
            arr = t.get(key)
            if arr is None:
                return True
            try:
                a = np.asarray(arr, dtype=np.float32)
                if not np.isfinite(a).all():
                    return True
            except Exception:
                return True
        ci = t.get("candidate_index", -1)
        if not isinstance(ci, (int, float)) or not np.isfinite(float(ci)):
            return True
        return False

    def __len__(self) -> int:
        return len(self.candidate_indices)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "self_features": self.self_features[idx],
            "candidate_features": self.candidate_features[idx],
            "global_features": self.global_features[idx],
            "candidate_mask": self.candidate_masks[idx],
            "candidate_index": self.candidate_indices[idx],
            "weight": self.weights[idx],
        }


def collate_bc(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    return {
        "self_features": torch.stack([b["self_features"] for b in batch]),
        "candidate_features": torch.stack([b["candidate_features"] for b in batch]),
        "global_features": torch.stack([b["global_features"] for b in batch]),
        "candidate_mask": torch.stack([b["candidate_mask"] for b in batch]),
        "candidate_index": torch.stack([b["candidate_index"] for b in batch]),
        "weight": torch.stack([b["weight"] for b in batch]),
    }
