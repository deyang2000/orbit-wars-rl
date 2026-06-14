"""Phase 53E: Adaptive Opponent Pool with dynamic weight computation.

Core types and logic for opponent tracking, EMA weight updates, recall bonus,
category caps, and checkpoint-aware serialization.
"""
from __future__ import annotations

import bisect
import copy
import json
import math
import os
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np


# ── Opponent entry ───────────────────────────────────────────────────────

@dataclass
class OpponentEntry:
    opponent_id: str
    opponent_type: str  # random, active_random, bc, self_snapshot, phase50, rule, community
    path: Optional[str] = None  # checkpoint path for snapshot/bc agents

    # Weights
    min_weight: float = 0.03
    max_weight: float = 0.35
    current_weight: float = 0.10
    category: str = "core"  # core, self_play, hard

    # Performance tracking
    ema_wr: float = 0.50
    recent_wr: float = 0.50
    ema_decay: float = 0.75

    # Activity tracking
    times_played: int = 0
    times_evaled: int = 0
    last_played_step: int = 0
    last_eval_step: int = 0

    # Derived
    hardness_score: float = 0.0
    recall_bonus: float = 0.0

    # Train/eval flags
    enabled_train: bool = True
    enabled_eval: bool = True

    notes: str = ""

    def update_ema_wr(self, recent_wr: float) -> None:
        self.recent_wr = recent_wr
        if self.times_evaled == 0:
            self.ema_wr = recent_wr
        else:
            self.ema_wr = self.ema_decay * self.ema_wr + (1 - self.ema_decay) * recent_wr
        self.times_evaled += 1

    def compute_hardness(self, target_wr: float = 0.60, sigma: float = 0.20) -> float:
        """Hardness: Gaussian centred at target_wr. High near target, low at extremes."""
        h = math.exp(-((self.ema_wr - target_wr) ** 2) / (2 * sigma ** 2))
        # Suppress if too easy (>90% WR)
        if self.ema_wr > 0.90:
            h *= 0.25
        # Suppress if too hard (<20% WR)
        if self.ema_wr < 0.20:
            h *= 0.50
        # Boost if in high-value training zone (40-75% WR)
        if 0.40 <= self.ema_wr <= 0.75:
            h *= 1.2
        self.hardness_score = h
        return h

    def compute_recall_bonus(self, current_step: int, eval_every: int) -> float:
        """Forgetting bonus: increases weight if opponent hasn't been played recently."""
        if self.last_played_step <= 0:
            self.recall_bonus = 0.0
            return 0.0
        periods = (current_step - self.last_played_step) / max(1, eval_every)
        self.recall_bonus = min(0.50, 0.08 * periods)
        return self.recall_bonus

    def to_dict(self) -> dict:
        return {
            'opponent_id': self.opponent_id,
            'opponent_type': self.opponent_type,
            'path': self.path,
            'min_weight': float(self.min_weight), 'max_weight': float(self.max_weight),
            'current_weight': float(self.current_weight), 'category': self.category,
            'ema_wr': float(self.ema_wr), 'recent_wr': float(self.recent_wr),
            'hardness_score': float(self.hardness_score), 'recall_bonus': float(self.recall_bonus),
            'times_played': int(self.times_played), 'times_evaled': int(self.times_evaled),
            'last_played_step': int(self.last_played_step), 'last_eval_step': int(self.last_eval_step),
            'enabled_train': bool(self.enabled_train), 'enabled_eval': bool(self.enabled_eval),
            'notes': str(self.notes),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "OpponentEntry":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


# ── Adaptive opponent pool ───────────────────────────────────────────────

DEFAULT_CATEGORY_CAPS = {
    "core": (0.25, 0.45),     # random + active_random + bc
    "self_play": (0.35, 0.60), # self snapshots
    "hard": (0.00, 0.30),      # champion / rule / community
}

HARDNESS_SCALE = 1.0


class AdaptiveOpponentPool:
    def __init__(
        self,
        eval_every: int = 50000,
        target_wr: float = 0.60,
        sigma: float = 0.20,
        category_caps: dict | None = None,
        ema_decay: float = 0.75,
    ):
        self.opponents: dict[str, OpponentEntry] = {}
        self.eval_every = eval_every
        self.target_wr = target_wr
        self.sigma = sigma
        self.category_caps = category_caps or DEFAULT_CATEGORY_CAPS
        self.ema_decay = ema_decay
        self._snapshot_counter = 0

    # ── Registration ──

    def register(
        self,
        opponent_id: str,
        opponent_type: str,
        path: str | None = None,
        min_weight: float = 0.03,
        max_weight: float = 0.35,
        category: str = "core",
        enabled_train: bool = True,
        enabled_eval: bool = True,
        notes: str = "",
    ) -> OpponentEntry:
        entry = OpponentEntry(
            opponent_id=opponent_id,
            opponent_type=opponent_type,
            path=path,
            min_weight=min_weight,
            max_weight=max_weight,
            current_weight=0.10,
            category=category,
            ema_wr=0.50,
            recent_wr=0.50,
            ema_decay=self.ema_decay,
            enabled_train=enabled_train,
            enabled_eval=enabled_eval,
            notes=notes,
        )
        self.opponents[opponent_id] = entry
        return entry

    def register_snapshot(self, path: str, notes: str = "") -> OpponentEntry:
        self._snapshot_counter += 1
        oid = f"self_snap_{self._snapshot_counter:03d}"
        return self.register(
            opponent_id=oid,
            opponent_type="self_snapshot",
            path=path,
            min_weight=0.05,
            max_weight=0.30,
            category="self_play",
            notes=notes,
        )

    # ── Weight computation ──

    def recompute_weights(self, current_step: int) -> None:
        """Recompute all opponent weights after eval."""
        # Per-opponent hardness + recall
        for o in self.opponents.values():
            if not o.enabled_train:
                o.current_weight = 0.0
                continue
            h = o.compute_hardness(self.target_wr, self.sigma)
            r = o.compute_recall_bonus(current_step, self.eval_every)
            raw = o.min_weight + HARDNESS_SCALE * h + r
            o.current_weight = max(o.min_weight, min(raw, o.max_weight))

        # Category cap normalization
        self._apply_category_caps()

        # Final normalize
        train_weights = {oid: o.current_weight for oid, o in self.opponents.items() if o.enabled_train}
        total = sum(train_weights.values())
        if total > 0:
            for oid in train_weights:
                self.opponents[oid].current_weight = train_weights[oid] / total

    def _apply_category_caps(self) -> None:
        """Ensure category totals stay within [lo, hi] bounds, renormalize within category."""
        cat_weights: dict[str, float] = {}
        cat_opps: dict[str, list[str]] = {}
        for oid, o in self.opponents.items():
            if not o.enabled_train: continue
            cat = o.category
            cat_weights[cat] = cat_weights.get(cat, 0.0) + o.current_weight
            cat_opps.setdefault(cat, []).append(oid)

        for cat, lo_hi in self.category_caps.items():
            lo, hi = lo_hi
            cw = cat_weights.get(cat, 0.0)
            if cw <= 0: continue
            # Clamp category total to [lo, hi]
            clamped = max(lo, min(cw, hi))
            if clamped != cw and cw > 0:
                scale = clamped / cw
                for oid in cat_opps.get(cat, []):
                    self.opponents[oid].current_weight *= scale

    # ── Sampling ──

    def sample_train_opponent(self, rng: np.random.RandomState) -> OpponentEntry:
        trainable = [(oid, o) for oid, o in self.opponents.items() if o.enabled_train and o.current_weight > 0]
        if not trainable:
            raise RuntimeError("No trainable opponents available")
        ids, entries = zip(*trainable)
        weights = [e.current_weight for e in entries]
        total = sum(weights)
        probs = [w / total for w in weights]
        chosen = ids[rng.choice(len(ids), p=probs)]
        return self.opponents[chosen]

    def mark_played(self, opponent_id: str, step: int) -> None:
        if opponent_id in self.opponents:
            self.opponents[opponent_id].times_played += 1
            self.opponents[opponent_id].last_played_step = step

    def mark_evaled(self, opponent_id: str, step: int, wr_pct: float) -> None:
        """Update EMA WR. wr_pct is percentage (0-100), stored as fraction (0-1)."""
        if opponent_id in self.opponents:
            self.opponents[opponent_id].update_ema_wr(wr_pct / 100.0)
            self.opponents[opponent_id].last_eval_step = step

    # ── Eval opponents ──

    def get_eval_opponents(self) -> list[tuple[str, OpponentEntry]]:
        return [(oid, o) for oid, o in self.opponents.items() if o.enabled_eval]

    # ── Logging ──

    def weight_table(self) -> str:
        lines = [f"{'opponent':<20s} {'type':<15s} {'recent':>7s} {'ema':>7s} "
                 f"{'hard':>6s} {'recall':>6s} {'weight':>7s} {'played':>7s} {'cat':>10s}"]
        lines.append("-" * 105)
        for oid, o in sorted(self.opponents.items()):
            lines.append(
                f"{oid:<20s} {o.opponent_type:<15s} {o.recent_wr*100:>6.1f}% {o.ema_wr*100:>6.1f}% "
                f"{o.hardness_score:>5.3f} {o.recall_bonus:>5.3f} {o.current_weight:>6.4f} "
                f"{o.times_played:>6d} {o.category:<10s}"
            )
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            'opponents': {oid: o.to_dict() for oid, o in self.opponents.items()},
            'snapshot_counter': self._snapshot_counter,
            'eval_every': self.eval_every,
            'target_wr': self.target_wr,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "AdaptiveOpponentPool":
        pool = cls(
            eval_every=d.get('eval_every', 50000),
            target_wr=d.get('target_wr', 0.60),
        )
        pool._snapshot_counter = d.get('snapshot_counter', 0)
        for oid, od in d.get('opponents', {}).items():
            pool.opponents[oid] = OpponentEntry.from_dict(od)
        return pool

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "AdaptiveOpponentPool":
        with open(path, 'r') as f:
            d = json.load(f)
        return cls.from_dict(d)
