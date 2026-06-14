"""HardCaseBuffer: stores seeds of difficult episodes for prioritized replay.

Re-rollout with current policy — does NOT replay old trajectories.
PPO remains strictly on-policy.
"""
from __future__ import annotations
import collections, random, numpy as np
from dataclasses import dataclass, field


@dataclass
class HardCase:
    seed: int
    opponent: str  # opponent identifier
    result: str    # "loss" | "draw" | "close_win"
    planet_margin: int
    ship_margin: float
    owned_50: int = 0
    owned_100: int = 0
    first_capture_step: int = -1
    first_lost_step: int = -1
    tags: list[str] = field(default_factory=list)


class HardCaseBuffer:
    """Fixed-capacity buffer of hard-case seeds with diversity preservation.

    Sampling priority: loss > draw > close loss > lost_after_leading.
    Bucketed by opponent + failure type to prevent any single category dominating.
    """

    def __init__(self, capacity: int = 5000, seed: int = 42):
        self.capacity = capacity
        self._rng = random.Random(seed)
        self._cases: list[HardCase] = []
        # Buckets: (opponent, failure_tag) -> list of indices
        self._buckets: dict[tuple[str, str], list[int]] = collections.defaultdict(list)
        # Priority weights
        self._tag_weights = {
            "loss": 5.0,
            "close_loss": 4.0,
            "draw": 3.0,
            "lost_after_leading": 3.0,
            "close_win": 1.0,
            "slow_start": 0.5,
        }

    def add(self, case: HardCase):
        if len(self._cases) >= self.capacity:
            # Evict oldest from most populated bucket
            self._evict_one()
        idx = len(self._cases)
        self._cases.append(case)
        for tag in case.tags:
            bucket_key = (case.opponent, tag)
            self._buckets[bucket_key].append(idx)

    def _evict_one(self):
        # Find largest bucket and remove oldest entry
        largest_key = max(self._buckets, key=lambda k: len(self._buckets[k]))
        evict_idx = self._buckets[largest_key].pop(0)
        self._cases[evict_idx] = None  # mark as deleted
        # Clean empty buckets
        if not self._buckets[largest_key]:
            del self._buckets[largest_key]

    def sample_seeds(self, n: int, max_opponent_ratio: float = 0.5) -> list[int]:
        """Sample n seeds with priority weighting and diversity constraints."""
        active = [c for c in self._cases if c is not None]
        if not active:
            return []
        if len(active) <= n:
            return [c.seed for c in active]

        # Compute weights
        weights = []
        for c in active:
            w = 1.0
            for tag in c.tags:
                w += self._tag_weights.get(tag, 0.0)
            weights.append(w)

        # Stratified sampling: max per opponent
        opponent_counts: dict[str, int] = collections.defaultdict(int)
        max_per_opp = max(1, int(n * max_opponent_ratio))
        sampled: list[int] = []
        indices = list(range(len(active)))

        while len(sampled) < n and indices:
            total_w = sum(weights[i] for i in indices)
            if total_w <= 0:
                break
            # Weighted random pick
            r = self._rng.random() * total_w
            cum = 0.0
            picked = indices[-1]
            for i in indices:
                cum += weights[i]
                if r <= cum:
                    picked = i
                    break
            opp = active[picked].opponent
            if opponent_counts[opp] < max_per_opp:
                sampled.append(active[picked].seed)
                opponent_counts[opp] += 1
                weights[picked] = 0  # don't pick again
            indices.remove(picked)

        return sampled

    def stats(self) -> dict:
        """Return buffer statistics."""
        active = [c for c in self._cases if c is not None]
        if not active:
            return {"total": 0, "by_opponent": {}, "by_tag": {}}
        by_opp = collections.Counter(c.opponent for c in active)
        by_tag = collections.Counter()
        for c in active:
            for t in c.tags:
                by_tag[t] += 1
        return {
            "total": len(active),
            "capacity": self.capacity,
            "by_opponent": dict(by_opp),
            "by_tag": dict(by_tag),
        }

    def __len__(self):
        return sum(1 for c in self._cases if c is not None)


def classify_episode(result: str, planet_margin: int, ship_margin: float,
                     owned_at: dict[int, int], first_capture: int,
                     first_lost: int, opponent: str) -> HardCase:
    """Classify an episode result into failure tags."""
    tags = []
    if result == "loss":
        tags.append("loss")
        if abs(planet_margin) <= 3:
            tags.append("close_loss")
    elif result == "draw":
        tags.append("draw")
    elif result == "win" and planet_margin <= 3:
        tags.append("close_win")

    if first_lost >= 0 and first_lost < 50:
        tags.append("lost_after_leading") if first_capture >= 0 and first_capture < first_lost else None
        if first_capture >= 0 and first_capture < first_lost:
            tags.append("lost_after_leading")

    if first_capture < 0 or first_capture > 100:
        tags.append("slow_start")

    if not tags:
        tags.append("other")  # shouldn't happen for hard cases

    return HardCase(
        seed=0,  # filled by caller
        opponent=opponent,
        result=result,
        planet_margin=planet_margin,
        ship_margin=ship_margin,
        owned_50=owned_at.get(50, 0),
        owned_100=owned_at.get(100, 0),
        first_capture_step=first_capture,
        first_lost_step=first_lost,
        tags=tags,
    )
