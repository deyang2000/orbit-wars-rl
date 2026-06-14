"""G3 Telemetry — per-episode and aggregate statistics.

Tracks:
- Expert choice distribution (which expert's action was selected)
- Candidate counts (raw, normalized, grouped)
- Fallback usage
- Empty action rate
- Phase distribution of decisions
- Action class distribution
"""

from __future__ import annotations

from dataclasses import dataclass, field
from collections import defaultdict


@dataclass
class EpisodeStats:
    """Per-episode statistics."""

    total_calls: int = 0
    total_candidates_raw: int = 0
    total_candidates_valid: int = 0
    total_groups: int = 0
    total_actions_selected: int = 0
    empty_action_steps: int = 0
    fallback_steps: int = 0
    total_steps: int = 0

    # Expert-level stats
    expert_actions_raw: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    expert_actions_valid: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    expert_selected: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    expert_errors: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    expert_empty: dict[str, int] = field(default_factory=lambda: defaultdict(int))

    # Phase distribution
    decisions_in_phase: dict[str, int] = field(default_factory=lambda: defaultdict(int))

    # Action class distribution
    actions_by_class: dict[str, int] = field(default_factory=lambda: defaultdict(int))

    # Score statistics
    score_sum: float = 0.0
    score_count: int = 0


class Telemetry:
    """Collects per-episode and aggregate statistics across multiple episodes."""

    def __init__(self) -> None:
        self._current = EpisodeStats()
        self._episodes: list[EpisodeStats] = []
        self._episode_count = 0
        self._total_empty_steps = 0
        self._total_fallback_steps = 0
        self._total_selected = 0
        self._total_calls = 0

    def reset_episode(self) -> None:
        if self._current.total_calls > 0:
            self._episodes.append(self._current)
            self._episode_count += 1
            self._total_empty_steps += self._current.empty_action_steps
            self._total_fallback_steps += self._current.fallback_steps
            self._total_selected += self._current.total_actions_selected
            self._total_calls += self._current.total_calls
        self._current = EpisodeStats()

    # --- Recording methods (called during play) ---

    def record_step(self, step: int) -> None:
        self._current.total_steps = max(self._current.total_steps, step + 1)

    def record_raw_candidates(self, expert_name: str, count: int) -> None:
        self._current.total_candidates_raw += count
        self._current.expert_actions_raw[expert_name] += count

    def record_valid_candidates(self, expert_name: str, count: int) -> None:
        self._current.total_candidates_valid += count
        self._current.expert_actions_valid[expert_name] += count

    def record_selected(self, expert_name: str, action_class: str, phase: str,
                        score: float = 0.0) -> None:
        self._current.total_actions_selected += 1
        self._current.expert_selected[expert_name] += 1
        self._current.actions_by_class[action_class] += 1
        self._current.decisions_in_phase[phase] += 1
        if score != 0.0:
            self._current.score_sum += score
            self._current.score_count += 1

    def record_fallback(self) -> None:
        self._current.fallback_steps += 1

    def record_empty_action(self) -> None:
        self._current.empty_action_steps += 1

    def record_expert_error(self, expert_name: str) -> None:
        self._current.expert_errors[expert_name] += 1

    def record_expert_empty(self, expert_name: str) -> None:
        self._current.expert_empty[expert_name] += 1

    def record_call(self) -> None:
        self._current.total_calls += 1

    # --- Summary ---

    def get_summary(self) -> dict:
        """Return aggregate summary across all episodes."""
        total_episodes = self._episode_count + (1 if self._current.total_calls > 0 else 0)
        if total_episodes == 0:
            return {"episodes": 0}

        total_steps = (sum(e.total_steps for e in self._episodes)
                       + self._current.total_steps)
        total_empty = self._total_empty_steps + self._current.empty_action_steps
        total_fallback = self._total_fallback_steps + self._current.fallback_steps
        total_actions = self._total_selected + self._current.total_actions_selected
        total_calls = self._total_calls + self._current.total_calls

        empty_rate = total_empty / max(total_calls, 1)
        fallback_rate = total_fallback / max(total_calls, 1)
        avg_actions = total_actions / max(total_calls, 1)

        # Aggregate expert stats
        expert_breakdown = self._aggregate_expert_stats()

        return {
            "episodes": total_episodes,
            "total_steps": total_steps,
            "total_calls": total_calls,
            "total_actions": total_actions,
            "empty_action_steps": total_empty,
            "empty_action_rate": empty_rate,
            "fallback_steps": total_fallback,
            "fallback_rate": fallback_rate,
            "avg_actions_per_step": avg_actions,
            "expert_breakdown": expert_breakdown,
        }

    def _aggregate_expert_stats(self) -> dict[str, dict]:
        breakdown: dict[str, dict] = {}
        all_experts = set()
        total_actions = self._total_selected + self._current.total_actions_selected

        for e in self._episodes + [self._current]:
            all_experts.update(e.expert_actions_raw.keys())
            all_experts.update(e.expert_selected.keys())
            all_experts.update(e.expert_errors.keys())
            all_experts.update(e.expert_empty.keys())

        for name in sorted(all_experts):
            raw = sum(e.expert_actions_raw.get(name, 0) for e in self._episodes) + self._current.expert_actions_raw.get(name, 0)
            valid = sum(e.expert_actions_valid.get(name, 0) for e in self._episodes) + self._current.expert_actions_valid.get(name, 0)
            selected = sum(e.expert_selected.get(name, 0) for e in self._episodes) + self._current.expert_selected.get(name, 0)
            errors = sum(e.expert_errors.get(name, 0) for e in self._episodes) + self._current.expert_errors.get(name, 0)
            empty = sum(e.expert_empty.get(name, 0) for e in self._episodes) + self._current.expert_empty.get(name, 0)

            select_rate = selected / max(total_actions, 1)
            error_rate = errors / max(raw, 1) if raw > 0 else 0.0

            breakdown[name] = {
                "actions_raw": raw,
                "actions_valid": valid,
                "actions_selected": selected,
                "selection_rate": select_rate,
                "errors": errors,
                "error_rate": error_rate,
                "empty_responses": empty,
            }

        return breakdown
