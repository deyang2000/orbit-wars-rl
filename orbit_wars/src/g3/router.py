"""G3.1 Policy Router — expert selection via phase_prior + state_bonus.

Selects one primary expert per routing window. Preserves expert strategic
coherence by executing the full policy instead of fusing individual actions.

Switch conditions:
1. new_score > current_score + switch_margin
2. steps_since_last_switch >= route_window
"""

from __future__ import annotations

from dataclasses import dataclass, field

from src.g3.candidate import classify_phase
from src.g3.features import BoardFeatures, extract_features


# Default phase priors (overridable via config)
DEFAULT_PHASE_PRIORS: dict[str, dict[str, float]] = {
    "early": {
        "launch_safety": 1.00,
        "marco_dg_v3": 0.95,
        "lb1224": 0.70,
        "heuristic": 0.70,
        "robust": 0.60,
    },
    "mid": {
        "marco_dg_v3": 1.00,
        "lb1224": 0.90,
        "launch_safety": 0.75,
        "heuristic": 0.65,
        "robust": 0.65,
    },
    "late": {
        "lb1224": 1.00,
        "marco_dg_v3": 0.95,
        "launch_safety": 0.75,
        "heuristic": 0.60,
        "robust": 0.60,
    },
}

EXPERT_ORDER = ["marco_dg_v3", "launch_safety", "lb1224", "heuristic", "robust"]


@dataclass
class RouterConfig:
    route_window: int = 10
    switch_margin: float = 0.15
    phase_priors: dict = field(default_factory=lambda: DEFAULT_PHASE_PRIORS)


@dataclass
class RouterState:
    current_expert: str = "marco_dg_v3"
    steps_since_switch: int = 0
    switch_count: int = 0
    expert_duration: dict[str, int] = field(default_factory=dict)
    # routing telemetry
    expert_scores_history: list[dict] = field(default_factory=list)


class PolicyRouter:
    """Selects which expert to use based on game phase and board state."""

    def __init__(self, config: dict | None = None) -> None:
        cfg = config or {}
        self._config = RouterConfig()
        if "router" in cfg:
            r = cfg["router"]
            self._config.route_window = r.get("route_window", 10)
            self._config.switch_margin = r.get("switch_margin", 0.15)
        if "phase_priors" in cfg:
            self._config.phase_priors = cfg["phase_priors"]
        self._state_bonus_cfg = cfg.get("state_bonus", {})

        self._state = RouterState()
        self._state.expert_duration = {e: 0 for e in EXPERT_ORDER}

    # ------- public API -------

    def reset(self) -> None:
        self._state = RouterState()
        self._state.expert_duration = {e: 0 for e in EXPERT_ORDER}

    @property
    def current_expert(self) -> str:
        return self._state.current_expert

    def route(self, obs, step: int) -> str:
        """Return the expert to use this step. May trigger a switch.

        Called every step. The actual switch decision happens when the
        route_window has elapsed.
        """
        self._state.steps_since_switch += 1
        self._state.expert_duration[self._state.current_expert] += 1

        if self._state.steps_since_switch < self._config.route_window:
            return self._state.current_expert

        # Time to evaluate routing
        features = extract_features(obs)
        phase = classify_phase(step)

        scores = self._score_all_experts(phase, features)
        best_expert = max(scores, key=scores.get)
        best_score = scores[best_expert]
        current_score = scores[self._state.current_expert]

        self._state.expert_scores_history.append({
            "step": step,
            "phase": phase,
            "scores": dict(scores),
            "current": self._state.current_expert,
            "best": best_expert,
        })

        if (best_expert != self._state.current_expert
                and best_score > current_score + self._config.switch_margin):
            # Switch
            self._state.current_expert = best_expert
            self._state.steps_since_switch = 0
            self._state.switch_count += 1

        return self._state.current_expert

    def _score_all_experts(self, phase: str, f: BoardFeatures) -> dict[str, float]:
        priors = self._config.phase_priors.get(phase,
                                                DEFAULT_PHASE_PRIORS.get(phase,
                                                                         DEFAULT_PHASE_PRIORS["mid"]))
        scores: dict[str, float] = {}
        for name in EXPERT_ORDER:
            prior = priors.get(name, 0.50)
            bonus = _compute_state_bonus(name, phase, f, self._state_bonus_cfg)
            scores[name] = prior + bonus
        return scores

    # ------- telemetry -------

    def get_state(self) -> RouterState:
        return self._state

    def get_summary(self) -> dict:
        total_steps = sum(self._state.expert_duration.values())
        dist = {}
        for name in EXPERT_ORDER:
            d = self._state.expert_duration.get(name, 0)
            dist[name] = {
                "steps": d,
                "fraction": d / max(total_steps, 1),
            }
        return {
            "switch_count": self._state.switch_count,
            "total_steps": total_steps,
            "expert_distribution": dist,
        }


def _compute_state_bonus(name: str, phase: str, f: BoardFeatures,
                         bonus_cfg: dict | None = None) -> float:
    """Compute a board-state bonus for an expert. Range ~[-0.05, 0.20].

    Uses config values from bonus_cfg if provided, otherwise hardcoded defaults.
    """
    cfg = (bonus_cfg or {}).get(name, {})
    bonus = 0.0

    if name == "marco_dg_v3":
        if f.neutral_planets > 0:
            bonus += cfg.get("neutral_available", 0.10)
        if f.ship_ratio > 1.2:
            bonus += cfg.get("ship_advantage", 0.05)
        if phase == "mid" and "mid_phase" in cfg:
            bonus += cfg["mid_phase"]
        # "opportunity" bonus: extra weight when neutrals available (stacks with neutral_available)
        if "opportunity" in cfg and f.neutral_planets > 0:
            bonus += cfg["opportunity"]

    elif name == "launch_safety":
        if f.threatened_planets:
            bonus += cfg.get("threatened", 0.08)
        if f.ship_ratio < 0.8:
            bonus += cfg.get("ship_disadvantage", 0.08)
        if phase == "mid" and "mid_phase" in cfg:
            bonus += cfg["mid_phase"]

    elif name == "lb1224":
        if f.my_planets >= f.enemy_planets and f.enemy_planets > 0:
            bonus += cfg.get("competitive", 0.05)
        if phase in ("mid", "late"):
            bonus += cfg.get("mid_late_phase", 0.05)

    elif name == "heuristic":
        if f.ship_ratio > 1.3:
            bonus += cfg.get("ship_advantage_strong", 0.10)
        if phase == "late":
            bonus += cfg.get("late_phase", 0.05)

    elif name == "robust":
        if f.ship_ratio < 0.7:
            bonus += cfg.get("ship_disadvantage_strong", 0.10)
        if f.threatened_planets:
            bonus += cfg.get("threatened", 0.08)

    return bonus
