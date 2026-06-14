"""
Orbit Wars RL — Environment Wrapper

Wraps kaggle_environments for PPO training: reset, step, reward extraction.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .config import TrainConfig
from .features import TurnBatch, encode_turn
from typing import Protocol
class OpponentPolicy(Protocol):
    def act(self, observation): ...


@dataclass(slots=True)
class StepResult:
    batch: TurnBatch
    reward: float
    done: bool
    info: dict[str, Any]


class OrbitWarsEnv:
    def __init__(
        self,
        cfg: TrainConfig,
        opponent: Any,
        make_fn: Any | None = None,
        env_index: int = 0,
    ) -> None:
        self.cfg = cfg
        self.opponent = opponent
        self.make_fn = make_fn
        self.env_index = env_index
        self.env: Any | None = None
        self.last_obs: Any | None = None
        self.last_opp_obs: Any | None = None
        self.episode_index = 0
        self.learner_player = 0
        self._prev_planets: list[dict] = []

    def reset(self, seed: int | None = None) -> TurnBatch:
        make_fn = self.make_fn or _default_make_fn()
        configuration: dict[str, Any] = {}
        if seed is not None:
            configuration["seed"] = int(seed)
            configuration["randomSeed"] = int(seed)
        if self.cfg.alternate_player_sides:
            self.learner_player = (self.env_index + self.episode_index) % 2
        else:
            self.learner_player = 0
        self.env = make_fn("orbit_wars", configuration=configuration, debug=False)
        self.env.reset(num_agents=2)
        states = self.env.step([[], []])
        learner_state = states[self.learner_player]
        opponent_state = states[1 - self.learner_player]
        self.last_obs = _extract_observation(learner_state)
        self.last_opp_obs = _extract_observation(opponent_state)
        self._prev_planets = _snapshot_planets(self.last_obs, self.learner_player)
        self.episode_index += 1
        return encode_turn(self.last_obs, self.cfg.env, env_index=self.env_index)

    def step(self, player_action: list[list[float | int]]) -> StepResult:
        if self.env is None:
            raise RuntimeError("Call reset() before step().")
        opponent_action = self.opponent.act(self.last_opp_obs)
        if self.learner_player == 0:
            joint_action = [player_action, opponent_action]
        else:
            joint_action = [opponent_action, player_action]
        states = self.env.step(joint_action)
        player_state = states[self.learner_player]
        opp_state = states[1 - self.learner_player]
        new_obs = _extract_observation(player_state)
        done = _extract_status(player_state) != "ACTIVE"
        if done:
            reward = _terminal_reward(player_state, opp_state)
        elif self.cfg.reward_mode == "terminal_only":
            reward = 0.0
        elif self.cfg.reward_mode == "corrected":
            reward = _corrected_shaped_reward(self._prev_planets, new_obs, self.learner_player) * self.cfg.reward_scale
        else:
            reward = _shaped_reward(self._prev_planets, new_obs, self.learner_player) * self.cfg.reward_scale
        self.last_obs = new_obs
        self.last_opp_obs = _extract_observation(opp_state)
        self._prev_planets = _snapshot_planets(self.last_obs, self.learner_player)
        batch = encode_turn(self.last_obs, self.cfg.env, env_index=self.env_index)
        return StepResult(
            batch=batch,
            reward=reward,
            done=done,
            info={
                "learner_player": self.learner_player,
                "player_status": _extract_status(player_state),
                "opponent_status": _extract_status(opp_state),
                "reward": reward,
            },
        )


def _default_make_fn() -> Any:
    from kaggle_environments import make
    return make


def _extract_observation(state: Any) -> Any:
    if isinstance(state, dict):
        return state.get("observation")
    return getattr(state, "observation")


def _extract_status(state: Any) -> str:
    if isinstance(state, dict):
        return str(state.get("status", "UNKNOWN"))
    return str(getattr(state, "status", "UNKNOWN"))


def _extract_reward(state: Any) -> float:
    if isinstance(state, dict):
        value = state.get("reward", 0.0)
    else:
        value = getattr(state, "reward", 0.0)
    return 0.0 if value is None else float(value)


def _terminal_reward(player_state: Any, opp_state: Any) -> float:
    player_reward = _extract_reward(player_state)
    opponent_reward = _extract_reward(opp_state)
    if player_reward > 0.0 and opponent_reward > 0.0:
        return 0.0  # draw
    return 10.0 if player_reward > 0.0 else -10.0


def _snapshot_planets(observation: Any, learner_player: int) -> list[dict]:
    planets = _obs_get_list(observation, "planets")
    return [
        {"id": int(p[0]), "owner": int(p[1]), "ships": int(p[5])}
        for p in planets
    ]


def _shaped_reward(prev_planets: list[dict], observation: Any, learner_player: int) -> float:
    """Dense intermediate reward: territory delta + ship delta + capture bonus."""
    curr_planets = _obs_get_list(observation, "planets")
    old_by_id = {p["id"]: p for p in prev_planets}

    prev_my_count = sum(1 for p in prev_planets if p["owner"] == learner_player)
    prev_my_ships = sum(p["ships"] for p in prev_planets if p["owner"] == learner_player)
    curr_my_count = 0
    curr_my_ships = 0
    captures = 0

    for row in curr_planets:
        pid = int(row[0])
        owner = int(row[1])
        ships = int(row[5])
        old = old_by_id.get(pid)
        if owner == learner_player:
            curr_my_count += 1
            curr_my_ships += ships
            if old is not None and old["owner"] != learner_player:
                captures += 1

    territory_reward = 0.01 * (curr_my_count - prev_my_count)
    ship_reward = 0.0005 * (curr_my_ships - prev_my_ships)
    capture_reward = 1.0 * captures
    return territory_reward + ship_reward + capture_reward


def _corrected_shaped_reward(prev_planets: list[dict], observation: Any, learner_player: int) -> float:
    """Corrected shaped reward based on Phase 2.7 audit.

    Design principles (from audit):
    - Original reward had noop mean (0.149) > attack mean (0.099) in losing games
    - Ship delta reward (+0.0005/ship) biased toward hoarding, not attacking
    - Territory delta (+0.01/planet) too small to matter
    - Capture bonus (+1.0) too small vs terminal ±10

    Corrected components:
    - capture_bonus: +3.0 per planet captured (strong positive signal)
    - loss_penalty: -2.0 per planet lost to enemy (strong negative signal)
    - enemy_gain_penalty: -1.0 per planet enemy gains from neutral (enemy expansion is bad)
    - territory_reward: +0.3 per planet net gain (vs 0.01 before)
    - relative_ship_reward: +0.001 per relative ship advantage change
    - REMOVED: raw ship delta (biased toward hoarding)
    - REMOVED: raw production delta (noise)
    """
    curr_planets = _obs_get_list(observation, "planets")
    old_by_id = {p["id"]: p for p in prev_planets}

    prev_my_count = sum(1 for p in prev_planets if p["owner"] == learner_player)
    prev_enemy_count = sum(1 for p in prev_planets if p["owner"] == (1 - learner_player))
    prev_my_ships = sum(p["ships"] for p in prev_planets if p["owner"] == learner_player)
    prev_enemy_ships = sum(p["ships"] for p in prev_planets if p["owner"] == (1 - learner_player))

    curr_my_count = 0
    curr_enemy_count = 0
    curr_my_ships = 0
    curr_enemy_ships = 0
    captures = 0
    losses = 0

    for row in curr_planets:
        pid = int(row[0])
        owner = int(row[1])
        ships = int(row[5])
        old = old_by_id.get(pid)
        if owner == learner_player:
            curr_my_count += 1
            curr_my_ships += ships
            if old is not None and old["owner"] != learner_player:
                captures += 1
        elif owner == (1 - learner_player):
            curr_enemy_count += 1
            curr_enemy_ships += ships
            if old is not None and old["owner"] == learner_player:
                losses += 1

    # Enemy planets gained (from neutral or from us)
    enemy_gain = max(0, curr_enemy_count - prev_enemy_count)

    territory_delta = curr_my_count - prev_my_count
    my_ship_delta = curr_my_ships - prev_my_ships
    enemy_ship_delta = curr_enemy_ships - prev_enemy_ships
    relative_ship_delta = (curr_my_ships - curr_enemy_ships) - (prev_my_ships - prev_enemy_ships)

    capture_bonus = 3.0 * captures
    loss_penalty = -2.0 * losses
    enemy_gain_penalty = -1.0 * enemy_gain
    territory_reward = 0.3 * territory_delta
    relative_ship_reward = 0.001 * relative_ship_delta

    return capture_bonus + loss_penalty + enemy_gain_penalty + territory_reward + relative_ship_reward


def _obs_get_list(observation: Any, key: str) -> list:
    if isinstance(observation, dict):
        return list(observation.get(key, []))
    return list(getattr(observation, key, []))
