"""G3.7 Tri-Class Learned Gate — NumPy inference with candidate-aware features.

Tri-class output: respect_noop (0) / keep_launch (1) / use_marco (2).
Loads exported weights and scaler, performs pure NumPy forward pass.
No PyTorch dependency. Kaggle-compatible.

Candidate-aware features require querying both experts (launch_safety,
marco_dg_v3) at inference time to observe their proposed actions before
making the tri-class decision.

Usage:
    from src.g3.g37_gate import G37Gate
    gate = G37Gate()
    features = gate.extract_features(obs, step, total_steps=500,
                                      launch_actions=[], marco_actions=[])
    logits = gate.predict_logits(features)
    decision = gate.decide(features)  # → "respect_noop"|"keep_launch"|"use_marco"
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
import os
import sys
from pathlib import Path

import numpy as np

_ORBIT_WARS_ROOT = _os.environ.get("ORBIT_WARS_ROOT", str(_Path(__file__).resolve().parent.parent))
_DEFAULT_EXPORT_DIR = os.path.join(_ORBIT_WARS_ROOT, "results", "g37_gate_export", "g37_tri_candidate")


class G37Gate:
    """Tri-class candidate-aware gate for G3.7 router.

    Predicts tri-class decision from board + candidate features (pure NumPy).
    Model: 3-layer MLP with BatchNorm, exported from PyTorch.
    Input: 33 board features + 16 candidate features = 49 total.
    Output: 3-class logits → softmax → [P(respect_noop), P(keep_launch), P(use_marco)].
    """

    def __init__(
        self,
        export_dir: str | None = None,
    ) -> None:
        export_dir = export_dir or _DEFAULT_EXPORT_DIR

        with open(os.path.join(export_dir, "g37_feature_schema.json")) as f:
            self.schema = json.load(f)

        with open(os.path.join(export_dir, "g37_gate_scaler.json")) as f:
            scaler_data = json.load(f)
            self._scaler_mean = np.array(scaler_data["mean"], dtype=np.float64)
            self._scaler_scale = np.array(scaler_data["scale"], dtype=np.float64)

        weights = np.load(os.path.join(export_dir, "g37_gate_weights.npz"))
        self._params = {k: weights[k] for k in weights.files}

        self._feature_names = self.schema["feature_names"]
        self._n_features = len(self._feature_names)
        self._num_classes = self.schema.get("num_classes", 3)

    # ---- Feature extraction ----

    def extract_features(
        self,
        obs,
        step: int,
        total_steps: int = 500,
        launch_actions: list | None = None,
        marco_actions: list | None = None,
    ) -> np.ndarray:
        """Extract 49-dim feature vector (33 board + 16 candidate).

        Args:
            obs: observation dict or object
            step: current game step
            total_steps: max steps for step_ratio
            launch_actions: raw actions from launch_safety expert (or empty list)
            marco_actions: raw actions from marco_dg_v3 expert (or empty list)

        Returns:
            (49,) float64 array in schema feature order.
        """
        launch_actions = launch_actions or []
        marco_actions = marco_actions or []

        # Board features (always computed)
        board_vec = self._extract_board_features(obs, step, total_steps)

        # If model uses candidate features, compute and append them
        if self._uses_candidate_features():
            cand_vec = self._extract_candidate_features(obs, launch_actions, marco_actions)
            full = np.concatenate([board_vec, cand_vec])
            return full.astype(np.float64)

        # Board-only variant
        return board_vec.astype(np.float64)

    def _extract_board_features(self, obs, step: int, total_steps: int) -> np.ndarray:
        """Extract 33 board features (no player_id)."""
        from src.g3.features import extract_features as extract_board_features

        bf = extract_board_features(obs, total_steps)

        phase_map = {"early": [1.0, 0.0, 0.0], "mid": [0.0, 1.0, 0.0], "late": [0.0, 0.0, 1.0]}
        phase_vec = phase_map.get(bf.phase, [1.0, 0.0, 0.0])

        my_planets = max(bf.my_planets, 1)
        enemy_planets = max(bf.enemy_planets, 1)
        my_ships = max(bf.my_total_ships, 1)
        enemy_ships = max(bf.enemy_total_ships, 1)
        total_planets = max(bf.total_planets, 1)

        vals: dict[str, float] = {
            "step_ratio": bf.step / max(bf.total_steps, 1),
            "my_ships": float(bf.my_total_ships),
            "enemy_ships": float(bf.enemy_total_ships),
            "neutral_ships": float(bf.neutral_ships),
            "total_ships": float(bf.my_total_ships + bf.enemy_total_ships),
            "my_ship_ratio": float(bf.ship_ratio),
            "enemy_ship_ratio": 1.0 / max(bf.ship_ratio, 0.01),
            "my_growth": float(bf.my_total_production),
            "enemy_growth": float(bf.enemy_total_production),
            "neutral_growth": float(bf.neutral_growth),
            "my_growth_ratio": float(bf.production_ratio),
            "num_my_planets": float(bf.my_planets),
            "num_enemy_planets": float(bf.enemy_planets),
            "num_neutral_planets": float(bf.neutral_planets),
            "my_fleets": float(bf.my_fleets),
            "my_fleet_ships": float(bf.my_fleet_ships),
            "enemy_fleets": float(bf.incoming_enemy_fleets),
            "enemy_fleet_ships": float(bf.incoming_enemy_ships),
            "ship_advantage": float(bf.my_total_ships - bf.enemy_total_ships),
            "growth_advantage": float(bf.my_total_production - bf.enemy_total_production),
            "planet_advantage": float(bf.my_planets - bf.enemy_planets),
            "incoming_threat_count": float(len(bf.threatened_planets)),
            "threatened_planet_count": float(len(bf.threatened_planets)),
            "neutral_planet_ratio": float(bf.neutral_planets) / max(bf.total_planets, 1),
            "phase_early": phase_vec[0],
            "phase_mid": phase_vec[1],
            "phase_late": phase_vec[2],
            "my_ship_density": float(bf.my_total_ships) / my_planets,
            "enemy_ship_density": float(bf.enemy_total_ships) / enemy_planets,
            "my_fleet_ratio": float(bf.my_fleet_ships) / my_ships,
            "enemy_fleet_ratio": float(bf.incoming_enemy_ships) / enemy_ships,
            "my_planet_ratio": float(bf.my_planets) / total_planets,
            "enemy_planet_ratio": float(bf.enemy_planets) / total_planets,
        }

        board_order = [
            "step_ratio", "my_ships", "enemy_ships", "neutral_ships", "total_ships",
            "my_ship_ratio", "enemy_ship_ratio", "my_growth", "enemy_growth",
            "neutral_growth", "my_growth_ratio", "num_my_planets", "num_enemy_planets",
            "num_neutral_planets", "my_fleets", "my_fleet_ships", "enemy_fleets",
            "enemy_fleet_ships", "ship_advantage", "growth_advantage",
            "planet_advantage", "incoming_threat_count", "threatened_planet_count",
            "neutral_planet_ratio", "phase_early", "phase_mid", "phase_late",
            "my_ship_density", "enemy_ship_density", "my_fleet_ratio",
            "enemy_fleet_ratio", "my_planet_ratio", "enemy_planet_ratio",
        ]
        return np.array([vals.get(n, 0.0) for n in board_order], dtype=np.float64)

    def _extract_candidate_features(
        self, obs, launch_actions: list, marco_actions: list
    ) -> np.ndarray:
        """Extract 16 candidate-aware features from expert actions and board state."""
        from src.g3.features import extract_features as extract_board_features

        bf = extract_board_features(obs, 500)

        def _classify_actions(actions: list, obs) -> str:
            """Classify an expert's action list into: noop, launch, attack, reinforce, other."""
            if not actions:
                return "noop"
            # Parse actions to determine primary action class
            planets = []
            if isinstance(obs, dict):
                raw_planets = obs.get("planets", [])
                player = obs.get("player", 0)
            else:
                raw_planets = getattr(obs, "planets", [])
                player = getattr(obs, "player", 0)

            for p in raw_planets:
                if isinstance(p, (list, tuple)):
                    planets.append({"id": p[0], "owner": p[1]})
                elif isinstance(p, dict):
                    planets.append(p)

            has_attack = False
            has_expand = False
            for action in actions:
                if isinstance(action, dict):
                    src = action.get("src", action.get("source", 0))
                elif isinstance(action, (list, tuple)):
                    src = int(action[0]) if len(action) > 0 else 0
                else:
                    continue

                for p in planets:
                    pid = p.get("id", -1)
                    if pid == src:
                        owner = p.get("owner", -1)
                        if owner == player:
                            has_attack = True  # launching from own planet → attack
                        elif owner == -1:
                            has_expand = True  # neutral target (shouldn't be source)
                        break

            # Check if actions target enemy planets (attack) vs neutral (expand)
            for action in actions:
                if isinstance(action, dict):
                    angle = float(action.get("angle", 0))
                    src = int(action.get("src", action.get("source", 0)))
                elif isinstance(action, (list, tuple)):
                    src = int(action[0]) if len(action) > 0 else 0
                    angle = float(action[1]) if len(action) > 1 else 0.0
                else:
                    continue

                # Find target by ray projection from source
                src_x, src_y = 0.0, 0.0
                for p in planets:
                    if p.get("id", -1) == src:
                        if isinstance(p, dict):
                            src_x = float(p.get("x", 0))
                            src_y = float(p.get("y", 0))
                        elif isinstance(p, (list, tuple)):
                            src_x = float(p[2])
                            src_y = float(p[3])
                        break

                best_dist = float("inf")
                best_owner = -1
                for p in planets:
                    pid = p.get("id", -1) if isinstance(p, dict) else p[0]
                    if pid == src:
                        continue
                    if isinstance(p, dict):
                        px, py = float(p.get("x", 0)), float(p.get("y", 0))
                        po = p.get("owner", -1)
                    elif isinstance(p, (list, tuple)):
                        px, py = float(p[2]), float(p[3])
                        po = p[1]
                    else:
                        continue
                    dx, dy = px - src_x, py - src_y
                    dist_to_src = np.sqrt(dx * dx + dy * dy)
                    if dist_to_src < 0.001:
                        continue
                    ray_dx, ray_dy = np.cos(angle), np.sin(angle)
                    cross = abs(dx * ray_dy - dy * ray_dx)
                    if cross < dist_to_src * 0.3:
                        if dist_to_src < best_dist:
                            best_dist = dist_to_src
                            best_owner = po

                if best_owner == player:
                    pass  # self-target (reinforce is hard to distinguish from expand at this level)
                elif best_owner == -1:
                    has_expand = True
                elif best_owner >= 0:
                    has_attack = True

            if has_attack:
                return "attack"
            elif has_expand:
                return "launch"  # actually "expand" — labeled as "launch" for historical consistency
            return "other"

        # Launch safety features
        launch_noop = 1.0 if not launch_actions else 0.0
        marco_noop = 1.0 if not marco_actions else 0.0
        launch_count = min(float(len(launch_actions)), 10.0) if launch_actions else 0.0
        marco_count = min(float(len(marco_actions)), 10.0) if marco_actions else 0.0

        launch_cls = _classify_actions(launch_actions, obs)
        marco_cls = _classify_actions(marco_actions, obs)
        action_classes = ["noop", "launch", "attack", "reinforce", "other"]

        cand_vals = [
            launch_noop,
            marco_noop,
            launch_count,
            marco_count,
        ]
        # Launch action class one-hot
        for cls in action_classes:
            cand_vals.append(1.0 if launch_cls == cls else 0.0)
        # Marco action class one-hot
        for cls in action_classes:
            cand_vals.append(1.0 if marco_cls == cls else 0.0)

        # Board-computed candidate features
        my_ships = max(float(bf.my_total_ships), 1.0)
        committed_ship_ratio = float(bf.my_fleet_ships) / my_ships if my_ships > 0 else 0.0
        nmp = max(float(bf.my_planets), 1.0)
        tpc = float(len(bf.threatened_planets))
        source_safety = 1.0 - min(tpc / nmp, 1.0)

        cand_vals.append(committed_ship_ratio)
        cand_vals.append(source_safety)

        return np.array(cand_vals, dtype=np.float64)

    def _uses_candidate_features(self) -> bool:
        """Check if this model variant uses candidate-aware features."""
        return self._n_features > 33

    # ---- Inference ----

    def _forward(self, x: np.ndarray) -> np.ndarray:
        """Single-sample NumPy forward pass."""
        eps = 1e-5

        x = (x - self._scaler_mean) / np.maximum(self._scaler_scale, 1e-8)

        x = x @ self._params["w1"].T + self._params["b1"]
        x = np.maximum(x, 0)
        x = (x - self._params["bn1_mean"]) / np.sqrt(self._params["bn1_var"] + eps)
        x = x * self._params["bn1_gamma"] + self._params["bn1_beta"]

        x = x @ self._params["w2"].T + self._params["b2"]
        x = np.maximum(x, 0)
        x = (x - self._params["bn2_mean"]) / np.sqrt(self._params["bn2_var"] + eps)
        x = x * self._params["bn2_gamma"] + self._params["bn2_beta"]

        x = x @ self._params["w3"].T + self._params["b3"]
        return x

    def predict_logits(self, features: np.ndarray) -> np.ndarray:
        """Return raw logits [respect_noop, keep_launch, use_marco]."""
        return self._forward(features)

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """Return softmax probabilities [P(respect_noop), P(keep_launch), P(use_marco)]."""
        logits = self._forward(features)
        exps = np.exp(logits - np.max(logits))
        return exps / exps.sum()

    def decide(self, features: np.ndarray) -> str:
        """Return the tri-class decision string.

        Returns:
            "respect_noop" | "keep_launch" | "use_marco"
        """
        probs = self.predict_proba(features)
        pred_class = int(np.argmax(probs))
        class_names = ["respect_noop", "keep_launch", "use_marco"]
        return class_names[pred_class]

    def decide_idx(self, features: np.ndarray) -> int:
        """Return the tri-class decision as int (0/1/2)."""
        return int(np.argmax(self.predict_proba(features)))

    # ---- Properties ----

    @property
    def n_features(self) -> int:
        return self._n_features

    @property
    def num_classes(self) -> int:
        return self._num_classes
