"""G3.6 Learned Gate — NumPy inference for the board-only override gate.

Loads exported weights and scaler, performs pure NumPy forward pass.
No PyTorch dependency. Kaggle-compatible.

Usage:
    from src.g3.g36_gate import G36Gate
    gate = G36Gate()
    prob = gate.predict_proba(board_features)  # → float in [0, 1]
    override = gate.should_override(board_features, threshold=0.5)  # → bool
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
_DEFAULT_EXPORT_DIR = os.path.join(_ORBIT_WARS_ROOT, "results", "g36_gate_export")


class G36Gate:
    """Board-only learned override gate for G3.6 router.

    Predicts override probability from board features (pure NumPy).
    Model: 3-layer MLP with BatchNorm, exported from PyTorch.
    """

    def __init__(
        self,
        export_dir: str | None = None,
        threshold: float = 0.50,
    ) -> None:
        export_dir = export_dir or _DEFAULT_EXPORT_DIR

        with open(os.path.join(export_dir, "g36_feature_schema.json")) as f:
            self.schema = json.load(f)

        with open(os.path.join(export_dir, "g36_gate_scaler.json")) as f:
            scaler_data = json.load(f)
            self._scaler_mean = np.array(scaler_data["mean"], dtype=np.float64)
            self._scaler_scale = np.array(scaler_data["scale"], dtype=np.float64)

        weights = np.load(os.path.join(export_dir, "g36_gate_weights.npz"))
        self._params = {k: weights[k] for k in weights.files}

        self.threshold = threshold
        self._feature_names = self.schema["feature_names"]
        self._n_features = len(self._feature_names)

    # ---- Feature extraction ----

    def extract_features(self, obs, step: int, total_steps: int = 500) -> np.ndarray:
        """Extract board features from observation, matching training features exactly.

        Returns (n_features,) float64 array.
        """
        from src.g3.features import extract_features as extract_board_features

        bf = extract_board_features(obs, total_steps)

        # Build feature vector from schema
        phase_map = {"early": [1.0, 0.0, 0.0], "mid": [0.0, 1.0, 0.0], "late": [0.0, 0.0, 1.0]}
        phase_vec = phase_map.get(bf.phase, [1.0, 0.0, 0.0])

        # Map board features to named values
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
            "player_id": float(bf.player_id),
        }

        # Interaction features
        my_planets = max(vals["num_my_planets"], 1)
        enemy_planets = max(vals["num_enemy_planets"], 1)
        my_ships = max(vals["my_ships"], 1)
        enemy_ships = max(vals["enemy_ships"], 1)
        total_planets = max(vals["num_my_planets"] + vals["num_enemy_planets"] + vals["num_neutral_planets"], 1)

        vals["my_ship_density"] = vals["my_ships"] / my_planets
        vals["enemy_ship_density"] = vals["enemy_ships"] / enemy_planets
        vals["my_fleet_ratio"] = vals["my_fleet_ships"] / my_ships
        vals["enemy_fleet_ratio"] = vals["enemy_fleet_ships"] / enemy_ships
        vals["my_planet_ratio"] = vals["num_my_planets"] / total_planets
        vals["enemy_planet_ratio"] = vals["num_enemy_planets"] / total_planets

        # Build vector in schema order
        vec = []
        for name in self._feature_names:
            if name.startswith("phase_"):
                idx = {"phase_early": 0, "phase_mid": 1, "phase_late": 2}[name]
                vec.append(phase_vec[idx])
            else:
                vec.append(vals.get(name, 0.0))

        return np.array(vec, dtype=np.float64)

    # ---- Inference ----

    def _forward(self, x: np.ndarray) -> np.ndarray:
        """Single-sample NumPy forward pass."""
        eps = 1e-5

        # Scale
        x = (x - self._scaler_mean) / np.maximum(self._scaler_scale, 1e-8)

        # Layer 0: Linear → ReLU → BatchNorm
        x = x @ self._params["w1"].T + self._params["b1"]
        x = np.maximum(x, 0)
        x = (x - self._params["bn1_mean"]) / np.sqrt(self._params["bn1_var"] + eps)
        x = x * self._params["bn1_gamma"] + self._params["bn1_beta"]

        # Layer 1: Linear → ReLU → BatchNorm
        x = x @ self._params["w2"].T + self._params["b2"]
        x = np.maximum(x, 0)
        x = (x - self._params["bn2_mean"]) / np.sqrt(self._params["bn2_var"] + eps)
        x = x * self._params["bn2_gamma"] + self._params["bn2_beta"]

        # Layer 2: Linear (output logits)
        x = x @ self._params["w3"].T + self._params["b3"]

        return x

    def predict_logits(self, features: np.ndarray) -> np.ndarray:
        """Return raw logits [no_override, override]."""
        return self._forward(features)

    def predict_proba(self, features: np.ndarray) -> float:
        """Return override probability in [0, 1]."""
        logits = self._forward(features)
        # Softmax
        exps = np.exp(logits - np.max(logits))
        probs = exps / exps.sum()
        return float(probs[1])

    def should_override(self, features: np.ndarray, threshold: float | None = None) -> bool:
        """Decide whether to override the primary expert.

        Args:
            features: board feature vector
            threshold: override if P(override) >= threshold (default: self.threshold)

        Returns:
            True if the gate recommends overriding the primary expert
        """
        thresh = threshold if threshold is not None else self.threshold
        return self.predict_proba(features) >= thresh

    @property
    def n_features(self) -> int:
        return self._n_features
