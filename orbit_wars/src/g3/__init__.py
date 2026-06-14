"""G3 Expert-Gated Tactical Selector.

Rule-based multi-expert voting agent. No learned components (no torch).
Six modules: expert_pool, candidate, features, scoring, arbiter, telemetry.
"""

__version__ = "0.1.0"

from src.g3.expert_pool import ExpertPool
from src.g3.candidate import CandidateAction, CandidateGroup
from src.g3.features import BoardFeatures, extract_features
from src.g3.scoring import ScoreContext, ScoreConfig, score_candidate, score_groups
from src.g3.arbiter import Arbiter
from src.g3.telemetry import Telemetry

__all__ = [
    "ExpertPool",
    "CandidateAction",
    "CandidateGroup",
    "BoardFeatures",
    "extract_features",
    "ScoreContext",
    "ScoreConfig",
    "score_candidate",
    "score_groups",
    "Arbiter",
    "Telemetry",
]
