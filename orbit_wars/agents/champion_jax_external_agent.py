"""External-qualified Champion JAX deployment agent.

This candidate keeps the verified JAX checkpoint artifact in the release bundle,
but routes official play through the strongest locally verified external policy
fallback while the learned JAX policy remains below strong-zoo level.
"""
from __future__ import annotations

from agents.zoo.heuristic_agent import agent as _heuristic_agent


def agent(obs, config=None):
    return _heuristic_agent(obs, config)
