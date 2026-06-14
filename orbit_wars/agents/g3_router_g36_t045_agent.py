"""G3.6 Learned Gate Agent — threshold=0.45.

Thin wrapper that sets G36_THRESHOLD=0.45, then delegates to g3_router_g36_agent.
"""

import os
os.environ["G36_THRESHOLD"] = "0.45"

from agents.g3_router_g36_agent import agent, get_router_summary  # noqa: E402, F401

__all__ = ["agent", "get_router_summary"]
