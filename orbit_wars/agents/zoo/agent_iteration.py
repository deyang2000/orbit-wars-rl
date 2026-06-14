"""
Orbit Wars Agent Zoo — agent_iteration

FAILED TO ENCAPSULATE
====================

Source notebook: zacharymaronek/orbit-wars-agent-iteration
  (notebooks/agent_zoo/orbit-wars-agent-iteration.ipynb)

Reason: This notebook is a TESTING HARNESS, not an agent definition.
It imports external files (main_v38.py, main_v37.py, main.py) and
runs round-robin evaluation across agent versions. No agent function
is defined in the notebook itself.

The referenced agent versions (v35, v37, v38) are from Zachary Maronek's
proprietary iteration pipeline and are not included in the notebook.
They cannot be reconstructed from the testing code alone.

Resolution: This agent cannot be added to the zoo. The heuristic agent
from the same author (zacharymaronek/orbit-wars-heuristic-agent-scored-1000,
wrapped as agents/zoo/heuristic_agent.py with enhancements) represents
the closest available agent from this author's lineage.

For the league configuration, use the heuristic_agent.py wrapper instead.
"""


def agent(obs, config=None):
    """
    Stub — raises NotImplementedError to signal that this agent is unavailable.

    The source notebook contains no agent code; it is only a testing harness.
    See module docstring for details.
    """
    raise NotImplementedError(
        "agent_iteration is a testing harness notebook, not an agent. "
        "See agents/zoo/agent_iteration.py docstring for details."
    )
