"""
Orbit Wars - Tactical Visualizer
=============================================================
Extracted from: fedorbaart/utility-tactical-visualizer-for-orbit-wars (Kernel 8)

Renders Orbit Wars episodes with improved aesthetics, APM sparklines,
and combat-impact effects using the `orbit-wars-visualizer` Kaggle dataset.

Usage:
    env = make("orbit_wars", debug=True)
    env.run(["random", "random"])
    render(env)                         # live episode render

    with open("replay.json") as f:
        replay = json.load(f)
    render(replay)                      # pre-recorded replay render
"""

import json
import sys
from pathlib import Path

from kaggle_environments import make

# The visualizer utility is provided as a Kaggle Dataset attachment.
# Adjust the path below to point to your local copy of the dataset.
VIZ_PATH = Path("/kaggle/input/datasets/fedorbaart/orbit-wars-visualizer")

if VIZ_PATH.exists():
    sys.path.append(str(VIZ_PATH))
else:
    print("Warning: orbit-wars-visualizer dataset not found at", VIZ_PATH)
    print("The render() import will fail until you attach or copy the dataset.")

try:
    from orbit_wars.core.viz.embed import render
except ImportError:
    # Stub so the module can be imported without the dataset present.
    def render(env_or_replay):
        """Stub: install orbit-wars-visualizer dataset to enable rendering."""
        raise NotImplementedError(
            "render() requires the orbit-wars-visualizer dataset. "
            "See https://www.kaggle.com/datasets/fedorbaart/orbit-wars-visualizer"
        )


# ---------------------------------------------------------------------------
# Notebook entry point (original usage)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    env = make("orbit_wars", debug=True)
    env.run(["random", "random"])
    render(env)

    example_path = VIZ_PATH / "example_episode.json"
    if example_path.exists():
        with example_path.open("r") as f:
            replay = json.load(f)
        render(replay)
    else:
        print("Example episode not found at", example_path)
