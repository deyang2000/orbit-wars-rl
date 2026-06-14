# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %%
# %%capture
# !pip install 'kaggle-environments>=1.28'

# %% [markdown]
# # Orbit Wars: Visualizing Your Agent
#
# This notebook shows how to use the **Orbit Wars Tactical Visualizer** dataset to render your episodes with some improved aesthetics, APM sparklines, and combat impact effects.
#
# ### 1. Setup
# First, we add the visualizer dataset to our path.

# %%
import sys
from pathlib import Path
import json

# Add the dataset to sys.path so we can import the render utility
viz_path = Path('/kaggle/input/datasets/fedorbaart/orbit-wars-visualizer')
if viz_path.exists():
    sys.path.append(str(viz_path))
else:
    print("Dataset not found! Make sure fedorbaart/orbit-wars-visualizer is attached.")

from orbit_wars.core.viz.embed import render
from kaggle_environments import make

# %% [markdown]
# ### 2. Run and Render
# Now we can run a game and use our custom `render()` function.

# %%
env = make("orbit_wars", debug=True)
env.run(["random", "random"])

# Premium tactical render!
render(env)

# %% [markdown]
# ### 3. Load a recorded game
# You can also render pre-recorded `.json` files from your own submissions or the example provided in the dataset.

# %%
example_path = viz_path / 'example_episode.json'
if example_path.exists():
    with example_path.open('r') as f:
        replay = json.load(f)
    render(replay)
else:
    print("Example episode not found.")

# %%
