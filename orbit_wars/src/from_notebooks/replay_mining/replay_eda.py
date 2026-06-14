import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import math
import os

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.figsize"] = (12, 5)
plt.rcParams["figure.dpi"] = 100

# Find the data directory (handles Kaggle mount + local fallback)
def _find_data_dir():
    import os
    kaggle_input = Path('/kaggle/input')
    if kaggle_input.exists():
        # Log full tree (2 levels) to diagnose mount structure
        for root, dirs, files in os.walk(kaggle_input):
            depth = root.replace(str(kaggle_input), '').count(os.sep)
            if depth > 2:
                continue
            indent = '  ' * depth
            print(f'{indent}{Path(root).name}/')
            if depth == 2:
                parquets = [f for f in files if f.endswith('.parquet')]
                if parquets:
                    print(f'{indent}  -> {parquets[:3]}')
        # Search recursively for any folder containing parquet files
        for root, dirs, files in os.walk(kaggle_input):
            if any(f.endswith('.parquet') for f in files):
                return Path(root)
    return Path('../db')

DATA_DIR = _find_data_dir()
print(f"\nLoading data from: {DATA_DIR}")
print(f"Files found: {[f.name for f in DATA_DIR.glob('*.parquet')]}")

episodes = pd.read_parquet(DATA_DIR / "episodes.parquet")
players = pd.read_parquet(DATA_DIR / "player_episodes.parquet")
ticks = pd.read_parquet(DATA_DIR / "tick_summary.parquet")
actions = pd.read_parquet(DATA_DIR / "actions.parquet")
planets_topo = pd.read_parquet(DATA_DIR / "episode_planets.parquet")

print(f"Episodes:        {len(episodes):>10,} rows")
print(f"Player-episodes: {len(players):>10,} rows")
print(f"Tick summaries:  {len(ticks):>10,} rows")
print(f"Actions:         {len(actions):>10,} rows")
print(f"Planet topology: {len(planets_topo):>10,} rows")
print(f"\nTotal players: {players['name'].nunique()}")
print(f"1v1 games: {(episodes['n_players']==2).sum()}, 4P games: {(episodes['n_players']==4).sum()}")

# Compute win rate for players with >= 30 games
player_stats = players.groupby("name").agg(
    games=("is_winner", "count"),
    wins=("is_winner", "sum"),
).reset_index()
player_stats["win_rate"] = player_stats["wins"] / player_stats["games"]
player_stats = player_stats[player_stats["games"] >= 30].sort_values("win_rate", ascending=False)

# Display top 20
top20 = player_stats.head(20).copy()
top20["win_rate_pct"] = (top20["win_rate"] * 100).round(1)

fig, ax = plt.subplots(figsize=(12, 6))
bars = ax.barh(range(len(top20)), top20["win_rate_pct"].values, color=sns.color_palette("viridis", len(top20)))
ax.set_yticks(range(len(top20)))
ax.set_yticklabels(top20["name"].values)
ax.set_xlabel("Win Rate (%)")
ax.set_title("Top-20 Players by Win Rate (min 30 games)")
ax.invert_yaxis()
for i, (wr, g) in enumerate(zip(top20["win_rate_pct"], top20["games"])):
    ax.text(wr + 0.5, i, f"{wr}% ({g}g)", va="center", fontsize=9)
plt.tight_layout()
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Overall
axes[0].hist(episodes["n_steps"], bins=50, color="steelblue", edgecolor="white")
axes[0].axvline(episodes["n_steps"].median(), color="red", linestyle="--", label=f"Median: {episodes['n_steps'].median():.0f}")
axes[0].set_xlabel("Game Length (ticks)")
axes[0].set_ylabel("Count")
axes[0].set_title("Game Length Distribution (all games)")
axes[0].legend()

# By mode
for mode, color in [(2, "steelblue"), (4, "coral")]:
    subset = episodes[episodes["n_players"] == mode]["n_steps"]
    axes[1].hist(subset, bins=40, alpha=0.6, color=color, label=f"{mode}P (n={len(subset)})", edgecolor="white")
axes[1].set_xlabel("Game Length (ticks)")
axes[1].set_title("Game Length by Mode")
axes[1].legend()

plt.tight_layout()
plt.show()

print(f"Mean length: {episodes['n_steps'].mean():.0f} ticks")
print(f"Games reaching tick 500: {(episodes['n_steps'] >= 499).sum()} ({(episodes['n_steps'] >= 499).mean()*100:.1f}%)")

# Merge winner info
tick_with_winner = ticks.merge(
    episodes[["episode_id", "winner_slot", "n_players"]],
    on="episode_id"
)
tick_with_winner["is_winner"] = (tick_with_winner["slot"] == tick_with_winner["winner_slot"]).astype(int)

# Filter 1v1 games only for cleaner curves
ticks_1v1 = tick_with_winner[tick_with_winner["n_players"] == 2].copy()

# Aggregate by tick and winner/loser
curves = ticks_1v1.groupby(["tick", "is_winner"]).agg(
    mean_ships=("total_ships", "mean"),
    mean_prod=("production", "mean"),
    mean_planets=("n_planets", "mean"),
).reset_index()

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

for metric, title, ax in [
    ("mean_ships", "Total Ships", axes[0]),
    ("mean_prod", "Production", axes[1]),
    ("mean_planets", "Planets Owned", axes[2]),
]:
    for is_w, label, color in [(1, "Winner", "green"), (0, "Loser", "red")]:
        data = curves[curves["is_winner"] == is_w]
        ax.plot(data["tick"], data[metric], label=label, color=color, alpha=0.8)
    ax.set_xlabel("Tick")
    ax.set_title(f"{title} (1v1, avg)")
    ax.legend()

plt.suptitle("Winner vs Loser Economy Curves (1v1 games)", fontsize=13, y=1.02)
plt.tight_layout()
plt.show()

# Join actions with player names
actions_named = actions.merge(
    players[["episode_id", "slot", "name"]],
    on=["episode_id", "slot"]
)

# Top 10 players by game count
top10_names = player_stats.head(10)["name"].tolist()
top_actions = actions_named[actions_named["name"].isin(top10_names)]

# Activity rate = ticks with at least one action / total ticks
game_lengths = episodes.set_index("episode_id")["n_steps"]
player_activity = (
    top_actions.groupby(["episode_id", "slot", "name"])["tick"]
    .nunique()
    .reset_index()
    .rename(columns={"tick": "active_ticks"})
)
player_activity["game_length"] = player_activity["episode_id"].map(game_lengths)
player_activity["activity_rate"] = player_activity["active_ticks"] / player_activity["game_length"]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Activity rate
act_by_player = player_activity.groupby("name")["activity_rate"].mean().loc[top10_names]
axes[0].barh(range(len(act_by_player)), act_by_player.values * 100, color="teal")
axes[0].set_yticks(range(len(act_by_player)))
axes[0].set_yticklabels(act_by_player.index)
axes[0].set_xlabel("Activity Rate (%)")
axes[0].set_title("% of Ticks with at Least One Action")
axes[0].invert_yaxis()

# Fleet size distribution
fleet_by_player = top_actions.groupby("name")["n_ships"].median().loc[top10_names]
axes[1].barh(range(len(fleet_by_player)), fleet_by_player.values, color="darkorange")
axes[1].set_yticks(range(len(fleet_by_player)))
axes[1].set_yticklabels(fleet_by_player.index)
axes[1].set_xlabel("Median Fleet Size (ships)")
axes[1].set_title("Median Fleet Size per Action")
axes[1].invert_yaxis()

plt.tight_layout()
plt.show()

# Load planet state for target classification
planet_state = pd.read_parquet(DATA_DIR / "planet_state.parquet")

def classify_targets_for_player(player_name, sample_episodes=50):
    """Classify actions by target type using angle matching."""
    # Get player's episodes
    player_eps = players[players["name"] == player_name][["episode_id", "slot"]]
    sample_eps = player_eps.head(sample_episodes)
    
    # Get actions for these episodes
    player_actions = actions.merge(sample_eps, on=["episode_id", "slot"])
    
    if len(player_actions) == 0:
        return {"neutral": 0, "enemy": 0, "reinforce": 0}
    
    classifications = {"neutral": 0, "enemy": 0, "reinforce": 0}
    
    for ep_id in sample_eps["episode_id"].unique():
        ep_actions = player_actions[player_actions["episode_id"] == ep_id]
        ep_topo = planets_topo[planets_topo["episode_id"] == ep_id]
        ep_slot = sample_eps[sample_eps["episode_id"] == ep_id]["slot"].iloc[0]
        
        if len(ep_topo) == 0:
            continue
            
        # Get planet positions (using initial as approximation)
        planet_pos = ep_topo[["planet_id", "initial_x", "initial_y"]].copy()
        
        for _, action in ep_actions.iterrows():
            src_id = action["src_planet_id"]
            angle = action["angle"]
            tick = action["tick"]
            
            src_row = ep_topo[ep_topo["planet_id"] == src_id]
            if len(src_row) == 0:
                continue
            src_x, src_y = src_row.iloc[0]["initial_x"], src_row.iloc[0]["initial_y"]
            
            # Find closest planet in the action direction
            best_planet_id = None
            best_angle_diff = 999
            
            for _, p in planet_pos.iterrows():
                if p["planet_id"] == src_id:
                    continue
                dx = p["initial_x"] - src_x
                dy = p["initial_y"] - src_y
                angle_to = math.atan2(dy, dx)
                diff = abs(((angle - angle_to + math.pi) % (2 * math.pi)) - math.pi)
                if diff < best_angle_diff:
                    best_angle_diff = diff
                    best_planet_id = p["planet_id"]
            
            if best_planet_id is None or best_angle_diff > 0.35:
                continue
            
            # Get owner at that tick
            ps_row = planet_state[
                (planet_state["episode_id"] == ep_id) & 
                (planet_state["tick"] == tick) & 
                (planet_state["planet_id"] == best_planet_id)
            ]
            if len(ps_row) == 0:
                continue
            
            target_owner = ps_row.iloc[0]["owner"]
            if target_owner == ep_slot:
                classifications["reinforce"] += 1
            elif target_owner == -1:
                classifications["neutral"] += 1
            else:
                classifications["enemy"] += 1
    
    total = sum(classifications.values())
    if total > 0:
        return {k: v/total for k, v in classifications.items()}
    return classifications

# Classify for top 5 players (sample 50 games each for speed)
print("Classifying targets for top players (this may take a few minutes)...")
target_profiles = {}
for name in top10_names[:5]:
    target_profiles[name] = classify_targets_for_player(name, sample_episodes=50)
    pct = {k: f"{v*100:.1f}%" for k, v in target_profiles[name].items()}
    print(f"  {name:30s} -> Neutral={pct['neutral']}, Enemy={pct['enemy']}, Reinforce={pct['reinforce']}")

# Visualize target distribution
fig, ax = plt.subplots(figsize=(10, 5))

names_plot = list(target_profiles.keys())
neutrals = [target_profiles[n]["neutral"] * 100 for n in names_plot]
enemies = [target_profiles[n]["enemy"] * 100 for n in names_plot]
reinforces = [target_profiles[n]["reinforce"] * 100 for n in names_plot]

x = range(len(names_plot))
width = 0.25

bars1 = ax.bar([i - width for i in x], neutrals, width, label="Neutral", color="gray")
bars2 = ax.bar(x, enemies, width, label="Enemy", color="crimson")
bars3 = ax.bar([i + width for i in x], reinforces, width, label="Reinforce (own)", color="dodgerblue")

ax.set_xticks(list(x))
ax.set_xticklabels(names_plot, rotation=20, ha="right")
ax.set_ylabel("% of Actions")
ax.set_title("Where Do Top Players Send Their Fleets?")
ax.legend()
ax.set_ylim(0, 70)

for bars in [bars1, bars2, bars3]:
    for bar in bars:
        h = bar.get_height()
        if h > 3:
            ax.text(bar.get_x() + bar.get_width()/2, h + 1, f"{h:.0f}%", ha="center", fontsize=8)

plt.tight_layout()
plt.show()

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# Production distribution
axes[0].hist(planets_topo["production"], bins=range(0, 8), color="green", edgecolor="white", align="left")
axes[0].set_xlabel("Production")
axes[0].set_ylabel("Count")
axes[0].set_title("Planet Production Distribution")

# Static vs Orbiting vs Comet
type_counts = pd.Series({
    "Orbiting": (~planets_topo["is_static"] & ~planets_topo["is_comet"]).sum(),
    "Static": (planets_topo["is_static"]).sum(),
    "Comet": (planets_topo["is_comet"]).sum(),
})
axes[1].pie(type_counts, labels=type_counts.index, autopct="%1.1f%%", 
            colors=["steelblue", "gray", "gold"])
axes[1].set_title("Planet Types")

# Orbit radius
non_comet = planets_topo[~planets_topo["is_comet"]]
axes[2].hist(non_comet["orbit_radius"], bins=30, color="purple", edgecolor="white")
axes[2].axvline(50, color="red", linestyle="--", label="Static threshold (r+R>=50)")
axes[2].set_xlabel("Orbit Radius (distance from sun)")
axes[2].set_ylabel("Count")
axes[2].set_title("Orbit Radius Distribution")
axes[2].legend()

plt.tight_layout()
plt.show()

# Angular velocity distribution
print(f"\nAngular velocity range: [{episodes['angular_velocity'].min():.4f}, {episodes['angular_velocity'].max():.4f}]")
print(f"Mean: {episodes['angular_velocity'].mean():.4f} rad/tick")
print(f"Planets per game: mean={planets_topo.groupby('episode_id').size().mean():.1f}, "
      f"range=[{planets_topo.groupby('episode_id').size().min()}, {planets_topo.groupby('episode_id').size().max()}]")

# Production at tick 50 for 1v1 games
early = ticks_1v1[ticks_1v1["tick"] == 50].copy()
early = early.merge(episodes[["episode_id", "winner_slot"]], on="episode_id")
early["is_winner"] = (early["slot"] == early["winner_slot"]).astype(int)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Production advantage at tick 50
for is_w, label, color in [(1, "Winner", "green"), (0, "Loser", "red")]:
    subset = early[early["is_winner"] == is_w]
    axes[0].hist(subset["production"], bins=20, alpha=0.6, color=color, label=label, edgecolor="white")
axes[0].set_xlabel("Production at Tick 50")
axes[0].set_title("Production at Tick 50: Winner vs Loser")
axes[0].legend()

# Planet count at tick 50
for is_w, label, color in [(1, "Winner", "green"), (0, "Loser", "red")]:
    subset = early[early["is_winner"] == is_w]
    axes[1].hist(subset["n_planets"], bins=range(0, 20), alpha=0.6, color=color, label=label, edgecolor="white", align="left")
axes[1].set_xlabel("Planets Owned at Tick 50")
axes[1].set_title("Planets at Tick 50: Winner vs Loser")
axes[1].legend()

plt.tight_layout()
plt.show()

# Correlation
prod_lead = early.groupby("episode_id").apply(
    lambda g: g[g["is_winner"]==1]["production"].values[0] > g[g["is_winner"]==0]["production"].values[0]
    if len(g[g["is_winner"]==1]) > 0 and len(g[g["is_winner"]==0]) > 0 else None
).dropna()
print(f"\nPlayer leading in production at tick 50 wins: {prod_lead.mean()*100:.1f}% of the time")

