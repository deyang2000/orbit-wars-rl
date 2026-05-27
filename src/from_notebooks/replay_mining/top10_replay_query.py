from __future__ import annotations

import argparse
import json
import pathlib
import re
import subprocess
import sys
import tempfile
import zipfile
from typing import BinaryIO
import pandas as pd
from collections import Counter
import matplotlib.pyplot as plt
from IPython.display import Markdown, display

manifest = pd.read_csv('/kaggle/input/datasets/organizations/kaggle/orbit-wars-episodes-index/manifest.csv')

def _download_dataset(dataset: str, workdir: pathlib.Path) -> pathlib.Path:
    cmd = [
        "kaggle",
        "datasets",
        "download",
        "-d",
        dataset,
        "-p",
        str(workdir),
    ]
    subprocess.run(cmd, check=True)
    
    archives = sorted(workdir.glob("*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
    print('downloaded archive', archives[0])
    if not archives:
        raise RuntimeError("kaggle download produced no .zip archive")
    return archives[0]
TEAM_NAMES_KEY = b'"TeamNames"'
REWARDS_KEY = b'"rewards"'

def _decode_after_key(buf: bytearray, key: bytes, search_from: int, decoder: json.JSONDecoder):
      """Returns (parsed, next_search_from, need_more_bytes)."""
      key_pos = buf.find(key, search_from)
      if key_pos < 0:
          return None, max(0, len(buf) - len(key)), False

      colon_pos = buf.find(b":", key_pos + len(key))
      if colon_pos < 0:
          return None, search_from, True

      value_pos = colon_pos + 1
      while value_pos < len(buf) and buf[value_pos] in b" \t\r\n":
          value_pos += 1
      if value_pos >= len(buf):
          return None, search_from, True

      try:
          text = bytes(buf[value_pos:]).decode("utf-8")
      except UnicodeDecodeError:
          return None, search_from, True

      try:
          parsed, _ = decoder.raw_decode(text)
      except json.JSONDecodeError as exc:
          if exc.pos >= max(0, len(text) - 2):
              return None, search_from, True
          return None, key_pos + len(key), False

      return parsed, key_pos + len(key), False


def _scan_team_and_winner(stream, max_bytes):
      buf = bytearray()
      decoder = json.JSONDecoder()
      scanned = 0
      team_from = rewards_from = 0
      teams = rewards = None

      while scanned < max_bytes and (teams is None or rewards is None):
          chunk = stream.read(min(8192, max_bytes - scanned))
          if not chunk:
              break
          scanned += len(chunk)
          buf.extend(chunk)

          while teams is None:
              parsed, team_from, need_more = _decode_after_key(buf, TEAM_NAMES_KEY, team_from, decoder)
              if need_more: break
              if parsed is None and team_from >= len(buf) - len(TEAM_NAMES_KEY):
                  break
              if isinstance(parsed, list) and all(isinstance(v, str) for v in parsed):
                  teams = parsed
                  break

          while rewards is None:
              parsed, rewards_from, need_more = _decode_after_key(buf, REWARDS_KEY, rewards_from, decoder)
              if need_more: break
              if parsed is None and rewards_from >= len(buf) - len(REWARDS_KEY):
                  break
              if isinstance(parsed, list) and all(isinstance(v, (int, float)) for v in parsed):
                  rewards = parsed
                  break

      if rewards is None:
          winner = None
      else:
          winner_idx = max(range(len(rewards)), key=rewards.__getitem__)
          winner = teams[winner_idx]
      return {"teams": teams, "rewards": rewards, "winner": winner}


def _iter_replay_team_names(archive: pathlib.Path, max_bytes: int):
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            if info.is_dir() or not info.filename.endswith(".json") or 'metadata' in info.filename:
                continue
            with zf.open(info, "r") as stream:
                replay_data = _scan_team_and_winner(stream, max_bytes=max_bytes)
            yield replay_data

def save_entries_to_csv(entries: list[dict], path: str, max_players: int = 4) -> None:
      rows = []
      for e in entries:
          teams = e.get("teams") or []
          rewards = e.get("rewards") or []
          row = {"num_players": len(teams), "winner": e.get("winner")}
          for i in range(max_players):
              row[f"team_{i}"] = teams[i] if i < len(teams) else None
              row[f"reward_{i}"] = rewards[i] if i < len(rewards) else None
          rows.append(row)
      df = pd.DataFrame(rows)
      df.to_csv(path, index=False)
      return df
def process_row(ds_index, idx):
    ds_url = f'kaggle/{ds_index.iloc[idx]["daily_dataset_slug"]}'
    zip_path = _download_dataset(ds_url, pathlib.Path('/kaggle/working'))
    print(f'downloaded {zip_path}')
    all_names= list(_iter_replay_team_names(zip_path, 500000))
    print(f'Got {len(all_names)} entries')
    zip_path.unlink()
    return all_names

def load_data_for_day(ds_index, idx):    
    ds_date = ds_index.iloc[idx]["date"]
    cache_name = f'/kaggle/working/cache/{ds_date}.csv'
    if pathlib.Path(cache_name).exists():
        return pd.read_csv(cache_name), ds_date
    data = process_row(ds_index, idx)
    return save_entries_to_csv(data, cache_name), ds_date

# Put your team name here
TEAM_NAME = 'Slawek Biel'

!mkdir -p /kaggle/working/cache


from tqdm.notebook import tqdm
daily_counts =[]
datas=[]
for day in tqdm(range(len(manifest))):
    data, ds_date = load_data_for_day(manifest, day)
    team_cols = [f"team_{i}" for i in range(4)]
    count_per_day = (data[team_cols] == TEAM_NAME).any(axis=1).sum()
    daily_counts.append((ds_date, count_per_day))
    datas.append(data)
    

labels, values = zip(*daily_counts)

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(labels, values, marker="o")
fig.suptitle(f"Daily top 10% replays count of {TEAM_NAME}", fontsize=14, fontweight="bold")
ax.set_xlabel("category")
ax.set_ylabel("value")
ax.set_title("…")
ax.grid(True, alpha=0.3)
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.show()

def top_opponent_stats(df: pd.DataFrame, team_name: str, max_players: int = 4) -> dict | None:
      team_cols = [f"team_{i}" for i in range(max_players)]

      appeared = (df[team_cols] == team_name).any(axis=1)
      sub = df[appeared]
      if sub.empty:
          return None

      opp_counts = Counter()
      for row in sub[team_cols].itertuples(index=False):
          for t in row:
              if pd.notna(t) and t != team_name:
                  opp_counts[t] += 1

      if not opp_counts:
          return None

      top_opp, _ = opp_counts.most_common(1)[0]

      both = sub[(sub[team_cols] == top_opp).any(axis=1)]
      team_wins = (both["winner"] == team_name).sum()
      opp_wins  = (both["winner"] == top_opp).sum()
      neither   = len(both) - team_wins - opp_wins

      return {
          "opponent": top_opp,
          "matches": len(both),
          "team_wins": int(team_wins),
          "opponent_wins": int(opp_wins),
          "neither_wins": int(neither),  # NaN winner or a 3rd/4th-player win in FFA
      }

mega_df = pd.concat(datas, ignore_index=True)

oppstats = top_opponent_stats(mega_df, TEAM_NAME)
opp_name = oppstats['opponent']
wins_me = oppstats['team_wins']
wins_they = oppstats['opponent_wins']
wins_neither = oppstats['neither_wins']

msg = f"## Arch Nemesis: **{opp_name}**\n\n ### Wins {TEAM_NAME}: {wins_me}\n### Wins {opp_name}: {wins_they}\n ### Neither wins: {wins_neither}"
display(Markdown(msg))

