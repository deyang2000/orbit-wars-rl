"""
Orbit Wars RL — Rollout Diagnostics

Deep action audit: legal mask stats, noop-only ratio, policy behavior,
per-phase/ship-count buckets, PPO batch signal ratio, action-win correlation.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from .config import EnvConfig, TrainConfig
from .env import OrbitWarsEnv
from .features import (
    TurnBatch,
    candidate_feature_dim,
    encode_turn,
    global_feature_dim,
    merge_batches,
    self_feature_dim,
)
from .game_types import find_planet, parse_observation
from .opponents import build_opponent
from .policy import AttentionPolicy, PlanetPolicy
from .ppo import sample_actions


@dataclass(slots=True)
class DecisionRecord:
    """Per-decision audit data."""
    env_index: int
    source_id: int
    step: int
    episode_steps: int
    src_ships: int
    legal_count: int
    chosen_index: int
    is_noop_only: bool        # only index 0 valid
    has_non_noop: bool         # at least one real action available
    chose_noop: bool           # policy selected index 0
    chose_noop_when_could_act: bool  # had real actions but chose noop
    target_type: str           # "noop", "neutral", "enemy", "friendly"
    is_invalid: bool           # chosen index not in mask
    is_fallback: bool          # mask valid but src.ships < ship_counts[ti]
    reward: float = 0.0
    advantage: float = 0.0
    episode_result: str = ""   # "win", "loss", "draw", ""


@dataclass(slots=True)
class BucketStats:
    total: int = 0
    noop_only: int = 0
    has_non_noop: int = 0
    chose_noop: int = 0
    chose_noop_when_could_act: int = 0
    expand: int = 0
    attack: int = 0
    reinforce: int = 0
    invalid: int = 0
    fallback: int = 0


@dataclass(slots=True)
class EpisodeStats:
    decisions: list[DecisionRecord] = field(default_factory=list)
    result: str = ""
    opponent: str = ""


@dataclass(slots=True)
class DiagnosticReport:
    opponent: str
    games: int
    wins: int = 0
    losses: int = 0
    draws: int = 0
    total_decisions: int = 0
    invalid_count: int = 0
    fallback_count: int = 0
    # Legal action distribution
    legal_count_hist: dict[int, int] = field(default_factory=dict)
    # Global policy behavior
    noop_only_total: int = 0
    has_non_noop_total: int = 0
    chose_noop_total: int = 0
    chose_noop_when_could_act_total: int = 0
    # Action distribution in has-non-noop states
    expand_total: int = 0
    attack_total: int = 0
    reinforce_total: int = 0
    # Buckets
    phase_buckets: dict[str, BucketStats] = field(default_factory=dict)
    ship_buckets: dict[str, BucketStats] = field(default_factory=dict)
    # Episode-level
    episodes: list[EpisodeStats] = field(default_factory=list)


def collect_diagnostic_episodes(
    policy: torch.nn.Module,
    opponent_name: str,
    cfg: TrainConfig,
    device: torch.device,
    num_games: int = 10,
    seed: int = 42,
) -> DiagnosticReport:
    """Play N games against an opponent and collect per-decision audit data."""
    opponent = build_opponent(opponent_name, cfg=cfg, device=device)
    env = OrbitWarsEnv(cfg, opponent, env_index=0)

    report = DiagnosticReport(opponent=opponent_name, games=num_games)
    rng = np.random.RandomState(seed)
    game_seeds = rng.randint(0, 2**31, size=num_games)

    for game_idx in range(num_games):
        episode = EpisodeStats(opponent=opponent_name)
        batch = env.reset(seed=int(game_seeds[game_idx]))
        done = False
        last_result = None

        while not done:
            last_result, decisions = _audit_step(policy, batch, env, cfg, device)
            episode.decisions.extend(decisions)
            done = last_result.done
            if not done:
                batch = last_result.batch

        # Classify result
        if last_result is not None:
            episode.result = _classify_result(last_result)
            if last_result.reward > 0:
                report.wins += 1
            elif last_result.reward < 0:
                report.losses += 1
            else:
                report.draws += 1
        else:
            episode.result = "draw"
            report.draws += 1

        report.episodes.append(episode)

    return _aggregate_report(report)


def _audit_step(
    policy: torch.nn.Module,
    batch: TurnBatch,
    env: OrbitWarsEnv,
    cfg: TrainConfig,
    device: torch.device,
) -> tuple[Any, list[DecisionRecord]]:
    """Run one env step and audit every decision made by the policy.

    Returns (StepResult, list of DecisionRecord).
    """
    records: list[DecisionRecord] = []
    if batch.self_features.shape[0] == 0:
        result = env.step([])
        return result, records

    state = batch.state

    with torch.inference_mode():
        logits, _values = policy(
            torch.from_numpy(batch.self_features).to(device),
            torch.from_numpy(batch.candidate_features).to(device),
            torch.from_numpy(batch.global_features).to(device),
            torch.from_numpy(batch.candidate_mask).to(device).bool(),
        )
        target_indices, _log_probs, _entropy = sample_actions(logits, deterministic=False)
    tgt_np = target_indices.detach().cpu().numpy()

    moves: list[list[float | int]] = []
    for local_idx, ctx in enumerate(batch.contexts):
        chosen = int(tgt_np[local_idx])
        src_planet = find_planet(state.planets, ctx.source_id)
        step = state.step
        episode_steps = cfg.env.episode_steps

        # Legal action stats
        legal_count = int(ctx.candidate_mask.sum())
        is_noop_only = legal_count == 1
        has_non_noop = legal_count > 1
        chose_noop = chosen == 0
        chose_noop_when_could_act = has_non_noop and chose_noop

        # Validity checks
        is_invalid = False
        is_fallback = False
        if chosen > 0:
            if chosen >= len(ctx.candidate_ids) or not ctx.candidate_mask[chosen]:
                is_invalid = True
            elif int(ctx.ship_counts[chosen]) <= 0:
                is_invalid = True
            else:
                ships_needed = int(ctx.ship_counts[chosen])
                if src_planet is None or src_planet.ships < ships_needed:
                    is_fallback = True

        # Target type for real actions
        if chose_noop:
            target_type = "noop"
        elif chosen > 0 and chosen < len(ctx.candidate_ids):
            tgt_id = ctx.candidate_ids[chosen]
            tgt_planet = find_planet(state.planets, tgt_id)
            if tgt_planet is None:
                target_type = "noop"
            elif tgt_planet.owner == -1:
                target_type = "neutral"
            elif tgt_planet.owner == state.player:
                target_type = "friendly"
            else:
                target_type = "enemy"
        else:
            target_type = "noop"

        record = DecisionRecord(
            env_index=ctx.env_index,
            source_id=ctx.source_id,
            step=step,
            episode_steps=episode_steps,
            src_ships=src_planet.ships if src_planet else 0,
            legal_count=legal_count,
            chosen_index=chosen,
            is_noop_only=is_noop_only,
            has_non_noop=has_non_noop,
            chose_noop=chose_noop,
            chose_noop_when_could_act=chose_noop_when_could_act,
            target_type=target_type,
            is_invalid=is_invalid,
            is_fallback=is_fallback,
        )
        records.append(record)

        # Build action if valid
        if not is_invalid and not is_fallback and chosen > 0:
            ships = int(ctx.ship_counts[chosen])
            moves.append([ctx.source_id, float(ctx.target_angles[chosen]), ships])

    result = env.step(moves)

    # Update records with reward when done
    if result.done:
        for rec in records:
            rec.reward = result.reward
            if result.reward > 0:
                rec.episode_result = "win"
            elif result.reward < 0:
                rec.episode_result = "loss"
            else:
                rec.episode_result = "draw"

    return result, records


def _aggregate_report(report: DiagnosticReport) -> DiagnosticReport:
    """Aggregate episode-level data into report-level statistics."""
    for ep in report.episodes:
        for d in ep.decisions:
            report.total_decisions += 1
            if d.is_invalid:
                report.invalid_count += 1
            if d.is_fallback:
                report.fallback_count += 1

            # Legal count histogram
            lc = d.legal_count
            report.legal_count_hist[lc] = report.legal_count_hist.get(lc, 0) + 1

            # Policy behavior
            if d.is_noop_only:
                report.noop_only_total += 1
            if d.has_non_noop:
                report.has_non_noop_total += 1
            if d.chose_noop:
                report.chose_noop_total += 1
            if d.chose_noop_when_could_act:
                report.chose_noop_when_could_act_total += 1

            # Action distribution in has-non-noop states
            if d.has_non_noop and not d.chose_noop:
                if d.target_type == "neutral":
                    report.expand_total += 1
                elif d.target_type == "enemy":
                    report.attack_total += 1
                elif d.target_type == "friendly":
                    report.reinforce_total += 1

            # Phase bucket
            phase = _phase_bucket(d.step, d.episode_steps)
            if phase not in report.phase_buckets:
                report.phase_buckets[phase] = BucketStats()
            _add_to_bucket(report.phase_buckets[phase], d)

            # Ship count bucket
            ship_bucket = _ship_bucket(d.src_ships)
            if ship_bucket not in report.ship_buckets:
                report.ship_buckets[ship_bucket] = BucketStats()
            _add_to_bucket(report.ship_buckets[ship_bucket], d)

    return report


def _classify_result(result: Any) -> str:
    if result.reward > 0:
        return "win"
    elif result.reward < 0:
        return "loss"
    return "draw"


def _add_to_bucket(b: BucketStats, d: DecisionRecord) -> None:
    b.total += 1
    if d.is_noop_only:
        b.noop_only += 1
    if d.has_non_noop:
        b.has_non_noop += 1
    if d.chose_noop:
        b.chose_noop += 1
    if d.chose_noop_when_could_act:
        b.chose_noop_when_could_act += 1
    if d.is_invalid:
        b.invalid += 1
    if d.is_fallback:
        b.fallback += 1
    if d.has_non_noop and not d.chose_noop:
        if d.target_type == "neutral":
            b.expand += 1
        elif d.target_type == "enemy":
            b.attack += 1
        elif d.target_type == "friendly":
            b.reinforce += 1


def _phase_bucket(step: int, episode_steps: int) -> str:
    ratio = step / max(episode_steps, 1)
    if ratio < 0.33:
        return "early"
    elif ratio < 0.66:
        return "mid"
    return "late"


def _ship_bucket(ships: int) -> str:
    if ships < 10:
        return "1-9"
    elif ships < 50:
        return "10-49"
    return "50+"


def load_policy_for_diagnostic(
    checkpoint_path: str,
    device: torch.device,
    hidden_size: int = 256,
    policy_type: str = "mlp",
) -> PlanetPolicy:
    """Load a policy from checkpoint for diagnostic evaluation."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    policy_cls = AttentionPolicy if policy_type == "attention" else PlanetPolicy

    # Determine candidate_count from checkpoint
    if "policy" in ckpt:
        # PPO checkpoint
        state = ckpt["policy"]
        # Find candidate_count from loaded keys
        candidate_count = 8  # default
    elif "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
        candidate_count = 8
    else:
        raise ValueError(f"Unknown checkpoint format: {checkpoint_path}")

    policy = policy_cls(
        self_dim=self_feature_dim(),
        candidate_dim=candidate_feature_dim(),
        global_dim=global_feature_dim(),
        candidate_count=candidate_count,
        hidden_size=hidden_size,
    ).to(device)
    missing, unexpected = policy.load_state_dict(state, strict=False)
    if missing:
        print(f"[load_policy] missing keys: {missing}")
    if unexpected:
        print(f"[load_policy] unexpected keys: {unexpected}")
    policy.eval()
    return policy


def format_diagnostic_report(report: DiagnosticReport) -> str:
    """Format a DiagnosticReport as a human-readable table."""
    lines = []
    wr = report.wins / max(report.games, 1)
    lines.append(f"=== Rollout Diagnostic ===")
    lines.append(f"Opponent: {report.opponent}  Games: {report.games}  "
                  f"WinRate: {wr:.1%} ({report.wins}W/{report.losses}L/{report.draws}D)")
    lines.append("")

    # --- Global stats ---
    n = max(report.total_decisions, 1)
    invalid_rate = report.invalid_count / n * 100
    fallback_rate = report.fallback_count / n * 100
    lines.append("--- Global stats ---")
    lines.append(f"Total decisions:          {report.total_decisions}")
    lines.append(f"Avg decisions per game:   {report.total_decisions / max(report.games, 1):.0f}")
    lines.append(f"Invalid rate:             {invalid_rate:.2f}%  {'*** MUST BE ZERO ***' if invalid_rate > 0 else '(OK)'}")
    lines.append(f"Fallback rate:            {fallback_rate:.2f}%  {'*** MUST BE NEAR ZERO ***' if fallback_rate > 0.5 else '(OK)'}")
    lines.append("")

    # --- Legal action stats ---
    lines.append("--- Legal action count distribution ---")
    max_count = max(report.legal_count_hist.keys()) if report.legal_count_hist else 0
    for lc in range(1, max_count + 1):
        count = report.legal_count_hist.get(lc, 0)
        pct = count / n * 100
        bar = _bar(pct, 50)
        label = "noop-only" if lc == 1 else ""
        lines.append(f"  {lc:2d} ({label:12s}): {bar} {pct:.1f}%  ({count})")
    lines.append("")

    # --- Policy behavior ---
    noop_only_pct = report.noop_only_total / n * 100
    has_non_noop_pct = report.has_non_noop_total / n * 100
    lines.append("--- Policy behavior ---")
    lines.append(f"Noop-only states:         {noop_only_pct:.1f}% (policy has no choice)")
    lines.append(f"Has-non-noop states:      {has_non_noop_pct:.1f}% (policy CAN act)")
    if report.has_non_noop_total > 0:
        noop_when_could = report.chose_noop_when_could_act_total / report.has_non_noop_total * 100
        acted_pct = 100 - noop_when_could
        lines.append(f"  -> Policy chose noop:   {noop_when_could:.1f}% of has-non-noop "
                     f"{'(HIGH — should reduce)' if noop_when_could > 30 else '(OK)'}")
        lines.append(f"  -> Policy acted:        {acted_pct:.1f}% of has-non-noop "
                     f"(chose expand/attack/reinforce)")
    lines.append("")

    # --- Action distribution (has-non-noop states) ---
    if report.has_non_noop_total > 0:
        lines.append("--- Action distribution (has-non-noop states only) ---")
        hn = max(report.has_non_noop_total, 1)
        expand_pct = report.expand_total / hn * 100
        attack_pct = report.attack_total / hn * 100
        reinforce_pct = report.reinforce_total / hn * 100
        noop_chosen_pct = report.chose_noop_when_could_act_total / hn * 100
        total_acted = report.expand_total + report.attack_total + report.reinforce_total
        lines.append(f"Expand (neutral):         {expand_pct:.1f}%")
        lines.append(f"Attack (enemy):           {attack_pct:.1f}%")
        lines.append(f"Reinforce (friendly):     {reinforce_pct:.1f}%")
        lines.append(f"Noop (chosen):            {noop_chosen_pct:.1f}%")
        lines.append(f"Total acted:              {total_acted} decisions")
        lines.append("")

    # --- By game phase ---
    if report.phase_buckets:
        lines.append("--- By game phase (has-non-noop states, action %) ---")
        phases = ["early", "mid", "late"]
        lines.append(f"{'Phase':<10} {'States':>7} {'NoopOnly%':>9} {'Noop%':>7} {'Expand%':>8} {'Attack%':>8} {'Reinf%':>7}")
        for phase in phases:
            b = report.phase_buckets.get(phase)
            if b is None or b.total == 0:
                continue
            hn_phase = max(b.has_non_noop, 1)
            lines.append(
                f"{phase:<10} {b.total:>7} "
                f"{b.noop_only / max(b.total, 1) * 100:>8.1f} "
                f"{b.chose_noop_when_could_act / hn_phase * 100:>6.1f} "
                f"{b.expand / hn_phase * 100:>7.1f} "
                f"{b.attack / hn_phase * 100:>7.1f} "
                f"{b.reinforce / hn_phase * 100:>6.1f}"
            )
        lines.append("")

    # --- By source ship count ---
    if report.ship_buckets:
        lines.append("--- By source ship count ---")
        lines.append(f"{'Ships':<10} {'States':>7} {'NoopOnly%':>9} {'Noop%':>7} {'Act%':>6} {'Expand%':>8} {'Attack%':>8} {'Reinf%':>7}")
        for srange in ["1-9", "10-49", "50+"]:
            b = report.ship_buckets.get(srange)
            if b is None or b.total == 0:
                continue
            hn_ship = max(b.has_non_noop, 1)
            total_ship = max(b.total, 1)
            act_pct = (b.has_non_noop - b.chose_noop_when_could_act) / hn_ship * 100
            lines.append(
                f"{srange:<10} {b.total:>7} "
                f"{b.noop_only / total_ship * 100:>8.1f} "
                f"{b.chose_noop_when_could_act / hn_ship * 100:>6.1f} "
                f"{act_pct:>5.1f} "
                f"{b.expand / hn_ship * 100:>7.1f} "
                f"{b.attack / hn_ship * 100:>7.1f} "
                f"{b.reinforce / hn_ship * 100:>6.1f}"
            )
        lines.append("")

    # --- PPO batch signal ratio ---
    lines.append("--- PPO batch decision value (simulated 128-decision batches) ---")
    batch_size = 128
    all_decisions = [d for ep in report.episodes for d in ep.decisions]
    signal_ratio = 0.0
    if len(all_decisions) >= batch_size:
        lines.append(f"{'Batch':>6} {'Decisions':>10} {'NoopOnly%':>10} {'RealAction%':>11} {'Acted%':>7}")
        batch_idx = 0
        for start in range(0, len(all_decisions), batch_size):
            chunk = all_decisions[start:start + batch_size]
            if len(chunk) < batch_size // 2:
                break
            batch_idx += 1
            noop_only_c = sum(1 for d in chunk if d.is_noop_only)
            has_non = sum(1 for d in chunk if d.has_non_noop)
            acted = sum(1 for d in chunk if d.has_non_noop and not d.chose_noop)
            lines.append(
                f"{batch_idx:>6} {len(chunk):>10} "
                f"{noop_only_c / max(len(chunk), 1) * 100:>9.1f} "
                f"{has_non / max(len(chunk), 1) * 100:>10.1f} "
                f"{acted / max(has_non, 1) * 100:>6.1f}"
            )
        acted_batches = 0
        total_batches = 0
        for start in range(0, len(all_decisions), batch_size):
            chunk = all_decisions[start:start + batch_size]
            if len(chunk) < batch_size // 2:
                break
            total_batches += 1
            has_non = sum(1 for d in chunk if d.has_non_noop)
            acted = sum(1 for d in chunk if d.has_non_noop and not d.chose_noop)
            if has_non > 0 and acted / has_non >= 0.5:
                acted_batches += 1
        signal_ratio = acted_batches / max(total_batches, 1)
        lines.append(f"  Signal ratio (batches with >=50% acted): {acted_batches}/{total_batches} = {signal_ratio:.1%}")
        if signal_ratio < 0.5:
            lines.append(f"  WARN: <50% of batches have majority real actions — PPO learns from noise")
    lines.append("")

    # --- Summary ---
    lines.append("--- Go/No-Go ---")
    flags = []
    if invalid_rate > 0:
        flags.append(f"FAIL: invalid_rate={invalid_rate:.2f}% (must be 0)")
    if fallback_rate > 0.5:
        flags.append(f"FAIL: fallback_rate={fallback_rate:.2f}% (must be <0.5%)")
    if report.has_non_noop_total > 0:
        noop_when_could = report.chose_noop_when_could_act_total / report.has_non_noop_total * 100
        if noop_when_could > 30:
            flags.append(f"WARN: policy_noop_when_could_act={noop_when_could:.1f}% (expected <30%)")
    if noop_only_pct > 80:
        flags.append(f"WARN: noop_only_ratio={noop_only_pct:.1f}% — candidate selection may be too restrictive")
    if len(all_decisions) >= batch_size and signal_ratio < 0.5:
        flags.append(f"WARN: batch signal ratio={signal_ratio:.1%} — PPO would learn from noise")
    if not flags:
        flags.append("ALL CHECKS PASSED")
    for f in flags:
        lines.append(f"  {f}")

    return "\n".join(lines)


def _bar(pct: float, width: int = 50) -> str:
    """Simple ASCII bar chart."""
    n = int(round(pct / 100 * width))
    if n == 0 and pct > 0:
        n = 1
    return "█" * n + (" " * (width - n))
