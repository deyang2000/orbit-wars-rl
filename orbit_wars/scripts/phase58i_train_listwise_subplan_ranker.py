#!/usr/bin/env python3
"""Phase 58I: listwise subplan ranker over cached candidate slates.

This script fixes the Phase 58H mismatch where positives were trained as
sampled pairwise examples but evaluated as a row-level top-k ranking problem.
It caches candidates once, labels all exact-equivalent positives, then trains a
multi-positive listwise softmax loss on row slates.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import random
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

ROOT = os.environ.get("ORBIT_WARS_ROOT", str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, ROOT)
sys.path.insert(0, f"{ROOT}/src")

from scripts.phase58h_train_subplan_ranker import FEAT_DIM, subplan_feature
from src.jax_rl.planner_candidates import classify_teacher_subplans, generate_subplans


def exact_key(c) -> tuple:
    return (c.target_id, frozenset(c.source_ids), len(c.expanded_actions))


def teacher_key(t: dict) -> tuple:
    return (t["primary_target_id"], frozenset(t["source_ids"]), t["launch_count"])


@dataclass
class RowCache:
    seed: int | None
    step: int | None
    features: np.ndarray
    labels: np.ndarray
    target_labels: np.ndarray
    source_labels: np.ndarray
    legal: np.ndarray
    cand_keys: list[tuple]
    cand_intents: list[str]
    cand_ratios: list[float]
    cand_rules: list[str]
    teacher_keys: list[tuple]
    teacher_intents: list[str]
    hard_indices: np.ndarray | None = None


def load_rows(paths: list[str], limit: int) -> list[dict]:
    rows = []
    for path in paths:
        with open(path) as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
                if limit and len(rows) >= limit:
                    return rows
    return rows


def build_cache(rows: list[dict], max_candidates: int = 0) -> tuple[list[RowCache], dict]:
    cache: list[RowCache] = []
    stats = {
        "rows": 0,
        "active_rows": 0,
        "teacher_subplans": 0,
        "covered_teacher_subplans": 0,
        "positive_candidates": 0,
        "candidate_count_sum": 0,
        "candidate_count_max": 0,
    }
    for row in rows:
        stats["rows"] += 1
        cands = generate_subplans(row)
        if max_candidates and len(cands) > max_candidates:
            # Keep all currently-positive-looking candidates impossible here
            # without labels, so only use this for debugging.
            cands = cands[:max_candidates]
        if not cands:
            continue
        teachers = [t for t in classify_teacher_subplans(row) if t["intent"] != "noop"]
        if not teachers:
            continue
        stats["active_rows"] += 1
        stats["teacher_subplans"] += len(teachers)
        feats = np.stack([subplan_feature(c) for c in cands], axis=0).astype(np.float32)
        cand_keys = [exact_key(c) for c in cands]
        cand_intents = [c.intent for c in cands]
        cand_ratios = [float(c.amount_ratio) for c in cands]
        cand_rules = [c.amount_rule for c in cands]
        cand_key_set = set(cand_keys)
        tkeys = [teacher_key(t) for t in teachers]
        tkey_set = set(tkeys)
        teacher_targets = {k[0] for k in tkeys}
        teacher_sources = {k[1] for k in tkeys}
        labels = np.asarray([k in tkey_set for k in cand_keys], dtype=np.float32)
        target_labels = np.asarray([k[0] in teacher_targets for k in cand_keys], dtype=np.float32)
        source_labels = np.asarray([k[1] in teacher_sources for k in cand_keys], dtype=np.float32)
        legal = np.asarray([bool(c.expanded_actions) and all(a[2] >= 1 for a in c.expanded_actions) for c in cands], dtype=bool)
        covered = sum(1 for k in tkeys if k in cand_key_set)
        stats["covered_teacher_subplans"] += covered
        stats["positive_candidates"] += int(labels.sum())
        stats["candidate_count_sum"] += len(cands)
        stats["candidate_count_max"] = max(stats["candidate_count_max"], len(cands))
        cache.append(RowCache(
            seed=row.get("seed"),
            step=row.get("step"),
            features=feats,
            labels=labels,
            target_labels=target_labels,
            source_labels=source_labels,
            legal=legal,
            cand_keys=cand_keys,
            cand_intents=cand_intents,
            cand_ratios=cand_ratios,
            cand_rules=cand_rules,
            teacher_keys=tkeys,
            teacher_intents=[t["intent"] for t in teachers],
        ))
    stats["avg_candidate_count"] = stats["candidate_count_sum"] / max(1, len(cache))
    stats["coverage"] = stats["covered_teacher_subplans"] / max(1, stats["teacher_subplans"])
    stats["avg_positive_candidates_per_active_row"] = stats["positive_candidates"] / max(1, len(cache))
    return cache, stats


def compute_norm(cache: list[RowCache]) -> tuple[np.ndarray, np.ndarray]:
    total = 0
    s = np.zeros((FEAT_DIM,), dtype=np.float64)
    ss = np.zeros((FEAT_DIM,), dtype=np.float64)
    for r in cache:
        x = r.features.astype(np.float64)
        s += x.sum(axis=0)
        ss += (x * x).sum(axis=0)
        total += len(x)
    mean = (s / max(1, total)).astype(np.float32)
    var = ss / max(1, total) - mean.astype(np.float64) ** 2
    std = np.sqrt(np.maximum(var, 1e-6)).astype(np.float32)
    return mean, std


def init_params(key, hidden: int):
    k1, k2, k3 = jax.random.split(key, 3)
    return {
        "w0": jax.random.normal(k1, (FEAT_DIM, hidden)) * jnp.sqrt(2 / FEAT_DIM),
        "b0": jnp.zeros((hidden,)),
        "w1": jax.random.normal(k2, (hidden, hidden)) * jnp.sqrt(2 / hidden),
        "b1": jnp.zeros((hidden,)),
        "exact_w": jax.random.normal(k3, (hidden, 1)) * 0.01,
        "exact_b": jnp.zeros((1,)),
        "target_w": jax.random.normal(k3, (hidden, 1)) * 0.01,
        "target_b": jnp.zeros((1,)),
        "source_w": jax.random.normal(k3, (hidden, 1)) * 0.01,
        "source_b": jnp.zeros((1,)),
    }


def forward(p, x):
    h = jax.nn.relu(x @ p["w0"] + p["b0"])
    h = jax.nn.relu(h @ p["w1"] + p["b1"])
    exact = (h @ p["exact_w"] + p["exact_b"]).squeeze(-1)
    target = (h @ p["target_w"] + p["target_b"]).squeeze(-1)
    source = (h @ p["source_w"] + p["source_b"]).squeeze(-1)
    return exact, target, source, exact + 0.35 * target + 0.35 * source


def forward_np(p, x: np.ndarray) -> np.ndarray:
    h = np.maximum(0.0, x @ np.asarray(p["w0"]) + np.asarray(p["b0"]))
    h = np.maximum(0.0, h @ np.asarray(p["w1"]) + np.asarray(p["b1"]))
    exact = (h @ np.asarray(p["exact_w"]) + np.asarray(p["exact_b"])).reshape(-1)
    target = (h @ np.asarray(p["target_w"]) + np.asarray(p["target_b"])).reshape(-1)
    source = (h @ np.asarray(p["source_w"]) + np.asarray(p["source_b"])).reshape(-1)
    return exact + 0.35 * target + 0.35 * source


def _source_overlap(a: frozenset, b: frozenset) -> float:
    if not a:
        return 0.0
    return len(a & b) / len(a)


def _hard_category(row: RowCache, idx: int) -> tuple[str, float]:
    ck = row.cand_keys[idx]
    c_target, c_sources, c_launch = ck
    best = ("unrelated", 0.0)
    for tk, ti in zip(row.teacher_keys, row.teacher_intents):
        t_target, t_sources, t_launch = tk
        overlap = _source_overlap(t_sources, c_sources)
        sim = 0.0
        sim += 1.0 if c_target == t_target else 0.0
        sim += overlap
        sim += 1.0 if c_sources == t_sources else 0.0
        sim += 0.5 if c_launch == t_launch else 0.0
        sim += 0.5 if row.cand_intents[idx] == ti else 0.0
        if sim > best[1]:
            if c_target == t_target and c_sources == t_sources and c_launch != t_launch:
                cat = "same_target_source_wrong_launch"
            elif c_target == t_target and c_sources != t_sources:
                cat = "same_target_wrong_source"
            elif c_target != t_target and c_sources == t_sources:
                cat = "same_source_wrong_target"
            elif row.cand_intents[idx] != ti:
                cat = "intent_wrong"
            elif c_launch != t_launch:
                cat = "launch_wrong"
            else:
                cat = "near_miss"
            best = (cat, sim)
    return best


def refresh_hard_negatives(params, cache: list[RowCache], mean: np.ndarray, std: np.ndarray,
                           per_row: int, top_scan: int = 512) -> dict:
    stats = {
        "rows": len(cache),
        "rows_with_hard": 0,
        "hard_total": 0,
        "hard_per_row_mean": 0.0,
        "hard_per_row_p90": 0.0,
        "avg_similarity": 0.0,
        "intent_counts": {},
        "category_counts": {},
        "target_label_rate": 0.0,
        "source_label_rate": 0.0,
    }
    per_counts = []
    sims = []
    intent_counts: Counter[str] = Counter()
    category_counts: Counter[str] = Counter()
    target_hits = 0
    source_hits = 0
    for row in cache:
        x = (row.features - mean) / std
        scores = forward_np(params, x)
        scores = np.where(row.legal, scores, -1e9)
        order = np.argsort(scores)[::-1]
        hard = []
        for idx in order[: min(top_scan, len(order))]:
            idx = int(idx)
            if row.labels[idx] > 0 or not row.legal[idx]:
                continue
            hard.append(idx)
            cat, sim = _hard_category(row, idx)
            sims.append(sim)
            intent_counts[row.cand_intents[idx]] += 1
            category_counts[cat] += 1
            target_hits += int(row.target_labels[idx] > 0)
            source_hits += int(row.source_labels[idx] > 0)
            if len(hard) >= per_row:
                break
        row.hard_indices = np.asarray(hard, dtype=np.int32)
        per_counts.append(len(hard))
    total = sum(per_counts)
    stats["rows_with_hard"] = sum(1 for x in per_counts if x > 0)
    stats["hard_total"] = total
    stats["hard_per_row_mean"] = float(np.mean(per_counts)) if per_counts else 0.0
    stats["hard_per_row_p90"] = float(np.quantile(per_counts, 0.9)) if per_counts else 0.0
    stats["avg_similarity"] = float(np.mean(sims)) if sims else 0.0
    stats["intent_counts"] = dict(intent_counts.most_common())
    stats["category_counts"] = dict(category_counts.most_common())
    stats["target_label_rate"] = target_hits / max(1, total)
    stats["source_label_rate"] = source_hits / max(1, total)
    return stats


def _multi_pos_loss(scores, y, valid):
    scores = jnp.where(valid, scores, -1e9)
    log_den = jax.nn.logsumexp(scores, axis=1)
    pos_count = jnp.maximum(1.0, y.sum(axis=1))
    return ((log_den[:, None] - scores) * y).sum(axis=1) / pos_count


def listwise_loss(p, batch):
    x, y, yt, ys, valid = batch
    exact, target, source, scores = forward(p, x)
    pos_loss = _multi_pos_loss(scores, y, valid)
    target_loss = _multi_pos_loss(target, yt, valid)
    source_loss = _multi_pos_loss(source, ys, valid)
    total_loss = pos_loss + 0.25 * target_loss + 0.25 * source_loss
    scores = jnp.where(valid, scores, -1e9)
    top1 = jnp.argmax(scores, axis=1)
    top1_hit = jnp.take_along_axis(y, top1[:, None], axis=1).squeeze(1)
    return total_loss.mean(), {
        "loss": total_loss.mean(),
        "exact_loss": pos_loss.mean(),
        "target_loss": target_loss.mean(),
        "source_loss": source_loss.mean(),
        "top1_hit": top1_hit.mean(),
        "avg_pos": jnp.maximum(1.0, y.sum(axis=1)).mean(),
    }


def sample_batch(cache: list[RowCache], row_indices: np.ndarray, slate_size: int,
                 mean: np.ndarray, std: np.ndarray, rng: np.random.RandomState,
                 hard_per_row: int = 0):
    xs, ys, yts, yss, valids = [], [], [], [], []
    for ri in row_indices:
        row = cache[int(ri)]
        pos = np.flatnonzero((row.labels > 0) & row.legal)
        neg = np.flatnonzero((row.labels <= 0) & row.legal)
        if len(pos) == 0:
            pos = np.flatnonzero(row.labels > 0)
        keep = list(pos)
        if hard_per_row > 0 and row.hard_indices is not None and len(row.hard_indices) > 0:
            hard = row.hard_indices
            if len(hard) > hard_per_row:
                hard = rng.choice(hard, size=hard_per_row, replace=False)
            keep.extend(int(x) for x in hard)
        budget = max(0, slate_size - len(keep))
        if len(neg) > 0 and budget > 0:
            keep.extend(rng.choice(neg, size=min(budget, len(neg)), replace=False).tolist())
        if len(keep) < slate_size:
            extra_pool = np.arange(len(row.features))
            keep.extend(rng.choice(extra_pool, size=slate_size - len(keep), replace=True).tolist())
        rng.shuffle(keep)
        keep = np.asarray(keep[:slate_size], dtype=np.int32)
        x = (row.features[keep] - mean) / std
        y = row.labels[keep].astype(np.float32)
        yt = row.target_labels[keep].astype(np.float32)
        ys_ = row.source_labels[keep].astype(np.float32)
        valid = row.legal[keep].astype(bool)
        xs.append(x)
        ys.append(y)
        yts.append(yt)
        yss.append(ys_)
        valids.append(valid)
    return np.stack(xs), np.stack(ys), np.stack(yts), np.stack(yss), np.stack(valids)


def evaluate(params, cache: list[RowCache], mean: np.ndarray, std: np.ndarray, topk: int = 5) -> dict:
    stats = {
        "rows": len(cache),
        "teacher_subplans": 0,
        "covered_teacher_subplans": 0,
        "top1": 0,
        "top5": 0,
        "source_top1": 0,
        "target_top1": 0,
        "source_top5": 0,
        "target_top5": 0,
        "illegal_top1": 0,
        "empty_top1": 0,
    }
    for row in cache:
        x = (row.features - mean) / std
        scores = forward_np(params, x)
        scores = np.where(row.legal, scores, -1e9)
        order = np.argsort(scores)[::-1]
        top = order[:topk]
        top1_key = row.cand_keys[int(order[0])]
        top5_keys = [row.cand_keys[int(i)] for i in top]
        stats["illegal_top1"] += int(not row.legal[int(order[0])])
        stats["empty_top1"] += int(len(top1_key[1]) == 0)
        for tk in row.teacher_keys:
            stats["teacher_subplans"] += 1
            good = [i for i, ck in enumerate(row.cand_keys) if ck == tk]
            if not good:
                continue
            stats["covered_teacher_subplans"] += 1
            stats["top1"] += int(int(order[0]) in good)
            stats["top5"] += int(any(int(i) in good for i in top))
            stats["source_top1"] += int(top1_key[1] == tk[1])
            stats["target_top1"] += int(top1_key[0] == tk[0])
            stats["source_top5"] += int(any(ck[1] == tk[1] for ck in top5_keys))
            stats["target_top5"] += int(any(ck[0] == tk[0] for ck in top5_keys))
    denom = max(1, stats["teacher_subplans"])
    return {
        **stats,
        "coverage": stats["covered_teacher_subplans"] / denom,
        "top1_recall": stats["top1"] / denom,
        "top5_recall": stats["top5"] / denom,
        "source_set_recall": stats["source_top1"] / denom,
        "target_recall": stats["target_top1"] / denom,
        "source_set_top5_recall": stats["source_top5"] / denom,
        "target_top5_recall": stats["target_top5"] / denom,
        "illegal_top1_rate": stats["illegal_top1"] / max(1, stats["rows"]),
        "empty_top1_rate": stats["empty_top1"] / max(1, stats["rows"]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", action="append", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--limit", type=int, default=1200)
    ap.add_argument("--train-frac", type=float, default=0.8)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-rows", type=int, default=16)
    ap.add_argument("--slate-size", type=int, default=1024)
    ap.add_argument("--hidden", type=int, default=384)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--hard-start-epoch", type=int, default=0)
    ap.add_argument("--hard-refresh-every", type=int, default=1)
    ap.add_argument("--hard-per-row", type=int, default=0)
    ap.add_argument("--hard-top-scan", type=int, default=512)
    ap.add_argument("--seed", type=int, default=20260620)
    args = ap.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    rows = load_rows(args.data, args.limit)
    cache, cache_stats = build_cache(rows)
    rng = np.random.RandomState(args.seed)
    order = np.arange(len(cache))
    rng.shuffle(order)
    split = max(1, min(len(order) - 1, int(len(order) * args.train_frac)))
    train_idx = order[:split]
    val_idx = order[split:]
    train_cache = [cache[int(i)] for i in train_idx]
    val_cache = [cache[int(i)] for i in val_idx]
    mean, std = compute_norm(train_cache)
    print(json.dumps({
        "cache": cache_stats,
        "split": {"train_rows": len(train_cache), "val_rows": len(val_cache), "train_frac": args.train_frac},
        "feature_dim": FEAT_DIM,
    }), flush=True)

    params = init_params(jax.random.PRNGKey(args.seed), args.hidden)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(args.lr, weight_decay=1e-4))
    opt_state = opt.init(params)

    @jax.jit
    def step(params, opt_state, batch):
        (loss, met), grads = jax.value_and_grad(listwise_loss, has_aux=True)(params, batch)
        updates, opt_state = opt.update(grads, opt_state, params)
        return optax.apply_updates(params, updates), opt_state, loss, met

    best_top5 = -1.0
    best_params = params
    train_metrics = []
    hard_metrics = []
    for ep in range(args.epochs):
        use_hard = args.hard_per_row > 0 and ep + 1 >= args.hard_start_epoch
        if use_hard and ((ep + 1 - args.hard_start_epoch) % max(1, args.hard_refresh_every) == 0):
            hm = refresh_hard_negatives(params, train_cache, mean, std, args.hard_per_row, args.hard_top_scan)
            hm["epoch"] = ep + 1
            hard_metrics.append(hm)
            print(json.dumps({"hard_mining": hm}), flush=True)
        rng.shuffle(train_idx)
        losses, last = [], {}
        for start in range(0, len(train_idx), args.batch_rows):
            bi = train_idx[start:start + args.batch_rows]
            x, y, yt, ys, valid = sample_batch(
                cache, bi, args.slate_size, mean, std, rng,
                hard_per_row=args.hard_per_row if use_hard else 0,
            )
            params, opt_state, loss, met = step(
                params, opt_state,
                (jnp.asarray(x), jnp.asarray(y), jnp.asarray(yt), jnp.asarray(ys), jnp.asarray(valid)),
            )
            losses.append(float(loss))
            last = {k: float(v) for k, v in met.items()}
        val = evaluate(params, val_cache, mean, std)
        row = {
            "epoch": ep + 1,
            "loss": float(np.mean(losses)),
            **last,
            "val_top1": val["top1_recall"],
            "val_top5": val["top5_recall"],
            "val_source_top1": val["source_set_recall"],
            "val_target_top1": val["target_recall"],
        }
        train_metrics.append(row)
        print(json.dumps(row), flush=True)
        if val["top5_recall"] > best_top5:
            best_top5 = val["top5_recall"]
            best_params = jax.tree.map(lambda x: np.asarray(x).copy(), params)
            ckpt = jax.tree.map(np.asarray, params)
            ckpt["meta"] = {
                "model": "phase58i_listwise_subplan_ranker",
                "feature_dim": FEAT_DIM,
                "mean": mean,
                "std": std,
                "cache": cache_stats,
                "split": {"train_rows": len(train_cache), "val_rows": len(val_cache), "train_frac": args.train_frac},
            }
            with open(out / "listwise_subplan_ranker_best.pkl", "wb") as f:
                pickle.dump(ckpt, f)

    params = best_params
    train_eval = evaluate(params, train_cache, mean, std)
    val_eval = evaluate(params, val_cache, mean, std)
    full_eval = evaluate(params, cache, mean, std)
    report = {
        "data": args.data,
        "limit": args.limit,
        "split": {"train_rows": len(train_cache), "val_rows": len(val_cache), "train_frac": args.train_frac, "seed": args.seed},
        "cache": cache_stats,
        "train": train_metrics,
        "hard_mining": hard_metrics,
        "eval": {"train": train_eval, "val": val_eval, "full": full_eval},
        "baseline_old_top5": 0.121,
        "gate_12p1_pass": val_eval["top5_recall"] > 0.121,
        "gate_25_pass": val_eval["top5_recall"] >= 0.25,
    }
    with open(out / "phase58i_listwise_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report["eval"] | {
        "checkpoint": str(out / "listwise_subplan_ranker_best.pkl"),
        "gate_12p1_pass": report["gate_12p1_pass"],
        "gate_25_pass": report["gate_25_pass"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
