#!/usr/bin/env python3
"""Phase 58H: train a planner-level subplan ranker."""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import random
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

ROOT = os.environ.get("ORBIT_WARS_ROOT", str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, ROOT)
sys.path.insert(0, f"{ROOT}/src")

from src.jax_rl.planner_candidates import INTENTS, classify_teacher_subplans, generate_subplans

AMOUNT_RULES = ("noop", "ratio", "target_need_split", "timed_snipe", "defense_split", "same_source_split")
VALUE_DIM = 44
RISK_DIM = 4
MISC_DIM = 8
ID_DIM = 64
FEAT_DIM = len(INTENTS) + len(AMOUNT_RULES) + VALUE_DIM + RISK_DIM + MISC_DIM + ID_DIM * 2


def subplan_feature(c) -> np.ndarray:
    intent = [float(c.intent == x) for x in INTENTS]
    rule = [float(c.amount_rule == x) for x in AMOUNT_RULES]
    value = list(c.value_features) if c.value_features else [0.0] * VALUE_DIM
    risk = list(c.risk_features) if c.risk_features else [0.0] * RISK_DIM
    misc = [
        len(c.source_ids) / 8.0,
        len(c.expanded_actions) / 8.0,
        (float(c.target_id) / 100.0) if c.target_id is not None else -1.0,
        c.amount_ratio,
        c.estimated_arrival / 100.0,
        (min(c.source_ids) / 100.0) if c.source_ids else -1.0,
        (sum(c.source_ids) / max(1, len(c.source_ids)) / 100.0) if c.source_ids else -1.0,
        (max(c.source_ids) / 100.0) if c.source_ids else -1.0,
    ]
    source_mask = [0.0] * ID_DIM
    for sid in c.source_ids:
        if 0 <= int(sid) < ID_DIM:
            source_mask[int(sid)] += 1.0 / max(1, len(c.source_ids))
    target_mask = [0.0] * ID_DIM
    if c.target_id is not None and 0 <= int(c.target_id) < ID_DIM:
        target_mask[int(c.target_id)] = 1.0
    return np.asarray(intent + rule + value + risk + misc + source_mask + target_mask, dtype=np.float32)


def exact_key(c) -> tuple:
    return (c.target_id, frozenset(c.source_ids), len(c.expanded_actions))


def teacher_key(t) -> tuple:
    return (t["primary_target_id"], frozenset(t["source_ids"]), t["launch_count"])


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


def build_pairs(rows: list[dict], neg_per_pos: int, seed: int):
    rng = random.Random(seed)
    pos, neg, intent_y = [], [], []
    metrics = {
        "rows": 0,
        "teacher_subplans": 0,
        "mapped_subplans": 0,
        "negative_pairs": 0,
    }
    for row in rows:
        metrics["rows"] += 1
        cands = generate_subplans(row)
        if not cands:
            continue
        by_key = {}
        for c in cands:
            by_key.setdefault(exact_key(c), c)
        teachers = [t for t in classify_teacher_subplans(row) if t["intent"] != "noop"]
        for t in teachers:
            metrics["teacher_subplans"] += 1
            pc = by_key.get(teacher_key(t))
            if pc is None:
                continue
            metrics["mapped_subplans"] += 1
            same_target = [c for c in cands if c.target_id == pc.target_id and exact_key(c) != exact_key(pc)]
            same_intent = [c for c in cands if c.intent == pc.intent and exact_key(c) != exact_key(pc)]
            pool = same_target[:]
            rng.shuffle(same_intent)
            pool.extend(same_intent[: neg_per_pos])
            if len(pool) < neg_per_pos:
                pool.extend([c for c in rng.sample(cands, min(len(cands), neg_per_pos * 2)) if exact_key(c) != exact_key(pc)])
            rng.shuffle(pool)
            for nc in pool[:neg_per_pos]:
                pos.append(subplan_feature(pc))
                neg.append(subplan_feature(nc))
                intent_y.append(INTENTS.index(pc.intent))
                metrics["negative_pairs"] += 1
    return np.asarray(pos, np.float32), np.asarray(neg, np.float32), np.asarray(intent_y, np.int32), metrics


def init_params(key, hidden: int):
    k1, k2, k3, k4 = jax.random.split(key, 4)
    return {
        "w0": jax.random.normal(k1, (FEAT_DIM, hidden)) * jnp.sqrt(2 / FEAT_DIM),
        "b0": jnp.zeros((hidden,)),
        "w1": jax.random.normal(k2, (hidden, hidden)) * jnp.sqrt(2 / hidden),
        "b1": jnp.zeros((hidden,)),
        "score_w": jax.random.normal(k3, (hidden, 1)) * 0.01,
        "score_b": jnp.zeros((1,)),
        "intent_w": jax.random.normal(k4, (hidden, len(INTENTS))) * 0.01,
        "intent_b": jnp.zeros((len(INTENTS),)),
    }


def forward(p, x):
    h = jax.nn.relu(x @ p["w0"] + p["b0"])
    h = jax.nn.relu(h @ p["w1"] + p["b1"])
    return (h @ p["score_w"] + p["score_b"]).squeeze(-1), h @ p["intent_w"] + p["intent_b"]


def forward_np(p, x: np.ndarray):
    h = np.maximum(0.0, x @ np.asarray(p["w0"]) + np.asarray(p["b0"]))
    h = np.maximum(0.0, h @ np.asarray(p["w1"]) + np.asarray(p["b1"]))
    return (h @ np.asarray(p["score_w"]) + np.asarray(p["score_b"])).reshape(-1), h @ np.asarray(p["intent_w"]) + np.asarray(p["intent_b"])


def loss_fn(p, batch, margin):
    px, nx, iy = batch
    ps, ilogits = forward(p, px)
    ns, _ = forward(p, nx)
    rank_loss = jnp.log1p(jnp.exp(ns - ps + margin)).mean()
    intent_loss = -jnp.take_along_axis(jax.nn.log_softmax(ilogits), iy[:, None], -1).squeeze(-1).mean()
    intent_acc = (jnp.argmax(ilogits, axis=-1) == iy).mean()
    return rank_loss + 0.25 * intent_loss, {
        "rank_loss": rank_loss,
        "intent_loss": intent_loss,
        "intent_acc": intent_acc,
        "pos_gt_neg": (ps > ns).mean(),
        "score_gap": ps.mean() - ns.mean(),
    }


def evaluate_offline(params, rows: list[dict], max_rows: int):
    stats = dict(total=0, top1=0, top5=0, intent_top1=0, source_top1=0, target_top1=0, legal=0)
    for row in rows[:max_rows]:
        cands = generate_subplans(row)
        if not cands:
            continue
        feats = np.stack([subplan_feature(c) for c in cands], axis=0)
        scores, intent_logits = forward_np(params, feats)
        order = np.argsort(scores)[::-1]
        for t in classify_teacher_subplans(row):
            if t["intent"] == "noop":
                continue
            stats["total"] += 1
            key = teacher_key(t)
            good = [i for i, c in enumerate(cands) if exact_key(c) == key]
            if not good:
                continue
            stats["top1"] += int(order[0] in good)
            stats["top5"] += int(any(i in good for i in order[:5]))
            best = cands[int(order[0])]
            stats["intent_top1"] += int(best.intent == t["intent"])
            stats["source_top1"] += int(frozenset(best.source_ids) == frozenset(t["source_ids"]))
            stats["target_top1"] += int(best.target_id == t["primary_target_id"])
            stats["legal"] += int(all(a[2] >= 1 for a in best.expanded_actions))
    denom = max(1, stats["total"])
    return {
        **stats,
        "top1_recall": stats["top1"] / denom,
        "top5_recall": stats["top5"] / denom,
        "intent_acc": stats["intent_top1"] / denom,
        "source_set_recall": stats["source_top1"] / denom,
        "target_recall": stats["target_top1"] / denom,
        "expanded_action_legality": stats["legal"] / denom,
    }


def mine_hard_pairs(params, rows: list[dict], hard_per_pos: int):
    pos, neg, intent_y = [], [], []
    metrics = {"teacher_subplans": 0, "mapped_subplans": 0, "hard_pairs": 0}
    for row in rows:
        cands = generate_subplans(row)
        if not cands:
            continue
        by_key = {}
        for i, c in enumerate(cands):
            by_key.setdefault(exact_key(c), i)
        feats = np.stack([subplan_feature(c) for c in cands], axis=0)
        scores, _ = forward_np(params, feats)
        order = np.argsort(scores)[::-1]
        for t in classify_teacher_subplans(row):
            if t["intent"] == "noop":
                continue
            metrics["teacher_subplans"] += 1
            key = teacher_key(t)
            pi = by_key.get(key)
            if pi is None:
                continue
            metrics["mapped_subplans"] += 1
            added = 0
            for ni in order:
                ni = int(ni)
                if ni == pi or exact_key(cands[ni]) == key:
                    continue
                pos.append(feats[pi])
                neg.append(feats[ni])
                intent_y.append(INTENTS.index(cands[pi].intent))
                added += 1
                metrics["hard_pairs"] += 1
                if added >= hard_per_pos:
                    break
    return np.asarray(pos, np.float32), np.asarray(neg, np.float32), np.asarray(intent_y, np.int32), metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", action="append", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--limit", type=int, default=2000)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--margin", type=float, default=0.3)
    ap.add_argument("--neg-per-pos", type=int, default=8)
    ap.add_argument("--hard-mine-rounds", type=int, default=0)
    ap.add_argument("--hard-neg-per-pos", type=int, default=8)
    ap.add_argument("--hard-epochs", type=int, default=4)
    ap.add_argument("--hard-mine-limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20260613)
    args = ap.parse_args()

    rows = load_rows(args.data, args.limit)
    pos_x, neg_x, intent_y, build = build_pairs(rows, args.neg_per_pos, args.seed)
    print(json.dumps({"build": build, "feature_dim": FEAT_DIM}), flush=True)
    if len(pos_x) == 0:
        raise RuntimeError("no training pairs")
    rng = np.random.RandomState(args.seed)
    idx = np.arange(len(pos_x))
    params = init_params(jax.random.PRNGKey(args.seed), args.hidden)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(args.lr, weight_decay=1e-4))
    opt_state = opt.init(params)

    @jax.jit
    def step(params, opt_state, batch):
        (loss, met), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, batch, args.margin)
        updates, opt_state = opt.update(grads, opt_state, params)
        return optax.apply_updates(params, updates), opt_state, loss, met

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    best = 1e30
    metrics = []

    def run_epochs(num_epochs: int, phase: str, start_epoch: int) -> int:
        nonlocal params, opt_state, best, idx
        for ep in range(num_epochs):
            rng.shuffle(idx)
            losses, last = [], {}
            for start in range(0, len(idx), args.batch_size):
                bi = idx[start:start + args.batch_size]
                params, opt_state, loss, met = step(
                    params,
                    opt_state,
                    (jnp.asarray(pos_x[bi]), jnp.asarray(neg_x[bi]), jnp.asarray(intent_y[bi])),
                )
                losses.append(float(loss))
                last = {k: float(v) for k, v in met.items()}
            avg = float(np.mean(losses))
            row = {"phase": phase, "epoch": start_epoch + ep + 1, "loss": avg, **last}
            metrics.append(row)
            print(json.dumps(row), flush=True)
            if avg < best and math.isfinite(avg):
                best = avg
                ckpt = jax.tree.map(np.asarray, params)
                ckpt["meta"] = {
                    "model": "phase58h_subplan_ranker",
                    "feature_dim": FEAT_DIM,
                    "intents": INTENTS,
                    "amount_rules": AMOUNT_RULES,
                    "build": build,
                }
                with open(out / "subplan_ranker_best.pkl", "wb") as f:
                    pickle.dump(ckpt, f)
        return start_epoch + num_epochs

    epoch_cursor = run_epochs(args.epochs, "base", 0)
    hard_metrics = []
    for r in range(args.hard_mine_rounds):
        mine_rows = rows[:args.hard_mine_limit] if args.hard_mine_limit else rows
        hp, hn, hi, hm = mine_hard_pairs(params, mine_rows, args.hard_neg_per_pos)
        hard_metrics.append(hm)
        print(json.dumps({"hard_mine_round": r + 1, **hm}), flush=True)
        if len(hp) == 0:
            continue
        pos_x = np.concatenate([pos_x, hp], axis=0)
        neg_x = np.concatenate([neg_x, hn], axis=0)
        intent_y = np.concatenate([intent_y, hi], axis=0)
        idx = np.arange(len(pos_x))
        epoch_cursor = run_epochs(args.hard_epochs, f"hard{r + 1}", epoch_cursor)
    offline = evaluate_offline(params, rows, min(300, len(rows)))
    with open(out / "subplan_ranker_metrics.json", "w") as f:
        json.dump({"build": build, "hard_mine": hard_metrics, "train": metrics, "offline": offline}, f, indent=2)
    print(json.dumps({"offline": offline, "checkpoint": str(out / "subplan_ranker_best.pkl")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
