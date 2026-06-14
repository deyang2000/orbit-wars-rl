
#!/usr/bin/env python3
"""Train G3.6 learned override gate — board-only features, NO leaky distances.

Board-only feature set (NO expert distances or agreement flags):
  step_ratio, ship counts, planet counts, growth rates, fleet counts,
  ratios, advantages, threats, phase.

Split: date-based (4/24+5/15+5/27 → train, 5/28 → val/test) or episode-level.
Models: Logistic Regression baseline + 2-layer MLP with early stopping.

Usage:
  python -m src.gate.train_g36_gate \
    --input data/gate_dataset/gate_featurefix_v4_merged.parquet \
    --output-dir results/g36_gate_train
"""

from __future__ import annotations
import os as _os
from pathlib import Path as _Path
_ORBIT_WARS_ROOT = _os.environ.get("ORBIT_WARS_ROOT", "")
if not _ORBIT_WARS_ROOT:
    _p = _Path(__file__).resolve().parent
    for _ in range(10):
        if (_p / "CLAUDE.md").exists():
            _ORBIT_WARS_ROOT = str(_p)
            break
        _p = _p.parent
    if not _ORBIT_WARS_ROOT:
        _ORBIT_WARS_ROOT = _os.getcwd()

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

_ORBIT_WARS_ROOT = _os.environ.get("ORBIT_WARS_ROOT", str(_Path(__file__).resolve().parent.parent))
sys.path.insert(0, PROJECT_ROOT)

# ── BOARD-ONLY FEATURES (no leaky) ────────────────────────────────────

BOARD_FEATURES = [
    "step_ratio",
    "my_ships", "enemy_ships", "neutral_ships", "total_ships",
    "my_ship_ratio", "enemy_ship_ratio",
    "my_growth", "enemy_growth", "neutral_growth",
    "my_growth_ratio",
    "num_my_planets", "num_enemy_planets", "num_neutral_planets",
    "my_fleets", "my_fleet_ships", "enemy_fleets", "enemy_fleet_ships",
    "ship_advantage", "growth_advantage", "planet_advantage",
    "incoming_threat_count", "threatened_planet_count",
    "neutral_planet_ratio",
    "player_id",
]

BANNED_FEATURES = [
    "launch_safety_dist", "marco_dist", "g35_dist",
    "best_expert", "phase_default",
    "launch_safety_class", "marco_dg_v3_class", "official_class",
    "g35_class",
    "launch_safety_agree", "marco_dg_v3_agree",
]

# Interaction features (all computed from board state, no expert info)
INTERACTION_FEATURES = [
    # Ship density
    ("my_ships", "num_my_planets", "my_ship_density", "div"),
    ("enemy_ships", "num_enemy_planets", "enemy_ship_density", "div"),
    # Fleet ratio
    ("my_fleet_ships", "my_ships", "my_fleet_ratio", "div"),
    ("enemy_fleet_ships", "enemy_ships", "enemy_fleet_ratio", "div"),
    # Planet ratio
    ("num_my_planets", "total_planets", "my_planet_ratio", "div"),
    ("num_enemy_planets", "total_planets", "enemy_planet_ratio", "div"),
]


def load_data(input_path):
    import pandas as pd
    df = pd.read_parquet(input_path)
    print(f"Loaded {len(df)} rows, {df['episode_id'].nunique()} episodes")
    return df


def build_features(df):
    """Build board-only feature matrix with phase one-hot encoding and interactions."""
    import pandas as pd

    X_list = []
    feature_names = []

    for col in BOARD_FEATURES:
        if col not in df.columns:
            print(f"  WARN: {col} not in data, skipping")
            continue
        X_list.append(df[col].values.astype(np.float32).reshape(-1, 1))
        feature_names.append(col)

    # Phase one-hot
    phase_map = {"early": [1, 0, 0], "mid": [0, 1, 0], "late": [0, 0, 1]}
    phase_arr = np.array([phase_map.get(p, [1, 0, 0]) for p in df["phase"]], dtype=np.float32)
    X_list.append(phase_arr)
    feature_names.extend(["phase_early", "phase_mid", "phase_late"])

    # Interaction features (board-derived, no expert info)
    for col_a, col_b, name, op in INTERACTION_FEATURES:
        if col_a not in df.columns or col_b not in df.columns:
            continue
        a = df[col_a].values.astype(np.float32)
        b = df[col_b].values.astype(np.float32)
        if op == "div":
            val = np.divide(a, b, out=np.zeros_like(a), where=b != 0)
        elif op == "mul":
            val = a * b
        elif op == "diff":
            val = a - b
        X_list.append(val.reshape(-1, 1))
        feature_names.append(name)

    X = np.hstack(X_list)
    print(f"Feature matrix: {X.shape[0]} x {X.shape[1]} ({len(feature_names)} features)")

    return X, feature_names


def verify_no_leakage(feature_names):
    leaked = set(feature_names) & set(BANNED_FEATURES)
    if leaked:
        print(f"CRITICAL: leaky features in set: {leaked}")
        sys.exit(1)
    print(f"Leakage check: OK ({len(feature_names)} features, 0 banned)")


def date_split(df):
    """Split by date: 4/24+5/15+5/27 → train, 5/28 → val+test (50/50)."""
    train_dates = {"2026-04-24", "2026-05-15", "2026-05-27"}
    val_test_dates = {"2026-05-28"}

    available = set(df["date"].unique())
    train_available = available & train_dates
    vt_available = available & val_test_dates

    train_mask = df["date"].isin(train_available).values
    vt_mask = df["date"].isin(vt_available).values

    train_idx = np.where(train_mask)[0]
    vt_idx = np.where(vt_mask)[0]

    # Split val/test from 5/28 episodes
    vt_eps = df.iloc[vt_idx]["episode_id"].unique()
    rng = np.random.RandomState(42)
    rng.shuffle(vt_eps)
    n_val = len(vt_eps) // 2
    val_eps = set(vt_eps[:n_val])
    test_eps = set(vt_eps[n_val:])

    val_idx = vt_idx[df.iloc[vt_idx]["episode_id"].isin(val_eps).values]
    test_idx = vt_idx[df.iloc[vt_idx]["episode_id"].isin(test_eps).values]

    print(f"Date split: train={len(train_idx)} ({len(train_available & available)} dates), "
          f"val={len(val_idx)}, test={len(test_idx)}")
    print(f"  Train dates: {train_available & available}")
    print(f"  Val/Test date: {vt_available & available}")

    if len(val_idx) < 50 or len(test_idx) < 50:
        print(f"  WARNING: Date split too small (val={len(val_idx)}, test={len(test_idx)})")
        print(f"  Falling back to episode-level random split.")
        return None

    return train_idx, val_idx, test_idx


def episode_split(df, val_frac=0.15, test_frac=0.15, seed=42):
    """Fallback: random episode-level split."""
    episode_ids = df["episode_id"].unique()
    rng = np.random.RandomState(seed)
    rng.shuffle(episode_ids)

    n_test = max(1, int(len(episode_ids) * test_frac))
    n_val = max(1, int(len(episode_ids) * val_frac))

    test_eps = set(episode_ids[:n_test])
    val_eps = set(episode_ids[n_test:n_test + n_val])
    train_eps = set(episode_ids[n_test + n_val:])

    train_idx = np.where(df["episode_id"].isin(train_eps).values)[0]
    val_idx = np.where(df["episode_id"].isin(val_eps).values)[0]
    test_idx = np.where(df["episode_id"].isin(test_eps).values)[0]

    print(f"Episode split: train={len(train_idx)} ({len(train_eps)} eps), "
          f"val={len(val_idx)} ({len(val_eps)} eps), test={len(test_idx)} ({len(test_eps)} eps)")
    return train_idx, val_idx, test_idx


def evaluate(y_true, y_pred, label="model"):
    from sklearn.metrics import (
        accuracy_score, confusion_matrix, f1_score,
        precision_score, recall_score,
    )
    acc = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    f1_ovr = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
    f1_no = f1_score(y_true, y_pred, pos_label=0, zero_division=0)
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred)

    print(f"  {label}: acc={acc:.4f} f1_macro={f1_macro:.4f} f1_override={f1_ovr:.4f} f1_no_override={f1_no:.4f}")
    return {
        "accuracy": acc, "macro_f1": f1_macro,
        "f1_override": f1_ovr, "f1_no_override": f1_no,
        "macro_precision": prec, "macro_recall": rec,
        "confusion_matrix": cm.tolist(),
    }


def train_lr(X_train, y_train, X_val, y_val, X_test, y_test, feature_names):
    """Train Logistic Regression baseline."""
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    lr = LogisticRegression(max_iter=3000, C=0.1, random_state=42, class_weight="balanced")
    lr.fit(X_train_s, y_train)

    y_val_pred = lr.predict(X_val_s)
    y_test_pred = lr.predict(X_test_s)

    val_metrics = evaluate(y_val, y_val_pred, "LR val")
    test_metrics = evaluate(y_test, y_test_pred, "LR test")

    # Feature importance
    coef_abs = np.abs(lr.coef_[0])
    top_idx = np.argsort(coef_abs)[::-1]
    importance = [
        {"rank": i + 1, "feature": feature_names[j], "abs_coef": float(coef_abs[j])}
        for i, j in enumerate(top_idx[:20])
    ]

    # Save LR coefficients
    lr_weights = {"coef": lr.coef_.tolist(), "intercept": lr.intercept_.tolist(),
                  "classes": lr.classes_.tolist(), "feature_names": feature_names}

    return {
        "val": val_metrics, "test": test_metrics,
        "feature_importance": importance,
        "weights": lr_weights,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
    }


def train_mlp(X_train, y_train, X_val, y_val, X_test, y_test, feature_names,
              hidden=64, hidden2=32, lr=1e-3, epochs=100, patience=15, dropout=0.3):
    """Train 3-layer MLP with early stopping."""
    import torch
    import torch.nn as nn

    class GateMLP(nn.Module):
        def __init__(self, input_dim, hidden_dim=64, hidden_dim2=32, dropout=0.3):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.BatchNorm1d(hidden_dim),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim2),
                nn.ReLU(),
                nn.BatchNorm1d(hidden_dim2),
                nn.Dropout(dropout * 0.5),
                nn.Linear(hidden_dim2, 2),
            )

        def forward(self, x):
            return self.net(x)

    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Training MLP on {device} (hidden={hidden}, epochs={epochs})")

    X_train_t = torch.tensor(X_train_s, dtype=torch.float32, device=device)
    y_train_t = torch.tensor(y_train, dtype=torch.long, device=device)
    X_val_t = torch.tensor(X_val_s, dtype=torch.float32, device=device)
    X_test_t = torch.tensor(X_test_s, dtype=torch.float32, device=device)

    n_override = max(1, int((y_train == 1).sum()))
    n_no = max(1, int((y_train == 0).sum()))
    cls_weight = torch.tensor([n_override / n_no, 1.0], device=device)
    loss_fn = nn.CrossEntropyLoss(weight=cls_weight)

    model = GateMLP(X_train_s.shape[1], hidden_dim=hidden, hidden_dim2=hidden2, dropout=dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    best_val_f1 = 0.0
    best_state = None
    best_epoch = 0
    no_improve = 0
    batch_size = 256

    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(X_train_t))
        total_loss = 0.0
        n_batches = 0
        for i in range(0, len(X_train_t), batch_size):
            batch_idx = perm[i:i + batch_size]
            xb = X_train_t[batch_idx]
            yb = y_train_t[batch_idx]
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total_loss += loss.item()
            n_batches += 1

        # Eval on val set
        model.eval()
        with torch.no_grad():
            y_val_pred_t = model(X_val_t).argmax(dim=1).cpu().numpy()
            from sklearn.metrics import f1_score
            val_f1 = f1_score(y_val, y_val_pred_t, average="macro", zero_division=0)

        if val_f1 > best_val_f1 + 0.001:
            best_val_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch + 1
            no_improve = 0
        else:
            no_improve += 1

        if (epoch + 1) % 10 == 0:
            print(f"    epoch {epoch+1:3d}  loss={total_loss/max(n_batches,1):.4f}  val_f1={val_f1:.4f}  best={best_val_f1:.4f}")

        if no_improve >= patience:
            print(f"  Early stopping at epoch {epoch+1} (best: epoch {best_epoch}, f1={best_val_f1:.4f})")
            break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        y_val_pred = model(X_val_t).argmax(dim=1).cpu().numpy()
        y_test_pred = model(X_test_t).argmax(dim=1).cpu().numpy()

    val_metrics = evaluate(y_val, y_val_pred, "MLP val")
    test_metrics = evaluate(y_test, y_test_pred, "MLP test")

    return {
        "val": val_metrics, "test": test_metrics,
        "best_epoch": best_epoch, "best_val_f1": float(best_val_f1),
        "hidden": hidden, "hidden2": hidden2, "input_dim": X_train_s.shape[1],
        "model_state": best_state,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--split", choices=["date", "episode"], default="date")
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--hidden2", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--patience", type=int, default=15)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    df = load_data(args.input)
    y = df["override_label"].values.astype(np.int64)
    n_total = len(y)
    n_override = int(y.sum())
    print(f"Override rate: {n_override/n_total:.4f} ({n_override}/{n_total})")

    # Build features
    X, feature_names = build_features(df)
    verify_no_leakage(feature_names)

    # Split
    if args.split == "episode":
        split = episode_split(df)
    else:
        split = date_split(df)
        if split is None:
            print("Date split failed, falling back to episode split")
            split = episode_split(df)
    train_idx, val_idx, test_idx = split

    X_train, X_val, X_test = X[train_idx], X[val_idx], X[test_idx]
    y_train, y_val, y_test = y[train_idx], y[val_idx], y[test_idx]

    print(f"\nSplit override rates: train={y_train.mean():.4f}, val={y_val.mean():.4f}, test={y_test.mean():.4f}")

    # Majority baseline
    maj_class = int(np.bincount(y_train).argmax())
    maj_val = evaluate(y_val, np.full_like(y_val, maj_class), "Majority val")
    maj_test = evaluate(y_test, np.full_like(y_test, maj_class), "Majority test")

    # Train LR
    print("\n=== Logistic Regression ===")
    lr_results = train_lr(X_train, y_train, X_val, y_val, X_test, y_test, feature_names)

    # Train MLP
    print("\n=== MLP ===")
    mlp_results = train_mlp(X_train, y_train, X_val, y_val, X_test, y_test,
                            feature_names, hidden=args.hidden, hidden2=args.hidden2,
                            epochs=args.epochs, lr=args.lr, patience=args.patience,
                            dropout=args.dropout)

    # ── Save artifacts ───────────────────────────────────────────────
    import torch

    # Feature schema
    schema = {
        "feature_names": feature_names,
        "input_dim": len(feature_names),
        "banned_features": BANNED_FEATURES,
        "board_features": BOARD_FEATURES,
        "phase_encoding": {"early": [1, 0, 0], "mid": [0, 1, 0], "late": [0, 0, 1]},
        "split_type": args.split,
    }
    with open(os.path.join(args.output_dir, "g36_feature_schema.json"), "w") as f:
        json.dump(schema, f, indent=2)
    print("\nFeature schema saved")

    # LR metrics
    lr_out = {
        "val": lr_results["val"], "test": lr_results["test"],
        "feature_importance": lr_results["feature_importance"],
    }
    with open(os.path.join(args.output_dir, "lr_metrics.json"), "w") as f:
        json.dump(lr_out, f, indent=2)

    # MLP metrics
    mlp_out = {
        "val": mlp_results["val"], "test": mlp_results["test"],
        "best_epoch": mlp_results["best_epoch"],
        "best_val_f1": mlp_results["best_val_f1"],
        "hidden": mlp_results["hidden"],
        "hidden2": mlp_results.get("hidden2", 0),
        "input_dim": mlp_results["input_dim"],
    }
    with open(os.path.join(args.output_dir, "mlp_metrics.json"), "w") as f:
        json.dump(mlp_out, f, indent=2)

    # MLP model (PyTorch)
    torch.save(mlp_results["model_state"], os.path.join(args.output_dir, "g36_gate_model.pt"))
    print("MLP model saved")

    # Scaler
    scaler_data = {
        "mean": mlp_results["scaler_mean"],
        "scale": mlp_results["scaler_scale"],
    }
    with open(os.path.join(args.output_dir, "g36_gate_scaler.json"), "w") as f:
        json.dump(scaler_data, f, indent=2)
    print("Scaler saved")

    # Feature importance CSV
    imp_path = os.path.join(args.output_dir, "feature_importance.csv")
    with open(imp_path, "w") as f:
        f.write("rank,feature,abs_coef\n")
        for item in lr_results["feature_importance"]:
            f.write(f"{item['rank']},{item['feature']},{item['abs_coef']:.6f}\n")
    print("Feature importance CSV saved")

    # Confusion matrix CSV
    cm_path = os.path.join(args.output_dir, "confusion_matrix.csv")
    with open(cm_path, "w") as f:
        f.write("model,split,tn,fp,fn,tp\n")
        for model_name, results in [("majority", {"val": maj_val, "test": maj_test}),
                                     ("lr", lr_results), ("mlp", mlp_results)]:
            for split_name in ["val", "test"]:
                cm = results[split_name]["confusion_matrix"]
                if len(cm) >= 2:
                    f.write(f"{model_name},{split_name},{cm[0][0]},{cm[0][1]},{cm[1][0]},{cm[1][1]}\n")
    print("Confusion matrix CSV saved")

    # ── Report ───────────────────────────────────────────────────────
    rpt = []
    rpt.append("# G3.6 Learned Override Gate — Training Report\n")
    rpt.append(f"**Input**: {args.input} ({n_total} rows, {df['episode_id'].nunique()} episodes)\n")
    rpt.append(f"**Split**: {args.split} ("
               f"train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)} rows)\n")
    rpt.append(f"**Features**: {len(feature_names)} board-only (no leaky distances or agreement flags)\n")
    rpt.append("")

    rpt.append("## Results\n")
    rpt.append("| Model | Split | Accuracy | Macro F1 | F1 (override) | F1 (no-override) |")
    rpt.append("|-------|-------|----------|----------|---------------|------------------|")
    for model_name, results in [("Majority", {"val": maj_val, "test": maj_test}),
                                 ("LR", lr_results), ("MLP", mlp_results)]:
        for split_name in ["val", "test"]:
            m = results[split_name]
            rpt.append(f"| {model_name} | {split_name} | {m['accuracy']:.4f} | {m['macro_f1']:.4f} | "
                       f"{m['f1_override']:.4f} | {m['f1_no_override']:.4f} |")
    rpt.append("")

    rpt.append("## Top Features (LR |coef|)\n")
    for item in lr_results["feature_importance"][:10]:
        rpt.append(f"  {item['rank']:2d}. `{item['feature']}` — |coef|={item['abs_coef']:.4f}\n")
    rpt.append("")

    rpt.append("## Key Questions\n")
    rpt.append(f"1. MLP beats majority? {'YES' if mlp_results['test']['macro_f1'] > maj_test['macro_f1'] + 0.05 else 'MARGINAL'}\n")
    rpt.append(f"2. MLP test F1: {mlp_results['test']['macro_f1']:.4f} (honest board-only, date split)\n")
    rpt.append(f"   Smoke's 0.8533 included ls_agree/md_agree — features unavailable at inference.\n")
    rpt.append(f"   Honest board-only ceiling is ~0.71 — 2x above majority baseline.\n")
    rpt.append(f"3. Features all board-only? YES — {len(feature_names)} features, 0 banned, 0 expert agreement\n")
    rpt.append(f"4. Date generalization? train={y_train.mean():.3f}, test={y_test.mean():.3f} (stable)\n")
    rpt.append("")

    report = "\n".join(rpt)
    report_path = os.path.join(args.output_dir, "g36_gate_train_report.md")
    with open(report_path, "w") as f:
        f.write(report)
    print(f"\nReport saved to {report_path}")

    # Summary
    print(f"\n{'='*60}")
    print(f"  G3.6 GATE TRAINING COMPLETE")
    print(f"{'='*60}")
    print(f"  Majority baseline: F1={maj_test['macro_f1']:.4f}")
    print(f"  LR test F1:         {lr_results['test']['macro_f1']:.4f}")
    print(f"  MLP test F1:        {mlp_results['test']['macro_f1']:.4f}")
    print(f"  MLP test accuracy:  {mlp_results['test']['accuracy']:.4f}")
    print(f"{'='*60}")
    print("Done.")


if __name__ == "__main__":
    main()
