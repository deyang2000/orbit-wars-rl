#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

GAMES="${GAMES:-512}"
SEED_BASE="${SEED_BASE:-1640000}"
OPPONENT="${OPPONENT:-robust}"
OUT="${OUT:-results/champion_external_verified}"
CKPT="${CKPT:-checkpoints/champion_external_verified/checkpoint_final.pkl}"

python -u scripts/champion_external_qualification.py \
  --champion-module agents.champion_jax_external_agent \
  --opponent "$OPPONENT" \
  --games "$GAMES" \
  --seed-base "$SEED_BASE" \
  --champion-ckpt "$CKPT" \
  --output-dir "$OUT"
