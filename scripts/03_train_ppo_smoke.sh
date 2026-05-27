#!/bin/bash
#
# 03_train_ppo_smoke.sh
# Minimal PPO training smoke test:
#   1. Train for a small number of updates (default 50)
#   2. Save checkpoint
#   3. Verify checkpoint loads correctly
#

set -euo pipefail

PROJECT_ROOT="/mnt/afs/orbit_wars"
PYTHON="/mnt/afs/conda_envs/cci_env/bin/python"
SRC_DIR="${PROJECT_ROOT}/src"
CONFIG="${PROJECT_ROOT}/src/rl/configs/default.yaml"
CHECKPOINT_DIR="${PROJECT_ROOT}/checkpoints"
LOG_DIR="${PROJECT_ROOT}/logs"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

LOG_FILE="${LOG_DIR}/train_ppo_${TIMESTAMP}.log"

echo "=== Orbit Wars PPO Training Smoke Test ==="
echo "Timestamp: $(date)"
echo "Project:   ${PROJECT_ROOT}"
echo "Python:    ${PYTHON}"
echo "Config:    ${CONFIG}"
echo "Log:       ${LOG_FILE}"
echo ""

# ---- check prerequisites ----
if [ ! -f "${PYTHON}" ]; then
    echo "FATAL: Python not found at ${PYTHON}" >&2
    exit 1
fi

for pkg in torch kaggle_environments numpy; do
    if ! "${PYTHON}" -c "import ${pkg}" 2>/dev/null; then
        echo "FATAL: Python package '${pkg}' is not installed." >&2
        exit 1
    fi
done

if [ ! -f "${CONFIG}" ]; then
    echo "FATAL: Config not found at ${CONFIG}" >&2
    exit 1
fi

mkdir -p "${CHECKPOINT_DIR}"
mkdir -p "${LOG_DIR}"

# ---- verify src/rl imports ----
echo "[0] Verifying src/rl module imports ..."
set +e
"${PYTHON}" -c "
import sys
sys.path.insert(0, '${PROJECT_ROOT}')
sys.path.insert(0, '${SRC_DIR}')
from rl.config import TrainConfig, load_train_config
from rl.policy import PlanetPolicy
from rl.ppo import sample_actions, ppo_update
from rl.features import encode_turn
print('All imports OK')
" 2>&1
IMPORT_EXIT=$?
set -e
if [ ${IMPORT_EXIT} -ne 0 ]; then
    echo "FATAL: RL module import failed." >&2
    exit 1
fi
echo "All imports OK"
echo ""

# ---- train ----
echo "[1] Training PPO (smoke scale: 50 updates) ..."
echo ""

set +e
"${PYTHON}" -c "
import sys, time
sys.path.insert(0, '${PROJECT_ROOT}')
sys.path.insert(0, '${SRC_DIR}')

from rl.train import train

t0 = time.time()
ckpt_path = train('${CONFIG}', log_file='${LOG_FILE}')
elapsed = time.time() - t0
print(f'')
print(f'Training finished in {elapsed:.1f}s')
print(f'Final checkpoint: {ckpt_path}')
" 2>&1 | tee -a "${LOG_FILE}"

TRAIN_EXIT=${PIPESTATUS[0]}
set -e

if [ ${TRAIN_EXIT} -ne 0 ]; then
    echo ""
    echo "FATAL: Training failed (exit code ${TRAIN_EXIT})." >&2
    echo "  See full log: ${LOG_FILE}" >&2
    echo "--- last 40 lines ---" >&2
    tail -40 "${LOG_FILE}" >&2
    exit 1
fi

echo ""

# ---- verify checkpoint ----
echo "[2] Verifying checkpoint load ..."

CKPT_FILE="${CHECKPOINT_DIR}/orbit_wars_ppo/ckpt_last.pt"
if [ ! -f "${CKPT_FILE}" ]; then
    echo "FATAL: Checkpoint not found at ${CKPT_FILE}" >&2
    exit 1
fi
echo "Checkpoint found: ${CKPT_FILE}"
echo "File size: $(du -h "${CKPT_FILE}" | cut -f1)"

set +e
"${PYTHON}" -c "
import sys
sys.path.insert(0, '${PROJECT_ROOT}')
sys.path.insert(0, '${SRC_DIR}')

import torch
from rl.config import TrainConfig, load_train_config
from rl.policy import PlanetPolicy
from rl.features import candidate_feature_dim, global_feature_dim, self_feature_dim

cfg = load_train_config('${CONFIG}')
device = torch.device('cpu')
policy = PlanetPolicy(
    self_dim=self_feature_dim(),
    candidate_dim=candidate_feature_dim(),
    global_dim=global_feature_dim(),
    candidate_count=cfg.env.candidate_count,
    hidden_size=cfg.model.hidden_size,
)
ckpt = torch.load('${CKPT_FILE}', map_location=device, weights_only=False)
policy.load_state_dict(ckpt['policy'])
policy.eval()

# Test forward pass with dummy input
import numpy as np
sf = torch.from_numpy(np.zeros((1, self_feature_dim()), dtype=np.float32))
cf = torch.from_numpy(np.zeros((1, cfg.env.candidate_count, candidate_feature_dim()), dtype=np.float32))
gf = torch.from_numpy(np.zeros((1, global_feature_dim()), dtype=np.float32))
mask = torch.ones((1, cfg.env.candidate_count), dtype=torch.bool)
mask[0, 0] = True
with torch.inference_mode():
    logits, value = policy(sf, cf, gf, mask)
print(f'Checkpoint load OK (update={ckpt.get(\"update\", \"?\")})')
print(f'Test forward pass: logits shape={list(logits.shape)}, value shape={list(value.shape)}')
" 2>&1

LOAD_EXIT=$?
set -e

if [ ${LOAD_EXIT} -ne 0 ]; then
    echo "FATAL: Checkpoint verification failed." >&2
    exit 1
fi

echo ""
echo "=== PPO Training Smoke Test PASSED ==="
echo "Log:        ${LOG_FILE}"
echo "Checkpoint: ${CKPT_FILE}"
echo ""
echo "Next: run evaluation with"
echo "  bash ${PROJECT_ROOT}/scripts/04_eval_rl_agent.sh"
