#!/bin/bash
#
# 18_train_single_gpu_sprint_models.sh
# Train BC models on merged expert traces (single-GPU sprint).
#
set -euo pipefail

PROJECT_ROOT="/mnt/afs/orbit_wars"
PYTHON="/mnt/afs/conda_envs/cci_env/bin/python"
RUN_DIR="${1:-/mnt/afs/orbit_wars/runs/single_gpu_sprint_latest}"

MERGE_DIR="${RUN_DIR}/data/merged_top_experts"
JOBS_DIR="${RUN_DIR}/jobs"

EPOCHS="${SPRINT_BC_EPOCHS:-20}"
BATCH_SIZE="${SPRINT_BC_BATCH:-64}"
HIDDEN="${SPRINT_BC_HIDDEN:-128}"
LR="${SPRINT_BC_LR:-0.001}"

echo "=== Single-GPU Sprint — Phase 3: Train Models ==="
echo "Epochs: ${EPOCHS}  Batch: ${BATCH_SIZE}  Hidden: ${HIDDEN}  LR: ${LR}"
echo ""

mkdir -p "${JOBS_DIR}"

# Check PyTorch
if ! "${PYTHON}" -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
    echo "FATAL: torch+CUDA not available in ${PYTHON}"
    exit 1
fi

DEVICE="cuda"
echo "Device: ${DEVICE} ($("${PYTHON}" -c "import torch; print(torch.cuda.get_device_name(0))" 2>/dev/null))"

train_bc_job() {
    local JOB_NAME="$1"
    local TRANSITIONS_FILE="$2"
    local OUTPUT_DIR="$3"

    echo ""
    echo "=== Training: ${JOB_NAME} ==="
    echo "  Data:   ${TRANSITIONS_FILE}"
    echo "  Output: ${OUTPUT_DIR}"

    mkdir -p "${OUTPUT_DIR}"

    # Write config
    cat > "${OUTPUT_DIR}/config.yaml" << CFGEOF
job_name: ${JOB_NAME}
transitions_file: ${TRANSITIONS_FILE}
output_dir: ${OUTPUT_DIR}
epochs: ${EPOCHS}
batch_size: ${BATCH_SIZE}
hidden_size: ${HIDDEN}
lr: ${LR}
device: cuda
timestamp: $(date -Iseconds)
CFGEOF

    # Write initial status
    cat > "${OUTPUT_DIR}/status.json" << STATEOF
{"status": "running", "start_time": "$(date -Iseconds)", "checkpoint_path": "", "error_message": ""}
STATEOF

    set +e
    "${PYTHON}" -u -m src.imitation.train_bc \
        --transitions "${TRANSITIONS_FILE}" \
        --output_dir "${OUTPUT_DIR}" \
        --epochs "${EPOCHS}" \
        --batch_size "${BATCH_SIZE}" \
        --lr "${LR}" \
        --hidden_size "${HIDDEN}" \
        --device "${DEVICE}" \
        > "${OUTPUT_DIR}/train.log" 2>&1
    EXIT_CODE=$?
    set -e

    if [ ${EXIT_CODE} -eq 0 ]; then
        # Write success status
        BEST_ACC=$(grep "Best val_acc" "${OUTPUT_DIR}/train.log" 2>/dev/null | tail -1 | awk '{print $NF}' || echo "0")
        CKPT_PATH=$(grep "Checkpoint:" "${OUTPUT_DIR}/train.log" 2>/dev/null | tail -1 | awk '{print $NF}' || echo "")
        cat > "${OUTPUT_DIR}/status.json" << STATEOF
{"status": "success", "start_time": "$(date -Iseconds)", "end_time": "$(date -Iseconds)", "checkpoint_path": "${CKPT_PATH}", "best_val_acc": ${BEST_ACC:-0}, "error_message": ""}
STATEOF
        echo "  SUCCESS  best_val_acc=${BEST_ACC:-0}  ckpt=${CKPT_PATH}"
    else
        ERR_TAIL=$(tail -5 "${OUTPUT_DIR}/train.log" 2>/dev/null | tr '\n' ' ' | sed 's/"/\\"/g')
        cat > "${OUTPUT_DIR}/status.json" << STATEOF
{"status": "failed", "start_time": "$(date -Iseconds)", "end_time": "$(date -Iseconds)", "checkpoint_path": "", "error_message": "${ERR_TAIL}"}
STATEOF
        echo "  FAILED (exit ${EXIT_CODE})"
        tail -10 "${OUTPUT_DIR}/train.log"
    fi
}

# ---- A: bc_robust_only ----
ROBUST_WINNER="${MERGE_DIR}/robust_winner_transitions.jsonl"
if [ -f "${ROBUST_WINNER}" ]; then
    train_bc_job "bc_robust" "${ROBUST_WINNER}" "${JOBS_DIR}/bc_robust"
else
    echo "SKIP bc_robust: no robust_winner_transitions.jsonl"
    cat > "${JOBS_DIR}/bc_robust/status.json" <<< '{"status": "skipped", "error_message": "no winner transitions file"}'
fi

# ---- B: bc_heuristic_only ----
HEUR_WINNER="${MERGE_DIR}/heuristic_winner_transitions.jsonl"
if [ -f "${HEUR_WINNER}" ]; then
    train_bc_job "bc_heuristic" "${HEUR_WINNER}" "${JOBS_DIR}/bc_heuristic"
else
    echo "SKIP bc_heuristic: no heuristic_winner_transitions.jsonl"
    cat > "${JOBS_DIR}/bc_heuristic/status.json" <<< '{"status": "skipped", "error_message": "no winner transitions file"}'
fi

# ---- C: bc_top2_mixed (robust + heuristic) ----
TOP2_FILE="${MERGE_DIR}/top2_mixed_transitions.jsonl"
"${PYTHON}" -u - <<PYEOF
import json
from pathlib import Path
merge = Path("${MERGE_DIR}")
out = merge / "top2_mixed_transitions.jsonl"
count = 0
for agent in ["robust", "heuristic"]:
    f = merge / f"{agent}_transitions.jsonl"
    if f.exists():
        with open(f) as fin, open(out, "a") as fout:
            for line in fin:
                fout.write(line)
                count += 1
print(f"top2_mixed: {count} transitions")
PYEOF
if [ -f "${TOP2_FILE}" ] && [ -s "${TOP2_FILE}" ]; then
    train_bc_job "bc_top2" "${TOP2_FILE}" "${JOBS_DIR}/bc_top2"
else
    echo "SKIP bc_top2: no merged transitions"
    mkdir -p "${JOBS_DIR}/bc_top2"
    cat > "${JOBS_DIR}/bc_top2/status.json" <<< '{"status": "skipped", "error_message": "no merged transitions"}'
fi

# ---- D: bc_top3_mixed_safe (robust + heuristic + ow_proto) ----
TOP3_FILE="${MERGE_DIR}/top3_mixed_transitions.jsonl"
"${PYTHON}" -u - <<PYEOF
import json
from pathlib import Path
merge = Path("${MERGE_DIR}")
out = merge / "top3_mixed_transitions.jsonl"
count = 0
for agent in ["robust", "heuristic", "ow_proto"]:
    f = merge / f"{agent}_transitions.jsonl"
    if f.exists():
        with open(f) as fin, open(out, "a") as fout:
            for line in fin:
                fout.write(line)
                count += 1
print(f"top3_mixed: {count} transitions")
PYEOF
if [ -f "${TOP3_FILE}" ] && [ -s "${TOP3_FILE}" ]; then
    train_bc_job "bc_top3" "${TOP3_FILE}" "${JOBS_DIR}/bc_top3"
else
    echo "SKIP bc_top3: no merged transitions"
    mkdir -p "${JOBS_DIR}/bc_top3"
    cat > "${JOBS_DIR}/bc_top3/status.json" <<< '{"status": "skipped", "error_message": "no merged transitions"}'
fi

# ---- E: selector_v0 (deterministic) ----
echo ""
echo "=== Creating selector_v0 ==="
SELECTOR_DIR="${JOBS_DIR}/selector"
mkdir -p "${SELECTOR_DIR}"
cat > "${SELECTOR_DIR}/config.yaml" << CFGEOF
job_name: selector_v0
type: deterministic_selector
strategy:
  early_game: heuristic
  mid_game: robust
  late_game: robust
  ow_proto_condition: non_empty_legal_and_offensive_opportunity
timestamp: $(date -Iseconds)
CFGEOF
cat > "${SELECTOR_DIR}/status.json" <<< '{"status": "success", "checkpoint_path": "", "error_message": ""}'
echo "  selector_v0: deterministic (no training needed)"

echo ""
echo "=== Phase 3 complete ==="
echo "Jobs dir: ${JOBS_DIR}"
ls -d "${JOBS_DIR}"/*/ 2>/dev/null
