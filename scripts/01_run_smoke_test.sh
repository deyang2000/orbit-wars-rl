#!/bin/bash
#
# 01_run_smoke_test.sh
# Smoke test: verify that kaggle_environments can run a minimal match
# with the built-in random agent. Fails fast if the Python environment
# or game engine is broken.
#

set -euo pipefail

PROJECT_ROOT="/mnt/afs/orbit_wars"
PYTHON="/mnt/afs/conda_envs/cci_env/bin/python"
LOG_DIR="${PROJECT_ROOT}/logs"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="${LOG_DIR}/smoke_test_${TIMESTAMP}.log"

echo "=== Orbit Wars Smoke Test ==="
echo "Timestamp: $(date)"
echo "Project:   ${PROJECT_ROOT}"
echo "Python:    ${PYTHON}"
echo "Log:       ${LOG_FILE}"
echo ""

# ---- check prerequisites ----
if [ ! -f "${PYTHON}" ]; then
    echo "FATAL: Python not found at ${PYTHON}" >&2
    echo "  Check that /mnt/afs/conda_envs/cci_env exists." >&2
    exit 1
fi

if ! "${PYTHON}" -c "import kaggle_environments" 2>/dev/null; then
    echo "FATAL: kaggle_environments is not installed in ${PYTHON}" >&2
    echo "  Run: ${PYTHON} -m pip install 'kaggle-environments>=1.28.0'" >&2
    exit 1
fi

kaggle_env_version=$("${PYTHON}" -c "import kaggle_environments; print(kaggle_environments.__version__)" 2>/dev/null)
echo "kaggle_environments version: ${kaggle_env_version}"

mkdir -p "${LOG_DIR}"

# ---- run smoke test: random vs random ----
echo ""
echo "[1/1] Running random vs random (1 episode) ..."

set +e
"${PYTHON}" -c "
import json, sys, time
from kaggle_environments import make

try:
    env = make('orbit_wars', configuration={'seed': 42, 'episodeSteps': 500}, debug=True)
    t0 = time.time()
    env.run(['random', 'random'])
    elapsed = time.time() - t0

    final = env.steps[-1]
    rewards = [(i, s.reward, s.status) for i, s in enumerate(final)]
    result = {
        'elapsed_sec': round(elapsed, 2),
        'total_steps': len(env.steps) - 1,
        'rewards': rewards,
    }
    print(json.dumps(result, indent=2))
    print('SUCCESS: smoke test passed', file=sys.stderr)
except Exception as e:
    print(f'FATAL: smoke test failed: {e}', file=sys.stderr)
    import traceback
    traceback.print_exc()
    sys.exit(1)
" > "${LOG_FILE}" 2>&1

EXIT_CODE=$?
set -e

if [ ${EXIT_CODE} -ne 0 ]; then
    echo ""
    echo "FATAL: Smoke test failed (exit code ${EXIT_CODE})." >&2
    echo "  See full log: ${LOG_FILE}" >&2
    echo "--- last 30 lines of log ---" >&2
    tail -30 "${LOG_FILE}" >&2
    exit 1
fi

echo ""
echo "=== Smoke test PASSED ==="
echo "Log: ${LOG_FILE}"
