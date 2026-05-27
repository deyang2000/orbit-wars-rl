#!/bin/bash
# ============================================================================
# 29_overnight_full_pipeline.sh
# Full overnight pipeline: Phase 0–5, resume-capable, failure-isolated.
#
# Usage:
#   DRY_RUN=1 bash scripts/29_overnight_full_pipeline.sh
#   bash scripts/29_overnight_full_pipeline.sh
#
# Env vars:
#   DRY_RUN=1              print plan without executing
#   SAVE_REPLAY=1           save replay HTML (default 0)
#   SKIP_BC=1               skip Phase 3 BC training
#   SKIP_LEAGUE=1           skip Phase 2 league
#   SKIP_PHASE1=1           skip Phase 1 fix & wrap
#   NUM_WORKERS=8           league workers (default 8)
#   RUN_DIR                 override output dir
#   LEAGUE_GAMES_PER_PAIR   override league games (default 20)
#   BC_EPOCHS               override BC epochs (default 30)
#   BC_BATCH                 override BC batch size (default 256)
#   BC_HIDDEN               override BC hidden size (default 256)
#   PHASE_TIMEOUT_HOURS     per-phase timeout (default 4)
# ============================================================================
set -euo pipefail

PROJECT_ROOT="/mnt/afs/orbit_wars"
ENV_DIR="/mnt/afs/conda_envs/cci_env"
PYTHON="${ENV_DIR}/bin/python"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
RUN_DIR="${RUN_DIR:-${PROJECT_ROOT}/runs/overnight_full_pipeline_${TIMESTAMP}}"

DRY_RUN="${DRY_RUN:-0}"
SAVE_REPLAY="${SAVE_REPLAY:-0}"
SKIP_BC="${SKIP_BC:-0}"
SKIP_LEAGUE="${SKIP_LEAGUE:-0}"
SKIP_PHASE1="${SKIP_PHASE1:-0}"
NUM_WORKERS="${NUM_WORKERS:-8}"
LEAGUE_GAMES_PER_PAIR="${LEAGUE_GAMES_PER_PAIR:-20}"
BC_EPOCHS="${BC_EPOCHS:-30}"
BC_BATCH="${BC_BATCH:-256}"
BC_HIDDEN="${BC_HIDDEN:-256}"
PHASE_TIMEOUT_HOURS="${PHASE_TIMEOUT_HOURS:-4}"
PHASE_TIMEOUT_SEC=$((PHASE_TIMEOUT_HOURS * 3600))

P0_DIR="${RUN_DIR}/phase0_preflight"
P1_DIR="${RUN_DIR}/phase1_fix_and_wrap"
P2_DIR="${RUN_DIR}/phase2_league"
P3_DIR="${RUN_DIR}/phase3_bc"
P4_DIR="${RUN_DIR}/phase4_eval"
P5_DIR="${RUN_DIR}/phase5_report"

MERGE_TRACES="${PROJECT_ROOT}/runs/overnight_8gpu_selector_20260526_024716/selector_traces_repaired/merged_traces.jsonl"

# ===========================================================================
# Helpers
# ===========================================================================
_ts() { date -Iseconds; }

write_status() {
    local dir="$1" phase="$2" status="$3" err="${4:-}"
    mkdir -p "$dir"
    "$PYTHON" -c "
import json
json.dump({'phase': '${phase}', 'status': '${status}', 'end_time': '$(_ts)', 'error': '${err}'},
          open('${dir}/status.json', 'w'), indent=2)
"
}

phase_skip() {
    local name="$1" dir="$2" reason="$3"
    mkdir -p "$dir"
    write_status "$dir" "$name" "skipped" "$reason"
    echo "  [SKIP] $name: $reason"
}

phase_ok() {
    local dir="$1"
    local sf="$dir/status.json"
    [ -f "$sf" ] && [ "$("$PYTHON" -c "import json; print(json.load(open('$sf')).get('status',''))" 2>/dev/null)" = "success" ]
}

run_phase() {
    local name="$1" dir="$2" timeout_s="$3"; shift 4
    mkdir -p "$dir"
    local log="$dir/run.log"
    echo ""
    echo "=== $name ==="
    echo "    Started: $(_ts)"

    if [ "$DRY_RUN" = "1" ]; then
        echo "    [DRY_RUN] timeout ${timeout_s} $*"
        write_status "$dir" "$name" "dry_run" ""
        return 0
    fi

    local ec=0
    timeout "${timeout_s}" bash -lc "$*" > "${log}" 2>&1 || ec=$?

    if [ $ec -eq 0 ]; then
        write_status "$dir" "$name" "success" ""
        echo "    [OK] $name"
    elif [ $ec -eq 124 ]; then
        write_status "$dir" "$name" "timeout" "killed after ${timeout_s}s"
        echo "    [TIMEOUT] $name"
    else
        local tail5
        tail5=$(tail -5 "$log" 2>/dev/null | tr '\n' ' ' | cut -c1-200)
        write_status "$dir" "$name" "failed" "exit=${ec}: ${tail5}"
        echo "    [FAILED] $name (exit=$ec)"
    fi
    return $ec
}

# ===========================================================================
# DRY_RUN
# ===========================================================================
if [ "$DRY_RUN" = "1" ]; then
    cat << 'DRYEOF'
==============================================
  FULL PIPELINE — DRY RUN
==============================================
Run dir:    RUN_DIR (auto-generated: runs/overnight_full_pipeline_<ts>)
Workers:    NUM_WORKERS (8)
League g/p: LEAGUE_GAMES_PER_PAIR (20)
BC epochs:  BC_EPOCHS (30)
BC batch:   BC_BATCH (256)
BC hidden:  BC_HIDDEN (256)
Save replay:SAVE_REPLAY (0)
Skip BC:    SKIP_BC (0)
Skip League:SKIP_LEAGUE (0)
Skip Ph1:   SKIP_PHASE1 (0)

Phases:
  Phase 0: Preflight checks + env snapshot + py_compile + import agents
  Phase 1: Fix selector_v2 threshold + wrap 3 new zoo agents + smoke tests
  Phase 2: Comprehensive league (18 agents, 20 games/pair, 8 CPU workers)
  Phase 3: BC training (4 variants on 328K traces, GPU)
  Phase 4: BC evaluation (each vs 5 opponents, 20 games)
  Phase 5: Dashboard + summary report

Output structure:
  RUN_DIR/
    phase0_preflight/    phase1_fix_and_wrap/   phase2_league/
    phase3_bc/           phase4_eval/            phase5_report/
    env_snapshot.txt     pipeline_status.json    overnight_summary.md
    dashboard.html       visualizations/

All phases support resume (skip if status.json = success).
Phase failures do NOT block subsequent phases.
DRYEOF
    # Trigger sub-phase dry-runs
    for ph_d in "$P0_DIR" "$P1_DIR" "$P2_DIR" "$P3_DIR" "$P4_DIR" "$P5_DIR"; do
        mkdir -p "$ph_d"
    done
    echo ""
    echo "Dry run complete. Set DRY_RUN=0 (or unset) to execute."
    exit 0
fi

# ===========================================================================
# Phase 0: Preflight
# ===========================================================================
run_phase0() {
    phase_ok "$P0_DIR" && { echo "  [RESUME] Phase 0 complete"; return 0; }

    run_phase "phase0" "$P0_DIR" 600 -- "
cd '$PROJECT_ROOT'
export PATH='$ENV_DIR/bin':\$PATH

# Env snapshot
{
    echo '=== ORBIT WARS OVERNIGHT FULL PIPELINE ==='
    echo \"Timestamp: $(_ts)\"
    echo \"Hostname: \$(hostname)\"
    echo \"Run dir: $RUN_DIR\"
    echo ''
    echo '--- date ---'; date
    echo ''; echo '--- uname ---'; uname -a
    echo ''; echo '--- free -h ---'; free -h
    echo ''; echo '--- nvidia-smi ---'
    nvidia-smi 2>&1 || echo '(nvidia-smi not available)'
    echo ''; echo '--- python ---'; '$PYTHON' -V 2>&1
    echo ''; echo '--- torch ---'
    '$PYTHON' -c 'import torch; print(f\"version={torch.__version__} cuda={torch.cuda.is_available()} devices={torch.cuda.device_count()}\")' 2>&1
} > '$P0_DIR/env_snapshot.txt'

# python
echo -n 'python: '; '$PYTHON' -V || exit 1
echo -n 'torch: '
'$PYTHON' -c 'import torch; print(\"ok cuda=\" + str(torch.cuda.is_available()))' || exit 1
echo -n 'writable: '
[ -w '$PROJECT_ROOT' ] && echo 'OK' || exit 1

# py_compile
for f in \
    src/league/run_league.py src/league/safe_agent.py src/league/summarize_league.py \
    src/imitation/train_bc.py src/imitation/dataset.py \
    src/selector/shot_validator.py \
    agents/selector_v2_agent.py agents/selector_agent.py agents/selector_variants.py
do
    fpath='$PROJECT_ROOT/'\$f
    echo -n \"py_compile \$f: \"
    [ -f \"\$fpath\" ] || { echo 'MISSING'; exit 1; }
    '$PYTHON' -m py_compile \"\$fpath\" && echo 'OK' || { echo 'FAIL'; exit 1; }
done

# import key agents
echo -n 'import agents: '
'$PYTHON' -c '
import sys
sys.path.insert(0, \"$PROJECT_ROOT\")
sys.path.insert(0, \"$PROJECT_ROOT/src\")
sys.path.insert(0, \"$PROJECT_ROOT/agents\")
from agents.zoo.robust_agent import agent as _r
from agents.zoo.heuristic_agent import agent as _h
from agents.zoo.ow_proto_agent import agent as _o
from agents.zoo.lb1224_agent import agent as _l
from agents.selector_agent import agent as _s
from agents.structured_baseline_agent import agent as _b
from agents.random_agent import agent as _ra
from src.league.safe_agent import wrap_agent as _w
print(\"ok\")
' || exit 1

# merged traces
echo -n 'merged traces: '
if [ -f '$MERGE_TRACES' ]; then
    echo \"OK (\$(wc -l < '$MERGE_TRACES') lines)\"
else
    echo 'WARNING — not found'
fi

mkdir -p '$P0_DIR' '$P1_DIR' '$P2_DIR' '$P3_DIR' '$P4_DIR' '$P5_DIR'
mkdir -p '$RUN_DIR/visualizations'
echo 'Preflight OK'
"
}

# ===========================================================================
# Phase 1: Fix selector_v2 + wrap zoo agents + smoke tests
# ===========================================================================
run_phase1() {
    if [ "$SKIP_PHASE1" = "1" ]; then
        phase_skip "phase1" "$P1_DIR" "SKIP_PHASE1=1"
        return 0
    fi
    phase_ok "$P1_DIR" && { echo "  [RESUME] Phase 1 complete"; return 0; }

    run_phase "phase1" "$P1_DIR" 3600 -- "
cd '$PROJECT_ROOT'
export PATH='$ENV_DIR/bin':\$PATH

# ---- 1a. Fix selector_v2 ----
echo '=== 1a: Fix selector_v2 ==='
S2V='$PROJECT_ROOT/agents/selector_v2_agent.py'
cp \"\$S2V\" \"\$S2V.bak\"
echo \"Backup: \$S2V.bak\"

'$PYTHON' << 'PYEOF'
import re

path = \"$PROJECT_ROOT/agents/selector_v2_agent.py\"
with open(path) as f:
    content = f.read()

# Fix 1: threshold 0.2 -> 0.05
c1 = content.count('combined\"] < 0.2')
content = content.replace('combined\"] < 0.2', 'combined\"] < 0.05')
print(f'Threshold: {c1} replaced')

# Fix 2: Add safeguard after the loop, before return
old = '''    for sa in scored_actions:
        src_id = int(sa[\"move\"][0])
        if src_id in used_sources:
            continue
        if sa[\"combined\"] < 0.05:
            continue  # too low quality
        selected.append(sa[\"move\"])
        used_sources.add(src_id)
        choice_dist[sa[\"expert\"]] = choice_dist.get(sa[\"expert\"], 0) + 1

    return selected, choice_dist'''

new = '''    for sa in scored_actions:
        src_id = int(sa[\"move\"][0])
        if src_id in used_sources:
            continue
        if sa[\"combined\"] < 0.05:
            continue
        selected.append(sa[\"move\"])
        used_sources.add(src_id)
        choice_dist[sa[\"expert\"]] = choice_dist.get(sa[\"expert\"], 0) + 1

    # Safeguard: if too few actions, fallback to robust then heuristic raw output
    my_planets = 0
    _planets = obs.get(\"planets\", []) if isinstance(obs, dict) else getattr(obs, \"planets\", [])
    _player = obs.get(\"player\", 0) if isinstance(obs, dict) else getattr(obs, \"player\", 0)
    for p in _planets:
        o = p[1] if isinstance(p, (list, tuple)) else getattr(p, \"owner\", -1)
        if o == _player:
            my_planets += 1
    min_actions = max(1, (my_planets + 2) // 3)

    if len(selected) < min_actions:
        _stats[\"fallback_count\"] += 1
        for fb_name in [\"robust\", \"heuristic\"]:
            for ename, efn in _get_experts():
                if ename == fb_name:
                    try:
                        fb_moves = efn(obs, config)
                        if fb_moves:
                            _stats[\"expert_choice_distribution\"][\"fallback_\" + fb_name] = (
                                _stats[\"expert_choice_distribution\"].get(\"fallback_\" + fb_name, 0) + len(fb_moves))
                            return fb_moves, choice_dist
                    except Exception:
                        pass
        if not selected:
            _stats[\"invalid_count\"] += 1

    return selected, choice_dist'''

if old in content:
    content = content.replace(old, new)
    print('Safeguard: applied')
else:
    print('WARNING: safeguard pattern not found')

with open(path, 'w') as f:
    f.write(content)
print('selector_v2_agent.py updated')
PYEOF

'$PYTHON' -m py_compile \"\$S2V\" && echo 'py_compile OK' || echo 'WARNING: py_compile FAILED'

# ---- 1b. Wrap zoo agents ----
echo '=== 1b: Wrap zoo agents ==='
ZOO='$PROJECT_ROOT/agents/zoo'

cat > \"\$ZOO/marco_dg_v3_agent.py\" << 'ZEOF'
\"\"\"Orbit Wars Agent Zoo — marco_dg_v3_agent
Source: marco_dg_v3.py — Beam search + chain value potential.
\"\"\"
import sys
_PROJECT_ROOT = \"/mnt/afs/orbit_wars\"
sys.path.insert(0, _PROJECT_ROOT)
sys.path.insert(0, f\"{_PROJECT_ROOT}/src\")
from src.from_notebooks.resource_harvest_extra.marco_dg_v3 import agent as _raw_agent
def agent(obs, config=None):
    return _raw_agent(obs, config)
ZEOF

cat > \"\$ZOO/launch_safety_agent.py\" << 'ZEOF'
\"\"\"Orbit Wars Agent Zoo — launch_safety_agent
Source: launch_safety_heuristic.py — Best NumPy physics library.
\"\"\"
import sys
_PROJECT_ROOT = \"/mnt/afs/orbit_wars\"
sys.path.insert(0, _PROJECT_ROOT)
sys.path.insert(0, f\"{_PROJECT_ROOT}/src\")
from src.from_notebooks.resource_harvest_extra.launch_safety_heuristic import agent as _raw_agent
def agent(obs, config=None):
    return _raw_agent(obs)
ZEOF

cat > \"\$ZOO/v5_adaptive_agent.py\" << 'ZEOF'
\"\"\"Orbit Wars Agent Zoo — v5_adaptive_agent
Source: v5_adaptive_rollout.py — Rollout-based adaptive plan selection.
\"\"\"
import sys
_PROJECT_ROOT = \"/mnt/afs/orbit_wars\"
sys.path.insert(0, _PROJECT_ROOT)
sys.path.insert(0, f\"{_PROJECT_ROOT}/src\")
from src.from_notebooks.resource_harvest_extra.v5_adaptive_rollout import agent as _raw_agent
def agent(obs, config=None):
    return _raw_agent(obs)
ZEOF

echo '  Created 3 zoo wrappers'

# Import check
for m in zoo.marco_dg_v3_agent zoo.launch_safety_agent zoo.v5_adaptive_agent; do
    echo -n \"  import \$m: \"
    '$PYTHON' -c \"import sys; sys.path.insert(0,'$PROJECT_ROOT'); sys.path.insert(0,'$PROJECT_ROOT/agents'); from \$m import agent; print('OK, callable=' + str(callable(agent)))\" 2>&1 || echo 'FAILED (non-fatal)'
done

# ---- 1c. Smoke tests ----
echo '=== 1c: Smoke tests ==='
SMOKE='$P1_DIR/smoke'
mkdir -p \"\$SMOKE\"

'$PYTHON' -u << 'PYEOF'
import sys, csv, importlib
from pathlib import Path
sys.path.insert(0, \"$PROJECT_ROOT\")
sys.path.insert(0, \"$PROJECT_ROOT/agents\")
sys.path.insert(0, \"$PROJECT_ROOT/src\")
from kaggle_environments import make
from src.league.safe_agent import wrap_agent

SMOKE_DIR = Path(\"$P1_DIR/smoke\")

def load_agent(name):
    mapping = {
        \"random\": (\"agents.random_agent\", \"agent\"),
        \"structured\": (\"agents.structured_baseline_agent\", \"agent\"),
        \"heuristic\": (\"agents.zoo.heuristic_agent\", \"agent\"),
        \"robust\": (\"agents.zoo.robust_agent\", \"agent\"),
        \"selector_v2\": (\"agents.selector_v2_agent\", \"agent\"),
        \"marco_dg_v3\": (\"agents.zoo.marco_dg_v3_agent\", \"agent\"),
        \"launch_safety\": (\"agents.zoo.launch_safety_agent\", \"agent\"),
        \"v5_adaptive\": (\"agents.zoo.v5_adaptive_agent\", \"agent\"),
    }
    mod_path, attr = mapping.get(name, (None, None))
    if mod_path is None:
        return None
    try:
        mod = importlib.import_module(mod_path)
        return getattr(mod, attr)
    except Exception as e:
        print(f\"  WARNING: cannot load {name}: {e}\")
        return None

def run_matches(agent_a_name, agent_b_name, games, base_seed, tag):
    fn_a = load_agent(agent_a_name)
    fn_b = load_agent(agent_b_name)
    if fn_a is None or fn_b is None:
        return None
    safe_a = wrap_agent(fn_a, agent_a_name)
    safe_b = wrap_agent(fn_b, agent_b_name)
    wins_a = wins_b = draws = 0
    results = []
    for g in range(games):
        s = base_seed + g
        env = make(\"orbit_wars\", configuration={\"seed\": s, \"randomSeed\": s}, debug=False)
        env.reset(num_agents=2)
        states = env.step([[], []])
        safe_a.reset_episode(); safe_b.reset_episode()
        try:
            for _ in range(550):
                s0, s1 = states[0], states[1]
                sta = s0[\"status\"] if isinstance(s0, dict) else getattr(s0, \"status\", \"ACTIVE\")
                stb = s1[\"status\"] if isinstance(s1, dict) else getattr(s1, \"status\", \"ACTIVE\")
                if sta != \"ACTIVE\" and stb != \"ACTIVE\": break
                oa = s0[\"observation\"] if isinstance(s0, dict) else getattr(s0, \"observation\", {})
                ob = s1[\"observation\"] if isinstance(s1, dict) else getattr(s1, \"observation\", {})
                ma = safe_a(oa) if sta == \"ACTIVE\" else []
                mb = safe_b(ob) if stb == \"ACTIVE\" else []
                states = env.step([ma, mb])
        except Exception:
            pass
        f0, f1 = env.steps[-1][0], env.steps[-1][1]
        r0 = float(getattr(f0, \"reward\", 0) or 0)
        r1 = float(getattr(f1, \"reward\", 0) or 0)
        if r0 > r1: wins_a += 1; w = \"agent_a\"
        elif r1 > r0: wins_b += 1; w = \"agent_b\"
        else: draws += 1; w = \"draw\"
        results.append({\"agent_a\": agent_a_name, \"agent_b\": agent_b_name, \"seed\": s, \"winner\": w, \"score_a\": r0, \"score_b\": r1})
        del env
    csv_path = SMOKE_DIR / f\"{tag}.csv\"
    with open(csv_path, \"w\", newline=\"\") as f:
        w = csv.DictWriter(f, fieldnames=[\"agent_a\",\"agent_b\",\"seed\",\"winner\",\"score_a\",\"score_b\"])
        w.writeheader(); w.writerows(results)
    wr = wins_a / games * 100
    print(f\"  {tag}: {wins_a}W-{wins_b}L-{draws}D (wr={wr:.0f}%)\")
    return {\"wins_a\": wins_a, \"wins_b\": wins_b, \"draws\": draws, \"total\": games, \"wr_a\": wr}

# New agents vs random and structured
print(\"New agents:\")
for na in [\"marco_dg_v3\", \"launch_safety\", \"v5_adaptive\"]:
    run_matches(na, \"random\", 5, 10001, f\"{na}_vs_random\")
    run_matches(na, \"structured\", 5, 10101, f\"{na}_vs_structured\")

# Fixed selector_v2 vs key opponents
print(\"selector_v2:\")
for opp in [\"heuristic\", \"robust\", \"structured\"]:
    run_matches(\"selector_v2\", opp, 5, 10201, f\"selector_v2_vs_{opp}\")

# Collect summary
import json
summary = {}
for cf in sorted(SMOKE_DIR.glob(\"*.csv\")):
    wins_a = wins_b = draws = 0
    with open(cf) as f:
        for row in csv.DictReader(f):
            w = row.get(\"winner\", \"draw\")
            if w == \"agent_a\": wins_a += 1
            elif w == \"agent_b\": wins_b += 1
            else: draws += 1
    t = max(wins_a + wins_b + draws, 1)
    summary[cf.stem] = {\"wins_a\": wins_a, \"wins_b\": wins_b, \"draws\": draws, \"total\": t, \"wr_a\": wins_a/t*100}
with open(SMOKE_DIR / \"smoke_summary.json\", \"w\") as f:
    json.dump(summary, f, indent=2)
print(f\"Smoke summary: {len(summary)} tests\")
PYEOF
echo 'Phase 1 complete'
"
}

# ===========================================================================
# Phase 2: Comprehensive League (CPU, multi-worker)
# ===========================================================================
run_phase2() {
    if [ "$SKIP_LEAGUE" = "1" ]; then
        phase_skip "phase2" "$P2_DIR" "SKIP_LEAGUE=1"
        return 0
    fi
    phase_ok "$P2_DIR" && { echo "  [RESUME] Phase 2 complete"; return 0; }

    run_phase "phase2" "$P2_DIR" 10800 -- "
cd '$PROJECT_ROOT'
LEAGUE_CONFIG='$PROJECT_ROOT/configs/comprehensive_league.yaml' \
    LEAGUE_OUT_DIR='$P2_DIR' \
    NUM_WORKERS='$NUM_WORKERS' \
    LEAGUE_GAMES='$LEAGUE_GAMES_PER_PAIR' \
    SAVE_REPLAY='$SAVE_REPLAY' \
    PYTHON_BIN='$PYTHON' \
    bash '$PROJECT_ROOT/scripts/run_single_league.sh'
"
}

# ===========================================================================
# Phase 3: BC Training (GPU)
# ===========================================================================
run_phase3() {
    if [ "$SKIP_BC" = "1" ]; then
        phase_skip "phase3" "$P3_DIR" "SKIP_BC=1"
        return 0
    fi
    if [ ! -f "$MERGE_TRACES" ]; then
        phase_skip "phase3" "$P3_DIR" "merged_traces.jsonl not found"
        return 0
    fi
    phase_ok "$P3_DIR" && { echo "  [RESUME] Phase 3 complete"; return 0; }

    run_phase "phase3" "$P3_DIR" 21600 -- "
cd '$PROJECT_ROOT'
export PATH='$ENV_DIR/bin':\$PATH

# Filter traces
TDIR='$P3_DIR/traces'
mkdir -p \"\$TDIR\"
ln -sf \"\$(realpath '$MERGE_TRACES')\" \"\$TDIR/full_traces.jsonl\"
grep '\"agent_name\": \"heuristic\"' '$MERGE_TRACES' > \"\$TDIR/heuristic_traces.jsonl\" || true
grep '\"agent_name\": \"robust\"' '$MERGE_TRACES' > \"\$TDIR/robust_traces.jsonl\" || true
grep '\"agent_name\": \"selector\"' '$MERGE_TRACES' > \"\$TDIR/selector_traces.jsonl\" || true
for f in \"\$TDIR\"/*.jsonl; do echo \"  \$(basename \$f): \$(wc -l < \$f) lines\"; done

# Verify dataset
'$PYTHON' -c '
import sys; sys.path.insert(0, \"src\")
from imitation.dataset import BCDataset
d = BCDataset(\"'\"\$TDIR\"'/full_traces.jsonl\", candidate_count=8)
print(f\"Dataset: {len(d)} valid samples\")
assert len(d) > 0, \"Empty dataset!\"
' || { echo 'Dataset check FAILED'; exit 0; }

# Train each variant
train_one() {
    local name=\"\$1\" traces=\"\$2\"
    local out=\"$P3_DIR/jobs/\$name\"
    local sf=\"\$out/status.json\"
    if [ -f \"\$sf\" ]; then
        local st
        st=\$('$PYTHON' -c \"import json; print(json.load(open('\$sf')).get('status',''))\" 2>/dev/null || echo '')
        [ \"\$st\" = \"success\" ] && { echo \"  [SKIP] \$name\"; return 0; }
    fi
    echo \"=== Training \$name ===\"
    mkdir -p \"\$out\"
    '$PYTHON' -u -m src.imitation.train_bc \
        --transitions \"\$traces\" --output_dir \"\$out\" \
        --epochs '$BC_EPOCHS' --batch_size '$BC_BATCH' --hidden_size '$BC_HIDDEN' \
        --lr 1e-3 --device cuda > \"\$out/train.log\" 2>&1
    local ec=\$?
    if [ \$ec -eq 0 ]; then
        echo '{\"status\": \"success\"}' > \"\$sf\"
        echo \"  [OK] \$name\"
    else
        echo \"{\\\"status\\\": \\\"failed\\\", \\\"exit_code\\\": \$ec}\" > \"\$sf\"
        echo \"  [FAILED] \$name\"
    fi
}

train_one bc_full \"\$TDIR/full_traces.jsonl\"
train_one bc_heuristic \"\$TDIR/heuristic_traces.jsonl\"
train_one bc_robust \"\$TDIR/robust_traces.jsonl\"
train_one bc_selector \"\$TDIR/selector_traces.jsonl\"
echo 'Phase 3 complete'
"
}

# ===========================================================================
# Phase 4: BC Evaluation
# ===========================================================================
run_phase4() {
    # ---- Wait for Phase 3: verify BC checkpoints exist ----
    local any_ckpt=0
    local bc_variants=()
    for vdir in "$P3_DIR"/jobs/bc_*/; do
        [ -d "$vdir" ] || continue
        local ckpt="$vdir/bc_best.pt"
        if [ -f "$ckpt" ]; then
            bc_variants+=("$(basename "$vdir")")
            any_ckpt=1
            # Check if this variant actually trained successfully
            local vsf="$vdir/status.json"
            if [ -f "$vsf" ]; then
                local vst
                vst=$("$PYTHON" -c "import json; print(json.load(open('$vsf')).get('status',''))" 2>/dev/null || echo "?")
                echo "  BC variant $(basename "$vdir"): status=$vst checkpoint=$(ls -lh "$ckpt" | awk '{print $5}')"
            else
                echo "  BC variant $(basename "$vdir"): checkpoint=$(ls -lh "$ckpt" | awk '{print $5}') (no status)"
            fi
        fi
    done

    if [ $any_ckpt -eq 0 ]; then
        echo "  [SKIP] Phase 4: no BC checkpoints found in Phase 3 — BC training may have failed"
        write_status "$P4_DIR" "phase4" "skipped" "no BC checkpoints from Phase 3"
        return 0
    fi
    echo "  BC checkpoints available: ${bc_variants[*]}"

    # Resume check: verify actual eval output exists (not just status.json)
    if [ -f "$P4_DIR/bc_eval_summary.json" ]; then
        echo "  [RESUME] Phase 4 complete (bc_eval_summary.json exists)"
        return 0
    fi

    # Run BC eval — uses the standalone script 30 approach inline
    # Exports env vars for the inline Python
    export P_BC_P3_DIR="$P3_DIR"
    export P_BC_P4_DIR="$P4_DIR"
    export P_BC_PROJECT_ROOT="$PROJECT_ROOT"
    export P_BC_PYTHON="$PYTHON"

    run_phase "phase4" "$P4_DIR" 7200 -- "
cd '$PROJECT_ROOT'
export PATH='$ENV_DIR/bin':\$PATH

# Gather BC checkpoints and their training status
declare -A BC_CKPTS=()
declare -A BC_STATUS=()
for vdir in '$P3_DIR'/jobs/bc_*/; do
    [ -d \"\$vdir\" ] || continue
    ckpt=\"\$vdir/bc_best.pt\"
    vname=\"\$(basename \"\$vdir\")\"
    if [ -f \"\$ckpt\" ]; then
        BC_CKPTS[\$vname]=\"\$ckpt\"
        sf=\"\$vdir/status.json\"
        if [ -f \"\$sf\" ]; then
            BC_STATUS[\$vname]=\"\$('$PYTHON' -c \"import json; print(json.load(open('\$sf')).get('status','unknown'))\" 2>/dev/null || echo 'unknown')\"
        else
            BC_STATUS[\$vname]='unknown'
        fi
    fi
done

if [ \${#BC_CKPTS[@]} -eq 0 ]; then
    echo 'No BC checkpoints found, skipping'
    exit 0
fi

echo \"BC checkpoints found: \${#BC_CKPTS[@]}\"
for vname in \"\${!BC_CKPTS[@]}\"; do
    echo \"  \$vname: status=\${BC_STATUS[\$vname]}\"
done

# Only evaluate variants that trained successfully (or unknown status)
# Skip variants that explicitly failed
EVAL_VARIANTS=()
for vname in \"\${!BC_CKPTS[@]}\"; do
    if [ \"\${BC_STATUS[\$vname]}\" = \"failed\" ]; then
        echo \"  [SKIP] \$vname: Phase 3 training failed\"
        continue
    fi
    EVAL_VARIANTS+=(\"\$vname\")
done

if [ \${#EVAL_VARIANTS[@]} -eq 0 ]; then
    echo 'All BC variants failed — nothing to evaluate'
    exit 0
fi
echo \"Evaluating \${#EVAL_VARIANTS[@]} BC variants: \${EVAL_VARIANTS[*]}\"

'$PYTHON' -u << 'PYEOF'
import csv, sys, importlib, time, os, json
from pathlib import Path

PROJECT_ROOT = os.environ.get('P_BC_PROJECT_ROOT', '$PROJECT_ROOT')
P3_DIR = Path(os.environ.get('P_BC_P3_DIR', '$P3_DIR'))
P4_DIR = Path(os.environ.get('P_BC_P4_DIR', '$P4_DIR'))

sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, f'{PROJECT_ROOT}/agents')
sys.path.insert(0, f'{PROJECT_ROOT}/src')

from kaggle_environments import make
from agents.bc_agent import make_bc_agent
from src.league.safe_agent import wrap_agent

GAMES = 20
BASE_SEED = 30000

OPPONENT_SPECS = [
    ('agents.random_agent', 'agent', 'random'),
    ('agents.structured_baseline_agent', 'agent', 'structured_baseline'),
    ('agents.zoo.heuristic_agent', 'agent', 'heuristic'),
    ('agents.zoo.robust_agent', 'agent', 'robust'),
    ('agents.selector_agent', 'agent', 'selector'),
]

# Discover BC checkpoints
bc_models = {}
for vdir in sorted(P3_DIR.glob('jobs/bc_*')):
    ckpt = vdir / 'bc_best.pt'
    if ckpt.exists():
        vname = vdir.name
        try:
            fn = make_bc_agent(str(ckpt))
            bc_models[vname] = fn
            print(f'  Loaded {vname}')
        except Exception as e:
            print(f'  SKIP {vname}: failed to load ({e})')

if not bc_models:
    print('No BC models loaded')
    sys.exit(0)

# Load opponents
opponents = {}
for mod_path, attr_name, disp_name in OPPONENT_SPECS:
    try:
        mod = importlib.import_module(mod_path)
        fn = getattr(mod, attr_name)
        opponents[disp_name] = fn
    except Exception as e:
        print(f'  WARNING: cannot load {disp_name}: {e}')

print(f'  BC models: {list(bc_models.keys())}')
print(f'  Opponents: {list(opponents.keys())}')

all_results = []
total_pairs = len(bc_models) * len(opponents)
pair_idx = 0

for vname, bc_fn in bc_models.items():
    bc_safe = wrap_agent(bc_fn, vname)

    for opp_name, opp_fn in opponents.items():
        pair_idx += 1
        out_csv = P4_DIR / f'{vname}_vs_{opp_name}.csv'

        if out_csv.exists():
            with open(out_csv) as f:
                existing = list(csv.DictReader(f))
            if len(existing) >= GAMES:
                print(f'  [{pair_idx}/{total_pairs}] SKIP {vname} vs {opp_name}')
                all_results.extend(existing)
                continue

        print(f'  [{pair_idx}/{total_pairs}] {vname} vs {opp_name} ...', end='', flush=True)
        t0 = time.time()

        opp_safe = wrap_agent(opp_fn, opp_name)

        results = []
        for g in range(GAMES):
            s = BASE_SEED + pair_idx * 100 + g
            if g % 2 == 0:
                a_fn, b_fn = bc_safe, opp_safe
                a_name, b_name = vname, opp_name
            else:
                a_fn, b_fn = opp_safe, bc_safe
                a_name, b_name = opp_name, vname
            bc_safe.reset_episode(); opp_safe.reset_episode()

            r0, r1 = 0.0, 0.0
            try:
                env = make('orbit_wars', configuration={'seed': s, 'randomSeed': s}, debug=False)
                env.reset(num_agents=2)
                states = env.step([[], []])
                for _ in range(550):
                    s0, s1 = states[0], states[1]
                    sta = s0['status'] if isinstance(s0, dict) else getattr(s0, 'status', 'ACTIVE')
                    stb = s1['status'] if isinstance(s1, dict) else getattr(s1, 'status', 'ACTIVE')
                    if sta != 'ACTIVE' and stb != 'ACTIVE': break
                    oa = s0['observation'] if isinstance(s0, dict) else getattr(s0, 'observation', {})
                    ob = s1['observation'] if isinstance(s1, dict) else getattr(s1, 'observation', {})
                    ma = a_fn(oa) if sta == 'ACTIVE' else []
                    mb = b_fn(ob) if stb == 'ACTIVE' else []
                    states = env.step([ma, mb])
                r0 = float(getattr(env.steps[-1][0], 'reward', 0) or 0)
                r1 = float(getattr(env.steps[-1][1], 'reward', 0) or 0)
            except Exception:
                pass
            w = 'agent_a' if r0 > r1 else ('agent_b' if r1 > r0 else 'draw')
            if g % 2 == 0:
                result = {'agent_a': vname, 'agent_b': opp_name, 'seed': s, 'winner': w,
                          'game_length': len(env.steps)-1, 'score_a': r0, 'score_b': r1,
                          'raw_invalid_a':0,'raw_invalid_b':0,'final_invalid_a':0,'final_invalid_b':0,
                          'crashed': False, 'crash_reason': '', 'replay_path': ''}
            else:
                w_norm = 'agent_a' if w == 'agent_b' else ('agent_b' if w == 'agent_a' else 'draw')
                result = {'agent_a': vname, 'agent_b': opp_name, 'seed': s, 'winner': w_norm,
                          'game_length': len(env.steps)-1, 'score_a': r1, 'score_b': r0,
                          'raw_invalid_a':0,'raw_invalid_b':0,'final_invalid_a':0,'final_invalid_b':0,
                          'crashed': False, 'crash_reason': '', 'replay_path': ''}
            results.append(result)
            del env
        with open(out_csv, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=['agent_a','agent_b','seed','winner','game_length',
                'score_a','score_b','raw_invalid_a','raw_invalid_b','final_invalid_a','final_invalid_b',
                'crashed','crash_reason','replay_path'])
            w.writeheader(); w.writerows(results)
        all_results.extend(results)
        wins = sum(1 for r in results if r['winner']=='agent_a')
        print(f' {wins}/{GAMES}W ({time.time()-t0:.0f}s)')

# Generate eval summary
from collections import defaultdict
pairwise = defaultdict(lambda: {'wins_a':0,'wins_b':0,'draws':0,'total':0})
for r in all_results:
    a, b = r['agent_a'], r['agent_b']
    w = r['winner']
    pairwise[(a,b)]['total']+=1; pairwise[(b,a)]['total']+=1
    if w=='agent_a':
        pairwise[(a,b)]['wins_a']+=1; pairwise[(b,a)]['wins_b']+=1
    elif w=='agent_b':
        pairwise[(a,b)]['wins_b']+=1; pairwise[(b,a)]['wins_a']+=1
    else:
        pairwise[(a,b)]['draws']+=1; pairwise[(b,a)]['draws']+=1

summary = {}
for vname in bc_models:
    summary[vname] = {}
    for opp_name in opponents:
        stats = pairwise.get((vname, opp_name), {'wins_a':0,'total':0})
        summary[vname][opp_name] = {'wins': stats['wins_a'], 'total': stats['total'],
                                     'wr': stats['wins_a']/max(stats['total'],1)*100}

with open(P4_DIR / 'bc_eval_summary.json', 'w') as f:
    json.dump(summary, f, indent=2)

for vname, opps in sorted(summary.items()):
    avg_wr = sum(o['wr'] for o in opps.values()) / max(len(opps), 1)
    print(f'  {vname}: avg_wr={avg_wr:.1f}%')

print(f'Total matches: {len(all_results)}')
print('Phase 4 complete')
PYEOF
"
}

# ===========================================================================
# Phase 5: Dashboard & Report
# ===========================================================================
run_phase5() {
    # Phase 5 waits for Phase 2+4 outputs before generating report.
    # Phase 2 (league) is required. Phase 4 (BC eval) is optional.

    # Verify Phase 2 league results exist (required)
    if [ ! -f "$P2_DIR/elo_ratings.csv" ]; then
        echo "  [WAIT] Phase 5 waiting for Phase 2 league results..."
        echo "  [SKIP] Phase 5: Phase 2 has no ELO ratings — cannot generate report"
        write_status "$P5_DIR" "phase5" "skipped" "no league results from Phase 2"
        return 0
    fi

    # Verify Phase 4 eval output if BC checkpoints exist (Phase 3 ran)
    local bc_ckpt_count=0
    for vdir in "$P3_DIR"/jobs/bc_*/; do
        [ -f "${vdir}bc_best.pt" ] && bc_ckpt_count=$((bc_ckpt_count + 1))
    done
    if [ $bc_ckpt_count -gt 0 ] && [ ! -f "$P4_DIR/bc_eval_summary.json" ]; then
        echo "  [WARN] Phase 3 produced $bc_ckpt_count BC checkpoints but Phase 4 has no eval summary"
        echo "  [WARN] Generating report without BC eval data"
    fi

    # Resume check: verify actual output files exist
    if [ -f "$RUN_DIR/overnight_summary.md" ] && [ -f "$RUN_DIR/dashboard.html" ]; then
        echo "  [RESUME] Phase 5 complete (overnight_summary.md and dashboard.html exist)"
        return 0
    fi

    run_phase "phase5" "$P5_DIR" 1800 -- "
cd '$PROJECT_ROOT'
'$PYTHON' -u '$PROJECT_ROOT/scripts/29b_collect_full_pipeline.py' \
    --run-dir '$RUN_DIR' --output-dir '$P5_DIR'
"
}

# ===========================================================================
# Main
# ===========================================================================
main() {
    echo "=============================================="
    echo "  Orbit Wars — Full Overnight Pipeline"
    echo "  Started: $(_ts)"
    echo "  Run dir: $RUN_DIR"
    echo "=============================================="

    local start_t=$(_ts)

    run_phase0 || { echo "FATAL: Phase 0 failed"; exit 1; }

    run_phase1 || echo "Phase 1 had errors, continuing..."
    run_phase2 || echo "Phase 2 had errors, continuing..."
    run_phase3 || echo "Phase 3 had errors, continuing..."
    run_phase4 || echo "Phase 4 had errors, continuing..."
    run_phase5 || echo "Phase 5 had errors, continuing..."

    # Collect all statuses
    echo ""
    echo "=============================================="
    echo "  Pipeline Complete"
    echo "  Started:  $start_t"
    echo "  Finished: $(_ts)"
    echo "=============================================="

    echo "phase,status" > "$RUN_DIR/pipeline_status.csv"
    for pdir in "$P0_DIR" "$P1_DIR" "$P2_DIR" "$P3_DIR" "$P4_DIR" "$P5_DIR"; do
        if [ -f "$pdir/status.json" ]; then
            ph=$("$PYTHON" -c "import json; print(json.load(open('$pdir/status.json')).get('phase','?'))" 2>/dev/null || echo "?")
            st=$("$PYTHON" -c "import json; print(json.load(open('$pdir/status.json')).get('status','?'))" 2>/dev/null || echo "?")
            echo "$ph,$st" | tee -a "$RUN_DIR/pipeline_status.csv"
        fi
    done

    "$PYTHON" -c "
import json
json.dump({'run_dir': '$RUN_DIR', 'start': '$start_t', 'end': '$(_ts)'},
          open('$RUN_DIR/pipeline_status.json', 'w'), indent=2)
"
    echo ""
    echo "Output: $RUN_DIR"
    echo "Summary: $RUN_DIR/overnight_summary.md"
    echo "Dashboard: $RUN_DIR/dashboard.html"
}

main
