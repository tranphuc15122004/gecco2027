#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# LNDI Prob Phase — Remediated 4x B200 Multi-GPU Orchestrator (post-Codex audit)
#
# Key Fixes:
#   - P1-11: Measures available CPUs BEFORE setting OMP_NUM_THREADS=1 (fixes nproc -> 1!)
#   - P0-22: Safe default USE_MPS=0; UUID-based MPS visibility + live attachment test
#            before launching workers; unified helper routes ALL GPU stages identically
#   - P0-24: Safe default STOP_AFTER=step1_bench (explicit continuation required for full run!)
#   - P1-14: Step 2A runs purely on CPU (load_wm=False, zero GPU VRAM!)
#   - P1-15: Global ACTIVE_PIDS registry, idempotent cleanup, separate signal handler,
#            reaps all children BEFORE stopping MPS, keeps MPS logs on failure
#   - P2-04: Always archives completed evidence on EVERY orderly terminal exit
# =============================================================================

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_DIR}"

# Measure CPU cores BEFORE exporting OMP_NUM_THREADS=1 (fixes P1-11!)
N_CPUS="$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)"

JEPA_VENV="${JEPA_VENV:-/workspace/storage-shared/nlp/users/phuctd8/temp/jepa_b200_venv}"
if [[ ! -x "${JEPA_VENV}/bin/python3" && -x "${REPO_DIR}/.venvs/jepa_venv/bin/python3" ]]; then
    JEPA_VENV="${REPO_DIR}/.venvs/jepa_venv"
fi
PY="${JEPA_VENV}/bin/python3"
if [[ ! -x "${PY}" ]]; then
    echo "[ERROR] Python interpreter not found at ${PY}" >&2
    exit 2
fi

ENVS_CSV="${ENVS_CSV:-pusht,wall}"
STOP_AFTER="${STOP_AFTER:-step1_bench}"     # SAFE DEFAULT: step0 | step1_bench | step1 | step2 | step3
FORCE_CONTINUE="${FORCE_CONTINUE:-0}"       # ONLY allowed when SMOKE=1
SMOKE="${SMOKE:-0}"
USE_MPS="${USE_MPS:-0}"                     # SAFE DEFAULT: 0 (enable 1 only after UUID attachment passes)
MPS_THREAD_PCT="${MPS_THREAD_PCT:-100}"
REQUIRE_CUDA="${REQUIRE_CUDA:-1}"
VIT_BATCH_SIZE="${VIT_BATCH_SIZE:-128}"
PRED_BATCH_SIZE="${PRED_BATCH_SIZE:-256}"
VRAM_PER_WORKER_GIB="${VRAM_PER_WORKER_GIB:-4}"
MAX_WORKERS_PER_GPU="${MAX_WORKERS_PER_GPU:-8}"
INCLUDE_OOD_WALL="${INCLUDE_OOD_WALL:-1}"
RUN_HORIZON_SENS="${RUN_HORIZON_SENS:-1}"
PREV_GOAL_OFFSET="${PREV_GOAL_OFFSET:-0}"   # Use 800 for frozen Set B replication!
ALLOW_PROXIMITY_QUALIFIED="${ALLOW_PROXIMITY_QUALIFIED:-0}"  # 0 = strict Gate 1/2 PASS required
PACK_REPRO_BUNDLE="${PACK_REPRO_BUNDLE:-0}"

if [[ "${SMOKE}" -eq 1 ]]; then
    OUT_DIR="${OUT_DIR:-${REPO_DIR}/output/lndi_diag_smoke}"
else
    OUT_DIR="${OUT_DIR:-${REPO_DIR}/output/lndi_diag}"
fi

# Validate options upfront
case "${STOP_AFTER}" in
    step0|step1_bench|step1|step2|step3) ;;
    *) echo "[ERROR] Invalid STOP_AFTER=${STOP_AFTER}" >&2; exit 2 ;;
esac
if [[ "${FORCE_CONTINUE}" -eq 1 && "${SMOKE}" -ne 1 ]]; then
    echo "[ERROR] FORCE_CONTINUE=1 is restricted to SMOKE=1 (P0-24)." >&2
    exit 2
fi

DINO_WM_DIR="${DINO_WM_DIR:-${REPO_DIR}/third_party/dino_wm}"
DINO_WM_CKPT_ROOT="${DINO_WM_CKPT_ROOT:-${REPO_DIR}/data_cache/dino_wm/checkpoints/outputs}"
LOCAL_TORCH_HOME="${REPO_DIR}/data_cache/dino_wm/torch_home"
if [[ -d "${LOCAL_TORCH_HOME}/hub/facebookresearch_dinov2_main" ]]; then
    export TORCH_HOME="${LOCAL_TORCH_HOME}"
fi

export PYTHONPATH="${REPO_DIR}/src"
export PYTHONUNBUFFERED=1
export SDL_VIDEODRIVER=dummy
export SDL_AUDIODRIVER=dummy
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export DINO_WM_DIR
export DINO_WM_CKPT_ROOT

# Detect GPUs and resolve stable UUIDs (P0-22!)
if [[ -z "${GPU_IDS:-}" ]]; then
    mapfile -t GPU_ARR < <(nvidia-smi --query-gpu=index --format=csv,noheader | tr -d ' ')
else
    IFS=',' read -r -a GPU_ARR <<< "${GPU_IDS}"
fi
N_GPUS="${#GPU_ARR[@]}"
if [[ "${N_GPUS}" -lt 1 ]]; then
    echo "[ERROR] No GPUs detected!" >&2
    exit 2
fi

declare -A GPU_UUID=()
MIN_FREE_MIB=999999999
for g in "${GPU_ARR[@]}"; do
    u="$(nvidia-smi -i "${g}" --query-gpu=uuid --format=csv,noheader | head -n1 | tr -d ' ')"
    fm="$(nvidia-smi -i "${g}" --query-gpu=memory.free --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
    GPU_UUID["${g}"]="${u}"
    if [[ "${fm}" -lt "${MIN_FREE_MIB}" ]]; then
        MIN_FREE_MIB="${fm}"
    fi
done
MIN_FREE_GIB=$(( MIN_FREE_MIB / 1024 ))
MAX_BY_VRAM=$(( MIN_FREE_GIB / VRAM_PER_WORKER_GIB ))
MAX_BY_CPU=$(( N_CPUS / N_GPUS ))
[[ "${MAX_BY_VRAM}" -lt 1 ]] && MAX_BY_VRAM=1
[[ "${MAX_BY_CPU}" -lt 1 ]] && MAX_BY_CPU=1

if [[ -z "${WORKERS_PER_GPU:-}" ]]; then
    WPG="${MAX_BY_VRAM}"
    [[ "${MAX_BY_CPU}" -lt "${WPG}" ]] && WPG="${MAX_BY_CPU}"
    [[ "${MAX_WORKERS_PER_GPU}" -lt "${WPG}" ]] && WPG="${MAX_WORKERS_PER_GPU}"
else
    WPG="${WORKERS_PER_GPU}"
fi
TOTAL_WORKERS=$(( N_GPUS * WPG ))

LOG_DIR="${OUT_DIR}/logs_4gpu"
mkdir -p "${OUT_DIR}" "${LOG_DIR}"
MAIN_LOG="${LOG_DIR}/pipeline_4gpu.log"
exec > >(tee -a "${MAIN_LOG}") 2>&1

declare -a ACTIVE_PIDS=()
declare -a MPS_PIPES=()
declare -a MPS_LOGS=()
declare -A GPU_MPS_PIPE=()
CLEANUP_DONE=0
EXIT_CODE=0

kill_active_children() {
    if [[ "${#ACTIVE_PIDS[@]}" -gt 0 ]]; then
        echo "[CLEANUP] Terminating ${#ACTIVE_PIDS[@]} active child worker(s)..."
        for pid in "${ACTIVE_PIDS[@]}"; do
            kill -TERM "${pid}" 2>/dev/null || true
        done
        sleep 1
        for pid in "${ACTIVE_PIDS[@]}"; do
            kill -KILL "${pid}" 2>/dev/null || true
            wait "${pid}" 2>/dev/null || true
        done
        ACTIVE_PIDS=()
    fi
}

cleanup() {
    local rc=$?
    if [[ "${CLEANUP_DONE}" -eq 1 ]]; then
        return
    fi
    CLEANUP_DONE=1
    if [[ "${EXIT_CODE}" -ne 0 ]]; then
        rc="${EXIT_CODE}"
    fi
    kill_active_children
    for i in "${!MPS_PIPES[@]}"; do
        echo quit | CUDA_MPS_PIPE_DIRECTORY="${MPS_PIPES[$i]}" nvidia-cuda-mps-control >/dev/null 2>&1 || true
        rm -rf "${MPS_PIPES[$i]}" 2>/dev/null || true
        if [[ "${rc}" -eq 0 ]]; then
            rm -rf "${MPS_LOGS[$i]}" 2>/dev/null || true
        else
            echo "[MPS] Preserved failure log dir: ${MPS_LOGS[$i]}"
        fi
    done
    if [[ "${rc}" -ne 0 ]] && [[ -f "${OUT_DIR}/step1/step1_report.json" || -f "${OUT_DIR}/step2/step2_report.json" ]]; then
        echo "[CLEANUP] Non-zero exit (rc=${rc}) after completed gate artifacts; packing partial_failed..."
        pack_results "partial_failed" || true
    fi
    echo "[DONE] LNDI 4xB200 pipeline exited rc=${rc} at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    exit "${rc}"
}

on_signal() {
    local sig="$1"
    echo "[SIGNAL] Caught ${sig}; stopping children cleanly..."
    if [[ "${sig}" == "INT" ]]; then EXIT_CODE=130; else EXIT_CODE=143; fi
    exit "${EXIT_CODE}"
}
trap cleanup EXIT
trap 'on_signal INT' INT
trap 'on_signal TERM' TERM

# Optional UUID-based private per-GPU MPS with live CUDA client attachment verification!
if [[ "${USE_MPS}" -eq 1 ]] && command -v nvidia-cuda-mps-control >/dev/null 2>&1; then
    for g in "${GPU_ARR[@]}"; do
        u="${GPU_UUID[$g]}"
        pdir="$(mktemp -d "/tmp/lndi_mps_gpu${g}_pipe.XXXXXX")"
        ldir="$(mktemp -d "/tmp/lndi_mps_gpu${g}_log.XXXXXX")"
        if CUDA_VISIBLE_DEVICES="${u}" CUDA_MPS_PIPE_DIRECTORY="${pdir}" CUDA_MPS_LOG_DIRECTORY="${ldir}" \
           CUDA_MPS_ACTIVE_THREAD_PERCENTAGE="${MPS_THREAD_PCT}" nvidia-cuda-mps-control -d >/dev/null 2>&1; then
            # Live attachment & matmul probe using the EXACT UUID!
            if CUDA_VISIBLE_DEVICES="${u}" CUDA_MPS_PIPE_DIRECTORY="${pdir}" "${PY}" -c \
               "import torch; assert torch.cuda.is_available(); a=torch.ones(8,8,device='cuda:0'); assert float((a@a).sum().item())==512.0" >/dev/null 2>&1; then
                GPU_MPS_PIPE["${g}"]="${pdir}"
                MPS_PIPES+=("${pdir}")
                MPS_LOGS+=("${ldir}")
                echo "[MPS] Verified live UUID attachment on GPU ${g} (${u})."
            else
                echo quit | CUDA_MPS_PIPE_DIRECTORY="${pdir}" nvidia-cuda-mps-control >/dev/null 2>&1 || true
                rm -rf "${pdir}" "${ldir}" 2>/dev/null || true
                echo "[MPS] Client attachment failed on GPU ${g}; falling back to standard CUDA sharing."
            fi
        else
            rm -rf "${pdir}" "${ldir}" 2>/dev/null || true
            echo "[MPS] Daemon failed on GPU ${g}; falling back to standard CUDA sharing."
        fi
    done
fi

EXTRA_FLAGS=()
[[ "${SMOKE}" -eq 1 ]] && EXTRA_FLAGS+=("--smoke")
[[ "${FORCE_CONTINUE}" -eq 1 ]] && EXTRA_FLAGS+=("--allow-ungated")
[[ "${REQUIRE_CUDA}" -eq 1 ]] && EXTRA_FLAGS+=("--require-cuda")

IFS=',' read -r -a ENV_ARR <<< "${ENVS_CSV}"

pack_results() {
    local tag="$1"
    "${PY}" -u -m lndi_diag.cli --stage master_report --envs "${ENVS_CSV}" --out-dir "${OUT_DIR}" >/dev/null || true
    local arch="${REPO_DIR}/b200_lndi_${tag}_results.tar.gz"
    local tmp="${arch}.tmp.$$"
    if [[ "${PACK_REPRO_BUNDLE}" -eq 1 ]]; then
        tar -czf "${tmp}" -C "$(dirname "${OUT_DIR}")" "$(basename "${OUT_DIR}")"
    else
        tar --exclude='*.npy' --exclude='*.npz' -czf "${tmp}" -C "$(dirname "${OUT_DIR}")" "$(basename "${OUT_DIR}")"
    fi
    mv -f "${tmp}" "${arch}"
    echo "[PACKED] ${arch} ($(du -h "${arch}" | cut -f1))"
}

launch_on_gpu() {
    local g="$1"
    local log_path="$2"
    shift 2
    local u="${GPU_UUID[$g]}"
    if [[ -n "${GPU_MPS_PIPE[$g]:-}" ]]; then
        CUDA_VISIBLE_DEVICES="${u}" CUDA_MPS_PIPE_DIRECTORY="${GPU_MPS_PIPE[$g]}" "$@" > "${log_path}" 2>&1 &
    else
        CUDA_VISIBLE_DEVICES="${u}" "$@" > "${log_path}" 2>&1 &
    fi
}

wait_registered() {
    local -a pids=("$@")
    local bad=0
    for pid in "${pids[@]}"; do
        if ! wait "${pid}"; then
            bad=$(( bad + 1 ))
        fi
    done
    ACTIVE_PIDS=()
    if [[ "${bad}" -gt 0 ]]; then
        echo "[ERROR] ${bad} parallel worker(s) failed! Check logs under ${LOG_DIR}" >&2
        exit 1
    fi
}

run_sharded_gpu() {
    local stage_name="$1"
    local env_name="$2"
    local n_shards="$3"
    shift 3
    local extra=("$@")
    local -a pids=()
    echo "[SHARDED-GPU] stage=${stage_name} env=${env_name} shards=${n_shards}"
    for (( s=0; s<n_shards; s++ )); do
        local g="${GPU_ARR[$(( s % N_GPUS ))]}"
        local jlog="${LOG_DIR}/${stage_name}_${env_name}_s${s}.log"
        launch_on_gpu "${g}" "${jlog}" "${PY}" -u -m lndi_diag.cli \
            --stage "${stage_name}" --env "${env_name}" --out-dir "${OUT_DIR}" \
            --device cuda:0 --shard-id "${s}" --num-shards "${n_shards}" \
            --vit-batch-size "${VIT_BATCH_SIZE}" --pred-batch-size "${PRED_BATCH_SIZE}" \
            "${EXTRA_FLAGS[@]}" "${extra[@]}"
        pids+=("$!")
        ACTIVE_PIDS+=("$!")
    done
    wait_registered "${pids[@]}"
    echo "[OK] stage=${stage_name} env=${env_name}"
}

run_sharded_cpu() {
    local stage_name="$1"
    local env_name="$2"
    local n_shards="$3"
    shift 3
    local extra=("$@")
    local -a pids=()
    echo "[SHARDED-CPU] stage=${stage_name} env=${env_name} shards=${n_shards} (load_wm=False)"
    for (( s=0; s<n_shards; s++ )); do
        local jlog="${LOG_DIR}/${stage_name}_${env_name}_s${s}.log"
        CUDA_VISIBLE_DEVICES="" "${PY}" -u -m lndi_diag.cli \
            --stage "${stage_name}" --env "${env_name}" --out-dir "${OUT_DIR}" \
            --device cpu --shard-id "${s}" --num-shards "${n_shards}" \
            "${EXTRA_FLAGS[@]}" "${extra[@]}" > "${jlog}" 2>&1 &
        pids+=("$!")
        ACTIVE_PIDS+=("$!")
    done
    wait_registered "${pids[@]}"
    echo "[OK] stage=${stage_name} env=${env_name}"
}

run_per_env_parallel() {
    local stage_name="$1"
    shift
    local extra=("$@")
    local -a pids=()
    for idx in "${!ENV_ARR[@]}"; do
        local e="${ENV_ARR[$idx]}"
        local g="${GPU_ARR[$(( idx % N_GPUS ))]}"
        local jlog="${LOG_DIR}/${stage_name}_${e}.log"
        launch_on_gpu "${g}" "${jlog}" "${PY}" -u -m lndi_diag.cli \
            --stage "${stage_name}" --env "${e}" --out-dir "${OUT_DIR}" \
            --device cuda:0 --vit-batch-size "${VIT_BATCH_SIZE}" --pred-batch-size "${PRED_BATCH_SIZE}" \
            "${EXTRA_FLAGS[@]}" "${extra[@]}"
        pids+=("$!")
        ACTIVE_PIDS+=("$!")
    done
    wait_registered "${pids[@]}"
    echo "[OK] stage=${stage_name} (${ENVS_CSV})"
}

echo "================================================================="
echo "[LNDI PROB PHASE — PLAN v2.1 4x B200 ORCHESTRATOR]"
echo "  TIME            = $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "  GPUS            = ${GPU_ARR[*]} (${N_GPUS} GPUs, min free=${MIN_FREE_GIB} GiB)"
echo "  CPUS (pre-OMP)  = ${N_CPUS} | WORKERS_PER_GPU=${WPG} | TOTAL_WORKERS=${TOTAL_WORKERS}"
echo "  USE_MPS         = ${USE_MPS} | REQUIRE_CUDA=${REQUIRE_CUDA} | STOP_AFTER=${STOP_AFTER}"
echo "  PREV_OFFSET     = ${PREV_GOAL_OFFSET} | ALLOW_PROX_QUAL=${ALLOW_PROXIMITY_QUALIFIED}"
echo "  SMOKE           = ${SMOKE} | OUT_DIR=${OUT_DIR}"
echo "================================================================="

# --- STEP 0 ---
echo "=== STEP 0: Prerequisite Validation, Simulator Safety & VRAM Profile ==="
launch_on_gpu "${GPU_ARR[0]}" "${LOG_DIR}/step0.log" "${PY}" -u -m lndi_diag.cli \
    --stage step0 --out-dir "${OUT_DIR}" --device cuda:0 \
    --vit-batch-size "${VIT_BATCH_SIZE}" --pred-batch-size "${PRED_BATCH_SIZE}" "${EXTRA_FLAGS[@]}"
ACTIVE_PIDS+=("$!")
wait_registered "${ACTIVE_PIDS[@]}"
cat "${OUT_DIR}/step0/step0_report.md"
"${PY}" -c "import json, sys; r=json.load(open('${OUT_DIR}/step0/step0_report.json')); sys.exit(0 if r['overall_pass'] else 1)"
if [[ "${STOP_AFTER}" == "step0" ]]; then
    pack_results "step0"
    exit 0
fi

# --- STEP 1 CALIB + COLLECT + SAMPLE + BENCH50 ---
echo "=== STEP 1A: Calibration (B_cal) ==="
run_per_env_parallel step1_calib

echo "=== STEP 1A: Prospective Shared-Goal Collection (B_prev, offset=${PREV_GOAL_OFFSET}) ==="
for e in "${ENV_ARR[@]}"; do
    EXTRA_C=("--prev-goal-offset" "${PREV_GOAL_OFFSET}")
    [[ "${e}" == "wall" && "${INCLUDE_OOD_WALL}" -eq 1 ]] && EXTRA_C+=("--include-ood-wall")
    [[ "${RUN_HORIZON_SENS}" -eq 1 ]] && EXTRA_C+=("--run-horizon-sensitivity")
    run_sharded_gpu step1_collect "${e}" "${TOTAL_WORKERS}" "${EXTRA_C[@]}"
done

echo "=== STEP 1B: Stratified Pair Sampling (primary first, mmap .npy) ==="
for e in "${ENV_ARR[@]}"; do
    "${PY}" -u -m lndi_diag.cli --stage step1_sample --env "${e}" --out-dir "${OUT_DIR}" "${EXTRA_FLAGS[@]}" > "${LOG_DIR}/step1_sample_${e}.log" 2>&1
done

echo "=== STEP 1B: Mandatory 50-Pair Timing Benchmark ==="
BENCH_N=50
[[ "${SMOKE}" -eq 1 ]] && BENCH_N=4
run_per_env_parallel step1_label --limit-pairs "${BENCH_N}"
for e in "${ENV_ARR[@]}"; do
    echo "[BENCH ${e}] $(cat "${OUT_DIR}/step1/step1_bench50_${e}.json" | tr '\n' ' ')"
done
if [[ "${STOP_AFTER}" == "step1_bench" ]]; then
    pack_results "step1_bench"
    exit 0
fi

# --- STEP 1 FULL LABEL + GATE 1 ---
echo "=== STEP 1B: Full Pair Labeling ==="
for e in "${ENV_ARR[@]}"; do
    run_sharded_gpu step1_label "${e}" "${TOTAL_WORKERS}"
done

echo "=== STEP 1C: Aggregate & Gate 1 ==="
"${PY}" -u -m lndi_diag.cli --stage step1_aggregate --envs "${ENVS_CSV}" --out-dir "${OUT_DIR}" "${EXTRA_FLAGS[@]}"
"${PY}" -u -m lndi_diag.cli --stage master_report --envs "${ENVS_CSV}" --out-dir "${OUT_DIR}" >/dev/null || true
G1="$("${PY}" -c "import json; print(json.load(open('${OUT_DIR}/step1/step1_report.json'))['gate1_verdict'])")"
echo "[GATE 1] Verdict = ${G1}"
if [[ "${STOP_AFTER}" == "step1" ]]; then
    pack_results "step1_${G1}"
    exit 0
fi

STEP2_FLAGS=()
STEP2_ENVS=("${ENV_ARR[@]}")
STEP2_ENVS_CSV="${ENVS_CSV}"
if [[ "${G1}" != "PASS" && "${FORCE_CONTINUE}" -ne 1 ]]; then
    if [[ "${ALLOW_PROXIMITY_QUALIFIED}" -eq 1 ]]; then
        QUAL_CSV="$("${PY}" -c "import json; r=json.load(open('${OUT_DIR}/step1/step1_report.json')); print(','.join(e for e,es in r['envs'].items() if es.get('step2_proximity_qualified') and es.get('integrity_ok')))")"
        if [[ -z "${QUAL_CSV}" ]]; then
            echo "[GATE 1] No proximity-qualified envs eligible for Step 2; packing and exiting."
            pack_results "step1_${G1}"
            exit 0
        fi
        IFS=',' read -r -a STEP2_ENVS <<< "${QUAL_CSV}"
        STEP2_ENVS_CSV="${QUAL_CSV}"
        STEP2_FLAGS+=("--allow-proximity-qualified")
        echo "[GATE 1] Continuing Step 2 on proximity-qualified env(s) ONLY: ${STEP2_ENVS_CSV} (tier explicitly recorded)"
    else
        pack_results "step1_${G1}"
        exit 0
    fi
fi

# --- STEP 2 ---
echo "=== STEP 2A: Pure-CPU Exact Grouped Finite-Library Regret ==="
CPU_WORKERS="${N_CPUS}"
[[ "${CPU_WORKERS}" -gt 16 ]] && CPU_WORKERS=16
for e in "${STEP2_ENVS[@]}"; do
    run_sharded_cpu step2a_regret "${e}" "${CPU_WORKERS}" "${STEP2_FLAGS[@]}"
done

echo "=== STEP 2B: Isolated Prospective 4-Way Fork Intervention ==="
for e in "${STEP2_ENVS[@]}"; do
    run_sharded_gpu step2b_fork "${e}" "${TOTAL_WORKERS}" "${STEP2_FLAGS[@]}"
done

echo "=== STEP 2C: Closed-Loop First-Block Cross-Planner Robustness ==="
for e in "${STEP2_ENVS[@]}"; do
    run_sharded_gpu step2c_planners "${e}" "${TOTAL_WORKERS}" "${STEP2_FLAGS[@]}"
done

echo "=== STEP 2: Aggregate & Gate 2 ==="
"${PY}" -u -m lndi_diag.cli --stage step2_aggregate --envs "${STEP2_ENVS_CSV}" --out-dir "${OUT_DIR}" "${EXTRA_FLAGS[@]}"
"${PY}" -u -m lndi_diag.cli --stage master_report --envs "${ENVS_CSV}" --out-dir "${OUT_DIR}" >/dev/null || true
G2="$("${PY}" -c "import json; print(json.load(open('${OUT_DIR}/step2/step2_report.json'))['gate2_verdict'])")"
echo "[GATE 2] Verdict = ${G2}"
if [[ "${STOP_AFTER}" == "step2" ]]; then
    pack_results "step2_${G2}"
    exit 0
fi

STEP3_FLAGS=()
STEP3_ENVS=("${STEP2_ENVS[@]}")
STEP3_ENVS_CSV="${STEP2_ENVS_CSV}"
if [[ "${G2}" != "PASS" && "${FORCE_CONTINUE}" -ne 1 ]]; then
    if [[ "${ALLOW_PROXIMITY_QUALIFIED}" -eq 1 ]]; then
        S3_CSV="$("${PY}" -c "import json; r1=json.load(open('${OUT_DIR}/step1/step1_report.json')); r2=json.load(open('${OUT_DIR}/step2/step2_report.json')); print(','.join(e for e,es in r2['envs'].items() if es.get('step3_eligible') and r1['envs'].get(e,{}).get('step2_proximity_qualified')))")"
        if [[ -z "${S3_CSV}" ]]; then
            echo "[GATE 2] No envs eligible for Step 3; packing and exiting."
            pack_results "step2_${G2}"
            exit 0
        fi
        IFS=',' read -r -a STEP3_ENVS <<< "${S3_CSV}"
        STEP3_ENVS_CSV="${S3_CSV}"
        STEP3_FLAGS+=("--allow-proximity-qualified")
        echo "[GATE 2] Continuing Step 3 on eligible env(s) ONLY: ${STEP3_ENVS_CSV}"
    else
        pack_results "step2_${G2}"
        exit 0
    fi
fi

# --- STEP 3 ---
echo "=== STEP 3A: Confirmed 4-Cohort Enrichment (B_enrich) ==="
for e in "${STEP3_ENVS[@]}"; do
    run_sharded_gpu step3a_enrich "${e}" "${TOTAL_WORKERS}" "${STEP3_FLAGS[@]}"
done

echo "=== STEP 3B: Nested Factorial Modality Probes (raw-antisymmetric) ==="
declare -a S3B_PIDS=()
for idx in "${!STEP3_ENVS[@]}"; do
    e="${STEP3_ENVS[$idx]}"
    g="${GPU_ARR[$(( idx % N_GPUS ))]}"
    jlog="${LOG_DIR}/step3b_probes_${e}.log"
    launch_on_gpu "${g}" "${jlog}" "${PY}" -u -m lndi_diag.cli \
        --stage step3b_probes --env "${e}" --out-dir "${OUT_DIR}" \
        --device cuda:0 --vit-batch-size "${VIT_BATCH_SIZE}" --pred-batch-size "${PRED_BATCH_SIZE}" \
        "${EXTRA_FLAGS[@]}" "${STEP3_FLAGS[@]}"
    S3B_PIDS+=("$!")
    ACTIVE_PIDS+=("$!")
done
wait_registered "${S3B_PIDS[@]}"
echo "[OK] stage=step3b_probes (${STEP3_ENVS_CSV})"

echo "=== STEP 3: Aggregate & Master Report ==="
"${PY}" -u -m lndi_diag.cli --stage step3_aggregate --envs "${STEP3_ENVS_CSV}" --out-dir "${OUT_DIR}"
pack_results "prob_phase_complete"
