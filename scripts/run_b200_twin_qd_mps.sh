#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# Paper 2 (Twin-QD) — Parallel 5-Worker B200 MPS Launcher (Push-T pilot_v3)
#   - Zero .git dependency; uses isolated JEPA_VENV (never touches diffu_venv)
#   - Stage 1: Calibration once sequentially (Set B, Set C strictly LOCKED)
#   - Stage 2: ALL 5 independent workers in parallel via NVIDIA MPS:
#       twin_qd_coev | joint_cem | alt_br_cmaes | natural_nn_opt | set_a
#   - Stage 3: Finalize unified report + witness traces + compact .tar.gz
# =============================================================================

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_DIR}"

JEPA_VENV="${JEPA_VENV:-/workspace/storage-shared/nlp/users/phuctd8/temp/jepa_b200_venv}"
ENV_NAME="${ENV_NAME:-pusht}"
GPU_ID="${GPU_ID:-0}"
USE_MPS="${USE_MPS:-1}"
MPS_THREAD_PCT="${MPS_THREAD_PCT:-100}"
INTERACTIONS="${INTERACTIONS:-3200}"
CALIB_PAIRS="${CALIB_PAIRS:-1000}"
SETB_EPS="${SETB_EPS:-40}"
M_REP="${M_REP:-20}"
N_ANCHORS="${N_ANCHORS:-4}"
SET_A_BUDGET="${SET_A_BUDGET:-2000}"
N_P="${N_P:-4}"
SEED="${SEED:-2027}"
REPORT_PREFIX="${REPORT_PREFIX:-pilot_v3_b200}"
OUT_DIR="${REPO_DIR}/output/twin_qd"
LOG_DIR="${OUT_DIR}/logs_${REPORT_PREFIX}"
DINO_WM_DIR="${DINO_WM_DIR:-${REPO_DIR}/third_party/dino_wm}"
DINO_WM_CKPT_ROOT="${DINO_WM_CKPT_ROOT:-${REPO_DIR}/data_cache/dino_wm/checkpoints/outputs}"
LOCAL_TORCH_HOME="${REPO_DIR}/data_cache/dino_wm/torch_home"

if [[ -d "${LOCAL_TORCH_HOME}/hub/facebookresearch_dinov2_main" ]]; then
    export TORCH_HOME="${LOCAL_TORCH_HOME}"
fi

if [[ ! -x "${JEPA_VENV}/bin/python3" ]]; then
    echo "[ERROR] JEPA_VENV not found at ${JEPA_VENV}. Run scripts/setup_b200_twin_qd_env.sh first." >&2
    exit 2
fi

PY="${JEPA_VENV}/bin/python3"
mkdir -p "${OUT_DIR}" "${LOG_DIR}"
MAIN_LOG="${LOG_DIR}/pipeline_${REPORT_PREFIX}.log"
exec > >(tee -a "${MAIN_LOG}") 2>&1

export PYTHONPATH="${REPO_DIR}/src"
export PYTHONUNBUFFERED=1
export SDL_VIDEODRIVER=dummy
export SDL_AUDIODRIVER=dummy
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export DINO_WM_DIR
export DINO_WM_CKPT_ROOT
export CUDA_VISIBLE_DEVICES="${GPU_ID}"

STARTED_MPS=0
MPS_PIPE_DIR=""
MPS_LOG_DIR=""

cleanup() {
    local rc=$?
    if [[ "${STARTED_MPS}" -eq 1 ]]; then
        echo "[MPS] Stopping private MPS daemon..."
        echo quit | nvidia-cuda-mps-control >/dev/null 2>&1 || true
        sleep 1
    fi
    if [[ -n "${MPS_PIPE_DIR}" && -d "${MPS_PIPE_DIR}" ]]; then
        rm -rf "${MPS_PIPE_DIR}" "${MPS_LOG_DIR}" 2>/dev/null || true
    fi
    echo "[DONE] Twin-QD B200 pipeline exited rc=${rc} at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    exit "${rc}"
}
trap cleanup EXIT INT TERM

echo "================================================================="
echo "[TWIN-QD B200 MPS] Started $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "  REPO_DIR      = ${REPO_DIR}"
echo "  PYTHON        = ${PY}"
echo "  ENV_NAME      = ${ENV_NAME} | INTERACTIONS=${INTERACTIONS} | SET_A_BUDGET=${SET_A_BUDGET}"
echo "  N_ANCHORS     = ${N_ANCHORS} | N_P=${N_P} | SETB_EPS=${SETB_EPS} | M_REP=${M_REP}"
echo "  REPORT_PREFIX = ${REPORT_PREFIX} | GPU_ID=${GPU_ID} | USE_MPS=${USE_MPS}"
echo "  SPLIT POLICY  = Set B discovery + Set A risk head | Set C STRICTLY LOCKED"
echo "================================================================="

FREE_MIB="$(nvidia-smi -i "${GPU_ID}" --query-gpu=memory.free --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
FREE_GIB=$(( FREE_MIB / 1024 ))
echo "[VRAM] Free=${FREE_GIB} GiB (each DINO-WM worker uses ~2-4 GiB VRAM)."
if [[ "${FREE_GIB}" -lt 16 ]]; then
    echo "[ERROR] Free VRAM=${FREE_GIB} GiB < 16 GiB recommended for 5 parallel workers." >&2
    exit 3
fi

# Stage 1: Calibration once sequentially
echo ""
echo "=== STAGE 1: Calibration (${ENV_NAME}, Set B, n_pairs=${CALIB_PAIRS}) ==="
"${PY}" -u "${REPO_DIR}/src/twin_qd/run_pilot.py" \
    --envs "${ENV_NAME}" \
    --stage calib \
    --calib-pairs "${CALIB_PAIRS}" \
    --seed "${SEED}" \
    --out-dir "${OUT_DIR}" \
    --report-prefix "${REPORT_PREFIX}"

# Optional private NVIDIA MPS daemon
if [[ "${USE_MPS}" -eq 1 ]] && command -v nvidia-cuda-mps-control >/dev/null 2>&1; then
    if ! pgrep -x nvidia-cuda-mps-control >/dev/null 2>&1; then
        MPS_PIPE_DIR="$(mktemp -d /tmp/twin_qd_mps_pipe.XXXXXX)"
        MPS_LOG_DIR="$(mktemp -d /tmp/twin_qd_mps_log.XXXXXX)"
        export CUDA_MPS_PIPE_DIRECTORY="${MPS_PIPE_DIR}"
        export CUDA_MPS_LOG_DIRECTORY="${MPS_LOG_DIR}"
        export CUDA_MPS_ACTIVE_THREAD_PERCENTAGE="${MPS_THREAD_PCT}"
        if nvidia-cuda-mps-control -d >/dev/null 2>&1; then
            STARTED_MPS=1
            echo "[MPS] Started private MPS daemon (pipe=${MPS_PIPE_DIR}, thread_pct=${MPS_THREAD_PCT}%)."
        else
            echo "[MPS] Daemon failed to start; falling back to standard multi-process GPU sharing."
        fi
    else
        echo "[MPS] Reusing already-running MPS daemon."
    fi
fi

# Stage 2: Launch all 5 independent workers in parallel!
echo ""
echo "=== STAGE 2: Launching 5 Parallel Workers (4 discovery methods + Set A R_twin) ==="
PIDS=()
NAMES=()

for MNAME in twin_qd_coev joint_cem alt_br_cmaes natural_nn_opt; do
    JLOG="${LOG_DIR}/worker_${MNAME}.log"
    echo "[START $(date -u +%H:%M:%SZ)] method/${MNAME} -> ${JLOG}"
    "${PY}" -u "${REPO_DIR}/src/twin_qd/run_pilot.py" \
        --envs "${ENV_NAME}" \
        --stage method \
        --method-name "${MNAME}" \
        --interactions-per-method "${INTERACTIONS}" \
        --m-rep "${M_REP}" \
        --n-anchors "${N_ANCHORS}" \
        --n-p "${N_P}" \
        --seed "${SEED}" \
        --out-dir "${OUT_DIR}" \
        --report-prefix "${REPORT_PREFIX}" \
        > "${JLOG}" 2>&1 &
    PIDS+=("$!")
    NAMES+=("method/${MNAME}")
done

SLOG="${LOG_DIR}/worker_set_a.log"
echo "[START $(date -u +%H:%M:%SZ)] stage/set_a -> ${SLOG}"
"${PY}" -u "${REPO_DIR}/src/twin_qd/run_pilot.py" \
    --envs "${ENV_NAME}" \
    --stage set_a \
    --setb-eps "${SETB_EPS}" \
    --m-rep "${M_REP}" \
    --n-anchors "${N_ANCHORS}" \
    --set-a-budget "${SET_A_BUDGET}" \
    --n-p "${N_P}" \
    --seed "${SEED}" \
    --out-dir "${OUT_DIR}" \
    --report-prefix "${REPORT_PREFIX}" \
    > "${SLOG}" 2>&1 &
PIDS+=("$!")
NAMES+=("stage/set_a")

FAILED=()
for i in "${!PIDS[@]}"; do
    pid="${PIDS[$i]}"
    name="${NAMES[$i]}"
    if wait "${pid}"; then
        echo "[OK    $(date -u +%H:%M:%SZ)] ${name}"
    else
        echo "[FAIL  $(date -u +%H:%M:%SZ)] ${name}"
        FAILED+=("${name}")
    fi
done

if [[ "${#FAILED[@]}" -gt 0 ]]; then
    echo "[ERROR] Failed workers (${#FAILED[@]}): ${FAILED[*]} — see logs in ${LOG_DIR}" >&2
    exit 1
fi

# Stage 3: Finalize unified report
echo ""
echo "=== STAGE 3: Finalizing Report ==="
"${PY}" -u "${REPO_DIR}/src/twin_qd/run_pilot.py" \
    --envs "${ENV_NAME}" \
    --stage finalize \
    --interactions-per-method "${INTERACTIONS}" \
    --n-anchors "${N_ANCHORS}" \
    --set-a-budget "${SET_A_BUDGET}" \
    --n-p "${N_P}" \
    --seed "${SEED}" \
    --out-dir "${OUT_DIR}" \
    --report-prefix "${REPORT_PREFIX}"

ARCHIVE="${REPO_DIR}/b200_twin_qd_results.tar.gz"
tar -czf "${ARCHIVE}" -C "${REPO_DIR}" \
    "output/twin_qd/${REPORT_PREFIX}_calibration_${ENV_NAME}.json" \
    "output/twin_qd/${REPORT_PREFIX}_method_${ENV_NAME}_"*.json \
    "output/twin_qd/${REPORT_PREFIX}_stage2_${ENV_NAME}.json" \
    "output/twin_qd/${REPORT_PREFIX}_checkpoint_${ENV_NAME}.json" \
    "output/twin_qd/${REPORT_PREFIX}_witness_traces_${ENV_NAME}.json" \
    "output/twin_qd/${REPORT_PREFIX}_report.json" \
    "output/twin_qd/${REPORT_PREFIX}_report.md" \
    "output/twin_qd/logs_${REPORT_PREFIX}"

echo ""
echo "================================================================="
echo "[SUCCESS] Twin-QD B200 pilot complete! Packed ${ARCHIVE} ($(du -h "${ARCHIVE}" | cut -f1))"
echo "================================================================="
