#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# Paper 1 (Alibi-GP) — Unquantized FP16/BF16 B200 Parallel MPS Mechanism Screen
#   - Uses existing diffu_venv (ZERO pip install, ZERO .git dependency)
#   - 100% offline from MODELS_DIR (/workspace/storage-shared/nlp/users/phuctd8/models)
#   - Runs BOTH k=(3,3) and k=(6,6) across 2 models x 3 domains (6 parallel workers/k)
#   - Auto-fixes countdown4 with answer_tail_len=0 (via --answer-tail-len -1)
#   - Merges per-domain caches into unified simultaneous-bootstrap Gate 1 reports
#   - Packs compact archive: b200_alibi_mech_results.tar.gz
# =============================================================================

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_DIR}"

VENV_PATH="${VENV_PATH:-}"
DTYPE="${DTYPE:-fp16}"
GPU_ID="${GPU_ID:-0}"
MAX_WORKERS="${MAX_WORKERS:-6}"
USE_MPS="${USE_MPS:-1}"
MPS_THREAD_PCT="${MPS_THREAD_PCT:-100}"
BATCH_SIZE="${BATCH_SIZE:-32}"
N_PER_DOMAIN="${N_PER_DOMAIN:-25}"
MAX_SCAN="${MAX_SCAN:-160}"
S_REP="${S_REP:-16}"
GEN_LEN="${GEN_LEN:-128}"
DRAFT_STEPS="${DRAFT_STEPS:-32}"
REPAIR_STEPS="${REPAIR_STEPS:-12}"
K_LIST="${K_LIST:-3 6}"
DOMAINS="${DOMAINS:-gsm8k countdown4 math}"
MODELS_DIR="${MODELS_DIR:-/workspace/storage-shared/nlp/users/phuctd8/models}"
VRAM_PER_WORKER_GIB="${VRAM_PER_WORKER_GIB:-26}"
VRAM_HEADROOM_GIB="${VRAM_HEADROOM_GIB:-16}"
SEED="${SEED:-2027}"
OUT_DIR="${REPO_DIR}/output/alibi_gp/b200_${DTYPE}"
LOG_DIR="${OUT_DIR}/logs"

if [[ -z "${LLADA_MODEL:-}" ]]; then
    if [[ -f "${MODELS_DIR}/LLaDA-8B-Instruct/config.json" ]]; then
        LLADA_MODEL="${MODELS_DIR}/LLaDA-8B-Instruct"
    else
        LLADA_MODEL="GSAI-ML/LLaDA-8B-Instruct"
    fi
fi
if [[ -z "${DREAM_MODEL:-}" ]]; then
    if [[ -f "${MODELS_DIR}/Dream-v0-Instruct-7B/config.json" ]]; then
        DREAM_MODEL="${MODELS_DIR}/Dream-v0-Instruct-7B"
    else
        DREAM_MODEL="Dream-org/Dream-v0-Instruct-7B"
    fi
fi

if [[ -n "${VENV_PATH}" ]]; then
    # shellcheck disable=SC1090
    source "${VENV_PATH}/bin/activate"
fi

if [[ "${DTYPE}" != "fp16" && "${DTYPE}" != "bf16" ]]; then
    echo "[ERROR] Unsupported DTYPE='${DTYPE}'. Use fp16 or bf16." >&2
    exit 2
fi

mkdir -p "${OUT_DIR}/cache" "${LOG_DIR}"
MAIN_LOG="${LOG_DIR}/pipeline_alibi_mech_${DTYPE}.log"
exec > >(tee -a "${MAIN_LOG}") 2>&1

export PYTHONPATH="${REPO_DIR}/src"
export PYTHONUNBUFFERED=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
export TOKENIZERS_PARALLELISM=false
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
    echo "[DONE] Alibi-GP B200 mechanism pipeline exited rc=${rc} at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    exit "${rc}"
}
trap cleanup EXIT INT TERM

echo "================================================================="
echo "[ALIBI-GP B200 MECH] Started $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "  REPO_DIR     = ${REPO_DIR}"
echo "  PYTHON       = $(command -v python3) ($(python3 -V 2>&1))"
echo "  DTYPE        = ${DTYPE} (unquantized --no-4bit)"
echo "  GPU_ID       = ${GPU_ID} | BATCH_SIZE=${BATCH_SIZE}"
echo "  N_PER_DOMAIN = ${N_PER_DOMAIN} | MAX_SCAN=${MAX_SCAN} | S_REP=${S_REP}"
echo "  K_LIST       = ${K_LIST} | DOMAINS=${DOMAINS}"
echo "  LLADA_MODEL  = ${LLADA_MODEL}"
echo "  DREAM_MODEL  = ${DREAM_MODEL}"
echo "================================================================="

# Check bundled splits work completely offline
python3 - <<'PY'
import sys
from pilots.idea_d.tasks import load_alibi_split
for d in ("gsm8k", "countdown4", "math"):
    rows = load_alibi_split(d, "train", n_limit=2)
    assert len(rows) == 2
print("[SPLITS OK] Bundled disjoint splits loaded offline (train only).")
PY

FREE_MIB="$(nvidia-smi -i "${GPU_ID}" --query-gpu=memory.free --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
FREE_GIB=$(( FREE_MIB / 1024 ))
SAFE_WORKERS=$(( (FREE_GIB - VRAM_HEADROOM_GIB) / VRAM_PER_WORKER_GIB ))
if [[ "${SAFE_WORKERS}" -lt 1 ]]; then
    echo "[ERROR] Free VRAM=${FREE_GIB} GiB insufficient (< $((VRAM_HEADROOM_GIB + VRAM_PER_WORKER_GIB)) GiB)." >&2
    exit 3
fi
if [[ "${MAX_WORKERS}" -gt "${SAFE_WORKERS}" ]]; then
    echo "[VRAM GUARD] Capping MAX_WORKERS ${MAX_WORKERS} -> ${SAFE_WORKERS} (free=${FREE_GIB} GiB)"
    MAX_WORKERS="${SAFE_WORKERS}"
fi
echo "[VRAM OK] Free=${FREE_GIB} GiB -> running up to MAX_WORKERS=${MAX_WORKERS} parallel workers."

# Optional safe private NVIDIA MPS daemon
if [[ "${USE_MPS}" -eq 1 && "${MAX_WORKERS}" -gt 1 ]] && command -v nvidia-cuda-mps-control >/dev/null 2>&1; then
    if ! pgrep -x nvidia-cuda-mps-control >/dev/null 2>&1; then
        MPS_PIPE_DIR="$(mktemp -d /tmp/alibi_mps_pipe.XXXXXX)"
        MPS_LOG_DIR="$(mktemp -d /tmp/alibi_mps_log.XXXXXX)"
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

# Build parallel worker list: (model_tag, model_path, domain, k)
JOB_SPECS=()
for K in ${K_LIST}; do
    for ENTRY in "llada:${LLADA_MODEL}" "dream:${DREAM_MODEL}"; do
        MTAG="${ENTRY%%:*}"
        MPATH="${ENTRY#*:}"
        for DOM in ${DOMAINS}; do
            JOB_SPECS+=("${MTAG}|${MPATH}|${DOM}|${K}")
        done
    done
done

echo ""
echo "=== Launching ${#JOB_SPECS[@]} Alibi-GP Mechanism Workers (MAX_WORKERS=${MAX_WORKERS}) ==="

ACTIVE_PIDS=()
ACTIVE_LABELS=()
FAILED_JOBS=()

wait_one_slot() {
    while [[ "${#ACTIVE_PIDS[@]}" -ge "${MAX_WORKERS}" ]]; do
        local new_pids=()
        local new_labels=()
        local reaped=0
        for i in "${!ACTIVE_PIDS[@]}"; do
            local pid="${ACTIVE_PIDS[$i]}"
            local lbl="${ACTIVE_LABELS[$i]}"
            if kill -0 "${pid}" 2>/dev/null; then
                new_pids+=("${pid}")
                new_labels+=("${lbl}")
            else
                if wait "${pid}"; then
                    echo "[OK    $(date -u +%H:%M:%SZ)] ${lbl}"
                else
                    echo "[FAIL  $(date -u +%H:%M:%SZ)] ${lbl}"
                    FAILED_JOBS+=("${lbl}")
                fi
                reaped=1
            fi
        done
        ACTIVE_PIDS=("${new_pids[@]}")
        ACTIVE_LABELS=("${new_labels[@]}")
        if [[ "${reaped}" -eq 0 ]]; then
            sleep 5
        fi
    done
}

for SPEC in "${JOB_SPECS[@]}"; do
    IFS='|' read -r MTAG MPATH DOM K <<< "${SPEC}"
    PREFIX="gate1_${MTAG}_k${K}_${DTYPE}"
    JLOG="${LOG_DIR}/${PREFIX}_${DOM}.log"
    wait_one_slot
    echo "[START $(date -u +%H:%M:%SZ)] ${PREFIX}/${DOM} (bs=${BATCH_SIZE}, n=${N_PER_DOMAIN}, s_rep=${S_REP}) -> ${JLOG}"
    python3 -u -m alibi_gp.mechanism \
        --model-id "${MPATH}" \
        --domains "${DOM}" \
        --n-per-domain "${N_PER_DOMAIN}" \
        --max-scan "${MAX_SCAN}" \
        --s-rep "${S_REP}" \
        --gen-len "${GEN_LEN}" \
        --draft-steps "${DRAFT_STEPS}" \
        --repair-steps "${REPAIR_STEPS}" \
        --batch-size "${BATCH_SIZE}" \
        --k-a "${K}" --k-b "${K}" \
        --answer-tail-len -1 \
        --dtype "${DTYPE}" --no-4bit \
        --seed "${SEED}" \
        --out-dir "${OUT_DIR}" \
        --out-prefix "${PREFIX}" \
        > "${JLOG}" 2>&1 &
    ACTIVE_PIDS+=("$!")
    ACTIVE_LABELS+=("${PREFIX}/${DOM}")
done

# Wait for remaining workers
for i in "${!ACTIVE_PIDS[@]}"; do
    pid="${ACTIVE_PIDS[$i]}"
    lbl="${ACTIVE_LABELS[$i]}"
    if wait "${pid}"; then
        echo "[OK    $(date -u +%H:%M:%SZ)] ${lbl}"
    else
        echo "[FAIL  $(date -u +%H:%M:%SZ)] ${lbl}"
        FAILED_JOBS+=("${lbl}")
    fi
done

echo ""
echo "=== Merging Pooled Simultaneous-Bootstrap Reports ==="
for K in ${K_LIST}; do
    for MTAG in llada dream; do
        PREFIX="gate1_${MTAG}_k${K}_${DTYPE}"
        CACHES=()
        for DOM in ${DOMAINS}; do
            CF="${OUT_DIR}/cache/${PREFIX}_${DOM}_mech.json"
            if [[ -f "${CF}" ]]; then
                CACHES+=("${CF}")
            fi
        done
        if [[ "${#CACHES[@]}" -gt 0 ]]; then
            echo "[MERGE] ${PREFIX}_merged <- ${CACHES[*]}"
            python3 -m alibi_gp.mechanism \
                --merge-from "${CACHES[@]}" \
                --out-dir "${OUT_DIR}" \
                --out-prefix "${PREFIX}_merged" \
                --seed "${SEED}"
        fi
    done
done

ARCHIVE="${REPO_DIR}/b200_alibi_mech_results.tar.gz"
tar -czf "${ARCHIVE}" -C "${REPO_DIR}" "output/alibi_gp/b200_${DTYPE}"
echo ""
echo "================================================================="
echo "[SUCCESS] Packed ${ARCHIVE} ($(du -h "${ARCHIVE}" | cut -f1))"
if [[ "${#FAILED_JOBS[@]}" -gt 0 ]]; then
    echo "[WARN] Failed jobs (${#FAILED_JOBS[@]}): ${FAILED_JOBS[*]}"
    exit 1
fi
echo "================================================================="
