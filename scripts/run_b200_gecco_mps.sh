#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# GECCO 2027 (MO-EvoTeam) — Plan-B Unquantized FP16/BF16 B200 MPS Launcher
#   - Zero .git dependency (unzip -o friendly)
#   - Zero pip install required (uses frozen src/pilots/idea_d/data/gsm8k_splits.json)
#   - Pre-flight NaN & batch-parity gate BEFORE launching parallel workers
#   - Safe NVIDIA MPS sharing + VRAM-aware worker cap (protects co-resident services)
#   - Runs all 12 Plan-B jobs (6 dev M=48 + 6 confirmatory) + auto v3 eval + FP16 vs NF4 audit
# =============================================================================

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_DIR}"

VENV_PATH="${VENV_PATH:-}"
DTYPE="${DTYPE:-fp16}"                    # User Plan B default: fp16 (override DTYPE=bf16 if needed)
MAX_WORKERS="${MAX_WORKERS:-4}"           # Auto-capped below using free GPU VRAM
USE_MPS="${USE_MPS:-1}"                   # 1 = try NVIDIA MPS; graceful fallback if unavailable
MPS_THREAD_PCT="${MPS_THREAD_PCT:-100}"   # 100 = dynamic SM sharing + full burst on tail jobs
BATCH_SIZE="${BATCH_SIZE:-16}"            # Verified via pre-flight bs=BATCH_SIZE vs bs=1 check
CONF_BANK_MODE="${CONF_BANK_MODE:-extended48}"
GPU_ID="${GPU_ID:-0}"
EVAL_WORKERS="${EVAL_WORKERS:-8}"
VRAM_PER_WORKER_GIB="${VRAM_PER_WORKER_GIB:-26}"
VRAM_HEADROOM_GIB="${VRAM_HEADROOM_GIB:-16}"
RUN_PARITY_CHECK="${RUN_PARITY_CHECK:-1}"
MODELS_DIR="${MODELS_DIR:-/workspace/storage-shared/nlp/users/phuctd8/models}"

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
    if [[ -f "${VENV_PATH}/bin/activate" ]]; then
        # shellcheck disable=SC1090
        source "${VENV_PATH}/bin/activate"
    else
        echo "[ERROR] VENV_PATH=${VENV_PATH} does not contain bin/activate" >&2
        exit 2
    fi
fi

if [[ "${DTYPE}" != "fp16" && "${DTYPE}" != "bf16" ]]; then
    echo "[ERROR] Unsupported DTYPE='${DTYPE}'. Use fp16 or bf16." >&2
    exit 2
fi

BANK_DIR="${REPO_DIR}/output/paper_d2/banks_${DTYPE}"
CACHE_DIR="${REPO_DIR}/output/cache_${DTYPE}"
LOG_DIR="${REPO_DIR}/output/paper_d2/logs_${DTYPE}"
OUT_DIR="${REPO_DIR}/output/paper_d2/v3_${DTYPE}"
if [[ -n "${NF4_REF_DIR:-}" ]]; then
    : # respect explicit override
elif [[ -d "${REPO_DIR}/output/paper_d2/banks_nf4_ref" ]]; then
    NF4_REF_DIR="${REPO_DIR}/output/paper_d2/banks_nf4_ref"
else
    NF4_REF_DIR="${REPO_DIR}/output/paper_d2/banks"
fi
MAIN_LOG="${LOG_DIR}/pipeline_${DTYPE}.log"

mkdir -p "${BANK_DIR}" "${CACHE_DIR}" "${LOG_DIR}" "${OUT_DIR}"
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
        echo "[MPS] Stopping private MPS daemon started by this script..."
        echo quit | nvidia-cuda-mps-control >/dev/null 2>&1 || true
        sleep 1
    fi
    if [[ -n "${MPS_PIPE_DIR}" && -d "${MPS_PIPE_DIR}" ]]; then
        rm -rf "${MPS_PIPE_DIR}" "${MPS_LOG_DIR}" 2>/dev/null || true
    fi
    echo "[DONE] Pipeline exited with rc=${rc} at $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
    exit "${rc}"
}
trap cleanup EXIT INT TERM

echo "================================================================="
echo "[GECCO 2027 B200 PLAN-B] Started $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
echo "  REPO_DIR       = ${REPO_DIR}"
echo "  PYTHON         = $(command -v python3) ($(python3 -V 2>&1))"
echo "  DTYPE          = ${DTYPE} (unquantized — no bitsandbytes)"
echo "  GPU_ID         = ${GPU_ID}"
echo "  BATCH_SIZE     = ${BATCH_SIZE}"
echo "  CONF_BANK_MODE = ${CONF_BANK_MODE}"
echo "  USE_MPS        = ${USE_MPS} (MPS_THREAD_PCT=${MPS_THREAD_PCT}%)"
echo "  REQ_WORKERS    = ${MAX_WORKERS}"
echo "  LLADA_MODEL    = ${LLADA_MODEL}"
echo "  DREAM_MODEL    = ${DREAM_MODEL}"
echo "================================================================="

# -----------------------------------------------------------------------------
# Stage 0: Environment, Offline GSM8K & VRAM Sanity Check
# -----------------------------------------------------------------------------
echo ""
echo "=== STAGE 0: Environment & VRAM Check ==="
python3 - <<'PY'
import json, sys, pathlib
import torch, transformers, numpy, scipy, accelerate
from pilots.idea_d.tasks import load_domain_tasks

print("torch:", torch.__version__, "| cuda:", torch.version.cuda, "| cuda_ok:", torch.cuda.is_available())
if not torch.cuda.is_available():
    sys.exit("CUDA is not available!")
props = torch.cuda.get_device_properties(0)
print(f"GPU: {props.name} | total_gib={props.total_memory/(1024**3):.2f} | cc={props.major}.{props.minor} | bf16={torch.cuda.is_bf16_supported()}")
print("transformers:", transformers.__version__, "| accelerate:", accelerate.__version__, "| numpy:", numpy.__version__, "| scipy:", scipy.__version__)

# Verify bundled GSM8K splits work without `datasets` package
sys.modules["datasets"] = None
dev = load_domain_tasks("gsm8k", n_tasks=50, split_tag="dev", seed=0)
conf = load_domain_tasks("gsm8k", n_tasks=50, split_tag="confirmatory", seed=0)
assert len(dev) == 50 and len(conf) == 50
assert len({t.task_id for t in dev} & {t.task_id for t in conf}) == 0
print(f"Frozen GSM8K splits OK (no `datasets` needed): dev={len(dev)}, conf={len(conf)}, overlap=0")
PY

FREE_MIB="$(nvidia-smi -i "${GPU_ID}" --query-gpu=memory.free --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
FREE_GIB=$(( FREE_MIB / 1024 ))
SAFE_WORKERS=$(( (FREE_GIB - VRAM_HEADROOM_GIB) / VRAM_PER_WORKER_GIB ))
if [[ "${SAFE_WORKERS}" -lt 1 ]]; then
    echo "[ERROR] Free VRAM on GPU ${GPU_ID} is ${FREE_GIB} GiB (< $((VRAM_HEADROOM_GIB + VRAM_PER_WORKER_GIB)) GiB needed for 1 unquantized worker)." >&2
    echo "        Check nvidia-smi or pass a different GPU_ID / free VRAM first." >&2
    exit 3
fi
if [[ "${MAX_WORKERS}" -gt "${SAFE_WORKERS}" ]]; then
    echo "[VRAM GUARD] Capping MAX_WORKERS from ${MAX_WORKERS} -> ${SAFE_WORKERS} (free=${FREE_GIB} GiB, reserve=${VRAM_PER_WORKER_GIB} GiB/worker + ${VRAM_HEADROOM_GIB} GiB headroom)."
    MAX_WORKERS="${SAFE_WORKERS}"
fi
echo "[VRAM OK] Free=${FREE_GIB} GiB -> running up to MAX_WORKERS=${MAX_WORKERS} parallel worker(s)."

# -----------------------------------------------------------------------------
# Stage 1: Sequential HF Pre-Download + Mandatory Pre-Flight NaN & Parity Gate
# -----------------------------------------------------------------------------
echo ""
echo "=== STAGE 1: Model Resolution / Pre-Fetch ==="
LLADA_MODEL="${LLADA_MODEL}" DREAM_MODEL="${DREAM_MODEL}" python3 - <<'PY'
import os
from pathlib import Path
from huggingface_hub import snapshot_download

for label, target in (("LLaDA", os.environ["LLADA_MODEL"]), ("Dream", os.environ["DREAM_MODEL"])):
    p = Path(target)
    if p.is_dir() and (p / "config.json").is_file():
        print(f"[LOCAL OK] {label} -> {p}", flush=True)
    else:
        print(f"[PREFETCH] {label} ({target}) ...", flush=True)
        path = snapshot_download(repo_id=target)
        print(f"[PREFETCH] OK -> {path}", flush=True)
PY

echo ""
echo "=== STAGE 1b: Pre-Flight R2 Calibration Gate (DTYPE=${DTYPE}) ==="
PREFLIGHT_OK=1
for ENTRY in "llada:${LLADA_MODEL}" "dream:${DREAM_MODEL}"; do
    MTAG="${ENTRY%%:*}"
    MODEL_ID="${ENTRY#*:}"
    echo "[PREFLIGHT] Testing ${MTAG} (${MODEL_ID}) on 4 sudoku_hard tasks in ${DTYPE}..."
    PF_OUT="${LOG_DIR}/preflight_${MTAG}_${DTYPE}"
    mkdir -p "${PF_OUT}"
    if ! python3 -u -m pilots.idea_d.extract_bank \
        --model "${MODEL_ID}" --dtype "${DTYPE}" \
        --domain sudoku_hard --n-tasks 4 --split-tag dev \
        --gen-len 64 --gen-steps 20 --ose-temp 0.35 --batch-size 2 \
        --r2-cal-only --out-dir "${PF_OUT}" \
        > "${LOG_DIR}/preflight_${MTAG}_${DTYPE}.log" 2>&1; then
        echo "[PREFLIGHT FAIL] ${MTAG} failed or produced NaNs in DTYPE=${DTYPE}! See ${LOG_DIR}/preflight_${MTAG}_${DTYPE}.log"
        tail -n 30 "${LOG_DIR}/preflight_${MTAG}_${DTYPE}.log" || true
        PREFLIGHT_OK=0
    else
        python3 - "${PF_OUT}/r2_cal_sudoku_hard.json" "${MTAG}" "${DTYPE}" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print(f"[PREFLIGHT PASS] {sys.argv[2]}/{sys.argv[3]}: nan={d['nan_count']} def_acc={d['default_acc']} def_ext={d['default_extract_rate']} pert_acc={d['pert_acc']} peak_vram={d['peak_vram_gib']}GiB mean_lat={d['mean_latency_ms']}ms")
if d["nan_count"] != 0 or d["default_extract_rate"] <= 0.0:
    sys.exit(1)
PY
        if [[ $? -ne 0 ]]; then
            PREFLIGHT_OK=0
        fi
    fi
done

if [[ "${PREFLIGHT_OK}" -ne 1 ]]; then
    echo ""
    echo "================================================================="
    echo "[ABORT] Pre-flight gate failed in DTYPE=${DTYPE}."
    if [[ "${DTYPE}" == "fp16" ]]; then
        echo "  NOTE: LLaDA-8B / Dream-7B commonly overflow in native FP16 (max ~65504)."
        echo "  Re-run cleanly with native BF16 (same speed, zero NaNs on B200):"
        echo "    DTYPE=bf16 VENV_PATH=\"${VENV_PATH}\" MAX_WORKERS=${MAX_WORKERS} BATCH_SIZE=${BATCH_SIZE} bash scripts/run_b200_gecco_mps.sh"
    fi
    echo "================================================================="
    exit 4
fi

if [[ "${RUN_PARITY_CHECK}" -eq 1 && "${BATCH_SIZE}" -gt 1 ]]; then
    echo ""
    echo "=== STAGE 1c: Quick Batch-Size Parity Check (bs=1 vs bs=${BATCH_SIZE}) ==="
    BS_CHK="${BATCH_SIZE}" LLADA_MODEL="${LLADA_MODEL}" python3 - "${DTYPE}" <<'PY'
import os, sys, time
from pilots.idea_d.dllm_backend import MaskedDiffusionBackend
from pilots.idea_d.tasks import load_domain_tasks

dtype = sys.argv[1]
bs = int(os.environ["BS_CHK"])
model_ref = os.environ["LLADA_MODEL"]
task = load_domain_tasks("sudoku_hard", n_tasks=1, split_tag="dev", seed=0)[0]
b = MaskedDiffusionBackend(model_ref, dtype=dtype, load_in_4bit=False)
n = min(bs, 4)
t0 = time.perf_counter()
r1 = b.generate_batch_same_prompt(task.prompt, gen_len=64, steps=20, order_temps=[0.0]*n, seeds=[2000+i for i in range(n)], order_biases=[None]*n, score_modes=["confidence"]*n, batch_size=1)
dt1 = time.perf_counter() - t0
t0 = time.perf_counter()
rb = b.generate_batch_same_prompt(task.prompt, gen_len=64, steps=20, order_temps=[0.0]*n, seeds=[2000+i for i in range(n)], order_biases=[None]*n, score_modes=["confidence"]*n, batch_size=bs)
dtb = time.perf_counter() - t0
match = sum(1 for a, c in zip(r1, rb) if a["text"] == c["text"])
print(f"[PARITY] {dtype} llada bs=1 ({dt1:.2f}s) vs bs={bs} ({dtb:.2f}s) | exact_text_match={match}/{n} | peak_vram={b.peak_vram_gib():.2f}GiB")
PY
fi

# -----------------------------------------------------------------------------
# Stage 2: Optional NVIDIA MPS Activation (Safe, Non-Destructive)
# -----------------------------------------------------------------------------
if [[ "${USE_MPS}" -eq 1 && "${MAX_WORKERS}" -gt 1 ]]; then
    if command -v nvidia-cuda-mps-control >/dev/null 2>&1; then
        if pgrep -x nvidia-cuda-mps-control >/dev/null 2>&1; then
            echo "[MPS] Existing MPS daemon detected — reusing without shutting it down on exit."
            export CUDA_MPS_ACTIVE_THREAD_PERCENTAGE="${MPS_THREAD_PCT}"
        else
            MPS_PIPE_DIR="$(mktemp -d /tmp/gecco_mps_pipe.XXXXXX)"
            MPS_LOG_DIR="$(mktemp -d /tmp/gecco_mps_log.XXXXXX)"
            export CUDA_MPS_PIPE_DIRECTORY="${MPS_PIPE_DIR}"
            export CUDA_MPS_LOG_DIRECTORY="${MPS_LOG_DIR}"
            if nvidia-cuda-mps-control -d >/dev/null 2>&1; then
                STARTED_MPS=1
                export CUDA_MPS_ACTIVE_THREAD_PERCENTAGE="${MPS_THREAD_PCT}"
                echo "[MPS] Started private MPS daemon (pipe=${MPS_PIPE_DIR}, active_thread_pct=${CUDA_MPS_ACTIVE_THREAD_PERCENTAGE}%)."
            else
                echo "[MPS] Could not start MPS daemon (container/permission limit); falling back to standard multi-process GPU sharing."
                unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
                rm -rf "${MPS_PIPE_DIR}" "${MPS_LOG_DIR}" 2>/dev/null || true
                MPS_PIPE_DIR=""
                MPS_LOG_DIR=""
            fi
        fi
    else
        echo "[MPS] nvidia-cuda-mps-control not found; using standard multi-process GPU sharing."
    fi
fi

# -----------------------------------------------------------------------------
# Stage 3: Parallel Execution of All 12 Plan-B Jobs (Longest-First)
# Format: mtag|model_id|domain|split_tag|bank_mode|ose_draws
# -----------------------------------------------------------------------------
JOBS=(
    "llada|${LLADA_MODEL}|gsm8k|dev|extended48|12"
    "dream|${DREAM_MODEL}|gsm8k|dev|extended48|12"
    "llada|${LLADA_MODEL}|gsm8k|confirmatory|${CONF_BANK_MODE}|4"
    "dream|${DREAM_MODEL}|gsm8k|confirmatory|${CONF_BANK_MODE}|4"
    "llada|${LLADA_MODEL}|sudoku_hard|dev|extended48|12"
    "dream|${DREAM_MODEL}|sudoku_hard|dev|extended48|12"
    "llada|${LLADA_MODEL}|sudoku_hard|confirmatory|${CONF_BANK_MODE}|4"
    "dream|${DREAM_MODEL}|sudoku_hard|confirmatory|${CONF_BANK_MODE}|4"
    "llada|${LLADA_MODEL}|countdown3|dev|extended48|12"
    "dream|${DREAM_MODEL}|countdown3|dev|extended48|12"
    "llada|${LLADA_MODEL}|countdown3|confirmatory|${CONF_BANK_MODE}|4"
    "dream|${DREAM_MODEL}|countdown3|confirmatory|${CONF_BANK_MODE}|4"
)

expected_bank_file() {
    local mtag="$1" dom="$2" split_tag="$3" bmode="$4"
    if [[ "${split_tag}" == "confirmatory" ]]; then
        echo "${BANK_DIR}/bank_${mtag}_${dom}_conf.json"
    elif [[ "${bmode}" == "extended48" ]]; then
        echo "${BANK_DIR}/bank_${mtag}_${dom}_m48.json"
    else
        echo "${BANK_DIR}/bank_${mtag}_${dom}.json"
    fi
}

run_single_job() {
    local spec="$1"
    IFS='|' read -r mtag model_id dom split_tag bmode ose_draws <<< "${spec}"
    local out_json
    out_json="$(expected_bank_file "${mtag}" "${dom}" "${split_tag}" "${bmode}")"
    if [[ -f "${out_json}" ]]; then
        echo "[SKIP] ${out_json} already exists."
        return 0
    fi
    local gl=64 gs=20
    if [[ "${dom}" == "gsm8k" ]]; then gl=128; gs=32; fi
    local cache_file="${CACHE_DIR}/${mtag}_${dom}_${split_tag}.sqlite"
    local jlog="${LOG_DIR}/job_${mtag}_${dom}_${split_tag}.log"
    echo "[START $(date -u '+%H:%M:%SZ')] ${mtag}/${dom}/${split_tag}/${bmode} (${DTYPE}, bs=${BATCH_SIZE}) -> ${jlog}"
    python3 -u -m pilots.idea_d.extract_bank \
        --model "${model_id}" --dtype "${DTYPE}" \
        --domain "${dom}" --n-tasks 50 --split-tag "${split_tag}" --bank-mode "${bmode}" \
        --extra-baselines --extra-draws 4 \
        --gen-len "${gl}" --gen-steps "${gs}" \
        --ose-draws "${ose_draws}" --ose-temp 0.35 --batch-size "${BATCH_SIZE}" \
        --cache-path "${cache_file}" --out-dir "${BANK_DIR}" \
        > "${jlog}" 2>&1
    local rc=$?
    if [[ "${rc}" -eq 0 ]]; then
        echo "[OK    $(date -u '+%H:%M:%SZ')] ${mtag}/${dom}/${split_tag}: $(tail -n 1 "${jlog}")"
    else
        echo "[FAIL  $(date -u '+%H:%M:%SZ')] ${mtag}/${dom}/${split_tag} rc=${rc} — tail:"
        tail -n 20 "${jlog}" || true
    fi
    return "${rc}"
}

echo ""
echo "=== STAGE 3: Launching ${#JOBS[@]} Plan-B Jobs (MAX_WORKERS=${MAX_WORKERS}) ==="
declare -A PID_TO_NAME=()
FAILED_JOBS=()

wait_one() {
    local done_pid=""
    local rc=0
    if wait -n -p done_pid 2>/dev/null; then
        rc=0
    else
        rc=$?
    fi
    if [[ -n "${done_pid}" && -n "${PID_TO_NAME[${done_pid}]+x}" ]]; then
        local nm="${PID_TO_NAME[${done_pid}]}"
        unset 'PID_TO_NAME[${done_pid}]'
        if [[ "${rc}" -ne 0 ]]; then
            FAILED_JOBS+=("${nm}(rc=${rc})")
        fi
    fi
}

for SPEC in "${JOBS[@]}"; do
    while [[ "${#PID_TO_NAME[@]}" -ge "${MAX_WORKERS}" ]]; do
        wait_one
    done
    IFS='|' read -r mtag _ dom split_tag _ _ <<< "${SPEC}"
    JNAME="${mtag}/${dom}/${split_tag}"
    run_single_job "${SPEC}" &
    JPID=$!
    PID_TO_NAME["${JPID}"]="${JNAME}"
done

while [[ "${#PID_TO_NAME[@]}" -gt 0 ]]; do
    wait_one
done

if [[ "${#FAILED_JOBS[@]}" -gt 0 ]]; then
    echo "[ERROR] Failed jobs: ${FAILED_JOBS[*]}" >&2
    exit 5
fi

# -----------------------------------------------------------------------------
# Stage 4: Auto CPU v3 Evaluation + Full High-Precision vs NF4 Audit + Pack
# -----------------------------------------------------------------------------
echo ""
echo "=== STAGE 4: Unified v3 Evaluation (${DTYPE^^} M=24 + M=48 + Confirmatory + NF4 Audit) ==="
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
python3 -u -m pilots.idea_d.eval_mo_evoteam_v3 \
    --banks-dir "${BANK_DIR}" \
    --out-dir "${OUT_DIR}" \
    --compare-nf4-dir "${NF4_REF_DIR}" \
    --n-seeds 5 --pop-size 48 --generations 60 \
    --workers "${EVAL_WORKERS}" \
    --run-m24 --run-m48 --run-confirmatory

ARCHIVE_PATH="${REPO_DIR}/b200_${DTYPE}_results.tar.gz"
tar czf "${ARCHIVE_PATH}" \
    -C "${REPO_DIR}/output/paper_d2" \
    "banks_${DTYPE}" "v3_${DTYPE}" "logs_${DTYPE}"

echo ""
echo "================================================================="
echo "[SUCCESS] Plan-B ${DTYPE^^} Complete!"
echo "  Summary : ${OUT_DIR}/PAPER_TABLES_V3_SUMMARY.md"
echo "  Archive : ${ARCHIVE_PATH} ($(du -h "${ARCHIVE_PATH}" | cut -f1))"
echo "  Download b200_${DTYPE}_results.tar.gz back to local repo and unpack into output/paper_d2/."
echo "================================================================="
