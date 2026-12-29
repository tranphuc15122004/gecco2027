#!/usr/bin/env bash
set -u

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="${REPO_DIR}/output/paper_d2/logs"
DRIVER_PY="${REPO_DIR}/scripts/colab_driver_dream_domain.py"
TAR_LOCAL="${LOG_DIR}/pilots_src_paper.tar.gz"
SESSION="paper_d2_dream"
SESSION_ACTIVE=0
CURRENT_DOM=""
GSM8K_LEN="${GSM8K_LEN:-128}"
GSM8K_STEPS="${GSM8K_STEPS:-32}"
N_TASKS="${N_TASKS:-50}"
OSE_DRAWS="${OSE_DRAWS:-12}"

mkdir -p "${REPO_DIR}/output/paper_d2/banks" "${REPO_DIR}/output/paper_d2/r2_cal" "${REPO_DIR}/output/cache" "${LOG_DIR}"

exec > >(tee -a "${LOG_DIR}/dream_colab.log") 2>&1

echo ""
echo "================================================================"
echo "[DREAM COLAB] Started at $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
echo "[DREAM COLAB] REPO_DIR=${REPO_DIR} SESSION=${SESSION}"
echo "================================================================"

cleanup() {
    local orig_rc=$?
    echo ""
    echo "=== CLEANUP (orig_rc=${orig_rc}) at $(date -u '+%Y-%m-%dT%H:%M:%SZ') ==="
    if [[ "${SESSION_ACTIVE}" -eq 1 ]]; then
        colab download -s "${SESSION}" /content/work/dream_paper_colab.log "${LOG_DIR}/dream_paper_colab_remote.log" || true
        if [[ -n "${CURRENT_DOM}" ]]; then
            echo "[CLEANUP] Salvaging partial sqlite cache for domain=${CURRENT_DOM}..."
            colab download -s "${SESSION}" "/content/work/output/cache/paper_d2_dream_${CURRENT_DOM}.sqlite" "${REPO_DIR}/output/cache/paper_d2_dream_${CURRENT_DOM}.sqlite" || true
            colab download -s "${SESSION}" "/content/work/output/cache/paper_d2_dream_${CURRENT_DOM}.sqlite-wal" "${REPO_DIR}/output/cache/paper_d2_dream_${CURRENT_DOM}.sqlite-wal" || true
        fi
        colab stop -s "${SESSION}" || true
    fi
    colab sessions || true
    colab usage || true
    exit "${orig_rc}"
}
trap cleanup EXIT INT TERM

try_allocate_tier() {
    local gpu="$1"
    local max_tries="$2"
    local sleep_s="$3"
    for ((i=1; i<=max_tries; i++)); do
        echo "[ALLOC] ${gpu} attempt ${i}/${max_tries}..."
        local out
        out="$(COLAB_CLI_ASSIGN_RETRIES=0 timeout 45 colab new -s "${SESSION}" --gpu "${gpu}" 2>&1)"
        local rc=$?
        echo "${out}"
        if [[ "${rc}" -eq 0 ]]; then
            SESSION_ACTIVE=1
            echo "[ALLOC] SUCCESS on ${gpu}"
            return 0
        fi
        local sess_out
        sess_out="$(colab sessions 2>&1 || true)"
        if echo "${sess_out}" | grep -q "${SESSION}"; then
            SESSION_ACTIVE=1
            echo "[ALLOC] ORPHAN GUARD: reusing ${SESSION}"
            return 0
        fi
        if echo "${out}" | grep -qE "\b(401|429)\b|UNAUTHENTICATED"; then
            return 3
        fi
        if echo "${out}" | grep -qE "\b403\b|PERMISSION_DENIED"; then
            return 1
        fi
        if [[ "${i}" -lt "${max_tries}" ]]; then sleep "${sleep_s}"; fi
    done
    return 1
}

colab sessions || true
colab usage || true
try_allocate_tier "A100" 1 3 || true
if [[ "${SESSION_ACTIVE}" -eq 0 ]]; then try_allocate_tier "L4" 1 3 || true; fi
if [[ "${SESSION_ACTIVE}" -eq 0 ]]; then try_allocate_tier "T4" 3 4 || true; fi
if [[ "${SESSION_ACTIVE}" -eq 0 ]]; then
    echo "[ALLOC] FAILED across A100, L4, T4."
    exit 20
fi

tar czf "${TAR_LOCAL}" -C "${REPO_DIR}" src/pilots
colab upload -s "${SESSION}" "${TAR_LOCAL}" /content/pilots_src_paper.tar.gz || exit 30

echo "=== REMOTE SETUP ==="
colab exec -s "${SESSION}" --timeout 0 --env "SETUP_ONLY=1" --env "DOMAIN=setup" -f "${DRIVER_PY}" || exit 31

for DOM in sudoku_hard countdown3 gsm8k; do
    LOCAL_BANK="${REPO_DIR}/output/paper_d2/banks/bank_dream_${DOM}.json"
    if [[ -f "${LOCAL_BANK}" ]]; then
        echo "[SKIP] ${LOCAL_BANK} already exists."
        continue
    fi
    CURRENT_DOM="${DOM}"
    LOCAL_SQLITE="${REPO_DIR}/output/cache/paper_d2_dream_${DOM}.sqlite"
    if [[ -s "${LOCAL_SQLITE}" ]]; then
        echo "[RESUME] Uploading partial local cache ${LOCAL_SQLITE}..."
        colab upload -s "${SESSION}" "${LOCAL_SQLITE}" "/content/work/output/cache/paper_d2_dream_${DOM}.sqlite" || true
    fi
    GL=64
    GS=20
    if [[ "${DOM}" == "gsm8k" ]]; then
        GL="${GSM8K_LEN}"
        GS="${GSM8K_STEPS}"
    fi
    echo "=== DREAM DOMAIN: ${DOM} (N=${N_TASKS}, L=${GL}, T=${GS}, OSE=${OSE_DRAWS}) [$(date -u '+%H:%M:%SZ')] ==="
    colab exec -s "${SESSION}" --timeout 0 \
        --env "SETUP_ONLY=0" \
        --env "DOMAIN=${DOM}" \
        --env "N_TASKS=${N_TASKS}" \
        --env "GEN_LEN=${GL}" \
        --env "GEN_STEPS=${GS}" \
        --env "OSE_DRAWS=${OSE_DRAWS}" \
        -f "${DRIVER_PY}"
    DOM_RC=$?
    echo "=== DOWNLOADING ARTIFACTS FOR ${DOM} (rc=${DOM_RC}) ==="
    colab download -s "${SESSION}" "/content/work/output/paper_d2/banks/bank_dream_${DOM}.json" "${LOCAL_BANK}" || true
    colab download -s "${SESSION}" "/content/work/output/cache/paper_d2_dream_${DOM}.sqlite" "${LOCAL_SQLITE}" || true
    if [[ "${DOM}" == "gsm8k" ]]; then
        colab download -s "${SESSION}" "/content/work/output/paper_d2/r2_cal/r2_cal_gsm8k.json" "${REPO_DIR}/output/paper_d2/r2_cal/r2_cal_dream_gsm8k.json" || true
    fi
    if [[ "${DOM_RC}" -ne 0 ]]; then
        echo "ABORT: domain ${DOM} exited with rc=${DOM_RC}"
        exit "${DOM_RC}"
    fi
    CURRENT_DOM=""
done

echo "=== ALL 3 DREAM DOMAINS COMPLETE at $(date -u '+%Y-%m-%dT%H:%M:%SZ') ==="
bash "${REPO_DIR}/scripts/maybe_run_paper_d2_eval.sh"
exit 0
