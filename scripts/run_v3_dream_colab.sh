#!/usr/bin/env bash
set -u

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="${REPO_DIR}/output/paper_d2/logs"
DRIVER_PY="${REPO_DIR}/scripts/colab_driver_dream_v3.py"
TAR_LOCAL="${LOG_DIR}/pilots_src_v3.tar.gz"
SESSION="paper_d2_dream"
SESSION_ACTIVE=0
CURRENT_DOM=""

mkdir -p "${REPO_DIR}/output/paper_d2/banks" "${REPO_DIR}/output/cache" "${LOG_DIR}"
exec > >(tee -a "${LOG_DIR}/dream_v3_colab.log") 2>&1

echo ""
echo "================================================================"
echo "[DREAM V3 COLAB] Started at $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
echo "================================================================"

cleanup() {
    local orig_rc=$?
    echo ""
    echo "=== CLEANUP (orig_rc=${orig_rc}) at $(date -u '+%Y-%m-%dT%H:%M:%SZ') ==="
    if [[ "${SESSION_ACTIVE}" -eq 1 ]]; then
        colab download -s "${SESSION}" /content/work/dream_v3_colab.log "${LOG_DIR}/dream_v3_colab_remote.log" || true
        if [[ -n "${CURRENT_DOM}" ]]; then
            echo "[CLEANUP] Salvaging sqlite cache for domain=${CURRENT_DOM}..."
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
        if [[ "${i}" -lt "${max_tries}" ]]; then sleep "${sleep_s}"; fi
    done
    return 1
}

colab sessions || true
colab usage || true
try_allocate_tier "T4" 3 4 || true
if [[ "${SESSION_ACTIVE}" -eq 0 ]]; then
    echo "[ALLOC] FAILED on T4. Local pipeline will handle Dream M=48 fallback."
    exit 20
fi

tar czf "${TAR_LOCAL}" -C "${REPO_DIR}" src/pilots
colab upload -s "${SESSION}" "${TAR_LOCAL}" /content/pilots_src_v3.tar.gz || exit 30

echo "=== REMOTE SETUP ==="
colab exec -s "${SESSION}" --timeout 0 --env "SETUP_ONLY=1" --env "DOMAIN=setup" -f "${DRIVER_PY}" || exit 31

for DOM in sudoku_hard countdown3; do
    LOCAL_BANK="${REPO_DIR}/output/paper_d2/banks/bank_dream_${DOM}_m48.json"
    if [[ -f "${LOCAL_BANK}" ]]; then
        echo "[SKIP] ${LOCAL_BANK} already exists."
        continue
    fi
    CURRENT_DOM="${DOM}"
    LOCAL_SQLITE="${REPO_DIR}/output/cache/paper_d2_dream_${DOM}.sqlite"
    if [[ -s "${LOCAL_SQLITE}" ]]; then
        echo "[RESUME] Checkpoint & uploading ${LOCAL_SQLITE}..."
        python3 -c "import sqlite3; c=sqlite3.connect('${LOCAL_SQLITE}'); c.execute('PRAGMA wal_checkpoint(TRUNCATE);'); c.close()" || true
        colab upload -s "${SESSION}" "${LOCAL_SQLITE}" "/content/work/output/cache/paper_d2_dream_${DOM}.sqlite" || true
    fi
    GL=64; GS=20
    if [[ "${DOM}" == "gsm8k" ]]; then GL=128; GS=32; fi
    echo "=== DREAM M48 DOMAIN: ${DOM} [$(date -u '+%H:%M:%SZ')] ==="
    colab exec -s "${SESSION}" --timeout 0 \
        --env "SETUP_ONLY=0" --env "DOMAIN=${DOM}" \
        --env "N_TASKS=50" --env "GEN_LEN=${GL}" --env "GEN_STEPS=${GS}" --env "OSE_DRAWS=12" \
        -f "${DRIVER_PY}"
    DOM_RC=$?
    echo "=== DOWNLOADING ARTIFACTS FOR ${DOM} (rc=${DOM_RC}) ==="
    colab download -s "${SESSION}" "/content/work/output/paper_d2/banks/bank_dream_${DOM}_m48.json" "${LOCAL_BANK}" || true
    colab download -s "${SESSION}" "/content/work/output/cache/paper_d2_dream_${DOM}.sqlite" "${LOCAL_SQLITE}" || true
    if [[ "${DOM_RC}" -ne 0 ]]; then
        echo "[WARN] Colab domain ${DOM} exited rc=${DOM_RC}; Local pipeline can resume."
        exit "${DOM_RC}"
    fi
    CURRENT_DOM=""
done

echo "=== COLAB DREAM M48 (SUDOKU+COUNTDOWN) COMPLETE at $(date -u '+%Y-%m-%dT%H:%M:%SZ') ==="
exit 0
