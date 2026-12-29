#!/usr/bin/env bash
set -u

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="${REPO_DIR}/output/paper_d2/logs"
BANK_DIR="${REPO_DIR}/output/paper_d2/banks"
CACHE_DIR="${REPO_DIR}/output/cache"

mkdir -p "${BANK_DIR}" "${LOG_DIR}" "${CACHE_DIR}"

exec > >(tee -a "${LOG_DIR}/llada_local.log") 2>&1

echo ""
echo "================================================================"
echo "[LLADA LOCAL] Started at $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
echo "[LLADA LOCAL] REPO_DIR=${REPO_DIR}"
echo "================================================================"

cd "${REPO_DIR}" || exit 1

for DOM in sudoku_hard countdown3 gsm8k; do
    BANK_PATH="${BANK_DIR}/bank_llada_${DOM}.json"
    if [[ -f "${BANK_PATH}" ]]; then
        echo "[SKIP] ${BANK_PATH} already exists."
        continue
    fi
    GL=64
    GS=20
    if [[ "${DOM}" == "gsm8k" ]]; then
        GL=128
        GS=32
    fi
    echo "=== LOCAL T4 LLADA DOMAIN: ${DOM} (N=50, L=${GL}, T=${GS}, OSE=12) [$(date -u '+%H:%M:%SZ')] ==="
    PYTHONPATH=src PYTHONUNBUFFERED=1 HF_HUB_DISABLE_PROGRESS_BARS=1 python3 -u -m pilots.idea_d.extract_bank \
        --model GSAI-ML/LLaDA-8B-Instruct --dtype fp16 --load-in-4bit \
        --domain "${DOM}" --n-tasks 50 --gen-len "${GL}" --gen-steps "${GS}" \
        --ose-draws 12 --ose-temp 0.35 --batch-size 4 \
        --cache-path "output/cache/paper_d2_llada_${DOM}.sqlite" \
        --out-dir output/paper_d2/banks
    RC=$?
    if [[ "${RC}" -ne 0 ]]; then
        echo "[ABORT] LLaDA domain ${DOM} exited with rc=${RC} at $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
        exit "${RC}"
    fi
done

echo "=== ALL 3 LLADA DOMAINS COMPLETE at $(date -u '+%Y-%m-%dT%H:%M:%SZ') ==="
bash "${REPO_DIR}/scripts/maybe_run_paper_d2_eval.sh"
exit 0
