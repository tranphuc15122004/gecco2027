#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BANK_DIR="${REPO_DIR}/output/paper_d2/banks"
OUT_DIR="${REPO_DIR}/output/paper_d2"
LOG_DIR="${OUT_DIR}/logs"
LOCK_FILE="${OUT_DIR}/.eval.lock"
RESULTS_JSON="${OUT_DIR}/full_results.json"

mkdir -p "${BANK_DIR}" "${LOG_DIR}"

exec 9>"${LOCK_FILE}"
if ! flock -n 9; then
    echo "[EVAL] Another process holds ${LOCK_FILE}; skipping duplicate eval."
    exit 0
fi

REQUIRED=(
    "${BANK_DIR}/bank_llada_sudoku_hard.json"
    "${BANK_DIR}/bank_llada_countdown3.json"
    "${BANK_DIR}/bank_llada_gsm8k.json"
    "${BANK_DIR}/bank_dream_sudoku_hard.json"
    "${BANK_DIR}/bank_dream_countdown3.json"
    "${BANK_DIR}/bank_dream_gsm8k.json"
)

present=0
missing=()
for f in "${REQUIRED[@]}"; do
    if [[ -f "${f}" ]]; then
        present=$((present + 1))
    else
        missing+=("$(basename "${f}")")
    fi
done

if [[ "${present}" -lt "${#REQUIRED[@]}" ]]; then
    echo "[EVAL] ${present}/${#REQUIRED[@]} banks ready; missing: ${missing[*]}. Skipping eval for now."
    exit 0
fi

if [[ -f "${RESULTS_JSON}" ]]; then
    echo "[EVAL] ${RESULTS_JSON} already exists; skipping auto-eval."
    exit 0
fi

echo "[EVAL] All 6/6 banks present! Running eval_mo_evoteam at $(date -u '+%Y-%m-%dT%H:%M:%SZ')..."
cd "${REPO_DIR}"
PYTHONPATH=src PYTHONUNBUFFERED=1 python3 -u -m pilots.idea_d.eval_mo_evoteam \
    --banks-dir output/paper_d2/banks \
    --out-dir output/paper_d2 \
    2>&1 | tee -a "${LOG_DIR}/eval_mo_evoteam.log"
echo "[EVAL] Completed eval_mo_evoteam at $(date -u '+%Y-%m-%dT%H:%M:%SZ')."
