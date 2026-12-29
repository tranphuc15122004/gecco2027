#!/usr/bin/env bash
set -u

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="${REPO_DIR}/output/paper_d2/logs"
BANK_DIR="${REPO_DIR}/output/paper_d2/banks"
CACHE_DIR="${REPO_DIR}/output/cache"
OUT_V3="${REPO_DIR}/output/paper_d2/v3_final"

mkdir -p "${LOG_DIR}" "${BANK_DIR}" "${CACHE_DIR}" "${OUT_V3}"
exec > >(tee -a "${LOG_DIR}/v3_local_pipeline.log") 2>&1

echo ""
echo "================================================================"
echo "[V3 LOCAL PIPELINE] Started at $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
echo "================================================================"
cd "${REPO_DIR}" || exit 1

run_m48_domain() {
    local model_id="$1"
    local mtag="$2"
    local dom="$3"
    local out_json="${BANK_DIR}/bank_${mtag}_${dom}_m48.json"
    if [[ -f "${out_json}" ]]; then
        echo "[SKIP] ${out_json} already exists."
        return 0
    fi
    local gl=64; local gs=20
    if [[ "${dom}" == "gsm8k" ]]; then gl=128; gs=32; fi
    echo "=== LOCAL M48: ${mtag}/${dom} [$(date -u '+%H:%M:%SZ')] ==="
    PYTHONPATH=src PYTHONUNBUFFERED=1 HF_HUB_DISABLE_PROGRESS_BARS=1 python3 -u -m pilots.idea_d.extract_bank \
        --model "${model_id}" --dtype fp16 --load-in-4bit \
        --domain "${dom}" --n-tasks 50 --split-tag dev --bank-mode extended48 \
        --extra-baselines --extra-draws 4 \
        --gen-len "${gl}" --gen-steps "${gs}" --ose-draws 12 --ose-temp 0.35 --batch-size 4 \
        --cache-path "output/cache/paper_d2_${mtag}_${dom}.sqlite" \
        --out-dir output/paper_d2/banks
}

run_int8_domain() {
    local model_id="$1"
    local mtag="$2"
    local dom="$3"
    local out_json="${BANK_DIR}/bank_${mtag}_${dom}_int8.json"
    if [[ -f "${out_json}" ]]; then
        echo "[SKIP] ${out_json} already exists."
        return 0
    fi
    local gl=64; local gs=20
    if [[ "${dom}" == "gsm8k" ]]; then gl=128; gs=32; fi
    echo "=== LOCAL INT8 AUDIT: ${mtag}/${dom} (N=15, M=24, bs=2) [$(date -u '+%H:%M:%SZ')] ==="
    PYTHONPATH=src PYTHONUNBUFFERED=1 HF_HUB_DISABLE_PROGRESS_BARS=1 python3 -u -m pilots.idea_d.extract_bank \
        --model "${model_id}" --dtype fp16 --load-in-8bit \
        --domain "${dom}" --n-tasks 15 --split-tag dev --bank-mode factorial24 \
        --gen-len "${gl}" --gen-steps "${gs}" --ose-draws 4 --ose-temp 0.35 --batch-size 2 \
        --cache-path "output/cache/paper_d2_${mtag}_${dom}_int8.sqlite" \
        --out-dir output/paper_d2/banks
}

run_conf_domain() {
    local model_id="$1"
    local mtag="$2"
    local dom="$3"
    local out_json="${BANK_DIR}/bank_${mtag}_${dom}_conf.json"
    if [[ -f "${out_json}" ]]; then
        echo "[SKIP] ${out_json} already exists."
        return 0
    fi
    local gl=64; local gs=20
    if [[ "${dom}" == "gsm8k" ]]; then gl=128; gs=32; fi
    echo "=== LOCAL CONFIRMATORY (DISJOINT UNSEEN): ${mtag}/${dom} (N=50, M=24+extras) [$(date -u '+%H:%M:%SZ')] ==="
    PYTHONPATH=src PYTHONUNBUFFERED=1 HF_HUB_DISABLE_PROGRESS_BARS=1 python3 -u -m pilots.idea_d.extract_bank \
        --model "${model_id}" --dtype fp16 --load-in-4bit \
        --domain "${dom}" --n-tasks 50 --split-tag confirmatory --bank-mode factorial24 \
        --extra-baselines --extra-draws 4 \
        --gen-len "${gl}" --gen-steps "${gs}" --ose-draws 4 --ose-temp 0.35 --batch-size 4 \
        --cache-path "output/cache/paper_d2_${mtag}_${dom}_conf.sqlite" \
        --out-dir output/paper_d2/banks
}

# Stage A: LLaDA-8B M=48 + extra baselines (reuses existing cache!)
for DOM in sudoku_hard countdown3 gsm8k; do
    run_m48_domain "GSAI-ML/LLaDA-8B-Instruct" "llada" "${DOM}" || exit 1
done

# Stage B: Finish any Dream-7B M=48 domains not already downloaded from Colab (gsm8k always local!)
for DOM in sudoku_hard countdown3 gsm8k; do
    run_m48_domain "Dream-org/Dream-v0-Instruct-7B" "dream" "${DOM}" || exit 1
done

# Run M=48 v3 evaluation immediately once all 6 M=48 banks exist
echo "=== EVALUATING M=48 V3 [$(date -u '+%H:%M:%SZ')] ==="
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
PYTHONPATH=src PYTHONUNBUFFERED=1 python3 -u -m pilots.idea_d.eval_mo_evoteam_v3 \
    --banks-dir output/paper_d2/banks --out-dir output/paper_d2/v3_final \
    --n-seeds 5 --pop-size 48 --generations 60 --workers 10 --run-m24 --run-m48 || true

# Stage C: 8-bit INT8 Quantization Audit (N=15/domain = 45 shared tasks/model)
for DOM in sudoku_hard countdown3 gsm8k; do
    run_int8_domain "GSAI-ML/LLaDA-8B-Instruct" "llada" "${DOM}" || exit 1
done
for DOM in sudoku_hard countdown3 gsm8k; do
    run_int8_domain "Dream-org/Dream-v0-Instruct-7B" "dream" "${DOM}" || exit 1
done

# Stage D: Untouched Confirmatory Held-Out Test Set (N=50/domain = 150 brand-new prompts/model)
for DOM in sudoku_hard countdown3 gsm8k; do
    run_conf_domain "GSAI-ML/LLaDA-8B-Instruct" "llada" "${DOM}" || exit 1
done
for DOM in sudoku_hard countdown3 gsm8k; do
    run_conf_domain "Dream-org/Dream-v0-Instruct-7B" "dream" "${DOM}" || exit 1
done

# Final unified evaluation including confirmatory + INT8 audit
echo "=== FINAL V3 EVALUATION (M24 + M48 + CONFIRMATORY + INT8) [$(date -u '+%H:%M:%SZ')] ==="
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
PYTHONPATH=src PYTHONUNBUFFERED=1 python3 -u -m pilots.idea_d.eval_mo_evoteam_v3 \
    --banks-dir output/paper_d2/banks --out-dir output/paper_d2/v3_final \
    --n-seeds 5 --pop-size 48 --generations 60 --workers 10 \
    --run-m24 --run-m48 --run-confirmatory --run-quant-audit

echo "=== V3 LOCAL PIPELINE COMPLETE at $(date -u '+%Y-%m-%dT%H:%M:%SZ') ==="
exit 0
