#!/usr/bin/env bash
# Unified sequential Tesla T4 experimental queue (single 15 GiB GPU — NEVER run concurrently!).
# Job 1: Paper 2 (Twin-QD) Push-T pilot_v3 (~3.3h)
# Job 2: Paper 1 (Alibi-GP) Gate 1 Mechanism Screen on LLaDA-8B-Instruct NF4 (~5.5h)
# Note: NEVER touches the `textsum` tmux session or `Set C` / `confirmation` splits.

set -euo pipefail

REPO_DIR="/home/tuantb/gecco2027"
cd "${REPO_DIR}"
mkdir -p "${REPO_DIR}/output/twin_qd" "${REPO_DIR}/output/alibi_gp"

echo "================================================================="
echo "[GECCO-T4-QUEUE] Started $(date -u +%Y-%m-%dT%H:%M:%SZ)"
nvidia-smi --query-gpu=name,memory.used,memory.free,utilization.gpu --format=csv,noheader || true
echo "================================================================="

rc1=0
rc2=0

echo ""
echo "[JOB 1/2 START $(date -u +%Y-%m-%dT%H:%M:%SZ)] Paper 2 (Twin-QD) Push-T pilot_v3"
set +e
SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYTHONPATH="${REPO_DIR}/src" \
  "${REPO_DIR}/.venvs/jepa_venv/bin/python" "${REPO_DIR}/src/twin_qd/run_pilot.py" \
  --envs pusht --interactions-per-method 3200 --calib-pairs 1000 --setb-eps 40 \
  --m-rep 20 --n-anchors 4 --set-a-budget 2000 --n-p 4 --seed 2027 \
  --report-prefix pilot_v3 2>&1 | tee "${REPO_DIR}/output/twin_qd/pilot_v3_run.log"
rc1=${PIPESTATUS[0]}
set -e
echo "[JOB 1/2 END   $(date -u +%Y-%m-%dT%H:%M:%SZ)] rc1=${rc1}"
nvidia-smi --query-gpu=name,memory.used,memory.free,utilization.gpu --format=csv,noheader || true

sleep 5

echo ""
echo "[JOB 2/2 START $(date -u +%Y-%m-%dT%H:%M:%SZ)] Paper 1 (Alibi-GP) Gate 1 Mechanism Screen (LLaDA-8B NF4)"
set +e
PYTHONPATH="${REPO_DIR}/src" python3 -m alibi_gp.mechanism \
  --domains gsm8k countdown4 math --n-per-domain 15 --max-scan 120 --s-rep 16 \
  --gen-len 128 --draft-steps 32 --repair-steps 12 --batch-size 8 --seed 2027 \
  --out-prefix gate1_mech_llada_t4 2>&1 | tee "${REPO_DIR}/output/alibi_gp/gate1_mech_llada_t4.log"
rc2=${PIPESTATUS[0]}
set -e
echo "[JOB 2/2 END   $(date -u +%Y-%m-%dT%H:%M:%SZ)] rc2=${rc2}"

echo "================================================================="
echo "[GECCO-T4-QUEUE] Finished $(date -u +%Y-%m-%dT%H:%M:%SZ) | rc1=${rc1} | rc2=${rc2}"
echo "================================================================="
exit $(( rc1 != 0 ? rc1 : rc2 ))
