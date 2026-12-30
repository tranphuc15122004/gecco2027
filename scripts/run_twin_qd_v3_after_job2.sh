#!/usr/bin/env bash
# Automatically run Paper 2 (Twin-QD) Push-T pilot_v3 ONLY after Job 2 (PID 1130508) exits and frees T4.
# Never touches `gecco_t4_queue` or `textsum`.

set -euo pipefail

REPO_DIR="/home/tuantb/gecco2027"
WAIT_PID="${1:-1130508}"
cd "${REPO_DIR}"
mkdir -p "${REPO_DIR}/output/twin_qd"

echo "[TWIN-QD-AFTER] Started $(date -u +%Y-%m-%dT%H:%M:%SZ) | waiting for Job 2 PID=${WAIT_PID}..."
if kill -0 "${WAIT_PID}" 2>/dev/null; then
  while kill -0 "${WAIT_PID}" 2>/dev/null; do
    sleep 30
  done
  echo "[TWIN-QD-AFTER] PID=${WAIT_PID} exited at $(date -u +%Y-%m-%dT%H:%M:%SZ). Waiting 10s for CUDA release..."
  sleep 10
else
  echo "[TWIN-QD-AFTER] PID=${WAIT_PID} is not running; proceeding after 5s..."
  sleep 5
fi

nvidia-smi --query-gpu=name,memory.used,memory.free,utilization.gpu --format=csv,noheader || true
echo "[TWIN-QD-AFTER] Starting Paper 2 (Twin-QD) Push-T pilot_v3 at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYTHONPATH="${REPO_DIR}/src" \
  "${REPO_DIR}/.venvs/jepa_venv/bin/python" "${REPO_DIR}/src/twin_qd/run_pilot.py" \
  --envs pusht --interactions-per-method 3200 --calib-pairs 1000 --setb-eps 40 \
  --m-rep 20 --n-anchors 4 --set-a-budget 2000 --n-p 4 --seed 2027 \
  --report-prefix pilot_v3 2>&1 | tee "${REPO_DIR}/output/twin_qd/pilot_v3_run.log"
rc=${PIPESTATUS[0]}
echo "[TWIN-QD-AFTER] Finished $(date -u +%Y-%m-%dT%H:%M:%SZ) | rc=${rc}"
exit "${rc}"
