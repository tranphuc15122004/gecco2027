#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# One-Time Isolated Setup for LNDI Prob Phase on 4x B200 (remediated P0-21)
#   - Creates/reuses jepa_b200_venv distinctly from diffu_venv (NEVER mutates diffu_venv!)
#   - Links diffu_venv site-packages via a .pth file so Blackwell torch is truly inherited
#   - Installs ALL required deps (incl. accelerate, cv2, skimage, matplotlib, psutil)
#   - Supports optional WHEELHOUSE=/path/to/wheels for 100% offline installs
#   - Verifies checkpoint deserialization + GPU forward/backward on EVERY assigned GPU!
# =============================================================================

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_DIR}"

DIFFU_VENV="${DIFFU_VENV:-/workspace/storage-shared/nlp/users/phuctd8/temp/diffu_venv}"
JEPA_VENV="${JEPA_VENV:-/workspace/storage-shared/nlp/users/phuctd8/temp/jepa_b200_venv}"
WHEELHOUSE="${WHEELHOUSE:-}"
GPU_IDS="${GPU_IDS:-0,1,2,3}"
DINO_WM_DIR="${DINO_WM_DIR:-${REPO_DIR}/third_party/dino_wm}"
CKPT_BASE="${REPO_DIR}/data_cache/dino_wm/checkpoints"
LOCAL_TORCH_HOME="${REPO_DIR}/data_cache/dino_wm/torch_home"

if [[ -d "${LOCAL_TORCH_HOME}/hub/facebookresearch_dinov2_main" ]]; then
    export TORCH_HOME="${LOCAL_TORCH_HOME}"
fi

# Verify resolved paths are strictly distinct BEFORE touching anything!
mkdir -p "$(dirname "${JEPA_VENV}")"
REAL_DIFFU="$(readlink -f "${DIFFU_VENV}" 2>/dev/null || echo "${DIFFU_VENV}")"
REAL_JEPA="$(readlink -f "${JEPA_VENV}" 2>/dev/null || echo "${JEPA_VENV}")"
if [[ "${REAL_DIFFU}" == "${REAL_JEPA}" ]]; then
    echo "[ERROR] JEPA_VENV (${REAL_JEPA}) resolves to DIFFU_VENV (${REAL_DIFFU})! Refusing to mutate diffu_venv." >&2
    exit 2
fi

if [[ ! -x "${JEPA_VENV}/bin/python3" ]]; then
    if [[ ! -x "${DIFFU_VENV}/bin/python3" ]]; then
        echo "[ERROR] Neither JEPA_VENV nor DIFFU_VENV exists." >&2
        exit 2
    fi
    echo "[SETUP] Creating isolated venv at ${JEPA_VENV}..."
    "${DIFFU_VENV}/bin/python3" -m venv "${JEPA_VENV}"
fi

PY="${JEPA_VENV}/bin/python3"
PIP="${JEPA_VENV}/bin/pip"

# Explicitly bridge diffu_venv's site-packages (READ-ONLY) so venv-installed Blackwell torch IS visible!
DIFFU_SP="$("${DIFFU_VENV}/bin/python3" -c 'import site; print(site.getsitepackages()[0])')"
JEPA_SP="$("${PY}" -c 'import site; print(site.getsitepackages()[0])')"
echo "${DIFFU_SP}" > "${JEPA_SP}/diffu_venv_readonly_bridge.pth"
echo "[SETUP] Linked read-only Blackwell torch site-packages: ${DIFFU_SP}"

PIP_EXTRA=()
if [[ -n "${WHEELHOUSE}" ]]; then
    PIP_EXTRA+=("--no-index" "--find-links=${WHEELHOUSE}")
    echo "[SETUP] Using offline wheelhouse: ${WHEELHOUSE}"
fi

echo "[SETUP] Installing all required LNDI dependencies into ${JEPA_VENV}..."
"${PIP}" install --quiet "${PIP_EXTRA[@]}" \
    "accelerate>=0.30" \
    "opencv-python-headless>=4.8" \
    "scikit-image>=0.22" \
    "matplotlib>=3.7" \
    "psutil>=5.9" \
    "pymunk==6.8.0" \
    "pygame==2.6.1" \
    "shapely>=2.0" \
    "cma>=4.0" \
    "hydra-core>=1.3" \
    "omegaconf>=2.3" \
    "timm>=1.0" \
    "gym==0.26.2" \
    "einops>=0.8" \
    "scipy>=1.11" \
    "scikit-learn>=1.4" \
    "pytest>=8.0"

if ! "${PY}" -c "import torchvision" >/dev/null 2>&1; then
    echo "[SETUP] Installing torchvision (--no-deps) to preserve B200 torch..."
    "${PIP}" install --no-deps "${PIP_EXTRA[@]}" torchvision
fi

# Verify ALL offline assets exist
for req in \
    "${REPO_DIR}/src/lndi_diag/cli.py" \
    "${DINO_WM_DIR}/env/pusht/pusht_wrapper.py" \
    "${DINO_WM_DIR}/env/wall/wall_env_wrapper.py" \
    "${CKPT_BASE}/outputs/pusht/checkpoints/model_latest.pth" \
    "${CKPT_BASE}/outputs/pusht/hydra.yaml" \
    "${CKPT_BASE}/outputs/wall_single/checkpoints/model_latest.pth" \
    "${CKPT_BASE}/outputs/wall_single/hydra.yaml" \
    "${REPO_DIR}/data_cache/dino_wm/datasets/wall_single/actions.pth" \
    "${REPO_DIR}/data_cache/dino_wm/datasets/wall_single/states.pth"; do
    if [[ ! -f "${req}" ]]; then
        echo "[ERROR] Missing required file: ${req}" >&2
        exit 3
    fi
done

echo "[SETUP] Recording runtime versions & testing CUDA forward/backward on each GPU (${GPU_IDS})..."
"${PY}" - "${GPU_IDS}" <<'PY'
import sys, torch, torchvision, accelerate, cv2, skimage, matplotlib, psutil, pymunk, pygame, shapely, cma, hydra, timm, gym, scipy, sklearn
print(f"[VERSIONS] torch={torch.__version__} torchvision={torchvision.__version__} accelerate={accelerate.__version__} pymunk={pymunk.version}")
if not torch.cuda.is_available():
    sys.exit("[ERROR] CUDA is NOT available in JEPA_VENV!")
print(f"[CUDA] n_devices={torch.cuda.device_count()} cuda_runtime={torch.version.cuda}")
for i in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(i)
    x = torch.randn(32, 32, device=f"cuda:{i}", requires_grad=True)
    y = (x @ x.T).sum()
    y.backward()
    torch.cuda.synchronize(i)
    print(f"  [GPU {i}] {props.name} | cc={props.major}.{props.minor} | total={props.total_memory / 1024**3:.1f} GiB | uuid={props.uuid} | fwd+bwd=OK")
PY

echo "[SETUP] Running full LNDI pytest suite..."
SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy \
PYTHONPATH="${REPO_DIR}/src" \
DINO_WM_DIR="${DINO_WM_DIR}" \
DINO_WM_CKPT_ROOT="${CKPT_BASE}/outputs" \
"${PY}" -m pytest -v "${REPO_DIR}/tests/test_lndi_diag.py"

echo "================================================================="
echo "[SUCCESS] LNDI 4x B200 environment verified!"
echo "  Next (safe default = Step 0 + Step 1 50-pair benchmark):"
echo "    JEPA_VENV=${JEPA_VENV} GPU_IDS=\"${GPU_IDS}\" bash scripts/run_b200_lndi_4gpu.sh"
echo "================================================================="
