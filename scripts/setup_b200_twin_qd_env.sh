#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# One-Time Isolated Setup for Paper 2 (Twin-QD / DINO-WM) on B200
#   - Creates a SEPARATE venv inheriting B200 Blackwell torch from diffu_venv
#     WITHOUT modifying or touching diffu_venv!
#   - Clones gaoyuezhou/dino_wm into third_party/dino_wm
#   - Downloads (or unpacks OUTPUTS_ZIP) DINO-WM checkpoints into data_cache/
#   - Pre-fetches dinov2_vits14 into torch hub cache (prevents parallel races)
#   - Respects HTTP_PROXY / HTTPS_PROXY if set in the shell
# =============================================================================

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_DIR}"

DIFFU_VENV="${DIFFU_VENV:-/workspace/storage-shared/nlp/users/phuctd8/temp/diffu_venv}"
JEPA_VENV="${JEPA_VENV:-/workspace/storage-shared/nlp/users/phuctd8/temp/jepa_b200_venv}"
OUTPUTS_ZIP="${OUTPUTS_ZIP:-}"
DINO_WM_DIR="${DINO_WM_DIR:-${REPO_DIR}/third_party/dino_wm}"
CKPT_BASE="${REPO_DIR}/data_cache/dino_wm/checkpoints"
LOCAL_TORCH_HOME="${REPO_DIR}/data_cache/dino_wm/torch_home"

if [[ -d "${LOCAL_TORCH_HOME}/hub/facebookresearch_dinov2_main" ]]; then
    export TORCH_HOME="${LOCAL_TORCH_HOME}"
fi

echo "================================================================="
echo "[TWIN-QD B200 SETUP] Started $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "  REPO_DIR   = ${REPO_DIR}"
echo "  DIFFU_VENV = ${DIFFU_VENV} (READ-ONLY — never mutated!)"
echo "  JEPA_VENV  = ${JEPA_VENV}"
echo "  DINO_WM    = ${DINO_WM_DIR}"
echo "================================================================="

if [[ ! -x "${DIFFU_VENV}/bin/python3" ]]; then
    echo "[ERROR] DIFFU_VENV not found at ${DIFFU_VENV}" >&2
    exit 2
fi

if [[ ! -x "${JEPA_VENV}/bin/python3" ]]; then
    echo "[SETUP] Creating isolated venv with --system-site-packages from ${DIFFU_VENV}..."
    "${DIFFU_VENV}/bin/python3" -m venv --system-site-packages "${JEPA_VENV}"
else
    echo "[SETUP] Reusing existing ${JEPA_VENV}"
fi

PY="${JEPA_VENV}/bin/python3"
PIP="${JEPA_VENV}/bin/pip"

echo "[SETUP] Installing lightweight Twin-QD dependencies into ${JEPA_VENV} (leaving diffu_venv untouched)..."
"${PIP}" install --upgrade pip >/dev/null
"${PIP}" install \
    "pymunk==6.8.0" \
    "pygame==2.6.1" \
    "shapely>=2.0" \
    "cma>=4.0" \
    "ribs>=0.8.0" \
    "hydra-core>=1.3" \
    "omegaconf>=2.3" \
    "timm>=1.0" \
    "gym==0.26.2" \
    "einops>=0.8" \
    "pytest>=8.0"

# Install torchvision WITHOUT touching torch (preserves Blackwell torch 2.15+cu132!)
if ! "${PY}" -c "import torchvision" >/dev/null 2>&1; then
    echo "[SETUP] Installing torchvision (--no-deps) to preserve B200 torch..."
    "${PIP}" install --no-deps torchvision
fi

"${PY}" - <<'PY'
import torch, torchvision, pymunk, pygame, shapely, cma, ribs, hydra, timm, gym
print(f"[ENV OK] torch={torch.__version__} cuda={torch.cuda.is_available()} torchvision={torchvision.__version__} pymunk={pymunk.version} ribs={ribs.__version__}")
PY

# Clone dino_wm if absent
if [[ ! -d "${DINO_WM_DIR}/env/pusht" ]]; then
    echo "[SETUP] Cloning gaoyuezhou/dino_wm -> ${DINO_WM_DIR}..."
    mkdir -p "$(dirname "${DINO_WM_DIR}")"
    if ! git clone --depth 1 https://github.com/gaoyuezhou/dino_wm.git "${DINO_WM_DIR}"; then
        echo "" >&2
        echo "[ERROR] Cannot reach github.com to clone dino_wm." >&2
        echo "  Offline fix: upload twin_qd_pusht_offline_assets.tar.gz to ${REPO_DIR} and run:" >&2
        echo "    tar -xzf twin_qd_pusht_offline_assets.tar.gz -C ${REPO_DIR}" >&2
        echo "  then re-run: bash scripts/setup_b200_twin_qd_env.sh" >&2
        exit 4
    fi
else
    echo "[SETUP] Reusing existing ${DINO_WM_DIR}"
fi

# Resolve DINO-WM checkpoints
mkdir -p "${CKPT_BASE}"
if [[ ! -f "${CKPT_BASE}/outputs/pusht/checkpoints/model_latest.pth" ]]; then
    if [[ -n "${OUTPUTS_ZIP}" && -f "${OUTPUTS_ZIP}" ]]; then
        echo "[SETUP] Extracting user-provided OUTPUTS_ZIP=${OUTPUTS_ZIP}..."
        unzip -o "${OUTPUTS_ZIP}" -d "${CKPT_BASE}"
    elif [[ -f "${CKPT_BASE}/outputs.zip" ]]; then
        echo "[SETUP] Extracting cached ${CKPT_BASE}/outputs.zip..."
        unzip -o "${CKPT_BASE}/outputs.zip" -d "${CKPT_BASE}"
    else
        echo "[SETUP] Downloading DINO-WM checkpoints/outputs.zip (~910 MB) from OSF (bmw48)..."
        "${PY}" - "${CKPT_BASE}/outputs.zip" <<'PY'
import json, sys, urllib.request
from pathlib import Path

dest = Path(sys.argv[1])
api_url = "https://api.osf.io/v2/nodes/bmw48/files/osfstorage/?view_only=a56a296ce3b24cceaf408383a175ce28&page[size]=50"

def fetch_json(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))

def find_outputs_zip(url):
    data = fetch_json(url)
    for item in data.get("data", []):
        attrs = item.get("attributes", {})
        name = attrs.get("name", "")
        kind = attrs.get("kind", "")
        if kind == "file" and name == "outputs.zip":
            return item["links"]["download"]
        if kind == "folder" and name.lower() == "checkpoints":
            sub = item["relationships"]["files"]["links"]["related"]["href"]
            res = find_outputs_zip(sub)
            if res:
                return res
    nxt = data.get("links", {}).get("next")
    if nxt:
        return find_outputs_zip(nxt)
    return None

dl_url = find_outputs_zip(api_url)
if not dl_url:
    sys.exit("[ERROR] Could not locate checkpoints/outputs.zip on OSF bmw48. Download manually and pass OUTPUTS_ZIP=/path/to/outputs.zip")
print(f"[OSF] Downloading {dl_url} -> {dest}", flush=True)
urllib.request.urlretrieve(dl_url, dest)
print(f"[OSF] Saved {dest} ({dest.stat().st_size / (1024**2):.1f} MiB)", flush=True)
PY
        unzip -o "${CKPT_BASE}/outputs.zip" -d "${CKPT_BASE}"
    fi
fi

# Verify pusht checkpoint exists
test -f "${CKPT_BASE}/outputs/pusht/checkpoints/model_latest.pth"
test -f "${CKPT_BASE}/outputs/pusht/hydra.yaml"
echo "[SETUP] Push-T checkpoint OK: ${CKPT_BASE}/outputs/pusht/checkpoints/model_latest.pth"

# Pre-fetch dinov2_vits14 sequentially so parallel workers never race (offline-safe if cached!)
if [[ -d "${LOCAL_TORCH_HOME}/hub/facebookresearch_dinov2_main" && -f "${LOCAL_TORCH_HOME}/hub/checkpoints/dinov2_vits14_pretrain.pth" ]]; then
    echo "[SETUP] Offline dinov2_vits14 cache found at ${LOCAL_TORCH_HOME}/hub — verifying locally..."
    TORCH_HOME="${LOCAL_TORCH_HOME}" "${PY}" -c '
import torch
d = torch.hub.get_dir()
torch.hub.load(f"{d}/facebookresearch_dinov2_main", "dinov2_vits14", source="local", pretrained=True)
print("[DINOV2 LOCAL OK]")
'
else
    echo "[SETUP] Pre-fetching facebookresearch/dinov2 (dinov2_vits14)..."
    "${PY}" -c 'import torch; torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", pretrained=True); print("[DINOV2 OK]")'
fi

echo "[SETUP] Running Push-T unit & parity verification..."
SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy \
PYTHONPATH="${REPO_DIR}/src" DINO_WM_DIR="${DINO_WM_DIR}" DINO_WM_CKPT_ROOT="${CKPT_BASE}/outputs" \
"${JEPA_VENV}/bin/pytest" -v "${REPO_DIR}/tests/test_twin_qd.py" -k "not wall"

echo "================================================================="
echo "[SUCCESS] Twin-QD B200 environment ready! Run:"
echo "  JEPA_VENV=${JEPA_VENV} bash scripts/run_b200_twin_qd_mps.sh"
echo "================================================================="
