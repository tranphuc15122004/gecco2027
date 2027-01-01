#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# Atomic offline DINO-WM asset packer with SHA-256 checksum (excludes .git!)
# =============================================================================

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_DIR}"

mkdir -p dist
ARCHIVE="${REPO_DIR}/dist/lndi_b200_offline_assets.tar.gz"
TMP_ARCH="${ARCHIVE}.tmp.$$"

ITEMS=(
    "third_party/dino_wm"
    "data_cache/dino_wm/checkpoints/outputs/pusht"
    "data_cache/dino_wm/checkpoints/outputs/wall_single"
    "data_cache/dino_wm/checkpoints/outputs/point_maze"
    "data_cache/dino_wm/datasets/wall_single/actions.pth"
    "data_cache/dino_wm/datasets/wall_single/states.pth"
    "data_cache/dino_wm/torch_home"
)

for it in "${ITEMS[@]}"; do
    if [[ ! -e "${it}" ]]; then
        echo "[ERROR] Missing required asset: ${it}" >&2
        exit 2
    fi
done

echo "[PACK] Creating ${ARCHIVE} (excluding .git and __pycache__)..."
tar --exclude='.git' --exclude='__pycache__' --exclude='*.pyc' -czf "${TMP_ARCH}" "${ITEMS[@]}"
mv -f "${TMP_ARCH}" "${ARCHIVE}"
(cd "${REPO_DIR}/dist" && sha256sum "$(basename "${ARCHIVE}")" > "$(basename "${ARCHIVE}").sha256")
echo "[DONE] Packed ${ARCHIVE} ($(du -h "${ARCHIVE}" | cut -f1))"
cat "${ARCHIVE}.sha256"
