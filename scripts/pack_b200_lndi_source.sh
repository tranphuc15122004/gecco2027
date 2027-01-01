#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# Atomic LNDI source bundle packer (includes untracked src/lndi_diag, tests, scripts, docs!)
# =============================================================================

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_DIR}"

mkdir -p dist
ARCHIVE="${REPO_DIR}/dist/lndi_b200_source_bundle.tar.gz"
TMP_ARCH="${ARCHIVE}.tmp.$$"

ITEMS=(
    "src/lndi_diag"
    "tests/test_lndi_diag.py"
    "scripts/setup_b200_lndi_env.sh"
    "scripts/pack_b200_lndi_assets.sh"
    "scripts/pack_b200_lndi_source.sh"
    "scripts/run_b200_lndi_4gpu.sh"
    "scripts/README_B200_LNDI_4GPU.md"
    "docs/papers/paper2_lndi_diagnostic"
)

for it in "${ITEMS[@]}"; do
    if [[ ! -e "${it}" ]]; then
        echo "[ERROR] Missing required source item: ${it}" >&2
        exit 2
    fi
done

echo "[PACK] Creating ${ARCHIVE}..."
tar --exclude='__pycache__' --exclude='*.pyc' -czf "${TMP_ARCH}" "${ITEMS[@]}"
mv -f "${TMP_ARCH}" "${ARCHIVE}"
(cd "${REPO_DIR}/dist" && sha256sum "$(basename "${ARCHIVE}")" > "$(basename "${ARCHIVE}").sha256")
echo "[DONE] Packed ${ARCHIVE} ($(du -h "${ARCHIVE}" | cut -f1))"
cat "${ARCHIVE}.sha256"
