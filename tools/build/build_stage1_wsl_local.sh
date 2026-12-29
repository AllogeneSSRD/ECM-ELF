#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
arch=${1:-89}
if [[ $# -gt 1 || ! $arch =~ ^[0-9]+$ ]]; then
    echo "Usage: bash $0 [CUDA compute capability, e.g. 89]" >&2
    exit 2
fi
exec bash "$repo/tools/build/build_linux_local.sh" --component stage1 --arch "$arch" \
    --build-dir "$repo/build_local/linux/stage1-sm$arch"
