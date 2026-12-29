#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
upstream=${1:-"$repo/.refactor/gmp-ecm"}
if [[ $# -gt 1 ]]; then
    echo "Usage: bash $0 [path to a GMP-ECM Git checkout]" >&2
    exit 2
fi
exec bash "$repo/tools/build/build_linux_local.sh" --component stage2 --libecm-source "$upstream"
