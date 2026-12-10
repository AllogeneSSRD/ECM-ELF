#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
arch=75
ptx=75
backends=ntt
jobs=${ECM_BUILD_JOBS:-8}
build_container="$repo/build_dev"
build_root="$build_container/linux"
out="$repo/release"
upstream="$repo/.refactor/gmp-ecm"
skip_build=false
skip_package=false
while [[ $# -gt 0 ]]; do
    case "$1" in
        --arch) arch=$2; shift ;;
        --ptx-arch) ptx=$2; shift ;;
        --backends) backends=$2; shift ;;
        --jobs) jobs=$2; shift ;;
        --build-root) build_root=$2; shift ;;
        --out) out=$2; shift ;;
        --libecm-source) upstream=$2; shift ;;
        --skip-build) skip_build=true ;;
        --skip-package) skip_package=true ;;
        -h|--help)
            echo "Usage: bash $0 [--arch 75] [--ptx-arch 75|none] [--backends ntt|all] [--jobs 8]"
            echo "    [--build-root DIR] [--out DIR] [--libecm-source DIR] [--skip-build] [--skip-package]"
            exit 0 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
    shift
done
if [[ $(uname -s) != Linux || $(uname -m) != x86_64 ||
      ! $arch =~ ^[0-9]+$ || ! $ptx =~ ^([0-9]+|none)$ ||
      ! $jobs =~ ^([1-9]|[1-5][0-9]|6[0-4])$ ]]; then
    echo "Use Linux x86-64 with numeric CUDA architectures and 1–64 jobs." >&2
    exit 2
fi
case "$backends" in
    ntt) full=OFF; profile_suffix=-ntt ;;
    all) full=ON; profile_suffix= ;;
    *) echo "Use --backends ntt or --backends all." >&2; exit 2 ;;
esac
nvcc=$(realpath -- "${ECM_NVCC:-/usr/local/cuda/bin/nvcc}")
toolkit=$("$nvcc" --version | sed -nE 's/.*release ([0-9]+\.[0-9]+),.*/\1/p')
[[ $toolkit ]] || { echo "Cannot identify Linux nvcc: $nvcc" >&2; exit 2; }
"$nvcc" --list-gpu-code | grep -Fx "sm_$arch"
ptx_arg=
if [[ $ptx != none ]]; then
    "$nvcc" --list-gpu-arch | grep -Fx "compute_$ptx"
    ptx_arg=$ptx
fi

profile="cu$toolkit-sm$arch-ptx$ptx$profile_suffix"
build_root=$(realpath -m -- "$build_root")
out=$(realpath -m -- "$out")
if [[ $build_root == "$repo" || $out == "$repo" || $out/ == "$build_root/"* || $build_root/ == "$out/"* ||
      $build_root/ == "$repo/build_local/"* ||
      $build_root/ == "$repo/.git/"* || $out/ == "$repo/.git/"* ]]; then
    echo "Use separate build and output directories." >&2
    exit 2
fi
if [[ $build_root/ == "$repo/"* ]] &&
   [[ $(git -C "$repo" ls-files -- "${build_root#"$repo/"}") ]]; then
    echo "Build root contains tracked repository files: $build_root" >&2
    exit 2
fi
build="$build_root/$profile"
build_directories=("$build_root" "$build")
if [[ $build_root == "$build_container/"* ]]; then
    build_directories=("$build_container" "${build_directories[@]}")
fi
for directory in "${build_directories[@]}"; do
    mkdir -p -- "$directory"
    printf '*\n' > "$directory/.gitignore"
done
exec 9>"$build/.release.lock"
flock -n 9 || { echo "Release profile already in use: $build" >&2; exit 1; }
cd -- "$repo"

multiarch=$(/usr/bin/gcc -print-multiarch)
gmp_include="/usr/include/$multiarch"
system_lib="/usr/lib/$multiarch"
gmp="$system_lib/libgmp.so"
for dependency in "$gmp_include/gmp.h" "$gmp" "$system_lib"/lib{ssl,crypto,OpenCL}.so; do
    [[ -f $dependency ]] || { echo "Missing Ubuntu development dependency: $dependency" >&2; exit 1; }
done
libecm_inputs() {
    printf '%s\0' "$1/source.tar" "$1/build/.libs/libecm.a"
    find "$1/source" "$1/build" -type f -name '*.h' -print0 | sort -z
}

prepare_libecm() {
    local revision dependency_key dep tool path
    local -a dependency_inputs inputs
    upstream=$(realpath -- "$upstream")
    revision=$(git -C "$upstream" rev-parse --verify HEAD)
    dependency_inputs=("$gmp_include/gmp.h" "$gmp" /usr/bin/gcc)
    for tool in cc1 as ld; do
        path=$(/usr/bin/gcc "-print-prog-name=$tool")
        dependency_inputs+=("$(command -v "$path")")
    done
    dependency_key=$( { printf '%s\n' "$revision" libecm-headers-v2; sha256sum "${dependency_inputs[@]}"; } |
        sha256sum | cut -d ' ' -f1 )
    dep="$build/libecm-$dependency_key"
    if (cd -- "$dep" 2>/dev/null && sha256sum --status --check verified.sha256); then
        generation="$dep/$(head -n1 "$dep/verified.sha256" | cut -d ' ' -f3 | cut -d / -f1)"
        return
    fi
    if $skip_build; then
        echo "No verified GMP-ECM dependency for $profile" >&2
        exit 1
    fi
    mkdir -p -- "$dep"
    printf '*\n' > "$dep/.gitignore"
    # Stage the clean Git revision in a new directory after any failed verification.
    generation=$(mktemp -d "$dep/generation.XXXXXXXX")
    mkdir -p -- "$generation/source" "$generation/build"
    git -C "$upstream" archive "$revision" > "$generation/source.tar"
    tar -xf "$generation/source.tar" -C "$generation/source"
    (cd -- "$generation/source" && autoreconf -fi)
    (cd -- "$generation/build" && ../source/configure \
        --enable-openmp --disable-asm-redc --enable-static --disable-shared \
        --with-gmp-include="$gmp_include" --with-gmp-lib="$system_lib" CC=/usr/bin/gcc CFLAGS=-O2)
    make -C "$generation/build" -j "$jobs" libecm.la
    (cd -- "$dep" && mapfile -d '' -t inputs < <(libecm_inputs "${generation#"$dep/"}") &&
        sha256sum "${inputs[@]}" > verified.sha256.tmp &&
        mv -- verified.sha256.tmp verified.sha256)
}

libecm_options=()
libecm_files=()
source_option=()
if [[ $full == ON ]]; then
    prepare_libecm
    libecm_options=(-DECM_LIBECM_SOURCE_DIR="$generation/source" -DECM_LIBECM_BUILD_DIR="$generation/build")
    mapfile -d '' -t libecm_files < <(libecm_inputs "$generation")
    source_option=(--libecm-source "$generation/source.tar")
fi

if ! $skip_build; then
    cmake -S "$repo" -B "$build" -G "Unix Makefiles" \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DCMAKE_SKIP_RPATH=ON \
        -DCMAKE_C_COMPILER=/usr/bin/gcc -DCMAKE_CXX_COMPILER=/usr/bin/g++ \
        -DCMAKE_CUDA_COMPILER="$nvcc" -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++ \
        -DECM_ENABLE_CUDA=ON -DECM_CUDA_ARCHITECTURES="$arch" -DECM_TIERS= \
        -DECM_CUDA_EMBED_PTX=OFF -DECM_CUDA_PTX_ARCH="$ptx_arg" -DECM_CUDA_COMPRESS=ON \
        -DECM_CUDA_STAGE1_BACKENDS="$backends" -DECM_CUDA_FULL_BUILD="$full" -DECM_CUDA_ENABLE_PRAC="$full" \
        -DECM_BUILD_GUI=OFF -DECM_BUILD_GUI_V2=OFF -DECM_BUILD_TOOLS=OFF \
        -DECM_BUILD_CPU_STAGE2="$full" -DECM_OPENCL_PORTABLE_RESOURCES="$full" \
        -DGMP_INCLUDE_DIR="$gmp_include" -DGMP_LIBRARY="$gmp" \
        "${libecm_options[@]}"
    cmake --build "$build" --target ecm_prpll_bundle
fi
verify=(--build "$build" --nvcc "$nvcc" --jobs "$jobs" --backends "$backends")
for path in "$gmp" "${libecm_files[@]}"; do
    verify+=(--input "$path")
done
if $skip_build; then verify+=(--skip-build); fi
python3 tools/build/internal/verified_linux_build.py "${verify[@]}"
if ! $skip_package; then
    python3 tools/packaging/package_release_linux.py --build "$build" --out "$out" \
        --nvcc "$nvcc" --profile "$profile" --arch "$arch" --ptx-arch "$ptx" --backends "$backends" \
        "${source_option[@]}"
fi
