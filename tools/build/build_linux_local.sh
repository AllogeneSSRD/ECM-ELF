#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
component=all
arch=89
jobs=${ECM_BUILD_JOBS:-6}
build=
upstream="$repo/.refactor/gmp-ecm"

usage() {
    echo "Usage: bash $0 [--component all|stage1|stage2] [--arch 89] [--jobs N]"
    echo '    [--build-dir DIR] [--libecm-source DIR]'
}

while (( $# )); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --component|--arch|--jobs|--build-dir|--libecm-source)
            if [[ $# -lt 2 || -z $2 || $2 == --* ]]; then
                echo "Missing value for $1" >&2
                exit 2
            fi
            case "$1" in
                --component) component=$2 ;;
                --arch) arch=$2 ;;
                --jobs) jobs=$2 ;;
                --build-dir) build=$2 ;;
                --libecm-source) upstream=$2 ;;
            esac
            shift 2 ;;
        *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

cuda=ON
cpu_stage2=ON
case "$component" in
    all) ;;
    stage1) cpu_stage2=OFF ;;
    stage2) cuda=OFF ;;
    *) echo 'Use --component all, stage1 or stage2.' >&2; exit 2 ;;
esac
if [[ $(uname -s) != Linux || $(uname -m) != x86_64 || ! $arch =~ ^[0-9]+$ || ! $jobs =~ ^[1-9][0-9]*$ ]]; then
    echo 'Use Linux x86-64, a numeric CUDA architecture and a positive job count.' >&2
    exit 2
fi

cuda_options=()
targets=()
programs=()
if [[ $cuda == ON ]]; then
    nvcc=${ECM_NVCC:-/usr/local/cuda/bin/nvcc}
    if [[ ! -x $nvcc ]]; then
        echo "Linux nvcc not found at $nvcc. Set ECM_NVCC to its full path." >&2
        exit 2
    fi
    nvcc=$(realpath -- "$nvcc")
    if ! "$nvcc" --list-gpu-code | grep -Fx "sm_$arch"; then
        echo "The CUDA compiler does not support sm_$arch: $nvcc" >&2
        exit 2
    fi
    cuda_options=(-DCMAKE_CUDA_COMPILER="$nvcc" -DECM_CUDA_ARCHITECTURES="$arch"
        -DECM_TIERS= -DECM_CUDA_EMBED_PTX=OFF -DECM_CUDA_PTX_ARCH= -DECM_CUDA_COMPRESS=ON
        -DECM_CUDA_STAGE1_BACKENDS=ntt-thread -DECM_CUDA_FULL_BUILD=OFF -DECM_CUDA_ENABLE_PRAC=OFF)
    targets+=(ecm ecm_cuda)
    programs+=(ecm ecm_cuda)
fi

local_build="$repo/build_local"
profile="sm$arch-ntt"
if [[ $component == stage2 ]]; then profile=stage2-cpu; fi
build=$(realpath -m -- "${build:-$local_build/linux/$profile}")
if [[ $repo/ == "$build/"* || $build/ == "$repo/.git/"* ]] ||
   { [[ $build == "$repo/"* ]] && [[ $(git -C "$repo" ls-files -- "${build#"$repo/"}") ]]; }; then
    echo "Choose a build directory outside source files: $build" >&2
    exit 2
fi
if [[ $build == "$local_build/"* ]]; then
    mkdir -p -- "$local_build"
    printf '*\n' > "$local_build/.gitignore"
fi
mkdir -p -- "$build"
printf '*\n' > "$build/.gitignore"
exec 9>"$build/.local-build.lock"
flock 9

libecm_options=()
if [[ $cpu_stage2 == ON ]]; then
    if [[ ! -f $upstream/configure.ac ]] || ! revision=$(git -C "$upstream" rev-parse --verify HEAD); then
        echo "GMP-ECM Git checkout not found at $upstream. Use --libecm-source DIR." >&2
        exit 2
    fi
    multiarch=$(cc -print-multiarch)
    gmp_include="/usr/include/$multiarch"
    gmp_lib="/usr/lib/$multiarch"
    if [[ ! -f $gmp_include/gmp.h || ! -f $gmp_lib/libgmp.so ]]; then
        echo "Install Ubuntu's native libgmp-dev package." >&2
        exit 2
    fi
    source_dir="$build/libecm-src-$revision"
    library_dir="$build/libecm-$revision"
    mkdir -p -- "$source_dir" "$library_dir"
    if [[ ! -f $library_dir/Makefile ]]; then
        # Preserve the upstream Git revision and its LF Autotools scripts.
        git -C "$upstream" archive "$revision" | tar -xf - -C "$source_dir"
        (cd -- "$source_dir" && autoreconf -fi)
        (cd -- "$library_dir" && "$source_dir/configure" \
            --enable-openmp --disable-asm-redc --enable-static --disable-shared \
            --with-gmp-include="$gmp_include" --with-gmp-lib="$gmp_lib" CFLAGS=-O2)
    fi
    make -C "$library_dir" -j "$jobs" libecm.la
    libecm_options=(-DGMP_INCLUDE_DIR="$gmp_include" -DGMP_LIBRARY="$gmp_lib/libgmp.so"
        -DECM_LIBECM_SOURCE_DIR="$source_dir" -DECM_LIBECM_BUILD_DIR="$library_dir")
    targets+=(ecm_cpu_stage2)
    programs+=(ecm_stage2)
fi

cmake -S "$repo" -B "$build" -G 'Unix Makefiles' -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
    -DECM_ENABLE_CUDA="$cuda" -DECM_BUILD_CPU_STAGE2="$cpu_stage2" \
    -DECM_BUILD_GUI=OFF -DECM_BUILD_GUI_V2=OFF -DECM_BUILD_GUI_V3=OFF \
    -DECM_BUILD_TOOLS=OFF -DECM_BUILD_TESTS=OFF -DECM_OPENCL_PORTABLE_RESOURCES=ON \
    "${cuda_options[@]}" "${libecm_options[@]}"
cmake --build "$build" --target "${targets[@]}" --parallel "$jobs"

for program in "${programs[@]}"; do
    "$build/$program" --version
    if [[ $program != ecm_stage2 ]]; then
        printf '%s\n' 'PRP=1,2,31,-1' 'PRP=1,2,29,-1,99,0,"233,1103"' | "$build/$program" prpcf --check
    fi
done
if [[ $component == all ]]; then
    "$build/ecm" stage2 --version
fi

if [[ ! -e $build/ecm.toml && ! -L $build/ecm.toml ]]; then
    (set -o noclobber; cat -- "$repo/config/ecm.cpu.default" > "$build/ecm.toml")
fi
if [[ ! -e $build/worktodo.txt && ! -L $build/worktodo.txt ]]; then
    (set -o noclobber; : > "$build/worktodo.txt")
fi
printf 'Linux local executables in %s\n' "$build"
