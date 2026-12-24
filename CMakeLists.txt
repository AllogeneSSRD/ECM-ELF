cmake_minimum_required(VERSION 3.20)
include("${CMAKE_CURRENT_SOURCE_DIR}/tools/build/internal/stage1_tiers.cmake")
set(ECM_TIERS "" CACHE STRING "comma-separated Stage1 widths (empty = all)")
ecm_stage1_normalize_tiers("${ECM_TIERS}" _ecm_normalized_tiers)
set(ECM_TIERS "${_ecm_normalized_tiers}" CACHE STRING "comma-separated Stage1 widths (empty = all)" FORCE)
project(main)
include("${CMAKE_SOURCE_DIR}/tools/build/internal/resource_layout.cmake")
include("${CMAKE_CURRENT_SOURCE_DIR}/tools/build/internal/nmake_host_dependencies.cmake")

# Config source, generated bindings, templates and reference must agree.
# This native hash guard avoids a Python dependency for ordinary builds.
include(${CMAKE_CURRENT_SOURCE_DIR}/tools/build/internal/check_ecm_config.cmake)
add_custom_target(ecm_config_check ALL
    COMMAND ${CMAKE_COMMAND} "-DECM_CONFIG_ROOT=${CMAKE_CURRENT_SOURCE_DIR}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/tools/build/internal/check_ecm_config.cmake"
    COMMENT "Checking generated ECM configuration")

# The banner, results, tuning and PrimeNet identities share the public version.
set_property(SOURCE src/main.cpp src/application/stage1/driver.cpp src/application/stage1/queue.cpp src/io/results.cpp src/cuda/stage1/ntt/tune.cpp src/opencl/stage1/ntt/tune.cpp
    src/primenet/machine.cpp src/primenet/protocol.cpp src/primenet/sync.cpp src/primenet/https.cpp
    APPEND PROPERTY OBJECT_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/include/ecm/platform/program_version.h")

# MSVC Debug CRT (MDd) has an incompatibility with GMP's custom allocator
# and our timestamped-log mutex contention pattern. Use Release CRT (/MD)
# for all configurations to avoid crashes. Debug symbols still available.
if(MSVC)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")
    add_compile_definitions($<$<CONFIG:Debug>:_ITERATOR_DEBUG_LEVEL=0>)
    add_compile_definitions($<$<CONFIG:Debug>:_HAS_ITERATOR_DEBUGGING=0>)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(ECM_STAGE1_DLL_PILOT "Use the experimental Windows Stage1/Stage2 DLL host" OFF)
option(ECM_BUILD_OPENCL_STAGE1_MODULE "Build the experimental OpenCL Stage1/Stage2 DLL" OFF)
option(ECM_BUILD_CUDA_STAGE1_MODULE "Build the experimental CUDA Stage1/Stage2 DLL" OFF)
option(ECM_BUILD_TOOLS "Build benchmark and disassembly helpers" ON)
option(ECM_BUILD_TESTS "Build the native test suite in test/" ${ECM_BUILD_TOOLS})
option(ECM_BUILD_OPENCL_STAGE2 "Build native OpenCL Stage2 with the production save/queue driver" OFF)
if((ECM_STAGE1_DLL_PILOT OR ECM_BUILD_OPENCL_STAGE1_MODULE OR ECM_BUILD_CUDA_STAGE1_MODULE) AND NOT WIN32)
    message(FATAL_ERROR "The Stage1 DLL trial requires Windows")
endif()
if(NOT ECM_STAGE1_DLL_PILOT OR ECM_BUILD_OPENCL_STAGE1_MODULE OR ECM_BUILD_OPENCL_STAGE2 OR ECM_BUILD_TOOLS OR ECM_BUILD_TESTS)
    find_package(OpenCL REQUIRED)
endif()
if(NOT ECM_STAGE1_DLL_PILOT OR ECM_BUILD_TESTS)
    find_package(OpenSSL REQUIRED)
endif()

# Desktop GMP (vcpkg x64-windows). Android uses ECM_ANDROID_GMP_ROOT in app/CMakeLists.txt.
#
# A locally rebuilt GMP with x86_64/zen3 (BMI2 + ADX) mpn kernels is preferred when
# present: it is 1.17-1.26x faster on stage-1 for >=1000-bit operands (see
# docs/architecture/STAGE1.md 搂10.2). Build it with third_party/build_gmp_zen3.sh
# (requires BMI2/ADX: Intel Haswell 2013+, AMD Excavator/Zen+).
# Override with -DECM_WINDOWS_GMP_ROOT=<prefix> to use a different GMP.
set(ECM_WINDOWS_GMP_ROOT "" CACHE PATH
    "Prefix with include/gmp.h and lib/gmp.lib (e.g. vcpkg installed/x64-windows)")
if(WIN32 AND NOT ECM_WINDOWS_GMP_ROOT)
    set(_ecm_gmp_zen3 "${CMAKE_CURRENT_SOURCE_DIR}/third_party/gmp-zen3/dist")
    if(EXISTS "${_ecm_gmp_zen3}/include/gmp.h" AND EXISTS "${_ecm_gmp_zen3}/lib/gmp.lib")
        set(ECM_WINDOWS_GMP_ROOT "${_ecm_gmp_zen3}")
        message(STATUS "GMP: using local zen3/BMI2 build at ${_ecm_gmp_zen3}")
    elseif(DEFINED ENV{VCPKG_ROOT})
        set(ECM_WINDOWS_GMP_ROOT "$ENV{VCPKG_ROOT}/installed/x64-windows")
    elseif(EXISTS "D:/code/vcpkg/installed/x64-windows/include/gmp.h")
        set(ECM_WINDOWS_GMP_ROOT "D:/code/vcpkg/installed/x64-windows")
    endif()
endif()
if(WIN32 AND ECM_WINDOWS_GMP_ROOT)
    set(_ecm_gmp_include_hint "${ECM_WINDOWS_GMP_ROOT}/include")
    set(_ecm_gmp_library_hint "${ECM_WINDOWS_GMP_ROOT}/lib")
endif()
find_path(GMP_INCLUDE_DIR NAMES gmp.h HINTS ${_ecm_gmp_include_hint})
find_library(GMP_LIBRARY NAMES gmp libgmp HINTS ${_ecm_gmp_library_hint})
# The vcpkg toolchain sets CMAKE_FIND_ROOT_PATH to its own installed/ triplet, so
# HINTS outside that root are ignored and find_path/find_library would silently
# return the vcpkg GMP even when ECM_WINDOWS_GMP_ROOT points elsewhere. Pin both
# to the configured prefix explicitly (an explicit -DGMP_INCLUDE_DIR/-DGMP_LIBRARY
# on the command line still wins for its own cache entry only if it is inside the
# prefix; use ECM_WINDOWS_GMP_ROOT to switch GMP builds).
if(WIN32 AND ECM_WINDOWS_GMP_ROOT)
    if(EXISTS "${ECM_WINDOWS_GMP_ROOT}/include/gmp.h")
        set(GMP_INCLUDE_DIR "${ECM_WINDOWS_GMP_ROOT}/include" CACHE PATH "GMP include directory" FORCE)
    endif()
    if(EXISTS "${ECM_WINDOWS_GMP_ROOT}/lib/gmp.lib")
        set(GMP_LIBRARY "${ECM_WINDOWS_GMP_ROOT}/lib/gmp.lib" CACHE FILEPATH "GMP import library" FORCE)
    endif()
endif()
if(NOT GMP_INCLUDE_DIR OR NOT GMP_LIBRARY)
    if(WIN32)
        set(_ecm_gmp_help "Install gmp:x64-windows with vcpkg or pass -DECM_WINDOWS_GMP_ROOT=<prefix>")
    else()
        set(_ecm_gmp_help "Install the system GMP development package or set GMP_INCLUDE_DIR and GMP_LIBRARY")
    endif()
    message(FATAL_ERROR
        "GMP not found (include=${GMP_INCLUDE_DIR}, lib=${GMP_LIBRARY}). ${_ecm_gmp_help}")
endif()
message(STATUS "GMP: include=${GMP_INCLUDE_DIR} lib=${GMP_LIBRARY}")

option(ECM_BUILD_CPU_STAGE2 "Build standalone CPU Edwards Stage2" OFF)
if(ECM_BUILD_OPENCL_STAGE2)
    if(NOT WIN32)
        message(FATAL_ERROR "The shared Stage2 queue driver currently requires Windows")
    endif()
    include("${CMAKE_CURRENT_SOURCE_DIR}/tools/build/internal/opencl_stage2.cmake")
endif()
if(ECM_BUILD_CPU_STAGE2)
    include(${CMAKE_CURRENT_SOURCE_DIR}/tools/build/internal/ecm_cpu_stage2.cmake)
endif()

function(ecm_target_link_gmp target)
    target_include_directories(${target} PRIVATE ${GMP_INCLUDE_DIR})
    target_link_libraries(${target} ${GMP_LIBRARY})
endfunction()

# OpenCL backend library (static) for tests and later integration.
# Includes the runtime-config TU so every linker of this lib gets ecm_runtime_config().
if(OpenCL_FOUND)
add_library(cgbn_opencl STATIC
    src/opencl/runtime/runtime.cpp
    src/common/runtime_config.cpp
)

target_include_directories(cgbn_opencl PUBLIC
    ${CMAKE_SOURCE_DIR}/include
)

target_link_libraries(cgbn_opencl PRIVATE
    OpenCL::OpenCL
)

target_compile_definitions(cgbn_opencl PRIVATE
    "ECM_KERNEL_ROOT_DEFAULT=\"${CMAKE_BINARY_DIR}/${ECM_RESOURCE_opencl}\""
)
option(ECM_OPENCL_PORTABLE_RESOURCES "Load release OpenCL resources beside the executable" OFF)
if(ECM_OPENCL_PORTABLE_RESOURCES)
    target_compile_definitions(cgbn_opencl PRIVATE ECM_OPENCL_PORTABLE_RESOURCES=1)
endif()

# Production resources accompany the local worker and are independent of CXX
# objects. Keep the diagnostic Montgomery self-test in the same payload.
add_custom_target(ecm_opencl_resources
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${CMAKE_SOURCE_DIR}/src/opencl/resources"
        "${CMAKE_BINARY_DIR}/${ECM_RESOURCE_opencl}"
    COMMENT "Syncing OpenCL production resources")
add_dependencies(cgbn_opencl ecm_opencl_resources)
endif()

# The Stage1 driver and CPU paths are identical source files in the OpenCL and
# CUDA executables. Keep one source inventory while compiling them per target:
# each executable still supplies its own GPU backend and compile definitions.
include(${CMAKE_SOURCE_DIR}/tools/build/internal/sources.cmake)
if(MSVC)
    # The CRT carry kernel uses CUB, whose MSVC headers require the conforming preprocessor.
    set(_ecm_crt_cub_sources src/cuda/stage1/ntt/crt_edwards.cu src/cuda/stage2/device/type20_baby.cu)
    set_property(SOURCE ${_ecm_crt_cub_sources} APPEND PROPERTY COMPILE_OPTIONS "-Xcompiler=/Zc:preprocessor")
    if(CMAKE_CUDA_FLAGS MATCHES "(^| )--split-compile[= ]([02-9]|[0-9][0-9]+)( |$)")
        # CUDA 13.3 on Windows can fail in ptxas with parallel split compilation of the CRT variants.
        set_property(SOURCE ${_ecm_crt_cub_sources} APPEND PROPERTY COMPILE_OPTIONS "--split-compile=1")
    endif()
endif()
ecm_cuda_write_inventory("${CMAKE_BINARY_DIR}/cuda_sources.json")
# Source identity is host-only: changing result/reporting code must not force
# all CUDA kernel translation units to rebuild.
execute_process(COMMAND git rev-parse --short=12 HEAD WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    OUTPUT_VARIABLE _stage1_revision OUTPUT_STRIP_TRAILING_WHITESPACE)
set(_stage1_identity "${ECM_TIERS}|${CMAKE_BUILD_TYPE}")
foreach(_source IN LISTS ECM_STAGE1_COMMON_SOURCES)
    file(SHA256 "${CMAKE_SOURCE_DIR}/${_source}" _stage1_hash)
    string(APPEND _stage1_identity "${_stage1_hash}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/${_source}")
endforeach()
foreach(_source include/ecm/io/results.h src/io/json.h src/io/prp_assignment.h
                src/common/prpcf/chain.h src/common/prpcf/prpcf.h include/ecm/stage1/prp_power.h
                include/ecm/stage1/prp_proof_progress.h src/cuda/stage1/pm1_workflow.h
                src/application/worker_dispatch.h include/ecm/platform/gpu_worker.h
                include/ecm/platform/worker_process.h
                src/common/group_order/group_order.h src/common/group_order/backends.h
                include/ecm/stage1/selection.h include/ecm/stage1/scalar.h include/ecm/stage1/task.h
                include/ecm/stage1/ntt_options.h src/cuda/stage1/ntt/profiles.h
                include/ecm/stage1/gwnum_abi.h src/cpu/gwnum/gwnum_curve.h
                src/common/stage1/execution.h src/platform/generated/configuration_defaults.h
                src/common/stage1/edwards/memory.h src/cuda/stage1/edwards/memory.h
                src/cpu/stage1/edwards/ecm_edwards_cpu.h src/cpu/stage1/edwards/simd_edwards.h
                src/cpu/stage1/edwards/ibdwt_edwards.h
                src/cpu/arithmetic/ibdwt/ibdwt_plan.h src/cpu/arithmetic/ibdwt/ibdwt_dispatch.h
                src/cpu/arithmetic/ibdwt/ibdwt_simd_traits.h src/cpu/arithmetic/ibdwt/ibdwt_kernel_impl.inl
                src/opencl/stage1/montgomery/workflow.cpp
                src/common/stage1/ntt/batches.cpp src/common/stage1/ntt/snapshot.h
                src/opencl/stage1/ntt/workflow.cpp src/opencl/stage1/ntt/point.cpp
                src/opencl/stage1/ntt/point_prpll.cpp src/opencl/stage1/ntt/point_prpll.h
                src/opencl/resources/ntt/point_prpll.cl
                src/opencl/stage1/ntt/point_tile.cpp src/opencl/resources/ntt/point_tile.cl
                src/opencl/resources/ntt/point_tile_mont.clh src/opencl/resources/ntt/point_warp.clh
                src/opencl/resources/ntt/point_warp_mont.clh src/opencl/resources/ntt/point.cl
                src/opencl/stage1/ntt/tune.cpp src/opencl/stage1/ntt/pm1.cpp
                src/opencl/ntt/runtime.cpp src/opencl/ntt/mersenne.cpp src/opencl/ntt/prpll.cpp
                src/opencl/ntt/prpll_vendor.h src/opencl/ntt/prpll_vendor.inc
                third_party/prpll/src/Gpu.cpp third_party/prpll/src/cl/edwardstail.cl
                src/opencl/resources/ntt/transform.cl src/opencl/resources/ntt/mersenne.cl
                src/opencl/resources/ntt/goldilocks.clh src/opencl/resources/ntt/m61.clh
                src/opencl/resources/ntt/prpll_stage1.cl
                src/xdna/arithmetic/montgomery.h src/xdna/stage1/montgomery/param3_512.cc
                src/xdna/stage1/montgomery/param3_512.py src/xdna/stage1/montgomery/worker.py
                src/xdna/stage1/montgomery/workflow.h
                src/cuda/stage1/montgomery/workflow.cpp
                src/cuda/stage1/edwards/workflow.cpp
                src/cuda/stage1/edwards/checkpoint.cpp
                src/cuda/stage1/edwards/host_math.cpp
                src/cuda/stage1/montgomery/host_math.cpp src/cuda/stage1/montgomery/checkpoint.cpp src/cuda/stage1/montgomery/output.cpp
                src/cuda/stage1/montgomery/host_policy.cpp
                include/ecm/io/save.h include/ecm/integer.h include/ecm/platform/program_version.h
                include/ecm/stage1/progress.h)
    file(SHA256 "${CMAKE_SOURCE_DIR}/${_source}" _stage1_hash)
    string(APPEND _stage1_identity "${_stage1_hash}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/${_source}")
endforeach()
string(SHA256 _stage1_identity "${_stage1_identity}")
string(SUBSTRING "${_stage1_identity}" 0 12 _stage1_identity)
set(_stage1_identity_file "${CMAKE_CURRENT_BINARY_DIR}/ecm_stage1_source_identity.txt")
file(GENERATE OUTPUT "${_stage1_identity_file}" CONTENT "${_stage1_revision}.s1.${_stage1_identity}\n")
# A post-link sidecar leaves flags.make and CUDA response files unchanged.
function(ecm_stage1_identity_sidecar target)
    add_custom_command(TARGET ${target} POST_BUILD COMMAND "${CMAKE_COMMAND}" -E copy_if_different
        "${_stage1_identity_file}" "$<TARGET_FILE_DIR:${target}>/ecm_stage1_build_identity.txt")
endfunction()

set(_ecm_opencl_stage1_sources
    src/cuda/stage1/pm1_workflow.cpp
    src/io/pm1_saves.cpp
    src/common/stage1/ntt/batches.cpp
    src/opencl/stage1/ntt/pm1.cpp
    src/opencl/stage1/ntt/point.cpp
    src/opencl/stage1/ntt/point_prpll.cpp
    src/opencl/stage1/ntt/point_tile.cpp
    src/opencl/stage1/ntt/tune.cpp
    src/opencl/stage1/ntt/workflow.cpp
    src/opencl/stage1/edwards/workflow.cpp
    src/opencl/stage1/montgomery/workflow.cpp
    src/opencl/stage1/montgomery/engine.cpp
    src/opencl/stage1/montgomery/plan.cpp
    src/opencl/stage1/montgomery/program.cpp
    src/opencl/stage1/montgomery/tune.cpp
    src/opencl/factory.cpp
    src/opencl/runtime/device.cpp
    src/opencl/stage1/montgomery/debug_utils.cpp
    src/opencl/stage1/montgomery/montgomery.cpp
    src/opencl/arithmetic/path_registry.cpp
    src/opencl/diagnostics/selftest.cpp
)
if(NOT ECM_STAGE1_DLL_PILOT OR ECM_BUILD_OPENCL_STAGE1_MODULE)
    include(tools/build/internal/opencl_stage2_ops.cmake)
    set(ECM_BUILD_OPENCL_PRPLL ON)
    target_sources(ecm_opencl_ntt PRIVATE src/opencl/ntt/prpll.cpp)
    target_compile_definitions(ecm_opencl_ntt PRIVATE ECM_OPENCL_PRPLL=1)
    target_compile_features(ecm_opencl_ntt PRIVATE cxx_std_20)
    target_include_directories(ecm_opencl_ntt PRIVATE third_party/prpll/src)
    target_link_libraries(ecm_opencl_ntt PRIVATE ecm_opencl_prpll)
    ecm_track_nmake_host_dependencies(ecm_opencl_ntt)
    if(ECM_BUILD_TESTS)
        add_executable(opencl_prpll_probe EXCLUDE_FROM_ALL test/backend/opencl/opencl_prpll_probe.cpp)
        target_link_libraries(opencl_prpll_probe ecm_opencl_ntt)
        ecm_target_link_gmp(opencl_prpll_probe)
    endif()
endif()
function(ecm_link_opencl_stage1_ntt target)
    target_compile_definitions(${target} PRIVATE ECM_HAS_OPENCL_STAGE1_NTT=1 CL_TARGET_OPENCL_VERSION=120)
    target_link_libraries(${target} ecm_opencl_ntt)
endfunction()
add_executable(ecm ${ECM_STAGE1_COMMON_SOURCES})
target_compile_definitions(ecm PRIVATE ECM_PRIMENET=1)
set(ECM_PRIMENET_SOURCES
    src/primenet/command.cpp src/primenet/policy.cpp src/primenet/protocol.cpp
    src/primenet/sync.cpp src/primenet/schedule.cpp src/primenet/machine.cpp
    src/primenet/prp_timing.cpp src/primenet/ecm_timing.cpp src/primenet/proof_upload.cpp
    src/io/toml_file.cpp src/platform/fingerprint.cpp)
target_sources(ecm PRIVATE ${ECM_PRIMENET_SOURCES} src/primenet/https.cpp src/platform/cpu_inventory.cpp)
set_property(SOURCE src/platform/cpu_inventory.cpp src/primenet/machine.cpp test/primenet/primenet_http_fixture.cpp
    APPEND PROPERTY OBJECT_DEPENDS "${CMAKE_SOURCE_DIR}/src/platform/cpu_inventory.h"
        "${CMAKE_SOURCE_DIR}/include/ecm/platform/cpu_isa.h")
set_property(SOURCE ${ECM_PRIMENET_SOURCES} src/primenet/https.cpp
    test/primenet/primenet_http_fixture.cpp test/primenet/primenet_winhttp_fixture.cpp
    APPEND PROPERTY OBJECT_DEPENDS "${CMAKE_SOURCE_DIR}/src/primenet/client.h"
        "${CMAKE_SOURCE_DIR}/include/ecm/stage1/prp_proof_progress.h")
if(WIN32)
    target_link_libraries(ecm winhttp advapi32)
else()
    find_package(CURL QUIET)
    if(CURL_FOUND)
        target_compile_definitions(ecm PRIVATE ECM_PRIMENET_CURL=1)
        target_link_libraries(ecm CURL::libcurl)
    else()
        message(STATUS "PrimeNet: libcurl unavailable, simulation only")
    endif()
endif()

# Offline only. On MSVC, compile the production adapter against local WinHTTP
# functions. Other builds replace https_request. Never link a network transport.
add_executable(ecm_primenet_fixture EXCLUDE_FROM_ALL
    test/primenet/primenet_http_fixture.cpp ${ECM_PRIMENET_SOURCES} third_party/prpll/src/md5.cpp
    src/io/files.cpp src/io/results.cpp src/io/worktodo.cpp src/sync/stage2.cpp src/platform/cpu_inventory.cpp)
target_include_directories(ecm_primenet_fixture PRIVATE src include)
ecm_target_link_gmp(ecm_primenet_fixture)
if(WIN32)
    target_link_libraries(ecm_primenet_fixture shell32 advapi32)
    if(MSVC)
        target_sources(ecm_primenet_fixture PRIVATE src/primenet/https.cpp test/primenet/primenet_winhttp_fixture.cpp)
        # The SDK declarations must refer to the test definitions, not DLL imports.
        target_compile_definitions(ecm_primenet_fixture PRIVATE _WINHTTP_INTERNAL_ ECM_MOCK_WINHTTP=1)
    endif()
else()
    target_link_libraries(ecm_primenet_fixture OpenSSL::Crypto)
endif()
if(MSVC)
    target_compile_options(ecm_primenet_fixture PRIVATE /utf-8)
endif()
if(WIN32)
    add_custom_target(ecm_xdna_stage1_payload)
    foreach(_file IN LISTS ECM_XDNA_FILES)
        get_filename_component(_dir "${_file}" DIRECTORY)
        add_custom_command(TARGET ecm_xdna_stage1_payload POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:ecm>/${ECM_RESOURCE_xdna}/${_dir}"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${CMAKE_SOURCE_DIR}/src/xdna/${_file}" "$<TARGET_FILE_DIR:ecm>/${ECM_RESOURCE_xdna}/${_file}"
            VERBATIM)
    endforeach()
    add_dependencies(ecm ecm_xdna_stage1_payload)
endif()
if(ECM_STAGE1_DLL_PILOT)
    include(tools/build/internal/ecm_stage2_cpu_host.cmake)
    target_sources(ecm PRIVATE src/application/backend_module.cpp
        src/common/runtime_config.cpp
        src/common/stage2/input.cpp src/application/stage2/queue.cpp
        src/application/stage2/process_control.cpp src/io/stage2_checkpoint.cpp)
    target_compile_definitions(ecm PRIVATE ECM_STAGE1_DLL_PILOT=1
        ecm_init=ecm_stage1_compat_init ecm_clear=ecm_stage1_compat_clear)
    target_link_libraries(ecm ecm_stage2_cpu_host)
else()
    target_sources(ecm PRIVATE ${_ecm_opencl_stage1_sources})
    target_link_libraries(ecm OpenCL::OpenCL OpenSSL::Crypto OpenSSL::SSL cgbn_opencl)
    ecm_link_opencl_stage1_ntt(ecm)
endif()
ecm_stage1_identity_sidecar(ecm)
ecm_track_nmake_host_dependencies(ecm)

# 鍙湁杩欎袱涓?SIMD TU 鎷?AVX512 codegen; 璋冪敤鐐瑰繀椤诲湪 edwards_simd_available()
# (鍩虹嚎 TU 閲岀殑 CPUID 鎺㈡祴) 杩斿洖 1 涔嬪悗, 瑙?docs/architecture/STAGE1.md 搂13.8銆?
if(MSVC)
    set_source_files_properties(src/cpu/stage1/edwards/simd_edwards.cpp src/cpu/arithmetic/ifma/modular_ifma.cpp
        src/cpu/stage1/montgomery/simd_mont_curve.cpp
        src/cpu/arithmetic/ibdwt/ibdwt_avx512.cpp
        PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    set_source_files_properties(src/cpu/arithmetic/ibdwt/ibdwt_avx2.cpp
        PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
else()
    set_source_files_properties(src/cpu/stage1/edwards/simd_edwards.cpp src/cpu/arithmetic/ifma/modular_ifma.cpp
        src/cpu/stage1/montgomery/simd_mont_curve.cpp
        PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512ifma;-mavx512dq")
    set_source_files_properties(src/cpu/arithmetic/ibdwt/ibdwt_avx512.cpp
        PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512dq;-mfma")
    set_source_files_properties(src/cpu/arithmetic/ibdwt/ibdwt_avx2.cpp
        PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
endif()

target_include_directories(ecm PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/src
)

if(WIN32)
    target_link_libraries(ecm shell32)
endif()

ecm_target_link_gmp(ecm)

function(ecm_stage1_module_target target filename)
    set(module_sources ${ECM_STAGE1_COMMON_SOURCES} ${ECM_STAGE2_HOST_SOURCES}
        src/application/stage2/module.cpp src/application/stage1/module.cpp ${ARGN})
    list(REMOVE_DUPLICATES module_sources)
    target_sources(${target} PRIVATE ${module_sources})
    target_compile_definitions(${target} PRIVATE ECM_STAGE1_MODULE_WORKER=1 ECM_STAGE2_MODULE=1 _CRT_SECURE_NO_WARNINGS)
    target_include_directories(${target} PRIVATE include src)
    if(MSVC)
        target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:/utf-8;/bigobj>")
    endif()
    ecm_track_nmake_host_dependencies(${target})
    ecm_target_link_gmp(${target})
    set_target_properties(${target} PROPERTIES OUTPUT_NAME "${filename}"
        ARCHIVE_OUTPUT_NAME "${target}" PDB_NAME "${target}")
endfunction()

if(ECM_BUILD_OPENCL_STAGE1_MODULE)
    include(tools/build/internal/opencl_stage2_ops.cmake)
    add_library(ecm_opencl_module SHARED)
    ecm_stage1_module_target(ecm_opencl_module ecm_opencl
        ${_ecm_opencl_stage1_sources} src/opencl/stage2/engine.cpp)
    target_compile_definitions(ecm_opencl_module PRIVATE ECM_STAGE2_OPENCL=1)
    target_compile_options(cgbn_opencl PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/utf-8>)
    ecm_track_nmake_host_dependencies(cgbn_opencl)
    target_link_libraries(ecm_opencl_module cgbn_opencl OpenCL::OpenCL ecm_opencl_stage2_ops)
    ecm_link_opencl_stage1_ntt(ecm_opencl_module)
    add_library(ecm_stage1_dll_wrong_abi SHARED EXCLUDE_FROM_ALL test/stage1/stage1_dll_wrong_abi.cpp)
    target_include_directories(ecm_stage1_dll_wrong_abi PRIVATE include)
    target_compile_options(ecm_stage1_dll_wrong_abi PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/utf-8>)
    add_custom_target(ecm_opencl_module_payload ALL
        COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_SOURCE_DIR}/src/opencl/resources"
            "$<TARGET_FILE_DIR:ecm_opencl_module>/${ECM_RESOURCE_opencl}"
        DEPENDS ecm_opencl_module)
endif()

# indicators.hpp contains Unicode block characters for progress
# bars. MSVC's GBK code page misparses them; /utf-8 tells the compiler to
# treat source files as UTF-8 regardless of system locale.
if(MSVC)
    target_compile_options(ecm PRIVATE /utf-8)
endif()

# Copy GMP runtime DLL next to the output binary. The configured GMP prefix
# (ECM_WINDOWS_GMP_ROOT) wins over the vcpkg default so a custom GMP build --
# e.g. the x86_64/zen3 (BMI2) rebuild under third_party/gmp-zen3 -- is picked up
# automatically instead of the generic-kernel vcpkg DLL.
foreach(_gmp_dll_cand "${ECM_WINDOWS_GMP_ROOT}/bin/gmp-10.dll"
                      "${OPENSSL_ROOT_DIR}/bin/gmp-10.dll")
    if(MSVC AND EXISTS "${_gmp_dll_cand}")
        foreach(_consumer IN ITEMS ecm ecm_primenet_fixture)
            add_custom_command(TARGET ${_consumer} POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${_gmp_dll_cand}"
                    "$<TARGET_FILE_DIR:${_consumer}>"
                COMMENT "Copying GMP DLL (${_gmp_dll_cand}) to output dir")
        endforeach()
        break()
    endif()
endforeach()

# Copy OpenSSL + GMP runtime DLLs from vcpkg to output dir
if(MSVC AND EXISTS "${OPENSSL_ROOT_DIR}/bin")
    set(_vcpkg_bin "${OPENSSL_ROOT_DIR}/bin")
    # add_custom_command(TARGET ecm POST_BUILD
    #     COMMAND ${CMAKE_COMMAND} -E copy_if_different
    #         "${_vcpkg_bin}/libcrypto-3-x64.dll"
    #         "${_vcpkg_bin}/libssl-3-x64.dll"
    #         "$<TARGET_FILE_DIR:ecm>"
    #     COMMENT "Copying OpenSSL DLLs to output dir")
endif()
#
#  ecm_cuda native CUDA/CGBN backend (mirror of the OpenCL `ecm` executable)
#
#  Reuses the exact same driver / argument parsing / checkpoint / save / logging
#  translation units as `ecm`, swapping only the GPU backend at link time via the
#  ecm_backend_* seam (include/ecm/stage1/gpu_backend.h):
#     - OpenCL: src/opencl/factory.cpp  (in `ecm`)
#     - CUDA:   src/cuda/factory.cpp  (here)
#
#  Auto-enabled when a CUDA toolkit is present; force off with -DECM_ENABLE_CUDA=OFF.
#
include(CheckLanguage)
if(NOT DEFINED ECM_ENABLE_CUDA OR ECM_ENABLE_CUDA)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        option(ECM_ENABLE_CUDA "Build the ecm_cuda (CUDA/CGBN) executable" ON)
    else()
        if(ECM_ENABLE_CUDA)
            message(FATAL_ERROR "ECM_ENABLE_CUDA requires a CUDA compiler")
        endif()
        message(STATUS "CUDA compiler not found; ecm_cuda target disabled")
        set(ECM_ENABLE_CUDA OFF)
    endif()
endif()

set(ECM_CUDA_ARCHITECTURES "80" CACHE STRING
    "CUDA compute capabilities for ecm_cuda (e.g. 89 for RTX 40-series)")

if(ECM_ENABLE_CUDA OR ECM_BUILD_CUDA_STAGE1_MODULE)
    enable_language(CUDA)
elseif(ECM_BUILD_OPENCL_PRPLL)
    add_subdirectory(third_party/prpll)
endif()

if(ECM_ENABLE_CUDA)
    option(ECM_BUILD_CUDA_STAGE2_PROBE "Build the standalone production-engine Stage2 relocation probe" OFF)
    if(ECM_BUILD_CUDA_STAGE2_PROBE)
        add_executable(relocation_probe test/stage2/stage2_relocation_probe.cpp
            ${ECM_STAGE2_PRODUCTION_SOURCES})
        target_include_directories(relocation_probe PRIVATE
            ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/src/cuda
            "$<$<COMPILE_LANGUAGE:CXX>:${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}>")
        ecm_target_link_gmp(relocation_probe)
        set_target_properties(relocation_probe PROPERTIES
            CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON
            CUDA_ARCHITECTURES "${ECM_CUDA_ARCHITECTURES}")
        target_compile_definitions(relocation_probe PRIVATE
            NTT_GL_FIXED_MODE=3 NTT_OUTER_UNROLL_U=0 NTT_GL_ADD_SUB_MASK=1)
    endif()

    option(ECM_BUILD_CUDA_STAGE2 "Build combined CPU/CUDA Stage2 driver" OFF)
    if(ECM_BUILD_CUDA_STAGE2)
        if(NOT WIN32)
            message(FATAL_ERROR "The minimal ecm_cuda_stage2 process/queue driver currently requires Windows")
        endif()
        add_executable(ecm_cuda_stage2
            ${ECM_STAGE2_PRODUCTION_SOURCES}
            ${ECM_STAGE2_HOST_SOURCES})
        target_include_directories(ecm_cuda_stage2 PRIVATE
            ${GMP_INCLUDE_DIR}
            ${CMAKE_SOURCE_DIR}/include
            "$<$<COMPILE_LANGUAGE:CXX>:${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}>")
        include(tools/build/internal/ecm_stage2_cpu_host.cmake)
        target_compile_definitions(ecm_cuda_stage2 PRIVATE ECM_STAGE2_COMBINED NTT_GL_FIXED_MODE=3 NTT_OUTER_UNROLL_U=0 NTT_GL_ADD_SUB_MASK=1)
        target_link_libraries(ecm_cuda_stage2 PRIVATE ecm_stage2_cpu_host ${GMP_LIBRARY})
        if(TARGET ecm_cpu_stage2)
            set_target_properties(ecm_cpu_stage2 PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/cpu-stage2")
        endif()
        set_target_properties(ecm_cuda_stage2 PROPERTIES OUTPUT_NAME ecm_stage2
            CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON
            CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON
            CUDA_ARCHITECTURES "${ECM_CUDA_ARCHITECTURES}")
        target_compile_options(ecm_cuda_stage2 PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:-O3>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
            $<$<COMPILE_LANGUAGE:CXX>:/utf-8>)
        if(EXISTS "${ECM_WINDOWS_GMP_ROOT}/bin/gmp-10.dll")
            add_custom_command(TARGET ecm_cuda_stage2 POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${ECM_WINDOWS_GMP_ROOT}/bin/gmp-10.dll"
                    "$<TARGET_FILE_DIR:ecm_cuda_stage2>")
        endif()
    endif()

endif()

# The linked worker and the optional DLL use the same Stage1 kernel settings.
function(ecm_configure_cuda_stage1 target)
    ecm_track_nmake_host_dependencies(${target})
    target_compile_definitions(${target} PRIVATE NTT_GL_FIXED_MODE=3 NTT_OUTER_UNROLL_U=0 NTT_GL_ADD_SUB_MASK=1)
    # PRAC is selected at link time so ordinary CUDA compile rules stay stable.
    target_compile_definitions(${target} PRIVATE ECM_HAS_CUDA_STAGE1=1)
    if(ECM_CUDA_STAGE1_BACKENDS STREQUAL "ntt")
        target_compile_definitions(${target} PRIVATE ECM_CUDA_STAGE1_NTT_ONLY=1)
    else()
        message(STATUS "ecm_cuda: Montgomery PARAM0 PRAC and resident kernels ${ECM_CUDA_ENABLE_PRAC}")
    endif()
    # CGBN uses uint32_t without including stdint.h, including for NTT's auxiliary inverse.
    target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--pre-include=stdint.h>)

    set_target_properties(${target} PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON
                                              CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
    target_include_directories(${target} PRIVATE
        ${CMAKE_SOURCE_DIR}/include
        ${CMAKE_SOURCE_DIR}/src
        ${CMAKE_SOURCE_DIR}/src/cuda/runtime
        "$<$<COMPILE_LANGUAGE:CXX>:${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}>"
        ${CMAKE_SOURCE_DIR}/src/cuda
        ${CMAKE_BINARY_DIR}/cuda_modules/stage1
        ${CGBN_INCLUDE_DIR}
        ${CGBN_INCLUDE_DIR}/cgbn
        ${GMP_INCLUDE_DIR}
    )

    # ---------------------------------------------------------------------------------
    # Device-code size.  The kernel set is huge (the stage-1 exponent is 375 Mbit at
    # B1 = 260e6, and every tier is instantiated for three parametrizations), so the
    # embedded cubins dominate the executable: a full build was 70.4 MB before these
    # two options.
    #
    # Measured on one tier-restricted TU (suyama_tpi16, tier 5120):
    #     PTX + SASS, uncompressed : 853,000 B      <- CMake's default (arch=89)
    #     SASS only ("89-real")    : 690,160 B      (-19%: drops the compute_89 PTX)
    #     PTX + SASS, --compress   : 322,168 B      (-62%)
    #     SASS only,   --compress  : 159,328 B      (-81%)   <- both options below
    #
    # ECM_CUDA_EMBED_PTX=ON keeps the compute_XX PTX so the binary can JIT onto a *newer*
    # architecture.  OFF (default) therefore drops forward compatibility: an sm_89-only
    # build refuses to run on sm_90+ with "no kernel image is available".  Re-enable it if
    # you build on one machine and run on another with a newer GPU.
    set(ECM_CUDA_EMBED_PTX "OFF" CACHE STRING "1 = also embed PTX (JIT to newer archs; bigger binaries)")
    set(ECM_CUDA_COMPRESS  "ON"  CACHE STRING "1 = compress the embedded fatbin (-Xfatbin -compress-all)")
    set(ECM_CUDA_PTX_ARCH "" CACHE STRING "one independent virtual PTX target")

    if(ECM_CUDA_EMBED_PTX)
        set(_ecm_cuda_arches "${ECM_CUDA_ARCHITECTURES}")
    else()
        # CMake's "-real" suffix means "SASS for this arch, no PTX".
        set(_ecm_cuda_arches "")
        foreach(_a IN LISTS ECM_CUDA_ARCHITECTURES)
            if(_a MATCHES "-real$")
                list(APPEND _ecm_cuda_arches "${_a}")
            else()
                list(APPEND _ecm_cuda_arches "${_a}-real")
            endif()
        endforeach()
    endif()

    # Independent virtual and real targets: e.g. real 60 + virtual 50 for cu11.8,
    # or real 80 + virtual 75 for cu13.3. A PTX target need not be a SASS member.
    if(ECM_CUDA_PTX_ARCH)
        set(_ecm_cuda_arches "")
        foreach(_a IN LISTS ECM_CUDA_ARCHITECTURES)
            string(REGEX REPLACE "-real$" "" _real "${_a}")
            list(APPEND _ecm_cuda_arches "${_real}-real")
        endforeach()
        list(APPEND _ecm_cuda_arches "${ECM_CUDA_PTX_ARCH}-virtual")
        message(STATUS "ecm_cuda: PTX embedded for ${ECM_CUDA_PTX_ARCH} only; "
                       "device code: ${_ecm_cuda_arches}")
    endif()

    set_target_properties(${target} PROPERTIES
        CUDA_ARCHITECTURES "${_ecm_cuda_arches}"
    )

    if(ECM_CUDA_COMPRESS)
        target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xfatbin;-compress-all>)
        message(STATUS "ecm_cuda: fatbin compression ON, device code for ${_ecm_cuda_arches}")
    else()
        message(STATUS "ecm_cuda: device code for ${_ecm_cuda_arches} (uncompressed)")
    endif()
    if(NOT ECM_CUDA_EMBED_PTX AND NOT ECM_CUDA_PTX_ARCH)
        message(STATUS "ecm_cuda: no PTX embedded -- needs exactly the arch above "
                       "(set -DECM_CUDA_EMBED_PTX=ON to JIT onto newer GPUs)")
    endif()

    # Dev build (kernels up to 1024 bits) is the default; enable the full CGBN
    # kernel set (larger N, much longer compile) with -DECM_CUDA_FULL_BUILD=ON.
    # Without it ecm_cuda refuses N >= 1024 bits ("Warning: Dev build, only support
    # N<1024"), which makes it unusable for the sizes this project targets -- the
    # dedicated NMake build in the README sets it ON.
    option(ECM_CUDA_FULL_BUILD "Compile the full CGBN kernel set instead of the dev build (N<=1024)" OFF)
    if(ECM_CUDA_FULL_BUILD)
        target_compile_definitions(${target} PRIVATE ECM_CUDA_FULL_BUILD)
    endif()

    # PROBE ONLY (docs/performance/STAGE1.md): make the fused double-and-add run its
    # addition half only every k-th bit, to measure the timing ceiling of an add-chain
    # (PRAC / NAF + dictionary) schedule.  k > 1 IS MATHEMATICALLY WRONG -- results will be
    # garbage; it exists to answer "how much would a chain with 1/k add density save?".
    # Default 1 = the correct kernel.
    set(ECM_PROBE_ADD_DENSITY "1" CACHE STRING
        "PROBE ONLY: run the fused add every k-th bit (k>1 = wrong results, for timing)")
    target_compile_definitions(${target} PRIVATE ECM_PROBE_ADD_DENSITY=${ECM_PROBE_ADD_DENSITY})

    # PROBE ONLY (docs/performance/STAGE1.md): replace the ladder step with a
    # windowed-chain op mix -- one xz doubling per bit plus one REAL differential addition
    # with a PROJECTIVE difference point (4M+2S) every M-th bit.  M=1 is the PRAC-like mix,
    # M=w+1 the ideal width-w NAF density.  RESULTS ARE WRONG (timing only).
    # Default 0 = probe off, correct kernel.
    set(ECM_PROBE_CHAIN_W "0" CACHE STRING
        "PROBE ONLY: chain op mix with one projective-difference add every M bits (wrong results)")
    target_compile_definitions(${target} PRIVATE ECM_PROBE_CHAIN_W=${ECM_PROBE_CHAIN_W})

    # Kernel launch/occupancy tunables (docs/performance/STAGE1.md).  TPB must
    # match the launch config in src/cuda/stage1/montgomery/runtime.cu, hence compile-time.  Defaults
    # are the MEASURED best from the 2026-09-25 sweep (M511/M761, 8192 curves, B1=1e5,
    # param3, GPU 1): the historical 256/4 measured 78.18 M curve-bits/s at M511, 128/1
    # measures 79.15 M, and blocks = curves/(TPB/TPI) is what actually drives throughput
    # (TPB=512 halves the block count and measures -15%).
    set(ECM_TPB "128" CACHE STRING "CUDA block size for the CGBN stage-1 kernel")
    set(ECM_MAX_ROTATION "1" CACHE STRING "CGBN MAX_ROTATION (limb rotation in the multiply)")
    target_compile_definitions(${target} PRIVATE ECM_TPB=${ECM_TPB} ECM_MAX_ROTATION=${ECM_MAX_ROTATION})

    # These controls only applied to the removed grouped source files. Refuse an
    # explicit request rather than silently ignoring it in generated modules.
    foreach(_legacy ECM_MAXRREG_SMALL ECM_MAXRREG_SUYAMA)
        set(${_legacy} "0" CACHE STRING "Removed grouped-only register override; must be 0")
        if(NOT "${${_legacy}}" STREQUAL "0")
            message(FATAL_ERROR "${_legacy}=${${_legacy}} requires the removed Stage1 grouped layout; generated modules preserve the per-kernel/default legacy-toolkit register policy")
        endif()
    endforeach()

    # ECM_TIERS was validated and normalized before source identity/configuration.
    if(NOT ECM_TIERS STREQUAL "")
        string(REPLACE "," ";" tier_list "${ECM_TIERS}")
        target_compile_definitions(${target} PRIVATE ECM_TIERS_RESTRICTED)
        foreach(tier IN LISTS tier_list)
            target_compile_definitions(${target} PRIVATE ECM_TIER_${tier})
            # The 512- and 1024-bit tiers are guarded by their CGBN TYPEDEF NAME, not by
            # their number (cgbn_params_small = 512, cgbn_params_medium = 1024), so
            # -DECM_TIERS=1024 used to define ECM_TIER_1024 while every guard asked for
            # ECM_TIER_medium: the tier list silently compiled NO 1024-bit kernel and the
            # dispatch fell through to the next tier (observed: a 991-bit N ran on the
            # 4608-bit suyama kernel, 5x slower, with t = 3617).  Define both spellings.
            if(tier STREQUAL "512")
                target_compile_definitions(${target} PRIVATE ECM_TIER_small)
            elseif(tier STREQUAL "1024")
                target_compile_definitions(${target} PRIVATE ECM_TIER_medium)
            endif()
        endforeach()
        message(STATUS "ecm_cuda: kernel tiers restricted to ${tier_list}")
    endif()

    # A/B override for the per-tier register budget.  0 = use the table in
    # cgbn_stage1_kernel.h (56 regs for <=2048-bit tiers, uncapped above); any other
    # value forces one __maxnreg__ target on EVERY tier (255 = explicitly uncapped).
    # NOTE: this is a *kernel* attribute, not a per-file --maxrregcount, which is why
    # it can be set per bit width; see docs/performance/STAGE1.md 5.7.
    set(ECM_REG_TARGET_FORCE "0" CACHE STRING "force one __maxnreg__ register target for all tiers (0 = per-tier table)")
    if(NOT ECM_REG_TARGET_FORCE STREQUAL "0")
        target_compile_definitions(${target} PRIVATE ECM_REG_TARGET_FORCE=${ECM_REG_TARGET_FORCE})
        message(STATUS "ecm_cuda: forcing __maxnreg__(${ECM_REG_TARGET_FORCE}) on every kernel tier")
    endif()

    # A/B the two orderings of the fused ladder step (same arithmetic; see the header).
    set(ECM_STEP_VARIANT "1" CACHE STRING "1 = double_add_v2 (historical), 2 = explicit-prep variant")
    target_compile_definitions(${target} PRIVATE ECM_STEP_VARIANT=${ECM_STEP_VARIANT})

    set(ECM_CGBN_SQUARE_BACKEND "0" CACHE STRING "Stage1 square experiment: 0 = original CGBN, 1 = carry-save square/REDC")
    if(NOT ECM_CGBN_SQUARE_BACKEND MATCHES "^[01]$")
        message(FATAL_ERROR "ECM_CGBN_SQUARE_BACKEND must be 0 or 1")
    endif()
    set(ECM_CGBN_SQUARE_LAYOUT "0" CACHE STRING "Split-square experiment: 0 = gathers, 1 = diagonal transpose, 2 = both transposes, 3 = cross first")
    if(NOT ECM_CGBN_SQUARE_LAYOUT MATCHES "^[0-3]$")
        message(FATAL_ERROR "ECM_CGBN_SQUARE_LAYOUT must be in [0,3]")
    endif()
    if(ECM_CGBN_SQUARE_BACKEND STREQUAL "1")
        target_compile_definitions(${target} PRIVATE ECM_CGBN_SQUARE_BACKEND=1 ECM_CGBN_SQUARE_LAYOUT=${ECM_CGBN_SQUARE_LAYOUT})
        message(STATUS "ecm_cuda: experimental carry-save square/REDC ENABLED, layout=${ECM_CGBN_SQUARE_LAYOUT}")
    endif()

    # param2 is a SECOND FULL COPY of every tier (2560..16384 included), i.e. a large slice of
    # the kernel compile time, and it is still opt-in at runtime (--gpu-param 2).  Set this to 1
    # to skip those instantiations entirely while working on the param0/param3 paths;
    # --gpu-param 2 then fails with an explicit "not compiled into this binary" error.
    set(ECM_NO_PARAM2 "0" CACHE STRING "1 = do not compile the param2 kernel instantiations")
    target_compile_definitions(${target} PRIVATE ECM_NO_PARAM2=${ECM_NO_PARAM2})
    if(ECM_NO_PARAM2)
        message(STATUS "ecm_cuda: param2 kernel instantiations DISABLED (-DECM_NO_PARAM2=1)")
    endif()

    # PROBE ONLY: price the param2-shaped kernel (5M+4S) on the param0 data path.  Wrong
    # results, timing only -- see docs/performance/STAGE1.md
    set(ECM_PARAM2SHAPE "0" CACHE STRING "PROBE ONLY: run the param2-shaped step on the param0 path")
    target_compile_definitions(${target} PRIVATE ECM_PARAM2SHAPE=${ECM_PARAM2SHAPE})

    # Mersenne fold domain for the suyama family (param0 + param2).  For N = 2^k - 1 the
    # Montgomery reduction of every modular multiply is replaced by a fold (2^k == 1), which
    # removes CGBN's Q*N chains -- the GPU analogue of the CPU IFMA fold domain.  Measured
    # -21%..-31% per modular multiply on the 4060 Laptop at 4608/5120/8192 bits
    # (tools/bench/cgbn_mers_fold_probe.cu, docs/performance/STAGE1.md).
    #
    # This is a WHOLE-BUILD switch: a binary built with -DECM_MERS_FOLD=1 only carries fold
    # kernels, so it REFUSES any N that is not 2^k - 1 and refuses --gpu-param 3
    # (src/cuda/stage1/montgomery/runtime.cu).  Default 0 keeps the historical Montgomery kernels.
    set(ECM_MERS_FOLD "0" CACHE STRING "1 = suyama family runs the Mersenne fold domain (N = 2^k-1 only)")
    target_compile_definitions(${target} PRIVATE ECM_MERS_FOLD=${ECM_MERS_FOLD})
    if(ECM_MERS_FOLD)
        message(STATUS "ecm_cuda: MERSENNE FOLD domain enabled for param0/param2 (-DECM_MERS_FOLD=1)")
    endif()

    # Pascal sm_60 / Maxwell workaround: with NDEBUG (Release), CUDA 12.x fails to
    # unroll one of CGBN's carry chains on the compute_60 PTX path, so CGBN emits
    # its intentional poison ("ASM_ERROR chain destructor: ... loop not unrolled")
    # and ptxas aborts with a parse error near 'destructor'. Undefining NDEBUG for
    # the CUDA TUs restores unrolling. compute_61/70/80/89 are unaffected, so we
    # only apply it when an architecture <= 60 is targeted.
    set(_ecm_cuda_low_arch OFF)
    foreach(_a IN LISTS ECM_CUDA_ARCHITECTURES)
        string(REGEX MATCH "^[0-9]+" _an "${_a}")
        if(_an AND (_an LESS 61))
            set(_ecm_cuda_low_arch ON)
        endif()
    endforeach()
    if(_ecm_cuda_low_arch)
        target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-UNDEBUG>)
        message(STATUS "ecm_cuda: undefining NDEBUG for CUDA (sm<=60 CGBN chain-unroll workaround)")
    endif()

    # Register cap for the CGBN stage-1 kernel (docs/performance/STAGE1.md).  The
    # occupancy sweep showed throughput tracks the number of resident blocks, so trading a
    # few registers (spills) for more warps per SM can pay off.  0 = compiler default.
    set(ECM_MAXRREG "0" CACHE STRING "nvcc --maxrregcount for ecm_cuda (0 = default)")
    if(NOT ECM_MAXRREG STREQUAL "0")
        target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--maxrregcount=${ECM_MAXRREG}>)
    endif()

    # The CUDA compiler and the C++-only toolkit includes above already provide cuda.h.
    target_link_libraries(${target} ${GMP_LIBRARY} $<TARGET_FILE:CUDA::cuda_driver>)
    if(WIN32)
        target_link_libraries(${target} shell32)
    endif()
    target_link_libraries(${target} ecm_prpll_builder)
    if(ECM_PRPLL_NVRTC_RUNTIME)
        add_custom_command(TARGET ${target} POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${ECM_PRPLL_NVRTC_RUNTIME} "$<TARGET_FILE_DIR:${target}>" VERBATIM)
    endif()

    if(MSVC)
        # indicators.hpp uses Unicode block glyphs; force UTF-8 for host C++ TUs.
        target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/utf-8>)
        target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--ptxas-options=-v>)
    endif()

    # Keep the runtime from the same prefix as the selected GMP import library.
    # OPENSSL_ROOT_DIR may point at a different (generic vs Zen3) GMP build.
    get_filename_component(_ecm_cuda_gmp_lib_dir "${GMP_LIBRARY}" DIRECTORY)
    get_filename_component(_ecm_cuda_gmp_dll "${_ecm_cuda_gmp_lib_dir}/../bin/gmp-10.dll" ABSOLUTE)
    if(MSVC AND EXISTS "${_ecm_cuda_gmp_dll}")
        add_custom_command(TARGET ${target} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${_ecm_cuda_gmp_dll}"
                "$<TARGET_FILE_DIR:${target}>"
            COMMENT "Copying GMP DLL to ecm_cuda output dir")
    endif()

    message(STATUS "ecm_cuda enabled (CUDA arch ${ECM_CUDA_ARCHITECTURES}, Stage1 backends ${ECM_CUDA_STAGE1_BACKENDS})")
endfunction()

if(ECM_ENABLE_CUDA OR ECM_BUILD_CUDA_STAGE1_MODULE)
    set(ECM_CUDA_STAGE1_BACKENDS "all" CACHE STRING "CUDA Stage1 backends: all or ntt")
    set_property(CACHE ECM_CUDA_STAGE1_BACKENDS PROPERTY STRINGS all ntt)
    set(CGBN_INCLUDE_DIR "${CMAKE_SOURCE_DIR}/third_party/cgbn/include" CACHE PATH "CGBN include directory")
    if(NOT EXISTS "${CGBN_INCLUDE_DIR}/cgbn/cgbn.h")
        message(FATAL_ERROR "CGBN header not found at ${CGBN_INCLUDE_DIR}/cgbn/cgbn.h")
    endif()
    option(ECM_CUDA_ENABLE_PRAC "Build Montgomery PARAM0 PRAC and resident Stage1 kernels" ON)

    include("${CMAKE_SOURCE_DIR}/tools/build/internal/cuda_timing.cmake")
    if(ECM_CUDA_STAGE1_BACKENDS STREQUAL "ntt")
        if(ECM_BUILD_CUDA_STAGE1_MODULE)
            message(FATAL_ERROR "The NTT-only configuration supports the standalone CUDA Stage1 worker")
        endif()
        set(ECM_STAGE1_CUDA_SOURCES ${ECM_STAGE1_CUDA_NTT_SOURCES})
    elseif(ECM_CUDA_STAGE1_BACKENDS STREQUAL "all")
        if(DEFINED ECM_CUDA_ISOLATE_TIERS AND NOT ECM_CUDA_ISOLATE_TIERS)
            message(FATAL_ERROR "Stage1 grouped layout was removed; use generated modules in a new build directory")
        endif()
        include("${CMAKE_SOURCE_DIR}/tools/build/internal/cuda_modules.cmake")
        ecm_stage1_generate_modules()
    else()
        message(FATAL_ERROR "ECM_CUDA_STAGE1_BACKENDS must be all or ntt")
    endif()
    find_package(CUDAToolkit REQUIRED)
    add_subdirectory(third_party/prpll)

    if(ECM_ENABLE_CUDA)
        add_executable(ecm_cuda
            ${ECM_STAGE1_COMMON_SOURCES}
            ${ECM_STAGE1_CUDA_SOURCES})
        ecm_stage1_identity_sidecar(ecm_cuda)

        if(ECM_CUDA_STAGE1_BACKENDS STREQUAL "all")
            if(ECM_CUDA_ENABLE_PRAC)
                add_library(ecm_cuda_prac OBJECT ${ECM_STAGE1_PRAC_SOURCES})
                target_sources(ecm_cuda PRIVATE $<TARGET_OBJECTS:ecm_cuda_prac>)
            else()
                target_sources(ecm_cuda PRIVATE ${ECM_STAGE1_PRAC_DISABLED_SOURCES})
            endif()
        endif()
        ecm_configure_cuda_stage1(ecm_cuda)
    endif()

    if(ECM_BUILD_CUDA_STAGE1_MODULE)
        set(_module_prac_sources ${ECM_STAGE1_PRAC_DISABLED_SOURCES})
        if(ECM_CUDA_ENABLE_PRAC)
            set(_module_prac_sources ${ECM_STAGE1_PRAC_SOURCES})
        endif()
        add_library(ecm_cuda_module SHARED)
        ecm_stage1_module_target(ecm_cuda_module ecm_cuda
            ${ECM_STAGE1_CUDA_SOURCES} ${_module_prac_sources} ${ECM_STAGE2_PRODUCTION_SOURCES})
        set_target_properties(ecm_cuda_module PROPERTIES CUDA_RUNTIME_LIBRARY Static)
        target_compile_options(ecm_cuda_module PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:-O3;-Xcompiler=/utf-8>")
        ecm_configure_cuda_stage1(ecm_cuda_module)
        set(_runtime_names "")
        foreach(_runtime IN LISTS ECM_PRPLL_NVRTC_RUNTIME)
            get_filename_component(_name "${_runtime}" NAME)
            string(APPEND _runtime_names "${_name}\n")
        endforeach()
        file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/cuda-module-runtime.txt" CONTENT "${_runtime_names}")
        add_custom_target(ecm_cuda_module_payload ALL
            COMMAND ${CMAKE_COMMAND} -E copy_if_different ${ECM_PRPLL_NVRTC_RUNTIME} "$<TARGET_FILE_DIR:ecm_cuda_module>"
            DEPENDS ecm_cuda_module VERBATIM)
    endif()

endif()

# ===========================================================================
# Optional helper targets: bench / test / disasm.
#
# Keep executable output locations stable across the tools and test projects.
# Tests follow ECM_BUILD_TOOLS by default on first configure. Independent
# EXCLUDE_FROM_ALL fixtures can still be requested explicitly by build scripts.
function(ecm_tool_output_root target)
    set_target_properties(${target} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endfunction()

if(ECM_BUILD_TOOLS)
    add_executable(prepare_prac_cache
        tools/gen/prepare_prac_cache.cpp
        src/common/stage1/montgomery/prac/ecm_prac_plan.cpp
        src/common/stage1/scalar.cpp
        src/io/exponent_cache.cpp
        src/io/files.cpp)
    target_include_directories(prepare_prac_cache PRIVATE include src)
    ecm_target_link_gmp(prepare_prac_cache)
    ecm_tool_output_root(prepare_prac_cache)
    add_executable(naf_work tools/stat/naf_work.cpp src/common/stage1/scalar.cpp)
    target_include_directories(naf_work PRIVATE include)
    ecm_target_link_gmp(naf_work)
    ecm_tool_output_root(naf_work)
    add_subdirectory(tools/bench)
endif()
if(ECM_BUILD_TESTS)
    add_subdirectory(test)
endif()
if(ECM_BUILD_TOOLS)
    add_subdirectory(tools/disasm)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    set(_bench_generated "${CMAKE_BINARY_DIR}/${ECM_RESOURCE_opencl}/bench/mp_addsub/generated")
    set(_bench_unroll "${_bench_generated}/add_fused_unroll_manual.cl"
                      "${_bench_generated}/sub_fused_unroll_manual.cl")
    add_custom_command(OUTPUT ${_bench_unroll}
        COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_SOURCE_DIR}/tools/gen/generate_opencl.py"
                --bench --output "${CMAKE_BINARY_DIR}/${ECM_RESOURCE_opencl}"
        DEPENDS tools/gen/generate_opencl.py tools/gen/gen_mp_add_mod_unroll.py
                tools/gen/gen_mp_sub_mod_unroll.py
        VERBATIM)
    add_custom_target(ecm_opencl_tool_resources
        COMMAND ${CMAKE_COMMAND} -E copy_directory
            "${CMAKE_SOURCE_DIR}/kernels/opencl/bench"
            "${CMAKE_BINARY_DIR}/${ECM_RESOURCE_opencl}/bench"
        DEPENDS ${_bench_unroll}
        COMMENT "Syncing OpenCL tool resources")
    foreach(_tool opencl_ecm_addsub opencl_ecm_montsqr main
                  opencl_asm_selftest opencl_mont_isa_export opencl_addsub_isa_export)
        add_dependencies(${_tool} ecm_opencl_tool_resources)
    endforeach()
    message(STATUS "tools: benchmark and disassembly targets enabled (ECM_BUILD_TOOLS=ON)")
else()
    message(STATUS "tools: benchmark and disassembly targets disabled (ECM_BUILD_TOOLS=OFF)")
endif()
# ===========================================================================
# ecm_gui -- the graphical front-end (docs/usage/GUI.md).
#
# Deliberately independent of ECM_BUILD_TOOLS: it is a deliverable, not a helper,
# and it is Windows-only (Dear ImGui + Win32 + Direct3D 11 + NVML).
# It must NEVER break a configure on a machine that cannot build it: the sources
# live in an optional vendored tree (third_party/imgui) and a missing tree only
# turns this target off, with a status message.
# ===========================================================================
option(ECM_BUILD_GUI "Build the ecm_gui front-end (Windows only, needs third_party/imgui)" ON)
set(ECM_IMGUI_DIR "${CMAKE_SOURCE_DIR}/third_party/imgui" CACHE PATH
    "Dear ImGui source directory used by ecm_gui (docking branch)")

if(NOT ECM_BUILD_GUI)
    message(STATUS "gui: disabled (ECM_BUILD_GUI=OFF)")
elseif(NOT WIN32)
    message(STATUS "gui: skipped (ecm_gui is Windows-only for now; see docs/usage/GUI.md)")
elseif(NOT EXISTS "${ECM_IMGUI_DIR}/imgui.h")
    message(STATUS "gui: skipped -- ${ECM_IMGUI_DIR}/imgui.h not found. Vendor Dear ImGui "
                   "(docking branch) there; see third_party/imgui/README.md")
else()
    add_subdirectory(src/gui/legacy)
    message(STATUS "gui: ecm_gui enabled (ImGui from ${ECM_IMGUI_DIR})")
endif()

# Shared optional order/factor diagnostics; math library stays in its own host.
if(WIN32)
    set(ECM_DIAGNOSTICS_GMP_ROOT "${ECM_WINDOWS_GMP_ROOT}" CACHE PATH "Diagnostic host GMP prefix" FORCE)
    add_subdirectory(src/diagnostics)
    foreach(_worker ecm ecm_cuda ecm_cuda_stage2 ecm_opencl_stage2)
        if(TARGET ${_worker})
            add_dependencies(${_worker} ecm_diagnostics_runtime)
        endif()
    endforeach()
endif()

# GUI v2 is opt-in and independent of the legacy GUI target and its renderer.
option(ECM_BUILD_GUI_V2 "Build the independent Win32/Vulkan GUI v2" OFF)
if(ECM_BUILD_GUI_V2)
    add_subdirectory(src/gui/v2)
endif()

# Explicit targets must run the guard too (not only the default ALL build).
foreach(_ecm_config_target ecm ecm_cuda ecm_cuda_module ecm_opencl_module ecm_cpu_stage2 ecm_cuda_stage2 ecm_opencl_stage2 ecm_gui ecm_gui_v2)
    if(TARGET ${_ecm_config_target})
        add_dependencies(${_ecm_config_target} ecm_config_check)
    endif()
endforeach()

# Export object owners for build/dependency identity without changing CUDA flags.
ecm_cuda_write_target_graph()

if(TARGET ecm_cuda_prac)
    add_dependencies(ecm_cuda_prac ecm_config_check)
    foreach(_property INCLUDE_DIRECTORIES COMPILE_DEFINITIONS COMPILE_OPTIONS
            CXX_STANDARD CXX_STANDARD_REQUIRED CUDA_STANDARD CUDA_STANDARD_REQUIRED CUDA_ARCHITECTURES)
        get_target_property(_value ecm_cuda ${_property})
        if(NOT _value STREQUAL "_value-NOTFOUND")
            set_property(TARGET ecm_cuda_prac PROPERTY ${_property} "${_value}")
        endif()
    endforeach()
endif()
