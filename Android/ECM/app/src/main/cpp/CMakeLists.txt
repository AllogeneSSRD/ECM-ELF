cmake_minimum_required(VERSION 3.22.1)
project("ecm")

cmake_path(SET MPA_ROOT NORMALIZE "${CMAKE_CURRENT_LIST_DIR}/../../../../../..")

find_path(ECM_ANDROID_OPENCL_HEADERS CL/cl.h
    HINTS "${ECM_ANDROID_GMP_ROOT}/../x64-windows/include"
    NO_CMAKE_FIND_ROOT_PATH REQUIRED)

set(ECM_ANDROID_GMP_ROOT "${ECM_ANDROID_GMP_ROOT}" CACHE PATH
    "Prefix with include/gmp.h and lib/libgmp.a (e.g. vcpkg arm64-android)")

message(STATUS "ECM Android: ECM_ANDROID_GMP_ROOT='${ECM_ANDROID_GMP_ROOT}'")

add_library(${CMAKE_PROJECT_NAME} SHARED
        native-lib.cpp
        jni_utf8.cpp
        opencl_loader.cpp
        opencl_program_cache.cpp
        opencl_probe.cpp
        kernel_assets.cpp
        sys_gpu_stats.cpp
        ecm_android_run.cpp
        ecm_android_ntt.cpp
        opencl_android_shim.cpp
        opencl_ecm_log_android.cpp)

target_compile_features(${CMAKE_PROJECT_NAME} PRIVATE cxx_std_17)
target_compile_definitions(${CMAKE_PROJECT_NAME} PRIVATE __ANDROID__ CL_TARGET_OPENCL_VERSION=120)

target_include_directories(${CMAKE_PROJECT_NAME} PRIVATE
        "${CMAKE_CURRENT_LIST_DIR}"
        "${ECM_ANDROID_OPENCL_HEADERS}"
        "${MPA_ROOT}/include"
        "${MPA_ROOT}/src"
        "${MPA_ROOT}/src/opencl/runtime")
target_sources(${CMAKE_PROJECT_NAME} PRIVATE
    "${MPA_ROOT}/src/io/files.cpp" "${MPA_ROOT}/src/platform/stop.cpp")

set(_ECM_GMP_HEADER "${ECM_ANDROID_GMP_ROOT}/include/gmp.h")
set(_ECM_GMP_LIB "${ECM_ANDROID_GMP_ROOT}/lib/libgmp.a")

if(ECM_ANDROID_GMP_ROOT AND EXISTS "${_ECM_GMP_HEADER}" AND EXISTS "${_ECM_GMP_LIB}")
    message(STATUS "ECM Android: GMP found at ${ECM_ANDROID_GMP_ROOT}")
    target_compile_definitions(${CMAKE_PROJECT_NAME} PRIVATE
        ECM_HAVE_GMP=1 ECM_HAS_OPENCL_STAGE1_NTT=1 ECM_OPENCL_PRPLL=1)
    add_library(ecm_android_opencl_headers INTERFACE)
    target_include_directories(ecm_android_opencl_headers INTERFACE "${ECM_ANDROID_OPENCL_HEADERS}")
    add_library(OpenCL::OpenCL ALIAS ecm_android_opencl_headers)
    set(ECM_BUILD_OPENCL_PRPLL ON)
    set(ECM_PRPLL_REPO_ROOT "${MPA_ROOT}")
    function(ecm_track_nmake_host_dependencies target)
    endfunction()
    add_subdirectory("${MPA_ROOT}/third_party/prpll" prpll)
    target_link_libraries(${CMAKE_PROJECT_NAME} PRIVATE ecm_opencl_prpll)
    target_include_directories(${CMAKE_PROJECT_NAME} PRIVATE "${MPA_ROOT}/third_party/prpll/src")
    set_source_files_properties("${MPA_ROOT}/src/opencl/ntt/prpll.cpp"
        PROPERTIES COMPILE_OPTIONS "-std=c++20")
    target_include_directories(${CMAKE_PROJECT_NAME} BEFORE PRIVATE "${ECM_ANDROID_GMP_ROOT}/include")
    target_sources(${CMAKE_PROJECT_NAME} PRIVATE
            "${MPA_ROOT}/src/io/expression.cpp"
            "${MPA_ROOT}/src/opencl/stage1/montgomery/engine.cpp"
            "${MPA_ROOT}/src/opencl/stage1/montgomery/plan.cpp"
            "${MPA_ROOT}/src/opencl/stage1/montgomery/program.cpp"
            "${MPA_ROOT}/src/common/stage1/sigma.cpp"
            "${MPA_ROOT}/src/common/stage1/selection.cpp"
            "${MPA_ROOT}/src/common/stage1/libecm_compat.cpp"
            "${MPA_ROOT}/src/opencl/stage1/montgomery/checkpoint.cpp"
            "${MPA_ROOT}/src/io/stage1_checkpoint.cpp"
            "${MPA_ROOT}/src/io/results.cpp"
            "${MPA_ROOT}/src/io/worktodo.cpp"
            "${MPA_ROOT}/src/io/pm1_saves.cpp"
            "${MPA_ROOT}/src/io/exponent_cache.cpp"
            "${MPA_ROOT}/src/common/group_order/group_order.cpp"
            "${MPA_ROOT}/src/common/group_order/backends.cpp"
            "${MPA_ROOT}/src/common/stage1/options.cpp"
            "${MPA_ROOT}/src/common/stage1/task.cpp"
            "${MPA_ROOT}/src/common/stage1/computation.cpp"
            "${MPA_ROOT}/src/common/stage1/progress.cpp"
            "${MPA_ROOT}/src/common/stage1/scalar.cpp"
            "${MPA_ROOT}/src/common/stage1/ntt/batches.cpp"
            "${MPA_ROOT}/src/cpu/stage1/edwards/ecm_edwards_cpu.cpp"
            "${MPA_ROOT}/src/cpu/stage1/montgomery/ecm_mont_cpu.cpp"
            "${MPA_ROOT}/src/cpu/gwnum/gwnum_curve.cpp"
            "${MPA_ROOT}/src/opencl/ntt/runtime.cpp"
            "${MPA_ROOT}/src/opencl/ntt/mersenne.cpp"
            "${MPA_ROOT}/src/opencl/ntt/prpll.cpp"
            "${MPA_ROOT}/src/opencl/stage1/ntt/point.cpp"
            "${MPA_ROOT}/src/opencl/stage1/ntt/point_prpll.cpp"
            "${MPA_ROOT}/src/opencl/stage1/ntt/point_tile.cpp"
            "${MPA_ROOT}/src/opencl/stage1/ntt/pm1.cpp"
            "${MPA_ROOT}/src/opencl/stage1/ntt/tune.cpp"
            "${MPA_ROOT}/src/opencl/stage1/ntt/workflow.cpp"
            "${MPA_ROOT}/src/io/save.cpp"
            "${MPA_ROOT}/src/opencl/stage1/montgomery/debug_utils.cpp"
            "${MPA_ROOT}/src/opencl/stage1/montgomery/montgomery.cpp"
            "${MPA_ROOT}/src/opencl/arithmetic/limb24.cpp"
            "${MPA_ROOT}/src/opencl/arithmetic/path_registry.cpp"
            "${MPA_ROOT}/src/ecm/application/configuration/runtime.cpp"
            "${MPA_ROOT}/src/opencl/diagnostics/selftest.cpp"
            "${MPA_ROOT}/src/opencl/runtime/runtime.cpp")
    target_link_libraries(${CMAKE_PROJECT_NAME} PRIVATE "${_ECM_GMP_LIB}")
else()
    message(STATUS "ECM Android: GMP not found (header=${_ECM_GMP_HEADER})")
    message(STATUS "ECM Android: pass -DECM_ANDROID_GMP_ROOT=... from Gradle; see docs/DEV_GMP_SETUP.md")
endif()

target_link_libraries(${CMAKE_PROJECT_NAME} PRIVATE
        android
        log
        dl)

target_link_options(${CMAKE_PROJECT_NAME} PRIVATE "-Wl,-z,max-page-size=16384")
