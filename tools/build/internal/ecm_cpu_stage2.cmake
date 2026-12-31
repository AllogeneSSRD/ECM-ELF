option(ECM_CPU_GW_POLY "Build GWNUM/polymult CPU Stage2 backend" OFF)
if(ECM_CPU_GW_POLY AND NOT MSVC)
    message(FATAL_ERROR "The static GWNUM/polymult CPU Stage2 backend requires Windows MSVC")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/ecm_libecm.cmake")
file(READ "${ECM_LIBECM_SOURCE_DIR}/ecm-ecm.h" _ecm_internal_header)
string(REGEX MATCH "#define NTT_SIZE_THRESHOLD +([0-9]+)" _ecm_ntt_match "${_ecm_internal_header}")
if(NOT _ecm_ntt_match)
    message(FATAL_ERROR "Cannot read GMP-ECM NTT limb threshold")
endif()
set(_ecm_ntt_threshold "${CMAKE_MATCH_1}")
get_filename_component(_ecm_repo "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
execute_process(COMMAND git rev-parse --short=12 HEAD WORKING_DIRECTORY "${_ecm_repo}"
    OUTPUT_VARIABLE _ecm_build_id OUTPUT_STRIP_TRAILING_WHITESPACE)
if(NOT _ecm_build_id)
    set(_ecm_build_id development)
endif()
file(SHA256 "${_ecm_repo}/src/application/stage2/cpu_driver.cpp" _ecm_source_id)
foreach(_shared
    include/ecm/stage2_gw_abi.h
    src/application/stage2/queue.cpp
    src/application/stage2/process_control.cpp
    src/common/stage2/input.cpp
    src/application/stage2/queue_paths.h
    src/io/worktodo.cpp
    src/io/stage2_checkpoint.cpp
    src/cpu/stage2/eds.c
    src/cpu/stage2/eds.h
    src/cpu/stage2/eds_gw_core.inc
    src/cpu/stage2/pm1_gw_core.inc
    src/common/stage2/pm1_plan.h
    src/io/pm1_saves.cpp
    src/application/stage2/pm1_driver.cpp
    src/cpu/stage2/gwpoly_loader.cpp
    src/cpu/gwnum/gwnum_curve.cpp
    src/cpu/stage1/edwards/ecm_edwards_cpu.cpp
    src/common/curve/edwards_init.h
    src/cpu/stage2/giant_range.h
    src/cpu/stage2/component_cost.h
    src/cpu/stage2/runtime_tune.h
    src/cpu/stage2/runtime_tune.cpp
    src/cpu/stage2/thread_layout.h
    src/common/tune/sections.h
    src/common/tune/tune_matrix_text.h
    include/ecm/io/results.h
    src/io/results.cpp
    src/io/json.h
    include/ecm/platform/program_version.h)
    file(SHA256 "${_ecm_repo}/${_shared}" _ecm_shared_hash)
    string(APPEND _ecm_source_id "${_ecm_shared_hash}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_ecm_repo}/${_shared}")
endforeach()
string(SHA256 _ecm_source_id "${_ecm_source_id}")
string(SUBSTRING "${_ecm_source_id}" 0 12 _ecm_source_id)
string(APPEND _ecm_build_id ".cpu-s2.${_ecm_source_id}")
if(ECM_CPU_GW_POLY)
    set(ECM_GWNUM_ROOT "${_ecm_repo}/.refactor/p95v3106b01.source/gwnum" CACHE PATH "GWNUM/polymult include and x64 libraries")
    set(_ecm_gw_identity "")
    foreach(_file "${_ecm_repo}/src/cpu/stage2/gwpoly.cpp" "${_ecm_repo}/src/cpu/stage2/gwpoly.h"
                  "${_ecm_repo}/src/cpu/stage2/eds_gw_core.inc"
                  "${_ecm_repo}/src/cpu/stage2/pm1_gw_core.inc"
                  "${ECM_GWNUM_ROOT}/gwnum64.lib" "${ECM_GWNUM_ROOT}/polymult64.lib")
        file(SHA256 "${_file}" _ecm_hash)
        string(APPEND _ecm_gw_identity "${_ecm_hash}")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_file}")
    endforeach()
    string(SHA256 _ecm_gw_identity "${_ecm_gw_identity}")
    string(SUBSTRING "${_ecm_gw_identity}" 0 12 _ecm_gw_identity)
    string(APPEND _ecm_build_id ".gw.${_ecm_gw_identity}")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_ecm_repo}/src/application/stage2/cpu_driver.cpp")
add_executable(ecm_cpu_stage2 "${_ecm_repo}/src/application/stage2/cpu_driver.cpp"
    "${_ecm_repo}/src/application/stage2/pm1_driver.cpp"
    "${_ecm_repo}/src/application/stage2/queue.cpp"
    "${_ecm_repo}/src/application/stage2/process_control.cpp"
    "${_ecm_repo}/src/common/stage2/input.cpp"
    "${_ecm_repo}/src/cpu/stage2/runtime_tune.cpp"
    "${_ecm_repo}/src/platform/fingerprint.cpp"
    "${_ecm_repo}/src/io/stage2_checkpoint.cpp"
    "${_ecm_repo}/src/io/worktodo.cpp"
    "${_ecm_repo}/src/io/config.cpp"
    "${_ecm_repo}/src/common/stage1/selection.cpp"
    "${_ecm_repo}/src/cpu/gwnum/gwnum_curve.cpp"
    "${_ecm_repo}/src/cpu/stage1/edwards/ecm_edwards_cpu.cpp"
    "${_ecm_repo}/src/io/results.cpp"
    "${_ecm_repo}/src/io/save.cpp"
    "${_ecm_repo}/src/io/files.cpp"
    "${_ecm_repo}/src/io/expression.cpp"
    "${_ecm_repo}/src/io/stage1_checkpoint.cpp"
    "${_ecm_repo}/src/io/pm1_saves.cpp"
    "${_ecm_repo}/src/platform/logging.cpp"
    "${_ecm_repo}/src/common/runtime_config.cpp"
    "${_ecm_repo}/src/platform/stop.cpp")
set_target_properties(ecm_cpu_stage2 PROPERTIES OUTPUT_NAME ecm_stage2)
get_filename_component(_ecm_gmp_lib_dir "${GMP_LIBRARY}" DIRECTORY)
if(EXISTS "${_ecm_gmp_lib_dir}/../bin/gmp-10.dll")
    add_custom_command(TARGET ecm_cpu_stage2 POST_BUILD COMMAND "${CMAKE_COMMAND}" -E copy_if_different
        "${_ecm_gmp_lib_dir}/../bin/gmp-10.dll" "$<TARGET_FILE_DIR:ecm_cpu_stage2>")
endif()
target_compile_features(ecm_cpu_stage2 PRIVATE cxx_std_17)
# Public host contracts; <ecm.h> remains the third-party libecm header.
target_include_directories(ecm_cpu_stage2 PRIVATE "${_ecm_repo}/include" "${_ecm_repo}/src")
target_compile_definitions(ecm_cpu_stage2 PRIVATE ECM_GWNUM_EDWARDS_ONLY _CRT_SECURE_NO_WARNINGS "ECM_BUILD_ID=\"${_ecm_build_id}\"" "ECM_LIBECM_NTT_THRESHOLD=${_ecm_ntt_threshold}")
target_link_libraries(ecm_cpu_stage2 PRIVATE ecm_cpu_library)
if(MSVC)
    target_compile_options(ecm_cpu_stage2 PRIVATE /O2 /openmp /utf-8)
else()
    find_package(OpenSSL REQUIRED)
    target_link_libraries(ecm_cpu_stage2 PRIVATE OpenSSL::Crypto)
endif()
if(NOT ECM_CPU_GW_POLY)
    target_sources(ecm_cpu_stage2 PRIVATE "${_ecm_repo}/src/cpu/stage2/gwpoly_loader.cpp")
endif()
if(ECM_CPU_GW_POLY)
    foreach(_library gwnum64 polymult64)
        if(NOT EXISTS "${ECM_GWNUM_ROOT}/${_library}.lib")
            message(FATAL_ERROR "Missing GWNUM dependency: ${ECM_GWNUM_ROOT}/${_library}.lib")
        endif()
    endforeach()
    set_property(TARGET ecm_cpu_stage2 ecm_cpu_library PROPERTY MSVC_RUNTIME_LIBRARY MultiThreaded)
    target_sources(ecm_cpu_stage2 PRIVATE "${_ecm_repo}/src/cpu/stage2/gwpoly.cpp")
    target_include_directories(ecm_cpu_stage2 PRIVATE "${ECM_GWNUM_ROOT}")
    target_link_libraries(ecm_cpu_stage2 PRIVATE "${ECM_GWNUM_ROOT}/polymult64.lib" "${ECM_GWNUM_ROOT}/gwnum64.lib" advapi32)
endif()
