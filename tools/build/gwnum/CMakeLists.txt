cmake_minimum_required(VERSION 3.20)
project(ecm_gwnum LANGUAGES CXX)

if(NOT (WIN32 AND MSVC AND MSVC_CXX_ARCHITECTURE_ID STREQUAL "x64"))
    message(FATAL_ERROR "The GWNUM Stage1 DLL requires Windows x64 MSVC")
endif()

get_filename_component(ECM_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
set(ECM_GWNUM_ROOT "${ECM_ROOT}/.refactor/p95v3106b01.source/gwnum"
    CACHE PATH "GWNUM 31.6 headers and Windows x64 library")
foreach(_file gwnum.h gwnum64.lib)
    if(NOT EXISTS "${ECM_GWNUM_ROOT}/${_file}")
        message(FATAL_ERROR "Missing GWNUM 31.6 dependency: ${ECM_GWNUM_ROOT}/${_file}")
    endif()
endforeach()

add_library(ecm_gwnum MODULE "${ECM_ROOT}/src/cpu/gwnum/gwnum_plugin.cpp"
    "${ECM_ROOT}/src/cpu/gwnum/gwnum_fft_bench.cpp")
file(SHA256 "${ECM_GWNUM_ROOT}/gwnum64.lib" _fft_build)
string(SUBSTRING "${_fft_build}" 0 16 _fft_build)
target_compile_definitions(ecm_gwnum PRIVATE "ECM_GW_FFT_BUILD=\"${_fft_build}\"")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${ECM_GWNUM_ROOT}/gwnum64.lib")
set(_loop_identity "${_fft_build}")
foreach(_file "src/cpu/gwnum/gwnum_plugin.cpp" "src/cpu/gwnum/gwnum_curve.cpp" "src/cpu/gwnum/gwnum_isa_mask.h"
              "include/ecm/platform/cpu_isa.h"
              "src/cpu/gwnum/stage1_layout.h" "src/cpu/gwnum/stage1_profile.h"
              "src/cpu/gwnum/gwnum_curve.h" "src/cpu/gwnum/stage1_tune.h" "src/cpu/stage1/edwards/ecm_edwards_cpu.cpp")
    file(SHA256 "${ECM_ROOT}/${_file}" _hash)
    string(APPEND _loop_identity "${_hash}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${ECM_ROOT}/${_file}")
endforeach()
string(SHA256 _hash "${_loop_identity}")
string(SUBSTRING "${_hash}" 0 16 _loop_build)
target_compile_definitions(ecm_gwnum PRIVATE "ECM_GW_LOOP_BUILD=\"${_loop_build}\"")
target_compile_features(ecm_gwnum PRIVATE cxx_std_17)
target_include_directories(ecm_gwnum PRIVATE "${ECM_ROOT}/include" "${ECM_GWNUM_ROOT}")
target_link_libraries(ecm_gwnum PRIVATE "${ECM_GWNUM_ROOT}/gwnum64.lib" advapi32)
option(ECM_GW_STAGE2 "Include the Edwards Stage2 polynomial engine" OFF)
if(ECM_GW_STAGE2)
    set(_cpu "${ECM_ROOT}/src/cpu/stage2")
    set(ECM_GW_GMP_ROOT "${ECM_ROOT}/third_party/gmp-fat/dist"
        CACHE PATH "GMP installation for the Stage2 plugin")
    target_sources(ecm_gwnum PRIVATE "${_cpu}/gwpoly.cpp" "${_cpu}/gwpoly_plugin.cpp")
    target_include_directories(ecm_gwnum PRIVATE "${ECM_GW_GMP_ROOT}/include")
    target_link_libraries(ecm_gwnum PRIVATE "${ECM_GW_GMP_ROOT}/lib/gmp.lib" "${ECM_GWNUM_ROOT}/polymult64.lib")
    set(_identity "")
    foreach(_file "${_cpu}/gwpoly.cpp" "${_cpu}/gwpoly_plugin.cpp" "${_cpu}/gwpoly.h" "${_cpu}/giant_range.h"
                  "${_cpu}/polymult_probe.inc" "${ECM_ROOT}/include/ecm/polymult_abi.h"
                  "${_cpu}/eds_gw_core.inc" "${_cpu}/eds.c" "${_cpu}/eds.h"
                  "${_cpu}/pm1_gw_core.inc" "${ECM_ROOT}/src/common/stage2/pm1_plan.h"
                  "${ECM_ROOT}/include/ecm/stage2_gw_abi.h" "${ECM_ROOT}/include/ecm/gwnum_fft_abi.h"
                  "${ECM_ROOT}/include/ecm/platform/cpu_isa.h" "${ECM_ROOT}/src/cpu/gwnum/gwnum_isa_mask.h"
                  "${ECM_ROOT}/src/cpu/gwnum/gwnum_fft_layout.h" "${ECM_GWNUM_ROOT}/gwnum64.lib"
                  "${ECM_GWNUM_ROOT}/polymult64.lib")
        file(SHA256 "${_file}" _hash)
        string(APPEND _identity "${_hash}")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_file}")
    endforeach()
    string(SHA256 _hash "${_identity}")
    string(SUBSTRING "${_hash}" 0 16 _hash)
    target_compile_definitions(ecm_gwnum PRIVATE "ECM_GW_BUILD=\"gwnum.dll Stage2 ABI=1/2/3/4/5/6 build=${_hash}\"")
endif()
# Match the CRT used by the upstream Windows static library.
set_target_properties(ecm_gwnum PROPERTIES
    OUTPUT_NAME gwnum
    MSVC_RUNTIME_LIBRARY MultiThreaded)
