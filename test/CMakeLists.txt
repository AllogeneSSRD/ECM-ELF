# Native test targets share the root project toolchain and output directory.
add_executable(stage1_selection_test stage1/stage1_selection_test.cpp
    ${CMAKE_SOURCE_DIR}/src/common/stage1/selection.cpp)
target_include_directories(stage1_selection_test PRIVATE ${CMAKE_SOURCE_DIR}/include)
ecm_tool_output_root(stage1_selection_test)

add_executable(ntt_batch_policy_test stage1/ntt_batch_policy_test.cpp)
target_include_directories(ntt_batch_policy_test PRIVATE ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/src)
ecm_tool_output_root(ntt_batch_policy_test)

set(_ifma_arithmetic ${CMAKE_SOURCE_DIR}/src/cpu/arithmetic/ifma/modular_ifma.cpp)
add_executable(cpu_stage1_field_check backend/cpu/cpu_stage1_field_check.cpp ${_ifma_arithmetic})
target_include_directories(cpu_stage1_field_check PRIVATE ${CMAKE_SOURCE_DIR}/src)
ecm_target_link_gmp(cpu_stage1_field_check)
ecm_tool_output_root(cpu_stage1_field_check)
if(MSVC)
    target_compile_options(cpu_stage1_field_check PRIVATE /utf-8)
    set_source_files_properties(${_ifma_arithmetic} PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
else()
    set_source_files_properties(${_ifma_arithmetic} PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512ifma;-mavx512dq")
endif()
unset(_ifma_arithmetic)

set(_ibdwt_avx2 ${CMAKE_SOURCE_DIR}/src/cpu/arithmetic/ibdwt/ibdwt_avx2.cpp)
set(_ibdwt_avx512 ${CMAKE_SOURCE_DIR}/src/cpu/arithmetic/ibdwt/ibdwt_avx512.cpp)
add_executable(cpu_stage1_ibdwt_check
    backend/cpu/cpu_stage1_ibdwt_check.cpp
    ${CMAKE_SOURCE_DIR}/src/cpu/arithmetic/ibdwt/ibdwt_plan.cpp
    ${CMAKE_SOURCE_DIR}/src/cpu/arithmetic/ibdwt/ibdwt_dispatch.cpp
    ${_ibdwt_avx2}
    ${_ibdwt_avx512}
    ${CMAKE_SOURCE_DIR}/src/cpu/stage1/edwards/ibdwt_edwards.cpp
    ${CMAKE_SOURCE_DIR}/src/cpu/stage1/edwards/ecm_edwards_cpu.cpp
    ${CMAKE_SOURCE_DIR}/src/io/files.cpp
    ${CMAKE_SOURCE_DIR}/src/platform/logging.cpp
    ${CMAKE_SOURCE_DIR}/src/common/runtime_config.cpp)
target_include_directories(cpu_stage1_ibdwt_check PRIVATE ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/src)
ecm_target_link_gmp(cpu_stage1_ibdwt_check)
ecm_tool_output_root(cpu_stage1_ibdwt_check)
if(MSVC)
    target_compile_options(cpu_stage1_ibdwt_check PRIVATE /utf-8)
    set_source_files_properties(${_ibdwt_avx2} PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties(${_ibdwt_avx512} PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
else()
    set_source_files_properties(${_ibdwt_avx2} PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
    set_source_files_properties(${_ibdwt_avx512} PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512dq;-mfma")
endif()
unset(_ibdwt_avx2)
unset(_ibdwt_avx512)

add_executable(stage1_checkpoint_rotation_test
    stage1/stage1_checkpoint_rotation_test.cpp
    ${CMAKE_SOURCE_DIR}/src/opencl/stage1/montgomery/checkpoint.cpp
    ${CMAKE_SOURCE_DIR}/src/cpu/stage1/montgomery/checkpoint.cpp
    ${CMAKE_SOURCE_DIR}/src/io/stage1_checkpoint.cpp
    ${CMAKE_SOURCE_DIR}/src/platform/stop.cpp
    ${CMAKE_SOURCE_DIR}/src/io/files.cpp
    ${CMAKE_SOURCE_DIR}/src/platform/logging.cpp
    ${CMAKE_SOURCE_DIR}/src/common/runtime_config.cpp)
target_include_directories(stage1_checkpoint_rotation_test PRIVATE
    ${CMAKE_SOURCE_DIR}/src/core ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/src)
ecm_target_link_gmp(stage1_checkpoint_rotation_test)
ecm_tool_output_root(stage1_checkpoint_rotation_test)

add_executable(worktodo_sections_test
    io/worktodo_sections_test.cpp
    ${CMAKE_SOURCE_DIR}/src/io/files.cpp
    ${CMAKE_SOURCE_DIR}/src/io/worktodo.cpp)
target_include_directories(worktodo_sections_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/include)
ecm_target_link_gmp(worktodo_sections_test)
if(MSVC)
    target_compile_options(worktodo_sections_test PRIVATE /utf-8)
endif()
ecm_tool_output_root(worktodo_sections_test)

add_executable(pm1_save_formats EXCLUDE_FROM_ALL stage1/pm1_save_formats.cpp
    ${CMAKE_SOURCE_DIR}/src/io/pm1_saves.cpp ${CMAKE_SOURCE_DIR}/src/io/files.cpp)
target_include_directories(pm1_save_formats PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/include)
ecm_tool_output_root(pm1_save_formats)

add_executable(pm1_gerbicz_test EXCLUDE_FROM_ALL stage1/pm1_gerbicz_test.cpp)
target_include_directories(pm1_gerbicz_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/include)
ecm_target_link_gmp(pm1_gerbicz_test)
ecm_tool_output_root(pm1_gerbicz_test)

add_executable(stage2_transfer_test
    sync/stage2_transfer_test.cpp
    ${CMAKE_SOURCE_DIR}/src/sync/stage2.cpp
    ${CMAKE_SOURCE_DIR}/src/io/files.cpp
    ${CMAKE_SOURCE_DIR}/src/io/worktodo.cpp)
target_include_directories(stage2_transfer_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/include)
ecm_target_link_gmp(stage2_transfer_test)
if(MSVC)
    target_compile_options(stage2_transfer_test PRIVATE /utf-8)
endif()
ecm_tool_output_root(stage2_transfer_test)

add_executable(opencl_param3_check backend/opencl/opencl_param3_check.cpp
    ${CMAKE_SOURCE_DIR}/src/opencl/arithmetic/path_registry.cpp
    ${CMAKE_SOURCE_DIR}/src/opencl/stage1/montgomery/plan.cpp)
target_include_directories(opencl_param3_check PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(opencl_param3_check cgbn_opencl OpenCL::OpenCL)
ecm_target_link_gmp(opencl_param3_check)
ecm_tool_output_root(opencl_param3_check)

add_executable(main
    ${CMAKE_SOURCE_DIR}/src/opencl/runtime/device.cpp
    ${CMAKE_SOURCE_DIR}/test/backend/opencl/main_test.cpp
    ${CMAKE_SOURCE_DIR}/test/backend/opencl/opencl_low_risk_tests.cpp
)

target_include_directories(main PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/src
)

target_link_libraries(main
    OpenSSL::Crypto
    OpenSSL::SSL
    cgbn_opencl
)

ecm_target_link_gmp(main)
ecm_tool_output_root(main)

# ---------------------------------------------------------------------------
# Sliced CIOS standalone verification targets (OpenCL kernels; GMP reference values).
# ---------------------------------------------------------------------------
add_executable(sliced_cios_test
    ${CMAKE_SOURCE_DIR}/test/backend/cpu/sliced_cios_test.cpp
)

target_include_directories(sliced_cios_test PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/src
)

target_link_libraries(sliced_cios_test
    OpenCL::OpenCL
)

ecm_target_link_gmp(sliced_cios_test)
ecm_tool_output_root(sliced_cios_test)

add_executable(sliced_cios_8192_test
    ${CMAKE_SOURCE_DIR}/test/backend/cpu/sliced_cios_8192_test.cpp
)

target_include_directories(sliced_cios_8192_test PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/src
)

target_link_libraries(sliced_cios_8192_test
    OpenCL::OpenCL
)

ecm_target_link_gmp(sliced_cios_8192_test)
ecm_tool_output_root(sliced_cios_8192_test)
