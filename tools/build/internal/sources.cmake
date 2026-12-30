# Authoritative translation-unit inventory. This file is also runnable with
# cmake -DECM_CUDA_SOURCES_OUTPUT=<build>/cuda_sources.json -P <this file>.
# Keep source order: it is the existing compile/link order, not a glob.
cmake_minimum_required(VERSION 3.20)
set(ECM_STAGE1_COMMON_SOURCES
    src/common/group_order/group_order.cpp
    src/common/group_order/backends.cpp
    src/common/stage1/selection.cpp
    src/io/results.cpp
    src/common/stage1/options.cpp
    src/common/stage1/task.cpp
    src/common/stage1/computation.cpp
    src/common/stage1/sigma.cpp
    src/application/stage1/driver.cpp
    src/xdna/stage1/montgomery/workflow.cpp
    src/cpu/stage1/edwards/workflow.cpp src/cpu/stage1/montgomery/workflow.cpp src/cpu/stage1/cpu_runtime.cpp
    src/application/stage1/normalize.cpp
    src/application/stage1/arguments.cpp
    src/io/files.cpp
    src/sync/backup.cpp
    src/sync/p95.cpp
    src/io/save.cpp
    src/main.cpp
    src/application/stage1/queue.cpp
    src/common/prpcf/runner.cpp src/common/prpcf/proof.cpp src/common/prpcf/cleanup.cpp
    third_party/prpll/src/sha3.cpp third_party/prpll/src/md5.cpp
    src/common/stage1/libecm_compat.cpp
    src/opencl/stage1/montgomery/checkpoint.cpp
    src/io/stage1_checkpoint.cpp src/platform/stop.cpp
    src/io/config.cpp
    src/io/worktodo.cpp
    src/sync/stage2.cpp
    src/io/expression.cpp
    src/io/prime95.cpp
    src/platform/logging.cpp
    src/common/stage1/progress.cpp
    src/cpu/stage1/edwards/ecm_edwards_cpu.cpp
    src/io/prime95_save.cpp
    src/cpu/stage1/edwards/simd_edwards.cpp
    src/cpu/stage1/edwards/ibdwt_edwards.cpp
    src/cpu/arithmetic/ifma/modular_ifma.cpp
    src/cpu/arithmetic/ibdwt/ibdwt_plan.cpp
    src/cpu/arithmetic/ibdwt/ibdwt_dispatch.cpp
    src/cpu/arithmetic/ibdwt/ibdwt_avx2.cpp
    src/cpu/arithmetic/ibdwt/ibdwt_avx512.cpp
    src/cpu/stage1/montgomery/ecm_mont_cpu.cpp
    src/cpu/gwnum/gwnum_curve.cpp
    src/cpu/stage1/montgomery/simd_mont_curve.cpp
    src/cpu/stage1/montgomery/checkpoint.cpp
    src/common/stage1/montgomery/prac/ecm_prac_plan.cpp
    src/common/stage1/scalar.cpp
    src/io/exponent_cache.cpp)
set(ECM_STAGE1_EDWARDS_THREAD_SOURCES
    src/cuda/stage1/edwards/thread_workflow.cpp
    kernels/cuda/stage1_edwards_thread_small.cu
    kernels/cuda/stage1_edwards_thread_medium.cu
    kernels/cuda/stage1_edwards_thread_wide.cu)
set(ECM_STAGE1_EDWARDS_SOURCES
    src/cuda/stage1/edwards/runtime.cpp
    ${ECM_STAGE1_EDWARDS_THREAD_SOURCES}
    src/cuda/stage1/edwards/device.cu)
# The standalone CGBN probe calls the runtime directly. The thread workflow
# depends on the full task and queue host and is linked only by the worker.
set(ECM_STAGE1_EDWARDS_CGBN_SOURCES
    ${ECM_STAGE1_EDWARDS_SOURCES}
    src/common/stage1/scalar.cpp
    src/io/save.cpp
    src/io/files.cpp
    src/platform/logging.cpp
    src/platform/stop.cpp
    src/io/expression.cpp
    src/common/runtime_config.cpp)
list(REMOVE_ITEM ECM_STAGE1_EDWARDS_CGBN_SOURCES ${ECM_STAGE1_EDWARDS_THREAD_SOURCES})
set(ECM_STAGE1_MONT_SOURCES
    src/cuda/stage1/montgomery/runtime.cu
    src/cuda/stage1/montgomery/registry.cu)
set(ECM_CUDA_NTT_SOURCES
    src/cuda/ntt/shape.cpp
    src/cuda/ntt/runtime.cpp
    src/cuda/ntt/graph.cpp
    src/cuda/ntt/checks.cpp
    src/cuda/ntt/device/transform_kernels.cu)

set(ECM_STAGE2_NTT_SOURCES ${ECM_CUDA_NTT_SOURCES})

# Keep the production selector and host-side tuning components in link order.
set(ECM_STAGE1_NTT_TUNING_SOURCES
    src/cuda/stage1/ntt/tune.cpp
    src/cuda/stage1/ntt/tune_curves.cpp
    src/cuda/stage1/ntt/tune_pm1.cpp
    src/cuda/stage1/ntt/selection.cpp)

set(ECM_STAGE1_NTT_BACKEND_SOURCES
    src/cuda/stage1/ntt/ladder.cu
    src/cuda/stage1/ntt/crt_edwards.cu
    src/cuda/stage1/ntt/pm1_crt.cu
    src/cuda/stage1/ntt/pm1_crt32.cu
    src/cuda/stage1/ntt/pm1_prpll.cpp
    src/cuda/stage1/ntt/prpll_cache.cpp
    src/cuda/stage1/ntt/edwards_prpll.cu)

set(ECM_STAGE1_CUDA_NTT_SOURCES
    ${ECM_CUDA_NTT_SOURCES}
    src/io/pm1_saves.cpp
    src/application/stage1/pm1_workflow.cpp
    ${ECM_STAGE1_NTT_BACKEND_SOURCES}
    src/common/stage1/ntt/batches.cpp
    src/cuda/stage1/ntt/workflow.cpp
    ${ECM_STAGE1_NTT_TUNING_SOURCES}
    src/common/runtime_config.cpp
    src/cuda/factory.cpp
    src/cuda/stage1/montgomery/host_math.cpp)
# Link the actual selector and supported device implementations without the queue or CPU worker.
set(ECM_STAGE1_NTT_PROBE_SOURCES
    ${ECM_STAGE1_NTT_BACKEND_SOURCES}
    ${ECM_STAGE1_NTT_TUNING_SOURCES}
    src/common/stage1/options.cpp src/common/stage1/scalar.cpp
    src/io/exponent_cache.cpp src/io/files.cpp src/platform/logging.cpp
    src/platform/stop.cpp src/common/runtime_config.cpp)

set(ECM_STAGE1_CUDA_SOURCES
    ${ECM_STAGE1_CUDA_NTT_SOURCES}
    src/cuda/stage1/montgomery/workflow.cpp
    src/cuda/stage1/edwards/workflow.cpp
    src/cuda/stage1/edwards/checkpoint.cpp
    src/cuda/stage1/edwards/batch.cpp
    src/cuda/stage1/montgomery/checkpoint.cpp src/cuda/stage1/montgomery/output.cpp
    src/cuda/stage1/montgomery/host_policy.cpp
    ${ECM_STAGE1_EDWARDS_SOURCES}
    ${ECM_STAGE1_MONT_SOURCES})
set(ECM_STAGE1_TEMPLATES_SOURCES
    src/cuda/stage1/edwards/instances.cuh
    src/cuda/stage1/montgomery/instances.cuh)
set(ECM_STAGE1_PRAC_TEMPLATES_SOURCES
    src/cuda/stage1/montgomery/prac/instances.cuh
    src/cuda/stage1/montgomery/prac/single_instances.cuh
    src/cuda/stage1/montgomery/prac/constants.cuh)
set(ECM_STAGE1_PRAC_SOURCES
    src/cuda/stage1/montgomery/prac/checkpoint.cpp
    src/cuda/stage1/montgomery/prac/runtime.cu
    src/cuda/stage1/montgomery/prac/dispatch.cu)
set(ECM_STAGE1_PRAC_DISABLED_SOURCES
    src/cuda/stage1/montgomery/prac/unavailable.cpp)
set(ECM_STAGE2_HOST_SOURCES
    src/io/files.cpp
    src/io/save.cpp
    src/platform/logging.cpp
    src/common/runtime_config.cpp
    src/common/group_order/group_order.cpp
    src/common/group_order/backends.cpp
    src/platform/fingerprint.cpp
    src/io/stage2_checkpoint.cpp
    src/io/results.cpp
    src/common/stage1/selection.cpp
    src/application/stage2/gpu_driver.cpp
    src/application/stage2/gpu_planning.cpp
    src/application/stage2/queue.cpp
    src/application/stage2/task.cpp
    src/common/stage2/input.cpp
    src/application/stage2/process_control.cpp
    src/application/stage2/process.cpp
    src/application/stage2/gpu_policy.cpp
    src/io/expression.cpp
    src/io/worktodo.cpp
    src/io/config.cpp)
set(ECM_STAGE2_ARITHMETIC_SOURCES
    src/cuda/stage2/device/arithmetic_kernels.cu
    src/cuda/stage2/device/point_coop_kernels.cu
    src/cuda/stage2/device/point_coop_ladder_kernels.cu
    src/cuda/stage2/eds/coop_tier_low.cu
    src/cuda/stage2/eds/coop_tier_mid.cu
    src/cuda/stage2/eds/coop_tier_high.cu)

set(ECM_STAGE2_ENGINE_SOURCES
    src/cuda/stage2/constants.cpp
    src/cuda/ntt/module_dispatch.cpp
    src/cuda/stage2/context.cpp
    src/cuda/stage2/host_wait.cpp
    src/cuda/stage2/options.cpp
    src/cuda/stage2/resources.cpp
    src/cuda/stage2/plan.cpp
    src/cuda/stage2/engine.cpp
    src/cuda/stage2/batch.cpp
    src/cuda/stage2/points.cpp
    src/cuda/stage2/product.cpp
    src/cuda/stage2/tree.cpp
    src/cuda/stage2/remainder.cpp
    src/cuda/stage2/device/two_axis.cu
    src/cuda/stage2/device/type20_baby.cu
    src/cuda/stage2/s4.cpp
    src/cuda/stage2/factors.cpp
    src/cuda/stage2/checks.cpp
    src/cuda/stage2/diagnostics.cpp
    src/cuda/stage2/tune.cpp
    src/cuda/stage2/eds/device_context.cpp
    src/cuda/stage2/eds/coop_dispatch.cpp
    src/cuda/stage2/eds/middle_product.cpp
    src/cuda/stage2/eds/pipeline.cpp)
set(ECM_STAGE2_PRODUCTION_SOURCES
    ${ECM_STAGE2_ENGINE_SOURCES}
    ${ECM_STAGE2_ARITHMETIC_SOURCES}
    ${ECM_CUDA_NTT_SOURCES})
set(ECM_STAGE2_DEVELOPMENT_SOURCES tools/experiments/cuda/stage2_tree/worker.cu)
set(ECM_EXPERIMENT_STAGE2_BSGS_SOURCES
    tools/experiments/cuda/stage2_bsgs/cgbn_stage2.cu
    tools/experiments/cuda/stage2_bsgs/cgbn_stage2_kernels_tpi4.cu
    tools/experiments/cuda/stage2_bsgs/cgbn_stage2_kernels_tpi8.cu)
set(ECM_EXPERIMENT_STAGE2_TREE_SOURCES tools/experiments/cuda/stage2_tree/main.cu)
set(ECM_EXPERIMENT_NTT_SOURCES tools/experiments/cuda/ntt_variants/main.cu)
set(ECM_EXPERIMENT_CUFFT_SOURCES tools/experiments/cuda/ntt_variants/cufft_probe.cu)
set(ECM_EXPERIMENT_GIANT_SOURCES tools/experiments/cuda/stage2_tree/giant_variant.cu)
set(ECM_CUDA_SOURCE_GROUPS
    STAGE1_COMMON STAGE1_CUDA STAGE1_CUDA_NTT STAGE1_NTT_TUNING STAGE1_NTT_PROBE STAGE1_EDWARDS STAGE1_EDWARDS_CGBN STAGE1_MONT STAGE1_PRAC STAGE1_PRAC_DISABLED STAGE1_TEMPLATES STAGE1_PRAC_TEMPLATES
    STAGE2_HOST STAGE2_PRODUCTION STAGE2_DEVELOPMENT STAGE2_ENGINE STAGE2_ARITHMETIC STAGE2_NTT CUDA_NTT
    EXPERIMENT_STAGE2_BSGS EXPERIMENT_STAGE2_TREE EXPERIMENT_NTT EXPERIMENT_CUFFT EXPERIMENT_GIANT)
set(ECM_CUDA_BUILD_INPUTS
    config/resource_layout.json
    tools/build/internal/resource_layout.cmake
    tools/build/internal/build_directory.ps1
    CMakeLists.txt
    tools/build/internal/cuda_modules.cmake
    tools/build/internal/stage1_tiers.cmake
    tools/build/internal/generate_cuda_modules.py
    tools/build/internal/run_compile_jobs.py
    tools/build/internal/cuda_timing.ps1
    tools/build/internal/cuda_timing.cmake
    tools/build/internal/timed_nvcc.py
    tools/build/internal/release_profiles.ps1
    tools/build/internal/sources.cmake
    tools/build/internal/cuda_build_state.ps1
    tools/build/internal/cuda_build_verify.ps1
    tools/build/internal/cuda_build_profile.ps1
    tools/build/internal/check_ecm_config.cmake
    tools/build/internal/cuda_toolchain.ps1
    tools/build/internal/gmp_dependency.ps1
    tools/gen/generate_ecm_config.py
    config/ecm_options.json
    config/ecm_config.generated.json)

function(ecm_cuda_write_inventory output)
    set(_json "{\n  \"schema\": 1,\n  \"groups\": {")
    set(_separator "")
    foreach(_group IN LISTS ECM_CUDA_SOURCE_GROUPS)
        string(APPEND _json "${_separator}\n    \"${_group}\": [")
        set(_comma "")
        foreach(_source IN LISTS ECM_${_group}_SOURCES)
            string(APPEND _json "${_comma}\"${_source}\"")
            set(_comma ", ")
        endforeach()
        string(APPEND _json "]")
        set(_separator ",")
    endforeach()
    string(APPEND _json "\n  },\n  \"build_inputs\": [")
    set(_comma "")
    foreach(_source IN LISTS ECM_CUDA_BUILD_INPUTS)
        string(APPEND _json "${_comma}\"${_source}\"")
        set(_comma ", ")
    endforeach()
    string(APPEND _json "]\n}\n")
    # Avoid making an unchanged generated inventory appear newer than objects.
    if(EXISTS "${output}")
        file(READ "${output}" _previous)
        if(_previous STREQUAL _json)
            return()
        endif()
    endif()
    file(WRITE "${output}" "${_json}")
endfunction()

# Export the *actual* target graph, including linked object/static modules and
# $<TARGET_OBJECTS:...> sources. Imported libraries are separately identified by
# the toolchain/dependency manifests, not mistaken for project object owners.
function(ecm_cuda_collect_targets target output)
    set(_pending "${target}")
    set(_visited "")
    while(_pending)
        list(POP_FRONT _pending _target)
        if(_target IN_LIST _visited OR NOT TARGET "${_target}")
            continue()
        endif()
        get_target_property(_imported "${_target}" IMPORTED)
        if(_imported)
            continue()
        endif()
        list(APPEND _visited "${_target}")
        foreach(_property SOURCES INTERFACE_SOURCES LINK_LIBRARIES INTERFACE_LINK_LIBRARIES)
            get_target_property(_items "${_target}" "${_property}")
            foreach(_item IN LISTS _items)
                if(_property MATCHES "^(INTERFACE_)?LINK_LIBRARIES$" AND TARGET "${_item}")
                    list(APPEND _pending "${_item}")
                endif()
                string(REGEX MATCHALL "\\$<TARGET_OBJECTS:[^>]+>" _objects "${_item}")
                foreach(_object IN LISTS _objects)
                    string(REGEX REPLACE "^\\$<TARGET_OBJECTS:([^>]+)>$" "\\1" _name "${_object}")
                    list(APPEND _pending "${_name}")
                endforeach()
                # Only link expressions name further targets. Ordinary source
                # paths such as src/ecm/... must not turn their directory names
                # into unrelated executable targets. Explicit TARGET_OBJECTS
                # references above remain valid in both source and link lists.
                if(NOT _property MATCHES "^(INTERFACE_)?LINK_LIBRARIES$" OR NOT _item MATCHES "^\\$<")
                    continue()
                endif()
                # Conditional link expressions retain a conservative superset.
                string(REGEX REPLACE "(LINK_ONLY|BUILD_INTERFACE|INSTALL_INTERFACE|TARGET_NAME_IF_EXISTS|TARGET_OBJECTS):" ";" _link_tokens "${_item}")
                string(REGEX MATCHALL "[A-Za-z_][A-Za-z0-9_.:+-]*" _tokens "${_link_tokens}")
                foreach(_token IN LISTS _tokens)
                    if(TARGET "${_token}")
                        list(APPEND _pending "${_token}")
                    endif()
                endforeach()
            endforeach()
        endforeach()
    endwhile()
    set(${output} "${_visited}" PARENT_SCOPE)
endfunction()

function(ecm_cuda_write_target_graph)
    set(_json "{\n  \"schema\": 1,\n  \"targets\": {")
    set(_comma "")
    foreach(_root ecm_cuda ecm_cuda_stage2)
        if(TARGET "${_root}")
            ecm_cuda_collect_targets("${_root}" _targets)
            string(JOIN "\", \"" _names ${_targets})
            string(APPEND _json "${_comma}\n    \"${_root}\": [\"${_names}\"]")
            set(_comma ",")
        endif()
    endforeach()
    string(APPEND _json "\n  }\n}\n")
    file(WRITE "${CMAKE_BINARY_DIR}/cuda_target_graph.json" "${_json}")
endfunction()

if(DEFINED ECM_CUDA_SOURCES_OUTPUT)
    ecm_cuda_write_inventory("${ECM_CUDA_SOURCES_OUTPUT}")
endif()
