# Authoritative translation-unit inventory. This file is also runnable with
# cmake -DECM_CUDA_SOURCES_OUTPUT=<build>/cuda_sources.json -P <this file>.
# Keep source order: it is the existing compile/link order, not a glob.
cmake_minimum_required(VERSION 3.20)
set(ECM_STAGE1_COMMON_SOURCES
    src/ecm/group_order/group_order.cpp
    src/ecm/group_order/backends.cpp
    src/ecm/stage1/selection.cpp
    src/io/results.cpp
    src/ecm/stage1/options.cpp
    src/ecm/stage1/task.cpp
    src/ecm/stage1/computation.cpp
    src/ecm/stage1/sigma.cpp
    src/ecm/stage1/execution.cpp
    src/ecm/stage1/edwards/cpu/workflow.cpp src/ecm/stage1/montgomery/cpu/workflow.cpp src/ecm/stage1/cpu_runtime.cpp
    src/io/normalize.cpp
    src/io/cli.cpp
    src/io/files.cpp
    src/sync/backup.cpp
    src/sync/p95.cpp
    src/io/save.cpp
    src/main.cpp
    src/ecm/stage1/libecm_compat.cpp
    src/ecm/stage1/montgomery/opencl/checkpoint.cpp
    src/io/stage1_checkpoint.cpp src/ecm/platform/stop.cpp
    src/io/config.cpp
    src/io/worktodo.cpp
    src/sync/stage2.cpp
    src/io/expression.cpp
    src/io/prime95.cpp
    src/ecm/platform/logging.cpp
    src/ecm/stage1/progress.cpp
    src/ecm/stage1/edwards/cpu/ecm_edwards_cpu.cpp
    src/io/prime95_save.cpp
    src/ecm/stage1/edwards/cpu/simd_edwards.cpp
    src/ecm/cpu/arithmetic/ifma/modular_ifma.cpp
    src/ecm/stage1/montgomery/cpu/ecm_mont_cpu.cpp
    src/ecm/stage1/montgomery/cpu/gwnum_curve.cpp
    src/ecm/stage1/montgomery/cpu/simd_mont_curve.cpp
    src/ecm/stage1/montgomery/cpu/checkpoint.cpp
    src/ecm/stage1/montgomery/prac/ecm_prac_plan.cpp
    src/ecm/stage1/scalar.cpp
    src/io/exponent_cache.cpp)
set(ECM_STAGE1_EDWARDS_SOURCES
    src/ecm/stage1/edwards/cuda/runtime.cpp
    src/ecm/stage1/edwards/cuda/thread_workflow.cpp
    kernels/cuda/stage1_edwards_thread_small.cu
    kernels/cuda/stage1_edwards_thread_medium.cu
    kernels/cuda/stage1_edwards_thread_wide.cu
    src/ecm/stage1/edwards/cuda/edwards_runtime.cu)
set(ECM_STAGE1_MONT_SOURCES
    src/ecm/stage1/montgomery/cuda/runtime.cu
    src/ecm/stage1/montgomery/cuda/registry.cu)
set(ECM_CUDA_NTT_SOURCES
    src/ecm/cuda/ntt/shape.cpp
    src/ecm/cuda/ntt/runtime.cpp
    src/ecm/cuda/ntt/graph.cpp
    src/ecm/cuda/ntt/checks.cpp
    src/ecm/cuda/ntt/device/transform_kernels.cu)

set(ECM_STAGE2_NTT_SOURCES ${ECM_CUDA_NTT_SOURCES})

set(ECM_STAGE1_CUDA_SOURCES
    ${ECM_CUDA_NTT_SOURCES}
    src/io/pm1_saves.cpp
    src/ecm/stage1/pm1_workflow.cpp
    src/ecm/stage1/cuda/ntt/ladder.cu
    src/ecm/stage1/cuda/ntt/pm1_crt.cu
    src/ecm/stage1/cuda/ntt/pm1_prpll.cpp
    src/ecm/stage1/cuda/ntt/prpll_cache.cpp
    src/ecm/stage1/cuda/ntt/edwards_prpll.cu
    src/ecm/stage1/cuda/ntt/batches.cpp
    src/ecm/stage1/cuda/ntt/workflow.cpp
    src/ecm/stage1/cuda/ntt/tune.cpp
    src/ecm/application/configuration/runtime.cpp
    src/ecm/cuda/factory.cpp
    src/ecm/stage1/montgomery/cuda/workflow.cpp
    src/ecm/stage1/edwards/cuda/workflow.cpp
    src/ecm/stage1/edwards/cuda/checkpoint.cpp
    src/ecm/stage1/edwards/cuda/host_math.cpp
    src/ecm/stage1/montgomery/cuda/host_math.cpp
    src/ecm/stage1/montgomery/cuda/checkpoint.cpp src/ecm/stage1/montgomery/cuda/output.cpp
    src/ecm/stage1/montgomery/cuda/host_policy.cpp
    ${ECM_STAGE1_EDWARDS_SOURCES}
    ${ECM_STAGE1_MONT_SOURCES})
set(ECM_STAGE1_TEMPLATES_SOURCES
    src/ecm/stage1/edwards/cuda/instances/instances.cuh
    src/ecm/stage1/montgomery/cuda/instances/instances.cuh)
set(ECM_STAGE1_PRAC_TEMPLATES_SOURCES
    src/ecm/stage1/montgomery/cuda/prac/instances.cuh
    src/ecm/stage1/montgomery/cuda/prac/single_instances.cuh
    src/ecm/stage1/montgomery/cuda/prac/constants.cuh)
set(ECM_STAGE1_PRAC_SOURCES
    src/ecm/stage1/montgomery/cuda/prac/checkpoint.cpp
    src/ecm/stage1/montgomery/cuda/prac/runtime.cu
    src/ecm/stage1/montgomery/cuda/prac/dispatch.cu)
set(ECM_STAGE1_PRAC_DISABLED_SOURCES
    src/ecm/stage1/montgomery/cuda/prac/unavailable.cpp)
set(ECM_STAGE2_HOST_SOURCES
    src/io/files.cpp
    src/io/save.cpp
    src/ecm/platform/logging.cpp
    src/ecm/application/configuration/runtime.cpp
    src/ecm/group_order/group_order.cpp
    src/ecm/group_order/backends.cpp
    src/ecm/platform/fingerprint.cpp
    src/io/stage2_checkpoint.cpp
    src/io/results.cpp
    src/ecm/stage1/selection.cpp
    src/ecm/stage2/cuda/main.cpp
    src/ecm/stage2/planning/planning.cpp
    src/ecm/stage2/queue.cpp
    src/ecm/stage2/task.cpp
    src/ecm/stage2/input.cpp
    src/ecm/stage2/process_control.cpp
    src/ecm/stage2/process.cpp
    src/ecm/stage2/cuda/host_policy.cpp
    src/io/expression.cpp
    src/io/worktodo.cpp
    src/io/config.cpp)
set(ECM_STAGE2_ARITHMETIC_SOURCES
    src/ecm/stage2/cuda/device/arithmetic_kernels.cu
    src/ecm/stage2/cuda/device/point_coop_kernels.cu
    src/ecm/stage2/cuda/device/point_coop_ladder_kernels.cu)

set(ECM_STAGE2_ENGINE_SOURCES
    src/ecm/stage2/cuda/constants.cpp
    src/ecm/cuda/ntt/module_dispatch.cpp
    src/ecm/stage2/cuda/context.cpp
    src/ecm/stage2/cuda/host_wait.cpp
    src/ecm/stage2/cuda/options.cpp
    src/ecm/stage2/cuda/resources.cpp
    src/ecm/stage2/cuda/plan.cpp
    src/ecm/stage2/cuda/engine.cpp
    src/ecm/stage2/cuda/batch.cpp
    src/ecm/stage2/cuda/points.cpp
    src/ecm/stage2/cuda/product.cpp
    src/ecm/stage2/cuda/tree.cpp
    src/ecm/stage2/cuda/remainder.cpp
    src/ecm/stage2/cuda/device/two_axis.cu
    src/ecm/stage2/cuda/s4.cpp
    src/ecm/stage2/cuda/factors.cpp
    src/ecm/stage2/cuda/checks.cpp
    src/ecm/stage2/cuda/diagnostics.cpp
    src/ecm/stage2/cuda/tune.cpp)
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
    STAGE1_COMMON STAGE1_CUDA STAGE1_EDWARDS STAGE1_MONT STAGE1_PRAC STAGE1_PRAC_DISABLED STAGE1_TEMPLATES STAGE1_PRAC_TEMPLATES
    STAGE2_HOST STAGE2_PRODUCTION STAGE2_DEVELOPMENT STAGE2_ENGINE STAGE2_ARITHMETIC STAGE2_NTT CUDA_NTT
    EXPERIMENT_STAGE2_BSGS EXPERIMENT_STAGE2_TREE EXPERIMENT_NTT EXPERIMENT_CUFFT EXPERIMENT_GIANT)
set(ECM_CUDA_BUILD_INPUTS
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
    tools/build/internal/cuda_sources.cmake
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
