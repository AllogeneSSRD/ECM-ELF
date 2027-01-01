# Both desktop GUIs compile this source list in their own standalone builds.
function(ecm_gui_workflow_sources target)
    set(root "${CMAKE_CURRENT_FUNCTION_LIST_DIR}")
    set(models worker_controller worker_proc log_parse platform_win32 results gpu_monitor gpu_clocks gpu_details
               workflow worker_display pause_schedule npu_monitor worker_web worker_web_transport worker_telemetry
               worktodo_gen probability_model probability_planner group_order_job primenet_manager)
    set(sources "${root}/../../io/files.cpp" "${root}/../../io/toml_file.cpp"
                "${root}/../../platform/cpu_inventory.cpp")
    foreach(model IN LISTS models)
        list(APPEND sources "${root}/${model}.cpp")
    endforeach()
    target_sources(${target} PRIVATE ${sources})
    target_link_libraries(${target} PRIVATE pdh psapi advapi32)
    # Keep ABI-bearing dependencies explicit for localized MSVC/NMake.
    set_property(SOURCE ${sources} APPEND PROPERTY OBJECT_DEPENDS
        "${root}/gpu_clocks.h" "${root}/gpu_clock_automation.h" "${root}/gpu_details.h"
        "${root}/workflow.h" "${root}/file_stamp.h" "${root}/worker_display.h"
        "${root}/worker_web.h" "${root}/worker_progress.h" "${root}/worker_web_snapshot.h"
        "${root}/stage2_progress.h" "${root}/log_parse.h" "${root}/worker_controller.h"
        "${root}/npu_monitor.h" "${root}/worker_telemetry.h" "${root}/pause_schedule.h"
        "${root}/worktodo_gen.h" "${root}/probability_model.h" "${root}/probability_presets.h"
        "${root}/probability_planner.h" "${root}/group_order_job.h" "${root}/group_order_gp.h"
        "${root}/group_order_result.h" "${root}/group_order_presentation.h" "${root}/primenet_manager.h")
endfunction()

# NpuMonitor always supports its Windows counters. XRT adds device information
# and estimated power. Delay loading lets the same executable run without XRT.
function(ecm_gui_npu_monitor source sdk)
    if(NOT sdk)
        set(sdk "$ENV{XRT_ROOT}")
    endif()
    if(NOT sdk)
        return()
    endif()
    foreach(file include/xrt/xrt_device.h include/xrt/experimental/xrt_system.h lib/xrt_coreutil.lib)
        if(NOT EXISTS "${sdk}/${file}")
            message(FATAL_ERROR "Windows XRT SDK file missing: ${sdk}/${file}")
        endif()
    endforeach()
    set_property(SOURCE "${source}" APPEND PROPERTY COMPILE_DEFINITIONS ECM_GUI_HAS_XRT)
    set_property(SOURCE "${source}" APPEND PROPERTY COMPILE_OPTIONS /Zc:__cplusplus)
    set_property(SOURCE "${source}" APPEND PROPERTY INCLUDE_DIRECTORIES "${sdk}/include")
    foreach(target IN LISTS ARGN)
        target_link_libraries(${target} PRIVATE "${sdk}/lib/xrt_coreutil.lib" delayimp)
        target_link_options(${target} PRIVATE /DELAYLOAD:xrt_coreutil.dll)
    endforeach()
endfunction()

# Standalone v2 and v3 builds launch diagnostics in a separate child process.
function(ecm_gui_diagnostics target local_pari)
    set(shared "${CMAKE_CURRENT_FUNCTION_LIST_DIR}")
    get_filename_component(src "${shared}/../.." ABSOLUTE)
    if(NOT TARGET ecm_group_order)
        add_subdirectory("${src}/common/group_order" "${CMAKE_BINARY_DIR}/group_order_core")
    endif()
    target_sources(${target} PRIVATE "${shared}/group_order_runner.cpp"
        "${src}/common/group_order/backends.cpp" "${src}/diagnostics/pari_host.cpp")
    target_link_libraries(${target} PRIVATE ecm_group_order delayimp)
    target_link_options(${target} PRIVATE /DELAYLOAD:gmp-10.dll)

    set(ECM_DIAGNOSTICS_LOCAL_PARI ${local_pari} CACHE BOOL "Bundle local PARI" FORCE)
    set(ECM_DIAGNOSTICS_GMP_ROOT "${ECM_GROUP_ORDER_GMP_ROOT}" CACHE PATH "Diagnostic host GMP prefix" FORCE)
    if(NOT TARGET ecm_diagnostics_host)
        add_subdirectory("${src}/diagnostics" "${CMAKE_BINARY_DIR}/diagnostics")
    endif()
    add_dependencies(${target} ecm_diagnostics_runtime)
endfunction()
