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
