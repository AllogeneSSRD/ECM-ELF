cmake_minimum_required(VERSION 3.20)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(ecm_gui_v2_standalone LANGUAGES C CXX)
    get_filename_component(ECM_GUI_V2_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
    include("${ECM_GUI_V2_ROOT}/tools/build/internal/check_ecm_config.cmake")
    add_custom_target(ecm_config_check
        COMMAND ${CMAKE_COMMAND} "-DECM_CONFIG_ROOT=${ECM_GUI_V2_ROOT}"
                -P "${ECM_GUI_V2_ROOT}/tools/build/internal/check_ecm_config.cmake")
else()
    set(ECM_GUI_V2_ROOT "${CMAKE_SOURCE_DIR}")
endif()
include("${ECM_GUI_V2_ROOT}/tools/build/internal/resource_layout.cmake")
if(NOT WIN32)
    message(FATAL_ERROR "GUI v2 currently requires Windows")
endif()
set(ECM_GUI_V2_IMGUI "${ECM_GUI_V2_ROOT}/third_party/imgui" CACHE PATH "Unmodified pinned ImGui core")
set(ECM_GUI_V2_VULKAN "${ECM_GUI_V2_ROOT}/third_party/gui_v2_vulkan" CACHE PATH "Pinned Vulkan headers and Volk")
set(ECM_GUI_V2_BACKEND "${ECM_GUI_V2_ROOT}/third_party/imgui_vulkan" CACHE PATH "Matching ImGui Vulkan backend")
foreach(_file "${ECM_GUI_V2_IMGUI}/imgui.h" "${ECM_GUI_V2_VULKAN}/include/vulkan/vulkan_core.h"
              "${ECM_GUI_V2_VULKAN}/volk/volk.h" "${ECM_GUI_V2_BACKEND}/imgui_impl_vulkan.cpp")
    if(NOT EXISTS "${_file}")
        message(FATAL_ERROR "GUI v2 dependency missing: ${_file}")
    endif()
endforeach()
add_library(ecm_gui_v2_backend STATIC
    "${ECM_GUI_V2_IMGUI}/imgui.cpp" "${ECM_GUI_V2_IMGUI}/imgui_draw.cpp"
    "${ECM_GUI_V2_IMGUI}/imgui_tables.cpp" "${ECM_GUI_V2_IMGUI}/imgui_widgets.cpp"
    "${ECM_GUI_V2_IMGUI}/backends/imgui_impl_win32.cpp"
    "${ECM_GUI_V2_IMGUI}/backends/imgui_impl_dx11.cpp"
    "${ECM_GUI_V2_BACKEND}/imgui_impl_vulkan.cpp" "${ECM_GUI_V2_VULKAN}/volk/volk.c")
target_include_directories(ecm_gui_v2_backend PUBLIC "${ECM_GUI_V2_IMGUI}" "${ECM_GUI_V2_IMGUI}/backends"
    "${ECM_GUI_V2_BACKEND}" "${ECM_GUI_V2_VULKAN}/include" "${ECM_GUI_V2_VULKAN}/volk")
target_compile_definitions(ecm_gui_v2_backend PUBLIC IMGUI_IMPL_VULKAN_USE_VOLK VK_USE_PLATFORM_WIN32_KHR
    WIN32_LEAN_AND_MEAN NOMINMAX UNICODE _UNICODE)
target_compile_features(ecm_gui_v2_backend PUBLIC cxx_std_17)
add_executable(ecm_gui_v2 WIN32 main_win32.cpp render/dx11_window.cpp render/vulkan_context.cpp render/vulkan_window.cpp
    ui/theme.cpp ui/fonts.cpp ui/widgets.cpp ui/i18n.cpp app.cpp views/pages.cpp views/probability.cpp views/generator.cpp views/settings_window.cpp views/gpu_clock_control.cpp views/group_order.cpp views/primenet.cpp group_order_job.cpp ui_state.cpp pet/window.cpp gpu_details.cpp gpu_clocks.cpp)
option(ECM_GUI_V2_BASE_PET_ONLY "Only expose the distributed Classic ELY pet" OFF)
if(ECM_GUI_V2_BASE_PET_ONLY)
    target_compile_definitions(ecm_gui_v2 PRIVATE ECM_GUI_V2_BASE_PET_ONLY)
endif()
include("${ECM_GUI_V2_ROOT}/tools/build/internal/check_gui_v2_config.cmake")
add_custom_target(ecm_gui_v2_config_check
    COMMAND ${CMAKE_COMMAND} "-DECM_GUI_V2_ROOT=${ECM_GUI_V2_ROOT}" -P "${ECM_GUI_V2_ROOT}/tools/build/internal/check_gui_v2_config.cmake")
set(_shared "${ECM_GUI_V2_ROOT}/src/gui/shared")
add_library(ecm_gui_v2_models STATIC "${_shared}/worker_controller.cpp" "${_shared}/worker_proc.cpp"
    "${ECM_GUI_V2_ROOT}/src/io/toml_file.cpp" "${_shared}/log_parse.cpp" "${_shared}/platform_win32.cpp"
    "${_shared}/results.cpp" "${_shared}/worktodo_gen.cpp" "${_shared}/probability_model.cpp" "${_shared}/gpu_monitor.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/ui/localization_xml.cpp")
target_sources(ecm_gui_v2_models PRIVATE npu_monitor.cpp pause_schedule.cpp worker_web.cpp worker_web_transport.cpp "${ECM_GUI_V2_ROOT}/src/io/files.cpp")
# Keep generated configuration visible to incremental builds even in old caches
# whose localized MSVC include scan did not record header dependencies.
get_target_property(_gui_config_sources ecm_gui_v2 SOURCES)
get_target_property(_gui_model_sources ecm_gui_v2_models SOURCES)
set_property(SOURCE ${_gui_config_sources} ${_gui_model_sources} APPEND PROPERTY OBJECT_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/generated/ui_values.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/generated/business_options.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/generated/localization_aliases.h"
    "${ECM_GUI_V2_ROOT}/src/io/generated/ecm_config_generated.h"
    "${ECM_GUI_V2_ROOT}/src/io/generated/ecm_toml_schema.h"
    "${ECM_GUI_V2_ROOT}/src/io/generated/ecm_toml_template.h"
    "${ECM_GUI_V2_ROOT}/src/platform/generated/configuration_defaults.h")
# ProgressInfo is embedded in WorkerView and passed across library boundaries.
set_property(SOURCE ${_gui_config_sources} ${_gui_model_sources}
    "${ECM_GUI_V2_ROOT}/test/gui/v2/app_test.cpp"
    "${ECM_GUI_V2_ROOT}/test/gui/v2/state_test.cpp"
    "${ECM_GUI_V2_ROOT}/test/gui/v2/config_identity_test.cpp"
    "${ECM_GUI_V2_ROOT}/test/gui/v2/gpu_clock_test.cpp"
    APPEND PROPERTY OBJECT_DEPENDS "${_shared}/log_parse.h"
        "${_shared}/worker_proc.h" "${_shared}/worker_controller.h"
        "${ECM_GUI_V2_ROOT}/include/ecm/stage1/prp_proof_progress.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/ui/worker_presentation.h")
set_property(SOURCE worker_web.cpp APPEND PROPERTY OBJECT_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/worker_web_page.h")
# These sources share the App layout. Keep the dependency visible to NMake
# when the localized MSVC include scan misses headers.
set_property(SOURCE app.cpp main_win32.cpp views/pages.cpp views/probability.cpp views/generator.cpp views/settings_window.cpp
    views/gpu_clock_control.cpp views/group_order.cpp views/primenet.cpp
    "${ECM_GUI_V2_ROOT}/test/gui/v2/app_test.cpp"
    "${ECM_GUI_V2_ROOT}/test/gui/v2/gpu_clock_test.cpp"
    APPEND PROPERTY OBJECT_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/app.h;${CMAKE_CURRENT_SOURCE_DIR}/npu_monitor.h;${CMAKE_CURRENT_SOURCE_DIR}/ui/chart.h")
set_property(SOURCE npu_monitor.cpp APPEND PROPERTY OBJECT_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/npu_monitor.h")
# The displayed version is used by the native entry point only.
set_property(SOURCE main_win32.cpp APPEND PROPERTY OBJECT_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/version.h"
    "${ECM_GUI_V2_ROOT}/include/ecm/platform/program_version.h")
target_include_directories(ecm_gui_v2_models PUBLIC "${ECM_GUI_V2_ROOT}/include" "${ECM_GUI_V2_ROOT}/src" "${_shared}")
target_compile_features(ecm_gui_v2_models PUBLIC cxx_std_17)
target_compile_definitions(ecm_gui_v2_models PUBLIC UNICODE _UNICODE NOMINMAX WIN32_LEAN_AND_MEAN)
target_compile_options(ecm_gui_v2_models PRIVATE /W3 /utf-8 /EHsc)
if(NOT OPENSSL_ROOT_DIR)
    set(OPENSSL_ROOT_DIR "D:/code/vcpkg/installed/x64-windows" CACHE PATH "OpenSSL 3 x64-windows installation")
endif()
find_package(OpenSSL 3 REQUIRED COMPONENTS SSL Crypto)
foreach(_tls_file bin/libssl-3-x64.dll bin/libcrypto-3-x64.dll share/openssl/copyright)
    if(NOT EXISTS "${OPENSSL_ROOT_DIR}/${_tls_file}")
        message(FATAL_ERROR "Missing Worker HTTPS runtime file: ${OPENSSL_ROOT_DIR}/${_tls_file}")
    endif()
endforeach()
add_custom_target(ecm_gui_v2_tls_runtime
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
        "${OPENSSL_ROOT_DIR}/bin/libssl-3-x64.dll" "${OPENSSL_ROOT_DIR}/bin/libcrypto-3-x64.dll" "${CMAKE_BINARY_DIR}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/licenses"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${OPENSSL_ROOT_DIR}/share/openssl/copyright" "${CMAKE_BINARY_DIR}/licenses/OpenSSL.txt"
    VERBATIM)
add_dependencies(ecm_gui_v2 ecm_gui_v2_tls_runtime)
target_link_libraries(ecm_gui_v2_models PUBLIC user32 gdi32 comdlg32 shell32 ws2_32 bcrypt iphlpapi OpenSSL::SSL OpenSSL::Crypto)
target_link_libraries(ecm_gui_v2 PRIVATE ecm_gui_v2_backend ecm_gui_v2_models user32 gdi32 shell32 dwmapi ole32 gdiplus comctl32 d3d11 dxgi d3dcompiler)
add_custom_command(OUTPUT "${CMAKE_BINARY_DIR}/${ECM_RESOURCE_gui_assets}/pet_ely.png"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/${ECM_RESOURCE_gui_assets}"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${ECM_GUI_V2_ROOT}/assets/gui_v2/pet_ely.png" "${CMAKE_BINARY_DIR}/${ECM_RESOURCE_gui_assets}/pet_ely.png"
    DEPENDS "${ECM_GUI_V2_ROOT}/assets/gui_v2/pet_ely.png")
add_custom_target(ecm_gui_v2_assets DEPENDS "${CMAKE_BINARY_DIR}/${ECM_RESOURCE_gui_assets}/pet_ely.png")
foreach(_notice CLASSIC-ELY-NOTICE.md ELYTerminal-LICENSE.txt)
    add_custom_command(OUTPUT "${CMAKE_BINARY_DIR}/${ECM_RESOURCE_gui_assets}/${_notice}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/${ECM_RESOURCE_gui_assets}"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${ECM_GUI_V2_ROOT}/assets/gui_v2/${_notice}" "${CMAKE_BINARY_DIR}/${ECM_RESOURCE_gui_assets}/${_notice}"
        DEPENDS "${ECM_GUI_V2_ROOT}/assets/gui_v2/${_notice}")
endforeach()
add_custom_target(ecm_gui_v2_pet_notices DEPENDS "${CMAKE_BINARY_DIR}/${ECM_RESOURCE_gui_assets}/CLASSIC-ELY-NOTICE.md" "${CMAKE_BINARY_DIR}/${ECM_RESOURCE_gui_assets}/ELYTerminal-LICENSE.txt")
add_dependencies(ecm_gui_v2_assets ecm_gui_v2_pet_notices)
foreach(_skin miss_pink_elf herrscher_of_human_ego hi_love_elf)
    add_custom_command(OUTPUT "${CMAKE_BINARY_DIR}/${ECM_RESOURCE_gui_assets}/pet_ely_${_skin}.png"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/${ECM_RESOURCE_gui_assets}"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${ECM_GUI_V2_ROOT}/assets/gui_v2/pet_ely_${_skin}.png" "${CMAKE_BINARY_DIR}/${ECM_RESOURCE_gui_assets}/pet_ely_${_skin}.png"
        DEPENDS "${ECM_GUI_V2_ROOT}/assets/gui_v2/pet_ely_${_skin}.png")
    add_custom_target(ecm_gui_v2_skin_${_skin} DEPENDS "${CMAKE_BINARY_DIR}/${ECM_RESOURCE_gui_assets}/pet_ely_${_skin}.png")
    add_dependencies(ecm_gui_v2_assets ecm_gui_v2_skin_${_skin})
endforeach()
add_dependencies(ecm_gui_v2 ecm_gui_v2_assets)
add_custom_target(ecm_gui_v2_localization ALL
    COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_CURRENT_SOURCE_DIR}/localization" "${CMAKE_BINARY_DIR}/${ECM_RESOURCE_localization}/v2")
add_dependencies(ecm_gui_v2 ecm_gui_v2_localization)
target_compile_options(ecm_gui_v2 PRIVATE /W4 /utf-8 /EHsc)
target_link_options(ecm_gui_v2 PRIVATE /MANIFEST:EMBED "/MANIFESTINPUT:${CMAKE_CURRENT_SOURCE_DIR}/app.manifest")
set_property(TARGET ecm_gui_v2 APPEND PROPERTY LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/app.manifest")
target_compile_options(ecm_gui_v2_backend PRIVATE /W3 /utf-8)
set_target_properties(ecm_gui_v2 PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
add_dependencies(ecm_gui_v2 ecm_config_check ecm_gui_v2_config_check)
message(STATUS "gui_v2: independent Win32 target; DX11 default, Vulkan diagnostic opt-in via Volk")
add_executable(ecm_gui_v2_fake_worker EXCLUDE_FROM_ALL "${ECM_GUI_V2_ROOT}/test/gui/v2/fake_worker.cpp")
target_link_libraries(ecm_gui_v2_fake_worker PRIVATE ecm_gui_v2_models)
target_link_options(ecm_gui_v2_fake_worker PRIVATE /MANIFEST:EMBED "/MANIFESTINPUT:${CMAKE_CURRENT_SOURCE_DIR}/app.manifest")
set_property(TARGET ecm_gui_v2_fake_worker APPEND PROPERTY LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/app.manifest")
target_compile_options(ecm_gui_v2_fake_worker PRIVATE /utf-8 /EHsc)
add_executable(ecm_gui_v2_owner_probe EXCLUDE_FROM_ALL "${ECM_GUI_V2_ROOT}/test/gui/v2/owner_probe.cpp")
target_link_libraries(ecm_gui_v2_owner_probe PRIVATE ecm_gui_v2_models)
target_compile_features(ecm_gui_v2_owner_probe PRIVATE cxx_std_17)
target_compile_options(ecm_gui_v2_owner_probe PRIVATE /utf-8 /EHsc)
add_executable(ecm_gui_v2_state_test EXCLUDE_FROM_ALL "${ECM_GUI_V2_ROOT}/test/gui/v2/state_test.cpp" ui_state.cpp pet/window.cpp)

add_executable(ecm_gui_v2_config_identity_test EXCLUDE_FROM_ALL "${ECM_GUI_V2_ROOT}/test/gui/v2/config_identity_test.cpp")
target_link_libraries(ecm_gui_v2_config_identity_test PRIVATE ecm_gui_v2_models)
target_compile_options(ecm_gui_v2_config_identity_test PRIVATE /utf-8 /EHsc)
target_link_libraries(ecm_gui_v2_state_test PRIVATE ecm_gui_v2_models gdiplus ole32)
target_compile_options(ecm_gui_v2_state_test PRIVATE /utf-8 /EHsc /UNDEBUG)
add_executable(ecm_gui_v2_app_test EXCLUDE_FROM_ALL "${ECM_GUI_V2_ROOT}/test/gui/v2/app_test.cpp"
    app.cpp views/pages.cpp views/probability.cpp views/generator.cpp views/settings_window.cpp views/gpu_clock_control.cpp views/group_order.cpp views/primenet.cpp group_order_job.cpp ui_state.cpp ui/theme.cpp ui/fonts.cpp ui/widgets.cpp ui/i18n.cpp gpu_details.cpp gpu_clocks.cpp)
add_dependencies(ecm_gui_v2_app_test ecm_gui_v2_localization)
target_link_libraries(ecm_gui_v2_app_test PRIVATE ecm_gui_v2_models ecm_gui_v2_backend dwmapi)
add_dependencies(ecm_gui_v2_app_test ecm_gui_v2_tls_runtime)
target_compile_options(ecm_gui_v2_app_test PRIVATE /utf-8 /EHsc /UNDEBUG)
target_link_options(ecm_gui_v2_app_test PRIVATE /MANIFEST:EMBED "/MANIFESTINPUT:${CMAKE_CURRENT_SOURCE_DIR}/app.manifest")
set_property(TARGET ecm_gui_v2_app_test APPEND PROPERTY LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/app.manifest")
add_library(ecm_gui_v2_fake_nvml SHARED EXCLUDE_FROM_ALL "${ECM_GUI_V2_ROOT}/test/gui/v2/fake_nvml_clocks.cpp")
add_library(ecm_gui_v2_fake_nvml_readonly SHARED EXCLUDE_FROM_ALL "${ECM_GUI_V2_ROOT}/test/gui/v2/fake_nvml_clocks.cpp")
add_executable(ecm_gui_v2_fake_clock_query EXCLUDE_FROM_ALL "${ECM_GUI_V2_ROOT}/test/gui/v2/fake_clock_query.cpp")
target_compile_definitions(ecm_gui_v2_fake_nvml_readonly PRIVATE NO_LOCK_EXPORTS)
add_executable(ecm_gui_v2_gpu_clock_test EXCLUDE_FROM_ALL "${ECM_GUI_V2_ROOT}/test/gui/v2/gpu_clock_test.cpp"
    app.cpp views/pages.cpp views/probability.cpp views/generator.cpp views/settings_window.cpp views/gpu_clock_control.cpp views/group_order.cpp views/primenet.cpp group_order_job.cpp ui_state.cpp ui/theme.cpp ui/fonts.cpp ui/widgets.cpp ui/i18n.cpp gpu_details.cpp gpu_clocks.cpp)
add_dependencies(ecm_gui_v2_gpu_clock_test ecm_gui_v2_localization ecm_gui_v2_fake_nvml ecm_gui_v2_fake_nvml_readonly ecm_gui_v2_fake_clock_query)
target_link_libraries(ecm_gui_v2_gpu_clock_test PRIVATE ecm_gui_v2_models ecm_gui_v2_backend dwmapi)
add_dependencies(ecm_gui_v2_gpu_clock_test ecm_gui_v2_tls_runtime)
target_compile_options(ecm_gui_v2_gpu_clock_test PRIVATE /utf-8 /EHsc /UNDEBUG)

set(ECM_GUI_V2_XRT_ROOT "" CACHE PATH "Windows XRT SDK prefix for optional NPU power monitoring")
set(_gui_xrt_root "${ECM_GUI_V2_XRT_ROOT}")
if(NOT _gui_xrt_root)
    set(_gui_xrt_root "$ENV{XRT_ROOT}")
endif()
if(_gui_xrt_root)
    foreach(_file include/xrt/xrt_device.h include/xrt/experimental/xrt_system.h lib/xrt_coreutil.lib)
        if(NOT EXISTS "${_gui_xrt_root}/${_file}")
            message(FATAL_ERROR "Windows XRT SDK file missing: ${_gui_xrt_root}/${_file}")
        endif()
    endforeach()
    set_property(SOURCE npu_monitor.cpp APPEND PROPERTY COMPILE_DEFINITIONS ECM_GUI_V2_HAS_XRT)
    set_property(SOURCE npu_monitor.cpp APPEND PROPERTY COMPILE_OPTIONS /Zc:__cplusplus)
    set_property(SOURCE npu_monitor.cpp APPEND PROPERTY INCLUDE_DIRECTORIES "${_gui_xrt_root}/include")
    foreach(_target ecm_gui_v2 ecm_gui_v2_app_test ecm_gui_v2_gpu_clock_test)
        target_link_libraries(${_target} PRIVATE "${_gui_xrt_root}/lib/xrt_coreutil.lib" delayimp)
        target_link_options(${_target} PRIVATE /DELAYLOAD:xrt_coreutil.dll)
    endforeach()
endif()

# Analysis runs in cancellable child instances of the GUI executable.
if(NOT TARGET ecm_group_order)
    add_subdirectory("${ECM_GUI_V2_ROOT}/src/common/group_order" "${CMAKE_BINARY_DIR}/group_order_core")
endif()
target_sources(ecm_gui_v2 PRIVATE group_order_runner.cpp
    "${ECM_GUI_V2_ROOT}/src/common/group_order/backends.cpp"
    "${ECM_GUI_V2_ROOT}/src/diagnostics/pari_host.cpp"
    "${ECM_GUI_V2_ROOT}/src/diagnostics/pari_native.cpp")
target_link_libraries(ecm_gui_v2 PRIVATE ecm_group_order delayimp)
target_link_options(ecm_gui_v2 PRIVATE /DELAYLOAD:gmp-10.dll)

option(ECM_GUI_V2_LOCAL_PARI "Bundle the native PARI library and SEA tables" ON)
set(ECM_DIAGNOSTICS_LOCAL_PARI ${ECM_GUI_V2_LOCAL_PARI} CACHE BOOL "Bundle local PARI" FORCE)
set(ECM_DIAGNOSTICS_GMP_ROOT "${ECM_GROUP_ORDER_GMP_ROOT}" CACHE PATH "Diagnostic host GMP prefix" FORCE)
if(NOT TARGET ecm_diagnostics_host)
    add_subdirectory("${ECM_GUI_V2_ROOT}/src/diagnostics" "${CMAKE_BINARY_DIR}/diagnostics")
endif()
add_dependencies(ecm_gui_v2 ecm_diagnostics_runtime)
add_executable(ecm_gui_v2_group_order_test EXCLUDE_FROM_ALL "${ECM_GUI_V2_ROOT}/test/gui/v2/group_order_test.cpp" group_order_job.cpp)
target_compile_features(ecm_gui_v2_group_order_test PRIVATE cxx_std_17)
target_include_directories(ecm_gui_v2_group_order_test PRIVATE "${ECM_GUI_V2_ROOT}/include" "${ECM_GUI_V2_ROOT}/src")
target_compile_definitions(ecm_gui_v2_group_order_test PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN UNICODE _UNICODE)
target_compile_options(ecm_gui_v2_group_order_test PRIVATE /utf-8 /EHsc /UNDEBUG)
add_dependencies(ecm_gui_v2_group_order_test ecm_gui_v2)
add_executable(ecm_gui_v2_native_timeout_fixture EXCLUDE_FROM_ALL "${ECM_GUI_V2_ROOT}/test/gui/v2/native_order_timeout_fixture.cpp")
target_compile_features(ecm_gui_v2_native_timeout_fixture PRIVATE cxx_std_17)
