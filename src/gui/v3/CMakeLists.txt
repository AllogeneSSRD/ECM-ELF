cmake_minimum_required(VERSION 3.20)
project(ECM_GUI_V3 LANGUAGES CXX)
if(NOT MSVC OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
    message(FATAL_ERROR "GUI v3 requires MSVC x64")
endif()
set(WEBVIEW2_SDK "" CACHE PATH "Extracted Microsoft.Web.WebView2 NuGet package")
set(native "${WEBVIEW2_SDK}/build/native")
find_package(OpenSSL REQUIRED)
add_executable(ecm_gui_v3 WIN32 main_win32.cpp station.cpp station_tools.cpp workflow_editor.cpp assets.cpp)
set_property(SOURCE main_win32.cpp station.cpp station_tools.cpp workflow_editor.cpp APPEND PROPERTY OBJECT_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/../shared/gpu_clocks.h" "${CMAKE_CURRENT_SOURCE_DIR}/../shared/gpu_clock_automation.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/../shared/gpu_details.h" "${CMAKE_CURRENT_SOURCE_DIR}/../shared/worktodo_gen.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/../shared/probability_model.h" "${CMAKE_CURRENT_SOURCE_DIR}/../shared/probability_planner.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/../shared/group_order_job.h" "${CMAKE_CURRENT_SOURCE_DIR}/../shared/primenet_manager.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/station.h" "${CMAKE_CURRENT_SOURCE_DIR}/../shared/workflow.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/../shared/worker_display.h" "${CMAKE_CURRENT_SOURCE_DIR}/../shared/worker_web.h")
set_property(SOURCE main_win32.cpp APPEND PROPERTY OBJECT_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../include/ecm/platform/program_version.h")
include(../shared/workflow.cmake)
ecm_gui_workflow_sources(ecm_gui_v3)
include(web.cmake)
ecm_gui_v3_assets(ecm_gui_v3)
set(ECM_GUI_V3_XRT_ROOT "" CACHE PATH "Windows XRT SDK prefix for optional NPU power monitoring")
include(../shared/npu_monitor.cmake)
ecm_gui_npu_monitor(../shared/npu_monitor.cpp "${ECM_GUI_V3_XRT_ROOT}" ecm_gui_v3)

# Group order & smoothness analysis runs in cancellable child instances of the GUI executable.
if(NOT TARGET ecm_group_order)
    add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../../common/group_order" "${CMAKE_BINARY_DIR}/group_order_core")
endif()
target_sources(ecm_gui_v3 PRIVATE ../shared/group_order_runner.cpp
    "${CMAKE_CURRENT_SOURCE_DIR}/../../common/group_order/backends.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../diagnostics/pari_host.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../diagnostics/pari_native.cpp")
target_link_libraries(ecm_gui_v3 PRIVATE ecm_group_order delayimp)
target_link_options(ecm_gui_v3 PRIVATE /DELAYLOAD:gmp-10.dll)

option(ECM_GUI_V3_LOCAL_PARI "Bundle the native PARI library and SEA tables" ON)
set(ECM_DIAGNOSTICS_LOCAL_PARI ${ECM_GUI_V3_LOCAL_PARI} CACHE BOOL "Bundle local PARI" FORCE)
set(ECM_DIAGNOSTICS_GMP_ROOT "${ECM_GROUP_ORDER_GMP_ROOT}" CACHE PATH "Diagnostic host GMP prefix" FORCE)
if(NOT TARGET ecm_diagnostics_host)
    add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../../diagnostics" "${CMAKE_BINARY_DIR}/diagnostics")
endif()
add_dependencies(ecm_gui_v3 ecm_diagnostics_runtime)

target_include_directories(ecm_gui_v3 PRIVATE ../shared ../.. ../../../include)
target_include_directories(ecm_gui_v3 SYSTEM PRIVATE "${native}/include")
target_compile_features(ecm_gui_v3 PRIVATE cxx_std_17)
target_compile_options(ecm_gui_v3 PRIVATE /utf-8 /W4 /EHsc)
target_compile_definitions(ecm_gui_v3 PRIVATE WIN32_LEAN_AND_MEAN NOMINMAX UNICODE _UNICODE)
target_link_libraries(ecm_gui_v3 PRIVATE "${native}/x64/WebView2Loader.dll.lib"
    OpenSSL::SSL OpenSSL::Crypto ws2_32 bcrypt iphlpapi ole32 advapi32 shell32 shlwapi comdlg32 gdi32 user32)
get_filename_component(ssl_root "${OPENSSL_INCLUDE_DIR}" DIRECTORY)
foreach(file "${native}/x64/WebView2Loader.dll" "${WEBVIEW2_SDK}/LICENSE.txt" "${WEBVIEW2_SDK}/NOTICE.txt"
             "${CMAKE_CURRENT_SOURCE_DIR}/web/Saira-OFL.txt"
             "${ssl_root}/bin/libssl-3-x64.dll" "${ssl_root}/bin/libcrypto-3-x64.dll")
    if(EXISTS "${file}")
        add_custom_command(TARGET ecm_gui_v3 POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${file}" "$<TARGET_FILE_DIR:ecm_gui_v3>")
    endif()
endforeach()
if(EXISTS "${ssl_root}/share/openssl/copyright")
    add_custom_command(TARGET ecm_gui_v3 POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${ssl_root}/share/openssl/copyright" "$<TARGET_FILE_DIR:ecm_gui_v3>/OpenSSL-license.txt")
endif()
