# ecm_gui -- the graphical front-end (docs/usage/GUI.md).
#
# Reached from the root CMakeLists.txt only when
#   ECM_BUILD_GUI=ON  AND  WIN32  AND  ${ECM_IMGUI_DIR}/imgui.h exists
# so a machine without the vendored ImGui (or a non-Windows host) simply does not
# get this target -- it can never break the build of ecm / ecm_cuda.
#
# The GUI supervises processes and uses the header-only probability core.
# It links no compute engine, GMP, OpenCL or CUDA. System libraries only.

set(ECM_GUI_IMGUI_SOURCES
    ${ECM_IMGUI_DIR}/imgui.cpp
    ${ECM_IMGUI_DIR}/imgui_draw.cpp
    ${ECM_IMGUI_DIR}/imgui_tables.cpp
    ${ECM_IMGUI_DIR}/imgui_widgets.cpp
    ${ECM_IMGUI_DIR}/backends/imgui_impl_win32.cpp
    ${ECM_IMGUI_DIR}/backends/imgui_impl_dx11.cpp)
# imgui_demo.cpp is intentionally NOT vendored (see third_party/imgui/README.md):
# copy it in and append it here to get Tools -> ImGui demo window.

add_library(ecm_gui_imgui STATIC ${ECM_GUI_IMGUI_SOURCES})
target_include_directories(ecm_gui_imgui PUBLIC
    ${ECM_IMGUI_DIR}
    ${ECM_IMGUI_DIR}/backends)
target_compile_definitions(ecm_gui_imgui PUBLIC
    UNICODE _UNICODE)
target_compile_options(ecm_gui_imgui PRIVATE /W3)

add_executable(ecm_gui WIN32
    main_win32.cpp
    app.cpp
    ../shared/worker_controller.cpp
    ../shared/probability_model.cpp
    probability_panel.cpp
    ../shared/gpu_monitor.cpp
    gpu_selftest.cpp
    ../../io/toml_file.cpp
    localization.cpp
    ../shared/log_parse.cpp
    ../shared/platform_win32.cpp
    ../shared/results.cpp
    ../shared/worker_proc.cpp
    worker_selftest.cpp
    ../shared/worktodo_gen.cpp
    ${ECM_GUI_SOURCES})

# Queue generation uses the same short edit gate as the workers.
target_sources(ecm_gui PRIVATE "${CMAKE_SOURCE_DIR}/src/io/files.cpp")
target_include_directories(ecm_gui PRIVATE
    ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${ECM_IMGUI_DIR})
target_link_libraries(ecm_gui PRIVATE
    ecm_gui_imgui
    d3d11 dxgi d3dcompiler dwmapi shell32 comdlg32)
target_compile_options(ecm_gui PRIVATE /W3 /utf-8)
set_target_properties(ecm_gui PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON)
# Same output rule as every other helper/deliverable: the build root.  The
# localization files are copied next to it so a build-dir run finds them.
ecm_tool_output_root(ecm_gui)
# Localization files are copied next to the executable so a build-dir run finds them.
# This is a dependency-tracked rule, NOT a POST_BUILD step: POST_BUILD only runs when the
# target relinks, so editing an XML alone left the copy beside the exe stale and the GUI
# kept showing the old strings (measured 2026-09-29: a fixed translation did not appear
# after `cmake --build`, and --selftest failed on the stale copy).
# NOTE: add_custom_command(OUTPUT) rejects generator expressions, and ecm_gui lands in the
# build root anyway (ecm_tool_output_root below), so the path is CMAKE_BINARY_DIR.
set(ECM_GUI_LOC_FILES
    ${CMAKE_SOURCE_DIR}/src/gui/legacy/localization/english.xml
    ${CMAKE_SOURCE_DIR}/src/gui/legacy/localization/chineseSimplified.xml
    ${CMAKE_SOURCE_DIR}/src/gui/legacy/localization/README.md)
set(ECM_GUI_LOC_DIR ${CMAKE_BINARY_DIR}/localization)
add_custom_command(OUTPUT ${ECM_GUI_LOC_DIR}/english.xml
                          ${ECM_GUI_LOC_DIR}/chineseSimplified.xml
                          ${ECM_GUI_LOC_DIR}/README.md
    COMMAND ${CMAKE_COMMAND} -E copy_directory
            ${CMAKE_SOURCE_DIR}/src/gui/legacy/localization ${ECM_GUI_LOC_DIR}
    DEPENDS ${ECM_GUI_LOC_FILES}
    COMMENT "ecm_gui: sync localization/ next to the executable")
add_custom_target(ecm_gui_localization DEPENDS
    ${ECM_GUI_LOC_DIR}/english.xml
    ${ECM_GUI_LOC_DIR}/chineseSimplified.xml
    ${ECM_GUI_LOC_DIR}/README.md)
add_dependencies(ecm_gui ecm_gui_localization)

# ---------------------------------------------------------------------------
# Test fixtures/helpers of the GUI. They are tiny and have no dependency on ImGui
# or on any project library, so they build with plain system headers.
#
#   ecm_gui_fake_worker  : a stand-in for ecm_cuda.exe (scripted output, crashes,
#                          hangs, spawns a grandchild) used by --worker-selftest
#                          and by test/gui/legacy/test_gui_workers.ps1
#   ecm_gui_log_parse_test : unit test for the pure parsing layer
# ---------------------------------------------------------------------------

add_executable(ecm_gui_fake_worker EXCLUDE_FROM_ALL "${CMAKE_SOURCE_DIR}/test/gui/legacy/fake_worker.cpp")
target_include_directories(ecm_gui_fake_worker PRIVATE ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/src)
target_compile_options(ecm_gui_fake_worker PRIVATE /W3 /utf-8)
set_target_properties(ecm_gui_fake_worker PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
ecm_tool_output_root(ecm_gui_fake_worker)

add_executable(ecm_gui_results_test EXCLUDE_FROM_ALL "${CMAKE_SOURCE_DIR}/test/gui/legacy/results_test.cpp" ../shared/results.cpp)
target_include_directories(ecm_gui_results_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../shared ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/src)
target_compile_options(ecm_gui_results_test PRIVATE /W3 /utf-8)
set_target_properties(ecm_gui_results_test PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
ecm_tool_output_root(ecm_gui_results_test)

add_executable(ecm_gui_log_parse_test EXCLUDE_FROM_ALL "${CMAKE_SOURCE_DIR}/test/gui/legacy/log_parse_test.cpp" ../shared/log_parse.cpp)
target_include_directories(ecm_gui_log_parse_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../shared ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/src)
target_compile_options(ecm_gui_log_parse_test PRIVATE /W3 /utf-8)
set_target_properties(ecm_gui_log_parse_test PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
ecm_tool_output_root(ecm_gui_log_parse_test)

# worktodo generator (M6 scope A). The unit test also has an --emit mode so
# test/gui/legacy/test_gui_generator.ps1 can compare its output byte-for-byte with
# tools/ecm_worktodo/ecm.py.
add_executable(ecm_gui_gen_test EXCLUDE_FROM_ALL "${CMAKE_SOURCE_DIR}/test/gui/legacy/gen_test.cpp" ../shared/worktodo_gen.cpp)
target_sources(ecm_gui_gen_test PRIVATE "${CMAKE_SOURCE_DIR}/src/io/files.cpp")
target_include_directories(ecm_gui_gen_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../shared ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/src)
target_compile_options(ecm_gui_gen_test PRIVATE /W3 /utf-8)
set_target_properties(ecm_gui_gen_test PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
ecm_tool_output_root(ecm_gui_gen_test)

# Real Controller/Process integration without ImGui, telemetry or compute engines.
add_executable(ecm_gui_controller_test EXCLUDE_FROM_ALL
    "${CMAKE_SOURCE_DIR}/test/gui/legacy/worker_controller_test.cpp"
    ../shared/worker_controller.cpp ../../io/toml_file.cpp ../shared/worker_proc.cpp ../shared/log_parse.cpp ../shared/platform_win32.cpp)
target_sources(ecm_gui_controller_test PRIVATE "${CMAKE_SOURCE_DIR}/src/io/files.cpp")
target_include_directories(ecm_gui_controller_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../shared ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/src)
target_compile_features(ecm_gui_controller_test PRIVATE cxx_std_17)
target_compile_options(ecm_gui_controller_test PRIVATE /W3 /utf-8)
target_link_libraries(ecm_gui_controller_test PRIVATE user32 gdi32 comdlg32 shell32)
ecm_tool_output_root(ecm_gui_controller_test)
