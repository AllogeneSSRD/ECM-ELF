# Embed a single offline-capable front end in the desktop host and WorkerWeb.
function(ecm_gui_v3_assets target)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    set(root "${CMAKE_CURRENT_FUNCTION_LIST_DIR}")
    set(embed "${root}/../../../tools/build/internal/embed_gui_v3.py")
    set(output "${CMAKE_CURRENT_BINARY_DIR}/v3_assets")
    file(GLOB inputs CONFIGURE_DEPENDS "${root}/web/*.js" "${root}/web/*.css" "${root}/web/*.html"
        "${root}/web/*.ttf" "${root}/web/*.txt" "${root}/localization/*.xml" "${root}/localization/legacy_ids.json")
    add_custom_command(OUTPUT "${output}/gui_v3_web.h" "${output}/gui_v3_fields.h"
        BYPRODUCTS "${output}/offline-languages.js" "${output}/index.html" "${output}/gui.css" "${output}/gui.js"
            "${output}/saira.ttf" "${output}/Saira-OFL.txt"
            "${output}/localization/v3/english.xml" "${output}/localization/v3/chineseSimplified.xml"
        COMMAND "${Python3_EXECUTABLE}" -B "${embed}" "${root}/web" "${output}"
        DEPENDS "${embed}" "${root}/../../../config/ecm_options.json"
                "${root}/../../../include/ecm/platform/program_version.h"
                "${root}/../../../tools/gen/generate_ecm_config.py" ${inputs} VERBATIM)
    target_sources(${target} PRIVATE "${output}/gui_v3_web.h" "${output}/gui_v3_fields.h")
    set_property(SOURCE "${root}/workflow_editor.cpp" APPEND PROPERTY OBJECT_DEPENDS "${output}/gui_v3_fields.h")
    target_include_directories(${target} PRIVATE "${output}")
    add_custom_command(TARGET ${target} POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E make_directory "$<TARGET_FILE_DIR:${target}>/localization/v3"
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            "${output}/localization/v3/english.xml" "${output}/localization/v3/chineseSimplified.xml"
            "$<TARGET_FILE_DIR:${target}>/localization/v3" VERBATIM)
    set_property(SOURCE "${root}/assets.cpp" APPEND PROPERTY OBJECT_DEPENDS "${output}/gui_v3_web.h")
endfunction()
