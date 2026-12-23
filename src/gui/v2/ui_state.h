#pragma once
#include "generated/ui_values.h"
#include <array>

namespace ecm_config { class TomlFile; }

namespace ecmgui_v2 {
struct UiState : UiValues {
    std::string notice;
    bool writable = true;
    std::array<bool,3> dock_tab_saved{};
    bool load(const ecm_config::TomlFile& config);
    void apply_changes(ecm_config::TomlFile& config) const;
    void mark_saved();
    std::string layout() const;
    void layout(const std::string& text);
private:
    UiValues baseline_;
};
}
