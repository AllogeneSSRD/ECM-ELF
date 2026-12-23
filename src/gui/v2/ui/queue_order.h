#pragma once
#include "i18n.h"
#include "io/config_format.h"
#include "imgui.h"
#include <algorithm>
#include <cstdio>

namespace ecmgui_v2::ui {
// The text field remains the single draft. Reordering changes the same value
// that will be validated and applied by the workflow editor.
inline void queue_order_editor(char *draft, size_t capacity, const char *conversion, bool zh) {
    const auto &types = ecm_config::QueueOrder::types;
    constexpr const char *labels[]{"PRP", "PRPDC", "P−1", "ECM Stage1", "ECM Stage2"};
    static_assert(std::size(labels) == types.size());
    const auto presets = ecm_config::toml_enum_names(conversion);
    const auto tr = [zh](const char *key) { return text(key, zh); };
    const auto write = [&](const std::string &value) { std::snprintf(draft, capacity, "%s", value.c_str()); };
    const auto raw = ecm_config::trim(draft);
    const bool custom = !raw.empty() && raw.front() == '[';
    const auto caption = custom ? tr("custom") : raw.empty() ? presets.front().c_str() : raw.c_str();
    if (ImGui::BeginCombo(tr("queue.mode"), caption)) {
        for (const auto &preset : presets)
            if (ImGui::Selectable(preset.c_str(), raw == preset))
                write(preset);
        if (ImGui::Selectable(tr("custom"), custom) && !custom) {
            std::vector<std::string> all(types.begin(), types.end());
            write(ecm_config::encode_toml_string_array(all));
        }
        ImGui::EndCombo();
    }
    if (!custom || raw != ecm_config::trim(draft))
        return;
    std::vector<std::string> order;
    try {
        (void)ecm_config::parse_queue_order(raw);
        order = ecm_config::toml_string_array(raw);
    } catch (const std::exception &) {
        ImGui::TextWrapped("%s", tr("queue.invalid"));
        return;
    }
    for (auto &name : order)
        name = ecm_config::lower(name);
    const auto set = [&](const auto &list) { write(ecm_config::encode_toml_string_array(list)); };
    for (size_t i = 0; i < order.size(); ++i) {
        const auto type = std::find(types.begin(), types.end(), order[i]) - types.begin();
        ImGui::PushID(static_cast<int>(i));
        auto next = order;
        ImGui::BeginDisabled(i == 0);
        if (ImGui::ArrowButton("up", ImGuiDir_Up))
            std::swap(next[i], next[i - 1]);
        ImGui::EndDisabled();
        ImGui::SameLine();
        ImGui::BeginDisabled(i + 1 == order.size());
        if (ImGui::ArrowButton("down", ImGuiDir_Down))
            std::swap(next[i], next[i + 1]);
        ImGui::EndDisabled();
        ImGui::SameLine();
        ImGui::BeginDisabled(order.size() == 1);
        if (ImGui::Button(tr("queue.omit")))
            next.erase(next.begin() + i);
        ImGui::EndDisabled();
        ImGui::SameLine();
        ImGui::Text("%d   %s", static_cast<int>(i + 1), labels[type]);
        ImGui::PopID();
        if (next != order)
            set(next);
    }
    if (order.size() < types.size() && ImGui::BeginCombo(tr("queue.append"), "…")) {
        for (size_t i = 0; i < types.size(); ++i) {
            if (std::find(order.begin(), order.end(), types[i]) != order.end())
                continue;
            if (ImGui::Selectable(labels[i])) {
                order.emplace_back(types[i]);
                set(order);
            }
        }
        ImGui::EndCombo();
    }
}

} // namespace ecmgui_v2::ui
