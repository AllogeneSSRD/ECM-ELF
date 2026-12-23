#pragma once
#include "imgui.h"

namespace ecmgui {
inline void table_text_right(const char* text) {
    const float padding=ImGui::GetContentRegionAvail().x-ImGui::CalcTextSize(text).x;
    if(padding>0)ImGui::SetCursorPosX(ImGui::GetCursorPosX()+padding);
    ImGui::TextUnformatted(text);
}
} // namespace ecmgui
