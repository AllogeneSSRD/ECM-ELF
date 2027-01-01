#pragma once
#include "../../shared/probability_presets.h"
#include "i18n.h"
#include <map>
namespace ecmgui_v2::ui {
inline bool curve_buttons(const char* id,int& value,bool generator,bool zh,std::map<int,std::pair<ImVec2,ImVec2>>& controls,bool order=false){
    bool changed=false;controls.clear();ImGui::PushID(id);
    const auto ed=ui::text("curve.edwards_title",zh),mont=ui::text("curve.montgomery_title",zh);
    const auto& style=ImGui::GetStyle();
    const float labelWidth=std::max(ImGui::CalcTextSize(ed).x,ImGui::CalcTextSize(mont).x);
    // In the generator all four choices can share one row on wide panels.
    float edWidth=0, montWidth=0;
    if(generator) for(const auto& preset:ecmgui::curve_presets) if(preset.generator) {
        auto& width = preset.edwards ? edWidth : montWidth;
        if(width) width+=style.ItemSpacing.x;
        width+=ImGui::CalcTextSize(preset.label).x+2*style.FramePadding.x;
    }
    const bool together=generator && ImGui::GetContentRegionAvail().x >=
        2*labelWidth+edWidth+montWidth+8*style.CellPadding.x+style.ItemSpacing.x;
    if(ImGui::BeginTable("families",together?4:2,ImGuiTableFlags_SizingStretchProp)){
        ImGui::TableSetupColumn("family",ImGuiTableColumnFlags_WidthFixed,labelWidth);
        if(together){
            ImGui::TableSetupColumn("edwards",ImGuiTableColumnFlags_WidthFixed,edWidth+2);
            ImGui::TableSetupColumn("mont",ImGuiTableColumnFlags_WidthFixed,labelWidth);
        }
        ImGui::TableSetupColumn("profiles",ImGuiTableColumnFlags_WidthStretch);
        for(bool edwards:{true,false}){
            if(edwards||!together)ImGui::TableNextRow();
            ImGui::TableNextColumn();ImGui::AlignTextToFramePadding();ImGui::TextUnformatted(edwards?ed:mont);ImGui::TableNextColumn();
            const auto ids=edwards?ecmgui::edwards_profiles():std::array<int,4>{0,3,5,4};
            const float left=ImGui::GetCursorScreenPos().x,right=left+ImGui::GetContentRegionAvail().x;
            bool first=true;
            for(int index:ids){const auto& preset=ecmgui::curve_presets[index];if(generator&&!preset.generator)continue;
                const float width=ImGui::CalcTextSize(preset.label).x+ImGui::GetStyle().FramePadding.x*2;
                if(!first&&ImGui::GetItemRectMax().x+ImGui::GetStyle().ItemSpacing.x+width<=right)ImGui::SameLine();
                const bool selected=value==index;if(selected)ImGui::PushStyleColor(ImGuiCol_Button,ImGui::GetStyleColorVec4(ImGuiCol_HeaderActive));
                const bool unsupported=order&&index!=0&&index!=1&&index!=3&&index!=4&&index!=5;ImGui::BeginDisabled(unsupported);
                if(ImGui::Button(preset.label)){value=index;changed=true;}
                ImGui::EndDisabled();
                controls[index]={ImGui::GetItemRectMin(),ImGui::GetItemRectMax()};
                if(ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)){if(unsupported)ImGui::SetTooltip("%s",ui::text("go.unsupported",zh));else ImGui::SetTooltip(ui::text("probability.profile_values",zh),preset.source,ecmgui::curve_divisor(index,true),ecmgui::curve_divisor(index,false));}
                if(selected)ImGui::PopStyleColor();first=false;
            }
        }ImGui::EndTable();
    }ImGui::PopID();return changed;
}
}
