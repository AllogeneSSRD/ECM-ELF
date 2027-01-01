#include "../app.h"
#include "../ui/i18n.h"
#include "../ui/curve_selector.h"
#include "../ui/presentation.h"
#include "../../shared/group_order_presentation.h"
#include <commdlg.h>
#include <filesystem>
#include <algorithm>
#include <cstdio>
#include <string_view>
namespace ecmgui_v2 {
namespace {
std::string_view number_text(std::string_view text){
    // Clipboard text may include non-breaking or ideographic spaces.
    constexpr std::string_view blanks[]={" ","\t","\r","\n","\v","\f","\xC2\xA0","\xE3\x80\x80"};
    while(!text.empty()){
        const auto before=text.size();
        for(const auto blank:blanks){
            if(text.substr(0,blank.size())==blank)text.remove_prefix(blank.size());
            if(text.size()>=blank.size()&&text.substr(text.size()-blank.size())==blank)
                text.remove_suffix(blank.size());
        }
        if(text.size()==before)break;
    }
    return text;
}
void edit_number(const char* id,std::string& value,const char* hint=""){
    // Leave room for padding. The existing validator limits the trimmed digit count.
    std::vector<char> data(std::max(size_t(4097),value.size()+1));
    std::copy(value.begin(),value.end(),data.begin());
    if(ImGui::InputTextWithHint(id,hint,data.data(),data.size()))value=data.data();
    if(ImGui::IsItemDeactivatedAfterEdit())value=number_text(value);
}
std::string browse(bool executable){
    wchar_t name[32768]{};OPENFILENAMEW dialog{sizeof(dialog)};dialog.hwndOwner=GetActiveWindow();dialog.lpstrFile=name;dialog.nMaxFile=32768;
    dialog.lpstrFilter=executable?L"PARI/GP\0*.exe\0All files\0*.*\0":L"ECM results\0*.txt;*.json;*.jsonl\0All files\0*.*\0";
    dialog.Flags=OFN_FILEMUSTEXIST|OFN_PATHMUSTEXIST|OFN_NOCHANGEDIR|OFN_EXPLORER;
    return GetOpenFileNameW(&dialog)?std::filesystem::path(name).u8string():std::string();
}

}
bool App::save_group_order_gp(){
    const bool zh=state.ui_language=="zh";if(!ready){toast(ui::text("go.open_config",zh),true);return false;}
    std::string error;ecm_config::TomlFile disk;
    if(!refresh_workflow()){toast(status,true);return false;}
    if(!disk.load(config_path,error)){toast(error,true);return false;}
    disk.set("gui","group_order_gp",group_order_input.gp);
    if(!disk.save(error,&workflow_source_)){toast(error,true);return false;}
    adopt_workflow(std::move(disk));
    toast(ui::text("go.saved",zh));return true;
}
void App::draw_group_order(bool zh){
    namespace fs=std::filesystem;const auto p=ui::palette(ImGui::GetStyleColorVec4(ImGuiCol_WindowBg).x>.5f);const float scale=ImGui::GetFontSize()/15.f;
    const auto center=[](){auto a=ImGui::GetItemRectMin(),b=ImGui::GetItemRectMax();return ImVec2{(a.x+b.x)*.5f,(a.y+b.y)*.5f};};
    const std::string base=ready?fs::u8path(config_path).parent_path().u8string():ecmgui::exe_dir();
    const auto refresh=[&](){
        const std::string selected=group_order_file>=0&&group_order_file<int(group_order_files.size())?group_order_files[group_order_file]:"";
        std::vector<std::string> configured;for(const auto&file:results.files())configured.push_back(file.path);if(!selected.empty())configured.push_back(selected);
        group_order_files=ecmgui::discover_order_files(base,configured);const auto it=std::find(group_order_files.begin(),group_order_files.end(),selected);
        group_order_file=it==group_order_files.end()?-1:int(it-group_order_files.begin());group_order_records.clear();group_order_file_error.clear();
        if(group_order_file>=0)group_order_records=ecmgui::read_order_records(group_order_files[group_order_file],group_order_file_error);
    };
    if(!group_order_loaded){group_order_input.gp=ready?config.get("gui","group_order_gp"):"";if(group_order_input.gp.empty())group_order_input.gp=ecmgui::find_order_gp();group_order_loaded=true;group_order_base=base;group_order_records.clear();group_order_file=-1;refresh();}
    const auto calculate=[&](){
        group_order_input.factor=number_text(group_order_input.factor);
        group_order_input.sigma=number_text(group_order_input.sigma);
        auto request=group_order_input;
        if(!request.gp.empty()&&fs::u8path(request.gp).is_relative()){
            const auto path=fs::u8path(base)/fs::u8path(request.gp);if(request.gp.find_first_of("/\\")!=std::string::npos||fs::exists(path))request.gp=path.lexically_normal().u8string();}
        const bool started=group_order_job.start(request,ecmgui::order_executable());
        if(started&&request.gp==group_order_input.gp&&!group_order_job.snapshot.gp.empty())group_order_input.gp=group_order_job.snapshot.gp;
        // GP-only refusal can finish synchronously; poll() has no process to observe.
        if(!group_order_job.busy())notify_group_order();
    };
    if(pending_group_order_result_){
        auto input=std::move(*pending_group_order_result_);
        pending_group_order_result_.reset();
        group_order_input.factor=std::move(input.factor);
        group_order_input.sigma=std::move(input.sigma);
        group_order_input.profile=input.profile;
        calculate();
    }
    group_order_controls.clear();
    ImGui::TextUnformatted(ui::text("go.title",zh));ui::secondary_text(ui::text("go.description",zh));
    ui::curve_buttons("go-curves",group_order_input.profile,false,zh,group_order_curve_controls,true);
    {ui::CompactForm form("go-fields",group_order_form);
        form.field("factor",ui::text("go.factor",zh),[&]{edit_number("##factor",group_order_input.factor);});
        form.field("sigma","sigma",[&]{edit_number("##sigma",group_order_input.sigma,ui::text(group_order_input.profile==0?"go.sigma.suyama_range":"go.sigma.range",zh));if(ImGui::IsItemHovered())ImGui::SetTooltip("%s",ui::text("go.sigma.hint",zh));});}
    const char*backends[]{ui::text("go.auto",zh),"PARI/GP",ui::text("go.native",zh),"Elkies"};
    const float available=ImGui::GetContentRegionAvail().x,row_height=24*scale;
    float combo_width=0;for(auto name:backends)combo_width=std::max(combo_width,ImGui::CalcTextSize(name).x);
    combo_width=std::min(combo_width+ImGui::CalcTextSize(ui::text("go.algorithm",zh)).x+50*scale,available*.4f);
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding,{8*scale,4.5f*scale});
    if(ImGui::BeginTable("go-gp-row",5,ImGuiTableFlags_SizingStretchProp|ImGuiTableFlags_NoPadOuterX)){
        ImGui::TableSetupColumn("label",ImGuiTableColumnFlags_WidthFixed,ImGui::CalcTextSize("GP").x);
        ImGui::TableSetupColumn("path",ImGuiTableColumnFlags_WidthStretch);
        ImGui::TableSetupColumn("browse",ImGuiTableColumnFlags_WidthFixed,ImGui::CalcTextSize(ui::text("go.browse",zh)).x+16*scale);
        ImGui::TableSetupColumn("save",ImGuiTableColumnFlags_WidthFixed,ImGui::CalcTextSize(ui::text("go.save_path",zh)).x+16*scale);
        ImGui::TableSetupColumn("algorithm",ImGuiTableColumnFlags_WidthFixed,combo_width);
        ImGui::TableNextRow();ImGui::TableNextColumn();ImGui::AlignTextToFramePadding();ui::secondary_text("GP");ImGui::TableNextColumn();
        ImGui::SetNextItemWidth(-1);std::vector<char> path(std::max(size_t(4097),group_order_input.gp.size()+1));std::copy(group_order_input.gp.begin(),group_order_input.gp.end(),path.begin());
        if(ImGui::InputTextWithHint("##go-gp",ui::text("go.select_gp",zh),path.data(),path.size()))group_order_input.gp=path.data();group_order_controls["gp"]=center();
        if(ImGui::IsItemHovered())ImGui::SetTooltip("%s\n%s",group_order_input.gp.c_str(),ui::text("go.gp_hint",zh));ImGui::TableNextColumn();
        if(ui::button("go-browse-gp",ui::text("go.browse",zh),ui::ButtonKind::Secondary,p,scale,false,nullptr,true,-1,row_height)){auto selected=browse(true);if(!selected.empty())group_order_input.gp=selected;}group_order_controls["browse"]=center();ImGui::TableNextColumn();
        if(ui::button("go-save",ui::text("go.save_path",zh),ui::ButtonKind::Secondary,p,scale,!ready,nullptr,true,-1,row_height))save_group_order_gp();group_order_save=center();ImGui::TableNextColumn();
        const std::string preview=std::string(ui::text("go.algorithm",zh))+": "+backends[group_order_input.backend];ImGui::SetNextItemWidth(-1);
        const bool open=ImGui::BeginCombo("##go-algorithm",preview.c_str());group_order_controls["algorithm"]=center();
        if(open){for(int i=0;i<4;++i){if(ImGui::Selectable(backends[i],group_order_input.backend==i))group_order_input.backend=i;group_order_controls["backend"+std::to_string(i)]=center();}ImGui::EndCombo();}
        ImGui::EndTable();
    }ImGui::PopStyleVar();
    if(ui::button("go-calculate",ui::text("go.calculate",zh),ui::ButtonKind::Primary,p,scale,group_order_job.busy(),nullptr,true,0,0,ui::Icon::Calculate))calculate();
    group_order_calculate=center();ImGui::SameLine();
    if(ui::button("go-cancel",ui::text("go.cancel",zh),ui::ButtonKind::Secondary,p,scale,!group_order_job.busy(),nullptr,true)){group_order_job.cancel();toast(ui::text("go.cancelled",zh),false,true);}group_order_cancel=center();
    if(group_order_job.busy())ui::secondary_text(ui::text("go.running",zh));
    if(!group_order_job.error.empty())ImGui::TextWrapped("%s",group_order_job.error.c_str());
    group_order_copy.clear();group_order_selection=0;group_order_output_min=group_order_output_max={};
    const auto&r=group_order_job.result;
    if(r.type=='o'&&r.has("status")){
        ImGui::Separator();const auto&snapshot=group_order_job.snapshot;
        const bool composite=r.has("components");
        ImGui::TextWrapped("%s = %s | sigma = %s | %s",composite?"n":"p",snapshot.factor.c_str(),snapshot.sigma.c_str(),ecmgui::curve_presets[snapshot.profile].label);
        char digits[32],bits[32];
        std::snprintf(digits,sizeof(digits),"%.2f",group_order_job.input_digits);
        std::snprintf(bits,sizeof(bits),"%.2f",group_order_job.input_bits);
        const std::string size=std::string(ui::text("go.digits",zh))+": "+digits+" | "+ui::text("go.bits",zh)+": "+bits;
        ui::secondary_text(size.c_str());
        // Path resolution belongs to the snapshot; compare the editable mathematical identity.
        if(snapshot.factor!=number_text(group_order_input.factor)||snapshot.sigma!=number_text(group_order_input.sigma)||snapshot.profile!=group_order_input.profile)ui::secondary_text(ui::text("go.stale",zh));
        const std::string result_status=ui::text(("go.status."+r.get("status").text()).c_str(),zh);
        const std::string summary=result_status+" | "+r.get("backend").text()+" | "+ui::text(r.get("all_proven").scalar=="true"?"go.proven":r.get("status").text()=="complete"?"go.conditional":"go.incomplete",zh);
        ImGui::TextWrapped("%s",summary.c_str());
        if(ImGui::IsItemHovered()){
            ImGui::BeginTooltip();ImGui::Text("%s: %s",ui::text("go.primality",zh),ui::text(("go.primality."+r.get("modulus_primality").text()).c_str(),zh));
            if(!r.get("native_engine").text().empty())ImGui::Text("%s: %s",ui::text("go.local_engine",zh),r.get("native_engine").text().c_str());
            if(!r.get("native_failure").text().empty())ImGui::TextWrapped("%s",r.get("native_failure").text().c_str());
            if(!r.get("fallback").text().empty())ImGui::TextWrapped("%s: %s",ui::text("go.fallback",zh),r.get("fallback").text().c_str());ImGui::EndTooltip();
        }
        group_order_copy=std::string(composite?"n = ":"p = ")+snapshot.factor+" | sigma = "+snapshot.sigma+" | "+ecmgui::curve_presets[snapshot.profile].label+"\n"+size+"\n"+result_status+" | "+r.get("backend").text()+"\n";
        std::string output;
        const auto show_order=[&](const ecm_results::json::Value& value,bool is_point,bool computed){
            const std::string first=std::string(ui::text(is_point?"go.point_order":"go.group_order",zh))+": "+(computed?value.get(is_point?"point_order":"group_order").text():ui::text("go.incomplete",zh));
            if(!output.empty())output+="\n";output+=first;group_order_copy+=first+"\n";
            if(computed){
                auto factors=ecmgui::order_factorization(value,is_point);
                const std::string second="= "+(factors.empty()?std::string(ui::text("go.incomplete",zh)):factors);
                output+="\n    "+second;
                group_order_copy+="    "+second+"\n";
            }
        };
        const auto show_component=[&](const ecm_results::json::Value& value){
            show_order(value,false,value.get("group_computed").scalar=="true");
            show_order(value,true,value.get("status").text()=="complete"&&value.get("point_minimality").scalar=="true");
        };
        if(composite){
            ui::secondary_text(ui::text("go.composite_hint",zh));
            output="n = "+ecmgui::order_input_factorization(r);group_order_copy+=output+"\n";
            for(const auto& component:r.get("components").items){
                std::string heading="p = "+component.get("prime").text();
                if(component.get("exponent").text()!="1")heading+=" | e = "+component.get("exponent").text();
                heading+=" | "+std::string(ui::text(("go.status."+component.get("status").text()).c_str(),zh));
                output+="\n\n"+heading;group_order_copy+="\n"+heading+"\n";show_component(component);
                if(!component.get("reason").text().empty()){output+="\n"+component.get("reason").text();group_order_copy+=component.get("reason").text()+"\n";}
            }
        }else show_component(r);
        // Use native text editing interaction in read-only mode, with the ordinary
        // body font and transparent frame. Keep one selection across both orders.
        std::vector<char> selectable(output.begin(),output.end());selectable.push_back(0);
        ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize,0);ImGui::PushStyleVar(ImGuiStyleVar_FramePadding,{0,2*scale});
        ImGui::PushStyleColor(ImGuiCol_FrameBg,{0,0,0,0});
        const float wrap=std::max(1.f,ImGui::GetContentRegionAvail().x-ImGui::GetStyle().ScrollbarSize);
        const float height=ImGui::CalcTextSize(output.c_str(),nullptr,false,wrap).y+ImGui::GetTextLineHeight()+4*scale;
        ImGui::PushID(int(group_order_completions));
        ImGui::InputTextMultiline("##go-orders",selectable.data(),selectable.size(),{-1,height},ImGuiInputTextFlags_ReadOnly|ImGuiInputTextFlags_WordWrap|ImGuiInputTextFlags_NoUndoRedo);
        group_order_output_min=ImGui::GetItemRectMin();group_order_output_max=ImGui::GetItemRectMax();group_order_controls["output"]=center();
        if(auto* input=ImGui::GetInputTextState(ImGui::GetItemID()))group_order_selection=std::abs(input->GetSelectionEnd()-input->GetSelectionStart());
        if(r.get("cofactor").text()!="1"&&!r.get("cofactor").text().empty()&&ImGui::IsItemHovered())ImGui::SetTooltip("%s",ui::text("go.remaining_hint",zh));
        ImGui::PopID();ImGui::PopStyleColor();ImGui::PopStyleVar(2);
        if(!r.get("reason").text().empty())ImGui::TextWrapped("%s",r.get("reason").text().c_str());
        if(ui::button("go-copy",ui::text("go.copy",zh),ui::ButtonKind::Secondary,p,scale,false,nullptr,true))ImGui::SetClipboardText(group_order_copy.c_str());group_order_controls["copy"]=center();
        if(ecmgui::order_native_limited(r)){
            ui::secondary_text(ui::text("go.native_limit_hint",zh));
            if(ui::button("go-auto-retry",ui::text("go.auto_retry",zh),ui::ButtonKind::Secondary,p,scale,group_order_job.busy(),nullptr,true)){
                group_order_input.backend=0;calculate();
            }group_order_controls["auto_retry"]=center();
        }
    }
    ImGui::Separator();ImGui::TextUnformatted(ui::text("go.result_files",zh));
    if(ImGui::Button(ui::text("go.refresh",zh)))refresh();group_order_controls["refresh"]=center();ImGui::SameLine();
    if(ImGui::Button(ui::text("go.choose_file",zh))){auto path=browse(false);if(!path.empty()){auto it=std::find(group_order_files.begin(),group_order_files.end(),path);if(it==group_order_files.end()){group_order_files.push_back(path);group_order_file=int(group_order_files.size())-1;}else group_order_file=int(it-group_order_files.begin());group_order_records=ecmgui::read_order_records(path,group_order_file_error);}}
    if(group_order_file>=int(group_order_files.size()))group_order_file=-1;
    const std::string preview=group_order_file<0?ui::text("go.select_file",zh):fs::u8path(group_order_files[group_order_file]).filename().u8string();
    const bool open=ImGui::BeginCombo(ui::text("source",zh),preview.c_str());group_order_controls["files"]=center();
    if(open){
        for(size_t i=0;i<group_order_files.size();++i){if(ImGui::Selectable(group_order_files[i].c_str(),group_order_file==int(i))){group_order_file=int(i);group_order_records=ecmgui::read_order_records(group_order_files[i],group_order_file_error);}group_order_controls["file"+std::to_string(i)]=center();}ImGui::EndCombo();}
    if(!group_order_file_error.empty())ImGui::TextWrapped("%s",group_order_file_error.c_str());
    ui::secondary_text(ui::text("go.records_hint",zh));
    if(ImGui::BeginChild("go-records",{0,170*scale},ImGuiChildFlags_Borders)){
        ImGuiListClipper clip;clip.Begin(int(group_order_records.size()));while(clip.Step())for(int i=clip.DisplayStart;i<clip.DisplayEnd;++i){const auto&record=group_order_records[i];ImGui::PushID(i);
            const auto label=ui::fitted_label(record.label.c_str(),ImGui::GetContentRegionAvail().x);
            if(ImGui::Selectable(label.c_str())){group_order_input.factor=record.input.factor;group_order_input.sigma=record.input.sigma;group_order_input.profile=record.input.profile;}
            group_order_controls["record"+std::to_string(i)]=center();
            if(ImGui::IsItemHovered())ImGui::SetTooltip("%s",record.label.c_str());ImGui::PopID();}
    }ImGui::EndChild();
}
}
