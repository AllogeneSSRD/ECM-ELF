#include "../app.h"
#include "../../gui/bound_display.h"
#include "../../gui/table_text.h"
#include "../generated/business_options.h"
#include "../ui/probability_presets.h"
#include "../ui/curve_selector.h"
#include "../ui/queue_order.h"
#include "../ui/chart.h"
#include "../ui/navigation.h"
#include "../ui/i18n.h"
#include "../ui/presentation.h"
#include "../pet/catalog.h"
#include "ecm/platform/gpu_worker.h"
#include <algorithm>
#include <fstream>
#include <sstream>
#include <cmath>
#include <tuple>
#include <string_view>

namespace ecmgui_v2 {
namespace {
bool text(const char* label,std::string& value,size_t limit=1024) {
    std::vector<char> buffer(std::max(limit,value.size()+1)); std::copy(value.begin(),value.end(),buffer.begin());
    if (!ImGui::InputText(label,buffer.data(),buffer.size())) return false;
    value=buffer.data(); return true;
}
bool same_stamp(const ecmgui::FileStamp& a,const ecmgui::FileStamp& b) {
    return a.exists==b.exists && a.size==b.size && a.mtime==b.mtime && a.hash==b.hash;
}
void number(const char* label,long long& value) { ImGui::InputScalar(label,ImGuiDataType_S64,&value); }
std::string option_table(std::string table) {
    if(ecm_config::toml_worker(table)>0){const auto dot=table.find('.',8);return dot==std::string::npos?"workers.1":table.substr(dot+1);}return table;
}
const BusinessOption* selected_option(const char* table,const char* key) {
    const auto base=option_table(table);for(const auto& option:business_options)if(base==option.table&&std::string(key)==option.key)return &option;return nullptr;
}
bool matches(const std::string& value,const std::string& query) {
    auto lower=[](std::string s){for(auto& c:s)if(static_cast<unsigned char>(c)<128)c=static_cast<char>(std::tolower(static_cast<unsigned char>(c)));return s;};
    return query.empty()||lower(value).find(lower(query))!=std::string::npos;
}
bool chips(const char* id,int& value,const std::vector<const char*>& labels,ImVec2* centers=nullptr){
    bool changed=false;ImGui::PushID(id);int index=0;
    for(const auto label:labels){
        const auto width=ImGui::CalcTextSize(label).x+ImGui::GetStyle().FramePadding.x*2;
        if(index&&ImGui::GetItemRectMax().x+width+ImGui::GetStyle().ItemSpacing.x<ImGui::GetWindowPos().x+ImGui::GetWindowWidth()-ImGui::GetStyle().WindowPadding.x)ImGui::SameLine();
        const bool selected=value==index;
        if(selected)ImGui::PushStyleColor(ImGuiCol_Button,ImGui::GetStyleColorVec4(ImGuiCol_HeaderActive));
        if(ImGui::Button(label)){value=index;changed=true;}
        if(centers)centers[index]=ImVec2((ImGui::GetItemRectMin().x+ImGui::GetItemRectMax().x)*.5f,(ImGui::GetItemRectMin().y+ImGui::GetItemRectMax().y)*.5f);
        if(selected)ImGui::PopStyleColor();
        ++index;
    }ImGui::PopID();return changed;
}

// Compare decimal runs without converting them to machine integers. Targets and
// factor lists can contain values much larger than uint64_t.
int result_natural_order(std::string_view a,std::string_view b) {
    for(size_t i=0,j=0;;){
        if(i==a.size()||j==b.size())return (i<a.size())-(j<b.size());
        const auto digit=[](char c){return c>='0'&&c<='9';};
        if(digit(a[i])&&digit(b[j])){
            auto x=i,y=j;
            while(i<a.size()&&digit(a[i]))++i;
            while(j<b.size()&&digit(b[j]))++j;
            while(x<i&&a[x]=='0')++x;
            while(y<j&&b[y]=='0')++y;
            if(i-x!=j-y)return i-x<j-y?-1:1;
            if(const int order=a.substr(x,i-x).compare(b.substr(y,j-y)))return order;
        }else {
            if(a[i]!=b[j])return static_cast<unsigned char>(a[i])<static_cast<unsigned char>(b[j])?-1:1;
            ++i;++j;
        }
    }
}
void sort_results(std::vector<size_t>& indices,const std::vector<ecmgui::ResultRecord>& rows,int column,bool descending) {
    std::sort(indices.begin(),indices.end(),[&](size_t i,size_t j){
        const auto& a=rows[i];const auto& b=rows[j];
        const std::string* lhs[]{nullptr,&a.status,&a.target,&a.b1,&a.b2,&a.curves,&a.model,&a.timestamp,&a.factors};
        const std::string* rhs[]{nullptr,&b.status,&b.target,&b.b1,&b.b2,&b.curves,&b.model,&b.timestamp,&b.factors};
        int order=0;
        if(column>0&&column<9){
            if(lhs[column]->empty()!=rhs[column]->empty())return !lhs[column]->empty();
            order=(column>=2&&column<=5)||column==8
                ?result_natural_order(*lhs[column],*rhs[column]):lhs[column]->compare(*rhs[column]);
        }else if(column==9)order=(a.stage>b.stage)-(a.stage<b.stage);
        else if(column==10){
            const auto x=std::tie(a.source,a.line),y=std::tie(b.source,b.line);
            order=(x>y)-(x<y);
        }
        if(order)return descending?order>0:order<0;
        // Also the default when ImGui has no active sort column.
        if(a.timestamp!=b.timestamp)return a.timestamp>b.timestamp;
        return i<j;
    });
}
void draw_t_level_batch(const ecmgui::probability_ui::Parameters& batch,bool zh) {
    ImGui::TextWrapped(ui::text("t_level.batch_formatted",zh),batch.curves,
        ecmgui::format_rounded_bound(batch.b1).c_str(),
        ecmgui::format_rounded_bound(ecmgui::probability_ui::effective_b2(batch)).c_str(),batch.effective_divisor);
}
}
void App::draw_results(bool zh) {
    if(result_filter.source>=static_cast<int>(results.files().size()))result_filter.source=-1;
    ImGui::TextUnformatted(ecmgui_v2::ui::text("published_results",zh));
    const char* statuses[]{"All","F","NF","C","P"};
    int status_index=0;
    for (int i=1;i<5;++i) if(result_filter.status==statuses[i])status_index=i;
    if (chips("result-status",status_index,{ecmgui_v2::ui::text("all_statuses",zh),"F","NF","C","P"},result_chips)) result_filter.status=status_index?statuses[status_index]:"";
    chips("result-stage",result_filter.stage,{ecmgui_v2::ui::text("all_stages",zh),"Stage 1","Stage 2"});
    ImGui::InputText(ecmgui_v2::ui::text("search",zh),result_search,sizeof(result_search)); result_filter.search=result_search;
    if (ImGui::BeginCombo(ecmgui_v2::ui::text("source",zh),result_filter.source<0?ecmgui_v2::ui::text("all",zh):results.files()[static_cast<size_t>(result_filter.source)].path.c_str())) {
        if (ImGui::Selectable(ecmgui_v2::ui::text("all",zh),result_filter.source<0)) result_filter.source=-1;
        for(size_t i=0;i<results.files().size();++i) if(ImGui::Selectable(results.files()[i].path.c_str(),result_filter.source==static_cast<int>(i))) result_filter.source=static_cast<int>(i);
        ImGui::EndCombo();
    }
    const auto signature=result_filter.status+'\n'+std::to_string(result_filter.stage)+'\n'+std::to_string(result_filter.source)+'\n'+result_filter.search;
    const bool rebuild=result_view_dirty||signature!=result_view_signature;
    if(result_view_dirty)result_order_records_.clear();
    if(rebuild){
        result_indices=results.filtered(result_filter);visible_result_ids.clear();
        result_copy_keys.assign(results.rows().size(),{});result_uncopied_count=0;
        for(auto i:result_indices){
            const auto& row=results.rows()[i];visible_result_ids.insert(row.id);
            result_copy_keys[i]=ui::result_copy_key(results.files()[row.source].path,row.raw);
            result_uncopied_count+=!result_copies.contains(result_copy_keys[i]);
        }
        for(auto it=selected_results.begin();it!=selected_results.end();)if(!visible_result_ids.count(*it))it=selected_results.erase(it);else ++it;
        result_view_dirty=false;result_view_signature=signature;
    }
    const auto& indices=result_indices;const auto& visible=visible_result_ids;
    const auto order_records=[&](size_t i)->const std::vector<OrderRecord>& {
        auto [it,inserted]=result_order_records_.try_emplace(i);
        if(inserted){
            const auto& row=results.rows()[i];
            size_t skipped=0;
            it->second=read_order_result(row.raw,results.files()[row.source].path,row.line,skipped);
        }
        return it->second;
    };
    const auto open_order=[&](const OrderInput& input){
        constexpr int page=7;
        pending_group_order_result_=input;
        if(ui::pinned(state.ui_right_pages,page))state.ui_right_page=page;
        else state.ui_page=page;
    };
    const bool order_busy=group_order_job.busy()||pending_group_order_result_.has_value();
    const auto same_line_if_fits=[](const char* label){
        const auto& style=ImGui::GetStyle();
        if(ImGui::GetItemRectMax().x+ImGui::CalcTextSize(label).x+style.FramePadding.x*2+
           style.ItemSpacing.x<ImGui::GetCursorScreenPos().x+ImGui::GetContentRegionAvail().x)ImGui::SameLine();
    };
    if(ImGui::Button(ecmgui_v2::ui::text("select_visible",zh))) selected_results=visible;
    ImGui::SameLine(); if(ImGui::Button(ecmgui_v2::ui::text("clear_selection",zh)))selected_results.clear();
    const auto center=[](){const auto a=ImGui::GetItemRectMin(),b=ImGui::GetItemRectMax();return ImVec2{(a.x+b.x)*.5f,(a.y+b.y)*.5f};};
    ImGui::SameLine();ImGui::BeginDisabled(selected_results.empty());
    const bool copy_selected=ImGui::Button(ui::text("copy_original_json_checksum",zh));
    result_copy_controls[0]=center();ImGui::EndDisabled();
    const auto uncopied=[&](size_t i){return !result_copies.contains(result_copy_keys[i]);};
    const auto new_count=result_uncopied_count;
    const auto* new_label=ui::text("results.copy_new",zh);
    same_line_if_fits(new_label);
    ImGui::BeginDisabled(!new_count);const bool copy_new=ImGui::Button(new_label);
    result_copy_controls[1]=center();ImGui::EndDisabled();
    if(ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)){
        ImGui::BeginTooltip();ImGui::TextUnformatted(ui::text("results.copy_new_hint",zh));
        if(!result_copies.last_copy().empty())ImGui::Text(ui::text("results.last_copy",zh),result_copies.last_copy().c_str());
        ImGui::EndTooltip();
    }
    const std::string selection=selected_results.size()==1?*selected_results.begin():std::string{};
    if(rebuild||selection!=result_order_selection_){
        result_order_selection_=selection;
        result_order_index_.reset();
        if(!selection.empty()){
            const auto match=std::find_if(indices.begin(),indices.end(),[&](size_t i){return results.rows()[i].id==selection;});
            if(match!=indices.end()&&results.rows()[*match].status=="F")result_order_index_=*match;
        }
    }
    const auto* options=result_order_index_?&order_records(*result_order_index_):nullptr;
    const auto* order_label=ui::text("results.group_order",zh);
    same_line_if_fits(order_label);
    ImGui::BeginDisabled(order_busy||!options||options->empty());
    if(ImGui::Button(order_label)){
        if(options->size()==1)open_order(options->front().input);
        else ImGui::OpenPopup("##result-factor-choice");
    }
    result_order_control=center();
    ImGui::EndDisabled();
    if(ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)){
        const char* hint=order_busy?"go.running":!options?"results.group_order_select":
            options->empty()?"results.group_order_unavailable":"results.group_order_hint";
        ImGui::SetTooltip("%s",ui::text(hint,zh));
    }
    if(ImGui::BeginPopup("##result-factor-choice")){
        if(order_busy||!options||options->size()<2)ImGui::CloseCurrentPopup();
        else{
            ImGui::TextDisabled("%s",ui::text("results.group_order_choose_factor",zh));
            for(size_t i=0;i<options->size();++i){
                const auto& input=(*options)[i].input;
                ImGui::PushID(static_cast<int>(i));
                if(ImGui::Selectable(input.factor.c_str()))open_order(input);
                ImGui::PopID();
            }
        }
        ImGui::EndPopup();
    }
    ImGui::Text(ui::text("results.selection_summary",zh),indices.size(),results.rows().size(),selected_results.size());
    ImGui::SameLine();ImGui::TextDisabled(ui::text("results.uncopied_count",zh),new_count);
    if(!result_copies.error.empty())ImGui::TextWrapped("%s: %s",ui::text("results.copy_history_error",zh),result_copies.error.c_str());
    for(const auto& f:results.files()) if(!f.error.empty()||f.invalid_lines||f.pending_lines)
        ImGui::TextWrapped(ecmgui_v2::ui::text("results.source_summary",zh),f.path.c_str(),f.error.c_str(),f.invalid_lines,f.pending_lines);
    if(ImGui::BeginTable("results",11,ImGuiTableFlags_ScrollX|ImGuiTableFlags_ScrollY|ImGuiTableFlags_RowBg|ImGuiTableFlags_Resizable|ImGuiTableFlags_Sortable|ImGuiTableFlags_SortTristate,
                         ImVec2(0,ImGui::GetContentRegionAvail().y))) {
        result_scroll=ImGui::GetScrollY();result_wheel=ImVec2(ImGui::GetWindowPos().x+80,ImGui::GetWindowPos().y+ImGui::GetWindowSize().y*.6f);
        ImGui::TableSetupColumn(ui::text("select",zh),ImGuiTableColumnFlags_WidthFixed|ImGuiTableColumnFlags_NoSort,110);
        for(const char* title:{ui::text("status",zh),ui::text("target",zh),"B1","B2",ui::text("curves",zh),ui::text("model",zh),ui::text("time",zh),ui::text("factors",zh),ui::text("stage",zh),ui::text("source",zh)})
            ImGui::TableSetupColumn(title,ImGuiTableColumnFlags_WidthFixed|ImGuiTableColumnFlags_PreferSortAscending,110);
        ImGui::TableSetupScrollFreeze(2,1);ImGui::TableHeadersRow();
        auto* specs=ImGui::TableGetSortSpecs();
        if(rebuild||specs->SpecsDirty){
            result_sort_column=specs->SpecsCount?specs->Specs[0].ColumnIndex:-1;
            result_sort_descending=specs->SpecsCount&&specs->Specs[0].SortDirection==ImGuiSortDirection_Descending;
            sort_results(result_indices,results.rows(),result_sort_column,result_sort_descending);
            specs->SpecsDirty=false;
        }
        const auto palette=ui::palette(state.ui_theme=="light");
        const auto factored_bg=ImGui::GetColorU32(palette.success_bg);
        const auto unread_bg=ImGui::GetColorU32(ImVec4{
            (palette.bg.x+palette.info_bg.x)*.5f,(palette.bg.y+palette.info_bg.y)*.5f,
            (palette.bg.z+palette.info_bg.z)*.5f,1});
        ImGuiListClipper clip;clip.Begin(static_cast<int>(indices.size()));
        while(clip.Step())for(int j=clip.DisplayStart;j<clip.DisplayEnd;++j) {
            const auto i=indices[static_cast<size_t>(j)];const auto& row=results.rows()[i];ImGui::PushID(row.id.c_str());ImGui::TableNextRow();
            if(row.status=="F")ImGui::TableSetBgColor(ImGuiTableBgTarget_RowBg0,factored_bg);
            else if(uncopied(i))ImGui::TableSetBgColor(ImGuiTableBgTarget_RowBg0,unread_bg);
            ImGui::TableNextColumn();
            bool chosen=selected_results.count(row.id)!=0;if(ecmgui_v2::ui::checkbox("##select",&chosen)){if(chosen)selected_results.insert(row.id);else selected_results.erase(row.id);}
            if(ImGui::TableNextColumn())ImGui::TextUnformatted(row.status.c_str());
            if(ImGui::TableNextColumn())ecmgui::table_text_right(row.target.c_str());
            for(const auto* bound:{&row.b1,&row.b2}){
                if(ImGui::TableNextColumn())ecmgui::table_text_right(ecmgui::format_bound(*bound).c_str());
            }
            if(ImGui::TableNextColumn())ecmgui::table_text_right(row.curves.c_str());
            for(const auto* value:{&row.model,&row.timestamp}){ImGui::TableNextColumn();ImGui::TextUnformatted(value->c_str());}
            if(ImGui::TableNextColumn()){
                const auto* links=row.status=="F"?&order_records(i):nullptr;
                if(!links||links->empty())ImGui::TextUnformatted(row.factors.c_str());
                else{
                    std::string_view factors=row.factors;
                    size_t linked=0;
                    for(int n=0;!factors.empty();++n){
                        const auto separator=factors.find(',');
                        const auto factor=factors.substr(0,separator);
                        const bool more=separator!=std::string_view::npos;
                        const auto label=std::string(factors.substr(0,factor.size()+more));
                        if(n)ImGui::SameLine(0,ImGui::GetStyle().ItemInnerSpacing.x);
                        if(linked<links->size()&&factor==(*links)[linked].input.factor){
                            ImGui::PushID(n);
                            ImGui::BeginDisabled(order_busy);
                            if(ImGui::TextLink(label.c_str()))open_order((*links)[linked].input);
                            ImGui::EndDisabled();
                            if(ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
                                ImGui::SetTooltip("%s",ui::text(order_busy?"go.running":"results.group_order_hint",zh));
                            ImGui::PopID();
                            ++linked;
                        }else ImGui::TextUnformatted(label.c_str());
                        if(!more)break;
                        factors.remove_prefix(separator+1);
                    }
                }
            }
            ImGui::TableNextColumn();ImGui::Text("%d",row.stage);ImGui::TableNextColumn();ImGui::Text("%zu:%zu",row.source+1,row.line);ImGui::PopID();
        } ImGui::EndTable();
    }else if(rebuild)sort_results(result_indices,results.rows(),result_sort_column,result_sort_descending);
    if(copy_selected||copy_new){
        std::vector<size_t> copy;std::vector<std::string> keys;
        for(auto i:indices)if(copy_new?uncopied(i):selected_results.count(results.rows()[i].id)!=0){
            copy.push_back(i);keys.push_back(result_copy_keys[i]);
        }
        if(!copy.empty()){
            const auto payload=results.copy_text(copy);ImGui::SetClipboardText(payload.c_str());
            const auto* clipboard=ImGui::GetClipboardText();
            if(clipboard&&payload==clipboard){
                if(!result_copies.remember(keys))toast(ui::text("results.copy_history_error",zh),true);
                else if(!config_path.empty()){
                    std::string error;
                    ecmgui::TomlFile disk;
                    ecmgui::FileStamp current;
                    const bool unchanged=ecmgui::stamp_file(config_path,current)&&current.exists==config_stamp.exists&&
                        current.size==config_stamp.size&&current.mtime==config_stamp.mtime&&current.hash==config_stamp.hash;
                    if(unchanged&&disk.load(config_path,error)){
                        disk.set("gui","results_last_copy_utc",result_copies.last_copy());
                        if(disk.save(error)){
                            if(config.dirty())config.set("gui","results_last_copy_utc",result_copies.last_copy());
                            else config=std::move(disk);
                            ecmgui::stamp_file(config_path,config_stamp);
                        }
                    }
                    if(!unchanged||!error.empty()){
                        if(!error.empty())trace(error);
                        toast(ui::text("results.copy_time_save_error",zh),true);
                    }
                }
                result_uncopied_count=static_cast<size_t>(std::count_if(indices.begin(),indices.end(),uncopied));
                trace("result copy: "+result_copies.last_copy()+" rows="+std::to_string(copy.size()));
            }else toast(ui::text("results.copy_failed",zh),true);
        }
    }
}
std::string App::generator_signature() const {
    std::ostringstream s;s<<gen_input<<'\n'<<gen_worker<<'\n'<<gen_b1<<'\n'<<gen_b2<<'\n'<<gen_pattern<<'\n'
        <<gen_options.curve_type<<' '<<gen_options.use_recommended<<' '<<gen_options.curves_fixed<<' '<<gen_options.blocks_per_sm
        <<' '<<gen_options.dedup<<' '<<gen_options.sort_by<<' '<<gen_options.sort_desc<<' '<<gen_options.sort_factors
        <<' '<<gen_options.skip_curves<<' '<<gen_options.min_n<<' '<<gen_options.max_n<<' '<<gen_options.min_curves<<' '<<gen_options.max_curves
        <<' '<<gen_options.remove_aid<<' '<<gen_options.replace_aid_na;
    return s.str();
}
bool App::preview_generator() {
    gen_valid=false; if(!ready){status="Open a workflow TOML to manage workers.";return false;}
    const ecmgui::WorkerView* target=nullptr;for(const auto& w:controller.workers())if(w.index==gen_worker)target=&w;
    if(!target){status="Select a valid target worker.";return false;}
    const bool prp=ecmgui::contains_prp(gen_input);
    if(!prp && target->stage1_target=="cpu" && (gen_options.use_recommended||gen_options.curve_type=="m2"||gen_options.curve_type=="m3")) {
        status="CPU supports e/m0 with explicit curve count; GPU recommendation and m2/m3 are unavailable.";return false;
    }
    gen_options.valid=true;gen_options.set_b1=gen_b1;gen_options.set_b2=gen_b2;gen_options.save_pattern=gen_pattern;
    gen_options.target_device=target->stage1_device;gen_options.worker_devices={{gen_worker,target->stage1_device}};
    gen_path=target->worktodo;
    if(!prp && gen_options.use_recommended) {
        std::string cmd='"'+controller.resolve_stage1_exe()+"\" --config \""+config_path+"\" --worker "+std::to_string(gen_worker)+" --gpu-info -d "+std::to_string(target->stage1_device)+" --curve "+(gen_options.curve_type=="e"?"ed":"mont");
        if(gen_options.curve_type!="e")cmd+=" --gpu-param "+gen_options.curve_type.substr(1);
        std::string output,error;int code=-1;
        if(!ecmgui::run_capture(cmd,output,code,20000)||code||!ecmgui::parse_gpu_info(output,gen_gpu,error)) {status="GPU profile unavailable: "+error;return false;}
    }
    gen_preview=prp ? ecmgui::preview_prp(gen_input,gen_worker) : ecmgui::generate(gen_input,gen_gpu,gen_options);
    if(!gen_preview.ok){status=gen_preview.error;return false;}
    if(!ecmgui::stamp_file(gen_path,gen_stamp)&&gen_stamp.exists){status="Cannot read target queue";return false;}
    gen_signature=generator_signature();gen_valid=true;status="Preview ready: "+gen_path;trace("generator: preview ready");return true;
}
bool App::apply_generator() {
    if(!ready || !gen_valid || generator_signature()!=gen_signature) {gen_valid=false;status="Preview expired; generate again.";return false;}
    try {
        // The worker owns task execution; apply_append serializes only file edits.
        std::string error;size_t bytes=0;
        if(!ecmgui::apply_append(gen_path,gen_preview.text,gen_stamp,error,&bytes)){status=error;gen_valid=false;return false;}
        gen_valid=false;status="Queue appended: "+std::to_string(bytes)+" bytes";trace("generator: "+status);return true;
    }catch(const std::exception& e){status=e.what();return false;}
}
void App::draw_generator(const ui::Fonts& fonts) {
    const bool zh = fonts.chinese;
    ImGui::TextUnformatted(ecmgui_v2::ui::text("task_generator",zh));
    ImGui::TextUnformatted("ECM / ECM2   |   PRP / PRPDC");
    fonts.push(ui::FontRole::Mono);
    const bool input_changed = ImGui::InputTextMultiline("##assignments",gen_input,sizeof(gen_input),ImVec2(-1,140));
    ImGui::PopFont();
    if (input_changed)
        gen_input_tasks = ecmgui::count_assignments(gen_input);
    ImGui::Text(ui::text("generator.input_tasks",zh),gen_input_tasks);
    if (ecmgui::contains_prp(gen_input)) {
        ImGui::InputInt(ui::text("target_worker",zh),&gen_worker,0,0);
        ImGui::TextWrapped("%s",ui::text("generator.prp_import",zh));
    } else {
    int curve=0;for(const auto& preset:ui::curve_presets)if(preset.generator&&gen_options.curve_type==preset.generator)curve=preset.id;
    if(ui::curve_buttons("generator-curve",curve,true,zh,generator_curve_controls))gen_options.curve_type=ui::curve_presets[curve].generator;
    {
        ui::CompactForm form("generator-fields",generator_form);
        form.field("worker",ui::text("target_worker",zh),[&]{ImGui::InputInt("##value",&gen_worker,0,0);});
        form.field("curves",ui::text(gen_options.use_recommended?"blocks_per_sm":"fixed_curves",zh),[&]{
            if(gen_options.use_recommended)ImGui::InputInt("##value",&gen_options.blocks_per_sm,0,0);
            else number("##value",gen_options.curves_fixed);
        },ui::text("gpu_recommended_curves",zh),[&]{ecmgui_v2::ui::checkbox(ui::text("gpu_recommended_curves",zh),&gen_options.use_recommended);});
        form.field("b1","B1",[&]{ImGui::InputTextWithHint("##value",ui::text("generator.b1_hint",zh),gen_b1,sizeof(gen_b1));});
        form.field("b2","B2",[&]{ImGui::InputTextWithHint("##value",ui::text("generator.b2_hint",zh),gen_b2,sizeof(gen_b2));});
    }
    {ui::CompactFormAudit path_audit;ui::CompactForm form("generator-path",path_audit,false);
        form.field("pattern",ui::text("save_pattern",zh),[&]{ImGui::InputText("##value",gen_pattern,sizeof(gen_pattern));});}
    const char* remove_aid_label = ui::text("generator.remove_aid",zh);
    const char* replace_aid_label = ui::text("generator.replace_aid_na",zh);
    const bool aid_options_fit = ui::checkbox_width(remove_aid_label) + ImGui::GetStyle().ItemSpacing.x
        + ui::checkbox_width(replace_aid_label) <= ImGui::GetContentRegionAvail().x;
    if (ui::checkbox(remove_aid_label,&gen_options.remove_aid) && !gen_options.remove_aid)
        gen_options.replace_aid_na = false;
    if (aid_options_fit) ImGui::SameLine();
    ImGui::BeginDisabled(!gen_options.remove_aid);
    ui::checkbox(replace_aid_label,&gen_options.replace_aid_na);
    ImGui::EndDisabled();
    if(ImGui::CollapsingHeader(ui::text("filters_and_ordering",zh))) {
        ecmgui_v2::ui::checkbox(ui::text("deduplicate",zh),&gen_options.dedup);ImGui::SameLine();ecmgui_v2::ui::checkbox(ui::text("descending",zh),&gen_options.sort_desc);
        ecmgui_v2::ui::checkbox(ui::text("sort_known_factors",zh),&gen_options.sort_factors);
        ui::CompactFormAudit filter_audit;ui::CompactForm form("generator-filters",filter_audit);
        form.field("sort",ui::text("sort_keys",zh),[&]{text("##value",gen_options.sort_by);});
        form.field("skip",ui::text("skip_curves",zh),[&]{number("##value",gen_options.skip_curves);});
        form.field("n-min",ui::text("generator.min_exponent",zh),[&]{number("##value",gen_options.min_n);});
        form.field("n-max",ui::text("max_exponent",zh),[&]{number("##value",gen_options.max_n);});
        form.field("curves-min",ui::text("min_input_curves",zh),[&]{number("##value",gen_options.min_curves);});
        form.field("curves-max",ui::text("max_input_curves",zh),[&]{number("##value",gen_options.max_curves);});
    }
    }
    if(gen_valid && generator_signature()!=gen_signature)gen_valid=false;
    const auto palette=ui::palette(ImGui::GetStyleColorVec4(ImGuiCol_WindowBg).x>.5f);
    const float scale=ImGui::GetStyle().FontScaleDpi;
    if(ui::button("generate-preview",ui::text("generate_preview",zh),ui::ButtonKind::Primary,palette,scale)&&!preview_generator())
        toast(status,true);
    ImGui::SameLine();
    ImGui::BeginDisabled(!gen_valid);
    if(ui::button("apply-preview",ui::text("append_to_queue",zh),ui::ButtonKind::Primary,palette,scale)&&!apply_generator())
        toast(status,true);
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::BeginDisabled(gen_preview.text.empty());
    if(ui::button("copy-preview",ui::text("copy_preview",zh),ui::ButtonKind::Secondary,palette,scale))
        ImGui::SetClipboardText(gen_preview.text.c_str());
    ImGui::EndDisabled();
    if(!gen_preview.text.empty()) {
        ImGui::Text(ecmgui_v2::ui::text("generator.preview_summary",zh),gen_valid?ecmgui_v2::ui::text("current_preview",zh):ecmgui_v2::ui::text("expired_preview",zh),gen_preview.read,gen_preview.duplicates);
        for(const auto& e:gen_preview.parse_errors)ImGui::TextWrapped("%s",e.c_str());for(const auto& e:gen_preview.warnings)ImGui::TextWrapped("%s",e.c_str());
        fonts.push(ui::FontRole::Mono);
        ImGui::InputTextMultiline("##generator-output",gen_preview.text.data(),gen_preview.text.size()+1,
                                  {-1,180},ImGuiInputTextFlags_ReadOnly);
        ImGui::PopFont();
    }
}
void App::draw_probability(bool zh) {
    using namespace ecmgui::probability_ui; auto& request=probability_request;auto& p=request.parameters;
    ImGui::TextUnformatted(ecmgui_v2::ui::text("ecm_probability",zh));
    if(chips("probability-mode",probability_mode,{ui::text("probability.mode",zh),"t-level"}))probability_tab=0;
    const bool t_level=probability_mode!=0;
    const auto t_snapshot=[&] {
        auto snapshot=t_level_request;
        snapshot.batch=p;
        if(t_level_history_mode==0)snapshot.starting_level=0;
        else snapshot.history.clear();
        return snapshot;
    };
    chips("probability-view",probability_tab,{ecmgui_v2::ui::text("parameters",zh),ecmgui_v2::ui::text("charts_and_snapshot",zh)});
    const auto error_label=[&](const std::string& error) {
        const auto key="t_level.error."+error;
        const std::string translated=ui::text(key.c_str(),zh);
        return translated==key?error:translated;
    };
    if(ui::button("calculate-snapshot",ecmgui_v2::ui::text("calculate_snapshot",zh),ui::ButtonKind::Primary,ui::palette(ImGui::GetStyleColorVec4(ImGuiCol_WindowBg).x>.5f),ImGui::GetStyle().FontScaleDpi)){
        if(t_level){t_level_result=calculate_t_level(t_snapshot());t_level_ready=true;}
        else{probability_result=calculate(request);probability_ready=true;}
        probability_tab=1;
        const auto& error=t_level?t_level_result.error:probability_result.error;
        toast(error.empty()?ui::text("probability_snapshot_ready",zh):t_level?error_label(error):error,!error.empty());
    }
    calculate_control=ImVec2{(ImGui::GetItemRectMin().x+ImGui::GetItemRectMax().x)*.5f,(ImGui::GetItemRectMin().y+ImGui::GetItemRectMax().y)*.5f};
    if(t_level?t_level_ready&&t_level_result.error.empty():probability_ready&&probability_result.error.empty()){
        ImGui::SameLine();
        if(ImGui::Button(ui::text("copy_snapshot_csv",zh))){
            ImGui::SetClipboardText((t_level?t_level_csv(t_level_result):curve_csv(probability_result)).c_str());
            toast(ui::text("snapshot_csv_copied",zh));
        }
    }
    if(probability_tab==0){
    const bool profile_changed=ui::curve_buttons("curve-profile",probability_profile,false,zh,probability_curve_controls);
    double size=size_from_bits(p.factor_bits,request.decimal_digits);
    {
        ui::CompactForm form("probability-fields",probability_form);
        if(!t_level)form.field("size",ui::text("factor_size",zh),[&]{if(ImGui::InputDouble("##value",&size,0,0,"%.0f"))p.factor_bits=bits_from_size(size,request.decimal_digits);},
            ui::text("decimal_digits",zh),[&]{ecmgui_v2::ui::checkbox(ui::text("decimal_digits",zh),&request.decimal_digits);});
        form.field("curves",ui::text("curves",zh),[&]{ImGui::InputDouble("##value",&p.curves,0,0,"%.0f");});
        form.field("b1","B1",[&]{ImGui::InputDouble("##value",&p.b1,0,0,"%.0f");},ui::text("probability.stage2_enabled",zh),[&]{ecmgui_v2::ui::checkbox(ui::text("probability.stage2_enabled",zh),&p.stage2);});
        form.field("b2",p.ratio_mode?"B2/B1":"B2",[&]{if(p.ratio_mode)ImGui::InputDouble("##value",&p.b2_ratio,0,0,"%.6g");else ImGui::InputDouble("##value",&p.b2,0,0,"%.0f");},
            ui::text("use_b2_b1_ratio",zh),[&]{ecmgui_v2::ui::checkbox(ui::text("use_b2_b1_ratio",zh),&p.ratio_mode);});
        form.field("divisor","D_eff",[&]{
            if(probability_profile<ui::custom_curve_profile&&profile_changed)p.effective_divisor=ui::curve_divisor(probability_profile,probability_empirical);
            if(ImGui::InputDouble("##value",&p.effective_divisor,0,0,"%.6g"))probability_profile=ui::custom_curve_profile;
        },ui::text("use_stage1_empirical_calibration",zh),[&]{
            if(ecmgui_v2::ui::checkbox(ui::text("use_stage1_empirical_calibration",zh),&probability_empirical)&&probability_profile<ui::custom_curve_profile)p.effective_divisor=ui::curve_divisor(probability_profile,probability_empirical);
        });
        if(!t_level)form.field("target",ui::text("probability.target_percent",zh),[&]{double target=ui::percent(request.target);if(ImGui::InputDouble("##value",&target,0,0,"%.6g%%"))request.target=ui::probability(target);},
            ui::text("cumulative_target",zh),[&]{ecmgui_v2::ui::checkbox(ui::text("cumulative_target",zh),&request.cumulative_target);});
    }
    ImGui::TextWrapped("%s",ui::text("probability.edwards_divisor_note",zh));
    if(t_level){
        auto& t=t_level_request;
        int mode=static_cast<int>(t.solve);
        if(chips("t-level-solve",mode,{ui::text("forward",zh),ui::text("curves",zh),"B1","B2",ui::text("t_level.recommend",zh)}))t.solve=static_cast<TLevelSolve>(mode);
        if(t.solve!=TLevelSolve::Forward){
            bool relative=t.relative_target;
            ui::checkbox(ui::text("t_level.relative_target",zh),&relative);
            if(relative!=t.relative_target){t.relative_target=relative;t.target=relative?5:140;}
            ImGui::InputDouble(ui::text(t.relative_target?"t_level.increase":"t_level.target",zh),&t.target,0,0,"%.2f");
        }
        ImGui::SeparatorText(ui::text("t_level.previous_work",zh));
        chips("t-level-history",t_level_history_mode,{ui::text("t_level.history",zh),ui::text("t_level.known",zh)});
        if(t_level_history_mode==1){
            ImGui::InputDouble(ui::text("t_level.starting_level",zh),&t.starting_level,0,0,"%.2f");
            ImGui::TextWrapped("%s",ui::text("t_level.estimate_hint",zh));
        }else{
            ImGui::BeginDisabled(t.history.size()>=max_t_level_batches||!(p.curves>0));
            if(ImGui::Button(ui::text("t_level.add_history",zh)))t.history.push_back(p);
            ImGui::EndDisabled();
            ImGui::TextWrapped("%s",ui::text("t_level.history_hint",zh));
            for(size_t i=0;i<t.history.size();){
                ImGui::PushID(static_cast<int>(i));
                const bool remove=ImGui::SmallButton(ui::text("t_level.remove_history",zh));
                ImGui::SameLine();
                const auto& batch=t.history[i];
                draw_t_level_batch(batch,zh);
                ImGui::PopID();
                if(remove)t.history.erase(t.history.begin()+i);else ++i;
            }
        }
        return;
    }
    int scope=static_cast<int>(p.scope);if(chips("probability-scope",scope,{"Stage 1",ui::text("combined",zh),ui::text("probability.stage2_conditional",zh)}))p.scope=static_cast<Scope>(scope);
    int solve=static_cast<int>(request.solve);if(chips("solve",solve,{ui::text("forward",zh),ui::text("curves",zh),ui::text("factor_size",zh),"B1","B2","D_eff"}))request.solve=static_cast<Solve>(solve);
    if(ImGui::CollapsingHeader(ui::text("plot_range",zh))){
        ui::CompactFormAudit range_audit;ui::CompactForm form("probability-range",range_audit);
        form.field("min",ui::text("size_min",zh),[&]{ImGui::InputDouble("##value",&request.size_min,0,0,"%.0f");});
        form.field("max",ui::text("size_max",zh),[&]{ImGui::InputDouble("##value",&request.size_max,0,0,"%.0f");});
        form.field("curves-max",ui::text("curves_max",zh),[&]{ImGui::InputDouble("##value",&request.curves_max,0,0,"%.0f");},
            ui::text("auto_curves_range",zh),[&]{ecmgui_v2::ui::checkbox(ui::text("auto_curves_range",zh),&request.auto_curves_range);});
    }
        return;
    }
    if(t_level){
        if(!t_level_ready){ImGui::TextWrapped("%s",ui::text("probability.calculate_hint",zh));return;}
        const auto& r=t_level_result;
        if(!r.error.empty()){ImGui::TextWrapped("%s",error_label(r.error).c_str());return;}
        const auto current=t_snapshot();
        const auto same_batch=[](const Parameters& a,const Parameters& b){
            const auto key=[](const Parameters& batch){return std::make_tuple(batch.curves,batch.b1,effective_b2(batch),batch.effective_divisor,batch.stage2,batch.ratio_mode);};
            return key(a)==key(b);
        };
        if(current.solve!=r.request.solve||current.target!=r.request.target||current.relative_target!=r.request.relative_target||
           current.starting_level!=r.request.starting_level||!same_batch(current.batch,r.request.batch)||
           !std::equal(current.history.begin(),current.history.end(),r.request.history.begin(),r.request.history.end(),same_batch))
            ImGui::TextWrapped("%s",ui::text("probability.stale_snapshot_hint",zh));
        if(r.request.starting_level>0)ImGui::TextWrapped("%s",ui::text("t_level.estimated",zh));
        const auto format=[](const std::optional<double>& level) {
            char value[32]="--";
            if(level)std::snprintf(value,sizeof(value),"%.2f",*level);
            return std::string(value);
        };
        ImGui::TextWrapped(ui::text("t_level.summary",zh),format(r.previous_level).c_str(),format(r.batch_level).c_str(),format(r.total_level).c_str());
        if(r.previous_level&&r.total_level)ImGui::Text(ui::text("t_level.gain",zh),*r.total_level-*r.previous_level);
        draw_t_level_batch(r.batch,zh);
        if(r.request.solve!=TLevelSolve::Forward)ImGui::Text(ui::text("t_level.target_summary",zh),r.target_level);
        if(r.already_sufficient)ImGui::TextWrapped("%s",ui::text("t_level.already_sufficient",zh));
        const auto colors=ui::palette(ImGui::GetStyleColorVec4(ImGuiCol_WindowBg).x>.5f);
        std::vector<ui::ChartSeries> lines{
            {ui::text("t_level.prior_miss",zh),colors.stage1,{}},
            {ui::text("t_level.total_miss",zh),colors.stage2,{}}
        };
        for(const auto& point:r.points){
            lines[0].points.push_back({point.bits,ui::percent(point.previous_miss)});
            lines[1].points.push_back({point.bits,ui::percent(point.total_miss)});
        }
        lines[1].vertical_marker_x=r.total_level;
        ImGui::SeparatorText(ui::text("t_level.chart",zh));
        ui::chart("t-level-miss",lines,ui::text("factor_bits",zh),ui::text("t_level.miss_axis",zh),zh,100,200,{true,true,"%.2f","%.2f%%"});
        return;
    }
    if(!probability_ready){ImGui::TextWrapped("%s",ecmgui_v2::ui::text("probability.calculate_hint",zh));return;}
    const auto& r=probability_result;if(!r.error.empty()){ImGui::TextWrapped("%s",r.error.c_str());return;}
    const auto values=[](const Request& q){const auto& v=q.parameters;return std::make_tuple(v.factor_bits,v.b1,v.b2,v.b2_ratio,v.curves,v.effective_divisor,v.stage2,v.ratio_mode,v.scope,q.solve,q.target,q.cumulative_target,q.decimal_digits,q.auto_curves_range,q.size_min,q.size_max,q.curves_max);};
    if(values(request)!=values(r.request))ImGui::TextWrapped("%s",ecmgui_v2::ui::text("probability.stale_snapshot_hint",zh));
    ImGui::Text(ui::text("probability.snapshot_parameters_formatted",zh),ecmgui::format_rounded_bound(r.parameters.b1).c_str(),
        ecmgui::format_rounded_bound(effective_b2(r.parameters)).c_str(),r.parameters.curves,r.parameters.factor_bits);
    ImGui::Text(ecmgui_v2::ui::text("probability.stage_summary",zh),ui::percent(r.probability.stage1),ui::percent(r.probability.combined),ui::percent(r.probability.conditional));
    ImGui::Text(ecmgui_v2::ui::text("probability.selected_summary",zh),ui::percent(r.probability.selected),ui::percent(cumulative(r.probability.selected,r.parameters.curves)));
    if(r.request.solve!=Solve::Forward){
        const bool solved_bound=r.request.solve==Solve::B1||r.request.solve==Solve::B2;
        char value[64];std::snprintf(value,sizeof(value),r.request.solve==Solve::Curves?"%.0f":"%.12g",r.solved_value);
        const auto shown=solved_bound?ecmgui::format_rounded_bound(r.solved_value):std::string(value);
        ImGui::Text(ui::text("probability.solution_summary",zh),shown.c_str(),ui::percent(r.residual),r.lower_bound_sufficient?ui::text("lower_bound_sufficient",zh):"");}
    const std::vector<Point>* series[]{&r.sizes,&r.size_totals,&r.curve_counts};
    const char* labels[]{ecmgui_v2::ui::text("per_curve_probability_size",zh),ecmgui_v2::ui::text("cumulative_probability_size",zh),ecmgui_v2::ui::text("cumulative_probability_curves",zh)};
    const auto colors=ui::palette(ImGui::GetStyleColorVec4(ImGuiCol_WindowBg).x>.5f);
    for(int i=0;i<3;++i){ImGui::PushID(i);ImGui::SeparatorText(labels[i]);
        std::vector<ui::ChartSeries> lines{{"S1",colors.stage1,{}},{"S1+S2",colors.stage2,{}},{ecmgui_v2::ui::text("probability.stage2_given_stage1_missed",zh),colors.warning,{}}};
        for(const auto& v:*series[i]){lines[0].points.push_back({v.x,ui::percent(v.stage1)});lines[1].points.push_back({v.x,ui::percent(v.combined)});lines[2].points.push_back({v.x,ui::percent(v.conditional)});}
        ui::chart("probability",lines,i==2?ecmgui_v2::ui::text("curves",zh):r.request.decimal_digits?ecmgui_v2::ui::text("factor_digits",zh):ecmgui_v2::ui::text("factor_bits",zh),ecmgui_v2::ui::text("probability.axis_percent",zh),zh,100,180,{true,true,"%.0f","%.6g%%"});
        ImGui::PopID();}
}
void App::draw_gpu(bool zh) {
    npu_page_drawn_ = true;
    gpu_presentations.clear();
    if(!gpu.available()){
        ImGui::TextWrapped("%s",no_nvml?ecmgui_v2::ui::text("monitoring_disabled",zh):gpu.reason().c_str());
        draw_npu(zh);
        return;
    }
    for(const auto& device:gpu.devices()) {
        ImGui::PushID(device.index);
        auto& display=gpu_presentations[device.index];
        const auto title="#"+std::to_string(device.index)+"  "+device.name;
        const bool expanded=ImGui::CollapsingHeader(title.c_str(),ImGuiTreeNodeFlags_DefaultOpen);
        const float block_top=ImGui::GetItemRectMin().y;
        display.header={(ImGui::GetItemRectMin().x+ImGui::GetItemRectMax().x)*.5f,(ImGui::GetItemRectMin().y+ImGui::GetItemRectMax().y)*.5f};
        const auto details=gpu_details.get(device.index);
        const auto known=[](int n){return n>0?std::to_string(n):std::string("--");};
        const auto capability=details.major>=0?std::to_string(details.major)+"."+std::to_string(details.minor):std::string("--");
        const auto cuda=details.cuda_version>0?std::to_string(details.cuda_version/1000)+"."+std::to_string((details.cuda_version%1000)/10):std::string("--");
        display.tooltip=device.name+"\n"+ecmgui_v2::ui::text("driver",zh)+(details.driver.empty()?"--":details.driver)+" | "+ecmgui_v2::ui::text("cuda_driver",zh)+cuda+
            "\nSM "+capability+" | "+ecmgui_v2::ui::text("sm_count",zh)+known(details.sm_count)+" | "+ecmgui_v2::ui::text("cuda_cores",zh)+known(device.cores)+
            "\n"+ecmgui_v2::ui::text("vram",zh)+known(static_cast<int>(device.mem_total_mb))+" MiB\nNVML / 500 ms";
        display.hovered=ImGui::IsItemHovered();
        if(display.hovered)ImGui::SetTooltip("%s",display.tooltip.c_str());
        if(!expanded){ImGui::PopID();continue;}
        const auto history=gpu.history(device.index);
        if(history.empty()||!history.back().valid){ui::secondary_text(ecmgui_v2::ui::text("unknown_sample",zh));draw_gpu_clock_control(device.index,details.uuid,zh);ImGui::PopID();continue;}
        const auto& sample=history.back();const double occupied=ui::memory_occupancy(sample.mem_used_mb,device.mem_total_mb);
        char basic[192];std::snprintf(basic,sizeof(basic),ecmgui_v2::ui::text("gpu.memory_temperature",zh),sample.mem_used_mb,device.mem_total_mb,sample.temp_c);
        display.basic=basic;ui::secondary_text(basic);
        draw_gpu_clock_control(device.index,details.uuid,zh);
        const auto throttle=ecmgui::GpuMonitor::throttle_text(sample.throttle_reasons);if(!throttle.empty())ui::secondary_text(throttle.c_str());
        ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing,{ImGui::GetStyle().ItemSpacing.x,4*ImGui::GetFontSize()/15.f});
        const int seconds=state.ui_gpu_history_seconds;const auto color=ui::palette(ImGui::GetStyleColorVec4(ImGuiCol_WindowBg).x>.5f);
        std::vector<ui::ChartSeries> usage{{ecmgui_v2::ui::text("gpu_load",zh),color.stage1,{}},{ecmgui_v2::ui::text("memory_occupied",zh),color.stage2,{}}};
        std::vector<ui::ChartSeries> power{{ecmgui_v2::ui::text("power",zh),color.warning,{}}};
        std::vector<ui::ChartSeries> clocks{{ecmgui_v2::ui::text("core_frequency",zh),color.stage1,{}},{ecmgui_v2::ui::text("memory_frequency",zh),color.stage2,{}}};
        for(const auto& v:history){const double x=(static_cast<double>(v.ts_ms)-static_cast<double>(sample.ts_ms))/1000.;if(x < -seconds)continue;
            const double missing=std::numeric_limits<double>::quiet_NaN();usage[0].points.push_back({x,v.valid?double(v.util_gpu):missing});usage[1].points.push_back({x,v.valid?ui::memory_occupancy(v.mem_used_mb,device.mem_total_mb):missing});power[0].points.push_back({x,ui::power_value(v.power_w,v.power_limit_w,v.valid)});
            clocks[0].points.push_back({x,v.valid?double(v.clock_sm_mhz):missing});clocks[1].points.push_back({x,v.valid?double(v.clock_mem_mhz):missing});}
        ui::ChartFormat format{true,true,"%.1f s","%.0f%%",-double(seconds),0};
        format.show_y_ticks=false;format.show_axis_titles=false;
        format.legend_controls=false;format.compact=true;format.show_x_ticks=false;format.show_x_grid=false;
        char readout[96];std::snprintf(readout,sizeof(readout),"%d / 100%%",sample.util_gpu);usage[0].readout=readout;
        if(std::isfinite(occupied))std::snprintf(readout,sizeof(readout),"%.1f / 100%%",occupied);else std::snprintf(readout,sizeof(readout),"-- / 100%%");usage[1].readout=readout;
        display.usage=std::string(usage[0].label)+" "+usage[0].readout+" | "+usage[1].label+" "+usage[1].readout;
        format.metrics=&display.chart_metrics[0];
        ui::chart("usage",usage,ecmgui_v2::ui::text("seconds_from_latest_sample",zh),"%",zh,100,64,format);++display.charts;
        format.percent_y=false;format.y_format="%.1f W";
        power[0].readout=ui::power_readout(sample.power_w,sample.power_limit_w,sample.valid);display.power=power[0].readout;format.metrics=&display.chart_metrics[1];
        if(std::isfinite(sample.power_limit_w)&&sample.power_limit_w>0){std::snprintf(readout,sizeof(readout),"%.1f / %.0f W",3*sample.power_limit_w,sample.power_limit_w);power[0].readout_capacity=readout;}
        else power[0].readout_capacity="99999.9 / 99999 W";
        ui::chart("power",power,ecmgui_v2::ui::text("seconds_from_latest_sample",zh),"W",zh,0,64,format);++display.charts;
        format.y_format="%.0f MHz";
        std::snprintf(readout,sizeof(readout),"%u MHz",sample.clock_sm_mhz);clocks[0].readout=readout;
        std::snprintf(readout,sizeof(readout),"%u MHz",sample.clock_mem_mhz);clocks[1].readout=readout;
        clocks[0].readout_capacity=clocks[1].readout_capacity="99999 MHz";
        display.clocks=std::string(clocks[0].label)+" "+clocks[0].readout+" | "+clocks[1].label+" "+clocks[1].readout;
        format.metrics=&display.chart_metrics[2];
        ui::chart("clocks",clocks,ecmgui_v2::ui::text("seconds_from_latest_sample",zh),"MHz",zh,0,64,format);++display.charts;
        ImGui::PopStyleVar();display.height=ImGui::GetItemRectMax().y-block_top;
        ImGui::PopID();
    }
    draw_npu(zh);
}

void App::draw_npu(bool zh) {
    const auto history = npu.history();
    if (history.empty()) return;
    const bool expanded = ImGui::CollapsingHeader("AMD NPU", ImGuiTreeNodeFlags_DefaultOpen);
    if (ImGui::IsItemHovered()) {
        const auto info = npu.info();
        const auto columns = info.total_columns ? std::to_string(*info.total_columns) : "--";
        ImGui::SetTooltip("%s\n%s %s\n%s", info.name.empty() ? "AMD NPU" : info.name.c_str(),
                          ui::text("npu.total_columns", zh), columns.c_str(), ui::text("npu.telemetry_sources", zh));
    }
    if (!expanded) return;

    const auto& latest = history.back();
    const auto now = GetTickCount64();
    const bool current = now - latest.ts_ms <= 2000;
    ImGui::PushID("amd-npu");
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, {ImGui::GetStyle().ItemSpacing.x, 4 * ImGui::GetFontSize() / 15.f});
    const auto colors = ui::palette(ImGui::GetStyleColorVec4(ImGuiCol_WindowBg).x > .5f);
    std::vector<ui::ChartSeries> activity{
        {ui::text("npu.engine_utilization", zh), colors.stage1, {}},
        {ui::text("npu.memory_usage", zh), colors.stage2, {}}};
    activity[1].right_axis = true;
    activity[1].readout_capacity = "99999.9 MiB";
    std::vector<ui::ChartSeries> power{{ui::text("npu.estimated_power", zh), colors.warning, {}}};
    const auto axis_end = current ? latest.ts_ms : now;
    const double seconds = state.ui_gpu_history_seconds;
    const double missing = std::numeric_limits<double>::quiet_NaN();
    constexpr double bytes_per_mib = 1024.0 * 1024.0;
    double memory_min = std::numeric_limits<double>::infinity();
    double memory_max = 0;
    for (const auto& sample : history) {
        const double x = (static_cast<double>(sample.ts_ms) - static_cast<double>(axis_end)) / 1000.0;
        if (x < -seconds) continue;
        activity[0].points.push_back({x, sample.utilization.value_or(missing)});
        const double memory_mib = sample.resident_memory_bytes ? *sample.resident_memory_bytes / bytes_per_mib : missing;
        activity[1].points.push_back({x, memory_mib});
        if (sample.resident_memory_bytes) {
            memory_min = std::min(memory_min, memory_mib);
            memory_max = std::max(memory_max, memory_mib);
        }
        power[0].points.push_back({x, sample.power_w.value_or(missing)});
    }

    char text[48];
    if (current && latest.utilization) std::snprintf(text, sizeof(text), "%.1f / 100%%", *latest.utilization);
    else std::snprintf(text, sizeof(text), "-- / 100%%");
    activity[0].readout = text;
    if (current && latest.resident_memory_bytes)
        std::snprintf(text, sizeof(text), "%.1f MiB", *latest.resident_memory_bytes / bytes_per_mib);
    else std::snprintf(text, sizeof(text), "-- MiB");
    activity[1].readout = text;
    if (current && latest.power_w) std::snprintf(text, sizeof(text), "%.3f W", *latest.power_w);
    else std::snprintf(text, sizeof(text), "-- W");
    power[0].readout = text;
    power[0].readout_capacity = "999.999 W";

    ui::ChartFormat format{true, true, "%.1f s", "%.1f%%", -seconds, 0};
    format.show_axis_titles = format.legend_controls = false;
    format.show_x_ticks = format.show_x_grid = false;
    format.compact = true;
    const auto time_axis = ui::text("seconds_from_latest_sample", zh);
    if (std::isfinite(memory_min)) {
        constexpr double step = 64;
        const double lower = std::floor(std::max(0., memory_min - step / 2) / step) * step;
        const double upper = std::ceil((memory_max + step / 2) / step) * step;
        format.right_axis = ui::ChartYAxis{lower, upper, "%.0f MiB", "%.1f MiB"};
    }
    ui::chart("utilization", activity, time_axis, "%", zh, 100, 96, format);
    format.right_axis.reset();
    format.show_y_ticks = false;
    format.percent_y = false;
    format.y_format = "%.3f W";
    ui::chart("power", power, time_axis, "W", zh, 0, 64, format);
    npu_charts = 2;
    ImGui::PopStyleVar();
    ImGui::PopID();
}
bool App::edit_business(const std::string& table,const std::string& key,const std::string& value) {
    if(!ready||controller.busy()){status="Stop workers before editing workflow.";return false;}
    if(table=="gui"){status="Use the GUI preference controls to edit this section.";return false;}
    try {
        const auto address = ecm_config::toml_address(table,key);
        if (!address.option)
            throw std::runtime_error("Unknown TOML option: " + table + "." + key);
        const auto binding = config.binding_value(address.section, address.key, value);
        const auto* field = selected_option(address.section.c_str(), address.key.c_str());
        const std::string_view type = address.option->type;
        if (field && (field->has_min || field->has_max) &&
            !(type == "int|string" && binding == "auto")) {
            size_t used = 0;
            const double n = std::stod(binding, &used);
            if (used != binding.size() || !std::isfinite(n) || (field->has_min && n < field->minimum) ||
                (field->has_max && n > field->maximum))
                throw std::runtime_error("Value outside schema range: " + std::string(field->domain));
        }
        if (type == "bool") ecm_config::boolean(binding, key.c_str());
        if (type == "int" && !ecm_config::queue_order_array(*address.option,binding)) {
            int n = 0; ecm_config::assign_value(n, binding);
        }
        if (type == "u32") { uint32_t n = 0; ecm_config::assign_value(n, binding); }
        if (type == "u64") ecm_config::unsigned_integer(binding, key.c_str());
        if (type == "float" || type == "double") { double n = 0; ecm_config::assign_value(n, binding); }
        // The edited field alone is validated here. Workers own their other settings.
        const auto owner = std::string_view(address.option->table);
        const ecm_config::Entries entry{{address.key, binding}};
        if (owner == "shared" || owner == "stage1") ecm_config::read_stage1(entry);
        if (owner == "shared" || owner == "stage2") ecm_config::read_stage2(entry);
        if (owner == "workers.1") ecm_config::read_worker(entry);
        auto candidate = config;
        candidate.set(address.section, address.key, binding);
        config=std::move(candidate);gen_valid=false;status="Unsaved workflow edit";return true;
    }catch(const std::exception& error){status=error.what();return false;}
}
bool App::save_business() {
    if(!ready||controller.busy()){status="Stop workers before saving workflow.";return false;}
    ecmgui::FileStamp current;if(!ecmgui::stamp_file(config_path,current)||!same_stamp(current,config_stamp)){status="Workflow changed externally; reload before saving.";return false;}
    std::string error;if(!config.save(error)){status=error;return false;}
    const auto path=config_path;return load_config(path,false);
}
void App::save_missing_worker_names() {
    auto draft=config;
    std::map<std::pair<WorkerDevice,int>,std::string> models;
    const auto model=[&](WorkerDevice backend,int ordinal)->const std::string& {
        auto [it,added]=models.try_emplace({backend,ordinal});
        if(added && backend==WorkerDevice::opencl) {
            // The GUI's DX11 adapter can change OpenCL ICD enumeration order.
            const auto exe=ecmgui::path_join(ecmgui::exe_dir(),"ecm_gui_v2.exe");
            std::string output;int code=0;
            if(ecmgui::run_capture('"'+exe+"\" --opencl-device-name "+std::to_string(ordinal),output,code,3000) && !code)
                it->second=ecm_config::trim(std::move(output));
        } else if(added)it->second=worker_device_model(backend,ordinal);
        return it->second;
    };
    for(const auto& worker:controller.workers()) {
        const auto section="workers."+std::to_string(worker.index);
        worker_names_waiting_.erase(worker.index);
        if(!ecm_config::trim(config.get(section,"name")).empty())continue;
        if(worker.execution_target=="auto") {
            worker_names_waiting_.insert(worker.index);
            continue;
        }
        std::string name;
        if(worker.execution_target=="cpu") {
            name=model(WorkerDevice::cpu,0);
        } else {
            const auto& backend=worker.gpu_backend;
            if(backend=="cuda")name=model(WorkerDevice::cuda,worker.device);
            else if(backend=="opencl")name=model(WorkerDevice::opencl,worker.device);
            else {
                const auto executable=std::filesystem::u8path(worker.exe);
                const auto filename=ecm_config::lower(executable.filename().u8string());
                const char* opencl=worker.stage2?"ecm_opencl_stage2.exe":"ecm.exe";
                const char* cuda=worker.stage2?"ecm_stage2.exe":"ecm_cuda.exe";
                const auto has_peer=[&](const char* peer){
                    std::error_code error;
                    return std::filesystem::is_regular_file(executable.parent_path()/peer,error);
                };
                const auto has_module=[&](const char* module){
                    std::error_code error;
                    return std::filesystem::is_regular_file(
                        ecm_gpu::backend_module_path(executable.parent_path(),module),error);
                };
                const bool unified=ecm_gpu::combined_stage2_worker(executable);
                const bool runs_opencl=filename==opencl;
                const bool use_cuda=unified ? has_module("ecm_cuda.dll") :
                    !runs_opencl || has_peer(cuda) || (worker.stage2 && has_peer("ecm_cuda_stage2.exe"));
                const bool use_opencl=unified ? has_module("ecm_opencl.dll") :
                    runs_opencl || has_peer(opencl);
                if(use_cuda)
                    name=model(WorkerDevice::cuda,worker.device);
                if(name.empty() && use_opencl)
                    name=model(WorkerDevice::opencl,worker.device);
            }
        }
        if(!name.empty())draft.set(section,"name",name);
    }
    if(!draft.dirty())return;
    ecmgui::FileStamp current;
    if(!ecmgui::stamp_file(config_path,current) || !same_stamp(current,config_stamp)) {
        trace("Worker names were not saved because the workflow changed during startup.");
        return;
    }
    std::string error;
    if(!draft.save(error)){trace("Cannot save worker names: "+error);return;}
    config=std::move(draft);
    ecmgui::stamp_file(config_path,config_stamp);
    controller.refresh_names();
}
bool App::persist_preferences() {
    try {
        if(!ready || config_path.empty())throw std::runtime_error("Open a workflow TOML before saving GUI preferences.");
        ecmgui::FileStamp before,after;
        ecmgui::stamp_file(config_path,before);
        ecmgui::TomlFile disk;std::string error;
        if(!disk.load(config_path,error))throw std::runtime_error(error);
        state.apply_changes(disk);
        if(!disk.dirty()){state.mark_saved();return true;}
        if(!ecmgui::stamp_file(config_path,after) || !same_stamp(before,after))
            throw std::runtime_error("Workflow changed while preparing GUI preferences. Retry saving.");
        const bool same_workflow=same_stamp(before,config_stamp);
        auto draft=config;
        if(same_workflow && draft.dirty())state.apply_changes(draft);
        if(!disk.save(error))throw std::runtime_error(error);
        if(same_workflow) {
            config=draft.dirty()?std::move(draft):std::move(disk);
            ecmgui::stamp_file(config_path,config_stamp);
        }
        state.mark_saved();return true;
    } catch(const std::exception& error){status=error.what();return false;}
}
std::string App::pause_schedule_error_text(PauseScheduleError error,bool zh) const {
    const char* groups[]{"", "worker", "settings.pause_weekday", "settings.pause_time", "settings.pause_extra_groups", "settings.pause_application"};
    return std::string(ui::text("settings.pause_invalid_row",zh))+std::to_string(error.item)+" · "+ui::text(groups[error.group],zh);
}
bool App::save_pause_schedule(const std::vector<std::string>& rows) {
    if(!ready) return false;
    const bool zh=state.ui_language=="zh";
    PauseSchedule schedule;
    PauseScheduleError parse_error;
    if(!schedule.parse(rows,parse_error)){status=pause_schedule_error_text(parse_error,zh);return false;}
    ecmgui::FileStamp current;
    if(!ecmgui::stamp_file(config_path,current) || !same_stamp(current,config_stamp)){
        status=ui::text("settings.pause_config_changed",zh);
        return false;
    }
    const auto value=ecm_config::encode_toml_string_array(rows);
    if(config.get("gui","pause_schedule","[]")==value){
        status=ui::text("settings.pause_saved",zh);
        return true;
    }
    std::string error;
    ecmgui::TomlFile disk;
    if(!disk.load(config_path,error)){status=error;return false;}
    disk.set("gui","pause_schedule",value);
    if(!disk.save(error)){status=error;return false;}
    if(config.dirty()) config.set("gui","pause_schedule",value);
    else config=std::move(disk);
    ecmgui::stamp_file(config_path,config_stamp);
    install_pause_schedule(std::move(schedule),{},rows);
    status=ui::text("settings.pause_saved",zh);
    return true;
}
bool App::save_worker_web_token(std::string& token,std::string& error){
    ecmgui::FileStamp current;
    if(!ready||!ecmgui::stamp_file(config_path,current)||!same_stamp(current,config_stamp)){
        error=ui::text("web.token_config_changed",state.ui_language=="zh");return false;
    }
    try {
        ecmgui::TomlFile disk;
        if(!disk.load(config_path,error))return false;
        const auto generated=WorkerWeb::generate_token();
        disk.set("gui","web_token",generated);
        auto draft=config;
        if(draft.dirty())draft.set("gui","web_token",generated);
        if(!disk.save(error))return false;
        config=config.dirty()?std::move(draft):std::move(disk);
        ecmgui::stamp_file(config_path,config_stamp);
        token=generated;error.clear();return true;
    }catch(const std::exception& failure){error=failure.what();return false;}
}
bool App::regenerate_worker_web_token(){
    std::string token,error;
    if(!save_worker_web_token(token,error)){toast(error,true);return false;}
    configure_worker_web();
    toast(ui::text("web.token_saved",state.ui_language=="zh"));
    return true;
}
void App::draw_settings(bool zh) {
    if(settings_category==0){
    ImGui::SeparatorText(ui::text("settings_theme",zh));
    const auto p=ui::palette(state.ui_theme=="light");const float scale=ImGui::GetFontSize()/15.f;
    const float available=ImGui::GetContentRegionAvail().x,gap=ImGui::GetStyle().ItemSpacing.x;
    const bool two=available>=440*scale;const float width=two?(available-gap)*.5f:available;
    if(ui::theme_card("##theme-dark",ui::text("settings_theme_dark",zh),false,state.ui_theme=="dark",p,scale,width))state.ui_theme="dark";
    theme_controls[0]={(ImGui::GetItemRectMin().x+ImGui::GetItemRectMax().x)*.5f,(ImGui::GetItemRectMin().y+ImGui::GetItemRectMax().y)*.5f};
    if(two)ImGui::SameLine();
    if(ui::theme_card("##theme-light",ui::text("settings_theme_light",zh),true,state.ui_theme=="light",p,scale,width))state.ui_theme="light";
    theme_controls[1]={(ImGui::GetItemRectMin().x+ImGui::GetItemRectMax().x)*.5f,(ImGui::GetItemRectMin().y+ImGui::GetItemRectMax().y)*.5f};
    ImGui::SeparatorText(ui::text("menu.language",zh));
    const auto language_pos=ImGui::GetCursorScreenPos();ImGui::SetNextItemWidth(-1);
    language_control={language_pos.x+ImGui::GetContentRegionAvail().x*.5f,language_pos.y+ImGui::GetFrameHeight()*.5f};
    const auto selected_file=state.ui_language_file;
    const auto selected_label=ui::language_label(selected_file);
    if(ImGui::BeginCombo("##language-file",selected_label.c_str())){
        if(ImGui::IsWindowAppearing())ui::refresh_language_files();
        const auto files=ui::language_files();
        for(const auto& file:files){
            const auto label=ui::language_label(file)+"###language."+file;
            if(ImGui::Selectable(label.c_str(),file==selected_file))select_language_file(file);
            const ImVec2 center{(ImGui::GetItemRectMin().x+ImGui::GetItemRectMax().x)*.5f,(ImGui::GetItemRectMin().y+ImGui::GetItemRectMax().y)*.5f};language_file_controls[file]=center;
            if(file=="english.xml")language_items[0]=center;else if(file=="chineseSimplified.xml")language_items[1]=center;
        }
        ImGui::EndCombo();
    }
    if(ImGui::IsItemHovered())ImGui::SetTooltip("%s",(ui::language_directory()+"/"+selected_file).c_str());
    if(ImGui::Button(ui::text("reload_localization",zh)))reload_language_file();
    ImGui::SeparatorText(ui::text("settings_typography",zh));
    const float scales[]{0,1,1.25f,1.5f,2};int scale_index=0;for(int i=1;i<5;++i)if(std::abs(state.ui_scale-scales[i])<.01f)scale_index=i;
    if(chips("scale",scale_index,{ecmgui_v2::ui::text("auto_dpi",zh),"100%","125%","150%","200%"}))state.ui_scale=scales[scale_index];
    ImGui::TextWrapped("%s",ui::text("font_size",zh));
    ImGui::SetNextItemWidth(std::min(180*ImGui::GetStyle().FontScaleDpi,ImGui::GetContentRegionAvail().x));
    ImGui::SliderInt("##font-size",&state.ui_font_size,ui_limits::ui_font_size_min,ui_limits::ui_font_size_max,"%d px",ImGuiSliderFlags_AlwaysClamp);
    font_size_control={(ImGui::GetItemRectMin().x+ImGui::GetItemRectMax().x)*.5f,(ImGui::GetItemRectMin().y+ImGui::GetItemRectMax().y)*.5f};
    const auto default_size=UiValues{}.ui_font_size;const auto default_label=std::string(ecmgui_v2::ui::text("default",zh))+std::to_string(default_size);
    ImGui::SameLine();if(ImGui::SmallButton(default_label.c_str()))state.ui_font_size=default_size;
    ui::secondary_text(ecmgui_v2::ui::text("settings.font_size_hint",zh),&secondary_text_font_height);
    ImGui::TextWrapped("%s",ui::text("primary_action_font_offset",zh));
    ImGui::SetNextItemWidth(std::min(180*ImGui::GetStyle().FontScaleDpi,ImGui::GetContentRegionAvail().x));
    ImGui::SliderInt("##primary-offset",&state.ui_primary_font_offset,ui_limits::ui_primary_font_offset_min,ui_limits::ui_primary_font_offset_max,"%+d px",ImGuiSliderFlags_AlwaysClamp);
    primary_offset_control={(ImGui::GetItemRectMin().x+ImGui::GetItemRectMax().x)*.5f,(ImGui::GetItemRectMin().y+ImGui::GetItemRectMax().y)*.5f};
    ImGui::TextWrapped("%s",ui::text("secondary_text_font_offset",zh));
    ImGui::SetNextItemWidth(std::min(180*ImGui::GetStyle().FontScaleDpi,ImGui::GetContentRegionAvail().x));
    ImGui::SliderInt("##secondary-offset",&state.ui_secondary_font_offset,ui_limits::ui_secondary_font_offset_min,ui_limits::ui_secondary_font_offset_max,"%+d px",ImGuiSliderFlags_AlwaysClamp);
    secondary_offset_control={(ImGui::GetItemRectMin().x+ImGui::GetItemRectMax().x)*.5f,(ImGui::GetItemRectMin().y+ImGui::GetItemRectMax().y)*.5f};
    ImGui::SameLine();if(ImGui::SmallButton(ecmgui_v2::ui::text("reset_offsets",zh))){const UiValues defaults;state.ui_primary_font_offset=defaults.ui_primary_font_offset;state.ui_secondary_font_offset=defaults.ui_secondary_font_offset;}

    }
    if(settings_category==1){
    ecmgui_v2::ui::checkbox(ecmgui_v2::ui::text("smooth_scrolling",zh),&state.ui_smooth_scroll);
    if(ui::checkbox(ui::text("menu.keep_logs_visible",zh),&state.ui_logs_keep_visible)){if(state.ui_logs_keep_visible)state.ui_logs=true;update_logs_visibility();}
    ecmgui_v2::ui::checkbox(ecmgui_v2::ui::text("settings.external_windows",zh),&state.ui_external_windows);
    if(ImGui::IsItemHovered())ImGui::SetTooltip("%s",ecmgui_v2::ui::text("settings.external_windows_hint",zh));
    ecmgui_v2::ui::checkbox(ecmgui_v2::ui::text("show_system_title_bar",zh),&state.window_title_bar);
    if(ImGui::IsItemHovered())ImGui::SetTooltip("%s",ecmgui_v2::ui::text("settings.title_bar_hint",zh));
    ecmgui_v2::ui::checkbox(ecmgui_v2::ui::text("action_toasts_errors_always_shown",zh),&state.ui_toasts);
    {
        ImGui::SeparatorText(ecmgui_v2::ui::text("navigation_and_right_tabs",zh));
        ImGui::TextWrapped("%s",ecmgui_v2::ui::text("settings.navigation_hint",zh));
        for(int i=0;i<9;++i){if(i==5)continue;ImGui::PushID(i);bool right=ui::pinned(state.ui_right_pages,i);
            if(ecmgui_v2::ui::checkbox(ui::page_name(i,zh),&right))move_page(i,right);ImGui::PopID();}
        if(ImGui::Button(ecmgui_v2::ui::text("restore_default_layout",zh))){state.ui_right_pages=0;state.ui_right_visible=true;state.ui_inspector=true;state.ui_logs=true;reset_layout=true;}
        if(ImGui::Button(ecmgui_v2::ui::text("save_layout",zh)))save_preferences();
    }

    }
    if(settings_category==2){
    ImGui::TextUnformatted(ecmgui_v2::ui::text("gpu_chart_time_range",zh));
    const int gpu_seconds[]{15,30,60,120};int gpu_range=0;
    for(int i=0;i<4;++i)if(state.ui_gpu_history_seconds==gpu_seconds[i])gpu_range=i;
    if(chips("gpu-history",gpu_range,{"15 s","30 s","60 s","120 s"},gpu_range_controls))state.ui_gpu_history_seconds=gpu_seconds[gpu_range];
    ImGui::Separator();ImGui::TextUnformatted(ui::text("stage2.timing_source",zh));
    int timing_source=state.ui_stage2_timing_source=="previous"?1:state.ui_stage2_timing_source=="tune"?2:0;
    if(chips("stage2-timing",timing_source,{ui::text("stage2.source.auto",zh),ui::text("stage2.source.previous",zh),ui::text("stage2.source.tune",zh)})){
        const char* modes[]{"auto","previous","tune"};state.ui_stage2_timing_source=modes[timing_source];
    }
    ImGui::TextUnformatted(ui::text("stage2.tune_file",zh));char tune_path[4096];std::snprintf(tune_path,sizeof(tune_path),"%s",state.ui_stage2_tune_file.c_str());
    ImGui::SetNextItemWidth(-1);if(ImGui::InputText("##stage2-tune-path",tune_path,sizeof(tune_path)))state.ui_stage2_tune_file=tune_path;
    ImGui::TextWrapped("%s",ui::text("stage2.timing_hint",zh));

    }
    if(settings_category==3){
    ecmgui_v2::ui::checkbox(ecmgui_v2::ui::text("ely_pet",zh),&state.pet_enabled);ecmgui_v2::ui::checkbox(ecmgui_v2::ui::text("animate_pet",zh),&state.pet_animate);
    ImGui::TextUnformatted(ecmgui_v2::ui::text("pet.skin_label",zh));
    int pet_skin=0;std::vector<const char*> skin_labels;
    for(size_t i=0;i<pet::skins.size();++i){skin_labels.push_back(pet::skins[i].english);if(state.pet_skin==pet::skins[i].id)pet_skin=static_cast<int>(i);}
    if(chips("pet-skin",pet_skin,skin_labels,pet_skin_controls)){
        state.pet_skin=pet::skins[pet_skin].id;
        toast(std::string(ecmgui_v2::ui::text("pet.skin_selected",zh))+pet::skins[pet_skin].english);
    }
    if(zh)ImGui::TextDisabled("%s",pet::skins[pet_skin].chinese);

    }
    if(settings_category==4){
    ImGui::SeparatorText(ecmgui_v2::ui::text("workflow",zh));ImGui::TextUnformatted("TOML");ImGui::SetNextItemWidth(-1);ImGui::InputText("##workflow-path",config_input,sizeof(config_input));
    if(ImGui::Button(ecmgui_v2::ui::text("browse_workflow",zh))){std::string path=config_input;const char filter[]="TOML\0*.toml\0All\0*.*\0\0";if(ecmgui::browse_for_file(path,ecmgui_v2::ui::text("open_workflow",zh),std::string(filter,sizeof(filter))))std::snprintf(config_input,sizeof(config_input),"%s",path.c_str());}
    ImGui::SameLine();if(ImGui::Button(ecmgui_v2::ui::text("open_reload",zh))&&!load_config(config_input))toast(status,true);
    if(ready){
        ImGui::SeparatorText(ui::text("web.title",zh));
        if(worker_web_.running()){
            if(worker_web_bind_=="0.0.0.0"){
                ImGui::TextUnformatted(ui::text("web.local_address",zh));ImGui::SameLine();
            }
            ImGui::TextLinkOpenURL(worker_web_url_.c_str());
            if(worker_web_bind_=="0.0.0.0"){
                const auto now=GetTickCount64();
                if(now>=worker_web_next_lan_scan_){
                    worker_web_lan_=WorkerWeb::lan_ipv4_addresses();
                    worker_web_next_lan_scan_=now+10000;
                }
                ImGui::TextWrapped("%s",ui::text(worker_web_lan_.empty()?"web.lan_unavailable":"web.lan_hint",zh));
                for(const auto& endpoint:worker_web_lan_){
                    const auto url=worker_web_scheme_+endpoint.address+":"+std::to_string(worker_web_port_)+"/";
                    ImGui::PushID(endpoint.address.c_str());
                    ImGui::TextLinkOpenURL(url.c_str());ImGui::SameLine();
                    if(ImGui::SmallButton(ui::text("web.copy_address",zh))){
                        ImGui::SetClipboardText(url.c_str());
                        toast(ui::text("web.address_copied",zh));
                    }
                    if(!endpoint.interface_name.empty()){
                        ImGui::SameLine();
                        ui::secondary_text(endpoint.interface_name.c_str());
                    }
                    ImGui::PopID();
                }
            }
            if(ImGui::Button(ui::text("web.copy_token",zh))){
                ImGui::SetClipboardText(worker_web_token().c_str());
                toast(ui::text("web.token_copied",zh));
            }
        }else if(!worker_web_error_.empty())ImGui::TextWrapped("%s",worker_web_error_.c_str());
        else ImGui::TextWrapped("%s",ui::text("web.disabled",zh));
        if(worker_web_.running()||!worker_web_error_.empty()){
            if(worker_web_.running())ImGui::SameLine();
            if(ImGui::Button(ui::text("web.regenerate_token",zh)))regenerate_worker_web_token();
        }
        ImGui::SeparatorText(ui::text("settings.pause_schedule",zh));
        std::vector<char> buffer(std::max<std::size_t>(8192,pause_schedule_draft_.size()+1024));
        std::copy(pause_schedule_draft_.begin(),pause_schedule_draft_.end(),buffer.begin());
        if(ImGui::InputTextMultiline("##pause-schedule",buffer.data(),buffer.size(),{-1,ImGui::GetTextLineHeightWithSpacing()*4}))
            pause_schedule_draft_=buffer.data();
        ImGui::TextWrapped("%s",ui::text("settings.pause_hint",zh));
        if(pause_schedule_error_.group!=PauseScheduleError::None)
            ImGui::TextWrapped("%s",pause_schedule_error_text(pause_schedule_error_,zh).c_str());
        if(ImGui::Button(ui::text("settings.pause_save",zh))){
            std::istringstream input(pause_schedule_draft_);
            std::vector<std::string> rows;
            std::string row;
            while(std::getline(input,row)){
                row=ecm_config::trim(std::move(row));
                if(!row.empty()) rows.push_back(std::move(row));
            }
            const bool saved=save_pause_schedule(rows);
            toast(status,!saved);
        }
    }
    if(ImGui::CollapsingHeader(ecmgui_v2::ui::text("worker_settings",zh),ImGuiTreeNodeFlags_DefaultOpen)){
    ImGui::BeginDisabled(controller.busy()||config.dirty());
    ImGui::TextWrapped("%s",ui::text("stage1_executable",zh));ImGui::SetNextItemWidth(-1);ImGui::InputText("##stage1-path",stage1_input,sizeof(stage1_input));
    ImGui::TextWrapped("%s",ui::text("stage2_executable",zh));ImGui::SetNextItemWidth(-1);ImGui::InputText("##stage2-path",stage2_input,sizeof(stage2_input));
    auto browse_exe=[&](const char* id,char* value,size_t capacity){if(ImGui::Button(id)){std::string path=value;const char filter[]="Executable\0*.exe\0All\0*.*\0\0";if(ecmgui::browse_for_file(path,ecmgui_v2::ui::text("choose_worker_executable",zh),std::string(filter,sizeof(filter))))std::snprintf(value,capacity,"%s",path.c_str());}};
    browse_exe(ecmgui_v2::ui::text("browse_stage1",zh),stage1_input,sizeof(stage1_input));ImGui::SameLine();browse_exe(ecmgui_v2::ui::text("browse_stage2",zh),stage2_input,sizeof(stage2_input));
    ImGui::EndDisabled();
    ImGui::BeginDisabled(controller.busy() || !ready);
    ImGui::TextWrapped("%s",ui::text("settings.worker_count",zh));
    ImGui::SetNextItemWidth(std::min(240*ImGui::GetStyle().FontScaleDpi,ImGui::GetContentRegionAvail().x));
    if (ImGui::InputInt("##worker-count", &worker_count_input))
        worker_count_input = std::clamp(worker_count_input, 1, 64);
    ImGui::BeginDisabled(config.dirty());
    if(ImGui::Button(ecmgui_v2::ui::text("apply_worker_settings",zh))){
        try {
            auto draft=config;
            draft.set_int("shared","workflow_worker_count",worker_count_input);
            draft.set("gui","exe",stage1_input);
            draft.set("gui","stage2_exe",stage2_input);
            config=std::move(draft);
            if(save_business())toast(ecmgui_v2::ui::text("worker_settings_applied",zh));
            else toast(status,true);
        }catch(const std::exception& error){status=error.what();toast(status,true);}
    }
    ImGui::EndDisabled();
    ImGui::EndDisabled();
    }

    }
    if(settings_category==5){
    ImGui::BeginDisabled(controller.busy());
    if(ready && ImGui::CollapsingHeader(ecmgui_v2::ui::text("edit_computation_settings",zh),ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::TextWrapped("%s",ecmgui_v2::ui::text("settings.computation_hint",zh));
        ImGui::InputText(ecmgui_v2::ui::text("search_settings",zh),settings_search,sizeof(settings_search));
        settings_search_control=ImVec2{(ImGui::GetItemRectMin().x+ImGui::GetItemRectMax().x)*.5f,(ImGui::GetItemRectMin().y+ImGui::GetItemRectMax().y)*.5f};
        chips("settings-group",settings_group,{ecmgui_v2::ui::text("all",zh),ecmgui_v2::ui::text("shared",zh),"Stage1","Stage2",ecmgui_v2::ui::text("worker",zh)});
        const char* groups[]{"","shared","stage1","stage2","workers.1"};
        const auto visible=[&](const std::string& table,const std::string& path,const BusinessOption* option){
            // Group global settings by their public TOML table, including cross-stage options.
            const auto base=option && !ecm_config::toml_worker(table)
                ?config.display_path(option->table,option->key).first:option_table(table);
            return (!settings_group||base==groups[settings_group])&&matches(path+" "+(option?ui::text(option->description_key,zh):""),settings_search);
        };
        auto select_field=[&](const std::string& table,const std::string& key,const std::string& value){
            std::snprintf(edit_table,sizeof(edit_table),"%s",table.c_str());
            std::snprintf(edit_key,sizeof(edit_key),"%s",key.c_str());
            std::snprintf(edit_value,sizeof(edit_value),"%s",value.c_str());
        };
        int shown=0;
        if(ImGui::BeginChild("fields",ImVec2(0,180),true))for(const auto& line:config.lines())if(line.kind==ecm_config::TomlLine::Kind::KeyValue&&line.section!="gui"){
            const auto* option=line.recognized?selected_option(line.section.c_str(),line.key.c_str()):nullptr;
            auto [table,key]=option ? config.display_path(line.section,line.key) : std::make_pair(line.source_section,line.source_key);
            if(!visible(line.section,table+"."+key,option))continue;++shown;
            const auto value=option?config.display_value(line.section,line.key):line.value;
            const auto name=table+"."+key+" = "+value;
            if(ImGui::Selectable(name.c_str(),table==edit_table&&key==edit_key))select_field(table,key,value);
            if(option&&ImGui::IsItemHovered())ImGui::SetTooltip("%s",ui::text(option->description_key,zh));}
        settings_matches=shown;if(!shown)ImGui::TextUnformatted(ecmgui_v2::ui::text("no_matching_existing_settings",zh));
        ImGui::EndChild();ImGui::InputText(ecmgui_v2::ui::text("section",zh),edit_table,sizeof(edit_table));ImGui::InputText(ecmgui_v2::ui::text("key",zh),edit_key,sizeof(edit_key));
        if(ImGui::BeginCombo(ecmgui_v2::ui::text("available_settings",zh),edit_key)){
            for(const auto& option:business_options){
                const auto [table,key]=config.display_path(option.table,option.key);
                if (table.empty() || key.empty()) continue;
                const auto name=table+"."+key;
                if(!visible(option.table,name,&option))continue;
                if(ImGui::Selectable(name.c_str()))select_field(table,key,config.display_value(option.table,option.key));
                if(ImGui::IsItemHovered())ImGui::SetTooltip("%s",ui::text(option.description_key,zh));
            }
            ImGui::EndCombo();
        }
        ecm_config::TomlAddress address;
        try { address=ecm_config::toml_address(edit_table,edit_key); }
        catch(const std::exception&) {} // Input may be incomplete while typing.
        const auto* option=selected_option(address.section.c_str(),address.key.c_str());
        const std::string_view conversion=address.option?address.option->conversion:"";
        const bool converted_enum=conversion.substr(0,5)=="enum:";
        const bool converted_bool=!conversion.empty()&&!converted_enum;
        const bool order=address.option&&std::string_view(address.option->toml_key)=="queue_order";
        if(option){
            const std::string domain=order?option->domain:converted_enum?"["+std::string(conversion.substr(5))+"]":
                converted_bool?"[false|true]":option->domain;
            ImGui::TextWrapped("%s\n%s: %s | %s",ui::text(option->description_key,zh),ecmgui_v2::ui::text("type",zh),
                order?"string | string[]":converted_enum?"string":converted_bool?"bool":option->type,domain.c_str());
        }
        const bool boolean=option&&(converted_bool||std::string_view(option->type)=="bool");
        const bool toggle=option&&(boolean||(!converted_enum&&std::string_view(option->domain)=="[0|1]"));
        if(toggle){settings_bool=std::string(edit_value)=="true"||std::string(edit_value)=="1";if(ecmgui_v2::ui::checkbox(ecmgui_v2::ui::text("enabled",zh),&settings_bool))std::snprintf(edit_value,sizeof(edit_value),"%s",boolean?(settings_bool?"true":"false"):(settings_bool?"1":"0"));}
        else ImGui::InputText(ecmgui_v2::ui::text("value",zh),edit_value,sizeof(edit_value));
        if(order)ui::queue_order_editor(edit_value,sizeof(edit_value),address.option->conversion,zh);
        if(ImGui::Button(ecmgui_v2::ui::text("stage_edit",zh))&&!edit_business(edit_table,edit_key,edit_value))toast(status,true);ImGui::SameLine();if(ui::button("save-workflow",ecmgui_v2::ui::text("save_workflow",zh),ui::ButtonKind::Primary,ui::palette(ImGui::GetStyleColorVec4(ImGuiCol_WindowBg).x>.5f),ImGui::GetStyle().FontScaleDpi)&&!save_business())toast(status,true);
        ImGui::SameLine();if(ImGui::Button(ecmgui_v2::ui::text("reload_discard_edits",zh)))load_config(config_path);
        if(config.dirty())ImGui::TextUnformatted(ecmgui_v2::ui::text("unsaved_workflow_changes",zh));
    } ImGui::EndDisabled();
    }
}
}
