#include "../app.h"
#include "../ui/curve_selector.h"
#include "../ui/i18n.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <sstream>

namespace ecmgui_v2 {
namespace {
using ecmgui::GenFamily;
using Worker = ecmgui::WorkerView;

std::string grouped(uint64_t value) {
    auto text = std::to_string(value);
    for (size_t i = text.size(); i > 3; i -= 3) text.insert(i - 3, ",");
    return text;
}

std::string worker_label(const Worker& w) {
    if (w.stage1_target == "npu") return "#" + std::to_string(w.index) + "  NPU";
    return "#" + std::to_string(w.index) + "  " +
           (w.stage1_target == "cpu" ? std::string("CPU") : "GPU " + std::to_string(w.stage1_device));
}

std::string worker_list(const std::set<int>& workers) {
    std::string result;
    for (int n : workers) {
        if (!result.empty()) result += ", ";
        result += "#" + std::to_string(n);
    }
    return result;
}

void inline_if_fits(float width) {
    if (ImGui::GetItemRectMax().x + ImGui::GetStyle().ItemSpacing.x + width <=
        ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x)
        ImGui::SameLine();
}

void record_control(ui::CompactFormAudit& form, const char* name) {
    auto& field = form.fields[name];
    field.input_min = ImGui::GetItemRectMin();
    field.input_max = ImGui::GetItemRectMax();
    field.right = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
}

// Use the same spacing in the width calculation and the button group.
template<size_t N>
float choices_width(const char* const (&labels)[N]) {
    float total = float(N - 1);
    for (auto label : labels) total += ImGui::CalcTextSize(label).x + 2 * ImGui::GetStyle().FramePadding.x;
    return total;
}

template<class Mode, size_t N>
void choices(const char* const (&labels)[N], Mode& mode) {
    if (choices_width(labels) > ImGui::GetContentRegionAvail().x) {
        int selected = static_cast<int>(mode);
        ImGui::SetNextItemWidth(-1);
        if (ImGui::Combo("##mode", &selected, labels, int(N))) mode = static_cast<Mode>(selected);
        return;
    }
    ImGui::BeginGroup();
    for (size_t i = 0; i < N; ++i) {
        if (i) ImGui::SameLine(0, 1);
        const bool active = static_cast<Mode>(i) == mode;
        if (active) ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_HeaderActive));
        if (ImGui::Button(labels[i])) mode = static_cast<Mode>(i);
        if (active) ImGui::PopStyleColor();
    }
    ImGui::EndGroup();
}

void bound(const char* hint, std::string& value) {
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%s", value.c_str());
    if (ImGui::InputTextWithHint("##value", hint, buffer, sizeof(buffer))) value = buffer;
}
} // namespace

bool App::read_generator_ratio(ecmgui::B2Override& setting) try {
    const bool zh = state.ui_language == "zh";
    if (!ready || !refresh_workflow()) return false;
    const auto selected = gen_split ? gen_workers : std::set<int>{gen_worker};
    // Read saved values, including per-worker overrides. Never use unsaved edits.
    ecm_config::TomlFile disk;
    if (config.dirty() && !disk.load(config_path, status)) return false;
    if (config.dirty() && disk.workflow_source() != workflow_source_) {
        status = ui::text("message.workflow_changed_externally", zh);
        return false;
    }
    const auto& lines = (config.dirty() ? disk : config).lines();
    uint64_t ratio = 0;
    size_t count = 0;
    for (const auto& worker : controller.workers()) {
        if (!worker.accepts_stage1 || !selected.count(worker.index)) continue;
        const auto value = ecm_config::read_stage2(ecm_config::selected_entries(
            lines, worker.index, {"b2_ratio"}, config_path)).b2_ratio;
        if (count++ && value != ratio) { status = ui::text("generator.different_ratios", zh); return false; }
        ratio = value;
    }
    if (!count || count != selected.size()) { status = ui::text("generator.no_worker", zh); return false; }
    if (!ratio) { status = ui::text("generator.no_ratio", zh); return false; }
    setting.ratio = std::to_string(ratio);
    return true;
} catch (const std::exception& e) { status = e.what(); return false; }

std::string App::generator_signature() const {
    const auto& b2 = gen_info.family == GenFamily::Pm1 ? gen_pm1.b2 : gen_options.b2;
    std::ostringstream s;
    s << gen_input.revision() << '\n' << gen_split << ' ' << gen_worker << ' ' << worker_list(gen_workers)
      << '\n' << gen_b1 << '\n' << static_cast<int>(b2.mode) << '\n' << b2.absolute << '\n' << b2.ratio << '\n' << gen_pattern << '\n'
      << gen_options.curve_type << ' ' << gen_options.convert_to_pm1 << ' ' << gen_options.use_recommended << ' ' << gen_options.curves_fixed
      << ' ' << gen_options.blocks_per_sm << ' ' << gen_options.dedup << ' ' << gen_options.sort_by
      << ' ' << gen_options.sort_desc << ' ' << gen_options.sort_factors << ' ' << gen_options.skip_curves
      << ' ' << gen_options.min_n << ' ' << gen_options.max_n << ' ' << gen_options.min_curves
      << ' ' << gen_options.max_curves << ' ' << static_cast<int>(gen_options.aid) << ' ' << static_cast<int>(gen_pm1.aid)
      << '\n' << gen_pm1.convert << ' ' << gen_pm1.drop_depth
      << '\n' << gen_pm1.b1 << '\n' << config_path;
    for (const auto& w : controller.workers())
        if (gen_split ? gen_workers.count(w.index) != 0 : gen_worker == w.index)
            s << '\n' << w.index << ' ' << w.accepts_stage1 << ' ' << w.stage1_target << ' '
              << w.stage1_device << ' ' << w.worktodo;
    return s.str();
}

bool App::preview_generator() try {
    gen_valid = false;
    gen_preview = {};
    gen_batches.clear();
    if (!ready) { status = "Open a workflow TOML to manage workers."; return false; }
    if (!refresh_workflow()) return false;
    const auto selected = gen_split ? gen_workers : std::set<int>{gen_worker};
    std::map<int, const Worker*> targets;
    for (const auto& w : controller.workers())
        if (selected.count(w.index) && w.accepts_stage1 && !w.worktodo.empty())
            targets.emplace(w.index, &w);
    if (selected.empty() || selected.size() != targets.size()) {
        status = "Select a valid target worker.";
        return false;
    }
    gen_inspected = gen_input.revision();
    gen_info = ecmgui::inspect_input(gen_input.text());
    gen_input_tasks = gen_info.tasks;
    gen_options.targets.assign(selected.begin(), selected.end());
    if (gen_info.family == GenFamily::Mixed || gen_info.family == GenFamily::Empty) {
        status = gen_info.family == GenFamily::Mixed ? "Import ECM, PRP and P-1 in separate batches."
                                                     : "Paste worktodo assignments first.";
        return false;
    }
    if (gen_info.family == GenFamily::Pm1) {
        gen_preview = ecmgui::preview_pm1(gen_input.text(), gen_options.targets, gen_pm1);
    } else if (gen_info.family == GenFamily::Prp) {
        gen_preview = ecmgui::preview_prp(gen_input.text(), gen_options.targets);
    } else {
        gen_options.valid = true;
        gen_options.set_b1 = gen_b1;
        gen_options.save_pattern = gen_pattern;
        std::map<int, ecmgui::GpuProfile> profiles;
        std::map<std::pair<std::string,int>, int> devices;
        if (!gen_options.convert_to_pm1) {
            for (const auto& [index, worker] : targets) {
                if (worker->stage1_target == "cpu" && (gen_options.use_recommended ||
                    gen_options.curve_type == "m2" || gen_options.curve_type == "m3")) {
                    status = "CPU workers support Edwards and Montgomery m0 without GPU recommendations.";
                    return false;
                }
                if (!gen_options.use_recommended) continue;
                const auto device = worker->stage1_device;
                const auto entry = devices.emplace(std::make_pair(worker->gpu_backend, device), index);
                if (!entry.second) {
                    profiles.emplace(index, profiles.at(entry.first->second));
                    continue;
                }
                std::string cmd = '"' + controller.resolve_stage1_exe() + "\" --config \"" + config_path +
                                  "\" --worker " + std::to_string(index) + " --gpu-info -d " + std::to_string(device) +
                                  " --curve " + (gen_options.curve_type == "e" ? "ed" : "mont");
                if (gen_options.curve_type != "e") cmd += " --gpu-param " + gen_options.curve_type.substr(1);
                std::string output, error;
                int code = -1;
                if (!ecmgui::run_capture(cmd, output, code, 20000) || code ||
                    !ecmgui::parse_gpu_info(output, profiles[index], error)) {
                    status = "GPU profile unavailable: " + worker_label(*worker) + " " + error;
                    return false;
                }
            }
        }
        gen_preview = ecmgui::generate(gen_input.text(), {}, gen_options, profiles);
    }
    if (!gen_preview.ok) { status = gen_preview.error; return false; }
    if (gen_preview.copy_only.empty()) {
        // Different workers can share one physical queue or override its path.
        std::map<std::string, size_t, decltype(&ecm_io::file_identity_less)> files(&ecm_io::file_identity_less);
        for (const auto& segment : gen_preview.segments) {
            const auto& path = targets.at(segment.worker)->worktodo;
            const auto native = std::filesystem::u8path(path);
            if (ecm_io::same_file_resource(native, std::filesystem::u8path(config_path)))
                throw std::runtime_error("The queue cannot be the workflow TOML.");
            const auto entry = files.emplace(ecm_io::file_identity(native), gen_batches.size());
            if (entry.second) {
                ecmgui::QueueBatch batch{path};
                if (!ecmgui::stamp_file(path, batch.stamp) && batch.stamp.exists)
                    throw std::runtime_error("Cannot read target queue " + path);
                gen_batches.push_back(std::move(batch));
            }
            gen_batches.at(entry.first->second).text += ecmgui::section_text(segment);
        }
    }
    gen_signature = generator_signature();
    gen_valid = true;
    status = "Preview ready";
    trace("generator: preview ready");
    return true;
} catch (const std::exception& e) {
    status = e.what();
    return false;
}

bool App::apply_generator() {
    if (!ready || !gen_valid || generator_signature() != gen_signature) {
        gen_valid = false;
        status = "Preview expired; generate again.";
        return false;
    }
    if (!refresh_workflow()) { gen_valid = false; return false; }
    if (!gen_preview.copy_only.empty() || gen_batches.empty()) {
        status = "This batch can only be copied.";
        return false;
    }
    gen_valid = false;
    if (!ecmgui::apply_batches(gen_batches, status)) return false;
    status = "Queue appended: " + std::to_string(gen_preview.output_count());
    trace("generator: " + status);
    return true;
}

void App::draw_generator_bounds(bool pm1, bool zh, ecmgui::B2Override& b2) {
    const auto tr = [zh](const char* key) { return ui::text(key, zh); };
    const auto& style = ImGui::GetStyle();
    using Mode = ecmgui::B2Mode;
    ImGui::PushID(pm1 ? "pm1-bounds" : "ecm-bounds");
    const float unit = ImGui::GetFontSize();
    const float gap = style.ItemSpacing.x;
    const auto width = [](const char* s) { return ImGui::CalcTextSize(s).x; };
    const char* modes[]{tr("generator.keep"),tr("generator.absolute"),tr("generator.ratio"),tr("generator.zero")};
    const float available = ImGui::GetContentRegionAvail().x;
    const float labels = width("B1") + width("B2") + 3 * gap;
    const float buttons = choices_width(modes);
    // Both fields retain their positions when switching modes, including Keep and Zero.
    const float space = available - labels - buttons - gap;
    const float field = space >= 16 * unit ? (std::min)(10 * unit, space / 2)
                                          : std::clamp((available - labels) / 2, 8 * unit, 10 * unit);
    auto begin_field = [&](const char* id, const char* label) {
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted(label);
        auto& rect = generator_form.fields[id];
        rect.label_min = ImGui::GetItemRectMin();
        rect.label_max = ImGui::GetItemRectMax();
        ImGui::SameLine();
        ImGui::SetNextItemWidth((std::min)(field, ImGui::GetContentRegionAvail().x));
    };
    begin_field("b1", "B1");
    if (pm1) bound(tr(gen_info.pfactor && gen_pm1.convert ? "generator.required" : "generator.b1_hint"),gen_pm1.b1);
    else ImGui::InputTextWithHint("##b1",tr("generator.b1_hint"),gen_b1,sizeof(gen_b1));
    record_control(generator_form, "b1");

    const float second = width("B2") + gap + field;
    const float group = second + gap + buttons;
    inline_if_fits(group <= available ? group : second);
    begin_field("b2", "B2");
    if (b2.mode == Mode::Absolute) {
        ImGui::PushID("absolute");
        bound("B2", b2.absolute);
        ImGui::PopID();
    } else if (b2.mode == Mode::Ratio) {
        const float slot = ImGui::CalcItemWidth();
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted("B1 ×");
        ImGui::SameLine();
        ImGui::PushID("ratio");
        ImGui::SetNextItemWidth((std::max)(1.f, slot - width("B1 ×") - gap));
        bound("B2/B1", b2.ratio);
        ImGui::PopID();
    } else {
        const bool zero = b2.mode == Mode::Zero;
        char empty[1]{};
        ImGui::BeginDisabled();
        ImGui::InputTextWithHint("##fixed", zero ? "0" : modes[0], empty, sizeof(empty), ImGuiInputTextFlags_ReadOnly);
        ImGui::EndDisabled();
        if (zero && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
            ImGui::SetTooltip("%s",tr("generator.zero_hint"));
    }
    record_control(generator_form, "b2");
    inline_if_fits(buttons);
    choices(modes, b2.mode);
    record_control(generator_form, "b2-mode");
    if (b2.mode == Mode::Ratio) {
        inline_if_fits(width(tr("generator.read_ratio")) + 2 * style.FramePadding.x);
        ImGui::BeginDisabled(!ready);
        if (ImGui::Button(tr("generator.read_ratio")) && !read_generator_ratio(b2)) toast(status,true);
        ImGui::EndDisabled();
    }
    ImGui::PopID();
}

float App::generator_text_size(float body_size) const {
    return gen_text_zoom_px ? std::round(gen_text_zoom_px)
                             : std::max(float(ui_limits::ui_font_size_min), body_size - 2.f);
}

void App::draw_generator(const ui::Fonts& fonts) {
    const bool zh = fonts.chinese;
    const auto tr = [zh](const char* key) { return ui::text(key, zh); };
    const auto& list = controller.workers();
    const auto& style = ImGui::GetStyle();
    const auto palette = ui::palette(ImGui::GetStyleColorVec4(ImGuiCol_WindowBg).x > .5f);
    const float scale = style.FontScaleDpi;
    const auto check_next = [&](const char* key, bool& value) {
        inline_if_fits(ui::checkbox_width(tr(key)));
        return ui::checkbox(tr(key), &value);
    };
    ImGui::TextUnformatted(tr("task_generator"));
    inline_if_fits(ImGui::CalcTextSize(tr("generator.formats")).x);
    ImGui::TextDisabled("%s", tr("generator.formats"));
    // Keep both box heights independent of their shared text size.
    const float input_height = ImGui::GetTextLineHeight() * 6 + style.FramePadding.y * 2;
    const float text_size = generator_text_size(fonts.base_size);
    ImGui::PushFont(fonts.mono, text_size);
    auto& input = gen_input.buffer();
    if (ImGui::InputTextMultiline("##assignments", input.data(), input.size(),
            {-1, input_height}, ImGuiInputTextFlags_CallbackResize,
            [](ImGuiInputTextCallbackData* data) {
                auto& value = *static_cast<ecmgui::GenInputText*>(data->UserData);
                value.resize_buffer(static_cast<std::size_t>(data->BufSize));
                data->Buf = value.buffer().data();
                return 0;
            }, &gen_input))
        gen_input.accept_edit();
    ImGui::PopFont();
    bool editor_hovered = ImGui::IsItemHovered();
    if (gen_inspected != gen_input.revision()) {
        gen_inspected = gen_input.revision();
        gen_info = ecmgui::inspect_input(gen_input.text());
        gen_input_tasks = gen_info.tasks;
    }
    const bool pm1 = gen_info.family == GenFamily::Pm1;
    const bool prp = gen_info.family == GenFamily::Prp;
    const bool mixed = gen_info.family == GenFamily::Mixed;
    const bool ecm = !prp && !pm1 && !mixed;
    ImGui::Text(tr("generator.input_tasks"), gen_input_tasks);
    const auto zoom_hint = tr("generator.text_zoom");
    const auto hint_width = ImGui::CalcTextSize(zoom_hint).x + ImGui::CalcTextSize("30 px  ·  ").x;
    if (ImGui::GetItemRectMax().x + style.ItemSpacing.x + hint_width <=
        ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x) {
        ImGui::SameLine();
        ImGui::TextDisabled("%.0f px  ·  %s", text_size, zoom_hint);
    } else if (ImGui::IsItemHovered()) ImGui::SetTooltip("%.0f px  ·  %s", text_size, zoom_hint);
    if (mixed) {
        ImGui::TextWrapped("%s",tr("generator.mixed"));
    } else if (prp) {
        inline_if_fits(ImGui::CalcTextSize(tr("generator.prp_import")).x);
        ImGui::TextWrapped("%s",tr("generator.prp_import"));
    }
    const auto selected = [&](const Worker& worker) {
        return gen_split ? gen_workers.count(worker.index) != 0 : gen_worker == worker.index;
    };
    const auto has_cpu = [&]() {
        return std::any_of(list.begin(), list.end(), [&](const auto& w) {
            return selected(w) && w.stage1_target == "cpu";
        });
    };
    const auto choose_workers = [&]() {
        std::string shown;
        if (gen_split) shown = worker_list(gen_workers);
        else for (const auto& w : list)
            if (w.accepts_stage1 && w.index == gen_worker) shown = worker_label(w);
        if (shown.empty()) shown = tr("generator.choose");
        if (ImGui::BeginCombo("##targets", shown.c_str())) {
            if (gen_split) {
                if (ImGui::SmallButton(tr("generator.all")))
                    for (const auto& w : list) if (w.accepts_stage1) gen_workers.insert(w.index);
                ImGui::SameLine();
                if (ImGui::SmallButton(tr("generator.none"))) gen_workers.clear();
                ImGui::Separator();
            }
            for (const auto& w : list) {
                ImGui::PushID(w.index);
                const auto label = worker_label(w) + (w.name.empty() ? "" : "  " + w.name) +
                                   (w.accepts_stage1 ? "" : "  " + std::string(tr("generator.stage2_only")));
                ImGui::BeginDisabled(!w.accepts_stage1);
                if (gen_split) {
                    bool picked = selected(w);
                    if (ui::checkbox(label.c_str(), &picked)) {
                        if (picked) gen_workers.insert(w.index);
                        else gen_workers.erase(w.index);
                    }
                } else if (ImGui::Selectable(label.c_str(), selected(w))) gen_worker = w.index;
                if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
                    ImGui::SetTooltip("%s", w.worktodo.c_str());
                ImGui::EndDisabled();
                ImGui::PopID();
            }
            ImGui::EndCombo();
        }
        if (ImGui::IsItemHovered()) {
            ImGui::BeginTooltip();
            for (const auto& w : list) if (selected(w)) ImGui::Text("#%d  %s", w.index, w.worktodo.c_str());
            ImGui::EndTooltip();
        }
    };
    const auto number = [](long long& value) { ImGui::InputScalar("##value",ImGuiDataType_S64,&value); };
    const bool ecm_pm1 = ecm && gen_options.convert_to_pm1;
    if (ecm) {
        ui::checkbox(tr("generator.ecm_to_pm1"), &gen_options.convert_to_pm1);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", tr("generator.ecm_to_pm1_hint"));
    }
    if (ecm && !ecm_pm1) {
        int curve = 0;
        for (const auto& preset : ecmgui::curve_presets)
            if (preset.generator && gen_options.curve_type == preset.generator) curve = preset.id;
        if (ui::curve_buttons("generator-curve",curve,true,zh,generator_curve_controls))
            gen_options.curve_type = ecmgui::curve_presets[curve].generator;
        if (has_cpu()) gen_options.use_recommended = false;
    } else generator_curve_controls.clear();
    {
        ui::CompactForm form("generator-fields", generator_form, ecm && !ecm_pm1);
        form.field("worker", tr("target_worker"), choose_workers, tr("generator.split"), [&] {
            ui::checkbox(tr("generator.split"), &gen_split);
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s",tr("generator.split_hint"));
        });
        if (ecm && !ecm_pm1) {
            form.field("curves", tr(gen_options.use_recommended ? "blocks_per_sm" : "fixed_curves"), [&] {
                if (gen_options.use_recommended) ImGui::InputInt("##value",&gen_options.blocks_per_sm,0,0);
                else {
                    number(gen_options.curves_fixed);
                    if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s",tr("generator.fixed_hint"));
                }
            }, tr("generator.recommend"), [&] {
                const bool cpu = has_cpu();
                if (cpu) gen_options.use_recommended = false;
                ImGui::BeginDisabled(cpu);
                if (ui::checkbox(tr("generator.recommend"),&gen_options.use_recommended) && gen_options.use_recommended)
                    gen_options.curves_fixed = -1;
                ImGui::EndDisabled();
                if (cpu && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
                    ImGui::SetTooltip("%s",tr("generator.cpu"));
            });
        }
    }
    auto& b2 = pm1 ? gen_pm1.b2 : gen_options.b2;
    if (ecm || pm1) draw_generator_bounds(pm1,zh,b2);
    if (ecm && !ecm_pm1) {
        const auto label = tr("save_pattern");
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted(label);
        ImGui::SameLine();
        ImGui::SetNextItemWidth((std::min)(ImGui::GetContentRegionAvail().x, ImGui::GetFontSize() * 21));
        ImGui::InputText("##save-pattern",gen_pattern,sizeof(gen_pattern));
    }
    if (ecm || pm1) {
        auto& mode = pm1 ? gen_pm1.aid : gen_options.aid;
        const char* labels[]{tr("generator.aid_keep"), tr("generator.aid_remove"), tr("generator.aid_na")};
        const float width = ImGui::CalcTextSize("AID").x + style.ItemSpacing.x + choices_width(labels);
        if (ecm && !ecm_pm1) inline_if_fits(width);
        ImGui::PushID("generator-aid");
        ImGui::BeginGroup();
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted("AID");
        ImGui::SameLine();
        choices(labels, mode);
        ImGui::EndGroup();
        record_control(generator_form, "aid");
        ImGui::SetItemTooltip("%s", tr("generator.aid_hint"));
        ImGui::PopID();
    }
    if (pm1) {
        const auto option = [&](const char* id, const char* key, bool& value) {
            inline_if_fits(ui::checkbox_width(tr(key)));
            ImGui::AlignTextToFramePadding();
            ui::checkbox(tr(key), &value);
            record_control(generator_form, id);
        };
        if (gen_info.pfactor) option("pfactor", "generator.convert", gen_pm1.convert);
        ImGui::BeginDisabled(!b2.active());
        option("drop-depth", "generator.drop_depth", gen_pm1.drop_depth);
        ImGui::EndDisabled();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) ImGui::SetTooltip("%s",tr("generator.depth_hint"));
        if (gen_info.pfactor)
            ImGui::TextWrapped("%s",tr(gen_pm1.convert ? "generator.pfactor_hint" : "generator.copy_only"));
        if (std::any_of(list.begin(),list.end(),[&](const auto& w) {
                return selected(w) && w.stage1_target != "gpu";
            })) ImGui::TextWrapped("%s", tr("generator.pm1_gpu"));
    }
    if (ecm_pm1 && std::any_of(list.begin(),list.end(),[&](const auto& w) {
            return selected(w) && w.stage1_target != "gpu";
        })) ImGui::TextWrapped("%s", tr("generator.pm1_gpu"));
    if (ecm) {
        if (ImGui::CollapsingHeader(tr("filters_and_ordering"))) {
            ui::checkbox(tr("deduplicate"),&gen_options.dedup);
            check_next("descending",gen_options.sort_desc);
            check_next("sort_known_factors",gen_options.sort_factors);
            ui::CompactFormAudit audit;
            ui::CompactForm form("generator-filters",audit);
            form.field("sort",tr("sort_keys"),[&] {
                char value[128];
                std::snprintf(value,sizeof(value),"%s",gen_options.sort_by.c_str());
                if (ImGui::InputText("##value",value,sizeof(value))) gen_options.sort_by = value;
            });
            if (!ecm_pm1) form.field("skip",tr("skip_curves"),[&] { number(gen_options.skip_curves); });
            form.field("n-min",tr("generator.min_exponent"),[&] { number(gen_options.min_n); });
            form.field("n-max",tr("max_exponent"),[&] { number(gen_options.max_n); });
            form.field("curves-min",tr("min_input_curves"),[&] { number(gen_options.min_curves); });
            form.field("curves-max",tr("max_input_curves"),[&] { number(gen_options.max_curves); });
        }
    }

    if (gen_valid && generator_signature() != gen_signature) gen_valid = false;
    const bool none = gen_split ? gen_workers.empty() : !gen_worker;
    if (none || !ready) ImGui::TextWrapped("%s", tr("generator.no_worker"));
    const bool needs_b1 = pm1 && gen_info.pfactor && gen_pm1.convert && gen_pm1.b1.find_first_not_of(" \t") == std::string::npos;
    const auto action = [&](const char* id, const char* label, bool disabled, bool first = false) {
        if (!first) inline_if_fits(ImGui::CalcTextSize(label).x + ImGui::GetFontSize() * 2);
        ImGui::BeginDisabled(disabled);
        const bool clicked = ui::button(id, label, first ? ui::ButtonKind::Primary : ui::ButtonKind::Secondary, palette, scale);
        ImGui::EndDisabled();
        return clicked;
    };
    if (action("generate-preview",tr("generate_preview"),!ready || none || mixed || needs_b1 || gen_input.text().empty(),true) &&
        !preview_generator()) toast(status,true);
    if (action("apply-preview",tr("append_to_queue"),!gen_valid || !gen_preview.copy_only.empty())) {
        if (!apply_generator()) toast(status,true);
        else toast(status);
    }
    if (action("copy-preview",tr("copy_preview"),!gen_valid)) ImGui::SetClipboardText(gen_preview.text.c_str());
    if (!gen_preview.text.empty()) {
        ImGui::Text(tr("generator.preview_summary"),tr(gen_valid ? "current_preview" : "expired_preview"),
                    gen_preview.read, gen_preview.output_count(), gen_preview.duplicates);
        if (gen_preview.converted) {
            inline_if_fits(ImGui::GetFontSize()*11);
            ImGui::Text(tr("generator.converted"),gen_preview.converted);
        }
        if (gen_valid && gen_preview.b2_overrides) {
            auto range = grouped(gen_preview.b2_min);
            if (gen_preview.b2_max != gen_preview.b2_min) range += " – " + grouped(gen_preview.b2_max);
            const auto prefix = b2.mode == ecmgui::B2Mode::Ratio ? "B1 × " + b2.ratio + "  ·  " : std::string{};
            ImGui::TextWrapped(tr("generator.overrides"),(prefix + range).c_str(),gen_preview.b2_overrides);
        }
        std::string distribution;
        for (const auto& segment : gen_preview.segments) {
            if (!distribution.empty()) distribution += "    ";
            distribution += "#" + std::to_string(segment.worker) + " × " + std::to_string(segment.lines.size());
        }
        if (!distribution.empty()) ImGui::TextWrapped("%s",distribution.c_str());
        if (!gen_preview.copy_only.empty() && gen_preview.copy_only != "Pfactor")
            ImGui::TextWrapped("%s  %s",tr("generator.unsupported"),gen_preview.copy_only.c_str());
        for (const auto& e : gen_preview.parse_errors) ImGui::TextWrapped("%s",e.c_str());
        for (const auto& e : gen_preview.warnings) ImGui::TextWrapped("%s",e.c_str());
        const float output_height = std::max(ImGui::GetTextLineHeight()*6, ImGui::GetContentRegionAvail().y-4);
        ImGui::PushFont(fonts.mono, text_size);
        ImGui::InputTextMultiline("##generator-output",gen_preview.text.data(),gen_preview.text.size()+1,
                                  {-1,output_height},
                                  ImGuiInputTextFlags_ReadOnly);
        ImGui::PopFont();
        editor_hovered = editor_hovered || ImGui::IsItemHovered();
    }
    const auto& io = ImGui::GetIO();
    if (io.KeyCtrl && editor_hovered) {
        if (ImGui::IsKeyPressed(ImGuiKey_0, false) || ImGui::IsKeyPressed(ImGuiKey_Keypad0, false))
            gen_text_zoom_px = 0;
        else if (io.MouseWheel != 0.f) {
            // Accumulate fractional wheel deltas, but bake only whole font sizes.
            const float current = gen_text_zoom_px ? gen_text_zoom_px : text_size;
            gen_text_zoom_px = std::clamp(current + io.MouseWheel,
                float(ui_limits::ui_font_size_min), float(ui_limits::ui_font_size_max));
        }
    }
}
} // namespace ecmgui_v2
