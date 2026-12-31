#include "station.h"
#include "common/group_order/group_order.h"
#include "../shared/bound_display.h"
#include "../shared/group_order_presentation.h"
#include "../shared/probability_presets.h"
#include "primenet/registration.h"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <commdlg.h>
#include <cstdio>
#include <filesystem>
#include <iomanip>
#include <memory>
#include <sstream>

namespace ecmgui_v3 {
namespace fs = std::filesystem;
using ecmgui::web_snapshot::flag;
using ecmgui::web_snapshot::number;

namespace {
int parse_int(std::string_view text, int lo, int hi, int fallback = 0, bool required = true) {
    if (text.empty()) {
        if (!required) return fallback;
        throw std::runtime_error("Missing integer value.");
    }
    int value = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() || value < lo || value > hi)
        throw std::runtime_error("Invalid numeric value.");
    return value;
}

long long parse_i64(std::string_view text, long long fallback) {
    if (text.empty()) return fallback;
    long long value = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size())
        throw std::runtime_error("Invalid integer value.");
    return value;
}

double parse_double(const Value& v, double fallback) {
    const auto text = v.text();
    if (text.empty()) return fallback;
    double value = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() || !std::isfinite(value))
        return fallback;
    return value;
}

bool parse_bool(const Value& v, bool fallback = false) {
    if (v.type == 'n') {
        if (v.scalar == "true") return true;
        if (v.scalar == "false") return false;
        return fallback;
    }
    const auto text = v.text();
    if (text.empty()) return fallback;
    return text == "true" || text == "1" || text == "yes";
}

Value real_value(double x) {
    if (!std::isfinite(x)) {
        Value v; v.scalar = "null"; return v;
    }
    std::ostringstream s;
    s.imbue(std::locale::classic());
    s << std::setprecision(15) << x;
    return Value::number(s.str());
}

std::string_view trim_number(std::string_view text) {
    constexpr std::string_view blanks[] = {" ", "\t", "\r", "\n", "\v", "\f", "\xC2\xA0", "\xE3\x80\x80"};
    while (!text.empty()) {
        const auto before = text.size();
        for (const auto blank : blanks) {
            if (text.substr(0, blank.size()) == blank) text.remove_prefix(blank.size());
            if (text.size() >= blank.size() && text.substr(text.size() - blank.size()) == blank)
                text.remove_suffix(blank.size());
        }
        if (text.size() == before) break;
    }
    return text;
}

std::string pick_tool_file(const Station& gui, HWND owner, bool executable) {
    std::vector<wchar_t> name(32768);
    OPENFILENAMEW ofn{};
    ofn.lStructSize = sizeof(ofn);
    ofn.hwndOwner = owner;
    ofn.lpstrFile = name.data();
    ofn.nMaxFile = static_cast<DWORD>(name.size());
    const auto title = gui.caption(executable ? "native.pick_gp" : "native.pick_results");
    const auto filter = gui.result_filter(executable);
    ofn.lpstrTitle = title.c_str();
    ofn.lpstrFilter = filter.c_str();
    ofn.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR | OFN_EXPLORER | OFN_DONTADDTORECENT;
    if (!GetOpenFileNameW(&ofn)) return {};
    return fs::path(name.data()).u8string();
}

std::string worker_label(const ecmgui::WorkerView& w) {
    if (w.stage1_target == "npu") return "#" + std::to_string(w.index) + "  NPU";
    return "#" + std::to_string(w.index) + "  " +
           (w.stage1_target == "cpu" ? std::string("CPU") : "GPU " + std::to_string(w.stage1_device));
}

Value serialize_prob_params(const ecmgui::probability_ui::Parameters& p) {
    Value o; o.type = 'o';
    o.set("factor_bits", real_value(p.factor_bits));
    o.set("b1", real_value(p.b1));
    o.set("b2", real_value(p.b2));
    o.set("effective_b2", real_value(ecmgui::probability_ui::effective_b2(p)));
    o.set("b2_ratio", real_value(p.b2_ratio));
    o.set("curves", real_value(p.curves));
    o.set("effective_divisor", real_value(p.effective_divisor));
    o.set("stage2", flag(p.stage2));
    o.set("ratio_mode", flag(p.ratio_mode));
    o.set("scope", number(static_cast<int>(p.scope)));
    return o;
}

ecmgui::probability_ui::Parameters parse_prob_params(const Value& v) {
    ecmgui::probability_ui::Parameters p;
    p.factor_bits = parse_double(v.get("factor_bits"), p.factor_bits);
    p.b1 = parse_double(v.get("b1"), p.b1);
    p.b2 = parse_double(v.get("b2"), p.b2);
    p.b2_ratio = parse_double(v.get("b2_ratio"), p.b2_ratio);
    p.curves = parse_double(v.get("curves"), p.curves);
    p.effective_divisor = parse_double(v.get("effective_divisor"), p.effective_divisor);
    p.stage2 = parse_bool(v.get("stage2"), p.stage2);
    p.ratio_mode = parse_bool(v.get("ratio_mode"), p.ratio_mode);
    const int scope = parse_int(v.get("scope").text(), 0, 2, static_cast<int>(p.scope), false);
    p.scope = static_cast<ecmgui::probability_ui::Scope>(scope);
    if (!p.stage2) p.scope = ecmgui::probability_ui::Scope::Stage1;
    return p;
}
} // namespace

// ── GPU Clocks + Automation Policy ───────────────────────────────────────────

void Station::reload_clock_profiles() {
    saved_clock_profiles_.clear();
    saved_clock_automatic_.clear();
    clock_profiles_valid_ = ecmgui::parse_clock_profiles(
        config.get("gui", "gpu_clock_ranges"), saved_clock_profiles_, &saved_clock_automatic_);
    if (!clock_policies_seeded_) {
        clock_policies_seeded_ = true;
        for (const auto& entry : saved_clock_profiles_) {
            if (!clock_auto_policies_.count(entry.first)) {
                auto& policy = clock_auto_policies_[entry.first];
                policy.range = entry.second;
                policy.enabled = saved_clock_automatic_.count(entry.first) != 0;
            }
        }
    }
    if (!clock_profiles_valid_)
        post_notice("Invalid gui.gpu_clock_ranges; clock profile saving disabled until corrected.");
}

bool Station::save_gpu_clock_range(const std::string& uuid, ecmgui::ClockRange range, bool automatic, std::string& error) {
    if (!ready) { error = "Open a workflow TOML to save GPU clock policies."; return false; }
    if (!ecmgui::clock_uuid(uuid) || !range.valid()) { error = "Invalid GPU clock range."; return false; }
    if (!clock_profiles_valid_) { error = "Existing gui.gpu_clock_ranges in TOML is invalid."; return false; }
    if (!refresh_workflow()) { error = status; return false; }
    ecm_config::TomlFile disk;
    if (!disk.load(config_path, error)) return false;
    ecmgui::ClockProfiles profiles;
    std::set<std::string> autos;
    if (!ecmgui::parse_clock_profiles(disk.get("gui", "gpu_clock_ranges"), profiles, &autos)) {
        error = "Existing gui.gpu_clock_ranges in TOML is invalid.";
        return false;
    }
    profiles[uuid] = range;
    if (automatic) autos.insert(uuid);
    else autos.erase(uuid);
    const auto encoded = ecmgui::encode_clock_profiles(profiles, autos);
    if (encoded.empty() || encoded.size() > 16384) { error = "Clock profile list exceeds size limit."; return false; }
    disk.set("gui", "gpu_clock_ranges", encoded);
    if (!disk.save(error, &workflow_source_)) return false;
    adopt_workflow(std::move(disk));
    saved_clock_profiles_ = std::move(profiles);
    saved_clock_automatic_ = std::move(autos);
    auto& policy = clock_auto_policies_[uuid];
    policy.range = range;
    policy.enabled = automatic;
    if (!automatic) policy.reset_violation();
    else {
        policy.startup = false;
        policy.checked_hour = ecmgui::clock_local_hour();
        policy.reset_violation();
    }
    return true;
}

void Station::clock_failure(int index, const char* action, int error, const std::string& detail,
                            ecmgui::ClockRange range) {
    // Keep simultaneous device failures separate until the desktop receives a snapshot.
    Value event; event.type = 'o';
    event.set("id", Value::string(std::to_string(GetCurrentProcessId()) + "-" +
        std::to_string(GetTickCount64()) + "-" + std::to_string(++clock_event_id_)));
    event.set("index", number(index));
    event.set("action", Value::string(action));
    event.set("error", number(error));
    event.set("hint", Value::string(error ? ecmgui::clock_error_key(error) : "gpu.clock_unavailable"));
    event.set("detail", Value::string(detail));
    if (range.valid()) {
        event.set("low", number(range.low));
        event.set("high", number(range.high));
    }
    clock_failures_.type = 'a';
    auto& events = clock_failures_.items;
    if (events.size() >= 16) events.erase(events.begin());
    events.push_back(std::move(event));
}

void Station::tick_gpu_clocks() {
    const auto now = GetTickCount64();
    const auto hour = ecmgui::clock_local_hour();
    for (const auto& device : gpu_.devices()) {
        auto snap = clocks_.get(device.index);
        auto& seen = clock_completions_[device.index];
        if (snap.completed != seen) {
            seen = snap.completed;
            if (snap.action != ecmgui::ClockAction::Query) {
                const auto pending = clock_pending_.find(device.index);
                if (!snap.error) {
                    auto& policy = clock_auto_policies_[snap.uuid];
                    const auto applied = [&](const char* reason) {
                        const auto now_wall = std::chrono::system_clock::now().time_since_epoch();
                        clock_last_apply_[snap.uuid] = {reason,
                            std::chrono::duration_cast<std::chrono::milliseconds>(now_wall).count()};
                    };
                    if (snap.action == ecmgui::ClockAction::Reset) {
                        policy.enabled = false;
                        policy.reset_violation();
                        applied("reset");
                    } else if (pending != clock_pending_.end()) {
                        if (pending->second.reason == ecmgui::ClockAutoReason::None) {
                            policy.range = pending->second.range;
                            policy.enabled = pending->second.automatic;
                            policy.startup = false;
                            policy.checked_hour = hour;
                            policy.reset_violation();
                            applied("manual");
                        } else {
                            applied(pending->second.reason == ecmgui::ClockAutoReason::Startup
                                ? "startup" : pending->second.reason == ecmgui::ClockAutoReason::Hourly ? "hourly" : "deviation");
                        }
                    }
                } else {
                    const bool reset = snap.action == ecmgui::ClockAction::Reset;
                    const ClockPending request = pending == clock_pending_.end() ? ClockPending{} : pending->second;
                    const char* action = reset ? "reset" :
                        request.reason == ecmgui::ClockAutoReason::Startup ? "startup" :
                        request.reason == ecmgui::ClockAutoReason::Hourly ? "hourly" :
                        request.reason == ecmgui::ClockAutoReason::Deviation ? "deviation" : "manual";
                    clock_failure(device.index, action, snap.error, snap.detail, request.range);
                }
                clock_pending_.erase(device.index);
            } else if (snap.error) {
                clock_failure(device.index, "query", snap.error, snap.detail);
            }
        }
        const auto uuid = gpu_details_.get(device.index).uuid;
        if (uuid.empty()) continue;
        const auto found = clock_auto_policies_.find(uuid);
        if (found == clock_auto_policies_.end() || !found->second.enabled) continue;
        auto& policy = found->second;
        if (!snap.queried) {
            if (!snap.busy) {
                clocks_.start(gpu_.nvml_source(), ecmgui::system_clock_query_tool());
                clocks_.query(device.index, uuid);
            }
            continue;
        }
        if (snap.busy) continue;
        if (snap.uuid != uuid || !snap.can_apply || !snap.supported.valid()) {
            if (policy.startup || policy.checked_hour != hour) {
                policy.startup = false;
                policy.checked_hour = hour;
                if (!snap.error) clock_failure(device.index, "auto", 0, {}, policy.range);
            }
            continue;
        }
        ecmgui::GpuSample sample;
        gpu_.latest(device.index, sample);
        const auto reason = policy.evaluate(now, hour, sample, false);
        if (reason == ecmgui::ClockAutoReason::None) continue;
        if (clocks_.apply(device.index, uuid, policy.range))
            clock_pending_[device.index] = {policy.range, true, reason};
        else
            clock_failure(device.index, "auto", 0, {}, policy.range);
    }
}

Station::Reply Station::clock_request(const Value& payload) {
    const auto devices = gpu_.devices();
    const auto action = payload.get("action").text();
    if (action != "list") {
        const int index = parse_int(payload.get("index").text(), 0, 65535);
        if (std::none_of(devices.begin(), devices.end(), [index](const auto& d) { return d.index == index; }))
            return {404};
        clocks_.start(gpu_.nvml_source(), ecmgui::system_clock_query_tool());
        const auto uuid = payload.get("uuid").text();
        if (action == "query") {
            if (!clocks_.query(index, gpu_details_.get(index).uuid))
                throw std::runtime_error("Device busy.");
        } else if (action == "save") {
            const auto previous = clocks_.get(index);
            if (!ecmgui::clock_uuid(uuid) || previous.uuid != uuid ||
                payload.get("revision").text() != std::to_string(previous.completed))
                return {409};
            const ecmgui::ClockRange range{parse_int(payload.get("low").text(), 1, 100000),
                                           parse_int(payload.get("high").text(), 1, 100000)};
            if (!range.valid() || !previous.supported.valid() ||
                range.low < previous.supported.low || range.high > previous.supported.high)
                throw std::runtime_error("Clock range outside supported limits.");
            const bool automatic = parse_bool(payload.get("automatic"), false);
            std::string error;
            if (!save_gpu_clock_range(uuid, range, automatic, error))
                throw std::runtime_error(error);
        } else {
            const auto previous = clocks_.get(index);
            if (payload.get("confirm").text() != "yes") return {409};
            if (!ecmgui::clock_uuid(uuid) || previous.uuid != uuid ||
                payload.get("revision").text() != std::to_string(previous.completed)) {
                if (action == "apply" || action == "reset")
                    clock_failure(index, action == "apply" ? "manual" : "reset", 0, {});
                return {409};
            }
            bool accepted = false;
            if (action == "apply") {
                const ecmgui::ClockRange range{parse_int(payload.get("low").text(), 1, 100000),
                                               parse_int(payload.get("high").text(), 1, 100000)};
                const bool automatic = parse_bool(payload.get("automatic"), false);
                accepted = clocks_.apply(index, uuid, range);
                if (accepted) clock_pending_[index] = {range, automatic, ecmgui::ClockAutoReason::None};
            } else if (action == "reset" && previous.can_reset) {
                accepted = clocks_.reset(index, uuid);
            }
            if (!accepted) {
                if (action == "apply" || action == "reset")
                    clock_failure(index, action == "apply" ? "manual" : "reset", 0, {});
                throw std::runtime_error("Device busy, unsupported range or stale selection.");
            }
        }
    }
    Value out; out.type = 'a';
    for (const auto& device : devices) {
        const auto snap = clocks_.get(device.index);
        const auto details = gpu_details_.get(device.index);
        const auto uuid = !snap.uuid.empty() ? snap.uuid : details.uuid;
        Value row; row.type = 'o';
        row.set("index", number(device.index));
        row.set("name", Value::string(device.name));
        row.set("uuid", Value::string(uuid));
        row.set("queried", flag(snap.queried));
        row.set("busy", flag(snap.busy));
        row.set("revision", number(snap.completed));
        row.set("error", number(snap.error));
        row.set("detail", Value::string(snap.detail));
        row.set("elevated", flag(options_.elevated));
        row.set("hint", Value::string(ecmgui::clock_error_key(snap.error)));
        row.set("action", Value::string(snap.action == ecmgui::ClockAction::Query ? "query" :
                                       snap.action == ecmgui::ClockAction::Reset ? "reset" : "apply"));
        row.set("apply", flag(snap.can_apply));
        row.set("reset", flag(snap.can_reset));
        row.set("smi_range", flag(snap.smi_range));
        row.set("pstate_range", flag(snap.pstate_range));
        row.set("min", number(snap.supported.low));
        row.set("max", number(snap.supported.high));
        row.set("restored", flag(snap.reset_accepted));
        row.set("workflow_ready", flag(ready));
        row.set("profiles_valid", flag(clock_profiles_valid_));
        if (snap.applied_known && snap.applied.valid()) {
            row.set("low", number(snap.applied.low));
            row.set("high", number(snap.applied.high));
        }
        ecmgui::GpuSample sample;
        const bool sampled = gpu_.latest(device.index, sample) && sample.valid;
        if (!uuid.empty()) {
            if (const auto it = saved_clock_profiles_.find(uuid); it != saved_clock_profiles_.end()) {
                row.set("saved_low", number(it->second.low));
                row.set("saved_high", number(it->second.high));
            }
            row.set("saved_auto", flag(saved_clock_automatic_.count(uuid) != 0));
            if (const auto it = clock_auto_policies_.find(uuid); it != clock_auto_policies_.end()) {
                row.set("auto_enabled", flag(it->second.enabled));
                if (it->second.range.valid()) {
                    row.set("auto_low", number(it->second.range.low));
                    row.set("auto_high", number(it->second.range.high));
                    // Observe the controller's continuous sample interval. Polling this
                    // page must never advance the timer or trigger a clock request.
                    const auto& policy = it->second;
                    const auto now = GetTickCount64();
                    if (policy.enabled && policy.outside && sampled && sample.clock_sm_mhz &&
                        policy.previous_sample <= now && now - policy.previous_sample <= 1500) {
                        const auto mhz = static_cast<long long>(sample.clock_sm_mhz);
                        const auto delta = mhz - std::clamp<long long>(mhz, policy.range.low, policy.range.high);
                        if (delta) {
                            row.set("deviation_mhz", number(delta));
                            row.set("deviation_ms", number(policy.previous_sample - policy.outside_since));
                            row.set("deviation_fired", flag(policy.fired));
                        }
                    }
                }
            }
            if (const auto it = clock_last_apply_.find(uuid); it != clock_last_apply_.end()) {
                row.set("last_reason", Value::string(it->second.reason));
                row.set("last_applied_ms", number(it->second.at_ms));
            }
        }
        if (sampled) {
            row.set("live_sm_mhz", number(sample.clock_sm_mhz));
            row.set("live_mem_mhz", number(sample.clock_mem_mhz));
            row.set("live_power_w", real_value(sample.power_w));
            row.set("live_temp_c", number(sample.temp_c));
        }
        out.items.push_back(std::move(row));
    }
    return {200, out.dump()};
}

// ── Worktodo Generator ───────────────────────────────────────────────────────

Station::Reply Station::generator_request(const std::string& method, const std::string& path, const Value& payload) {
    if (method == "GET" && path == "/local/generator/info") {
        Value out; out.type = 'o';
        Value list; list.type = 'a';
        for (const auto& w : controller.workers()) {
            Value row; row.type = 'o';
            row.set("id", number(w.index));
            row.set("name", Value::string(w.name));
            row.set("accepts_stage1", flag(w.accepts_stage1));
            row.set("stage1_target", Value::string(w.stage1_target));
            row.set("stage1_device", number(w.stage1_device));
            row.set("gpu_backend", Value::string(w.gpu_backend));
            row.set("worktodo", Value::string(fs::u8path(w.worktodo).filename().u8string()));
            list.items.push_back(std::move(row));
        }
        out.set("workers", std::move(list));
        return {200, out.dump()};
    }
    if (method != "POST") return {405};
    if (path == "/local/generator/ratio") {
        if (!refresh_workflow()) throw std::runtime_error(status);
        std::set<int> selected;
        for (const auto& v : payload.get("targets").items)
            selected.insert(parse_int(v.text(), 1, workflow_worker_count));
        if (selected.empty()) throw std::runtime_error("Select a target worker first.");
        ecm_config::TomlFile disk;
        if (config.dirty() && !disk.load(config_path, status)) throw std::runtime_error(status);
        if (config.dirty() && disk.workflow_source() != workflow_source_)
            throw std::runtime_error("Workflow changed externally. Reload first.");
        const auto& lines = (config.dirty() ? disk : config).lines();
        uint64_t ratio = 0;
        size_t count = 0;
        for (const auto& w : controller.workers()) {
            if (!w.accepts_stage1 || !selected.count(w.index)) continue;
            const auto value = ecm_config::read_stage2(ecm_config::selected_entries(
                lines, w.index, {"b2_ratio"}, config_path)).b2_ratio;
            if (count++ && value != ratio)
                throw std::runtime_error("Selected workers have different saved b2_ratio values.");
            ratio = value;
        }
        if (!count || count != selected.size()) throw std::runtime_error("Select a valid Stage 1 worker.");
        if (!ratio) throw std::runtime_error("No saved b2_ratio found for the selected worker.");
        Value out; out.type = 'o';
        out.set("ratio", Value::string(std::to_string(ratio)));
        return {200, out.dump()};
    }
    if (path == "/local/generator/preview") {
        gen_preview_ = {};
        gen_batches_.clear();
        gen_token_.clear();
        if (!refresh_workflow()) throw std::runtime_error(status);
        std::set<int> selected;
        for (const auto& v : payload.get("targets").items)
            selected.insert(parse_int(v.text(), 1, workflow_worker_count));
        std::map<int, const ecmgui::WorkerView*> targets;
        for (const auto& w : controller.workers())
            if (selected.count(w.index) && w.accepts_stage1 && !w.worktodo.empty())
                targets.emplace(w.index, &w);
        if (selected.empty() || selected.size() != targets.size())
            throw std::runtime_error("Select a valid Stage 1 target worker.");
        const auto input = payload.get("input").text();
        const auto info = ecmgui::inspect_input(input);
        if (info.family == ecmgui::GenFamily::Empty) throw std::runtime_error("Paste worktodo assignments first.");
        if (info.family == ecmgui::GenFamily::Mixed) throw std::runtime_error("Import ECM, PRP and P-1 in separate batches.");
        std::vector<int> target_ids(selected.begin(), selected.end());
        if (info.family == ecmgui::GenFamily::Prp) {
            gen_preview_ = ecmgui::preview_prp(input, target_ids);
        } else if (info.family == ecmgui::GenFamily::Pm1) {
            ecmgui::Pm1Options pm1;
            pm1.convert = parse_bool(payload.get("pm1_convert"), true);
            pm1.drop_depth = parse_bool(payload.get("pm1_drop_depth"), true);
            pm1.b1 = payload.get("pm1_b1").text();
            pm1.aid = static_cast<ecmgui::AidMode>(parse_int(payload.get("pm1_aid_mode").text(), 0, 2, 0, false));
            pm1.b2.mode = static_cast<ecmgui::B2Mode>(parse_int(payload.get("b2_mode").text(), 0, 3, 0, false));
            pm1.b2.absolute = payload.get("b2_absolute").text();
            pm1.b2.ratio = payload.get("b2_ratio").text();
            gen_preview_ = ecmgui::preview_pm1(input, target_ids, pm1);
        } else {
            ecmgui::GenOptions opt;
            opt.valid = true;
            opt.targets = target_ids;
            opt.convert_to_pm1 = parse_bool(payload.get("ecm_to_pm1"), false);
            opt.curve_type = payload.get("curve_type").text("e");
            if (!opt.convert_to_pm1 &&
                opt.curve_type != "e" && opt.curve_type != "m0" && opt.curve_type != "m2" && opt.curve_type != "m3")
                throw std::runtime_error("Unsupported curve type.");
            opt.use_recommended = parse_bool(payload.get("use_recommended"), true);
            opt.blocks_per_sm = parse_int(payload.get("blocks_per_sm").text(), 1, 1024, 2, false);
            opt.curves_fixed = parse_i64(payload.get("curves_fixed").text(), -1);
            if (opt.use_recommended) opt.curves_fixed = -1;
            opt.set_b1 = payload.get("b1").text();
            opt.b2.mode = static_cast<ecmgui::B2Mode>(parse_int(payload.get("b2_mode").text(), 0, 3, 0, false));
            opt.b2.absolute = payload.get("b2_absolute").text();
            opt.b2.ratio = payload.get("b2_ratio").text();
            opt.save_pattern = payload.get("save_pattern").text("{curve}_{target}_{b1}.save");
            opt.aid = static_cast<ecmgui::AidMode>(parse_int(payload.get("aid_mode").text(), 0, 2, 0, false));
            opt.dedup = parse_bool(payload.get("dedup"), true);
            opt.sort_by = payload.get("sort_by").text("n");
            opt.sort_desc = parse_bool(payload.get("sort_desc"), false);
            opt.sort_factors = parse_bool(payload.get("sort_factors"), false);
            opt.skip_curves = parse_i64(payload.get("skip_curves").text(), 0);
            opt.min_n = parse_i64(payload.get("min_n").text(), -1);
            opt.max_n = parse_i64(payload.get("max_n").text(), -1);
            opt.min_curves = parse_i64(payload.get("min_curves").text(), -1);
            opt.max_curves = parse_i64(payload.get("max_curves").text(), -1);

            std::map<int, ecmgui::GpuProfile> profiles;
            std::map<std::pair<std::string, int>, int> devices;
            if (!opt.convert_to_pm1) {
                for (const auto& [index, worker] : targets) {
                    if (worker->stage1_target == "cpu" &&
                        (opt.use_recommended || opt.curve_type == "m2" || opt.curve_type == "m3")) {
                        throw std::runtime_error("CPU workers support Edwards and Montgomery m0 without GPU recommendations.");
                    }
                    if (!opt.use_recommended) continue;
                    const auto device = worker->stage1_device;
                    const auto entry = devices.emplace(std::make_pair(worker->gpu_backend, device), index);
                    if (!entry.second) {
                        profiles.emplace(index, profiles.at(entry.first->second));
                        continue;
                    }
                    std::string cmd = '"' + controller.resolve_stage1_exe() + "\" --config \"" + config_path +
                                      "\" --worker " + std::to_string(index) + " --gpu-info -d " + std::to_string(device) +
                                      " --curve " + (opt.curve_type == "e" ? "ed" : "mont");
                    if (opt.curve_type != "e") cmd += " --gpu-param " + opt.curve_type.substr(1);
                    std::string output, error;
                    int code = -1;
                    if (!ecmgui::run_capture(cmd, output, code, 20000) || code ||
                        !ecmgui::parse_gpu_info(output, profiles[index], error)) {
                        throw std::runtime_error("GPU profile unavailable: " + worker_label(*worker) + " " + error);
                    }
                }
            }
            gen_preview_ = ecmgui::generate(input, {}, opt, profiles);
        }
        if (!gen_preview_.ok) throw std::runtime_error(gen_preview_.error);
        if (gen_preview_.copy_only.empty()) {
            std::map<std::string, size_t, decltype(&ecm_io::file_identity_less)> files(&ecm_io::file_identity_less);
            for (const auto& segment : gen_preview_.segments) {
                const auto& queue_path = targets.at(segment.worker)->worktodo;
                const auto native = fs::u8path(queue_path);
                if (ecm_io::same_file_resource(native, fs::u8path(config_path)))
                    throw std::runtime_error("The queue cannot be the workflow TOML.");
                const auto entry = files.emplace(ecm_io::file_identity(native), gen_batches_.size());
                if (entry.second) {
                    ecmgui::QueueBatch batch{queue_path};
                    if (!ecmgui::stamp_file(queue_path, batch.stamp) && batch.stamp.exists)
                        throw std::runtime_error("Cannot read target queue " + queue_path);
                    gen_batches_.push_back(std::move(batch));
                }
                gen_batches_.at(entry.first->second).text += ecmgui::section_text(segment);
            }
        }
        gen_token_ = ecmgui::WorkerWeb::generate_token();
        Value out; out.type = 'o';
        out.set("token", Value::string(gen_token_));
        out.set("family", Value::string(info.family == ecmgui::GenFamily::Pm1 ? "pm1" : info.family == ecmgui::GenFamily::Prp ? "prp" : "ecm"));
        out.set("pfactor", flag(info.pfactor));
        out.set("text", Value::string(gen_preview_.text));
        out.set("read", number(gen_preview_.read));
        out.set("output_count", number(gen_preview_.output_count()));
        out.set("duplicates", number(gen_preview_.duplicates));
        out.set("filtered", number(gen_preview_.filtered));
        out.set("converted", number(gen_preview_.converted));
        out.set("copy_only", Value::string(gen_preview_.copy_only));
        out.set("b2_overrides", number(gen_preview_.b2_overrides));
        out.set("b2_min", Value::string(std::to_string(gen_preview_.b2_min)));
        out.set("b2_max", Value::string(std::to_string(gen_preview_.b2_max)));
        Value warnings; warnings.type = 'a';
        for (const auto& w : gen_preview_.warnings) warnings.items.push_back(Value::string(w));
        out.set("warnings", std::move(warnings));
        Value errors; errors.type = 'a';
        for (const auto& e : gen_preview_.parse_errors) errors.items.push_back(Value::string(e));
        out.set("parse_errors", std::move(errors));
        Value segments; segments.type = 'a';
        for (const auto& s : gen_preview_.segments) {
            Value seg; seg.type = 'o';
            seg.set("worker", number(s.worker));
            seg.set("count", number(s.lines.size()));
            segments.items.push_back(std::move(seg));
        }
        out.set("segments", std::move(segments));
        return {200, out.dump()};
    }
    if (path == "/local/generator/apply") {
        if (gen_token_.empty() || payload.get("token").text() != gen_token_)
            throw std::runtime_error("Preview expired; generate again.");
        if (!refresh_workflow()) { gen_token_.clear(); throw std::runtime_error(status); }
        if (!gen_preview_.copy_only.empty() || gen_batches_.empty())
            throw std::runtime_error("This batch can only be copied.");
        gen_token_.clear();
        std::string err;
        size_t appended = 0;
        if (!ecmgui::apply_batches(gen_batches_, err, &appended))
            throw std::runtime_error(err);
        Value out; out.type = 'o';
        out.set("count", number(gen_preview_.output_count()));
        out.set("appended", number(appended));
        return {200, out.dump()};
    }
    return {404};
}

// ── ECM Probability & t-level & Any-Factor ───────────────────────────────────

Station::Reply Station::probability_request(const std::string& method, const std::string& path, const Value& payload) {
    namespace P = ecmgui::probability_ui;
    if (method == "GET" && path == "/local/probability/tasks") {
        bool incomplete = false;
        const auto tasks = ready ? P::read_probability_tasks(controller.workers(), incomplete)
                                 : std::vector<P::ProbabilityTask>{};
        Value out; out.type = 'o';
        out.set("incomplete", flag(incomplete));
        Value list; list.type = 'a';
        for (const auto& task : tasks) {
            Value row; row.type = 'o';
            row.set("worker", number(task.worker));
            row.set("line", number(task.line));
            row.set("exponent", number(task.exponent));
            row.set("curves", number(task.curves));
            row.set("b1", real_value(task.b1));
            row.set("b2", real_value(task.b2));
            row.set("profile", number(task.profile));
            row.set("factors", Value::string(task.factors));
            list.items.push_back(std::move(row));
        }
        out.set("tasks", std::move(list));
        return {200, out.dump()};
    }
    if (method == "GET" && path == "/local/probability/pm1-tasks") {
        bool incomplete = false;
        const auto tasks = ready ? P::read_pm1_tasks(controller.workers(), incomplete)
                                 : std::vector<P::Pm1Task>{};
        Value out; out.type = 'o';
        out.set("incomplete", flag(incomplete));
        Value list; list.type = 'a';
        for (const auto& task : tasks) {
            Value row; row.type = 'o';
            row.set("worker", number(task.worker));
            row.set("line", number(task.line));
            row.set("pfactor", flag(task.pfactor));
            row.set("k", number(task.k));
            row.set("base", number(task.base));
            row.set("c", number(task.c));
            row.set("exponent", number(task.exponent));
            row.set("b1", real_value(task.b1));
            row.set("b2", real_value(task.b2));
            row.set("tf_bits", real_value(task.tf_bits));
            row.set("factors", Value::string(task.factors));
            list.items.push_back(std::move(row));
        }
        out.set("tasks", std::move(list));
        return {200, out.dump()};
    }
    if (method == "POST" && path == "/local/probability/pm1") {
        P::Pm1Request req;
        req.exponent = payload.get("exponent").text();
        req.factors = payload.get("factors").text();
        req.k = parse_i64(payload.get("k").text(), 1);
        req.base = parse_int(payload.get("base").text(), 2, 1000, 2, false);
        req.c = parse_i64(payload.get("c").text(), -1);
        req.b1 = parse_double(payload.get("b1"), req.b1);
        req.b2 = parse_double(payload.get("b2"), req.b2);
        req.b2_ratio = parse_double(payload.get("b2_ratio"), req.b2_ratio);
        req.stage2 = parse_bool(payload.get("stage2"), req.stage2);
        req.ratio_mode = parse_bool(payload.get("ratio_mode"), req.ratio_mode);
        req.use_tf = parse_bool(payload.get("use_tf"), req.use_tf);
        req.tf_bits = parse_double(payload.get("tf_bits"), req.tf_bits);
        req.use_ecm_t_level = parse_bool(payload.get("use_ecm_t_level"), req.use_ecm_t_level);
        req.ecm_t_level_bits = parse_double(payload.get("ecm_t_level_bits"), req.ecm_t_level_bits);
        req.solve = static_cast<P::Pm1Solve>(parse_int(payload.get("solve").text(), 0, 2, 0, false));
        req.target_probability = parse_double(payload.get("target_probability"), req.target_probability);

        const auto r = P::calculate_pm1(req);
        Value out; out.type = 'o';
        out.set("error", Value::string(r.error));
        out.set("resolved_b1", real_value(r.resolved_b1));
        out.set("resolved_b2", real_value(r.resolved_b2));
        out.set("take_away_bits", real_value(r.take_away_bits));
        out.set("lower_bits", real_value(r.lower_bits));
        out.set("effective_lower_bits", real_value(r.effective_lower_bits));
        out.set("upper_bits", real_value(r.upper_bits));
        out.set("expected_count_s1", real_value(r.expected_count_s1));
        out.set("expected_count", real_value(r.expected_count));
        out.set("prob_stage1", real_value(r.prob_stage1));
        out.set("prob_combined", real_value(r.prob_combined));
        out.set("prob_stage2_gain", real_value(r.prob_stage2_gain));
        out.set("prob_stage2_conditional", real_value(r.prob_stage2_conditional));
        out.set("exact_one", real_value(r.exact_one));
        out.set("two_or_more", real_value(r.two_or_more));
        out.set("solved_value", real_value(r.solved_value));
        out.set("residual", real_value(r.residual));
        out.set("lower_bound_sufficient", flag(r.lower_bound_sufficient));
        out.set("cofactor_capped", flag(r.cofactor_capped));
        out.set("lower_clamped_by_p", flag(r.lower_clamped_by_p));
        Value by_size; by_size.type = 'a';
        for (const auto& pt : r.by_size) {
            Value row; row.type = 'a';
            row.items.push_back(real_value(pt.bits));
            row.items.push_back(real_value(pt.stage1));
            row.items.push_back(real_value(pt.combined));
            row.items.push_back(real_value(pt.weighted_combined));
            by_size.items.push_back(std::move(row));
        }
        out.set("by_size", std::move(by_size));
        Value sweep; sweep.type = 'a';
        for (const auto& pt : r.sweep) {
            Value row; row.type = 'a';
            row.items.push_back(real_value(pt.x));
            row.items.push_back(real_value(pt.stage1));
            row.items.push_back(real_value(pt.combined));
            sweep.items.push_back(std::move(row));
        }
        out.set("sweep", std::move(sweep));
        if (r.error.empty()) out.set("csv", Value::string(r.csv));
        return {200, out.dump()};
    }
    if (method != "POST" || path != "/local/probability/calculate") return {404};

    P::ProbabilityPlan plan;
    plan.mode = static_cast<P::ProbabilityPlan::Mode>(parse_int(payload.get("mode").text(), 0, 2, 0, false));
    plan.history = static_cast<P::ProbabilityPlan::History>(parse_int(payload.get("history_mode").text(), 0, 2, 0, false));
    plan.trial = static_cast<P::ProbabilityPlan::Trial>(parse_int(payload.get("trial_mode").text(), 0, 2, 0, false));
    plan.goal = static_cast<P::ProbabilityPlan::Goal>(parse_int(payload.get("goal").text(), 0, 1, 0, false));
    plan.exponent = payload.get("exponent").text();
    plan.factors = payload.get("factors").text();
    plan.tf_depth = parse_double(payload.get("tf_depth"), P::ProbabilityPlan::default_tf_depth);
    plan.tf_target = parse_double(payload.get("tf_target"), 0);
    plan.tf_increase = parse_double(payload.get("tf_increase"), 0);
    plan.level_increase = parse_double(payload.get("level_increase"), 5);
    plan.solve = static_cast<P::TLevelSolve>(parse_int(payload.get("level_solve").text(), 1, 4, 1, false));

    P::Request factor;
    factor.parameters = parse_prob_params(payload.get("batch"));
    const int profile = parse_int(payload.get("profile").text(), 0, ecmgui::custom_curve_profile, 0, false);
    const bool empirical = parse_bool(payload.get("empirical"), false);
    if (profile < ecmgui::custom_curve_profile)
        factor.parameters.effective_divisor = ecmgui::curve_divisor(profile, empirical);
    factor.solve = static_cast<P::Solve>(parse_int(payload.get("factor_solve").text(), 0, 5, 0, false));
    factor.target = parse_double(payload.get("factor_target"), 0.95);
    factor.cumulative_target = parse_bool(payload.get("cumulative_target"), true);
    factor.decimal_digits = parse_bool(payload.get("decimal_digits"), false);
    factor.auto_curves_range = parse_bool(payload.get("auto_curves_range"), true);
    factor.size_min = parse_double(payload.get("size_min"), 60);
    factor.size_max = parse_double(payload.get("size_max"), 200);
    factor.curves_max = parse_double(payload.get("curves_max"), 1920);

    P::TLevelRequest level;
    level.starting_level = parse_double(payload.get("starting_level"), 0);
    level.target = parse_double(payload.get("level_target"), 140);
    const auto& hist = payload.get("history_batches");
    if (hist.type == 'a') {
        for (size_t i = 0; i < std::min(hist.items.size(), P::max_t_level_batches); ++i)
            level.history.push_back(parse_prob_params(hist.items[i]));
    }

    P::ProbabilityOutput calc;
    P::calculate_snapshot(plan, std::move(factor), std::move(level), calc);

    Value out; out.type = 'o';
    out.set("error", Value::string(calc.error));
    if (calc.planned_tf) out.set("planned_tf", real_value(*calc.planned_tf));
    if (calc.specified_total) out.set("specified_total", real_value(*calc.specified_total));

    {
        const auto& est = calc.any_factor;
        Value a; a.type = 'o';
        a.set("status", Value::string(est.status == P::AnyFactorEstimate::Status::Available ? "available"
                                    : est.status == P::AnyFactorEstimate::Status::Zero ? "zero" : "unavailable"));
        a.set("method", Value::string(est.method == P::AnyFactorEstimate::Method::TrialRange ? "tf"
                                    : est.method == P::AnyFactorEstimate::Method::EcmIntegral ? "ecm" : "none"));
        a.set("reason", Value::string(est.reason ? est.reason : ""));
        a.set("lower_bits", real_value(est.lower_bits));
        a.set("effective_lower_bits", real_value(est.effective_lower_bits));
        a.set("upper_bits", real_value(est.upper_bits));
        a.set("reference_bits", real_value(est.reference_bits));
        a.set("marker_bits", real_value(est.marker_bits));
        a.set("expected_count", real_value(est.expected_count));
        a.set("at_least_one", real_value(est.at_least_one));
        a.set("exact_one", real_value(est.exact_one));
        a.set("two_or_more", real_value(est.two_or_more));
        a.set("cofactor_capped", flag(est.cofactor_capped));
        a.set("lower_clamped_by_p", flag(est.lower_clamped_by_p));
        a.set("tf_unknown_used_ecm", flag(est.tf_unknown_used_ecm));
        a.set("composite_note", flag(est.composite_note));
        a.set("already_sufficient", flag(est.already_sufficient));
        a.set("has_marker", flag(est.has_marker));
        Value curve; curve.type = 'a';
        for (const auto& pt : est.curve) {
            Value row; row.type = 'a';
            row.items.push_back(real_value(pt.bits));
            row.items.push_back(real_value(pt.probability));
            row.items.push_back(real_value(pt.approximation));
            curve.items.push_back(std::move(row));
        }
        a.set("curve", std::move(curve));
        out.set("any_factor", std::move(a));
    }

    {
        const auto& r = calc.t_level_result;
        Value t; t.type = 'o';
        t.set("ready", flag(calc.t_level_ready));
        t.set("error", Value::string(r.error));
        if (r.previous_level) t.set("previous_level", real_value(*r.previous_level));
        if (r.batch_level) t.set("batch_level", real_value(*r.batch_level));
        if (r.total_level) t.set("total_level", real_value(*r.total_level));
        t.set("target_level", real_value(r.target_level));
        t.set("already_sufficient", flag(r.already_sufficient));
        t.set("estimated", flag(r.request.starting_level > 0));
        t.set("batch", serialize_prob_params(r.batch));
        Value pts; pts.type = 'a';
        for (const auto& pt : r.points) {
            Value row; row.type = 'a';
            row.items.push_back(real_value(pt.bits));
            row.items.push_back(real_value(pt.previous_miss));
            row.items.push_back(real_value(pt.total_miss));
            pts.items.push_back(std::move(row));
        }
        t.set("points", std::move(pts));
        if (calc.t_level_ready && r.error.empty()) t.set("csv", Value::string(P::t_level_csv(r)));
        out.set("t_level", std::move(t));
    }

    {
        const auto& r = calc.probability_result;
        Value f; f.type = 'o';
        f.set("ready", flag(calc.probability_ready));
        f.set("error", Value::string(r.error));
        f.set("parameters", serialize_prob_params(r.parameters));
        Value pr; pr.type = 'o';
        pr.set("stage1", real_value(r.probability.stage1));
        pr.set("combined", real_value(r.probability.combined));
        pr.set("conditional", real_value(r.probability.conditional));
        pr.set("selected", real_value(r.probability.selected));
        pr.set("cumulative_selected", real_value(P::cumulative(r.probability.selected, r.parameters.curves)));
        f.set("probability", std::move(pr));
        f.set("solved_value", real_value(r.solved_value));
        f.set("residual", real_value(r.residual));
        f.set("lower_bound_sufficient", flag(r.lower_bound_sufficient));
        auto encode_points = [](const std::vector<P::Point>& vec) {
            Value arr; arr.type = 'a';
            for (const auto& pt : vec) {
                Value row; row.type = 'a';
                row.items.push_back(real_value(pt.x));
                row.items.push_back(real_value(pt.stage1));
                row.items.push_back(real_value(pt.combined));
                row.items.push_back(real_value(pt.conditional));
                arr.items.push_back(std::move(row));
            }
            return arr;
        };
        f.set("sizes", encode_points(r.sizes));
        f.set("size_totals", encode_points(r.size_totals));
        f.set("curve_counts", encode_points(r.curve_counts));
        if (calc.probability_ready && r.error.empty()) f.set("csv", Value::string(P::curve_csv(r)));
        out.set("factor", std::move(f));
    }
    return {200, out.dump()};
}

// ── Group Order / Smoothness Analysis ────────────────────────────────────────

void Station::tick_group_order() {
    if (group_order_job_.poll()) {
        ++group_order_completions_;
        const bool ok = ecmgui::order_succeeded(group_order_job_.result, group_order_job_.error);
        if (!ok && !group_order_job_.error.empty()) post_notice("Group order: " + group_order_job_.error);
        next_snapshot_ = 0;
    }
}

Value Station::group_order_state(bool remote) const {
    Value out; out.type = 'o';
    out.set("busy", flag(group_order_job_.busy()));
    out.set("completions", number(group_order_completions_));
    const std::string gp = group_order_gp_.empty() ? ecmgui::find_order_gp() : group_order_gp_;
    out.set("gp", Value::string(remote ? (gp.empty() ? "" : fs::u8path(gp).filename().u8string()) : gp));
    out.set("workflow_ready", flag(ready));
    out.set("error", Value::string(group_order_job_.error));
    out.set("input_digits", real_value(group_order_job_.input_digits));
    out.set("input_bits", real_value(group_order_job_.input_bits));
    Value snap; snap.type = 'o';
    snap.set("factor", Value::string(group_order_job_.snapshot.factor));
    snap.set("sigma", Value::string(group_order_job_.snapshot.sigma));
    snap.set("profile", number(group_order_job_.snapshot.profile));
    snap.set("backend", number(group_order_job_.snapshot.backend));
    snap.set("gp", Value::string(remote ? "" : group_order_job_.snapshot.gp));
    out.set("snapshot", std::move(snap));

    const std::string base = ready ? fs::u8path(config_path).parent_path().u8string() : ecmgui::exe_dir();
    std::vector<std::string> configured;
    for (const auto& f : results.files()) configured.push_back(f.path);
    const auto discovered = ecmgui::discover_order_files(base, configured);
    Value files; files.type = 'a';
    for (const auto& p : discovered)
        files.items.push_back(Value::string(remote ? fs::u8path(p).filename().u8string() : p));
    out.set("files", std::move(files));

    const auto& r = group_order_job_.result;
    out.set("has_result", flag(r.type == 'o' && r.has("status")));
    if (r.type == 'o' && r.has("status")) {
        out.set("succeeded", flag(ecmgui::order_succeeded(r, group_order_job_.error)));
        out.set("native_limited", flag(ecmgui::order_native_limited(r)));
        out.set("composite", flag(r.has("components")));
        out.set("result", r);
        if (r.has("components")) {
            out.set("input_factorization", Value::string(ecmgui::order_input_factorization(r)));
            Value comp_fmt; comp_fmt.type = 'a';
            for (const auto& comp : r.get("components").items) {
                Value item; item.type = 'o';
                item.set("prime", Value::string(comp.get("prime").text()));
                item.set("exponent", Value::string(comp.get("exponent").text("1")));
                item.set("status", Value::string(comp.get("status").text()));
                item.set("group_computed", flag(comp.get("group_computed").scalar == "true"));
                item.set("point_ok", flag(comp.get("status").text() == "complete" && comp.get("point_minimality").scalar == "true"));
                item.set("group_order", Value::string(comp.get("group_order").text()));
                item.set("point_order", Value::string(comp.get("point_order").text()));
                item.set("group_factorization", Value::string(ecmgui::order_factorization(comp, false)));
                item.set("point_factorization", Value::string(ecmgui::order_factorization(comp, true)));
                item.set("reason", Value::string(comp.get("reason").text()));
                if (comp.has("curve")) item.set("curve", comp.get("curve"));
                comp_fmt.items.push_back(std::move(item));
            }
            out.set("formatted_components", std::move(comp_fmt));
        } else {
            out.set("group_factorization", Value::string(ecmgui::order_factorization(r, false)));
            out.set("point_factorization", Value::string(ecmgui::order_factorization(r, true)));
        }
    }
    return out;
}

Station::Reply Station::group_order_request(HWND owner, const std::string& method, const std::string& path, const Value& payload, bool remote) {
    if (method == "GET" && path == "/local/group-order/state")
        return {200, group_order_state(remote).dump()};
    if (method != "POST") return {405};
    if (path == "/local/group-order/construct") {
        const std::string raw_modulus(trim_number(payload.get("factor").text()));
        const std::string sigma_text(trim_number(payload.get("sigma").text()));
        const int profile = parse_int(payload.get("profile").text(), 0, 7, 1, false);
        if (profile != 0 && profile != 1 && profile != 3 && profile != 4 && profile != 5)
            throw std::runtime_error("Unsupported curve construction profile.");
        if (sigma_text.empty() || sigma_text.find_first_not_of("0123456789") != std::string::npos)
            throw std::runtime_error("sigma must be a positive integer.");
        uint64_t sigma = 0;
        const auto parsed = std::from_chars(sigma_text.data(), sigma_text.data() + sigma_text.size(), sigma);
        if (parsed.ec != std::errc{} || parsed.ptr != sigma_text.data() + sigma_text.size() || sigma == 0)
            throw std::runtime_error("sigma must be in 1 .. 2^64-1.");
        if (profile == 0 && sigma < 6)
            throw std::runtime_error("Suyama (param 0) sigma must be >= 6.");
        const auto family = profile == 1 ? ecm_group_order::Family::Edwards : ecm_group_order::Family::Montgomery;
        const int param = profile == 1 ? -1 : profile == 3 ? 1 : profile == 5 ? 2 : profile == 4 ? 3 : 0;

        constexpr size_t max_construct_bits = 65536;
        std::string modulus_expr;
        size_t modulus_bits = 0;
        ecm_group_order::CurveDetails details;
        if (raw_modulus.empty()) {
            details = ecm_group_order::construct_rational_curve_details(family, param, sigma);
        } else {
            // Strip internal spaces for expressions like "2^127 - 1" or "3 * 2^100 + 1".
            std::string expr;
            for (char ch : raw_modulus)
                if (!std::isspace(static_cast<unsigned char>(ch))) expr += ch;
            ecm_group_order::Integer n;
            auto parse_u64 = [](std::string_view sv, const char* label) -> uint64_t {
                if (sv.empty() || sv.find_first_not_of("0123456789") != std::string_view::npos)
                    throw std::runtime_error(std::string("Invalid ") + label + ".");
                uint64_t val = 0;
                const auto r = std::from_chars(sv.data(), sv.data() + sv.size(), val);
                if (r.ec != std::errc{} || r.ptr != sv.data() + sv.size())
                    throw std::runtime_error(std::string("Invalid ") + label + ".");
                return val;
            };
            if ((expr[0] == 'M' || expr[0] == 'm') && expr.size() > 1) {
                const uint64_t exp = parse_u64(std::string_view(expr).substr(1), "Mersenne exponent");
                if (exp < 3 || exp > max_construct_bits)
                    throw std::runtime_error("Mersenne exponent for direct curve construction must be in 3 .. 65536.");
                mpz_set_ui(n.v, 0);
                mpz_setbit(n.v, static_cast<mp_bitcnt_t>(exp));
                mpz_sub_ui(n.v, n.v, 1);
                modulus_expr = "2^" + std::to_string(exp) + " - 1";
            } else if (expr.find('^') != std::string::npos) {
                const auto caret = expr.find('^');
                const auto star = expr.find('*');
                uint64_t k = 1, b = 0, exp = 0;
                if (star != std::string::npos) {
                    if (star >= caret) throw std::runtime_error("Invalid k*b^n+c expression.");
                    k = parse_u64(std::string_view(expr).substr(0, star), "multiplier k");
                    b = parse_u64(std::string_view(expr).substr(star + 1, caret - star - 1), "base b");
                } else {
                    b = parse_u64(std::string_view(expr).substr(0, caret), "base b");
                }
                if (k == 0 || b < 2) throw std::runtime_error("Expression requires k >= 1 and b >= 2.");
                const auto sign_pos = expr.find_first_of("+-", caret + 1);
                const auto exp_sv = sign_pos == std::string::npos
                    ? std::string_view(expr).substr(caret + 1)
                    : std::string_view(expr).substr(caret + 1, sign_pos - caret - 1);
                exp = parse_u64(exp_sv, "exponent n");
                const double est_bits = std::log2(static_cast<double>(k)) +
                                        static_cast<double>(exp) * std::log2(static_cast<double>(b));
                if (!std::isfinite(est_bits) || est_bits > static_cast<double>(max_construct_bits) + 1.0)
                    throw std::runtime_error("Target modulus exceeds 65536 bits for direct curve construction.");
                mpz_ui_pow_ui(n.v, static_cast<unsigned long>(b), static_cast<unsigned long>(exp));
                if (k > 1) {
                    ecm_group_order::Integer kv(k);
                    mpz_mul(n.v, n.v, kv.v);
                }
                if (sign_pos != std::string::npos) {
                    const bool neg = expr[sign_pos] == '-';
                    const uint64_t c_mag = parse_u64(std::string_view(expr).substr(sign_pos + 1), "offset c");
                    ecm_group_order::Integer cv(c_mag);
                    if (neg) mpz_sub(n.v, n.v, cv.v);
                    else mpz_add(n.v, n.v, cv.v);
                }
                modulus_expr = raw_modulus;
            } else {
                if (expr.size() > 20000 || expr.find_first_not_of("0123456789") != std::string::npos)
                    throw std::runtime_error("Modulus must be a decimal integer (<= 65536 bits), M<p>, or k*b^n±c.");
                n = ecm_group_order::Integer(expr);
            }
            if (mpz_cmp_ui(n.v, 3) <= 0)
                throw std::runtime_error("Target modulus must be > 3.");
            modulus_bits = mpz_sizeinbase(n.v, 2);
            if (modulus_bits > max_construct_bits)
                throw std::runtime_error("Target modulus exceeds 65536 bits for direct curve construction.");
            ecm_group_order::CurveRequest req;
            req.prime = std::move(n);
            req.family = family;
            req.parameter = param;
            req.sigma = sigma;
            details = ecm_group_order::construct_modular_curve_details(req, true);
        }

        Value curve; curve.type = 'o';
        curve.set("valid", flag(details.valid));
        curve.set("rational", flag(details.rational));
        curve.set("composite", flag(details.composite));
        curve.set("family", Value::string(details.family == ecm_group_order::Family::Edwards ? "edwards" : "montgomery"));
        curve.set("parameter", number(details.parameter));
        curve.set("sigma", Value::string(std::to_string(details.sigma)));
        if (!details.prime.empty()) curve.set("prime", Value::string(details.prime));
        if (!modulus_expr.empty()) curve.set("modulus_expr", Value::string(modulus_expr));
        if (modulus_bits > 0) curve.set("modulus_bits", number(modulus_bits));
        if (!details.discovered_factor.empty()) curve.set("discovered_factor", Value::string(details.discovered_factor));
        if (!details.note.empty()) curve.set("note", Value::string(details.note));
        Value nat; nat.type = 'o';
        if (!details.native_d.empty()) nat.set("d", Value::string(details.native_d));
        if (!details.native_A.empty()) nat.set("A", Value::string(details.native_A));
        if (!details.native_B.empty()) nat.set("B", Value::string(details.native_B));
        if (!details.native_a24.empty()) nat.set("a24", Value::string(details.native_a24));
        Value np; np.type = 'o';
        np.set("x", Value::string(details.native_x));
        np.set("y", Value::string(details.native_y));
        np.set("infinity", flag(details.native_infinity));
        nat.set("point", std::move(np));
        curve.set("native", std::move(nat));
        Value w; w.type = 'o';
        w.set("a", Value::string(details.w_a));
        w.set("b", Value::string(details.w_b));
        Value wp; wp.type = 'o';
        wp.set("x", Value::string(details.w_x));
        wp.set("y", Value::string(details.w_y));
        wp.set("infinity", flag(details.w_infinity));
        w.set("point", std::move(wp));
        curve.set("weierstrass", std::move(w));

        Value out; out.type = 'o';
        out.set("ok", flag(true));
        out.set("profile", number(profile));
        out.set("curve", std::move(curve));
        return {200, out.dump()};
    }
    if (path == "/local/group-order/start") {
        ecmgui::OrderInput req;
        req.factor = std::string(trim_number(payload.get("factor").text()));
        req.sigma = std::string(trim_number(payload.get("sigma").text()));
        req.gp = remote ? group_order_gp_ : payload.get("gp").text();
        req.profile = parse_int(payload.get("profile").text(), 0, 7, 0, false);
        req.backend = parse_int(payload.get("backend").text(), 0, 3, 0, false);
        if (!remote) group_order_gp_ = req.gp;
        const std::string base = ready ? fs::u8path(config_path).parent_path().u8string() : ecmgui::exe_dir();
        if (!req.gp.empty() && fs::u8path(req.gp).is_relative()) {
            const auto candidate = fs::u8path(base) / fs::u8path(req.gp);
            if (req.gp.find_first_of("/\\") != std::string::npos || fs::exists(candidate))
                req.gp = candidate.lexically_normal().u8string();
        }
        const bool started = group_order_job_.start(req, ecmgui::order_executable());
        if (started && !remote && !group_order_job_.snapshot.gp.empty()) group_order_gp_ = group_order_job_.snapshot.gp;
        if (!started && !group_order_job_.error.empty()) throw std::runtime_error(group_order_job_.error);
        if (!group_order_job_.busy()) ++group_order_completions_;
        return {200, group_order_state(remote).dump()};
    }
    if (path == "/local/group-order/cancel") {
        group_order_job_.cancel();
        return {200, group_order_state(remote).dump()};
    }
    if (path == "/local/group-order/save-gp") {
        if (remote) return {403, Value::string("Desktop only.").dump()};
        if (!ready) throw std::runtime_error("Open a workflow TOML first.");
        if (!refresh_workflow()) throw std::runtime_error(status);
        ecm_config::TomlFile disk;
        std::string error;
        if (!disk.load(config_path, error)) throw std::runtime_error(error);
        group_order_gp_ = payload.get("gp").text();
        disk.set("gui", "group_order_gp", group_order_gp_);
        if (!disk.save(error, &workflow_source_)) throw std::runtime_error(error);
        adopt_workflow(std::move(disk));
        return {200, group_order_state(remote).dump()};
    }
    if (path == "/local/group-order/pick") {
        if (remote) return {403, Value::string("Desktop only.").dump()};
        const bool exe = payload.get("kind").text() == "gp";
        const auto picked = pick_tool_file(*this, owner, exe);
        return {200, Value::string(picked).dump()};
    }
    if (path == "/local/group-order/records") {
        std::string file = payload.get("file").text();
        if (file.empty()) throw std::runtime_error("Select a result file.");
        if (remote) {
            const std::string base = ready ? fs::u8path(config_path).parent_path().u8string() : ecmgui::exe_dir();
            std::vector<std::string> configured;
            for (const auto& f : results.files()) configured.push_back(f.path);
            const auto discovered = ecmgui::discover_order_files(base, configured);
            const auto it = std::find_if(discovered.begin(), discovered.end(), [&](const std::string& p) {
                return fs::u8path(p).filename().u8string() == file;
            });
            if (it == discovered.end()) throw std::runtime_error("Result file not found in workflow.");
            file = *it;
        }
        std::string err;
        const auto records = ecmgui::read_order_records(file, err);
        Value out; out.type = 'o';
        out.set("error", Value::string(err));
        Value list; list.type = 'a';
        for (const auto& rec : records) {
            Value row; row.type = 'o';
            row.set("factor", Value::string(rec.input.factor));
            row.set("sigma", Value::string(rec.input.sigma));
            row.set("profile", number(rec.input.profile));
            row.set("label", Value::string(rec.label));
            row.set("line", number(rec.line));
            list.items.push_back(std::move(row));
        }
        out.set("records", std::move(list));
        return {200, out.dump()};
    }
    if (path == "/local/group-order/from-archive") {
        if (!ready) return {409};
        const bool imports = !remote && payload.get("source").text() == "imports";
        const auto& store = imports ? imported_ : results;
        if (store.rows().empty()) throw std::runtime_error("Result record no longer available.");
        const size_t row_id = parse_int(payload.get("id").text(), 0,
            static_cast<int>(std::min<size_t>(INT_MAX, store.rows().size() - 1)));
        const auto raw = store.copy_text({row_id});
        size_t skipped = 0;
        const auto records = ecmgui::read_order_result(raw, "", store.rows()[row_id].line, skipped);
        if (records.empty()) throw std::runtime_error("Selected result does not contain a supported ECM factor with sigma.");
        Value list; list.type = 'a';
        for (const auto& rec : records) {
            Value row; row.type = 'o';
            row.set("factor", Value::string(rec.input.factor));
            row.set("sigma", Value::string(rec.input.sigma));
            row.set("profile", number(rec.input.profile));
            row.set("label", Value::string(rec.label));
            list.items.push_back(std::move(row));
        }
        return {200, list.dump()};
    }
    return {404};
}

// ── PrimeNet Full Management ─────────────────────────────────────────────────

namespace {
// The log is a local text file, possibly replaced or edited by another program.
// Only pass the known event header to the UI. Never forward a raw message,
// server response, assignment ID, account name or debug URL to a browser.
bool prime_log_header(std::string_view text, bool live) {
    constexpr std::string_view stamp = "[0000-00-00T00:00:00Z] ";
    if (text.size() < stamp.size() || text.size() > 192) return false;
    for (size_t i = 0; i < stamp.size(); ++i) {
        if (stamp[i] == '0' ? text[i] < '0' || text[i] > '9' : text[i] != stamp[i]) return false;
    }
    text.remove_prefix(stamp.size());
    const auto token = [&text] {
        const size_t n = text.find(' ');
        const auto part = text.substr(0, n);
        text.remove_prefix(n == std::string_view::npos ? text.size() : n + 1);
        return part;
    };
    if (token() != (live ? "https" : "simulation")) return false;
    const auto level = token();
    if (level != "OK" && level != "WARN" && level != "ERROR") return false;
    constexpr std::string_view actions[] = {"uc", "po", "ga", "ap", "ar", "proof", "background", "communicate",
        "sync", "recover", "register", "fetch", "progress", "adopt_prp", "assignments", "proofs", "retry_prp", "history"};
    const auto action = token();
    if (std::find(std::begin(actions), std::end(actions), action) == std::end(actions)) return false;
    constexpr std::string_view keys[] = {"worker", "exponent", "code", "contacted", "requests"};
    unsigned seen = 0;
    while (!text.empty()) {
        const auto field = token();
        const size_t sep = field.find('=');
        if (sep == std::string_view::npos) return false;
        const auto key = field.substr(0, sep);
        const auto it = std::find(std::begin(keys), std::end(keys), key);
        if (it == std::end(keys)) return false;
        const unsigned bit = 1u << (it - std::begin(keys));
        if (seen & bit) return false;
        seen |= bit;
        unsigned value = 0;
        const auto end = field.data() + field.size();
        const auto result = std::from_chars(field.data() + sep + 1, end, value);
        if (result.ec != std::errc{} || result.ptr != end || (key == "contacted" && value > 1) ||
            (key == "worker" && value == 0)) return false;
    }
    return true;
}

Value prime_log_tail(const fs::path& directory, bool live) {
    Value out; out.type = 'o';
    out.set("exists", flag(false));
    const auto fail = [] { throw std::runtime_error("Cannot read primenet.log."); };
    const auto attr = GetFileAttributesW(directory.c_str());
    if (attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_REPARSE_POINT)) fail();
    const HANDLE handle = CreateFileW((directory / "primenet.log").c_str(), GENERIC_READ,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (handle == INVALID_HANDLE_VALUE) {
        const auto err = GetLastError();
        if (err == ERROR_FILE_NOT_FOUND || err == ERROR_PATH_NOT_FOUND) return out;
        fail();
    }
    std::unique_ptr<void, decltype(&CloseHandle)> file(handle, &CloseHandle);
    BY_HANDLE_FILE_INFORMATION info{};
    if (!GetFileInformationByHandle(handle, &info) || info.nNumberOfLinks != 1 ||
        (info.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT))) fail();
    // Bound work on the desktop refresh thread. Read one extra byte to detect
    // a split line, and wait for the next poll if the last line is incomplete.
    constexpr DWORD limit = 256 * 1024;
    LARGE_INTEGER size{}, offset{};
    if (!GetFileSizeEx(handle, &size)) fail();
    if (size.QuadPart > limit) offset.QuadPart = size.QuadPart - limit - 1;
    if (!SetFilePointerEx(handle, offset, nullptr, FILE_BEGIN)) fail();
    const auto length = static_cast<DWORD>(size.QuadPart - offset.QuadPart);
    std::string bytes(length, '\0'), safe;
    DWORD read = 0;
    if (!ReadFile(handle, bytes.data(), length, &read, nullptr) || read != length) fail();
    std::string_view tail(bytes);
    size_t skipped = 0;
    bool partial = size.QuadPart > limit;
    while (!tail.empty()) {
        const auto lf = tail.find('\n');
        if (lf == std::string_view::npos) break;
        const auto line = tail.substr(0, lf);
        tail.remove_prefix(lf + 1);
        if (partial) { partial = false; continue; }
        const auto sep = line.find(" | ");
        if (sep == std::string_view::npos || !prime_log_header(line.substr(0, sep), live)) {
            ++skipped;
            continue;
        }
        safe.append(line.data(), sep);
        safe.push_back('\n');
    }
    out.set("exists", flag(true));
    out.set("truncated", flag(size.QuadPart > limit));
    out.set("skipped", number(skipped));
    out.set("text", Value::string(std::move(safe)));
    return out;
}
} // namespace

Value Station::primenet_state() const {
    const auto s = primenet_.loaded ? primenet_.settings : ecmgui::PrimeNetManager::read_settings(config);
    Value out; out.type = 'o';
    out.set("enabled", flag(s.enabled));
    out.set("live", flag(s.live));
    out.set("transport", Value::string(s.live ? "HTTPS" : "SIMULATION"));
    out.set("runner_state", Value::string(primenet_.restart_pending ? "restarting"
                                        : primenet_.runner ? "running" : "idle"));
    out.set("command_busy", flag(primenet_.command != nullptr));
    out.set("command_action", Value::string(primenet_.action));
    out.set("error", Value::string(primenet_.error));

    Value cfg; cfg.type = 'o';
    cfg.set("user", Value::string(s.user));
    cfg.set("has_user_id", flag(!s.user_id.empty()));
    cfg.set("computer", Value::string(s.computer));
    cfg.set("live", flag(s.live));
    cfg.set("manual", flag(s.manual));
    cfg.set("keep", flag(s.keep));
    cfg.set("upload", flag(s.upload));
    cfg.set("proofs", flag(s.proofs));
    Value types; types.type = 'a';
    for (int i = 0; i < 4; ++i) types.items.push_back(flag(s.types[i]));
    cfg.set("types", std::move(types));
    Value opts; opts.type = 'o';
    for (const auto& [k, v] : s.options) opts.set(k, Value::string(v));
    cfg.set("options", std::move(opts));
    out.set("settings", std::move(cfg));

    const auto& st = primenet_.status;
    const bool has_status = st.type == 'o' && (st.has("jobs") || st.has("workers") || st.has("last_sync_utc") || st.has("summary"));
    out.set("status_exists", flag(has_status));
    if (has_status) {
        Value report; report.type = 'o';
        for (const auto key : {"last_sync_utc", "registered", "communication_mode", "invalid", "excluded", "error", "preference_error"})
            if (st.has(key)) report.set(key, Value::string(st.get(key).text()));
        report.set("worker_count_unconfirmed", flag(st.has("worker_count_unconfirmed")));
        report.set("time", Value::string(st.get("summary").get("time").text()));
        if (st.has("activity")) report.set("activity", st.get("activity"));
        const auto& latest = st.get("activity").get("latest");
        const auto& chosen = primenet_.summary.get("time").text() >= latest.get("time").text() ? primenet_.summary : latest;
        if (chosen.has("time")) report.set("latest_summary", chosen);
        Value counts; counts.type = 'o';
        for (const auto key : {"accepted", "ready", "pending", "rejected"})
            counts.set(key, Value::string(st.get("outbox").get(key).text("0")));
        report.set("outbox", std::move(counts));

        Value workers; workers.type = 'a';
        for (const auto& w : st.get("workers").items) {
            Value row = w;
            row.set("eta_text", Value::string(ecmgui::PrimeNetManager::worker_eta(w)));
            if (w.has("backlog_receivers")) {
                Value recs; recs.type = 'a';
                for (const auto& r : w.get("backlog_receivers").items) {
                    Value rr = r;
                    for (const auto dk : {"queued", "incoming", "peak", "limit", "resume"}) {
                        uint64_t sec = 0;
                        if (ecm_log::number(r.get(dk).text(), sec))
                            rr.set(std::string(dk) + "_text", Value::string(ecmgui::PrimeNetManager::compact_time(sec)));
                    }
                    recs.items.push_back(std::move(rr));
                }
                row.set("backlog_receivers", std::move(recs));
            }
            workers.items.push_back(std::move(row));
        }
        report.set("workers", std::move(workers));

        // Project jobs without exposing raw assignment IDs in the summary table.
        Value jobs; jobs.type = 'a';
        for (const auto& job : st.get("jobs").items) {
            Value item; item.type = 'o';
            for (const auto key : {"worker", "queue_worker", "phase", "exponent", "b1", "stage1", "stage2", "curves",
                                   "prp", "percent", "reported_percent", "eta", "reported_eta", "iter_per_s",
                                   "rate_source", "proof_phase", "proof_done", "proof_total", "proof_level",
                                   "proof_power", "level_done", "level_total", "resumed_levels", "factor_bits",
                                   "prepare_ms", "received_type", "requested_preference", "reason", "error", "in_queue"})
                if (job.has(key)) item.set(key, Value::string(job.get(key).text()));
            item.set("failed", flag(job.has("error")));
            jobs.items.push_back(std::move(item));
        }
        report.set("jobs", std::move(jobs));

        Value proofs; proofs.type = 'a';
        for (const auto& pr : st.get("proofs").items) {
            Value item; item.type = 'o';
            for (const auto key : {"exponent", "state", "bytes", "received", "error"})
                if (pr.has(key)) item.set(key, Value::string(pr.get(key).text()));
            proofs.items.push_back(std::move(item));
        }
        report.set("proofs", std::move(proofs));

        Value issues; issues.type = 'a';
        for (const auto& iss : st.get("issues").items) {
            Value item; item.type = 'o';
            for (const auto key : {"state", "kind", "exponent", "reason", "error", "detail"})
                if (iss.has(key)) item.set(key, Value::string(iss.get(key).text()));
            issues.items.push_back(std::move(item));
        }
        report.set("issues", std::move(issues));
        out.set("status", std::move(report));
    }

    if (primenet_.plans.type == 'a') {
        out.set("plans", primenet_.plans);
        out.set("preview_queue", flag(primenet_.preview_queue));
    }
    if (primenet_.selection.has("count")) {
        Value hist; hist.type = 'o';
        hist.set("count", Value::string(primenet_.selection.get("count").text()));
        hist.set("from", Value::string(primenet_.confirmed_from));
        hist.set("to", Value::string(primenet_.confirmed_to));
        hist.set("has_token", flag(!primenet_.token.empty()));
        Value rows; rows.type = 'a';
        for (const auto& r : primenet_.selection.get("rows").items) {
            Value row; row.type = 'o';
            for (const auto key : {"time", "kind", "exponent"})
                row.set(key, Value::string(r.get(key).text()));
            rows.items.push_back(std::move(row));
        }
        hist.set("rows", std::move(rows));
        out.set("history", std::move(hist));
    }
    return out;
}

Station::Reply Station::primenet_request(const std::string& method, const std::string& path, const Value& payload) {
    if (method == "GET" && path == "/local/primenet/log") {
        const bool live = config.get("primenet", "transport") == "https";
        return {200, prime_log_tail(::primenet::state_dir(config_path, live), live).dump()};
    }
    if (method == "GET" && path == "/local/primenet/state") {
        // Ensure latest status.json is visible even when PrimeNet is disabled.
        if (primenet_.status.type != 'o' || GetTickCount64() >= primenet_.refresh) {
            primenet_.refresh = GetTickCount64() + 2000;
            const bool live = config.get("primenet", "transport") == "https";
            const auto file = ::primenet::state_dir(config_path, live) / "status.json";
            if (fs::exists(file)) {
                try { primenet_.status = ecm_results::json::parse(ecm_io::read_file(file)); }
                catch (const std::exception&) {}
            } else {
                primenet_.status = {};
            }
        }
        return {200, primenet_state().dump()};
    }
    if (method != "POST") return {405};
    // A second client may still display the previous snapshot. Do not cancel
    // the active command by saving settings, or silently drop a second action.
    if (primenet_.command && (path == "/local/primenet/save" ||
        (path == "/local/primenet/action" && payload.get("action").text() != "refresh")))
        return {409, Value::string("A PrimeNet command is already in progress.").dump()};
    if (path == "/local/primenet/save") {
        if (!refresh_workflow()) throw std::runtime_error(status);
        const bool enable = parse_bool(payload.get("enable"), true);
        auto next = config;
        if (enable) {
            auto s = ecmgui::PrimeNetManager::read_settings(config);
            const auto& cfg = payload.get("settings");
            if (cfg.has("user")) s.user = cfg.get("user").text();
            if (cfg.has("user_id") && !cfg.get("user_id").text().empty()) s.user_id = cfg.get("user_id").text();
            if (cfg.has("computer")) s.computer = cfg.get("computer").text();
            s.live = parse_bool(cfg.get("live"), s.live);
            s.manual = parse_bool(cfg.get("manual"), s.manual);
            s.keep = parse_bool(cfg.get("keep"), s.keep);
            s.upload = parse_bool(cfg.get("upload"), s.upload);
            s.proofs = parse_bool(cfg.get("proofs"), s.proofs);
            const auto& types = cfg.get("types");
            if (types.type == 'a' && types.items.size() == 4)
                for (int i = 0; i < 4; ++i) s.types[i] = parse_bool(types.items[i], s.types[i]);
            const auto& opts = cfg.get("options");
            if (opts.type == 'o') {
                if (opts.has("auto_fetch")) s.options["auto_fetch"] = parse_bool(opts.get("auto_fetch"), true) ? "true" : "false";
                for (const auto& [key, _] : ecmgui::PrimeNetManager::default_options())
                    if (opts.has(key)) s.options[key] = opts.get(key).text();
            }
            if (s.live && !parse_bool(payload.get("acknowledged"), false))
                throw std::runtime_error("Confirm the PrimeNet HTTPS disclosure before connecting.");
            ecmgui::PrimeNetManager::apply_settings(s, next);
        } else {
            if (next.dirty()) throw std::runtime_error("Save or discard workflow edits first.");
            next.set("primenet", "enabled", "false");
        }
        std::string error;
        if (!next.save(error, &workflow_source_)) throw std::runtime_error(error);
        primenet_.stop(config, false);
        adopt_workflow(std::move(next));
        primenet_.load(config, true);
        if (enable) {
            try { primenet_.start_action("run", config_path, config); }
            catch (const std::exception& e) { primenet_.error = e.what(); }
        }
        return {200, primenet_state().dump()};
    }
    if (path == "/local/primenet/action") {
        const auto act = payload.get("action").text();
        if (act == "communicate") {
            const bool contact = parse_bool(payload.get("contact"), true);
            const auto actions = payload.get("actions").text();
            if (contact) {
                // The helper receives one comma-separated argument. Check it
                // before updating the optional persistent communication mode.
                std::string_view rest(actions);
                if (rest.empty() || rest.size() > 64 || rest.back() == ',') return {400};
                while (!rest.empty()) {
                    const auto pos = rest.find(',');
                    const auto key = rest.substr(0, pos);
                    if (key != "sync" && key != "computer" && key != "preferences" &&
                        key != "progress" && key != "reconcile") return {400};
                    if (pos == rest.npos) break;
                    rest.remove_prefix(pos + 1);
                }
            }
            const bool draft_manual = parse_bool(payload.get("manual"), primenet_.settings.manual);
            if (draft_manual != primenet_.settings.manual) {
                if (config.dirty()) throw std::runtime_error("Save or discard workflow edits first.");
                if (!refresh_workflow()) throw std::runtime_error(status);
                auto next = config;
                next.set("primenet", "communication_mode", draft_manual ? "manual" : "auto");
                std::string err;
                if (!next.save(err, &workflow_source_)) throw std::runtime_error(err);
                adopt_workflow(std::move(next));
                primenet_.settings.manual = draft_manual;
            }
            if (contact) {
                primenet_.start_action("communicate", config_path, config, actions);
            }
            return {200, primenet_state().dump()};
        }
        if (act == "run" || act == "sync" || act == "proofs") {
            primenet_.start_action(act, config_path, config);
            return {200, primenet_state().dump()};
        }
        if (act == "preview" || act == "preview_queue") {
            const int worker = parse_int(payload.get("worker").text(), 1, std::max(1, workflow_worker_count), 1, false);
            const auto text = payload.get("text").text();
            if (act == "preview" && text.empty()) throw std::runtime_error("Paste assignment text to preview.");
            primenet_.start_action(act, config_path, config, {}, worker, text);
            return {200, primenet_state().dump()};
        }
        if (act == "history") {
            const auto from = payload.get("from").text();
            const auto to = payload.get("to").text();
            primenet_.start_action("history", config_path, config, {}, 1, {}, from, to);
            return {200, primenet_state().dump()};
        }
        if (act == "confirm") {
            if (payload.get("confirm").text() != "yes") return {409};
            if (payload.get("from").text() != primenet_.confirmed_from ||
                payload.get("to").text() != primenet_.confirmed_to ||
                payload.get("count").text() != primenet_.selection.get("count").text() ||
                primenet_.token.empty())
                return {409, Value::string("The PrimeNet selection changed. Preview this range again.").dump()};
            primenet_.start_action("confirm", config_path, config);
            return {200, primenet_state().dump()};
        }
        if (act == "refresh") {
            primenet_.refresh = 0;
            return primenet_request("GET", "/local/primenet/state", payload);
        }
        return {400};
    }
    return {404};
}

// ── Authorized Browser Tools Router (/api/tools/*) ───────────────────────────

Station::Reply Station::web_tool_request(const std::string& method, const std::string& full_path, const Value& payload) {
    if (closing_) return {503};
    if (!ready || options_.preview || options_.monitor) return {404};
    constexpr std::string_view prefix = "/api/tools/";
    if (full_path.compare(0, prefix.size(), prefix) != 0) return {404};
    std::string raw_sub = full_path.substr(prefix.size());
    std::string query;
    if (const auto q = raw_sub.find('?'); q != std::string::npos) {
        query = raw_sub.substr(q + 1);
        raw_sub.resize(q);
    }
    const std::string mapped = "/local/" + raw_sub;
    if (method == "POST" && payload.get("epoch").text() != snapshots_.epoch) return {409};
    if (mapped == "/local/task-board" && method == "POST") return task_board(payload);
    if (mapped == "/local/history" && method == "POST") return history(payload, false);
    if (mapped == "/local/report-file" && method == "POST") return report_file(payload);
    if (mapped == "/local/queue-file" && method == "GET") {
        std::string worker_str = payload.get("worker").text();
        if (worker_str.empty() && query.rfind("worker=", 0) == 0) worker_str = query.substr(7);
        return queue_file(parse_int(worker_str, 1, workflow_worker_count, 1, false));
    }
    if (mapped == "/local/clocks" && method == "POST") return clock_request(payload);
    if (mapped.rfind("/local/generator/", 0) == 0) return generator_request(method, mapped, payload);
    if (mapped.rfind("/local/probability/", 0) == 0) return probability_request(method, mapped, payload);
    if (mapped.rfind("/local/group-order/", 0) == 0) return group_order_request(nullptr, method, mapped, payload, true);
    if (mapped.rfind("/local/primenet/", 0) == 0) return primenet_request(method, mapped, payload);
    return {404};
}
} // namespace ecmgui_v3
