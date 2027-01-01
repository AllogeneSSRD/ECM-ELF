#pragma once

#include "tune_ecm.h"
#include <algorithm>
#include <string_view>

namespace ecm_stage2::tune::portable {

// Stage2 rows carry the observed layout, point backend and reduction.
// Consume legacy request fields in hydrate() before reducing the condition.
// A budget is checked against today's request, not used as device identity.
inline bool redundant_setting(const std::string& key, const std::string& value) {
    if (key == "program_version" || key == "updated_at" || key == "arena_mb" || key == "fold_mb" ||
        key == "batch_mb" || key == "env_arena_cap_kb" || key == "env_fold_device_max_mb" ||
        key == "env_scaled_frontier_max_mb" || key == "env_giant_tail_balance" ||
        key == "env_giant_chain_block" || key == "env_giant_seed_coop" || key == "env_baby_coop" ||
        key == "env_giant_coop" || key == "env_s4_coop_reduce" || key == "env_s4_coop_tpb" ||
        key == "env_s4_coop_kernel")
        return true;
    // Stable portable baseline. Keep unknown keys, explicit deviations and
    // arithmetic switches (including legacy absence of weighted/half inverse).
    if (key.compare(0, 4, "env_") != 0)
        return false;
    const auto name = std::string_view(key).substr(4);
    if (value == "1") {
        constexpr std::string_view on[] = {
            "s4_mersenne",    "small_prime_reuse", "giant_seed_device", "gfinv_seg_exact",
            "gfinv_batch",    "fold_flat",         "fold_device",       "groot_device",
            "scaled_descent", "s4_output_window",  "s4_chunk_output",   "device_gleaf",
            "groot_to_fold",  "s4_oracle_async",   "s4_carry_batch",    "fuse_warp_tail",
            "xadd6",          "baby_device",       "giant_seed_pair",   "gl_short_reduce",
            "point_mersenne", "s4_timing_fifo",    "name_max",          "s4_pack_zero"};
        return std::find(std::begin(on), std::end(on), name) != std::end(on);
    }
    if (value == "0")
        return name == "host_event_wait" || name == "host_readback_wait" ||
               name == "giant_base_cpu";
    return (name == "condition_tag" && value == "\"\"") ||
           (name == "s4_batch_mb" && value == "64") || (name == "s4_check_every" && value == "8") ||
           (name == "s4_sample" && value == "96") ||
           (name == "device_gleaf_max_mb" && value == "512") ||
           (name == "fuse_coop_outer" && value == "2") ||
           (name == "fold_owner_reuse" && value == "3");
}

inline Fields compact_condition(Fields fields) {
    if (fields.count("batch_mb") && !fields.count("env_s4_batch_mb"))
        fields["env_s4_batch_mb"] = fields.at("batch_mb");
    for (auto it = fields.begin(); it != fields.end();)
        if (redundant_setting(it->first, it->second))
            it = fields.erase(it);
        else
            ++it;
    return fields;
}

// Field convolution calibration does not execute ECM points, trees, S4
// scheduling or host transfers. Keep device, compiler/kernel options,
// explicit tags and any unknown environment overrides.
inline Fields convolution_condition(Fields fields) {
    fields = compact_condition(std::move(fields));
    for (auto it = fields.begin(); it != fields.end();) {
        const auto& key = it->first;
        if (key.rfind("env_s4_", 0) == 0 || key.rfind("env_giant_", 0) == 0 ||
            key.rfind("env_point_", 0) == 0 || key.rfind("env_fold_", 0) == 0 ||
            key.rfind("env_groot_", 0) == 0 || key.rfind("env_gfinv_", 0) == 0 ||
            key.rfind("env_host_", 0) == 0 || key == "env_carry_residual_mode" ||
            key == "env_stage2_resident_products" || key == "env_workspace_reuse_bq" ||
            key == "env_device_gleaf_max_mb" || key == "env_device_gleaf" ||
            key == "env_scaled_descent" || key == "env_baby_device" || key == "env_xadd6")
            it = fields.erase(it);
        else
            ++it;
    }
    return fields;
}

// Workers register visible devices, never infer a model from a filename or SM.
// The portable reader and offline tools need no CUDA runtime.
inline thread_local std::map<std::string, Fields> visible_models;
inline thread_local std::string (*slice_plan)(const Fields&, const Fields&) = nullptr;

inline std::string model_name(std::string_view input) {
    std::string name;
    for (char c : input) {
        if (c == ' ' || c == '\t') {
            if (!name.empty() && name.back() != ' ')
                name += ' ';
        } else
            name += c;
    }
    if (!name.empty() && name.back() == ' ')
        name.pop_back();
    if (name.empty() || name.size() > 255 || name.find_first_of("\"\\\r\n") != std::string::npos)
        throw std::runtime_error("invalid GPU model name");
    return name;
}

inline void register_gpu(const std::string& uuid, const std::string& name, unsigned sm) {
    if (!uuid.empty() && sm)
        visible_models['"' + uuid + '"'] = {{"device", '"' + model_name(name) + '"'},
                                            {"sm", std::to_string(sm)}};
}

inline Fields device_model(const Fields& fields) {
    if (fields.count("device") && fields.count("sm"))
        return {{"device", fields.at("device")}, {"sm", fields.at("sm")}};
    const auto id = fields.find("uuid_hex");
    if (id == fields.end())
        return {};
    const auto found = visible_models.find(id->second);
    if (found == visible_models.end())
        return {};
    if (fields.count("sm_major") && fields.count("sm_minor") &&
        10 * uint(fields, "sm_major") + uint(fields, "sm_minor") != uint(found->second, "sm"))
        return {};
    return found->second;
}

inline bool device_matches(const Fields& fields, std::string_view uuid) {
    const std::string id = '"' + std::string(uuid) + '"';
    if (fields.count("uuid_hex"))
        return !uuid.empty() && fields.at("uuid_hex") == id;
    const auto found = visible_models.find(id);
    return found != visible_models.end() && found->second == fields;
}

inline constexpr const char* path_columns[] = {"point_square", "resident_products", "s4_mode",
                                               "s4_slices"};

inline std::string path_key(const Fields& row) {
    std::string key;
    for (const auto name : path_columns)
        if (auto it = row.find(name); it != row.end())
            key += std::string(name) + "=" + it->second + ";";
    return key;
}

// Only paths relevant to this measurement are carried into the matrix.
// An unrecorded legacy point/product implementation stays unknown.
inline Fields execution_path(const Fields& row, const Fields& context, bool parallel = false) {
    Fields path;
    const auto flag = [&](const char* name) {
        auto it = context.find(name);
        return it != context.end() && it->second == "1";
    };
    if (context.count("env_point_square"))
        path["point_square"] = flag("env_point_square") ? "1" : "0";
    if ((parallel || !row.count("frontier_resident") || uint(row, "frontier_resident")) &&
        context.count("env_stage2_resident_products"))
        path["resident_products"] = flag("env_stage2_resident_products") ? "1" : "0";
    if (flag("env_s4_weighted"))
        path["s4_mode"] = flag("env_s4_half_inverse") ? "2" : "1";
    if (!parallel && (context.count("env_s4_batch_mb") || flag("env_s4_workspace_budget") ||
                      flag("env_s4_short_batch_tune") || context.count("env_s4_chunk_max"))) {
        auto slices = slice_plan ? slice_plan(row, context) : "unknown";
        if (!slices.empty())
            path["s4_slices"] = '"' + slices + '"';
    }
    return path;
}

inline bool path_matches(const Fields& row, const Fields& context, bool parallel = false) {
    const auto path = execution_path(row, context, parallel);
    if (path.count("s4_slices") && path.at("s4_slices") == "\"unknown\"")
        return false;
    return path_key(row) == path_key(path);
}
} // namespace ecm_stage2::tune::portable
