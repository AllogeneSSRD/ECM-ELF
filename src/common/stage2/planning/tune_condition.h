#pragma once

#include "tune_ecm.h"
#include <algorithm>
#include <string_view>

namespace ecm_stage2::tune::portable {

// Stage2 rows carry the observed layout, point backend and reduction.
// Consume legacy request fields in hydrate() before reducing the condition.
// A budget is checked against today's request, not used as device identity.
inline bool redundant_setting(const std::string& key,const std::string& value) {
    if (key=="program_version" || key=="updated_at" || key=="arena_mb" || key=="fold_mb" ||
        key=="batch_mb" || key=="env_arena_cap_kb" || key=="env_fold_device_max_mb" ||
        key=="env_scaled_frontier_max_mb" || key=="env_giant_tail_balance" ||
        key=="env_giant_chain_block" || key=="env_giant_seed_coop" || key=="env_baby_coop" ||
        key=="env_giant_coop" || key=="env_s4_coop_reduce" || key=="env_s4_coop_tpb" ||
        key=="env_s4_coop_kernel") return true;
    // Stable portable baseline. Keep unknown keys, explicit deviations and
    // arithmetic switches (including legacy absence of weighted/half inverse).
    if (key.compare(0,4,"env_")!=0) return false;
    const auto name=std::string_view(key).substr(4);
    if (value=="1") {
        constexpr std::string_view on[]={
            "s4_mersenne","small_prime_reuse","giant_seed_device","gfinv_seg_exact","gfinv_batch",
            "fold_flat","fold_device","groot_device","scaled_descent","s4_output_window","s4_chunk_output",
            "device_gleaf","groot_to_fold","s4_oracle_async","s4_carry_batch","fuse_warp_tail","xadd6",
            "baby_device","giant_seed_pair","gl_short_reduce","point_mersenne","s4_timing_fifo","name_max",
            "s4_pack_zero"
        };
        return std::find(std::begin(on),std::end(on),name)!=std::end(on);
    }
    if (value=="0") return name=="host_event_wait" || name=="host_readback_wait" || name=="giant_base_cpu";
    return (name=="condition_tag" && value=="\"\"") ||
        (name=="s4_batch_mb" && value=="64") || (name=="s4_check_every" && value=="8") ||
        (name=="s4_sample" && value=="96") || (name=="device_gleaf_max_mb" && value=="512") ||
        (name=="fuse_coop_outer" && value=="2") || (name=="fold_owner_reuse" && value=="3");
}

inline Fields compact_condition(Fields fields) {
    if (fields.count("batch_mb") && !fields.count("env_s4_batch_mb"))
        fields["env_s4_batch_mb"]=fields.at("batch_mb");
    for (auto it=fields.begin();it!=fields.end();)
        if (redundant_setting(it->first,it->second)) it=fields.erase(it);
        else ++it;
    return fields;
}

// Field convolution calibration does not execute ECM points, trees, S4
// scheduling or host transfers. Keep device, compiler/kernel options,
// explicit tags and any unknown environment overrides.
inline Fields convolution_condition(Fields fields) {
    fields=compact_condition(std::move(fields));
    for (auto it=fields.begin();it!=fields.end();) {
        const auto& key=it->first;
        if (key.rfind("env_s4_",0)==0 || key.rfind("env_giant_",0)==0 ||
            key.rfind("env_point_",0)==0 || key.rfind("env_fold_",0)==0 ||
            key.rfind("env_groot_",0)==0 || key.rfind("env_gfinv_",0)==0 ||
            key.rfind("env_host_",0)==0 || key=="env_carry_residual_mode" ||
            key=="env_stage2_resident_products" || key=="env_workspace_reuse_bq" ||
            key=="env_device_gleaf_max_mb" || key=="env_device_gleaf" ||
            key=="env_scaled_descent" || key=="env_baby_device" || key=="env_xadd6")
            it=fields.erase(it);
        else ++it;
    }
    return fields;
}

} // namespace ecm_stage2::tune::portable
