#pragma once

#include "tune_ecm.h"
#include <algorithm>
#include <string_view>

namespace ecm_stage2::tune::portable {

// Workers register visible devices, never infer a model from a filename or SM.
// The portable reader and offline tools need no CUDA runtime.
inline thread_local std::map<std::string,Fields> visible_models;
inline thread_local std::string (*slice_plan)(const Fields&,const Fields&)=nullptr;

inline std::string model_name(std::string_view input) {
    std::string name;
    for (char c:input) {
        if (c==' ' || c=='\t') {
            if (!name.empty() && name.back()!=' ') name+=' ';
        } else name+=c;
    }
    if (!name.empty() && name.back()==' ') name.pop_back();
    if (name.empty() || name.size()>255 || name.find_first_of("\"\\\r\n")!=std::string::npos)
        throw std::runtime_error("invalid GPU model name");
    return name;
}
inline void register_gpu(const std::string& uuid,const std::string& name,unsigned sm) {
    if (!uuid.empty() && sm)
        visible_models['"'+uuid+'"']={{"device",'"'+model_name(name)+'"'},{"sm",std::to_string(sm)}};
}
inline Fields device_model(const Fields& fields) {
    if (fields.count("device") && fields.count("sm"))
        return {{"device",fields.at("device")},{"sm",fields.at("sm")}};
    const auto id=fields.find("uuid_hex");
    if (id==fields.end()) return {};
    const auto found=visible_models.find(id->second);
    if (found==visible_models.end()) return {};
    if (fields.count("sm_major") && fields.count("sm_minor") &&
        10*uint(fields,"sm_major")+uint(fields,"sm_minor")!=uint(found->second,"sm")) return {};
    return found->second;
}
inline bool device_matches(const Fields& fields,std::string_view uuid) {
    const std::string id='"'+std::string(uuid)+'"';
    if (fields.count("uuid_hex")) return !uuid.empty() && fields.at("uuid_hex")==id;
    const auto found=visible_models.find(id);
    return found!=visible_models.end() && found->second==fields;
}

inline constexpr const char* path_columns[]={"point_square","resident_products","s4_mode","s4_slices"};
inline std::string path_key(const Fields& row) {
    std::string key;
    for (const auto name:path_columns)
        if (auto it=row.find(name);it!=row.end()) key+=std::string(name)+"="+it->second+";";
    return key;
}
// Only paths relevant to this measurement are carried into the matrix.
// An unrecorded legacy point/product implementation stays unknown.
inline Fields execution_path(const Fields& row,const Fields& context,bool parallel=false) {
    Fields path;
    const auto flag=[&](const char* name) {
        auto it=context.find(name);
        return it!=context.end() && it->second=="1";
    };
    if (context.count("env_point_square")) path["point_square"]=flag("env_point_square")?"1":"0";
    if ((parallel || !row.count("frontier_resident") || uint(row,"frontier_resident")) &&
        context.count("env_stage2_resident_products"))
        path["resident_products"]=flag("env_stage2_resident_products")?"1":"0";
    if (flag("env_s4_weighted")) path["s4_mode"]=flag("env_s4_half_inverse")?"2":"1";
    if (!parallel && (context.count("env_s4_batch_mb") || flag("env_s4_workspace_budget") ||
        flag("env_s4_short_batch_tune") || context.count("env_s4_chunk_max"))) {
        auto slices=slice_plan?slice_plan(row,context):"unknown";
        if (!slices.empty()) path["s4_slices"]='"'+slices+'"';
    }
    return path;
}
inline bool path_matches(const Fields& row,const Fields& context,bool parallel=false) {
    const auto path=execution_path(row,context,parallel);
    if (path.count("s4_slices") && path.at("s4_slices")=="\"unknown\"") return false;
    return path_key(row)==path_key(path);
}
} // namespace ecm_stage2::tune::portable
