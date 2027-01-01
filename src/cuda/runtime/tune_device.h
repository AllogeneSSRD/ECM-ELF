#pragma once
#include <cuda_runtime_api.h>
#include "../../common/stage2/gpu_engine.h"
#include "../../common/stage2/planning/tune_identity.h"
#include "../../common/stage2/planning/requests.h"
#include "../../common/stage2/relocation.h"

namespace ecm_stage2::tune::portable {

// Store the actual differences from the canonical slice sequence, never the
// amount of free memory or the batch limit used to obtain that sequence.
inline thread_local ShortNttBatchPolicy local_batches;
inline thread_local uint64_t local_batches_hash=0;
inline std::string cuda_slice_plan(const Fields& row,const Fields& context) {
    const auto get=[&](const char* key,Word fallback=0) {
        return context.count(key)?uint(context,key):fallback;
    };
    const auto hash=get("env_s4_short_batch_tune")?get("env_s4_short_batch_hash"):0;
    if (hash && hash!=local_batches_hash) return "unknown";
    const auto budget=get("env_s4_batch_mb",64);
    if (!budget || budget>UINT64_MAX/1048576) return "unknown";
    const auto d=uint(row,"d");
    if (d<6) return "unknown";
    const auto p=cost::phi(d)/2;
    const auto points=giant_range(uint(row,"b2"),d,false,row.count("b2_min")?uint(row,"b2_min"):0).points;
    RequestProgram program;
    if (!p || !request_program(p,std::max(points,p+1),program,
            row.count("groot_balanced") && uint(row,"groot_balanced"))) return "unknown";
    const bool physical=get("env_s4_workspace_budget")!=0;
    const auto buffers=physical && get("env_arena_workspace_pool",1) && get("env_workspace_reuse_bq")?2u:3u;
    std::string result;
    unsigned index=0;
    for (const auto& block:program.blocks) for (const auto& r:block.requests) {
        ++index;
        if (r.pairs<=1 || (points<=p && r.phase==RequestFold)) continue;
        uint64_t n=0,slots=0;
        if (!ecm_gpu_stage2_shape_query(std::max(r.ma,r.mb),int(uint(row,"arithmetic_bits")),&n,&slots))
            return "unknown";
        const auto count=planned_chunk_slices(n,slots,r.pairs,budget*1048576,buffers,physical,get("env_s4_chunk_max"),hash?&local_batches:nullptr);
        if (count!=planned_chunk_slices(n,slots,r.pairs,64ull<<20,3,false)) {
            if (!result.empty()) result+=',';
            result+=std::to_string(index)+"="+std::to_string(count);
        }
    }
    return result;
}
inline void discover_devices() {
    if (slice_plan) return;
    int count=0;
    if (cudaGetDeviceCount(&count)!=cudaSuccess) {cudaGetLastError();return;}
    for (int i=0;i<count;++i) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop,i)!=cudaSuccess) {cudaGetLastError();continue;}
        std::string uuid;
        constexpr char hex[]="0123456789abcdef";
        for (unsigned char b:prop.uuid.bytes) {uuid+=hex[b>>4];uuid+=hex[b&15];}
        register_gpu(uuid,prop.name,10*prop.major+prop.minor);
    }
    slice_plan=cuda_slice_plan;
}
} // namespace ecm_stage2::tune::portable
