#pragma once

#include "eds_types.h"

namespace ecm_cuda_eds {

// Internal per-tier launchers implemented across split .cu translation units
// (lo: 8/16/32, mid: 64/128/160, hi: 192/224/256) for fast parallel nvcc builds.
struct CoopTierOps {
    void (*setup)(EdsModulusDev, uint64_t, unsigned long long*, void*);
    void (*psi)(EdsModulusDev, uint64_t, uint64_t, const int64_t*, const unsigned long long*, EdsOpd, void*);
    void (*rec)(EdsModulusDev, uint64_t, uint64_t, uint64_t, uint64_t,
                const unsigned long long*, const unsigned long long*, const unsigned long long*, uint64_t,
                unsigned long long*, unsigned long long*, unsigned long long*, void*);
    void (*vop)(EdsModulusDev, int, uint64_t, uint64_t, EdsOpd, EdsOpd, EdsOpd, int, void*);
    void (*inv_split)(EdsModulusDev, uint64_t, uint64_t, EdsOpd, EdsOpd, EdsOpd, EdsOpd, EdsOpd, void*);
    void (*tree)(EdsModulusDev, int, uint64_t, const unsigned long long*, uint64_t,
                 unsigned long long*, unsigned long long*, void*);
    void (*seg_inv_up)(EdsModulusDev, uint64_t, uint64_t, const unsigned long long*,
                       unsigned long long*, unsigned long long*, void*);
    void (*seg_inv_down)(EdsModulusDev, uint64_t, uint64_t, unsigned long long*,
                         const unsigned long long*, const unsigned long long*, void*);
    void (*scan)(EdsModulusDev, int, uint64_t, uint64_t, uint64_t, uint64_t,
                 EdsOpd, unsigned long long*, void*);
    void (*schoolbook_mp)(EdsModulusDev, uint64_t, const unsigned long long*, uint64_t, uint64_t,
                          const unsigned long long*, uint64_t, unsigned long long*, uint64_t, uint64_t, void*);
};

const CoopTierOps* get_coop_tier_lo(int nw);   // nw <= 32
const CoopTierOps* get_coop_tier_mid(int nw);  // 32 < nw <= 160
const CoopTierOps* get_coop_tier_hi(int nw);   // 160 < nw <= 256

}  // namespace ecm_cuda_eds
