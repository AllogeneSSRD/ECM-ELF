#include "eds_coop_tier_impl.cuh"

namespace ecm_cuda_eds {

const CoopTierOps* get_coop_tier_mid(int nw) {
    if (nw <= 64)  return CoopTierImpl<64,  16>::ops();
    if (nw <= 128) return CoopTierImpl<128, 32>::ops();
    if (nw <= 160) return CoopTierImpl<160, 32>::ops();
    return nullptr;
}

}  // namespace ecm_cuda_eds
