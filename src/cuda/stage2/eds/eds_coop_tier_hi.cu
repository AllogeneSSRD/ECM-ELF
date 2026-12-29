#include "eds_coop_tier_impl.cuh"

namespace ecm_cuda_eds {

const CoopTierOps* get_coop_tier_hi(int nw) {
    if (nw <= 192) return CoopTierImpl<192, 32>::ops();
    if (nw <= 224) return CoopTierImpl<224, 32>::ops();
    if (nw <= 256) return CoopTierImpl<256, 32>::ops();
    return nullptr;
}

}  // namespace ecm_cuda_eds
