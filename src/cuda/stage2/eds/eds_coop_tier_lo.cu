#include "eds_coop_tier_impl.cuh"

namespace ecm_cuda_eds {

const CoopTierOps* get_coop_tier_lo(int nw) {
    if (nw <= 8)  return CoopTierImpl<8,  4>::ops();
    if (nw <= 16) return CoopTierImpl<16, 8>::ops();
    if (nw <= 32) return CoopTierImpl<32, 8>::ops();
    return nullptr;
}

}  // namespace ecm_cuda_eds
