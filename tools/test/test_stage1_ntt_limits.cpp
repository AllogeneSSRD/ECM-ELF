// Standalone C++17 check. Build with the repository include/ directory.
#include "ecm/stage1/ntt_edwards_limits.h"
#include <cstdio>

using namespace ecm_stage1;

// The same numeric cap can cover different arithmetic at a short period.
static_assert(edwards_tune_max_exp(26623,1024) == 26624 && edwards_ntt_terms(26623,1024) == 2);
static_assert(edwards_tune_max_exp(26624,1024) == 26624 && edwards_ntt_terms(26624,1024) == 4);
static_assert(edwards_tune_max_exp(26625,1024) == 27136 && edwards_ntt_terms(26625,1024) == 1);

int main() {
    unsigned checks = 0, lengths = 0, exceptions = 0;
    for (const auto size : ntt_sizes) {
        if (size.length < 64 || !size.edwards) continue;
        ++lengths;
        const auto limits = edwards_ntt_limits(size.length);
        for (unsigned terms : {2u,4u}) {
            const auto cap = terms == 4 ? limits.four : limits.two;
            // Exhaustively check the actual envelope, without the binary
            // search or the full-period approximation used by the planner.
            for (unsigned p = size.length; p <= size.edwards; ++p) {
                ++checks;
                const auto bound = weighted_coefficient_bound(p,size.length,goldilocks_order);
                const bool fits = bound && *bound <= (goldilocks_order-1)/terms;
                if (!bound || (p <= cap && !fits) || (p == cap+1 && fits)) {
                    std::fprintf(stderr,"length=%u terms=%u cap=%u p=%u\n",size.length,terms,cap,p);
                    return 1;
                }
                if (p > cap && fits) {
                    ++exceptions;
                    if (edwards_tune_max_exp(p,size.length) != p) return 2;
                }
            }
        }
    }
    std::printf("PASS %u lengths, %u checks, %u exceptions\n",lengths,checks,exceptions);
}
