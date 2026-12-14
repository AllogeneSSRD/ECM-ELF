#pragma once

#include <cstdint>
#include <gmp.h>

namespace ecm_save {
// The ECM text format binds the parameterization as a factor of param+1.
// Reduce before every multiplication so all products fit in uint64_t.
inline uint64_t montgomery_checksum(mpz_srcptr n, mpz_srcptr x, uint64_t b1,
                                    uint64_t sigma, unsigned param) {
    constexpr unsigned long prime = 4294967291UL;
    auto result = (b1 % prime) * (sigma % prime) % prime;
    result = result * mpz_fdiv_ui(n, prime) % prime;
    result = result * mpz_fdiv_ui(x, prime) % prime;
    return result * (uint64_t(param) + 1) % prime;
}
} // namespace ecm_save
