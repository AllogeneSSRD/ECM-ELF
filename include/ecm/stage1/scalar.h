#pragma once
#include "ecm/stage1/bounds.h"
#include <gmp.h>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

// Progress units are the B1 interval length being built. The callback receives
// (done, total) and is invoked while the interval is sieved and once after the
// product tree is combined. It is optional and never called on a cache hit.
using EcmExponentProgress = std::function<void(uint64_t done, uint64_t total)>;
using EcmExponentCancel = std::function<bool()>;

// s = torsion * product(p^floor(log_p B1), p <= B1); torsion 0 means 1.
// False for B1 > ecm_stage1::max_b1 (2^53), insufficient host memory, GMP size overflow,
// cancellation, or allocation failure; s remains at torsion on failure.
bool ecm_build_lcm_exponent(mpz_t s, uint64_t B1, uint64_t torsion,
                            const EcmExponentProgress& progress = {},
                            const EcmExponentCancel& cancel = {},
                            unsigned threads = 0,
                            std::string* error = nullptr);
bool ecm_build_lcm_extension(mpz_t s, uint64_t old_b1, uint64_t new_b1,
                             const EcmExponentProgress& progress = {},
                             const EcmExponentCancel& cancel = {},
                             unsigned threads = 0,
                             std::string* error = nullptr);

// Width-w NAF, MSB-first progress columns. Nonzero and code bit planes are
// ordinary host values used to prepare CPU/GPU layouts; w is in [2,12].
struct EcmEdwardsNaf {
    unsigned window;
    uint32_t bits=0, additions=0;
    std::vector<uint32_t> nonzero,codes;
    static uint32_t read(const std::vector<uint32_t> &words,uint64_t bit,unsigned width);
    explicit EcmEdwardsNaf(const mpz_t scalar,unsigned w);
    int digit(uint32_t bit) const;
};
