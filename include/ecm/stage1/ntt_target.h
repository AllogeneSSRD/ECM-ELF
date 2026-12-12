#pragma once
#include "ecm/stage1/edwards_crt_sizes.h"
#include "ecm/stage1/ntt_length.h"
#include "ecm/stage1/prpll_length.h"
#include "ecm/stage1/mersenne_target.h"

namespace ecm_stage1 {

// The task modulus remains the cofactor. Only device arithmetic uses M_p.
inline unsigned ntt_arithmetic_bits(mpz_srcptr target, const Stage1Options& options) {
    const auto valid_width = [&](size_t p) {
        const auto& ntt = options.execution.ntt;
        if (const auto type = ntt.edwards_crt_type())
            return p <= crt_edwards_cyclic_carry_limit && edwards_crt_packing(type,unsigned(p),ntt.length,ntt.bpw).has_value();
        if (const auto type = ntt.edwards_prpll_type())
            return p <= pm1_ntt_max_exponent && edwards_prpll_width_supported(type,unsigned(p),ntt.length,ntt.bpw);
        return p >= stage1_ntt_min_exponent && p <= stage1_ntt_max_exponent;
    };
    return mersenne_arithmetic_bits(target, options.identity, options.execution.ntt.allow_known_factors,
                                     valid_width);
}

} // namespace ecm_stage1
