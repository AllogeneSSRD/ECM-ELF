#pragma once
#include "ecm/stage1/task.h"

namespace ecm_stage1 {

// A cofactor can borrow the cyclic ring only for polynomial operations.
// Check backend limits before allocating M_p from task metadata.
template<class Supported>
inline unsigned mersenne_arithmetic_bits(mpz_srcptr target, const Stage1Identity& identity,
                                         bool allow_cofactor, Supported valid_width) {
    if (!target || mpz_cmp_ui(target, 1) <= 0) return 0;
    const auto bits = mpz_sizeinbase(target, 2);
    if (identity.handoff_factors.empty())
        return valid_width(bits) && mpz_scan0(target, 0) == bits ? unsigned(bits) : 0;
    const unsigned p = identity.handoff_n;
    if (!allow_cofactor || !identity.target_kbnc ||
        identity.handoff_k_str != "1" || identity.handoff_b != 2 || identity.handoff_c != -1 ||
        !valid_width(p))
        return 0;
    mpz_t carrier;
    mpz_init_set_ui(carrier, 0);
    mpz_setbit(carrier, p);
    mpz_sub_ui(carrier, carrier, 1);
    const bool divides = mpz_cmp(target, carrier) < 0 && mpz_divisible_p(carrier, target);
    mpz_clear(carrier);
    return divides ? p : 0;
}

} // namespace ecm_stage1
