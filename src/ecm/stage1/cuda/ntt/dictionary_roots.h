#pragma once
#include "host_lanes.h"
#include "ladder.h"
#include "ecm/integer.h"
#include <chrono>

namespace ecm_mersenne_ntt {

// The device builds and descends the product tree. Only the roots cross to
// GMP in the ordinary case. An exceptional root may require individual Z's.
template<class ReadLeaves>
void invert_dictionary_roots(unsigned p, unsigned words, unsigned curves, unsigned entries,
                             mpz_srcptr target, std::vector<uint32_t>& roots, Run& run,
                             const ReadLeaves& read_leaves) {
    const auto started = std::chrono::steady_clock::now();
    ecm_edwards::Integer modulus, value, gcd;
    mpz_setbit(modulus.v, p);
    mpz_sub_ui(modulus.v, modulus.v, 1);
    if (target) {
        if (mpz_cmp_ui(target, 1) <= 0 || !mpz_divisible_p(modulus.v, target))
            throw std::invalid_argument("Edwards dictionary check modulus must divide M_p");
        mpz_set(modulus.v, target);
    }
    run.dictionary_status.assign(curves, 0);
    std::vector<unsigned char> invertible(curves);
    for_host_lanes(p, curves, [&](size_t lane) {
        ecm_edwards::Integer operand, inverse;
        auto* root = roots.data() + lane * words;
        mpz_import(operand.v, words, -1, sizeof(uint32_t), 0, 0, root);
        if (!mpz_invert(inverse.v, operand.v, modulus.v)) return;
        std::fill_n(root, words, 0u);
        mpz_export(root, nullptr, -1, sizeof(uint32_t), 0, 0, inverse.v);
        invertible[lane] = 1;
    });
    for (unsigned lane = 0; lane < curves; ++lane) {
        if (invertible[lane]) continue;
        auto* root = roots.data() + size_t(lane) * words;
        mpz_import(value.v, words, -1, sizeof(uint32_t), 0, 0, root);
        std::fill_n(root, words, 0u);
        mpz_gcd(gcd.v, value.v, modulus.v);
        if (mpz_cmp(gcd.v, modulus.v) == 0) {
            std::vector<uint32_t> leaves(size_t(entries) * words);
            read_leaves(lane, leaves);
            for (unsigned entry = 0; entry < entries; ++entry) {
                mpz_import(value.v, words, -1, sizeof(uint32_t), 0, 0, leaves.data() + size_t(entry) * words);
                mpz_gcd(gcd.v, value.v, modulus.v);
                if (mpz_cmp_ui(gcd.v, 1) > 0 && mpz_cmp(gcd.v, modulus.v) < 0) break;
            }
        }
        if (mpz_cmp_ui(gcd.v, 1) > 0 && mpz_cmp(gcd.v, modulus.v) < 0) {
            run.dictionary_status[lane] = 1;
            if (run.dictionary_factors.empty()) run.dictionary_factors.resize(roots.size());
            mpz_export(run.dictionary_factors.data() + size_t(lane) * words,
                       nullptr, -1, sizeof(uint32_t), 0, 0, gcd.v);
        } else {
            run.dictionary_status[lane] = 2;
        }
    }
    run.dictionary_inverse_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - started).count();
}
} // namespace ecm_mersenne_ntt
