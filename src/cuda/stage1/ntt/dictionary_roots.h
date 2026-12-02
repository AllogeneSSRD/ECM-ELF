#pragma once
#include "host_lanes.h"
#include "ladder.h"
#include "../../../common/curve/edwards.h"
#include "ecm/integer.h"
#include <chrono>

namespace ecm_mersenne_ntt {

inline constexpr size_t dictionary_root_group_size = 4;

inline void dictionary_modulus(mpz_ptr modulus, unsigned p, mpz_srcptr target) {
    mpz_set_ui(modulus, 0);
    mpz_setbit(modulus, p);
    mpz_sub_ui(modulus, modulus, 1);
    if (!target) return;
    if (mpz_cmp_ui(target, 1) <= 0 || !mpz_divisible_p(modulus, target))
        throw std::invalid_argument("Edwards dictionary check modulus must divide M_p");
    mpz_set(modulus, target);
}

// The device builds and descends the product tree. Only the roots cross to
// GMP in the ordinary case. An exceptional root may require individual Z's.
template<class ReadLeaves>
void invert_dictionary_roots(unsigned p, unsigned words, unsigned curves, unsigned entries,
                             mpz_srcptr target, std::vector<uint32_t>& roots, Run& run,
                             const ReadLeaves& read_leaves) {
    const auto started = std::chrono::steady_clock::now();
    ecm_edwards::Integer modulus, value, gcd;
    dictionary_modulus(modulus.v, p, target);
    run.dictionary_status.assign(curves, 0);
    std::vector<unsigned char> invertible(curves);
    // Preserve parallel inversion on narrow batches. Wider batches share
    // one inversion per group, while a nonunit group replays lane by lane.
    const size_t group_size = p >= (1u << 20) && curves >= 8 ? dictionary_root_group_size : 1;
    const size_t groups = (curves + group_size - 1) / group_size;
    for_host_lanes(p, groups, [&](size_t group) {
        const auto first = group * group_size;
        const auto count = std::min<size_t>(group_size, curves - first);
        std::array<ecm_edwards::Integer, dictionary_root_group_size> operands, products;
        ecm_edwards::Integer inverse, value;
        const auto write = [&](size_t i, mpz_srcptr result) {
            auto* root = roots.data() + (first + i) * words;
            std::fill_n(root, words, 0u);
            mpz_export(root, nullptr, -1, sizeof(uint32_t), 0, 0, result);
            invertible[first + i] = 1;
        };
        for (size_t i = 0; i < count; ++i)
            mpz_import(operands[i].v, words, -1, sizeof(uint32_t), 0, 0,
                       roots.data() + (first + i) * words);
        if (count > 1) {
            ecm_edwards::MersenneConstruction reduction(modulus.v, target ? p : 0, false);
            const auto mul = [&](mpz_ptr out, mpz_srcptr left, mpz_srcptr right) {
                mpz_mul(out, left, right);
                reduction.reduce(out);
            };
            mpz_set(products.front().v, operands.front().v);
            for (size_t i = 1; i < count; ++i)
                mul(products[i].v, products[i - 1].v, operands[i].v);
            if (mpz_invert(inverse.v, products[count - 1].v, modulus.v)) {
                for (size_t i = count - 1; i > 0; --i) {
                    mul(value.v, inverse.v, products[i - 1].v);
                    write(i, value.v);
                    mul(inverse.v, inverse.v, operands[i].v);
                }
                write(0, inverse.v);
                return;
            }
        }
        for (size_t i = 0; i < count; ++i)
            if (mpz_invert(inverse.v, operands[i].v, modulus.v))
                write(i, inverse.v);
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
