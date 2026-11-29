#pragma once

#include "pm1.h"

namespace ecm_mersenne_ntt {

inline constexpr unsigned pm1_goldilocks_m61 = 12;

unsigned pm1_crt_length(unsigned p, const ecm_stage1::Stage1NttOptions& options);

Pm1Progress pm1_crt_stage1(int device, unsigned p, const std::vector<uint32_t>& exponent,
                           Pm1Progress start, const ecm_stage1::Stage1NttOptions& options,
                           const std::function<bool(const Pm1Progress&)>& verified,
                           const std::vector<uint32_t>* extension_base,
                           const std::function<void(const Plan&)>& ready);

struct Pm1CrtSquareProbe {
    std::vector<uint32_t> residue;
    float ms;
};

Pm1CrtSquareProbe pm1_crt_square_probe(int device, unsigned p, unsigned length,
                                      const std::vector<uint32_t>& initial,
                                      unsigned steps, unsigned scale, bool graph4);

} // namespace ecm_mersenne_ntt
