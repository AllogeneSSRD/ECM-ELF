#pragma once

#include "pm1.h"
#include "pm1_probe.h"
#include <vector>

namespace ecm_mersenne_ntt {

inline constexpr unsigned pm1_crt32_lengths[] = {
    192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144
};

constexpr bool is_pm1_crt32_type(unsigned type) {
    return type == 20 || type == 21;
}

unsigned pm1_crt32_max_exp(unsigned type, unsigned length, unsigned bpw = 0);
unsigned pm1_crt32_wave_unit(int device);
unsigned pm1_crt32_length(int device, unsigned type, unsigned p, const ecm_stage1::Stage1NttOptions& options);
std::vector<unsigned> pm1_crt32_supported_lengths(int device, unsigned type, unsigned p,
                                                  const ecm_stage1::Stage1NttOptions& options);

Run pm1_crt32_probe(int device, unsigned p, const ecm_stage1::Stage1NttOptions& options,
                    Plan& plan, const Pm1Probe& probe);

struct Pm1Crt32BatchSample {
    Plan plan{};
    std::vector<double> times_ms;
    unsigned steps = 0;
    size_t owned_bytes = 0;
    size_t peak_bytes = 0;
};

Pm1Crt32BatchSample pm1_crt32_probe_batch(int device, unsigned p, const ecm_stage1::Stage1NttOptions& options,
                                          unsigned batch, unsigned repeats, unsigned target_ms,
                                          const std::vector<uint8_t>& exponent_bits);

Pm1Progress pm1_crt32_stage1(int device, unsigned p, const std::vector<uint32_t>& exponent,
                             Pm1Progress start, const ecm_stage1::Stage1NttOptions& options,
                             const std::function<bool(const Pm1Progress&)>& verified,
                             const std::vector<uint32_t>* extension_base,
                             const std::function<void(const Plan&)>& ready);

} // namespace ecm_mersenne_ntt
