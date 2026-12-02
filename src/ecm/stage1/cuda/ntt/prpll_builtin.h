#pragma once

#include <filesystem>
#include <string>

namespace ecm_mersenne_ntt {
unsigned prpll_shape_max_exponent(const std::string& fft);
unsigned prpll_lds_swizzle_mask(int device, const std::string& fft, const std::string& uses);
void build_prpll_plan(int device, unsigned p, const std::string& fft, const std::string& uses,
                      const std::filesystem::path& kernel_cache, const std::filesystem::path& output, bool edwards);
}
