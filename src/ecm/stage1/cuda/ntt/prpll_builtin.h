#pragma once

#include <filesystem>
#include <string>

namespace ecm_mersenne_ntt {
void build_prpll_3161(int device, unsigned p, const std::string& fft, const std::string& uses,
                      const std::filesystem::path& kernel_cache, const std::filesystem::path& output);
}
