#include <windows.h>

#include <stdexcept>

namespace ecm_mersenne_ntt {
void load_prpll_nvrtc() {
    static const auto nvrtc = LoadLibraryExW(ECM_PRPLL_NVRTC_DLL, nullptr, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    if (!nvrtc) throw std::runtime_error("FFT3161 requires the NVIDIA NVRTC libraries from the Stage1 package");
}
}
