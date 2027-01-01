// SPDX-License-Identifier: GPL-3.0-only
#pragma once
#include <cstdio>
#include <string>

namespace ecmgui {
// Exit codes are 0 for success, 1 for a failed check and 2 for a missing dependency.
int run_gpu_selftest(int expect_devices, bool skip_nvidia_smi, const std::string& log_path);
int run_worker_selftest(const std::string& fake_path, const std::string& log_path);
bool run_worker_log_scroll_selftest(std::string& error);

// Self-tests own these text outputs. Callers handle a null stream.
inline std::FILE* open_selftest_output(const std::string& path) {
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
    auto* stream = std::fopen(path.c_str(), "w");
#ifdef _MSC_VER
#pragma warning(pop)
#endif
    return stream;
}
} // namespace ecmgui
