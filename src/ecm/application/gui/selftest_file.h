// SPDX-License-Identifier: GPL-3.0-only
#pragma once
#include <cstdio>
#include <string>

namespace ecmgui {
// Self-tests own these text outputs. Callers handle a null stream.
inline std::FILE* open_selftest_output(const std::string& path) {
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4996)
#endif
    auto* stream = std::fopen(path.c_str(), "w");
#ifdef _MSC_VER
#pragma warning(pop)
#endif
    return stream;
}
}
