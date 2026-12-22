// SPDX-License-Identifier: GPL-3.0-only
#pragma once
#include <ctime>

// Keep the caller-owned buffer on both CRTs, including concurrent log writers.
namespace ecm_platform {
inline bool utc_time(std::time_t stamp, std::tm& result) {
#ifdef _WIN32
    return ::gmtime_s(&result, &stamp) == 0;
#else
    return ::gmtime_r(&stamp, &result) != nullptr;
#endif
}

inline bool local_time(std::time_t stamp, std::tm& result) {
#ifdef _WIN32
    return ::localtime_s(&result, &stamp) == 0;
#else
    return ::localtime_r(&stamp, &result) != nullptr;
#endif
}
}
