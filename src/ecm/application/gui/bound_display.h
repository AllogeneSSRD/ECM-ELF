#pragma once
#include <cstdio>
#include <limits>
#include <string>
#include <string_view>

namespace ecmgui {
inline std::string format_bound(std::string_view digits) {
    std::string text(digits);
    if (digits.find_first_not_of("0123456789") == std::string_view::npos) {
        for (auto end = digits.size(); end > 3;) {
            end -= 3;
            text.insert(end, 1, ',');
        }
    }
    return text;
}

inline std::string format_bound(unsigned long long value) {
    return format_bound(std::to_string(value));
}

inline std::string format_rounded_bound(double value) {
    char digits[std::numeric_limits<double>::max_exponent10 + 3];
    std::snprintf(digits, sizeof(digits), "%.0f", value);
    return format_bound(digits);
}
} // namespace ecmgui
