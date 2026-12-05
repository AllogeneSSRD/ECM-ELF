#pragma once

#include <array>
#include <charconv>
#include <limits>
#include <string>
#include <string_view>

namespace ecm_stage1 {

enum class NttPfaCode : char { None = '0', Direct = '1', Coalesced = '2', FusedOuter = '3', Unknown = '?' };

inline std::string ntt_shape_text(unsigned type, std::string_view forward, NttPfaCode pfa) {
    std::string shape = std::to_string(type) + ':';
    const bool cubic = forward.substr(0, 3) == "3x(";
    if (cubic) {
        if (forward.back() != ')') return {};
        shape += "3x(";
        forward.remove_prefix(3);
        forward.remove_suffix(1);
    } else if (forward.substr(0, 2) == "3x") {
        shape += "3x";
        forward.remove_prefix(2);
    }

    for (;;) {
        const auto end = forward.find_first_of("+,");
        const auto pass = forward.substr(0, end);
        if (pass.empty()) return {};
        if (pass == "r5") {
            shape += '5';
        } else {
            unsigned layers = 0;
            const auto last = pass.data() + pass.size();
            const auto parsed = std::from_chars(pass.data(), last, layers);
            if (parsed.ec != std::errc{} || parsed.ptr != last ||
                layers >= std::numeric_limits<unsigned long long>::digits) return {};
            shape += std::to_string(1ull << layers);
        }
        if (end == forward.npos) break;
        shape += 'x';
        forward.remove_prefix(end + 1);
    }
    if (cubic) shape += ')';
    shape += ':';
    shape += static_cast<char>(pfa);
    return shape;
}

inline std::string prpll_shape_text(unsigned type, std::string_view recipe) {
    // The PRPLL recipe stores width before height. The display uses H:M:W.
    std::array<std::string_view, 5> fields{};
    for (size_t i = 0; i < fields.size(); ++i) {
        const auto colon = recipe.find(':');
        if ((i + 1 == fields.size()) != (colon == recipe.npos)) return std::to_string(type);
        fields[i] = recipe.substr(0, colon);
        if (fields[i].empty()) return std::to_string(type);
        if (colon != recipe.npos) recipe.remove_prefix(colon + 1);
    }
    return std::to_string(type) + ':' + std::string(fields[3]) + ':' + std::string(fields[2]) +
        ':' + std::string(fields[1]) + ':' + std::string(fields[4]);
}

} // namespace ecm_stage1
