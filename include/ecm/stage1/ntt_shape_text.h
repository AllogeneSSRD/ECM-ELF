#pragma once

#include <array>
#include <string>
#include <string_view>

namespace ecm_stage1 {

enum class NttPfaCode : char { None = '0', Direct = '1', Coalesced = '2', FusedOuter = '3', Unknown = '?' };

inline std::string ntt_shape_text(unsigned type, std::string_view tile, std::string_view forward,
                                  std::string_view inverse, NttPfaCode pfa) {
    std::string shape = std::to_string(type) + ':';
    shape += tile;
    shape += ':';
    shape += forward;
    shape += ':';
    shape += inverse;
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
