#pragma once

namespace ecm_stage2 {
// Resolved execution identities, not the user's automatic-selection request.
// Unknown preserves old opt-in observations without relabelling their kernels.
constexpr unsigned point_backend_unknown = 255;

constexpr bool cooperative_point_width(unsigned bits) {
    return bits > 8192 && bits <= 16384;
}

// The 16-thread variant uses a fixed capacity. The 32-thread variant has four compiled widths.
constexpr int cooperative_capacity_words(int words, int tpi) {
    return tpi != 32 ? 256 : words <= 160 ? 160 : words <= 192 ? 192 : words <= 224 ? 224 : 256;
}

constexpr unsigned point_backend_capacity(unsigned bits, unsigned mode) {
    return mode && mode != point_backend_unknown && cooperative_point_width(bits)
               ? unsigned(cooperative_capacity_words(int((bits + 63) / 64), int(mode)))
               : 0;
}
} // namespace ecm_stage2
