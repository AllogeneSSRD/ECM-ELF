#pragma once
#include "pm1.h"
#include <algorithm>
#include <string_view>

namespace ecm_mersenne_ntt {

struct Profile {
    int tile, outer;
    unsigned window;
    bool warp_tail;
    const char* source;
};

inline constexpr unsigned ecm_default_graph_bits = 16;

inline Profile default_profile(int log_length, unsigned requested) {
    return {std::min(log_length, requested == 2 ? 10 : 12), 4, ecm_default_graph_bits, true,
            requested == 2 ? "split_tile" : requested == 1 ? "full_tile" : "portable"};
}

// A zero tile/outer limit or negative Graph/warp setting leaves that dimension
// open to a tune row. A fixed profile supplies defaults for the open fields.
struct LayoutConstraints {
    int tile, outer, window, warp_tail;
};

inline int graph_constraint(const ecm_stage1::Stage1NttOptions& options, bool pm1) {
    int window = options.window;
    if (window < 0 && options.profile) window = int(ecm_default_graph_bits);
    return pm1 && window >= 0 ? std::min(window, int(pm1_max_graph_bits)) : window;
}

inline LayoutConstraints layout_constraints(const ecm_stage1::Stage1NttOptions& options,
                                            int log_length, bool pm1) {
    const auto preset = default_profile(log_length, options.profile);
    return {
        options.tile ? int(options.tile) : options.profile ? preset.tile : 0,
        options.outer_max ? int(options.outer_max) : options.profile ? preset.outer : 0,
        graph_constraint(options, pm1),
        options.warp_tail >= 0 ? options.warp_tail : options.profile ? int(preset.warp_tail) : -1
    };
}

inline unsigned pm1_default_window(unsigned length) {
    return length >= pm1_grouped_graph_min_length ? pm1_max_graph_bits : 1u;
}

inline bool is_laptop_4060(int major,int minor,int sms,std::string_view name) {
    return major == 8 && minor == 9 && sms == 24 && name.find("RTX 4060 Laptop") != std::string_view::npos;
}

inline ecm_stage1::Stage1NttOptions pm1_options(ecm_stage1::Stage1NttOptions options) {
    options.convolution = options.type_pm1 == 0 ? ecm_stage1::NttConvolution::Linear
                                               : ecm_stage1::NttConvolution::Weighted;
    options.max_batch = options.pm1_batch_limit();
    options.window = graph_constraint(options, true);
    return options;
}

inline Profile laptop_4060_profile(int log_length, unsigned curves) {
    // Production device-event medians, B1=256. Keep only improvements of at
    // least 3% over full_tile. Each row applies to its measured batch size.
    struct Measured {
        int log_length;
        unsigned curves;
        int tile, outer;
        unsigned window;
        bool warp_tail;
    };
    constexpr Measured tuned[] = {
        {11, 1,  8, 4, 32, true},
        {12, 1,  8, 4, 16, true},
        {12, 4, 10, 4, 16, true},
        {13, 1, 10, 2, 32, true},
        {13, 4, 10, 4, 32, true},
    };
    for (const auto& row : tuned)
        if (log_length == row.log_length && curves == row.curves)
            return {row.tile, row.outer, row.window, row.warp_tail, "rtx4060_laptop"};

    auto profile = default_profile(log_length, 0);
    // The probe screened all batch sizes at B1=13 and confirmed the selected
    // tile at B1=41. Use these tile-only choices for the unmeasured batches.
    if (curves > 1 && curves < 8 && curves != 4 && log_length >= 11 && log_length <= 14) {
        constexpr int tiles[][8] = {
            { 8,  8, 11, 11, 11, 11, 11, 11},
            { 8, 10,  8, 10, 12, 10, 10, 10},
            {10, 12, 10, 12, 10, 12, 12, 12},
            {12, 10, 12, 12, 10, 10, 12, 10},
        };
        const auto tile = tiles[log_length - 11][curves - 1];
        if (tile != profile.tile) {
            profile.tile = tile;
            profile.source = "rtx4060_laptop_probe";
        }
    }
    return profile;
}

} // namespace ecm_mersenne_ntt
