#pragma once

#include "ecm/stage1/ntt_length.h"
#include "io/stage1_binary.h"
#include <algorithm>
#include <bitset>
#include <string>
#include <vector>

namespace ecm_stage1::ntt {

using ActiveLanes = std::bitset<stage1_ntt_max_curves>;

struct Snapshot {
    unsigned count = 0;
    unsigned cursor = 0;
    unsigned naf_window = 0;
    ActiveLanes lanes;
    std::vector<uint32_t> points;
};

constexpr std::string_view single_mask_snapshot = "ECMNTTS1";
constexpr std::string_view multi_mask_snapshot = "ECMNTTS2";
constexpr std::string_view edwards_naf_snapshot = "ECMNTTE1";

inline bool read_snapshot(std::string_view bytes, unsigned p, unsigned curves, bool edwards, Snapshot& out) {
    using ecm_stage1_binary::Reader;
    Reader reader(bytes);
    const unsigned mask_words = (curves + 31) / 32;
    if (reader.left() < single_mask_snapshot.size() + (2 + mask_words) * 4)
        return false;
    const auto magic = reader.take(single_mask_snapshot.size());
    Snapshot decoded;
    decoded.count = reader.u32();
    if (magic == edwards_naf_snapshot) {
        if (!edwards || reader.left() < (2 + mask_words) * 4)
            return false;
        decoded.naf_window = reader.u32();
        if (decoded.naf_window < 2 || decoded.naf_window > 12)
            return false;
    } else if (magic != (curves <= 32 ? single_mask_snapshot : multi_mask_snapshot)) {
        return false;
    }
    decoded.cursor = reader.u32();
    for (unsigned word = 0; word < mask_words; ++word) {
        const auto mask = reader.u32();
        const unsigned base = 32 * word;
        const unsigned width = std::min(32u, curves - base);
        if (width < 32 && (mask >> width)) return false;
        for (unsigned bit = 0; bit < width; ++bit)
            decoded.lanes[base + bit] = (mask >> bit) & 1u;
    }
    if (decoded.cursor > decoded.count || decoded.lanes.none())
        return false;
    const unsigned words = (p + 31) / 32;
    const size_t size = size_t(decoded.naf_window ? 3 : 4) * words * decoded.lanes.count();
    if (reader.left() != size * sizeof(uint32_t))
        return false;
    decoded.points.resize(size);
    for (auto& word : decoded.points) word = reader.u32();
    const unsigned top = p % 32 ? (1u << (p % 32)) - 1 : UINT32_MAX;
    for (size_t i = 0; i < decoded.points.size(); i += words) {
        const auto hi = decoded.points.begin() + i + words - 1;
        if (*hi > top || (*hi == top && std::all_of(decoded.points.begin() + i, hi,
                                                    [](auto v) { return v == UINT32_MAX; })))
            return false;
    }
    out = std::move(decoded);
    return true;
}

inline std::string encode_snapshot(unsigned count, unsigned cursor, unsigned curves, const ActiveLanes& lanes,
                            unsigned naf_window, const std::vector<uint32_t>& points) {
    using ecm_stage1_binary::u32;
    std::string payload(naf_window ? edwards_naf_snapshot :
                        curves <= 32 ? single_mask_snapshot : multi_mask_snapshot);
    payload.reserve(payload.size() + (2 + (curves + 31) / 32 + points.size()) * 4);
    u32(payload, count);
    if (naf_window) u32(payload, naf_window);
    u32(payload, cursor);
    for (unsigned base = 0; base < curves; base += 32) {
        uint32_t mask = 0;
        for (unsigned bit = 0; bit < std::min(32u, curves - base); ++bit)
            if (lanes[base + bit]) mask |= uint32_t(1) << bit;
        u32(payload, mask);
    }
    for (auto word : points) u32(payload, word);
    return payload;
}

} // namespace ecm_stage1::ntt
