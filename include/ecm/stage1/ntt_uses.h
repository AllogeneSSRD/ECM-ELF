#pragma once

#include <array>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ecm_stage1 {

enum class NttUse : unsigned {
    SharedInverse, BlockCarry, InverseThreads, ReuseCarryScratch, CrtDoubleShared, CrtDualStream, CrtDualStreamAsync, MixedThree, CrtSignedGraph
};

struct NttUseSpec {
    NttUse use;
    std::string_view key;
    std::array<int,3> choices;
};

inline constexpr NttUseSpec ntt_use_specs[] = {
    {NttUse::MixedThree, "EDWARDS_MIXED_3", {0,1,-1}},
    {NttUse::BlockCarry, "BLOCK_WEIGHTED_CARRY", {0,1,2}},
    {NttUse::SharedInverse, "EDWARDS_2XY_SHARED_INVERSE", {0,1,-1}},
    {NttUse::InverseThreads, "INVERSE_TILE_THREADS", {128,256,512}},
    {NttUse::ReuseCarryScratch, "CARRY_SCRATCH_REUSE", {0,1,-1}},
    {NttUse::CrtDoubleShared, "CRT_DOUBLE_SHARED", {0,1,-1}},
    {NttUse::CrtDualStream, "CRT_DUAL_STREAM", {0,1,-1}},
    {NttUse::CrtDualStreamAsync, "CRT_DUAL_STREAM_ASYNC", {0,1,-1}},
    {NttUse::CrtSignedGraph, "CRT_SIGNED_GRAPH", {0,1,2}},
};

// Each stream can retain one executable per signed odd NAF digit.
inline constexpr unsigned crt_signed_graph_max_window = 6;
inline constexpr bool crt_signed_graph_available(unsigned naf_window, unsigned graph_bits, int mode) {
    // Split replay caches at most four graphs independent of dictionary size.
    return graph_bits && naf_window >= 2 && (mode == 1 ? naf_window <= crt_signed_graph_max_window :
                                              mode == 2 && naf_window <= 12);
}

inline constexpr unsigned ntt_4096_segmented_min_words = 2560;

inline constexpr bool ntt_cubic_inverse_width_choice(unsigned length) {
    return length == 768 || length == 1536;
}

inline constexpr bool ntt_carry_scratch_available(unsigned length) {
    return length == 768 || length == 1024 || length == 1536 || length == 2048 || length == 3072 || length == 4096;
}

inline constexpr bool ntt_use_value_supported(NttUse use, unsigned length, int choice) {
    if (use == NttUse::CrtSignedGraph && choice == 2) return true;
    if (use == NttUse::BlockCarry && choice == 2)
        return length == 512 || length == 1024 || length == 2048;
    if (use == NttUse::InverseThreads)
        return choice == 256 || choice == (ntt_cubic_inverse_width_choice(length) ? 128 : 512);
    if (use == NttUse::ReuseCarryScratch && length == 4096) return choice == 1;
    return choice == 0 || choice == 1;
}

struct NttUses {
    static constexpr int automatic = -1;
    std::array<int,std::size(ntt_use_specs)> values = [] {
        std::array<int,std::size(ntt_use_specs)> initial{};
        initial.fill(automatic);
        return initial;
    }();

    int& operator[](NttUse use) { return values[unsigned(use)]; }
    int operator[](NttUse use) const { return values[unsigned(use)]; }
    int value_or(NttUse use, int fallback) const {
        const int value = (*this)[use];
        return value == automatic ? fallback : value;
    }
    bool empty() const {
        for (int value : values) if (value != automatic) return false;
        return true;
    }
    std::string text() const {
        std::string result;
        for (const auto& spec : ntt_use_specs) {
            const int value = (*this)[spec.use];
            if (value == automatic) continue;
            if (!result.empty()) result += ", ";
            result.append(spec.key);
            result += '=' + std::to_string(value);
        }
        return result;
    }
};

inline NttUses parse_ntt_uses(std::string_view input) {
    const auto trim = [](std::string_view value) {
        constexpr std::string_view whitespace = " \t\r\n";
        const auto first = value.find_first_not_of(whitespace);
        if (first == value.npos) return std::string_view{};
        return value.substr(first, value.find_last_not_of(whitespace) - first + 1);
    };
    NttUses result;
    input = trim(input);
    while (!input.empty()) {
        const auto comma = input.find(',');
        const auto item = input.substr(0,comma);
        const auto equals = item.find('=');
        if (equals == item.npos) throw std::runtime_error("invalid Stage1 NTT use setting");
        const auto key = trim(item.substr(0,equals));
        const auto value = trim(item.substr(equals+1));
        const NttUseSpec* spec = nullptr;
        for (const auto& known : ntt_use_specs) if (known.key == key) spec = &known;
        if (!spec) throw std::runtime_error("unknown Stage1 NTT use: " + std::string(key));
        int parsed = NttUses::automatic;
        for (int choice : spec->choices) if (value == std::to_string(choice)) parsed = choice;
        if (parsed == NttUses::automatic ||
            (result[spec->use] != NttUses::automatic && result[spec->use] != parsed))
            throw std::runtime_error("invalid Stage1 NTT use value: " + std::string(key));
        result[spec->use] = parsed;
        if (comma == input.npos) break;
        input = trim(input.substr(comma+1));
        if (input.empty()) throw std::runtime_error("empty Stage1 NTT use setting");
    }
    return result;
}

} // namespace ecm_stage1
