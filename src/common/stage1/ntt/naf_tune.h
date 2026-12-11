#pragma once

#include "ecm/stage1/ntt_length.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <utility>
#include <vector>

namespace ecm_stage1::ntt_tune {

struct Block {
    unsigned steps, span, nonzero;
    std::vector<int16_t> digits;
};

template<class Digit>
std::vector<int16_t> sample_naf(unsigned columns, Digit digit) {
    const unsigned bits = std::min(columns, naf_tune_span * naf_tune_strata);
    const unsigned strata = (bits + naf_tune_span - 1) / naf_tune_span;
    std::vector<int16_t> result;
    result.reserve(bits);
    for (unsigned i = 0; i < strata; ++i) {
        const auto first = uint64_t(i) * columns / strata;
        const auto end = uint64_t(i + 1) * columns / strata;
        const auto size = unsigned(std::min<uint64_t>(end - first, naf_tune_span));
        const auto start = unsigned(first + (end - first - size) / 2);
        for (unsigned j = 0; j < size; ++j) result.push_back(digit(start + j));
    }
    return result;
}

// Balance additions in the short blocks and keep each window inside a real
// contiguous span of the NAF scalar.
inline std::vector<Block> naf_blocks(const std::vector<int16_t>& digits, unsigned columns, unsigned nonzero) {
    const unsigned size = unsigned(digits.size());
    const unsigned seam = columns > size ? naf_tune_span : size;
    std::vector<unsigned> adds(size + 1);
    for (unsigned i = 0; i < size; ++i) adds[i + 1] = adds[i] + (digits[i] != 0);
    const unsigned cycle = nonzero ? std::max(1u, (size + nonzero / 2) / nonzero) : 1;
    std::vector<Block> blocks;
    for (unsigned steps = cycle; steps < size; steps *= 2) {
        unsigned bands = 1;
        while (bands < naf_tune_strata && steps / bands >= 4 * cycle) bands *= 2;
        const unsigned span = steps / bands;
        if (span > seam) continue;
        Block block{steps, span, 0, {}};
        block.digits.reserve(steps);
        for (unsigned band = 0; band < bands; ++band) {
            const unsigned lo = band * size / bands, hi = (band + 1) * size / bands;
            const int wanted = int(std::lround(double((band + 1) * span) * nonzero / size));
            std::pair<int, int> best{INT_MAX, INT_MAX};
            unsigned start = lo;
            for (unsigned at = lo; at + span <= hi; ++at) {
                if (at / seam != (at + span - 1) / seam) continue;
                const int n = int(block.nonzero + adds[at + span] - adds[at]);
                const auto score = std::make_pair(std::abs(n - wanted), std::abs(int(2 * at + span) - int(lo + hi)));
                if (score < best) { best = score; start = at; }
            }
            if (best.first == INT_MAX) break;
            block.digits.insert(block.digits.end(), digits.begin() + start, digits.begin() + start + span);
            block.nonzero += adds[start + span] - adds[start];
        }
        if (block.digits.size() == steps && (!nonzero || block.nonzero)) blocks.push_back(std::move(block));
    }
    blocks.push_back({size, seam, nonzero, {}});
    return blocks;
}

template<class TuneBlock>
const TuneBlock& prpll_block(const std::vector<TuneBlock>& blocks) {
    const auto first_big = std::upper_bound(blocks.begin(), blocks.end(), 32u,
        [](unsigned n, const TuneBlock& block) { return n < block.steps; });
    return first_big == blocks.begin() ? blocks.front() : *std::prev(first_big);
}

} // namespace ecm_stage1::ntt_tune
