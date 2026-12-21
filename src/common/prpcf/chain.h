// SPDX-License-Identifier: GPL-3.0-only
#pragma once
#include "cuda/stage1/ntt/pm1_replay.h"

namespace ecm_prpcf {
using Words = std::vector<uint32_t>;
using Progress = ecm_mersenne_ntt::Pm1Progress;
using Boundary = ecm_mersenne_ntt::Pm1Boundary;
struct Chain {
    unsigned p;
    Progress state;
    std::vector<unsigned> ends;  // Absolute squaring numbers, not exponent bit counts.
    std::function<bool(const Progress&)> verified;
};

// Splitting at a proof point makes every retained residue a verified block
// endpoint. Keep the lane alive across segments. The leading bit is consumed.
template<class Step, class Copy, class Mul, class Read, class Restore>
void run_segments(Chain& chain, unsigned width, Step step, Copy copy, Mul mul, Read read, Restore restore) {
    Words exponent;
    bool stopped = false;
    const auto verified = [&](const Progress& s) {
        stopped = chain.verified && !chain.verified(s);
        return !stopped;
    };
    for (const auto end : chain.ends) {
        if (end < chain.state.k) continue;
        exponent.assign(end / 32 + 1, 0);
        exponent.back() = 1u << (end % 32);
        ecm_mersenne_ntt::pm1_detail::replay(exponent, chain.state, verified, width,
                                             step, copy, mul, read, restore);
        // The callback can stop exactly at a segment boundary too.
        if (stopped) return;
        if (chain.state.k != end + 1) throw std::runtime_error("incomplete square chain");
        // Start each next segment from the same canonical words used on resume.
        if (end != chain.ends.back()) restore(chain.state.residue);
    }
}

void run_gpu(Chain&, unsigned device, unsigned type);
void run_cpu(Chain&);
}
