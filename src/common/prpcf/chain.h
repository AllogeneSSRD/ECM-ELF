// SPDX-License-Identifier: GPL-3.0-only
#pragma once
#include "common/stage1/ntt/pm1_replay.h"

namespace ecm_prpcf {
using Words = std::vector<uint32_t>;
using Progress = ecm_mersenne_ntt::Pm1Progress;
using Boundary = ecm_mersenne_ntt::Pm1Boundary;
struct Chain {
    unsigned p;
    Progress state;
    std::vector<unsigned> ends;  // Absolute squaring numbers, not exponent bit counts.
    std::function<bool(const Progress&)> verified;
    unsigned fft_length = 0; // Actual transform selected by the backend. The GMP path has no fixed FFT.
};

struct GpuOptions {
    unsigned device = 0, type = 0; // Automatic selection is restricted to PRPLL.
    ecm_stage1::Stage1NttOptions ntt;
    unsigned batch = 1;
    bool timings = false;
};

struct Block { unsigned steps, length; };

// A Gerbicz block has at most L chunks of L steps. Prefer one exact block,
// then two balanced rectangles a*L + b*(L+1), avoiding a tiny third check
// at the proof boundary. Long intervals keep the 256^2 checkpoint bound.
inline Block next_block(unsigned n) {
    if (n >= 98304) return {65536, 256};
    Block best{0, 0};
    unsigned gap = n;
    for (unsigned l = 1; l <= 256; ++l) {
        const unsigned q = n / l, b = n % l;
        if (!b && q <= l && (l <= 4 || l <= 2 * q)) return {n, l};
        if (l == 256 || l * l > n || q <= b || q - b > l) continue;
        const unsigned first = (q - b) * l, second = n - first;
        const unsigned diff = std::max(first, second) - std::min(first, second);
        if (diff < gap) {
            gap = diff;
            best = {first, l};
        }
    }
    if (!best.steps) {
        const unsigned l = std::min(256u, unsigned(std::sqrt(n)));
        return {l * std::min(n / l, l), l};
    }
    return best;
}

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
    for (const auto point : chain.ends) while (chain.state.k <= point) {
        const auto block = next_block(unsigned(point + 1 - chain.state.k));
        const auto end = unsigned(chain.state.k - 1) + block.steps;
        exponent.assign(end / 32 + 1, 0);
        exponent.back() = 1u << (end % 32);
        ecm_mersenne_ntt::pm1_detail::replay(exponent, chain.state, verified, width,
                                             step, copy, mul, read, restore, block.length);
        // The callback can stop exactly at a segment boundary too.
        if (stopped) return;
        if (chain.state.k != end + 1) throw std::runtime_error("incomplete square chain");
        // Successful replay already restored Current from the verified BlockEnd.
    }
}

void select_gpu_batch(GpuOptions&, const std::vector<unsigned>& exponents);
void run_gpu(Chain&, const GpuOptions&);
void run_cpu(Chain&);

// A proof holds one lane across all levels. Its lifetime ends before the
// independent Gerbicz verification chain acquires device memory.
// The stack uses the five idle Gerbicz registers first, then optional
// storage. The two final slots hold the running verification equation.
inline constexpr unsigned fold_base_slots = 5, fold_max_slots = 10 + 2;
struct FoldDevice {
    std::function<unsigned(unsigned)> reserve;
    std::function<void(unsigned, const Words&)> write;
    std::function<Words(unsigned)> read;
    std::function<void(unsigned)> square;
    std::function<void(unsigned, unsigned, uint64_t, unsigned)> combine;
};
using VerifiedBits = std::function<bool(const Progress&)>;
using Power3 = std::function<Words(const Words&, const VerifiedBits&)>;
using FoldWork = std::function<void(const FoldDevice&, const Power3&, const char*)>;
using Prepare = std::function<void(const Power3&, const char*)>;
void with_gpu_fold(unsigned p, const GpuOptions&, const FoldWork&);

template<class Write, class Engine, class Step, class Read>
void device_fold(const FoldWork& work, const char* backend, Write write, Engine& engine,
                 Step step, Read read, unsigned p) {
    using namespace ecm_mersenne_ntt::pm1_detail;
    // Compute 3^(F-1) on the same guarded Mersenne lane as the proof. Replay
    // verifies whole blocks before exposing progress. The exponent can span
    // many words, unlike the 64-bit challenges used during folding.
    const Power3 power = [&](const Words& exponent, const VerifiedBits& verified) {
        Progress state{1, Words((p + 31) / 32), 0};
        state.residue[0] = 3;
        write(PowerBase, state.residue);
        const auto restore = [&](const Words& value) { write(Current, value); };
        restore(state.residue);
        const auto bits = exponent_bits(exponent);
        const auto block = next_block(unsigned(bits - 1));
        replay(exponent, state, verified, 1,
               [&](unsigned bit, unsigned, Boundary) { step(bit); },
               [&](Slot dest, Slot src) { engine.copy(dest, src); },
               [&](Slot dest, Slot x, Slot y) { engine.multiply(dest, x, y); },
               read, restore, block.length);
        if (state.k != bits) throw std::runtime_error("incomplete PRP cofactor check");
        return state.residue;
    };
    static_assert(PowerBase - BlockStart + 1 == fold_base_slots);
    const auto slot = [](unsigned i) {
        return Slot(i < fold_base_slots ? BlockStart+i : SlotCount+i-fold_base_slots);
    };
    const auto combine = [&](unsigned dest, unsigned a, uint64_t h, unsigned b) {
        if (!h) { engine.copy(slot(dest),slot(b)); return; }
        engine.copy(Current, slot(a));
        // Each square ends with a normal residue. Multiplication by an
        // arbitrary proof point cannot use the main chain's times-3 step.
        uint64_t bit = uint64_t{1} << 63;
        while (!(h & bit)) bit >>= 1;
        while ((bit >>= 1) != 0) {
            step(0);
            if (h & bit) engine.multiply(Current, Current, slot(a));
        }
        engine.multiply(Current, Current, slot(b));
        engine.copy(slot(dest), Current);
    };
    work(FoldDevice{
        [&](unsigned count) { return engine.reserve_fold(count); },
        [&](unsigned i, const Words& w) { write(slot(i), w); },
        [&](unsigned i) { return read(slot(i)); },
        [&](unsigned i) {
            engine.copy(Current,slot(i));
            step(0);
            engine.copy(slot(i),Current);
        }, combine}, power, backend);
}
}
