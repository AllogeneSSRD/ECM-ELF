#pragma once
#include "pm1.h"
#include "ecm/integer.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ecm_mersenne_ntt::pm1_detail {

enum Slot : unsigned { Current, BlockStart, Product, BlockEnd, Left, PowerBase, Scratch, SlotCount };

struct GerbiczFailure : std::runtime_error {
    GerbiczFailure() : std::runtime_error("P-1 Gerbicz check repeatedly failed") {}
};

inline uint64_t exponent_bits(const std::vector<uint32_t>& e) {
    if (e.empty() || !e.back()) throw std::invalid_argument("invalid P-1 exponent words");
    uint64_t bits = uint64_t(e.size() - 1) * 32;
    for (uint32_t top = e.back(); top; top >>= 1) ++bits;
    return bits;
}

// Sum one L-bit chunk without converting the whole exponent for each block.
inline void add_chunk(mpz_ptr sum, mpz_ptr scratch, const std::vector<uint32_t>& e,
                      uint64_t low, unsigned length) {
    const unsigned shift = unsigned(low % 32);
    mpz_import(scratch, (shift + length + 31) / 32, -1, 4, 0, 0, e.data() + low / 32);
    mpz_fdiv_q_2exp(scratch, scratch, shift);
    mpz_fdiv_r_2exp(scratch, scratch, length);
    mpz_add(sum, sum, scratch);
}

inline unsigned chunk_length(uint64_t bits) {
    return std::clamp(unsigned(std::sqrt(double(bits) / 20)), 2u, 256u);
}

// For subblock endpoints u_j and chunks c_j:
// u_0 * P^(2^L) * base^(sum c_j) = P * u_m, where P = product(u_0 ... u_(m-1)).
// Each group consumes high-to-low exponent bits within one Gerbicz chunk.
template<class Bit, class Step>
void advance_bits(unsigned count, unsigned group_bits, Bit bit, Step step) {
    const auto length = count;
    while (count) {
        const bool first = count == length;
        const auto width = std::min(count, group_bits);
        unsigned pattern = 0;
        for (unsigned i = 0; i < width; ++i)
            pattern = 2 * pattern + unsigned(bit(--count));
        step(pattern, width, Pm1Boundary{first, count == 0});
    }
}

template<class Step, class Copy, class Mul, class Read, class Restore>
void replay(const std::vector<uint32_t>& exponent, Pm1Progress& saved,
            const std::function<bool(const Pm1Progress&)>& verified, unsigned group_bits,
            Step step, Copy copy, Mul mul, Read read, Restore restore, unsigned requested_length = 0) {
    const uint64_t bits = exponent_bits(exponent);
    // Bound the delay to the next verified checkpoint even for long assignments.
    const auto full_length = requested_length ? std::min(requested_length, 256u) : chunk_length(bits);
    unsigned length_limit = full_length;
    unsigned consecutive_errors = 0;
    ecm_edwards::Integer sum, chunk;
    while (saved.k < bits) {
        const uint64_t left = bits - saved.k;
        const unsigned length = unsigned(std::min<uint64_t>(left, length_limit));
        const unsigned chunks = unsigned(std::min<uint64_t>(left / length, length));
        copy(BlockStart, Current);
        copy(Product, Current);
        mpz_set_ui(sum.v, 0);
        uint64_t k = saved.k;
        for (unsigned j = 0; j < chunks; ++j) {
            if (j) mul(Product, Product, Current);
            add_chunk(sum.v, chunk.v, exponent, bits - k - length, length);
            const auto low = bits - k - length;
            advance_bits(length, group_bits, [&](unsigned i) {
                const auto at = low + i;
                return (exponent[at / 32] >> (at % 32)) & 1u;
            }, step);
            k += length;
        }
        copy(BlockEnd, Current);
        mul(Left, Product, BlockEnd);

        // Split the chunk sum at bit L. Start from P * base^(sum >> L),
        // then consume exactly L low bits with the same square/optional-multiply step.
        mpz_fdiv_q_2exp(chunk.v, sum.v, length);
        if (mpz_sgn(chunk.v)) {
            copy(Current, PowerBase);
            advance_bits(unsigned(mpz_sizeinbase(chunk.v, 2) - 1), group_bits,
                         [&](unsigned i) { return mpz_tstbit(chunk.v, i); }, step);
            mul(Current, Current, Product);
        } else copy(Current, Product);
        advance_bits(length, group_bits, [&](unsigned i) { return mpz_tstbit(sum.v, i); }, step);
        mul(Current, Current, BlockStart);
        const auto check = read(Current);
        const bool nonzero = std::any_of(check.begin(), check.end(), [](uint32_t word){ return word != 0; });
        if (!nonzero || check != read(Left)) {
            ++saved.errors;
            if (++consecutive_errors >= 3) throw GerbiczFailure();
            length_limit = std::max(1u, length_limit / 2);
            restore(saved.residue);
            continue;
        }
        saved.residue = read(BlockEnd);
        saved.k = k;
        if (verified && !verified(saved)) break;
        copy(Current, BlockEnd);
        consecutive_errors = 0;
        length_limit = std::min(full_length, length_limit + 1);
    }
}

constexpr unsigned kMaxChunkBits = 1024u;
constexpr unsigned kMaxGerbiczChunks = 256u;

struct ChunkBits {
    uint32_t words[kMaxChunkBits / 32u]{};
    unsigned count = 0;
};

template<class Bit>
inline ChunkBits pack_chunk_bits(unsigned count, Bit bit) {
    ChunkBits out{};
    out.count = count;
    for (unsigned t = 0; t < count; ++t) {
        if (bit(count - 1 - t)) out.words[t >> 5] |= (1u << (t & 31));
    }
    return out;
}

template<class ChunkStep, class Copy, class Mul, class Read, class Restore>
void replay_chunks(const std::vector<uint32_t>& exponent, Pm1Progress& saved,
                   const std::function<bool(const Pm1Progress&)>& verified,
                   ChunkStep chunk_step, Copy copy, Mul mul, Read read, Restore restore,
                   unsigned requested_length = 0) {
    const uint64_t bits = exponent_bits(exponent);
    const auto full_length = requested_length ? std::min(requested_length, kMaxChunkBits) : chunk_length(bits);
    unsigned length_limit = full_length;
    unsigned consecutive_errors = 0;
    ecm_edwards::Integer sum, chunk;
    const auto run_long = [&](unsigned total, auto bit_fn) {
        unsigned rem = total;
        while (rem) {
            const unsigned w = std::min(rem, kMaxChunkBits);
            const unsigned base_off = rem - w;
            chunk_step(pack_chunk_bits(w, [&](unsigned i) { return bit_fn(base_off + i); }), false);
            rem -= w;
        }
    };
    while (saved.k < bits) {
        const uint64_t left = bits - saved.k;
        const unsigned length = unsigned(std::min<uint64_t>(left, length_limit));
        const unsigned chunks = unsigned(std::min<uint64_t>(left / length, std::min(length, kMaxGerbiczChunks)));
        copy(BlockStart, Current);
        copy(Product, Current);
        mpz_set_ui(sum.v, 0);
        uint64_t k = saved.k;
        for (unsigned j = 0; j < chunks; ++j) {
            add_chunk(sum.v, chunk.v, exponent, bits - k - length, length);
            const auto low = bits - k - length;
            chunk_step(pack_chunk_bits(length, [&](unsigned i) {
                const auto at = low + i;
                return (exponent[at / 32] >> (at % 32)) & 1u;
            }), j > 0);
            k += length;
        }
        copy(BlockEnd, Current);
        mul(Left, Product, BlockEnd);

        mpz_fdiv_q_2exp(chunk.v, sum.v, length);
        if (mpz_sgn(chunk.v)) {
            copy(Current, PowerBase);
            run_long(unsigned(mpz_sizeinbase(chunk.v, 2) - 1),
                     [&](unsigned i) { return mpz_tstbit(chunk.v, i); });
            mul(Current, Current, Product);
        } else copy(Current, Product);
        run_long(length, [&](unsigned i) { return mpz_tstbit(sum.v, i); });
        mul(Current, Current, BlockStart);
        const auto check = read(Current);
        const bool nonzero = std::any_of(check.begin(), check.end(), [](uint32_t word){ return word != 0; });
        if (!nonzero || check != read(Left)) {
            ++saved.errors;
            if (++consecutive_errors >= 3) throw GerbiczFailure();
            length_limit = std::max(1u, length_limit / 2);
            restore(saved.residue);
            continue;
        }
        saved.residue = read(BlockEnd);
        saved.k = k;
        if (verified && !verified(saved)) break;
        copy(Current, BlockEnd);
        consecutive_errors = 0;
        length_limit = std::min(full_length, length_limit + 1);
    }
}

// Sliding-window MSB-first exponentiation for arbitrary-base extension / Stage 1 chunks.
// For window width w >= 2, table index idx = (odd_val - 1) / 2 holds base^(2*idx + 1).
// Guarantees exact equivalence to binary square-and-multiply so Gerbicz checks remain identical.
template<class Bit, class SquareN, class MulTable>
void advance_windowed(unsigned count, unsigned w, Bit bit, SquareN square_n, MulTable mul_table) {
    unsigned pos = count;
    while (pos) {
        if (!bit(pos - 1)) {
            unsigned zeros = 0;
            while (pos && !bit(pos - 1)) {
                ++zeros;
                --pos;
            }
            square_n(zeros);
            continue;
        }
        unsigned take = std::min(w, pos);
        unsigned val = 0;
        for (unsigned i = 0; i < take; ++i)
            val = (val << 1) | unsigned(bit(pos - 1 - i));
        while ((val & 1u) == 0) {
            val >>= 1;
            --take;
        }
        square_n(take);
        mul_table(val >> 1);
        pos -= take;
    }
}

template<class SquareN, class MulTable, class Copy, class Mul, class Read, class Restore>
void replay_windowed(const std::vector<uint32_t>& exponent, Pm1Progress& saved,
                     const std::function<bool(const Pm1Progress&)>& verified, unsigned window_bits,
                     SquareN square_n, MulTable mul_table, Copy copy, Mul mul, Read read,
                     Restore restore, unsigned requested_length = 0) {
    const uint64_t bits = exponent_bits(exponent);
    const auto full_length = requested_length ? std::min(requested_length, kMaxChunkBits) : chunk_length(bits);
    unsigned length_limit = full_length;
    unsigned consecutive_errors = 0;
    ecm_edwards::Integer sum, chunk;
    while (saved.k < bits) {
        const uint64_t left = bits - saved.k;
        const unsigned length = unsigned(std::min<uint64_t>(left, length_limit));
        const unsigned chunks = unsigned(std::min<uint64_t>(left / length, std::min(length, kMaxGerbiczChunks)));
        copy(BlockStart, Current);
        copy(Product, Current);
        mpz_set_ui(sum.v, 0);
        uint64_t k = saved.k;
        for (unsigned j = 0; j < chunks; ++j) {
            if (j) mul(Product, Product, Current);
            add_chunk(sum.v, chunk.v, exponent, bits - k - length, length);
            const auto low = bits - k - length;
            advance_windowed(length, window_bits, [&](unsigned i) {
                const auto at = low + i;
                return (exponent[at / 32] >> (at % 32)) & 1u;
            }, square_n, mul_table);
            k += length;
        }
        copy(BlockEnd, Current);
        mul(Left, Product, BlockEnd);

        mpz_fdiv_q_2exp(chunk.v, sum.v, length);
        if (mpz_sgn(chunk.v)) {
            copy(Current, PowerBase);
            advance_windowed(unsigned(mpz_sizeinbase(chunk.v, 2) - 1), window_bits,
                             [&](unsigned i) { return mpz_tstbit(chunk.v, i); }, square_n, mul_table);
            mul(Current, Current, Product);
        } else copy(Current, Product);
        advance_windowed(length, window_bits,
                         [&](unsigned i) { return mpz_tstbit(sum.v, i); }, square_n, mul_table);
        mul(Current, Current, BlockStart);
        const auto check = read(Current);
        const bool nonzero = std::any_of(check.begin(), check.end(), [](uint32_t word){ return word != 0; });
        if (!nonzero || check != read(Left)) {
            ++saved.errors;
            if (++consecutive_errors >= 3) throw GerbiczFailure();
            length_limit = std::max(1u, length_limit / 2);
            restore(saved.residue);
            continue;
        }
        saved.residue = read(BlockEnd);
        saved.k = k;
        if (verified && !verified(saved)) break;
        copy(Current, BlockEnd);
        consecutive_errors = 0;
        length_limit = std::min(full_length, length_limit + 1);
    }
}
}
