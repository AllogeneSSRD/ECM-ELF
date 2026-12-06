#pragma once

#include <cstddef>
#include <memory>

namespace stage2_type20 {
class BabyProducts;

std::shared_ptr<BabyProducts> create_baby_products(unsigned exponent, std::size_t pairs, std::size_t budget);
void multiply_baby_pairs(BabyProducts& plan, const unsigned long long* input, std::size_t count,
                         unsigned long long* output);
unsigned baby_length(const BabyProducts& plan);
std::size_t baby_bytes(const BabyProducts& plan);

// Each power-of-two block retains its original Montgomery product scale.
bool try_block_products(unsigned exponent, std::size_t budget, const unsigned long long* input,
                        std::size_t count, std::size_t block_leaves, unsigned long long* output);

struct LadderInput {
    const unsigned long long *modulus, *qx, *qz, *a24, *one, *indices;
};

// Returns false before touching the outputs if the packing or scratch does not fit.
bool try_ladder(unsigned exponent, std::size_t budget, LadderInput input, std::size_t count,
                unsigned long long largest_index, bool normal_output,
                unsigned long long* x, unsigned long long* z);

// Seeds are interleaved adjacent points, followed by the shared [D]Q.
// Both input and output coordinates are Montgomery residues.
bool try_chain(unsigned exponent, std::size_t budget, const unsigned long long* modulus,
               const unsigned long long* seed_x, const unsigned long long* seed_z,
               std::size_t points, std::size_t chain_length,
               unsigned long long* x, unsigned long long* z);
}
