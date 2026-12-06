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
}
