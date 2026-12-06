#include "../type20_baby.h"
#include "../../stage1/ntt/crt32.cuh"

#include <stdexcept>

namespace stage2_type20 {
namespace {
namespace crt = ecm_mersenne_ntt::crt32;
using Field = crt::Dual;
using Word = unsigned long long;
using ecm_mersenne_ntt::WeightedDigit;
using ecm_mersenne_ntt::WeightedLimb;
using crt::layout::Shape;
constexpr unsigned threads = crt::threads;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct AllocationFailed {};
template<class T>
struct Buffer {
    T* data = nullptr;

    explicit Buffer(std::size_t count) {
        if (!count) return;
        const auto status = cudaMalloc(&data, count * sizeof(T));
        if (status == cudaErrorMemoryAllocation) {
            cudaGetLastError();
            throw AllocationFailed{};
        }
        check(status);
    }
    ~Buffer() { if (data) cudaFree(data); }
    Buffer(const Buffer&) = delete;

    void upload(const std::vector<T>& values) {
        if (!values.empty())
            check(cudaMemcpy(data, values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
};

__global__ void pack_pairs(const Word* input, uint32_t* rows, unsigned limbs, unsigned words,
                           unsigned pairs) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned row = blockIdx.y;
    if (i >= limbs) return;
    const Word value = input[(2 * (row % pairs) + row / pairs) * words + i / 2];
    rows[row * limbs + i] = uint32_t(value >> (32 * (i % 2)));
}

__device__ Word extract_word(const uint32_t* row, unsigned limbs, unsigned bit) {
    const unsigned i = bit / 32, shift = bit % 32;
    Word value = row[i];
    if (i + 1 < limbs) value |= Word(row[i + 1]) << 32;
    value >>= shift;
    if (shift && i + 2 < limbs) value |= Word(row[i + 2]) << (64 - shift);
    return value;
}

__global__ void unpack_montgomery(const uint32_t* rows, Word* output, Shape shape, unsigned words) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= words) return;
    const auto* row = rows + blockIdx.y * shape.words;
    // The inverse returns the ordinary product. REDC is rotation by
    // -64*words modulo the exponent when N = 2^p-1.
    const unsigned padding = 64 * words - shape.p;
    const unsigned start = (64 * i + padding) % shape.p;
    const unsigned width = min(64u, shape.p - 64 * i);
    Word value = extract_word(row, shape.words, start);
    if (shape.p - start < width) value |= extract_word(row, shape.words, 0) << (shape.p - start);
    if (width < 64) value &= (Word(1) << width) - 1;
    output[blockIdx.y * words + i] = value;
}
}

class BabyProducts {
public:
    const unsigned p, length, digit_bits, limbs, words, capacity, width, log_width;
    const std::size_t bytes;
    const Buffer<uint32_t> rows;
    const Buffer<uint2> spectra;
    Buffer<uint2> fw, iw, ft, it, fc, ic;
    Buffer<WeightedDigit> digits;
    Buffer<WeightedLimb> carry_limbs;
    crt::Tables<Field> tables;

    BabyProducts(unsigned exponent, const ecm_stage1::EdwardsCrtPacking& packing,
                 unsigned pairs, std::size_t allocated_bytes)
        : p(exponent), length(packing.length), digit_bits(packing.bpw), limbs((p + 31) / 32),
          words((p + 63) / 64), capacity(pairs), width(length % 3 ? length : length / 3),
          log_width(log2_width(width)), bytes(allocated_bytes),
          rows(2 * capacity * limbs), spectra(2 * capacity * length),
          fw(length), iw(length), ft(2 * width), it(2 * width),
          fc(length % 3 ? 0 : 2 * width + 1), ic(length % 3 ? 0 : 2 * width + 1),
          digits(length), carry_limbs(limbs) {
        const Shape shape{p, limbs, 0, length, digit_bits, length};
        const auto geometry = ecm_mersenne_ntt::weighted_geometry(p, length);
        std::vector<uint2> forward, inverse;
        crt::weighted_pair_weights<Field>(shape, geometry, forward, inverse);
        fw.upload(forward);
        iw.upload(inverse);
        ft.upload(crt::twiddle<Field>(width, false, true));
        it.upload(crt::twiddle<Field>(width, true, true));
        fc.upload(crt::cubic_table<Field>(width, length % 3 == 0, false));
        ic.upload(crt::cubic_table<Field>(width, length % 3 == 0, true));
        digits.upload(geometry.digits);
        carry_limbs.upload(geometry.limbs);
        tables = {fw.data, iw.data, ft.data, it.data, fc.data, ic.data, digits.data,
                  {nullptr, nullptr, digits.data, carry_limbs.data, geometry.wraps}, width, log_width};
    }

private:
    static unsigned log2_width(unsigned value) {
        unsigned result = 0;
        for (; value > 1; value /= 2) ++result;
        return result;
    }
};

std::shared_ptr<BabyProducts> create_baby_products(unsigned p, std::size_t pairs, std::size_t budget) {
    if (!pairs) return {};
    for (const auto length : ecm_stage1::crt_edwards_weighted_lengths) {
        const auto packing = ecm_stage1::edwards_crt_packing(20, p, length);
        if (!packing) continue;
        const unsigned limbs = (p + 31) / 32, width = length % 3 ? length : length / 3;
        const std::size_t fixed = (2 * length + 4 * width + (length % 3 ? 0 : 4 * width + 2)) * sizeof(uint2)
                               + length * sizeof(WeightedDigit) + limbs * sizeof(WeightedLimb);
        const std::size_t per_pair = 2 * (length * sizeof(uint2) + limbs * sizeof(uint32_t));
        if (budget < fixed + per_pair) return {};
        const auto batch = unsigned(std::min({pairs, std::size_t(256), (budget - fixed) / per_pair}));
        try {
            return std::make_shared<BabyProducts>(p, *packing, batch, fixed + batch * per_pair);
        } catch (const AllocationFailed&) {
            return {};
        }
    }
    return {};
}

template<bool Cubic>
static void multiply_batch(BabyProducts& plan, const Word* input, unsigned pairs, Word* output) {
    const Shape shape{plan.p, plan.limbs, pairs, plan.length, plan.digit_bits, plan.length};
    pack_pairs<<<dim3((plan.limbs + threads - 1) / threads, 2 * pairs), threads>>>(
        input, plan.rows.data, plan.limbs, plan.words, pairs);
    crt::forward<Field, false, Cubic, true><<<2 * pairs, threads, plan.length * sizeof(uint2)>>>(
        plan.spectra.data, plan.rows.data, shape, plan.tables);
    crt::inverse<Field, false, Cubic, false, true, false, false, false, threads, true>
        <<<pairs, threads, plan.length * sizeof(uint2) + plan.limbs * sizeof(Word)>>>(
            plan.rows.data, plan.spectra.data, nullptr, shape, plan.tables);
    unpack_montgomery<<<dim3((plan.words + threads - 1) / threads, pairs), threads>>>(
        plan.rows.data, output, shape, plan.words);
    check(cudaGetLastError());
}

void multiply_baby_pairs(BabyProducts& plan, const Word* input, std::size_t count, Word* output) {
    const auto pairs = count / 2;
    for (std::size_t first = 0; first < pairs; first += plan.capacity) {
        const auto batch = unsigned(std::min(pairs - first, std::size_t(plan.capacity)));
        if (plan.length % 3 == 0)
            multiply_batch<true>(plan, input + 2 * first * plan.words, batch, output + first * plan.words);
        else
            multiply_batch<false>(plan, input + 2 * first * plan.words, batch, output + first * plan.words);
    }
    if (count % 2)
        check(cudaMemcpyAsync(output + pairs * plan.words, input + (count - 1) * plan.words,
                              plan.words * sizeof(Word), cudaMemcpyDeviceToDevice));
}

unsigned baby_length(const BabyProducts& plan) { return plan.length; }
std::size_t baby_bytes(const BabyProducts& plan) { return plan.bytes; }
}
