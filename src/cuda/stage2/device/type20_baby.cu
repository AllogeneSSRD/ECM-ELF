#include "../type20_baby.h"
#include "../../stage1/ntt/crt32.cuh"
#include "point_linear.cuh"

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

bool try_block_products(unsigned p, std::size_t budget, const Word* input,
                        std::size_t count, std::size_t block_leaves, Word* output) {
    if (!p || count < 2 || block_leaves < 2 || (block_leaves & (block_leaves-1))) return false;
    const std::size_t words = (p+63)/64;
    const auto blocks = (count-1)/block_leaves + 1;
    const auto leaf_bytes = std::min(count,block_leaves)*words*sizeof(Word);
    const auto chunk = std::min({blocks, std::max(std::size_t(1),512/block_leaves), budget/2/leaf_bytes});
    if (!chunk) return false;
    const auto max_leaves = std::min(count,chunk*block_leaves);
    const auto first_rows = (max_leaves+1)/2, second_rows = (first_rows+1)/2;
    const auto tree_bytes = (first_rows+second_rows)*words*sizeof(Word);
    if (tree_bytes > budget) return false;
    auto plan = create_baby_products(p,max_leaves/2,budget-tree_bytes);
    if (!plan) return false;

    try {
        const Buffer<Word> first(first_rows*words), second(second_rows*words);
        for (std::size_t block = 0; block < blocks; block += chunk) {
            const auto batch = std::min(chunk,blocks-block);
            const auto offset = block*block_leaves;
            auto leaves = std::min(count-offset,batch*block_leaves);
            const Word* current = input + offset*words;
            auto* dst = output + block*words;
            if (leaves == batch) {
                check(cudaMemcpyAsync(dst,current,batch*words*sizeof(Word),cudaMemcpyDeviceToDevice));
                continue;
            }
            auto* scratch = first.data;
            // Complete blocks stay aligned at every level. In an odd final
            // block, an unpaired term moves up without a Montgomery multiply.
            while (leaves > batch) {
                const auto parents = (leaves+1)/2;
                auto* next = parents==batch?dst:scratch;
                multiply_baby_pairs(*plan,current,leaves,next);
                current = next;
                leaves = parents;
                scratch = scratch==first.data?second.data:first.data;
            }
        }
        check(cudaStreamSynchronize(nullptr));
    } catch (const AllocationFailed&) {
        return false;
    }
    return true;
}

namespace {
struct LadderBatch {
    LadderInput input;
    Word *state, *scratch, *pairs, *products;
    unsigned words, points;
};

__device__ void copy_residue(Word* dst, const Word* src, unsigned words) {
    for (unsigned i = 0; i < words; ++i) dst[i] = src[i];
}

// First batch: two squares for doubling, and the cross products for addition.
// Loading Q for the initialization pass also computes [2]Q with this schedule.
__global__ void ladder_first_products(LadderBatch b, int bit) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x, w = b.words;
    if (i >= b.points) return;
    const auto* p = b.state + 4 * i * w;
    const auto* q = p + 2 * w;
    const auto* px = bit < 0 ? b.input.qx : p;
    const auto* pz = bit < 0 ? b.input.qz : p + w;
    const auto* qx = bit < 0 ? b.input.qx : q;
    const auto* qz = bit < 0 ? b.input.qz : q + w;
    auto* dst = b.pairs + 8 * i * w;
    auto *pu = dst + 4*w, *qv = dst + 5*w, *pv = dst + 6*w, *qu = dst + 7*w;
    s2g_addmod<0>(pu, px, pz, b.input.modulus, w);
    s2g_submod<0>(pv, px, pz, b.input.modulus, w);
    s2g_addmod<0>(qu, qx, qz, b.input.modulus, w);
    s2g_submod<0>(qv, qx, qz, b.input.modulus, w);
    const bool double_q = bit >= 0 && ((b.input.indices[i] >> bit) & 1);
    const auto *plus = double_q ? qu : pu, *minus = double_q ? qv : pv;
    copy_residue(dst, plus, w);
    copy_residue(dst+w, plus, w);
    copy_residue(dst+2*w, minus, w);
    copy_residue(dst+3*w, minus, w);
}

// Second batch: X of the double, a24*(A-B), and both squares of the sum.
__global__ void ladder_second_products(LadderBatch b) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x, w = b.words;
    if (i >= b.points) return;
    const auto *a = b.products + 4 * i * w, *minus_square = a+w, *u = a+2*w, *v = a+3*w;
    auto* dst = b.pairs + 8 * i * w;
    auto *difference = b.scratch + 3 * i * w, *keep_minus_square = difference+w;
    s2g_submod<0>(difference, a, minus_square, b.input.modulus, w);
    copy_residue(keep_minus_square, minus_square, w);
    copy_residue(dst, a, w);
    copy_residue(dst+w, minus_square, w);
    copy_residue(dst+2*w, b.input.a24, w);
    copy_residue(dst+3*w, difference, w);
    s2g_addmod<0>(dst+4*w, u, v, b.input.modulus, w);
    s2g_submod<0>(dst+6*w, u, v, b.input.modulus, w);
    // Exact xADD6 scale, including when a projective coordinate is a nonunit.
    s2g_halfmod<0>(dst+4*w, dst+4*w, b.input.modulus, w);
    s2g_halfmod<0>(dst+6*w, dst+6*w, b.input.modulus, w);
    copy_residue(dst+5*w, dst+4*w, w);
    copy_residue(dst+7*w, dst+6*w, w);
}

// Third batch: Z of the double and X/Z of the differential addition.
__global__ void ladder_third_products(LadderBatch b) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x, w = b.words;
    if (i >= b.points) return;
    const auto* products = b.products + 4 * i * w;
    auto* dst = b.pairs + 6 * i * w;
    auto* scratch = b.scratch + 3 * i * w;
    copy_residue(scratch+2*w, products, w);
    copy_residue(dst, scratch, w);
    s2g_addmod<0>(dst+w, products+w, scratch+w, b.input.modulus, w);
    copy_residue(dst+2*w, b.input.qz, w);
    copy_residue(dst+3*w, products+2*w, w);
    copy_residue(dst+4*w, b.input.qx, w);
    copy_residue(dst+5*w, products+3*w, w);
}

__global__ void ladder_store_step(LadderBatch b, int bit) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x, w = b.words;
    if (i >= b.points) return;
    const auto k = b.input.indices[i];
    auto* left = b.state + 4 * i * w;
    auto* right = left + 2*w;
    const auto* products = b.products + 3 * i * w;
    if (bit < 0) {
        copy_residue(left, b.input.qx, w);
        copy_residue(left+w, b.input.qz, w);
    } else {
        const auto prefix = k >> bit;
        if (prefix < 2) return; // Work above a scalar's leading bit leaves Q,[2]Q intact.
        if (!(prefix & 1)) {
            auto* tmp = left;
            left = right;
            right = tmp;
        }
        copy_residue(left, products+w, w);
        copy_residue(left+w, products+2*w, w);
    }
    copy_residue(right, b.scratch + (3 * i + 2) * w, w);
    copy_residue(right+w, products, w);
}

__device__ Word ladder_normal_word(const Word* row, unsigned i, unsigned p, unsigned words) {
    // Undo the Montgomery radix by a cyclic shift on the p live bits.
    const unsigned start = (64 * i + 64 * words - p) % p;
    const unsigned index = start / 64, shift = start % 64;
    const unsigned width = min(64u, p - 64 * i);
    Word value = row[index] >> shift;
    if (shift && index+1 < words) value |= row[index+1] << (64-shift);
    if (p-start < width) value |= row[0] << (p-start);
    return width == 64 ? value : value & ((Word(1) << width)-1);
}

__global__ void ladder_write(LadderBatch b, unsigned p, bool normal, Word* x, Word* z) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y, w = b.words;
    if (i >= w) return;
    const auto* left = b.state + 4 * row * w;
    const auto offset = row*w + i;
    if (!b.input.indices[row]) {
        x[offset] = normal ? Word(i == 0) : b.input.one[i];
        z[offset] = 0;
    } else {
        x[offset] = normal ? ladder_normal_word(left, i, p, w) : left[i];
        z[offset] = normal ? ladder_normal_word(left+w, i, p, w) : left[w+i];
    }
}

template<bool Cubic>
void ladder_step(BabyProducts& plan, LadderBatch b, int bit) {
    constexpr unsigned point_threads = 32;
    const unsigned blocks = (b.points + point_threads-1) / point_threads;
    ladder_first_products<<<blocks,point_threads>>>(b, bit);
    multiply_batch<Cubic>(plan, b.pairs, 4*b.points, b.products);
    ladder_second_products<<<blocks,point_threads>>>(b);
    multiply_batch<Cubic>(plan, b.pairs, 4*b.points, b.products);
    ladder_third_products<<<blocks,point_threads>>>(b);
    multiply_batch<Cubic>(plan, b.pairs, 3*b.points, b.products);
    ladder_store_step<<<blocks,point_threads>>>(b, bit);
}
}

bool try_ladder(unsigned p, std::size_t budget, LadderInput input, std::size_t count, Word largest_index,
                bool normal_output, Word* x, Word* z) {
    if (!p || !count) return false;
    const unsigned words = (p+63)/64;
    constexpr unsigned state_rows = 4, scratch_rows = 3, pair_rows = 8, product_rows = 4;
    const auto per_point = (state_rows + scratch_rows + pair_rows + product_rows) * words * sizeof(Word);
    const auto max_points = std::min({count, std::size_t(64), budget / 2 / per_point});
    if (!max_points) return false;
    auto plan = create_baby_products(p, 4*max_points, budget - max_points*per_point);
    if (!plan || plan->capacity < 4) return false;
    const auto capacity = std::min(max_points, std::size_t(plan->capacity / 4));
    const auto tile = capacity * words;
    try {
        const Buffer<Word> state(tile * state_rows), scratch(tile * scratch_rows);
        const Buffer<Word> pairs(tile * pair_rows), products(tile * product_rows);
        const auto step = plan->length % 3 == 0 ? ladder_step<true> : ladder_step<false>;
        int top = 0;
        for (auto k = largest_index; k > 1; k >>= 1) ++top;
        for (std::size_t first = 0; first < count; first += capacity) {
            const unsigned points = unsigned(std::min(capacity, count-first));
            LadderBatch batch{input,state.data,scratch.data,pairs.data,products.data,words,points};
            batch.input.indices += first;
            step(*plan,batch,-1);
            for (int bit = top-1; bit >= 0; --bit) step(*plan,batch,bit);
            ladder_write<<<dim3((words+threads-1)/threads,points),threads>>>(
                batch,p,normal_output,x+first*words,z+first*words);
            check(cudaGetLastError());
        }
        // Surface asynchronous launch errors before the scratch destructors.
        check(cudaStreamSynchronize(nullptr));
    } catch (const AllocationFailed&) {
        return false;
    }
    return true;
}

namespace {
struct ChainBatch {
    const Word *modulus, *step;
    Word *x, *z, *pairs, *products;
    std::size_t first, length;
    unsigned words;
};

__global__ void chain_step_point(const Word* modulus, const Word* x, const Word* z,
                                 unsigned words, Word* plus_minus) {
    s2g_addmod<0>(plus_minus,x,z,modulus,words);
    s2g_submod<0>(plus_minus+words,x,z,modulus,words);
}

__global__ void chain_write_seeds(ChainBatch b, const Word* x, const Word* z, std::size_t points) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    const auto chain=b.first+blockIdx.y/2, seed=2*chain+blockIdx.y%2;
    const auto point=chain*b.length+blockIdx.y%2;
    if(i>=b.words || point>=points || blockIdx.y%2>=b.length)return;
    b.x[point*b.words+i]=x[seed*b.words+i];
    b.z[point*b.words+i]=z[seed*b.words+i];
}

__global__ void chain_cross_products(ChainBatch b, std::size_t depth, unsigned count) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x,w=b.words;
    if(i>=count)return;
    const auto prev=((b.first+i)*b.length+depth-1)*w;
    auto* pairs=b.pairs+4*i*w;
    s2g_addmod<0>(pairs,b.x+prev,b.z+prev,b.modulus,w);
    copy_residue(pairs+w,b.step+w,w);
    s2g_submod<0>(pairs+2*w,b.x+prev,b.z+prev,b.modulus,w);
    copy_residue(pairs+3*w,b.step,w);
}

__global__ void chain_square_products(ChainBatch b, unsigned count) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x,w=b.words;
    if(i>=count)return;
    const auto* u=b.products+2*i*w;
    auto* pairs=b.pairs+4*i*w;
    s2g_addmod<0>(pairs,u,u+w,b.modulus,w);
    s2g_submod<0>(pairs+2*w,u,u+w,b.modulus,w);
    // Match the scalar xADD6's scale, which also covers nonunit coordinates.
    s2g_halfmod<0>(pairs,pairs,b.modulus,w);
    s2g_halfmod<0>(pairs+2*w,pairs+2*w,b.modulus,w);
    copy_residue(pairs+w,pairs,w);
    copy_residue(pairs+3*w,pairs+2*w,w);
}

__global__ void chain_diff_products(ChainBatch b, std::size_t depth, unsigned count) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x,w=b.words;
    if(i>=count)return;
    const auto older=((b.first+i)*b.length+depth-2)*w;
    auto* pairs=b.pairs+4*i*w;
    copy_residue(pairs,b.products+2*i*w,w);
    copy_residue(pairs+w,b.z+older,w);
    copy_residue(pairs+2*w,b.products+(2*i+1)*w,w);
    copy_residue(pairs+3*w,b.x+older,w);
}

__global__ void chain_store(ChainBatch b, std::size_t depth) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x,w=b.words;
    if(i>=w)return;
    const auto dst=((b.first+blockIdx.y)*b.length+depth)*w+i;
    b.x[dst]=b.products[2*blockIdx.y*w+i];
    b.z[dst]=b.products[(2*blockIdx.y+1)*w+i];
}
}

bool try_chain(unsigned p, std::size_t budget, const Word* modulus, const Word* seed_x,
               const Word* seed_z, std::size_t points, std::size_t length, Word* x, Word* z) {
    if(!p || !points || length<2)return false;
    const unsigned words=(p+63)/64;
    const auto chains=(points-1)/length+1;
    const auto fixed=2*words*sizeof(Word), per_chain=6*words*sizeof(Word);
    if(budget<=fixed)return false;
    const auto max_chains=std::min({chains,std::size_t(128),(budget-fixed)/2/per_chain});
    if(!max_chains)return false;
    auto plan=create_baby_products(p,2*max_chains,budget-fixed-max_chains*per_chain);
    if(!plan || plan->capacity<2)return false;
    const auto capacity=std::min(max_chains,std::size_t(plan->capacity/2));
    try {
        const Buffer<Word> step(2*words),pairs(4*capacity*words),products(2*capacity*words);
        chain_step_point<<<1,1>>>(modulus,seed_x+2*chains*words,seed_z+2*chains*words,words,step.data);
        const auto multiply=plan->length%3==0 ? multiply_batch<true> : multiply_batch<false>;
        const auto word_blocks=(words+threads-1)/threads;
        for(std::size_t first=0;first<chains;first+=capacity) {
            ChainBatch batch{modulus,step.data,x,z,pairs.data,products.data,first,length,words};
            const auto count=std::min(capacity,chains-first);
            chain_write_seeds<<<dim3(word_blocks,unsigned(2*count)),threads>>>(batch,seed_x,seed_z,points);
            for(std::size_t depth=2;depth<std::min(length,points-first*length);++depth) {
                const auto active=unsigned(std::min(count,(points-depth-1)/length+1-first));
                constexpr unsigned group=32;
                const auto grid=(active+group-1)/group;
                chain_cross_products<<<grid,group>>>(batch,depth,active);
                multiply(*plan,pairs.data,2*active,products.data);
                chain_square_products<<<grid,group>>>(batch,active);
                multiply(*plan,pairs.data,2*active,products.data);
                chain_diff_products<<<grid,group>>>(batch,depth,active);
                multiply(*plan,pairs.data,2*active,products.data);
                chain_store<<<dim3(word_blocks,active),threads>>>(batch,depth);
            }
        }
        check(cudaGetLastError());
        check(cudaStreamSynchronize(nullptr));
    } catch(const AllocationFailed&) {
        return false;
    }
    return true;
}
}
