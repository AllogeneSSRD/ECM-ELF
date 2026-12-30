#pragma once

#include "device_context.h"
#include "../two_axis.h"
#include "../product.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace ecm_cuda_eds {

// Unified GPU middle-product engine for EDS-BGS shifts and final shift.
// Computes, in Montgomery domain mod M:
//   out[i] = sum_{k=0..n1-1} u[k] * ker[i + n1 - 1 - k] (mod M),  0 <= i < M_out.
//
// - For Mersenne-carrier runs (carrier_exponent > 0), directly reuses production
//   `stage2_two_axis` (weighted Mersenne inner NTT + Goldilocks outer NTT) with
//   retained source spectra and automatic blocked middle-product when n1 or L
//   exceeds `stage2_two_axis::max_input_rows` (32768).
// - For ordinary odd moduli (carrier_exponent == 0), reuses production Goldilocks
//   1D NTT + S4 device reduction (`poly_mul_batch_modN` with `S4DeviceBatch`),
//   falling back to GPU schoolbook only for tiny convolutions (n1 <= 16).
// To avoid extra Montgomery R factors in NTT outputs, the source vector `u` is
// converted once from Montgomery form to ordinary form (via `mul by raw_one`)
// inside `prepare()`, so NTT(u_plain, ker_mont) yields exact Montgomery outputs!
class EdsMiddleProduct {
public:
    EdsMiddleProduct();
    ~EdsMiddleProduct();

    EdsMiddleProduct(const EdsMiddleProduct&) = delete;
    EdsMiddleProduct& operator=(const EdsMiddleProduct&) = delete;

    // Prepare source polynomial u[0..n1-1] (in Montgomery domain, curve-major stride n1)
    // for one or more middle products of output length up to max_M.
    void prepare(GpuEdsContext& ctx, const unsigned long long* d_u, size_t n1,
                 size_t max_M, size_t memory_limit_bytes, bool retain_source = true);

    // Execute middle product against ker[0..n1 + M - 2] (Montgomery domain, stride ker_sc)
    // writing M outputs into d_out (Montgomery domain, stride out_sc).
    void execute(GpuEdsContext& ctx, const unsigned long long* d_ker, uint64_t ker_sc,
                 unsigned long long* d_out, uint64_t out_sc, size_t M);

    void release();

    size_t recommended_block_M() const { return block_M_; }
    bool uses_two_axis() const { return mode_ == Mode::TwoAxis; }
    uint64_t ntt_calls() const { return ntt_calls_; }

private:
    enum class Mode { Schoolbook, TwoAxis, S4General };

    struct BlockWorkspace {
        size_t u_offset = 0;
        size_t u_len = 0;
        stage2_two_axis::FoldWorkspace* ws = nullptr;
        stage2_two_axis::Spectrum spec{};
    };

    struct S4State;

    size_t n1_ = 0;
    size_t block_M_ = 0;
    Mode mode_ = Mode::Schoolbook;
    uint64_t ntt_calls_ = 0;

    // Schoolbook fallback keeps a borrowed pointer to Montgomery d_u.
    const unsigned long long* d_u_mont_ = nullptr;
    // NTT paths convert d_u once to plain form.
    unsigned long long* d_u_plain_ = nullptr;
    std::vector<BlockWorkspace> blocks_;
    std::unique_ptr<S4State> s4_;
    size_t mem_limit_ = 0;
};

}  // namespace ecm_cuda_eds
